use crate::config::ModelConfig;
use crate::layers::Linear;
use crate::GpuContext;
use bitllm_tensor::{DType, Tensor};
use std::cell::RefCell;

pub use crate::kv_cache::{KvCache, KvCacheDType, Q8_BLOCK};
pub use crate::sdpa::{attention_avx2_enabled, set_force_scalar, with_scalar_attention};
pub(crate) use crate::sdpa::{
    scaled_dot_product_attention, scaled_dot_product_attention_batched,
    scaled_dot_product_attention_batched_cached_slots, scaled_dot_product_attention_cached,
    scaled_dot_product_attention_owned,
};

/// Precomputed RoPE cos/sin table for efficient lookups.
#[derive(Clone)]
pub struct RoPECache {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub theta: f32,
    pub scaling_factor: f32,
}

impl RoPECache {
    pub fn new(max_seq_len: usize, head_dim: usize, theta: f32) -> Self {
        Self::with_scaling(max_seq_len, head_dim, theta, 1.0)
    }

    pub fn with_scaling(
        max_seq_len: usize,
        head_dim: usize,
        theta: f32,
        scaling_factor: f32,
    ) -> Self {
        Self::from_parts(max_seq_len, head_dim, theta, scaling_factor, None)
    }

    /// Build a RoPE table from a model config, honoring linear/dynamic
    /// position scaling and Llama-3 frequency-band scaling.
    pub fn from_config(config: &crate::config::ModelConfig) -> Self {
        let scaling_factor =
            config.rope_scaling.as_ref().map_or(
                1.0,
                |rs| {
                    if rs.is_llama3() {
                        1.0
                    } else {
                        rs.factor
                    }
                },
            );
        Self::from_parts(
            config.max_seq_len,
            config.head_dim(),
            config.rope_theta,
            scaling_factor,
            config.rope_scaling.as_ref(),
        )
    }

    fn from_parts(
        max_seq_len: usize,
        head_dim: usize,
        theta: f32,
        scaling_factor: f32,
        rope_scaling: Option<&crate::config::RopeScaling>,
    ) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        let llama3 = rope_scaling.filter(|rs| rs.is_llama3());
        for pos in 0..max_seq_len {
            for i in 0..half {
                let mut freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                if let Some(rs) = llama3 {
                    freq = llama3_scaled_freq(freq, rs);
                }
                // Linear/dynamic scaling divides the position by `factor`.
                // Llama-3 leaves positions unscaled and remaps frequencies.
                let scaled_pos = pos as f32 / scaling_factor;
                let angle = scaled_pos * freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }
        Self {
            cos,
            sin,
            head_dim,
            max_seq_len,
            theta,
            scaling_factor,
        }
    }
}

/// Llama-3 RoPE frequency remap (HuggingFace `_compute_llama3_parameters`).
fn llama3_scaled_freq(freq: f32, rs: &crate::config::RopeScaling) -> f32 {
    let factor = rs.factor.max(1e-6);
    let low_freq_factor = rs.llama3_low_freq_factor();
    let high_freq_factor = rs.llama3_high_freq_factor();
    let orig = rs.llama3_original_max_position_embeddings() as f32;
    let wavelen = 2.0 * std::f32::consts::PI / freq;
    let low_freq_wavelen = orig / low_freq_factor.max(1e-6);
    let high_freq_wavelen = orig / high_freq_factor.max(1e-6);
    if wavelen < high_freq_wavelen {
        freq
    } else if wavelen > low_freq_wavelen {
        freq / factor
    } else {
        let denom = (high_freq_factor - low_freq_factor).max(1e-6);
        let smooth = (orig / wavelen - low_freq_factor) / denom;
        (1.0 - smooth) * freq / factor + smooth * freq
    }
}

pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    /// Gemma-style per-head Q norm (RMSNorm over each head, applied before RoPE).
    pub q_norm: Option<crate::layers::RmsNorm>,
    /// Gemma-style per-head K norm.
    pub k_norm: Option<crate::layers::RmsNorm>,
    /// BitNet SubLN applied to concatenated head outputs immediately before `o_proj`.
    pub attn_sub_norm: Option<crate::layers::RmsNorm>,
    pub config: ModelConfig,
    scores: RefCell<Vec<f32>>,
    acc: RefCell<Vec<f32>>,
}

impl Attention {
    pub fn new(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        config: ModelConfig,
    ) -> Self {
        Self::new_with_qk_norm(q_proj, k_proj, v_proj, o_proj, None, None, config)
    }

    /// Like [`Attention::new`], with optional per-head Q/K norms (Gemma).
    pub fn new_with_qk_norm(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm: Option<crate::layers::RmsNorm>,
        k_norm: Option<crate::layers::RmsNorm>,
        config: ModelConfig,
    ) -> Self {
        let max_seq_len = config.max_seq_len;
        let head_dim = config.head_dim();
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            attn_sub_norm: if config.sub_ln {
                Some(crate::layers::RmsNorm::new(
                    bitllm_tensor::Tensor::ones(&[config.hidden_size], bitllm_tensor::DType::F32),
                    config.norm_eps,
                ))
            } else {
                None
            },
            config,
            scores: RefCell::new(Vec::with_capacity(max_seq_len)),
            acc: RefCell::new(Vec::with_capacity(head_dim)),
        }
    }

    /// Deep-copy the trained projection weights into a fresh [`Attention`] with
    /// empty scratch buffers. Used for a frozen teacher that must not drift.
    pub fn clone_frozen(&self) -> Attention {
        let max_seq_len = self.config.max_seq_len;
        let head_dim = self.config.head_dim();
        Attention {
            q_proj: Linear::new(self.q_proj.weight.clone(), self.q_proj.bias.clone()),
            k_proj: Linear::new(self.k_proj.weight.clone(), self.k_proj.bias.clone()),
            v_proj: Linear::new(self.v_proj.weight.clone(), self.v_proj.bias.clone()),
            o_proj: Linear::new(self.o_proj.weight.clone(), self.o_proj.bias.clone()),
            q_norm: self.q_norm.clone(),
            k_norm: self.k_norm.clone(),
            attn_sub_norm: self.attn_sub_norm.clone(),
            config: self.config.clone(),
            scores: RefCell::new(Vec::with_capacity(max_seq_len)),
            acc: RefCell::new(Vec::with_capacity(head_dim)),
        }
    }

    pub fn forward(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
    ) -> Tensor {
        self.forward_gpu(input, cache, layer_idx, position, None)
    }

    pub fn forward_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        self.forward_gpu_with_rope_cache(input, cache, layer_idx, 0, position, gpu, None)
    }

    /// Batched decode: `input` is `[batch, hidden_size]` (one current token per
    /// batch slot). Each row is RoPE'd at its own absolute `positions[b]`, its
    /// K/V is written into its cache slot, and it attends only to its own
    /// slot's populated positions.
    pub fn forward_batch_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        positions: &[usize],
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let slots: Vec<usize> = (0..input.shape()[0]).collect();
        self.forward_batch_slots_gpu(input, cache, layer_idx, &slots, positions, gpu, rope_cache)
    }

    /// Batched decode into explicit cache slots. `slots[b]` is the KV-cache
    /// slot for batch row `b`; `positions[b]` is that sequence's absolute
    /// position. Sequence lengths may differ across the batch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_slots_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slots: &[usize],
        positions: &[usize],
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let batch = input.shape()[0];
        debug_assert_eq!(slots.len(), batch);
        debug_assert_eq!(positions.len(), batch);
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let theta = self.config.rope_theta;

        let q = self.q_proj.forward_gpu(input, gpu);
        let k = self.k_proj.forward_gpu(input, gpu);
        let v = self.v_proj.forward_gpu(input, gpu);

        let mut q_reshaped = reshape_for_attention(&q, num_heads, head_dim);
        let mut k_reshaped = reshape_for_attention(&k, num_kv_heads, head_dim);
        let v_reshaped = reshape_for_attention(&v, num_kv_heads, head_dim);

        if let Some(ref q_norm) = self.q_norm {
            apply_qk_norm(&mut q_reshaped, q_norm, num_heads, head_dim);
        }
        if let Some(ref k_norm) = self.k_norm {
            apply_qk_norm(&mut k_reshaped, k_norm, num_kv_heads, head_dim);
        }

        if self.config.use_rope {
            apply_rotary_emb_batch(&mut q_reshaped, positions, head_dim, theta, rope_cache);
            apply_rotary_emb_batch(&mut k_reshaped, positions, head_dim, theta, rope_cache);
        }

        let max_seq_len = self.config.max_seq_len;
        let window = self.config.layer_sliding_window(layer_idx);
        let mut scores_buf = self.scores.borrow_mut();
        let mut acc_buf = self.acc.borrow_mut();
        if scores_buf.len() < max_seq_len {
            scores_buf.resize(max_seq_len, 0.0);
        }
        if acc_buf.len() < head_dim {
            acc_buf.resize(head_dim, 0.0);
        }

        let output = self.attend_batch_cached_or_bare(
            cache,
            layer_idx,
            &q_reshaped,
            &k_reshaped,
            &v_reshaped,
            slots,
            positions,
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            window,
            max_seq_len,
            &mut scores_buf,
            &mut acc_buf,
        );
        let mut reshaped = sdp_batched_output_to_hidden(&output, batch, num_heads, head_dim);
        if let Some(ref sub) = self.attn_sub_norm {
            reshaped = sub.forward_gpu(&reshaped, gpu);
        }
        self.o_proj.forward_gpu(&reshaped, gpu)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_batch_cached_or_bare(
        &self,
        mut cache: Option<&mut KvCache>,
        layer_idx: usize,
        q_reshaped: &Tensor,
        k_reshaped: &Tensor,
        v_reshaped: &Tensor,
        slots: &[usize],
        positions: &[usize],
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
        max_seq_len: usize,
        scores_buf: &mut [f32],
        acc_buf: &mut [f32],
    ) -> Tensor {
        match cache.as_mut() {
            Some(c) => {
                c.update_batch_slots(layer_idx, k_reshaped, v_reshaped, slots, positions);
                let kv_lens: Vec<usize> = slots.iter().map(|&s| c.seq_len(s)).collect();
                scaled_dot_product_attention_batched_cached_slots(
                    q_reshaped,
                    c,
                    layer_idx,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    batch,
                    slots,
                    &kv_lens,
                    window,
                    &mut scores_buf[..max_seq_len],
                    &mut acc_buf[..head_dim],
                    self.config.attn_logit_scale(),
                    self.config.attn_logit_softcap(),
                )
            }
            None => {
                let ones: Vec<usize> = vec![1; batch];
                scaled_dot_product_attention_batched(
                    q_reshaped,
                    k_reshaped,
                    v_reshaped,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    batch,
                    &ones,
                    window,
                    &mut scores_buf[..max_seq_len],
                    &mut acc_buf[..head_dim],
                    self.config.attn_logit_scale(),
                    self.config.attn_logit_softcap(),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_with_rope_cache(
        &self,
        input: &Tensor,
        mut cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let seq_len = input.shape()[0];
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();

        let q = self.q_proj.forward_gpu(input, gpu);
        let k = self.k_proj.forward_gpu(input, gpu);
        let v = self.v_proj.forward_gpu(input, gpu);

        let mut q_reshaped = reshape_for_attention(&q, num_heads, head_dim);
        let mut k_reshaped = reshape_for_attention(&k, num_kv_heads, head_dim);
        let v_reshaped = reshape_for_attention(&v, num_kv_heads, head_dim);

        if let Some(ref q_norm) = self.q_norm {
            apply_qk_norm(&mut q_reshaped, q_norm, num_heads, head_dim);
        }
        if let Some(ref k_norm) = self.k_norm {
            apply_qk_norm(&mut k_reshaped, k_norm, num_kv_heads, head_dim);
        }

        if self.config.use_rope {
            gpu_rope(
                &mut q_reshaped,
                &mut k_reshaped,
                position,
                head_dim,
                self.config.rope_theta,
                gpu,
                rope_cache,
            );
        }

        if let Some(c) = cache.as_mut() {
            c.update(layer_idx, slot, &k_reshaped, &v_reshaped, position);
        }
        let kv_seq_len = match cache.as_ref() {
            Some(c) => c.seq_len(slot).max(1),
            None => k_reshaped.shape()[1],
        };

        let window = self.config.layer_sliding_window(layer_idx);
        let kv_start = window.map_or(0, |w| kv_seq_len.saturating_sub(w));

        // Ensure scratch buffers are large enough
        let mut scores_buf = self.scores.borrow_mut();
        let mut acc_buf = self.acc.borrow_mut();
        if scores_buf.len() < kv_seq_len {
            scores_buf.resize(kv_seq_len, 0.0);
        }
        if acc_buf.len() < head_dim {
            acc_buf.resize(head_dim, 0.0);
        }

        let output = match cache.as_ref() {
            Some(c) => scaled_dot_product_attention_cached(
                &q_reshaped,
                c,
                layer_idx,
                num_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                kv_seq_len,
                kv_start,
                slot,
                position,
                &mut scores_buf[..kv_seq_len],
                &mut acc_buf[..head_dim],
                self.config.attn_logit_scale(),
                self.config.attn_logit_softcap(),
            ),
            None => scaled_dot_product_attention(
                &q_reshaped,
                &k_reshaped,
                &v_reshaped,
                num_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                kv_seq_len,
                kv_start,
                slot,
                position,
                &mut scores_buf[..kv_seq_len],
                &mut acc_buf[..head_dim],
                self.config.attn_logit_scale(),
                self.config.attn_logit_softcap(),
            ),
        };

        let mut reshaped = sdp_output_to_hidden(&output, seq_len, num_heads, head_dim);
        if let Some(ref sub) = self.attn_sub_norm {
            reshaped = sub.forward_gpu(&reshaped, gpu);
        }
        self.o_proj.forward_gpu(&reshaped, gpu)
    }
}

pub(crate) fn reshape_for_attention(tensor: &Tensor, num_heads: usize, head_dim: usize) -> Tensor {
    let seq_len = tensor.shape()[0];
    let mut result = Tensor::zeros(&[num_heads, seq_len, head_dim], DType::F32);
    let src_slice = tensor.as_f32_slice();
    let dst_slice = result.as_f32_slice_mut();

    for h in 0..num_heads {
        for pos in 0..seq_len {
            let src_base = pos * num_heads * head_dim + h * head_dim;
            let dst_base = h * seq_len * head_dim + pos * head_dim;
            dst_slice[dst_base..dst_base + head_dim]
                .copy_from_slice(&src_slice[src_base..src_base + head_dim]);
        }
    }

    result
}

/// Apply per-head RMSNorm in place to a single-token `[num_heads, head_dim]` slice.
pub(crate) fn apply_qk_norm_slice(
    x: &mut [f32],
    norm: &crate::layers::RmsNorm,
    num_heads: usize,
    head_dim: usize,
) {
    let w = norm.weight.as_f32_slice();
    let eps = norm.eps;
    for h in 0..num_heads {
        let row = &mut x[h * head_dim..(h + 1) * head_dim];
        let sum_sq = bitllm_tensor::simd::f32_dot(row, row);
        let inv_rms = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
        let w_row = &w[h * head_dim..(h + 1) * head_dim];
        if norm.one_centered {
            for j in 0..head_dim {
                row[j] = row[j] * inv_rms * (1.0 + w_row[j]);
            }
        } else {
            bitllm_tensor::simd::f32_mul_scaled_inplace(row, w_row, inv_rms);
        }
    }
}

/// Apply RoPE in place to single-token `q` (`[num_heads, head_dim]`) and `k`
/// (`[num_kv_heads, head_dim]`) slices with zero heap allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rotary_emb_single_token(
    q: &mut [f32],
    k: &mut [f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    position: usize,
    theta: f32,
    cache: Option<&RoPECache>,
) {
    let half = head_dim / 2;
    let cached = cache
        .filter(|c| {
            c.head_dim == head_dim && c.theta == theta && (position + 1) * half <= c.cos.len()
        })
        .map(|c| {
            (
                &c.cos[position * half..(position + 1) * half],
                &c.sin[position * half..(position + 1) * half],
            )
        });

    let apply = |buf: &mut [f32], heads: usize| {
        if let Some((cos_row, sin_row)) = cached {
            for h in 0..heads {
                let (lo, hi) = buf[h * head_dim..(h + 1) * head_dim].split_at_mut(half);
                for i in 0..half {
                    let c = cos_row[i];
                    let s = sin_row[i];
                    let x0 = lo[i];
                    let x1 = hi[i];
                    lo[i] = x0 * c - x1 * s;
                    hi[i] = x0 * s + x1 * c;
                }
            }
        } else {
            for h in 0..heads {
                let (lo, hi) = buf[h * head_dim..(h + 1) * head_dim].split_at_mut(half);
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                    let angle = position as f32 * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = lo[i];
                    let x1 = hi[i];
                    lo[i] = x0 * c - x1 * s;
                    hi[i] = x0 * s + x1 * c;
                }
            }
        }
    };
    apply(q, num_heads);
    apply(k, num_kv_heads);
}

/// Apply per-head RMSNorm to a reshaped `[num_heads, seq_len, head_dim]`
/// tensor (Gemma QK-norm). `norm.weight` is `[num_heads, head_dim]`.
pub(crate) fn apply_qk_norm(
    x: &mut Tensor,
    norm: &crate::layers::RmsNorm,
    num_heads: usize,
    head_dim: usize,
) {
    let seq_len = x.shape()[1];
    let w = norm.weight.as_f32_slice();
    let eps = norm.eps;
    for h in 0..num_heads {
        for pos in 0..seq_len {
            let base = h * seq_len * head_dim + pos * head_dim;
            let row: Vec<f32> = x
                .as_f32_slice()
                .iter()
                .skip(base)
                .take(head_dim)
                .copied()
                .collect();
            let mut sum_sq = 0.0f64;
            for &v in &row {
                sum_sq += (v as f64) * (v as f64);
            }
            let inv_rms = 1.0 / ((sum_sq / head_dim as f64) as f32 + eps).sqrt();
            let w_row = &w[h * head_dim..(h + 1) * head_dim];
            let gain = if norm.one_centered {
                |w: f32| 1.0 + w
            } else {
                |w: f32| w
            };
            for j in 0..head_dim {
                x.as_f32_slice_mut()[base + j] = row[j] * inv_rms * gain(w_row[j]);
            }
        }
    }
}

/// Permute a `[outer, inner, dim]` attention output into `[inner, outer * dim]`,
/// interleaving so that row `i` holds every head's vector at index `i`. A plain
/// row-major reshape of `[num_heads, seq_len, head_dim]` to `[seq_len, hidden]`
/// would instead group whole heads, scrambling the projections for `seq_len > 1`.
pub(crate) fn permute_outer_inner(
    output: &Tensor,
    outer: usize,
    inner: usize,
    dim: usize,
) -> Tensor {
    let hidden = outer * dim;
    let mut result = Tensor::zeros(&[inner, hidden], DType::F32);
    let src = output.as_f32_slice();
    let dst = result.as_f32_slice_mut();
    for o in 0..outer {
        for i in 0..inner {
            let src_base = o * inner * dim + i * dim;
            let dst_base = i * hidden + o * dim;
            dst[dst_base..dst_base + dim].copy_from_slice(&src[src_base..src_base + dim]);
        }
    }
    result
}

/// Apply [`permute_outer_inner`] to the SDPA output so it can feed `o_proj`.
pub(crate) fn sdp_output_to_hidden(
    output: &Tensor,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Tensor {
    permute_outer_inner(output, num_heads, seq_len, head_dim)
}

/// Apply [`permute_outer_inner`] to the batched decode SDPA output
/// (`[num_heads, batch, head_dim]` -> `[batch, hidden]`).
pub(crate) fn sdp_batched_output_to_hidden(
    output: &Tensor,
    batch: usize,
    num_heads: usize,
    head_dim: usize,
) -> Tensor {
    permute_outer_inner(output, num_heads, batch, head_dim)
}

pub fn apply_rotary_emb(x: &Tensor, position: usize, head_dim: usize, theta: f32) -> Tensor {
    apply_rotary_emb_with_cache(x, position, head_dim, theta, None)
}

pub fn apply_rotary_emb_with_cache(
    x: &Tensor,
    position: usize,
    head_dim: usize,
    theta: f32,
    cache: Option<&RoPECache>,
) -> Tensor {
    let seq_len = x.shape()[1];
    let num_heads = x.shape()[0];
    let half = head_dim / 2;

    let mut result = Tensor::zeros(&[num_heads, seq_len, head_dim], DType::F32);
    let x_slice = x.as_f32_slice();
    let out_slice = result.as_f32_slice_mut();

    let (cos_table, sin_table) = cache
        .filter(|c| c.head_dim == head_dim && c.theta == theta)
        .map(|c| (&c.cos[..], &c.sin[..]))
        .unwrap_or((&[], &[]));

    for h in 0..num_heads {
        for pos in 0..seq_len {
            let base = h * seq_len * head_dim + pos * head_dim;
            for i in 0..half {
                let (cos_val, sin_val) = if !cos_table.is_empty() {
                    let idx = (position + pos) * half + i;
                    (cos_table[idx], sin_table[idx])
                } else {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                    let angle = (position + pos) as f32 * freq;
                    (angle.cos(), angle.sin())
                };

                // Non-interleaved (half-split) pairing: dim `i` is rotated with
                // dim `i + half` (Llama/Gemma/Qwen/SmolLM convention).
                let idx_lo = base + i;
                let idx_hi = base + i + half;

                let x_lo = x_slice[idx_lo];
                let x_hi = x_slice[idx_hi];

                out_slice[idx_lo] = x_lo * cos_val - x_hi * sin_val;
                out_slice[idx_hi] = x_lo * sin_val + x_hi * cos_val;
            }
        }
    }

    result
}

pub fn apply_rotary_emb_inplace(
    q: &mut Tensor,
    k: &mut Tensor,
    position: usize,
    head_dim: usize,
    theta: f32,
) {
    apply_rotary_inplace_inner(q, position, head_dim, theta, None);
    apply_rotary_inplace_inner(k, position, head_dim, theta, None);
}

pub fn apply_rotary_emb_inplace_with_cache(
    q: &mut Tensor,
    k: &mut Tensor,
    position: usize,
    head_dim: usize,
    theta: f32,
    cache: Option<&RoPECache>,
) {
    apply_rotary_inplace_inner(q, position, head_dim, theta, cache);
    apply_rotary_inplace_inner(k, position, head_dim, theta, cache);
}

/// Apply RoPE to a batched `[num_heads, batch, head_dim]` tensor, using a
/// per-row absolute position.
pub fn apply_rotary_emb_batch(
    x: &mut Tensor,
    positions: &[usize],
    head_dim: usize,
    theta: f32,
    cache: Option<&RoPECache>,
) {
    let num_heads = x.shape()[0];
    let batch = x.shape()[1];
    let half = head_dim / 2;

    let (cos_table, sin_table) = cache
        .filter(|c| c.head_dim == head_dim && c.theta == theta)
        .map(|c| (&c.cos[..], &c.sin[..]))
        .unwrap_or((&[], &[]));

    let x_slice = x.as_f32_slice_mut();

    for h in 0..num_heads {
        for (b, &position) in positions.iter().enumerate() {
            let base = (h * batch + b) * head_dim;
            for i in 0..half {
                let (cos_val, sin_val) = if !cos_table.is_empty() {
                    let idx = position * half + i;
                    (cos_table[idx], sin_table[idx])
                } else {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                    let angle = position as f32 * freq;
                    (angle.cos(), angle.sin())
                };

                // Non-interleaved (half-split) pairing (Llama/Gemma/Qwen/SmolLM).
                let idx_lo = base + i;
                let idx_hi = base + i + half;

                let x_lo = x_slice[idx_lo];
                let x_hi = x_slice[idx_hi];

                x_slice[idx_lo] = x_lo * cos_val - x_hi * sin_val;
                x_slice[idx_hi] = x_lo * sin_val + x_hi * cos_val;
            }
        }
    }
}

fn apply_rotary_inplace_inner(
    x: &mut Tensor,
    position: usize,
    head_dim: usize,
    theta: f32,
    cache: Option<&RoPECache>,
) {
    let seq_len = x.shape()[1];
    let num_heads = x.shape()[0];
    let half = head_dim / 2;
    let x_slice = x.as_f32_slice_mut();

    let (cos_table, sin_table) = cache
        .filter(|c| c.head_dim == head_dim && c.theta == theta)
        .map(|c| (&c.cos[..], &c.sin[..]))
        .unwrap_or((&[], &[]));

    for h in 0..num_heads {
        for pos in 0..seq_len {
            let base = h * seq_len * head_dim + pos * head_dim;
            for i in 0..half {
                let (cos_val, sin_val) = if !cos_table.is_empty() {
                    let idx = (position + pos) * half + i;
                    (cos_table[idx], sin_table[idx])
                } else {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                    let angle = (position + pos) as f32 * freq;
                    (angle.cos(), angle.sin())
                };

                // Non-interleaved (half-split) pairing (Llama/Gemma/Qwen/SmolLM).
                let idx_lo = base + i;
                let idx_hi = base + i + half;

                let x_lo = x_slice[idx_lo];
                let x_hi = x_slice[idx_hi];

                x_slice[idx_lo] = x_lo * cos_val - x_hi * sin_val;
                x_slice[idx_hi] = x_lo * sin_val + x_hi * cos_val;
            }
        }
    }
}

fn gpu_rope(
    q: &mut Tensor,
    k: &mut Tensor,
    position: usize,
    head_dim: usize,
    theta: f32,
    gpu: Option<&GpuContext>,
    rope_cache: Option<&RoPECache>,
) {
    #[cfg(feature = "gpu")]
    if let Some(ctx) = gpu {
        if q.is_gpu() || k.is_gpu() {
            let num_heads = q.shape()[0];
            if let Ok((q_rope, k_rope)) = ctx.rope(q, k, num_heads, head_dim, position, theta) {
                *q = q_rope;
                *k = k_rope;
                return;
            }
        }
    }
    let _ = gpu;
    apply_rotary_emb_inplace_with_cache(q, k, position, head_dim, theta, rope_cache);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn test_rope_preserves_norm() {
        let head_dim = 8;
        let num_heads = 2;
        let seq_len = 4;
        let data: Vec<f32> = (0..(num_heads * seq_len * head_dim) as i32)
            .map(|i| i as f32 * 0.1)
            .collect();
        let x = Tensor::from_slice(&data, &[num_heads, seq_len, head_dim]);

        let input_norm: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();

        let result = apply_rotary_emb(&x, 0, head_dim, 10000.0);
        let output_norm: f32 = (0..result.num_elements())
            .map(|i| result.get_flat_f32(i).powi(2))
            .sum::<f32>()
            .sqrt();

        let diff = (input_norm - output_norm).abs();
        assert!(
            diff < 1e-4,
            "RoPE changed vector norm: input={}, output={}",
            input_norm,
            output_norm
        );
    }

    #[test]
    fn test_rope_different_positions_give_different_outputs() {
        let head_dim = 8;
        let num_heads = 1;
        let seq_len = 1;
        let data = vec![1.0; head_dim];
        let x = Tensor::from_slice(&data, &[num_heads, seq_len, head_dim]);

        let r0 = apply_rotary_emb(&x, 0, head_dim, 10000.0);
        let r1 = apply_rotary_emb(&x, 1, head_dim, 10000.0);

        let mut differ = false;
        for i in 0..head_dim {
            if (r0.get_flat_f32(i) - r1.get_flat_f32(i)).abs() > 1e-6 {
                differ = true;
                break;
            }
        }
        assert!(
            differ,
            "Different positions should produce different outputs"
        );
    }

    #[test]
    fn test_rope_position_zero() {
        let head_dim = 4;
        let x = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[1, 1, head_dim]);
        let result = apply_rotary_emb(&x, 0, head_dim, 10000.0);

        let freq = 1.0 / 10000.0_f32.powf(0.0);
        let angle = 0.0 * freq;
        let cos_val = angle.cos();
        let sin_val = angle.sin();

        let expected_even = 1.0 * cos_val - 0.0 * sin_val;
        let expected_odd = 1.0 * sin_val + 0.0 * cos_val;
        let diff = (result.get_flat_f32(0) - expected_even).abs()
            + (result.get_flat_f32(1) - expected_odd).abs();
        assert!(diff < 1e-6, "RoPE at position 0 failed: diff={}", diff);
    }

    #[test]
    fn test_rope_inplace_matches_outplace() {
        let head_dim = 8;
        let num_heads = 2;
        let seq_len = 3;
        let data: Vec<f32> = (0..(num_heads * seq_len * head_dim) as i32)
            .map(|i| i as f32 * 0.1)
            .collect();
        let x = Tensor::from_slice(&data, &[num_heads, seq_len, head_dim]);

        let mut q = x.clone();
        let mut k = x.clone();
        apply_rotary_emb_inplace(&mut q, &mut k, 5, head_dim, 10000.0);

        let outplace_q = apply_rotary_emb(&x, 5, head_dim, 10000.0);

        for i in 0..outplace_q.num_elements() {
            let diff = (outplace_q.get_flat_f32(i) - q.get_flat_f32(i)).abs();
            assert!(
                diff < 1e-6,
                "Inplace/outplace mismatch at {}: outplace={}, inplace={}",
                i,
                outplace_q.get_flat_f32(i),
                q.get_flat_f32(i)
            );
        }
    }

    #[test]
    fn test_attention_softcap_bounds_logits() {
        let num_heads = 1;
        let num_kv_heads = 1;
        let head_dim = 2;

        let q = Tensor::from_slice(&[1.0, 1.0], &[num_heads, 1, head_dim]);
        let k = Tensor::from_slice(&[1.0, 1.0, 2.0, 2.0], &[1, num_kv_heads, 2, head_dim]);
        let v = Tensor::from_slice(&[10.0, 20.0, 30.0, 40.0], &[1, num_kv_heads, 2, head_dim]);

        let no_cap = super::scaled_dot_product_attention_owned(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            1,
            2,
            0,
            1,
            1.0,
            0.0,
        );
        let capped = super::scaled_dot_product_attention_owned(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            1,
            2,
            0,
            1,
            1.0,
            1.0,
        );

        let no = no_cap.as_f32_slice();
        let cap = capped.as_f32_slice();
        assert!(
            no[1] > 35.0,
            "uncapped attention is dominated by the high-dot key (got {})",
            no[1]
        );
        assert!(
            cap[1] < 32.0,
            "softcap=1.0 flattens the distribution toward uniform (got {})",
            cap[1]
        );
    }

    #[test]
    fn test_attention_with_rope() {
        let config = ModelConfig::tiny_test();
        let hidden = config.hidden_size;
        let head_dim = config.head_dim();

        let attention = Attention::new(
            Linear::new(Tensor::random(&[hidden, hidden], DType::F32), None),
            Linear::new(
                Tensor::random(&[hidden, config.num_kv_heads() * head_dim], DType::F32),
                None,
            ),
            Linear::new(
                Tensor::random(&[hidden, config.num_kv_heads() * head_dim], DType::F32),
                None,
            ),
            Linear::new(Tensor::random(&[hidden, hidden], DType::F32), None),
            config.clone(),
        );

        let input = Tensor::random(&[1, hidden], DType::F32);
        let mut cache = KvCache::new(
            config.num_layers,
            1,
            config.max_seq_len,
            config.num_kv_heads(),
            head_dim,
        );

        let output = attention.forward(&input, Some(&mut cache), 0, 0);
        assert_eq!(output.shape(), &[1, hidden]);

        let output2 = attention.forward(&input, Some(&mut cache), 0, 1);
        assert_eq!(output2.shape(), &[1, hidden]);

        assert_eq!(
            cache.seq_len(0),
            0,
            "Attention does not advance cache - Model does"
        );
    }

    #[test]
    fn test_batched_attention_isolates_slots() {
        let config = ModelConfig::tiny_test();
        let hidden = config.hidden_size;
        let head_dim = config.head_dim();
        let num_kv_heads = config.num_kv_heads();

        let attention = Attention::new(
            Linear::new(Tensor::random(&[hidden, hidden], DType::F32), None),
            Linear::new(
                Tensor::random(&[hidden, num_kv_heads * head_dim], DType::F32),
                None,
            ),
            Linear::new(
                Tensor::random(&[hidden, num_kv_heads * head_dim], DType::F32),
                None,
            ),
            Linear::new(Tensor::random(&[hidden, hidden], DType::F32), None),
            config.clone(),
        );

        let batch = 3;
        let mut cache = KvCache::new(
            config.num_layers,
            batch,
            config.max_seq_len,
            num_kv_heads,
            head_dim,
        );

        // Each slot writes one token at its own position.
        for b in 0..batch {
            let input = Tensor::random(&[1, hidden], DType::F32);
            let positions = [b];
            attention.forward_batch_gpu(&input, Some(&mut cache), 0, &positions, None, None);
            cache.reserve(b, b, 1);
        }

        // Slots must have independent lengths.
        for b in 0..batch {
            assert_eq!(cache.seq_len(b), b + 1);
        }

        let next = Tensor::random(&[batch, hidden], DType::F32);
        let positions: Vec<usize> = (0..batch).map(|b| cache.seq_len(b)).collect();
        let out = attention.forward_batch_gpu(&next, Some(&mut cache), 0, &positions, None, None);
        assert_eq!(out.shape(), &[batch, hidden]);
    }
}
