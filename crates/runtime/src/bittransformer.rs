use crate::attention::{
    apply_qk_norm, apply_qk_norm_slice, apply_rotary_emb_batch,
    apply_rotary_emb_inplace_with_cache, apply_rotary_emb_single_token, reshape_for_attention,
    scaled_dot_product_attention, scaled_dot_product_attention_batched,
    sdp_batched_output_to_hidden, sdp_output_to_hidden, KvCache, RoPECache,
};
use crate::bitlinear::BitLinear;
use crate::config::{Activation, ModelConfig};
use crate::layers::RmsNorm;
use crate::model::{activate_ffn, TransformerLayer};
use crate::sdpa::{
    scaled_dot_product_attention_batched_cached_slots, scaled_dot_product_attention_cached,
    scaled_dot_product_attention_cached_into,
};
use crate::GpuContext;
use bitllm_quantization::QuantConfig;
use bitllm_tensor::{DType, Tensor};
use std::cell::RefCell;

/// Reusable per-thread scratch buffers for single-token CPU decode, eliminating
/// per-layer heap allocations across all transformer layers.
#[derive(Default)]
struct DecodeScratch {
    normed: Vec<f32>,
    attn_out: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_head_out: Vec<f32>,
    up: Vec<f32>,
    gate: Vec<f32>,
    act: Vec<f32>,
    ffn_out: Vec<f32>,
    scores: Vec<f32>,
    acc: Vec<f32>,
}

thread_local! {
    static DECODE_SCRATCH: RefCell<DecodeScratch> = RefCell::new(DecodeScratch::default());
}

/// BitTransformerLayer - Transformer layer using packed ternary quantized linear layers
/// for attention projections and FFN, with FP32 norms and activations.
pub struct BitTransformerLayer {
    pub attention: BitAttention,
    pub attn_norm: RmsNorm,
    pub ffn_up: BitLinear,
    pub ffn_gate: BitLinear,
    pub ffn_down: BitLinear,
    pub ffn_norm: RmsNorm,
    /// Gemma-2 post-attention RMSNorm, applied to the attention output before
    /// the residual add. Copied from the FP32 layer at quantization time.
    pub post_attn_norm: Option<RmsNorm>,
    /// Gemma-2 post-feedforward RMSNorm, applied to the MLP output before the
    /// residual add. Copied from the FP32 layer at quantization time.
    pub post_ffn_norm: Option<RmsNorm>,
    /// BitNet b1.58 FFN sub-layer RMSNorm, applied to the activated MLP
    /// hidden state immediately before `ffn_down`. `None` unless
    /// [`ModelConfig::sub_ln`] is set. Identity (ones) weights are used when
    /// the FP32 layer has no corresponding checkpoint tensor.
    pub ffn_sub_norm: Option<RmsNorm>,
    pub config: ModelConfig,
}

/// Attention module with packed ternary quantized Q/K/V/O projections
pub struct BitAttention {
    pub q_proj: BitLinear,
    pub k_proj: BitLinear,
    pub v_proj: BitLinear,
    pub o_proj: BitLinear,
    /// Gemma-style per-head Q norm (RMSNorm over each head, applied before RoPE).
    pub q_norm: Option<RmsNorm>,
    /// Gemma-style per-head K norm (RMSNorm over each head, applied before RoPE).
    pub k_norm: Option<RmsNorm>,
    /// BitNet b1.58 attention sub-layer RMSNorm, applied to the concatenated
    /// head outputs immediately before `o_proj`.
    pub attn_sub_norm: Option<RmsNorm>,
    pub config: ModelConfig,
}

impl BitAttention {
    pub fn new(
        q_proj: BitLinear,
        k_proj: BitLinear,
        v_proj: BitLinear,
        o_proj: BitLinear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        config: ModelConfig,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            attn_sub_norm: None,
            config,
        }
    }

    pub fn forward(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
    ) -> Tensor {
        self.forward_gpu(input, cache, layer_idx, 0, position, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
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

        if seq_len == 1 && gpu.is_none() {
            let hidden_size = input.shape()[1];
            let mut attn_out = Tensor::zeros(&[1, hidden_size], DType::F32);
            DECODE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let sc = &mut *sc;
                self.forward_single_token_into(
                    input.as_f32_slice(),
                    attn_out.as_f32_slice_mut(),
                    cache,
                    layer_idx,
                    slot,
                    position,
                    rope_cache,
                    &mut sc.q_buf,
                    &mut sc.k_buf,
                    &mut sc.v_buf,
                    &mut sc.attn_head_out,
                    &mut sc.scores,
                    &mut sc.acc,
                );
            });
            return attn_out;
        }

        // Q, K, V projections using co-scheduled packed linear layers
        let mut qkv = BitLinear::forward_multi(input, &[&self.q_proj, &self.k_proj, &self.v_proj]);
        let v = qkv.pop().unwrap();
        let k = qkv.pop().unwrap();
        let q = qkv.pop().unwrap();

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
        let mut scores = vec![0.0f32; kv_seq_len];
        let mut acc = vec![0.0f32; head_dim];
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
                &mut scores,
                &mut acc,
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
                &mut scores,
                &mut acc,
                self.config.attn_logit_scale(),
                self.config.attn_logit_softcap(),
            ),
        };

        let mut hidden = sdp_output_to_hidden(&output, seq_len, num_heads, head_dim);
        if let Some(ref sub) = self.attn_sub_norm {
            hidden = sub.forward_gpu(&hidden, gpu);
        }
        self.o_proj.forward(&hidden)
    }

    /// Single-token CPU attention fast path:
    /// - Co-schedules Q+K+V with a single INT8 activation quantization and one Rayon barrier.
    /// - Writes Q/K/V directly in `[num_heads, 1, head_dim]` layout (zero reshape copy).
    /// - Reuses caller-provided `scores` and `acc` scratch buffers.
    /// - Applies optional `attn_sub_norm` in place and writes `o_proj` directly into `out`.
    #[allow(clippy::too_many_arguments)]
    fn forward_single_token_into(
        &self,
        input_slice: &[f32],
        out_slice: &mut [f32],
        mut cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        rope_cache: Option<&RoPECache>,
        q_buf: &mut Vec<f32>,
        k_buf: &mut Vec<f32>,
        v_buf: &mut Vec<f32>,
        attn_head_out: &mut Vec<f32>,
        scores: &mut Vec<f32>,
        acc: &mut Vec<f32>,
    ) {
        let hidden_size = input_slice.len();
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let q_len = num_heads * head_dim;
        let kv_len = num_kv_heads * head_dim;

        if q_buf.len() < q_len {
            q_buf.resize(q_len, 0.0);
        }
        if k_buf.len() < kv_len {
            k_buf.resize(kv_len, 0.0);
        }
        if v_buf.len() < kv_len {
            v_buf.resize(kv_len, 0.0);
        }
        if attn_head_out.len() < q_len {
            attn_head_out.resize(q_len, 0.0);
        }

        let q_slice = &mut q_buf[..q_len];
        let k_slice = &mut k_buf[..kv_len];
        let v_slice = &mut v_buf[..kv_len];

        BitLinear::forward_multi_into(
            input_slice,
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            &mut [q_slice, k_slice, v_slice],
            1,
            hidden_size,
        );

        if let Some(ref q_norm) = self.q_norm {
            apply_qk_norm_slice(q_slice, q_norm, num_heads, head_dim);
        }
        if let Some(ref k_norm) = self.k_norm {
            apply_qk_norm_slice(k_slice, k_norm, num_kv_heads, head_dim);
        }

        if self.config.use_rope {
            apply_rotary_emb_single_token(
                q_slice,
                k_slice,
                num_heads,
                num_kv_heads,
                head_dim,
                position,
                self.config.rope_theta,
                rope_cache,
            );
        }

        let head_out = &mut attn_head_out[..q_len];
        if let Some(c) = cache.as_mut() {
            c.update_single_token(layer_idx, slot, k_slice, v_slice, position);
            let kv_seq_len = c.seq_len(slot).max(1);
            let window = self.config.layer_sliding_window(layer_idx);
            let kv_start = window.map_or(0, |w| kv_seq_len.saturating_sub(w));
            scaled_dot_product_attention_cached_into(
                q_slice,
                c,
                layer_idx,
                num_heads,
                num_kv_heads,
                head_dim,
                kv_seq_len,
                kv_start,
                slot,
                position,
                self.config.attn_logit_scale(),
                self.config.attn_logit_softcap(),
                head_out,
            );
        } else {
            let q_t = Tensor::from_slice(q_slice, &[num_heads, 1, head_dim]);
            let k_t = Tensor::from_slice(k_slice, &[num_kv_heads, 1, head_dim]);
            let v_t = Tensor::from_slice(v_slice, &[num_kv_heads, 1, head_dim]);
            if scores.is_empty() {
                scores.resize(1, 0.0);
            }
            if acc.len() < head_dim {
                acc.resize(head_dim, 0.0);
            }
            let out_t = scaled_dot_product_attention(
                &q_t,
                &k_t,
                &v_t,
                num_heads,
                num_kv_heads,
                head_dim,
                1,
                1,
                0,
                slot,
                position,
                &mut scores[..1],
                &mut acc[..head_dim],
                self.config.attn_logit_scale(),
                self.config.attn_logit_softcap(),
            );
            head_out.copy_from_slice(out_t.as_f32_slice());
        }

        if let Some(ref sub) = self.attn_sub_norm {
            sub.forward_inplace(head_out, 1, q_len);
        }
        self.o_proj.forward_into(head_out, out_slice, 1, q_len);
    }

    /// Batched decode: `input` is `[batch, hidden_size]` with one current token
    /// per batch slot; each row uses its own absolute `positions[b]` and cache
    /// slot.
    pub fn forward_batch(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        positions: &[usize],
    ) -> Tensor {
        self.forward_batch_gpu(input, cache, layer_idx, positions, None)
    }

    pub fn forward_batch_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        positions: &[usize],
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let slots: Vec<usize> = (0..input.shape()[0]).collect();
        self.forward_batch_slots_gpu(input, cache, layer_idx, &slots, positions, rope_cache)
    }

    /// Batched decode into explicit cache slots with heterogeneous lengths.
    pub fn forward_batch_slots_gpu(
        &self,
        input: &Tensor,
        mut cache: Option<&mut KvCache>,
        layer_idx: usize,
        slots: &[usize],
        positions: &[usize],
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let batch = input.shape()[0];
        debug_assert_eq!(slots.len(), batch);
        debug_assert_eq!(positions.len(), batch);
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let theta = self.config.rope_theta;

        let mut qkv = BitLinear::forward_multi(input, &[&self.q_proj, &self.k_proj, &self.v_proj]);
        let v = qkv.pop().unwrap();
        let k = qkv.pop().unwrap();
        let q = qkv.pop().unwrap();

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
        let mut scores = vec![0.0f32; max_seq_len];
        let mut acc = vec![0.0f32; head_dim];

        let output = match cache.as_mut() {
            Some(c) => {
                c.update_batch_slots(layer_idx, &k_reshaped, &v_reshaped, slots, positions);
                let kv_lens: Vec<usize> = slots.iter().map(|&s| c.seq_len(s)).collect();
                scaled_dot_product_attention_batched_cached_slots(
                    &q_reshaped,
                    c,
                    layer_idx,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    batch,
                    slots,
                    &kv_lens,
                    window,
                    &mut scores,
                    &mut acc,
                    self.config.attn_logit_scale(),
                    self.config.attn_logit_softcap(),
                )
            }
            None => {
                let ones: Vec<usize> = vec![1; batch];
                scaled_dot_product_attention_batched(
                    &q_reshaped,
                    &k_reshaped,
                    &v_reshaped,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    batch,
                    &ones,
                    window,
                    &mut scores,
                    &mut acc,
                    self.config.attn_logit_scale(),
                    self.config.attn_logit_softcap(),
                )
            }
        };

        let mut hidden = sdp_batched_output_to_hidden(&output, batch, num_heads, head_dim);
        if let Some(ref sub) = self.attn_sub_norm {
            hidden = sub.forward(&hidden);
        }
        self.o_proj.forward(&hidden)
    }
}

impl BitTransformerLayer {
    pub fn new(
        attention: BitAttention,
        attn_norm: RmsNorm,
        ffn_up: BitLinear,
        ffn_gate: BitLinear,
        ffn_down: BitLinear,
        ffn_norm: RmsNorm,
        config: ModelConfig,
    ) -> Self {
        Self {
            attention,
            attn_norm,
            ffn_up,
            ffn_gate,
            ffn_down,
            ffn_norm,
            post_attn_norm: None,
            post_ffn_norm: None,
            ffn_sub_norm: None,
            config,
        }
    }

    pub fn forward(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
    ) -> Tensor {
        self.forward_gpu(input, cache, layer_idx, 0, position, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        if input.shape()[0] == 1 && gpu.is_none() {
            return self
                .forward_single_token_cpu(input, cache, layer_idx, slot, position, rope_cache);
        }

        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self
            .attention
            .forward_gpu(&normed, cache, layer_idx, slot, position, gpu, rope_cache);
        let attn_out = self.post_attn(attn_out, gpu);
        let h = gpu_add(input, &attn_out, gpu);

        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = self.ffn_forward(&normed2, gpu);
        let ffn_out = self.post_ffn(ffn_out, gpu);
        gpu_add(&h, &ffn_out, gpu)
    }

    /// Zero-allocation single-token CPU decode writing directly into `h`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_single_token_slices(
        &self,
        in_slice: &[f32],
        h: &mut [f32],
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        rope_cache: Option<&RoPECache>,
    ) {
        let hidden = in_slice.len();
        let ff_dim = self.ffn_up.weight_q.shape[0];

        DECODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let sc = &mut *sc;
            if sc.normed.len() < hidden {
                sc.normed.resize(hidden, 0.0);
            }
            if sc.attn_out.len() < hidden {
                sc.attn_out.resize(hidden, 0.0);
            }
            if sc.up.len() < ff_dim {
                sc.up.resize(ff_dim, 0.0);
            }
            if sc.gate.len() < ff_dim {
                sc.gate.resize(ff_dim, 0.0);
            }
            if sc.act.len() < ff_dim {
                sc.act.resize(ff_dim, 0.0);
            }
            if sc.ffn_out.len() < hidden {
                sc.ffn_out.resize(hidden, 0.0);
            }

            // 1. Attention block
            self.attn_norm
                .forward_slice(in_slice, &mut sc.normed[..hidden], 1, hidden);
            self.attention.forward_single_token_into(
                &sc.normed[..hidden],
                &mut sc.attn_out[..hidden],
                cache,
                layer_idx,
                slot,
                position,
                rope_cache,
                &mut sc.q_buf,
                &mut sc.k_buf,
                &mut sc.v_buf,
                &mut sc.attn_head_out,
                &mut sc.scores,
                &mut sc.acc,
            );
            if let Some(ref post) = self.post_attn_norm {
                post.forward_inplace(&mut sc.attn_out[..hidden], 1, hidden);
            }
            bitllm_tensor::simd::f32_add(in_slice, &sc.attn_out[..hidden], h);

            // 2. FFN block (co-scheduled gate + up, fused relu2 + SubLN)
            self.ffn_norm
                .forward_slice(h, &mut sc.normed[..hidden], 1, hidden);
            let act_kind = self.config.default_activation();
            let mut fused_subln_sum_sq: Option<f32> = None;
            if act_kind.is_gated() {
                BitLinear::forward_multi_into(
                    &sc.normed[..hidden],
                    &[&self.ffn_up, &self.ffn_gate],
                    &mut [&mut sc.up[..ff_dim], &mut sc.gate[..ff_dim]],
                    1,
                    hidden,
                );
                match act_kind {
                    Activation::Relu2Gated => {
                        let sum_sq = bitllm_tensor::simd::f32_relu2_mul_sum_sq(
                            &sc.gate[..ff_dim],
                            &mut sc.up[..ff_dim],
                        );
                        fused_subln_sum_sq = Some(sum_sq);
                    }
                    Activation::SiluGated => {
                        bitllm_tensor::simd::f32_silu_mul(
                            &sc.gate[..ff_dim],
                            &sc.up[..ff_dim],
                            &mut sc.act[..ff_dim],
                        );
                        sc.up[..ff_dim].copy_from_slice(&sc.act[..ff_dim]);
                    }
                    Activation::GeluGated => {
                        bitllm_tensor::simd::f32_gelu_tanh(
                            &sc.gate[..ff_dim],
                            &mut sc.act[..ff_dim],
                        );
                        for i in 0..ff_dim {
                            sc.up[i] *= sc.act[i];
                        }
                    }
                    Activation::Gelu => unreachable!(),
                }
            } else {
                self.ffn_up
                    .forward_into(&sc.normed[..hidden], &mut sc.up[..ff_dim], 1, hidden);
                bitllm_tensor::simd::f32_gelu(&sc.up[..ff_dim], &mut sc.act[..ff_dim]);
                sc.up[..ff_dim].copy_from_slice(&sc.act[..ff_dim]);
            }

            if let Some(ref sub) = self.ffn_sub_norm {
                if let Some(sum_sq) = fused_subln_sum_sq {
                    sub.forward_inplace_with_sum_sq(&mut sc.up[..ff_dim], ff_dim, sum_sq);
                } else {
                    sub.forward_inplace(&mut sc.up[..ff_dim], 1, ff_dim);
                }
            }
            self.ffn_down
                .forward_into(&sc.up[..ff_dim], &mut sc.ffn_out[..hidden], 1, ff_dim);
            if let Some(ref post) = self.post_ffn_norm {
                post.forward_inplace(&mut sc.ffn_out[..hidden], 1, hidden);
            }
            bitllm_tensor::simd::f32_add_inplace(h, &sc.ffn_out[..hidden]);
        });
    }

    fn forward_single_token_cpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let hidden = input.shape()[1];
        let mut h_tensor = Tensor::zeros(&[1, hidden], DType::F32);
        self.forward_single_token_slices(
            input.as_f32_slice(),
            h_tensor.as_f32_slice_mut(),
            cache,
            layer_idx,
            slot,
            position,
            rope_cache,
        );
        h_tensor
    }

    /// Batched decode layer forward: `input` is `[batch, hidden_size]` with one
    /// current token per batch slot.
    pub fn forward_batch_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        positions: &[usize],
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self
            .attention
            .forward_batch_gpu(&normed, cache, layer_idx, positions, rope_cache);
        let attn_out = self.post_attn(attn_out, gpu);
        let h = gpu_add(input, &attn_out, gpu);

        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = self.ffn_forward(&normed2, gpu);
        let ffn_out = self.post_ffn(ffn_out, gpu);
        gpu_add(&h, &ffn_out, gpu)
    }

    /// Batched decode into explicit cache slots. Linear projections run as a
    /// single `[batch, k] × [k, n]` matmul so quantized GEMM unpacks each
    /// weight panel once across the batch.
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
        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self
            .attention
            .forward_batch_slots_gpu(&normed, cache, layer_idx, slots, positions, rope_cache);
        let attn_out = self.post_attn(attn_out, gpu);
        let h = gpu_add(input, &attn_out, gpu);

        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = self.ffn_forward(&normed2, gpu);
        let ffn_out = self.post_ffn(ffn_out, gpu);
        gpu_add(&h, &ffn_out, gpu)
    }

    /// Create a BitTransformerLayer from an fp32 TransformerLayer by quantizing weights to packed ternary.
    pub fn from_fp32_layer(layer: &TransformerLayer) -> Self {
        Self::from_fp32_layer_q(layer, &QuantConfig::ternary())
    }

    /// Like [`from_fp32_layer`], honoring the config's outlier fraction.
    pub fn from_fp32_layer_q(layer: &TransformerLayer, config: &QuantConfig) -> Self {
        let layer_config = layer.config.clone();

        // Convert fp32 Linear layers to packed ternary BitLinear
        let q_proj = BitLinear::from_linear_with_config(&layer.attention.q_proj, config);
        let k_proj = BitLinear::from_linear_with_config(&layer.attention.k_proj, config);
        let v_proj = BitLinear::from_linear_with_config(&layer.attention.v_proj, config);
        let o_proj = BitLinear::from_linear_with_config(&layer.attention.o_proj, config);

        let mut attention = BitAttention::new(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            layer.attention.q_norm.clone(),
            layer.attention.k_norm.clone(),
            layer_config.clone(),
        );
        if layer_config.sub_ln {
            attention.attn_sub_norm =
                Some(layer.attention.attn_sub_norm.clone().unwrap_or_else(|| {
                    identity_rms_norm(layer_config.hidden_size, layer_config.norm_eps)
                }));
        }

        let ffn_up = BitLinear::from_linear_with_config(&layer.ffn_up, config);
        let ffn_gate = BitLinear::from_linear_with_config(&layer.ffn_gate, config);
        let ffn_down = BitLinear::from_linear_with_config(&layer.ffn_down, config);

        Self {
            attention,
            attn_norm: layer.attn_norm.clone(),
            ffn_up,
            ffn_gate,
            ffn_down,
            ffn_norm: layer.ffn_norm.clone(),
            post_attn_norm: layer.post_attn_norm.clone(),
            post_ffn_norm: layer.post_ffn_norm.clone(),
            ffn_sub_norm: if layer_config.sub_ln {
                Some(layer.ffn_sub_norm.clone().unwrap_or_else(|| {
                    identity_rms_norm(layer_config.ff_dim(), layer_config.norm_eps)
                }))
            } else {
                None
            },
            config: layer_config,
        }
    }

    fn ffn_forward(&self, ffn_input: &Tensor, gpu: Option<&GpuContext>) -> Tensor {
        let activated = if self.config.default_activation().is_gated() {
            let mut ug = BitLinear::forward_multi(ffn_input, &[&self.ffn_up, &self.ffn_gate]);
            let gate = ug.pop().unwrap();
            let up = ug.pop().unwrap();
            activate_ffn(&self.config, &up, Some(&gate))
        } else {
            let up = self.ffn_up.forward(ffn_input);
            activate_ffn(&self.config, &up, None)
        };
        let activated = match &self.ffn_sub_norm {
            Some(n) => n.forward_gpu(&activated, gpu),
            None => activated,
        };
        self.ffn_down.forward(&activated)
    }

    /// Apply the Gemma-2 post-attention norm (if present) to the attention output.
    fn post_attn(&self, attn_out: Tensor, gpu: Option<&GpuContext>) -> Tensor {
        match &self.post_attn_norm {
            Some(n) => n.forward_gpu(&attn_out, gpu),
            None => attn_out,
        }
    }

    /// Apply the Gemma-2 post-feedforward norm (if present) to the MLP output.
    fn post_ffn(&self, ffn_out: Tensor, gpu: Option<&GpuContext>) -> Tensor {
        match &self.post_ffn_norm {
            Some(n) => n.forward_gpu(&ffn_out, gpu),
            None => ffn_out,
        }
    }
}

fn identity_rms_norm(dim: usize, eps: f32) -> RmsNorm {
    RmsNorm::new(Tensor::ones(&[dim], DType::F32), eps)
}

#[inline]
fn gpu_add(a: &Tensor, b: &Tensor, gpu: Option<&GpuContext>) -> Tensor {
    #[cfg(feature = "gpu")]
    if let Some(ctx) = gpu {
        return ctx.add(a, b).unwrap_or_else(|_| a.add(b).unwrap());
    }
    let _ = gpu;
    a.add(b).unwrap()
}

/// Apply RoPE embeddings, delegating to GPU if available, otherwise CPU fallback.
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
        let num_heads = q.shape()[0];
        if q.is_gpu() || k.is_gpu() {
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
    use crate::config::{Activation, Architecture, NormType};
    use crate::layers::Linear;
    use crate::model::Model;
    use crate::sampler::Sampler;
    use bitllm_quantization::ternary_dequantize;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        a.as_f32_slice()
            .iter()
            .zip(b.as_f32_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn randomize_linear(linear: &mut Linear) {
        linear.weight = Tensor::random(linear.weight.shape(), DType::F32);
        if let Some(bias) = linear.bias.as_mut() {
            *bias = Tensor::random(bias.shape(), DType::F32);
        }
    }

    fn randomize_norm(norm: &mut RmsNorm) {
        // Keep gains near 1 so RMSNorm stays well-conditioned, but not exactly
        // identity — otherwise a dropped norm can hide behind a no-op.
        let n = norm.weight.num_elements();
        let data: Vec<f32> = (0..n).map(|i| 0.75 + 0.05 * (i % 7) as f32).collect();
        norm.weight = Tensor::from_slice(&data, norm.weight.shape());
        if let Some(bias) = norm.bias.as_mut() {
            let b: Vec<f32> = (0..bias.num_elements())
                .map(|i| 0.01 * ((i % 5) as f32 - 2.0))
                .collect();
            *bias = Tensor::from_slice(&b, bias.shape());
        }
    }

    fn fill_linear_pattern(linear: &mut Linear, seed: u32) {
        let n = linear.weight.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
                (x / 10000.0 - 0.5) * 0.2
            })
            .collect();
        linear.weight = Tensor::from_slice(&data, linear.weight.shape());
        if let Some(bias) = linear.bias.as_mut() {
            let b: Vec<f32> = (0..bias.num_elements())
                .map(|i| {
                    let x =
                        ((i as u32).wrapping_mul(1664525).wrapping_add(seed + 17) % 10000) as f32;
                    (x / 10000.0 - 0.5) * 0.05
                })
                .collect();
            *bias = Tensor::from_slice(&b, bias.shape());
        }
    }

    fn fill_layer_pattern(layer: &mut TransformerLayer) {
        fill_linear_pattern(&mut layer.attention.q_proj, 11);
        fill_linear_pattern(&mut layer.attention.k_proj, 13);
        fill_linear_pattern(&mut layer.attention.v_proj, 17);
        fill_linear_pattern(&mut layer.attention.o_proj, 19);
        if let Some(q) = layer.attention.q_norm.as_mut() {
            randomize_norm(q);
        }
        if let Some(k) = layer.attention.k_norm.as_mut() {
            randomize_norm(k);
        }
        fill_linear_pattern(&mut layer.ffn_up, 23);
        fill_linear_pattern(&mut layer.ffn_gate, 29);
        fill_linear_pattern(&mut layer.ffn_down, 31);
        randomize_norm(&mut layer.attn_norm);
        randomize_norm(&mut layer.ffn_norm);
        if let Some(post) = layer.post_attn_norm.as_mut() {
            randomize_norm(post);
        }
        if let Some(post) = layer.post_ffn_norm.as_mut() {
            randomize_norm(post);
        }
    }

    fn randomize_layer(layer: &mut TransformerLayer) {
        randomize_linear(&mut layer.attention.q_proj);
        randomize_linear(&mut layer.attention.k_proj);
        randomize_linear(&mut layer.attention.v_proj);
        randomize_linear(&mut layer.attention.o_proj);
        if let Some(q) = layer.attention.q_norm.as_mut() {
            randomize_norm(q);
        }
        if let Some(k) = layer.attention.k_norm.as_mut() {
            randomize_norm(k);
        }
        randomize_linear(&mut layer.ffn_up);
        randomize_linear(&mut layer.ffn_gate);
        randomize_linear(&mut layer.ffn_down);
        randomize_norm(&mut layer.attn_norm);
        randomize_norm(&mut layer.ffn_norm);
        if let Some(post) = layer.post_attn_norm.as_mut() {
            randomize_norm(post);
        }
        if let Some(post) = layer.post_ffn_norm.as_mut() {
            randomize_norm(post);
        }
    }

    fn dequant_linear(bit: &BitLinear) -> Linear {
        Linear::new(ternary_dequantize(&bit.weight_q), bit.bias.clone())
    }

    /// Rebuild an FP32 layer whose projection weights are the dequantized
    /// BitLinear weights, so a forward comparison isolates graph differences
    /// from quantization error.
    fn fp32_from_dequant(
        bit: &BitTransformerLayer,
        template: &TransformerLayer,
    ) -> TransformerLayer {
        let mut fp32 = TransformerLayer {
            attention: template.attention.clone_frozen(),
            attn_norm: bit.attn_norm.clone(),
            ffn_up: dequant_linear(&bit.ffn_up),
            ffn_gate: dequant_linear(&bit.ffn_gate),
            ffn_down: dequant_linear(&bit.ffn_down),
            ffn_norm: bit.ffn_norm.clone(),
            post_attn_norm: bit.post_attn_norm.clone(),
            post_ffn_norm: bit.post_ffn_norm.clone(),
            ffn_sub_norm: bit.ffn_sub_norm.clone(),
            config: bit.config.clone(),
        };
        fp32.attention.q_proj = dequant_linear(&bit.attention.q_proj);
        fp32.attention.k_proj = dequant_linear(&bit.attention.k_proj);
        fp32.attention.v_proj = dequant_linear(&bit.attention.v_proj);
        fp32.attention.o_proj = dequant_linear(&bit.attention.o_proj);
        fp32.attention.q_norm = bit.attention.q_norm.clone();
        fp32.attention.k_norm = bit.attention.k_norm.clone();
        fp32.attention.attn_sub_norm = bit.attention.attn_sub_norm.clone();
        fp32
    }

    fn layer_input(seq: usize, hidden: usize) -> Tensor {
        let data: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.15)
            .collect();
        Tensor::from_slice(&data, &[seq, hidden])
    }

    fn assert_quantized_matches_fp32(config: ModelConfig, label: &str) {
        let mut fp32 = TransformerLayer::new_dummy(&config);
        fill_layer_pattern(&mut fp32);
        let quant = QuantConfig::ternary().without_a8();
        let bit = BitTransformerLayer::from_fp32_layer_q(&fp32, &quant);
        let reference = fp32_from_dequant(&bit, &fp32);

        let input = layer_input(3, config.hidden_size);
        let expected = reference.forward(&input, None, 0, 0);
        let got = bit.forward(&input, None, 0, 0);
        let diff = max_abs_diff(&got, &expected);
        // Fused ternary GEMM vs FP32 dequant matmul is not bit-identical;
        // a wrong FFN activation moves the residual well above this band.
        assert!(
            diff < 5e-3,
            "{label}: quantized layer diverged from dequantized FP32 reference (max abs diff {diff})"
        );

        let mut mismatched = TransformerLayer {
            attention: reference.attention.clone_frozen(),
            attn_norm: reference.attn_norm.clone(),
            ffn_up: Linear::new(
                reference.ffn_up.weight.clone(),
                reference.ffn_up.bias.clone(),
            ),
            ffn_gate: Linear::new(
                reference.ffn_gate.weight.clone(),
                reference.ffn_gate.bias.clone(),
            ),
            ffn_down: Linear::new(
                reference.ffn_down.weight.clone(),
                reference.ffn_down.bias.clone(),
            ),
            ffn_norm: reference.ffn_norm.clone(),
            post_attn_norm: reference.post_attn_norm.clone(),
            post_ffn_norm: reference.post_ffn_norm.clone(),
            ffn_sub_norm: reference.ffn_sub_norm.clone(),
            config: reference.config.clone(),
        };
        mismatched.attention.q_proj = Linear::new(
            reference.attention.q_proj.weight.clone(),
            reference.attention.q_proj.bias.clone(),
        );
        mismatched.attention.k_proj = Linear::new(
            reference.attention.k_proj.weight.clone(),
            reference.attention.k_proj.bias.clone(),
        );
        mismatched.attention.v_proj = Linear::new(
            reference.attention.v_proj.weight.clone(),
            reference.attention.v_proj.bias.clone(),
        );
        mismatched.attention.o_proj = Linear::new(
            reference.attention.o_proj.weight.clone(),
            reference.attention.o_proj.bias.clone(),
        );
        mismatched.config.activation = match config.activation {
            Activation::SiluGated | Activation::Relu2Gated => Activation::Gelu,
            Activation::GeluGated | Activation::Gelu => Activation::SiluGated,
        };
        let wrong_out = mismatched.forward(&input, None, 0, 0);
        let wrong_diff = max_abs_diff(&got, &wrong_out);
        assert!(
            wrong_diff > diff * 10.0 && wrong_diff > 1e-2,
            "{label}: wrong FFN activation should diverge from the quantized output (match {diff}, mismatch {wrong_diff})"
        );

        let batch_in = layer_input(2, config.hidden_size);
        let positions = [0usize, 1];
        let expected_b = reference.forward_batch_gpu(&batch_in, None, 0, &positions, None, None);
        let got_b = bit.forward_batch_gpu(&batch_in, None, 0, &positions, None, None);
        let diff_b = max_abs_diff(&got_b, &expected_b);
        assert!(
            diff_b < 5e-3,
            "{label}: batched quantized layer diverged from FP32 reference (max abs diff {diff_b})"
        );
    }

    #[test]
    fn test_quantized_layer_preserves_post_ffn_norm() {
        let config = ModelConfig {
            architecture: Architecture::Gemma,
            activation: Activation::GeluGated,
            qk_norm: true,
            post_ffn_norm: true,
            one_centered_norm: true,
            sliding_window: Some(8),
            attn_logit_softcap: Some(50.0),
            ..ModelConfig::tiny_test()
        };
        let mut model = Model::new(config.clone());
        randomize_layer(&mut model.layers[0]);
        model.quantize_ternary_with_config(&QuantConfig::ternary().without_a8());

        let bit = &model.bit_layers.as_ref().unwrap()[0];
        assert!(
            bit.post_ffn_norm.is_some(),
            "quantized Gemma-2 layer must keep post_ffn_norm"
        );
        assert!(bit.attention.q_norm.is_some() && bit.attention.k_norm.is_some());
        assert!(bit.attn_norm.one_centered);
        assert!(bit.post_ffn_norm.as_ref().unwrap().one_centered);
        assert_eq!(bit.config.activation, Activation::GeluGated);
    }

    #[test]
    fn test_ffn_activation_modes_match_fp32_reference() {
        let silu = ModelConfig {
            activation: Activation::SiluGated,
            architecture: Architecture::Llama,
            ..ModelConfig::tiny_test()
        };
        assert_quantized_matches_fp32(silu, "SiLU-gated");

        let gelu_gated = ModelConfig {
            activation: Activation::GeluGated,
            architecture: Architecture::Gemma,
            qk_norm: true,
            one_centered_norm: true,
            post_ffn_norm: true,
            ..ModelConfig::tiny_test()
        };
        assert_quantized_matches_fp32(gelu_gated, "GELU-gated + post_ffn_norm");

        let gelu = ModelConfig {
            activation: Activation::Gelu,
            architecture: Architecture::Gpt2,
            norm_type: NormType::LayerNorm,
            use_rope: false,
            position_embeddings: Some(128),
            ..ModelConfig::tiny_test()
        };
        assert_quantized_matches_fp32(gelu.clone(), "plain GELU / GPT-2");

        let mut gpt2 = TransformerLayer::new_dummy(&gelu);
        fill_layer_pattern(&mut gpt2);
        let hidden = gelu.hidden_size;
        fill_linear_pattern(&mut gpt2.attention.q_proj, 41);
        fill_linear_pattern(&mut gpt2.attention.k_proj, 43);
        fill_linear_pattern(&mut gpt2.attention.v_proj, 47);
        fill_linear_pattern(&mut gpt2.attention.o_proj, 53);
        fill_linear_pattern(&mut gpt2.ffn_up, 59);
        fill_linear_pattern(&mut gpt2.ffn_down, 61);
        gpt2.attention.q_proj.bias = Some(Tensor::from_slice(&vec![0.01f32; hidden], &[hidden]));
        gpt2.attention.k_proj.bias = Some(Tensor::from_slice(&vec![-0.02f32; hidden], &[hidden]));
        gpt2.attention.v_proj.bias = Some(Tensor::from_slice(&vec![0.015f32; hidden], &[hidden]));
        gpt2.attention.o_proj.bias = Some(Tensor::from_slice(&vec![-0.01f32; hidden], &[hidden]));
        gpt2.ffn_up.bias = Some(Tensor::from_slice(
            &vec![0.02f32; gelu.ff_dim()],
            &[gelu.ff_dim()],
        ));
        gpt2.ffn_down.bias = Some(Tensor::from_slice(&vec![-0.015f32; hidden], &[hidden]));
        let quant = QuantConfig::ternary().without_a8();
        let bit = BitTransformerLayer::from_fp32_layer_q(&gpt2, &quant);
        let reference = fp32_from_dequant(&bit, &gpt2);
        let input = layer_input(3, hidden);
        let expected = reference.forward(&input, None, 0, 0);
        let got = bit.forward(&input, None, 0, 0);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 5e-3,
            "plain GELU / GPT-2 with biases: quantized layer diverged from dequantized FP32 reference (max abs diff {diff})"
        );
    }

    #[test]
    fn test_q4_quantized_layer_matches_fp32_reference() {
        let config = ModelConfig {
            activation: Activation::GeluGated,
            architecture: Architecture::Gemma,
            qk_norm: true,
            post_ffn_norm: true,
            one_centered_norm: true,
            ..ModelConfig::tiny_test()
        };
        let mut fp32 = TransformerLayer::new_dummy(&config);
        fill_layer_pattern(&mut fp32);
        let quant = QuantConfig::q4_grouped(8).without_a8();
        let bit = BitTransformerLayer::from_fp32_layer_q(&fp32, &quant);
        assert!(bit.post_ffn_norm.is_some());
        let reference = fp32_from_dequant(&bit, &fp32);
        let input = layer_input(2, config.hidden_size);
        let expected = reference.forward(&input, None, 0, 0);
        let got = bit.forward(&input, None, 0, 0);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 5e-3,
            "Q4 quantized Gemma-style layer diverged from dequantized FP32 reference (max abs diff {diff})"
        );
    }

    #[test]
    fn test_quantized_layer_applies_projection_bias() {
        let hidden = ModelConfig::tiny_test().hidden_size;
        let mut fp32 = TransformerLayer::new_dummy(&ModelConfig::tiny_test());
        fill_layer_pattern(&mut fp32);
        let bias = |n: usize| {
            let data: Vec<f32> = (0..n).map(|i| 0.05 * ((i % 7) as f32 - 3.0)).collect();
            Tensor::from_slice(&data, &[n])
        };
        fp32.attention.q_proj.bias = Some(bias(hidden));
        fp32.ffn_up.bias = Some(bias(fp32.config.ff_dim()));
        fp32.ffn_down.bias = Some(bias(hidden));

        let quant = QuantConfig::ternary().without_a8();
        let bit = BitTransformerLayer::from_fp32_layer_q(&fp32, &quant);
        assert!(bit.attention.q_proj.bias.is_some());
        assert!(bit.ffn_up.bias.is_some());
        assert!(bit.ffn_down.bias.is_some());

        let reference = fp32_from_dequant(&bit, &fp32);
        let input = layer_input(2, hidden);
        let expected = reference.forward(&input, None, 0, 0);
        let got = bit.forward(&input, None, 0, 0);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 5e-3,
            "quantized layer dropped or mis-broadcast projection bias (max abs diff {diff})"
        );

        let mut no_bias = fp32_from_dequant(&bit, &fp32);
        no_bias.attention.q_proj.bias = None;
        no_bias.ffn_up.bias = None;
        no_bias.ffn_down.bias = None;
        let dropped = max_abs_diff(&got, &no_bias.forward(&input, None, 0, 0));
        assert!(
            dropped > diff * 10.0 && dropped > 1e-2,
            "projection bias must change the quantized output (match {diff}, dropped {dropped})"
        );
    }

    #[test]
    fn test_sub_ln_does_not_collapse_near_unit_rms() {
        // The previous SubLN formula `x - RMSNorm(x)` collapses toward zero
        // whenever RMS(x) ≈ 1. BitNet b1.58 SubLN is an extra RMSNorm before
        // o_proj / down_proj, so a unit-RMS residual must stay O(1).
        let hidden = 8;
        let data: Vec<f32> = (0..hidden)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let input = Tensor::from_slice(&data, &[1, hidden]);
        let rms = {
            let mean_sq: f32 = data.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            mean_sq.sqrt()
        };
        assert!((rms - 1.0).abs() < 1e-6, "fixture must have RMS ≈ 1");

        let norm = RmsNorm::new(Tensor::ones(&[hidden], DType::F32), 1e-5);
        let collapsed = input.sub(&norm.forward(&input)).unwrap();
        let collapsed_rms = {
            let s = collapsed.as_f32_slice();
            (s.iter().map(|v| v * v).sum::<f32>() / hidden as f32).sqrt()
        };
        assert!(
            collapsed_rms < 1e-4,
            "sanity: x - RMSNorm(x) collapses at RMS ≈ 1 (got {collapsed_rms})"
        );

        let kept = norm.forward(&input);
        let kept_rms = {
            let s = kept.as_f32_slice();
            (s.iter().map(|v| v * v).sum::<f32>() / hidden as f32).sqrt()
        };
        assert!(
            kept_rms > 0.9,
            "BitNet SubLN (RMSNorm) must keep unit-RMS activations, got {kept_rms}"
        );
    }

    #[test]
    fn test_sub_ln_applies_extra_norms_before_output_projections() {
        let config = ModelConfig {
            sub_ln: true,
            ..ModelConfig::tiny_test()
        };
        let mut fp32 = TransformerLayer::new_dummy(&config);
        randomize_layer(&mut fp32);
        let quant = QuantConfig::ternary().without_a8();
        let bit = BitTransformerLayer::from_fp32_layer_q(&fp32, &quant);

        assert!(
            bit.attention.attn_sub_norm.is_some(),
            "sub_ln must install attn_sub_norm before o_proj"
        );
        assert!(
            bit.ffn_sub_norm.is_some(),
            "sub_ln must install ffn_sub_norm before down_proj"
        );
        assert_eq!(
            bit.ffn_sub_norm.as_ref().unwrap().weight.shape(),
            &[config.ff_dim()]
        );

        // Pre-norms stay in the graph: a SubLN layer is not `x - RMSNorm(x)`.
        let input = layer_input(2, config.hidden_size);
        let with_sub = bit.forward(&input, None, 0, 0);

        let mut without = BitTransformerLayer::from_fp32_layer_q(&fp32, &quant);
        without.attention.attn_sub_norm = None;
        without.ffn_sub_norm = None;
        let without_sub = without.forward(&input, None, 0, 0);
        let diff = max_abs_diff(&with_sub, &without_sub);
        assert!(
            diff > 1e-3,
            "enabling SubLN must change the layer output (diff {diff})"
        );

        // Manual reference: same quantized projections, extra RMSNorm before
        // o_proj and down_proj, pre-norms unchanged.
        let normed = bit.attn_norm.forward(&input);
        let attn_out = {
            // Re-run attention without the sub-norm, then apply it by hand.
            let mut attn = BitAttention::new(
                BitLinear::from_quantized(
                    bit.attention.q_proj.weight_q.clone(),
                    bit.attention.q_proj.scale.clone(),
                    bit.attention.q_proj.bias.clone(),
                ),
                BitLinear::from_quantized(
                    bit.attention.k_proj.weight_q.clone(),
                    bit.attention.k_proj.scale.clone(),
                    bit.attention.k_proj.bias.clone(),
                ),
                BitLinear::from_quantized(
                    bit.attention.v_proj.weight_q.clone(),
                    bit.attention.v_proj.scale.clone(),
                    bit.attention.v_proj.bias.clone(),
                ),
                BitLinear::from_quantized(
                    bit.attention.o_proj.weight_q.clone(),
                    bit.attention.o_proj.scale.clone(),
                    bit.attention.o_proj.bias.clone(),
                ),
                bit.attention.q_norm.clone(),
                bit.attention.k_norm.clone(),
                bit.config.clone(),
            );
            attn.q_proj.a8 = bit.attention.q_proj.a8;
            attn.k_proj.a8 = bit.attention.k_proj.a8;
            attn.v_proj.a8 = bit.attention.v_proj.a8;
            attn.o_proj.a8 = bit.attention.o_proj.a8;
            let raw = attn.forward(&normed, None, 0, 0);
            attn.attn_sub_norm = bit.attention.attn_sub_norm.clone();
            let with = attn.forward(&normed, None, 0, 0);
            let delta = max_abs_diff(&raw, &with);
            assert!(
                delta > 1e-4,
                "attn_sub_norm before o_proj must change the attention output"
            );
            with
        };
        let mut h = input.clone();
        h.add_assign(&attn_out).unwrap();
        let ffn_in = bit.ffn_norm.forward(&h);
        let up = bit.ffn_up.forward(&ffn_in);
        let gate = bit.ffn_gate.forward(&ffn_in);
        let activated = activate_ffn(&bit.config, &up, Some(&gate));
        let sub = bit.ffn_sub_norm.as_ref().unwrap().forward(&activated);
        let ffn_out = bit.ffn_down.forward(&sub);
        let mut expected = h;
        expected.add_assign(&ffn_out).unwrap();

        let diff = max_abs_diff(&with_sub, &expected);
        assert!(
            diff < 5e-3,
            "SubLN layer forward must match RMSNorm-before-o_proj/down_proj reference (diff {diff})"
        );
    }

    #[test]
    fn test_sub_ln_layer_forward_and_generate() {
        // Quantized model with SubLN enabled must generate through both the
        // single-sequence and batched paths.
        let config = ModelConfig {
            sub_ln: true,
            ..ModelConfig::tiny_test()
        };
        let mut model = Model::new(config.clone());
        model.quantize_ternary();

        let layers = model.bit_layers.as_ref().unwrap();
        assert_eq!(layers.len(), config.num_layers);
        assert!(
            layers
                .iter()
                .all(|l| l.attention.attn_sub_norm.is_some() && l.ffn_sub_norm.is_some()),
            "every quantized layer should carry BitNet SubLN norms when config.sub_ln"
        );

        let sampler = Sampler::greedy();
        let gen = model.generate(&[0, 1, 2], 5, &sampler);
        assert_eq!(gen.len(), 5);

        model.clear_cache();
        let p = [vec![0u32, 1], vec![2u32, 3]];
        let refs: Vec<&[u32]> = p.iter().map(|v| v.as_slice()).collect();
        let out = model.generate_batch(&refs, 4, &sampler, None);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 4);
        assert_eq!(out[1].len(), 4);
    }
}
