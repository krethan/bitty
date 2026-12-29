//! KV cache with optional symmetric int8 (`Q8_0`-style) storage.
//!
//! Default storage is FP32 tensors laid out as
//! `[batch, num_kv_heads, max_seq_len, head_dim]`. Q8 mode keeps the same
//! token-major layout for the `i8` payloads and stores one `f32` scale per
//! Q8 block (32 dims, last block may be shorter) so decode can stream
//! `q · k_t` and `sum_t w_t * v_t` without gathering.

use crate::sdpa::{self, KvView};
use bitllm_tensor::{DType, Tensor};

/// Q8_0 block length along `head_dim`. The last block of a head may be shorter.
pub const Q8_BLOCK: usize = 32;

/// KV-cache element type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheDType {
    /// Exact FP32 keys and values (default).
    #[default]
    Fp32,
    /// Symmetric int8 with per-head, per-token, per-block scales.
    Q8,
}

impl KvCacheDType {
    /// Parse a CLI/server value (`fp32` or `q8`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "q8" | "int8" | "i8" | "q8_0" | "auto" => Ok(Self::Q8),
            other => Err(format!(
                "unknown kv-cache dtype '{other}' (expected auto, int8, fp32 or q8)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Q8 => "q8",
        }
    }
}

/// Number of Q8 blocks covering `head_dim`.
/// Runtime KV-cache quantization mode (`--kv-cache-quant`, `BITTY_KV_CACHE_QUANT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheQuant {
    /// Automatic selection (symmetric INT8).
    #[default]
    Auto,
    /// Symmetric per-block INT8 KV cache (~3.6x smaller than FP32).
    Int8,
    /// Uncompressed FP32 KV cache.
    Fp32,
}

impl KvCacheQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "int8" | "i8" | "q8" | "q8_0" => Ok(Self::Int8),
            "fp32" | "f32" => Ok(Self::Fp32),
            other => Err(format!(
                "unknown kv-cache dtype '{other}' (expected auto, int8, fp32 or q8)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Int8 => "int8",
            Self::Fp32 => "fp32",
        }
    }

    /// Resolve a CLI override, falling back to `BITTY_KV_CACHE_QUANT`.
    pub fn resolve(cli: Option<&str>) -> Result<Self, String> {
        if let Some(v) = cli.map(str::trim).filter(|s| !s.is_empty()) {
            return Self::parse(v);
        }
        match std::env::var("BITTY_KV_CACHE_QUANT") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }

    /// Minimum per-layer KV width (`num_kv_heads * head_dim`) at which `auto`
    /// enables symmetric INT8 KV cache. Smaller models (e.g. SmolLM2-135M with
    /// 3 × 64 = 192) keep their tiny KV cache in L2-resident FP32.
    pub const AUTO_INT8_KV_WIDTH: usize = 512;

    /// Resolve to the concrete storage dtype (defaults `Auto` to `Q8`).
    #[inline]
    pub fn to_dtype(self) -> KvCacheDType {
        match self {
            Self::Auto | Self::Int8 => KvCacheDType::Q8,
            Self::Fp32 => KvCacheDType::Fp32,
        }
    }

    /// Resolve to the concrete storage dtype for a given model configuration.
    #[inline]
    pub fn to_dtype_for_config(self, cfg: &crate::config::ModelConfig) -> KvCacheDType {
        match self {
            Self::Int8 => KvCacheDType::Q8,
            Self::Fp32 => KvCacheDType::Fp32,
            Self::Auto => {
                let kv_width = cfg.num_kv_heads().saturating_mul(cfg.head_dim());
                if kv_width >= Self::AUTO_INT8_KV_WIDTH {
                    KvCacheDType::Q8
                } else {
                    KvCacheDType::Fp32
                }
            }
        }
    }
}

#[inline]
pub fn q8_n_blocks(head_dim: usize) -> usize {
    head_dim.div_ceil(Q8_BLOCK)
}

/// Symmetric Q8 quantization of one contiguous head vector.
///
/// Each block stores `scale = absmax / 127` and
/// `q = clamp(round(x / scale), -127, 127)`. A zero block stores scale 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_q8_full_blocks_avx512(
    src: *const f32,
    dst: *mut i8,
    scales: *mut f32,
    full_blocks: usize,
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm512_set1_ps(-0.0);
    let lo = _mm512_set1_ps(-127.0);
    let hi = _mm512_set1_ps(127.0);
    for b in 0..full_blocks {
        let o = b * Q8_BLOCK;
        let v0 = _mm512_loadu_ps(src.add(o));
        let v1 = _mm512_loadu_ps(src.add(o + 16));
        let a0 = _mm512_andnot_ps(sign_mask, v0);
        let a1 = _mm512_andnot_ps(sign_mask, v1);
        let absmax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        if absmax == 0.0 {
            *scales.add(b) = 0.0;
            _mm256_storeu_si256(dst.add(o) as *mut __m256i, _mm256_setzero_si256());
        } else {
            *scales.add(b) = absmax / 127.0;
            let inv = _mm512_set1_ps(127.0 / absmax);
            let q0 =
                _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), lo), hi));
            let q1 =
                _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), lo), hi));
            _mm_storeu_si128(dst.add(o) as *mut __m128i, _mm512_cvtsepi32_epi8(q0));
            _mm_storeu_si128(dst.add(o + 16) as *mut __m128i, _mm512_cvtsepi32_epi8(q1));
        }
    }
}

pub fn quantize_q8_row(src: &[f32], dst: &mut [i8], scales: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(scales.len(), q8_n_blocks(src.len()));
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    let full = n / Q8_BLOCK;
    #[cfg(target_arch = "x86_64")]
    let start_b = if full > 0 && crate::sdpa::attention_avx512_enabled() {
        unsafe {
            quantize_q8_full_blocks_avx512(
                src.as_ptr(),
                dst.as_mut_ptr(),
                scales.as_mut_ptr(),
                full,
            );
        }
        full
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let start_b = 0;
    for (b, scale_out) in scales.iter_mut().enumerate().skip(start_b) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(n);
        let mut amax = 0.0f32;
        for &x in &src[start..end] {
            amax = amax.max(x.abs());
        }
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        *scale_out = scale;
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        for i in start..end {
            dst[i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Reconstruct one Q8 head vector into `dst`.
pub fn dequantize_q8_row(src: &[i8], scales: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(scales.len(), q8_n_blocks(src.len()));
    let n = src.len();
    for (b, &scale) in scales.iter().enumerate() {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(n);
        for i in start..end {
            dst[i] = src[i] as f32 * scale;
        }
    }
}

#[derive(Clone)]
struct Q8Layer {
    k: Vec<i8>,
    v: Vec<i8>,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,
}

fn copy_fp32_kv(
    src: &[f32],
    dst: &mut [f32],
    batch: usize,
    heads: usize,
    old_seq: usize,
    new_seq: usize,
    head_dim: usize,
) {
    for slot in 0..batch {
        for head in 0..heads {
            for pos in 0..old_seq {
                let src_base = ((slot * heads + head) * old_seq + pos) * head_dim;
                let dst_base = ((slot * heads + head) * new_seq + pos) * head_dim;
                dst[dst_base..dst_base + head_dim]
                    .copy_from_slice(&src[src_base..src_base + head_dim]);
            }
        }
    }
}

struct KvCopyDims {
    batch: usize,
    heads: usize,
    old_seq: usize,
    new_seq: usize,
    head_dim: usize,
    n_blocks: usize,
}

fn copy_q8_kv(src: &Q8Layer, dst: &mut Q8Layer, dims: KvCopyDims) {
    for slot in 0..dims.batch {
        for head in 0..dims.heads {
            for pos in 0..dims.old_seq {
                let src_kv = ((slot * dims.heads + head) * dims.old_seq + pos) * dims.head_dim;
                let dst_kv = ((slot * dims.heads + head) * dims.new_seq + pos) * dims.head_dim;
                dst.k[dst_kv..dst_kv + dims.head_dim]
                    .copy_from_slice(&src.k[src_kv..src_kv + dims.head_dim]);
                dst.v[dst_kv..dst_kv + dims.head_dim]
                    .copy_from_slice(&src.v[src_kv..src_kv + dims.head_dim]);
                let src_sc = ((slot * dims.heads + head) * dims.old_seq + pos) * dims.n_blocks;
                let dst_sc = ((slot * dims.heads + head) * dims.new_seq + pos) * dims.n_blocks;
                dst.k_scale[dst_sc..dst_sc + dims.n_blocks]
                    .copy_from_slice(&src.k_scale[src_sc..src_sc + dims.n_blocks]);
                dst.v_scale[dst_sc..dst_sc + dims.n_blocks]
                    .copy_from_slice(&src.v_scale[src_sc..src_sc + dims.n_blocks]);
            }
        }
    }
}

/// KV cache with a leading batch (slot) dimension.
///
/// FP32 tensors are laid out as `[batch, num_kv_heads, max_seq_len, head_dim]`.
/// Slot 0 of a batch-1 cache matches the previous single-sequence layout for
/// all positions, so single-sequence kernels can index slot 0 unchanged.
///
/// In Q8 mode the FP32 `k`/`v` tensors are empty; payloads live in packed
/// `i8` buffers with the same `[batch, kv_heads, max_seq, head_dim]` order.
pub struct KvCache {
    /// FP32 K tensors. Empty when [`Self::dtype`] is [`KvCacheDType::Q8`].
    pub k: Vec<Tensor>,
    /// FP32 V tensors. Empty when [`Self::dtype`] is [`KvCacheDType::Q8`].
    pub v: Vec<Tensor>,
    q8: Vec<Q8Layer>,
    pub batch: usize,
    pub seq_lens: Vec<usize>,
    pub dtype: KvCacheDType,
    num_layers: usize,
    num_kv_heads: usize,
    max_seq_len: usize,
    /// Hard cap from the model config. [`Self::max_seq_len`] is the currently
    /// allocated capacity and may grow up to this limit.
    seq_limit: usize,
    head_dim: usize,
    n_blocks: usize,
}

/// Initial KV allocation for long-context models. Capacity grows on demand
/// up to the config `max_seq_len` so a 4k-context 2B model does not commit
/// hundreds of MiB before the first token.
pub const INITIAL_KV_SEQ: usize = 256;

impl Clone for KvCache {
    fn clone(&self) -> Self {
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            q8: self.q8.clone(),
            batch: self.batch,
            seq_lens: self.seq_lens.clone(),
            dtype: self.dtype,
            num_layers: self.num_layers,
            num_kv_heads: self.num_kv_heads,
            max_seq_len: self.max_seq_len,
            seq_limit: self.seq_limit,
            head_dim: self.head_dim,
            n_blocks: self.n_blocks,
        }
    }
}

impl KvCache {
    pub fn new(
        num_layers: usize,
        batch: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self::with_dtype(
            num_layers,
            batch,
            max_seq_len,
            num_kv_heads,
            head_dim,
            KvCacheDType::Fp32,
        )
    }

    pub fn with_dtype(
        num_layers: usize,
        batch: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: KvCacheDType,
    ) -> Self {
        let seq_limit = max_seq_len.max(1);
        let alloc_seq = seq_limit.clamp(1, INITIAL_KV_SEQ);
        let n_blocks = q8_n_blocks(head_dim);
        let (k, v, q8) =
            Self::allocate(num_layers, batch, alloc_seq, num_kv_heads, head_dim, dtype);
        Self {
            k,
            v,
            q8,
            batch,
            seq_lens: vec![0; batch],
            dtype,
            num_layers,
            num_kv_heads,
            max_seq_len: alloc_seq,
            seq_limit,
            head_dim,
            n_blocks,
        }
    }

    fn allocate(
        num_layers: usize,
        batch: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: KvCacheDType,
    ) -> (Vec<Tensor>, Vec<Tensor>, Vec<Q8Layer>) {
        let n_blocks = q8_n_blocks(head_dim);
        match dtype {
            KvCacheDType::Fp32 => {
                let k = (0..num_layers)
                    .map(|_| {
                        Tensor::zeros(&[batch, num_kv_heads, max_seq_len, head_dim], DType::F32)
                    })
                    .collect();
                let v = (0..num_layers)
                    .map(|_| {
                        Tensor::zeros(&[batch, num_kv_heads, max_seq_len, head_dim], DType::F32)
                    })
                    .collect();
                (k, v, Vec::new())
            }
            KvCacheDType::Q8 => {
                let kv_len = batch * num_kv_heads * max_seq_len * head_dim;
                let scale_len = batch * num_kv_heads * max_seq_len * n_blocks;
                let q8 = (0..num_layers)
                    .map(|_| Q8Layer {
                        k: vec![0i8; kv_len],
                        v: vec![0i8; kv_len],
                        k_scale: vec![0.0f32; scale_len],
                        v_scale: vec![0.0f32; scale_len],
                    })
                    .collect();
                (Vec::new(), Vec::new(), q8)
            }
        }
    }

    /// Grow allocated capacity so positions `[0, needed)` fit, up to [`Self::seq_limit`].
    pub fn ensure_seq(&mut self, needed: usize) {
        if needed <= self.max_seq_len {
            return;
        }
        let mut new_seq = self.max_seq_len.max(1);
        while new_seq < needed {
            new_seq = new_seq.saturating_mul(2);
        }
        new_seq = new_seq.min(self.seq_limit).max(needed.min(self.seq_limit));
        if new_seq <= self.max_seq_len {
            return;
        }
        self.grow_to(new_seq);
    }

    fn grow_to(&mut self, new_seq: usize) {
        let old_seq = self.max_seq_len;
        let (mut k, mut v, mut q8) = Self::allocate(
            self.num_layers,
            self.batch,
            new_seq,
            self.num_kv_heads,
            self.head_dim,
            self.dtype,
        );
        match self.dtype {
            KvCacheDType::Fp32 => {
                for layer in 0..self.num_layers {
                    copy_fp32_kv(
                        self.k[layer].as_f32_slice(),
                        k[layer].as_f32_slice_mut(),
                        self.batch,
                        self.num_kv_heads,
                        old_seq,
                        new_seq,
                        self.head_dim,
                    );
                    copy_fp32_kv(
                        self.v[layer].as_f32_slice(),
                        v[layer].as_f32_slice_mut(),
                        self.batch,
                        self.num_kv_heads,
                        old_seq,
                        new_seq,
                        self.head_dim,
                    );
                }
                self.k = k;
                self.v = v;
            }
            KvCacheDType::Q8 => {
                for layer in 0..self.num_layers {
                    copy_q8_kv(
                        &self.q8[layer],
                        &mut q8[layer],
                        KvCopyDims {
                            batch: self.batch,
                            heads: self.num_kv_heads,
                            old_seq,
                            new_seq,
                            head_dim: self.head_dim,
                            n_blocks: self.n_blocks,
                        },
                    );
                }
                self.q8 = q8;
            }
        }
        self.max_seq_len = new_seq;
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Bytes occupied by K and V payloads plus Q8 scales (capacity, not used length).
    pub fn nbytes(&self) -> usize {
        match self.dtype {
            KvCacheDType::Fp32 => self.k.iter().chain(self.v.iter()).map(|t| t.nbytes()).sum(),
            KvCacheDType::Q8 => self
                .q8
                .iter()
                .map(|l| l.k.len() + l.v.len() + (l.k_scale.len() + l.v_scale.len()) * 4)
                .sum(),
        }
    }

    #[inline]
    fn kv_offset(&self, slot: usize, head: usize, pos: usize) -> usize {
        ((slot * self.num_kv_heads + head) * self.max_seq_len + pos) * self.head_dim
    }

    #[inline]
    fn scale_offset(&self, slot: usize, head: usize, pos: usize) -> usize {
        ((slot * self.num_kv_heads + head) * self.max_seq_len + pos) * self.n_blocks
    }

    /// Copy a contiguous `[num_heads, seq_len, head_dim]` block into the cache
    /// slot at `position`. `num_heads` must equal the number of KV heads.
    pub fn update(
        &mut self,
        layer_idx: usize,
        slot: usize,
        new_k: &Tensor,
        new_v: &Tensor,
        position: usize,
    ) {
        let num_heads = new_k.shape()[0];
        let seq_len = new_k.shape()[1];
        let head_dim = new_k.shape()[2];
        debug_assert_eq!(head_dim, self.head_dim);
        debug_assert_eq!(num_heads, self.num_kv_heads);

        let k_data = new_k.as_f32_slice();
        let v_data = new_v.as_f32_slice();

        match self.dtype {
            KvCacheDType::Fp32 => {
                let cache_num_kv_heads = self.k[layer_idx].shape()[1];
                let cache_seq_len = self.k[layer_idx].shape()[2];
                let cache_k = self.k[layer_idx].as_f32_slice_mut();
                let cache_v = self.v[layer_idx].as_f32_slice_mut();
                for h in 0..num_heads {
                    for pos in 0..seq_len {
                        let src_base = h * seq_len * head_dim + pos * head_dim;
                        let dst_base = (slot * cache_num_kv_heads + h) * cache_seq_len * head_dim
                            + (position + pos) * head_dim;
                        cache_k[dst_base..dst_base + head_dim]
                            .copy_from_slice(&k_data[src_base..src_base + head_dim]);
                        cache_v[dst_base..dst_base + head_dim]
                            .copy_from_slice(&v_data[src_base..src_base + head_dim]);
                    }
                }
            }
            KvCacheDType::Q8 => {
                for h in 0..num_heads {
                    for pos in 0..seq_len {
                        let src_base = h * seq_len * head_dim + pos * head_dim;
                        let dst = self.kv_offset(slot, h, position + pos);
                        let sc = self.scale_offset(slot, h, position + pos);
                        let layer = &mut self.q8[layer_idx];
                        quantize_q8_row(
                            &k_data[src_base..src_base + head_dim],
                            &mut layer.k[dst..dst + head_dim],
                            &mut layer.k_scale[sc..sc + self.n_blocks],
                        );
                        quantize_q8_row(
                            &v_data[src_base..src_base + head_dim],
                            &mut layer.v[dst..dst + head_dim],
                            &mut layer.v_scale[sc..sc + self.n_blocks],
                        );
                    }
                }
            }
        }
    }

    /// Zero-allocation single-token KV update from contiguous `[num_kv_heads, head_dim]` slices.
    pub fn update_single_token(
        &mut self,
        layer_idx: usize,
        slot: usize,
        k_data: &[f32],
        v_data: &[f32],
        position: usize,
    ) {
        let num_heads = self.num_kv_heads;
        let head_dim = self.head_dim;
        debug_assert_eq!(k_data.len(), num_heads * head_dim);
        debug_assert_eq!(v_data.len(), num_heads * head_dim);
        match self.dtype {
            KvCacheDType::Fp32 => {
                let cache_num_kv_heads = self.k[layer_idx].shape()[1];
                let cache_seq_len = self.k[layer_idx].shape()[2];
                let cache_k = self.k[layer_idx].as_f32_slice_mut();
                let cache_v = self.v[layer_idx].as_f32_slice_mut();
                for h in 0..num_heads {
                    let src_base = h * head_dim;
                    let dst_base = (slot * cache_num_kv_heads + h) * cache_seq_len * head_dim
                        + position * head_dim;
                    cache_k[dst_base..dst_base + head_dim]
                        .copy_from_slice(&k_data[src_base..src_base + head_dim]);
                    cache_v[dst_base..dst_base + head_dim]
                        .copy_from_slice(&v_data[src_base..src_base + head_dim]);
                }
            }
            KvCacheDType::Q8 => {
                let n_blocks = self.n_blocks;
                for h in 0..num_heads {
                    let src_base = h * head_dim;
                    let dst = self.kv_offset(slot, h, position);
                    let sc = self.scale_offset(slot, h, position);
                    let layer = &mut self.q8[layer_idx];
                    quantize_q8_row(
                        &k_data[src_base..src_base + head_dim],
                        &mut layer.k[dst..dst + head_dim],
                        &mut layer.k_scale[sc..sc + n_blocks],
                    );
                    quantize_q8_row(
                        &v_data[src_base..src_base + head_dim],
                        &mut layer.v[dst..dst + head_dim],
                        &mut layer.v_scale[sc..sc + n_blocks],
                    );
                }
            }
        }
    }

    /// Copy a batched block into the cache. `new_k`/`new_v` are laid out as
    /// `[num_heads, batch, head_dim]` (one current token per batch slot) and
    /// `positions` holds each slot's absolute position. Row `b` is written
    /// into cache slot `b`.
    pub fn update_batch(
        &mut self,
        layer_idx: usize,
        new_k: &Tensor,
        new_v: &Tensor,
        positions: &[usize],
    ) {
        let batch = new_k.shape()[1];
        let slots: Vec<usize> = (0..batch).collect();
        self.update_batch_slots(layer_idx, new_k, new_v, &slots, positions);
    }

    /// Like [`Self::update_batch`], writing row `i` into cache slot `slots[i]`.
    pub fn update_batch_slots(
        &mut self,
        layer_idx: usize,
        new_k: &Tensor,
        new_v: &Tensor,
        slots: &[usize],
        positions: &[usize],
    ) {
        let num_heads = new_k.shape()[0];
        let batch = new_k.shape()[1];
        let head_dim = new_k.shape()[2];
        debug_assert_eq!(head_dim, self.head_dim);
        debug_assert_eq!(slots.len(), batch);
        debug_assert_eq!(positions.len(), batch);

        let k_data = new_k.as_f32_slice();
        let v_data = new_v.as_f32_slice();

        match self.dtype {
            KvCacheDType::Fp32 => {
                let cache_num_kv_heads = self.k[layer_idx].shape()[1];
                let cache_seq_len = self.k[layer_idx].shape()[2];
                let cache_k = self.k[layer_idx].as_f32_slice_mut();
                let cache_v = self.v[layer_idx].as_f32_slice_mut();
                for (b, (&slot, &position)) in slots.iter().zip(positions.iter()).enumerate() {
                    for h in 0..num_heads {
                        let src_base = (h * batch + b) * head_dim;
                        let dst_base = (slot * cache_num_kv_heads + h) * cache_seq_len * head_dim
                            + position * head_dim;
                        cache_k[dst_base..dst_base + head_dim]
                            .copy_from_slice(&k_data[src_base..src_base + head_dim]);
                        cache_v[dst_base..dst_base + head_dim]
                            .copy_from_slice(&v_data[src_base..src_base + head_dim]);
                    }
                }
            }
            KvCacheDType::Q8 => {
                for (b, (&slot, &position)) in slots.iter().zip(positions.iter()).enumerate() {
                    for h in 0..num_heads {
                        let src_base = (h * batch + b) * head_dim;
                        let dst = self.kv_offset(slot, h, position);
                        let sc = self.scale_offset(slot, h, position);
                        let layer = &mut self.q8[layer_idx];
                        quantize_q8_row(
                            &k_data[src_base..src_base + head_dim],
                            &mut layer.k[dst..dst + head_dim],
                            &mut layer.k_scale[sc..sc + self.n_blocks],
                        );
                        quantize_q8_row(
                            &v_data[src_base..src_base + head_dim],
                            &mut layer.v[dst..dst + head_dim],
                            &mut layer.v_scale[sc..sc + self.n_blocks],
                        );
                    }
                }
            }
        }
    }

    pub fn get_kv(&self, layer_idx: usize) -> (&Tensor, &Tensor) {
        assert_eq!(
            self.dtype,
            KvCacheDType::Fp32,
            "get_kv is only valid for FP32 caches"
        );
        (&self.k[layer_idx], &self.v[layer_idx])
    }

    /// Returns references to the KV cache tensors and the number of
    /// positions actually populated for the given slot. This avoids copying
    /// the entire cache on every attention call.
    ///
    /// Only valid for FP32 caches. Q8 callers should use [`Self::kv_view`].
    pub fn get_kv_used(&self, layer_idx: usize, slot: usize) -> (&Tensor, &Tensor, usize) {
        let kv_len = self.seq_lens[slot].max(1);
        let (k, v) = self.get_kv(layer_idx);
        (k, v, kv_len)
    }

    /// Borrow this layer as an SDPA view (FP32 or Q8).
    pub fn kv_view(&self, layer_idx: usize) -> KvView<'_> {
        match self.dtype {
            KvCacheDType::Fp32 => KvView::Fp32 {
                k: self.k[layer_idx].as_f32_slice(),
                v: self.v[layer_idx].as_f32_slice(),
                kv_stride: self.max_seq_len,
                batch_layout: true,
                num_kv_heads: self.num_kv_heads,
                head_dim: self.head_dim,
            },
            KvCacheDType::Q8 => {
                let layer = &self.q8[layer_idx];
                KvView::Q8 {
                    k: &layer.k,
                    v: &layer.v,
                    k_scale: &layer.k_scale,
                    v_scale: &layer.v_scale,
                    kv_stride: self.max_seq_len,
                    num_kv_heads: self.num_kv_heads,
                    head_dim: self.head_dim,
                    n_blocks: self.n_blocks,
                }
            }
        }
    }

    /// Number of positions populated per slot.
    pub fn kv_lens(&self) -> &[usize] {
        &self.seq_lens
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        self.seq_lens[slot]
    }

    /// Mark `len` positions starting at `position` as populated for a slot.
    /// Call before running a forward so attention sees the full written range.
    pub fn reserve(&mut self, slot: usize, position: usize, len: usize) {
        self.ensure_seq(position + len);
        self.seq_lens[slot] = position + len;
    }

    pub fn clear(&mut self) {
        for s in self.seq_lens.iter_mut() {
            *s = 0;
        }
    }

    /// Reset a single slot's populated length to zero so the slot can be
    /// reused by a new sequence (continuous batching).
    pub fn clear_slot(&mut self, slot: usize) {
        self.seq_lens[slot] = 0;
    }

    /// Roll a slot's populated length back to `len` (no larger than its
    /// current length). Used by speculative decoding to discard rejected
    /// draft tokens; the stale KV rows are simply ignored and overwritten.
    ///
    /// This is O(1): only the populated-length counter changes. Attention
    /// reads `seq_lens[slot]`, so rejected positions cannot affect later
    /// logits. Works for both FP32 and Q8 storage.
    pub fn truncate(&mut self, slot: usize, len: usize) {
        self.seq_lens[slot] = len.min(self.seq_lens[slot]);
    }

    /// O(1) rollback of slot 0 to `len` populated positions.
    pub fn truncate_len(&mut self, len: usize) {
        self.truncate(0, len);
    }

    /// Bytes required to snapshot `len` positions of one slot.
    pub fn prefix_nbytes(&self, len: usize) -> usize {
        let kv = self.num_layers * self.num_kv_heads * len * self.head_dim;
        match self.dtype {
            KvCacheDType::Fp32 => kv * 2 * 4,
            KvCacheDType::Q8 => {
                let scales = self.num_layers * self.num_kv_heads * len * self.n_blocks;
                kv * 2 + scales * 2 * 4
            }
        }
    }

    /// Compact copy of K/V for positions `0..len` of `slot`.
    pub fn export_slot_prefix(&self, slot: usize, len: usize) -> KvPrefixSnapshot {
        let len = len.min(self.max_seq_len);
        let heads = self.num_kv_heads;
        let dim = self.head_dim;
        let n_blocks = self.n_blocks;
        match self.dtype {
            KvCacheDType::Fp32 => {
                let mut k = Vec::with_capacity(self.num_layers);
                let mut v = Vec::with_capacity(self.num_layers);
                for layer in 0..self.num_layers {
                    let mut lk = vec![0.0f32; heads * len * dim];
                    let mut lv = vec![0.0f32; heads * len * dim];
                    let src_k = self.k[layer].as_f32_slice();
                    let src_v = self.v[layer].as_f32_slice();
                    for h in 0..heads {
                        for pos in 0..len {
                            let src = self.kv_offset(slot, h, pos);
                            let dst = (h * len + pos) * dim;
                            lk[dst..dst + dim].copy_from_slice(&src_k[src..src + dim]);
                            lv[dst..dst + dim].copy_from_slice(&src_v[src..src + dim]);
                        }
                    }
                    k.push(lk);
                    v.push(lv);
                }
                KvPrefixSnapshot {
                    dtype: self.dtype,
                    len,
                    num_layers: self.num_layers,
                    num_kv_heads: heads,
                    head_dim: dim,
                    n_blocks,
                    fp32_k: k,
                    fp32_v: v,
                    q8_k: Vec::new(),
                    q8_v: Vec::new(),
                    q8_k_scale: Vec::new(),
                    q8_v_scale: Vec::new(),
                }
            }
            KvCacheDType::Q8 => {
                let mut k = Vec::with_capacity(self.num_layers);
                let mut v = Vec::with_capacity(self.num_layers);
                let mut ks = Vec::with_capacity(self.num_layers);
                let mut vs = Vec::with_capacity(self.num_layers);
                for layer_idx in 0..self.num_layers {
                    let layer = &self.q8[layer_idx];
                    let mut lk = vec![0i8; heads * len * dim];
                    let mut lv = vec![0i8; heads * len * dim];
                    let mut lks = vec![0.0f32; heads * len * n_blocks];
                    let mut lvs = vec![0.0f32; heads * len * n_blocks];
                    for h in 0..heads {
                        for pos in 0..len {
                            let src = self.kv_offset(slot, h, pos);
                            let dst = (h * len + pos) * dim;
                            lk[dst..dst + dim].copy_from_slice(&layer.k[src..src + dim]);
                            lv[dst..dst + dim].copy_from_slice(&layer.v[src..src + dim]);
                            let src_sc = self.scale_offset(slot, h, pos);
                            let dst_sc = (h * len + pos) * n_blocks;
                            lks[dst_sc..dst_sc + n_blocks]
                                .copy_from_slice(&layer.k_scale[src_sc..src_sc + n_blocks]);
                            lvs[dst_sc..dst_sc + n_blocks]
                                .copy_from_slice(&layer.v_scale[src_sc..src_sc + n_blocks]);
                        }
                    }
                    k.push(lk);
                    v.push(lv);
                    ks.push(lks);
                    vs.push(lvs);
                }
                KvPrefixSnapshot {
                    dtype: self.dtype,
                    len,
                    num_layers: self.num_layers,
                    num_kv_heads: heads,
                    head_dim: dim,
                    n_blocks,
                    fp32_k: Vec::new(),
                    fp32_v: Vec::new(),
                    q8_k: k,
                    q8_v: v,
                    q8_k_scale: ks,
                    q8_v_scale: vs,
                }
            }
        }
    }

    /// Restore the first `len` positions of `snap` into `slot` and mark them
    /// populated. `len` must be `<= snap.len`.
    pub fn import_slot_prefix(&mut self, slot: usize, snap: &KvPrefixSnapshot, len: usize) {
        assert_eq!(snap.dtype, self.dtype, "prefix snapshot dtype mismatch");
        assert_eq!(snap.num_layers, self.num_layers);
        assert_eq!(snap.num_kv_heads, self.num_kv_heads);
        assert_eq!(snap.head_dim, self.head_dim);
        assert!(len <= snap.len);
        assert!(len <= self.max_seq_len);
        let heads = self.num_kv_heads;
        let dim = self.head_dim;
        let n_blocks = self.n_blocks;
        let max_seq_len = self.max_seq_len;
        let kv_offset = |slot: usize, head: usize, pos: usize| {
            ((slot * heads + head) * max_seq_len + pos) * dim
        };
        let scale_offset = |slot: usize, head: usize, pos: usize| {
            ((slot * heads + head) * max_seq_len + pos) * n_blocks
        };
        match self.dtype {
            KvCacheDType::Fp32 => {
                for layer in 0..self.num_layers {
                    let dst_k = self.k[layer].as_f32_slice_mut();
                    for h in 0..heads {
                        for pos in 0..len {
                            let src = (h * snap.len + pos) * dim;
                            let dst = kv_offset(slot, h, pos);
                            dst_k[dst..dst + dim]
                                .copy_from_slice(&snap.fp32_k[layer][src..src + dim]);
                        }
                    }
                    let dst_v = self.v[layer].as_f32_slice_mut();
                    for h in 0..heads {
                        for pos in 0..len {
                            let src = (h * snap.len + pos) * dim;
                            let dst = kv_offset(slot, h, pos);
                            dst_v[dst..dst + dim]
                                .copy_from_slice(&snap.fp32_v[layer][src..src + dim]);
                        }
                    }
                }
            }
            KvCacheDType::Q8 => {
                for layer_idx in 0..self.num_layers {
                    for h in 0..heads {
                        for pos in 0..len {
                            let src = (h * snap.len + pos) * dim;
                            let dst = kv_offset(slot, h, pos);
                            let src_sc = (h * snap.len + pos) * n_blocks;
                            let dst_sc = scale_offset(slot, h, pos);
                            let layer = &mut self.q8[layer_idx];
                            layer.k[dst..dst + dim]
                                .copy_from_slice(&snap.q8_k[layer_idx][src..src + dim]);
                            layer.v[dst..dst + dim]
                                .copy_from_slice(&snap.q8_v[layer_idx][src..src + dim]);
                            layer.k_scale[dst_sc..dst_sc + n_blocks].copy_from_slice(
                                &snap.q8_k_scale[layer_idx][src_sc..src_sc + n_blocks],
                            );
                            layer.v_scale[dst_sc..dst_sc + n_blocks].copy_from_slice(
                                &snap.q8_v_scale[layer_idx][src_sc..src_sc + n_blocks],
                            );
                        }
                    }
                }
            }
        }
        self.seq_lens[slot] = len;
    }

    /// Dequantize one cached K (or V) row into `dst`. FP32 copies; Q8 reconstructs.
    pub fn dequant_row(
        &self,
        layer_idx: usize,
        slot: usize,
        head: usize,
        pos: usize,
        key: bool,
        dst: &mut [f32],
    ) {
        debug_assert_eq!(dst.len(), self.head_dim);
        match self.dtype {
            KvCacheDType::Fp32 => {
                let t = if key {
                    &self.k[layer_idx]
                } else {
                    &self.v[layer_idx]
                };
                let base = self.kv_offset(slot, head, pos);
                dst.copy_from_slice(&t.as_f32_slice()[base..base + self.head_dim]);
            }
            KvCacheDType::Q8 => {
                let layer = &self.q8[layer_idx];
                let (data, scales) = if key {
                    (&layer.k, &layer.k_scale)
                } else {
                    (&layer.v, &layer.v_scale)
                };
                let base = self.kv_offset(slot, head, pos);
                let sc = self.scale_offset(slot, head, pos);
                dequantize_q8_row(
                    &data[base..base + self.head_dim],
                    &scales[sc..sc + self.n_blocks],
                    dst,
                );
            }
        }
    }
}

/// Compact K/V snapshot of one cache slot prefix, used by the prefix cache.
#[derive(Clone)]
pub struct KvPrefixSnapshot {
    pub dtype: KvCacheDType,
    pub len: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub n_blocks: usize,
    fp32_k: Vec<Vec<f32>>,
    fp32_v: Vec<Vec<f32>>,
    q8_k: Vec<Vec<i8>>,
    q8_v: Vec<Vec<i8>>,
    q8_k_scale: Vec<Vec<f32>>,
    q8_v_scale: Vec<Vec<f32>>,
}

impl KvPrefixSnapshot {
    /// Bytes occupied by this snapshot's payloads.
    pub fn nbytes(&self) -> usize {
        match self.dtype {
            KvCacheDType::Fp32 => {
                (self.fp32_k.iter().map(|v| v.len()).sum::<usize>()
                    + self.fp32_v.iter().map(|v| v.len()).sum::<usize>())
                    * 4
            }
            KvCacheDType::Q8 => {
                self.q8_k.iter().map(|v| v.len()).sum::<usize>()
                    + self.q8_v.iter().map(|v| v.len()).sum::<usize>()
                    + (self.q8_k_scale.iter().map(|v| v.len()).sum::<usize>()
                        + self.q8_v_scale.iter().map(|v| v.len()).sum::<usize>())
                        * 4
            }
        }
    }
}

/// Uncached FP32 K/V view used when attention runs without a cache.
pub fn fp32_view_from_tensors<'a>(k: &'a Tensor, v: &'a Tensor) -> KvView<'a> {
    let batch_layout = k.shape().len() == 4;
    let kv_stride = if batch_layout {
        k.shape()[2]
    } else {
        k.shape()[1]
    };
    let num_kv_heads = if batch_layout {
        k.shape()[1]
    } else {
        k.shape()[0]
    };
    let head_dim = *k.shape().last().unwrap();
    KvView::Fp32 {
        k: k.as_f32_slice(),
        v: v.as_f32_slice(),
        kv_stride,
        batch_layout,
        num_kv_heads,
        head_dim,
    }
}

/// Uncached batched decode view: bare `[num_kv_heads, batch, head_dim]`.
pub fn fp32_batched_bare_view<'a>(k: &'a Tensor, v: &'a Tensor) -> KvView<'a> {
    KvView::Fp32 {
        k: k.as_f32_slice(),
        v: v.as_f32_slice(),
        kv_stride: k.shape()[1],
        batch_layout: false,
        num_kv_heads: k.shape()[0],
        head_dim: k.shape()[2],
    }
}

// Re-export dispatch helpers used by tests/benches.
pub use sdpa::{attention_avx2_enabled, set_force_scalar, with_scalar_attention};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_grows_on_reserve_and_preserves_prefix() {
        let mut cache = KvCache::new(1, 1, 1024, 1, 4);
        assert_eq!(cache.max_seq_len(), INITIAL_KV_SEQ);
        let mut k = Tensor::zeros(&[1, 1, 4], DType::F32);
        let mut v = Tensor::zeros(&[1, 1, 4], DType::F32);
        k.as_f32_slice_mut().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        v.as_f32_slice_mut().copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        cache.reserve(0, 0, 1);
        cache.update(0, 0, &k, &v, 0);
        cache.reserve(0, 300, 1);
        assert!(cache.max_seq_len() >= 301);
        let stored = cache.k[0].as_f32_slice();
        assert_eq!(&stored[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.seq_len(0), 301);
    }

    #[test]
    fn q8_roundtrip_reconstructs_within_scale() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.07).collect();
        let mut q = vec![0i8; 64];
        let mut scales = vec![0.0f32; 2];
        quantize_q8_row(&src, &mut q, &mut scales);
        let mut rec = vec![0.0f32; 64];
        dequantize_q8_row(&q, &scales, &mut rec);
        for i in 0..64 {
            let tol = scales[i / Q8_BLOCK].max(1e-8);
            assert!(
                (src[i] - rec[i]).abs() <= tol + 1e-6,
                "q8 roundtrip at {i}: src {} rec {} scale {}",
                src[i],
                rec[i],
                scales[i / Q8_BLOCK]
            );
        }
    }

    #[test]
    fn q8_odd_head_dim_and_zero_block() {
        let src = vec![0.0f32; 7];
        let mut q = vec![0i8; 7];
        let mut scales = vec![0.0f32; 1];
        quantize_q8_row(&src, &mut q, &mut scales);
        assert_eq!(scales[0], 0.0);
        assert!(q.iter().all(|&x| x == 0));

        let src: Vec<f32> = (0..7).map(|i| (i as f32) * 0.3 - 0.9).collect();
        quantize_q8_row(&src, &mut q, &mut scales);
        let mut rec = vec![0.0f32; 7];
        dequantize_q8_row(&q, &scales, &mut rec);
        for i in 0..7 {
            assert!((src[i] - rec[i]).abs() <= scales[0] + 1e-6);
        }
    }

    #[test]
    fn q8_cache_nbytes_smaller_than_fp32() {
        let fp32 = KvCache::new(2, 1, 128, 3, 64);
        let q8 = KvCache::with_dtype(2, 1, 128, 3, 64, KvCacheDType::Q8);
        assert!(q8.nbytes() < fp32.nbytes());
        assert!(fp32.nbytes() as f32 / q8.nbytes() as f32 > 3.0);
    }

    #[test]
    fn q8_update_and_clear_reset_length() {
        let mut cache = KvCache::with_dtype(1, 1, 8, 1, 4, KvCacheDType::Q8);
        let k = Tensor::from_slice(&[1.0, -2.0, 0.5, 0.25], &[1, 1, 4]);
        let v = Tensor::from_slice(&[0.1, 0.2, 0.3, 0.4], &[1, 1, 4]);
        cache.update(0, 0, &k, &v, 0);
        cache.reserve(0, 0, 1);
        assert_eq!(cache.seq_len(0), 1);
        let mut row = vec![0.0f32; 4];
        cache.dequant_row(0, 0, 0, 0, true, &mut row);
        assert!((row[0] - 1.0).abs() < 0.02);
        cache.clear();
        assert_eq!(cache.seq_len(0), 0);
        cache.reserve(0, 0, 1);
        cache.truncate(0, 0);
        assert_eq!(cache.seq_len(0), 0);
    }

    fn fill_positions(cache: &mut KvCache, n: usize) {
        for pos in 0..n {
            let k = Tensor::from_slice(
                &[
                    0.1 * pos as f32,
                    -0.2 * pos as f32,
                    0.3,
                    0.4 + pos as f32 * 0.01,
                ],
                &[1, 1, 4],
            );
            let v = Tensor::from_slice(&[0.5, 0.25, -0.1 * pos as f32, 0.05], &[1, 1, 4]);
            cache.update(0, 0, &k, &v, pos);
            cache.reserve(0, pos, 1);
        }
    }

    #[test]
    fn truncate_len_is_o1_and_hides_rejected_fp32_and_q8() {
        for dtype in [KvCacheDType::Fp32, KvCacheDType::Q8] {
            let mut cache = KvCache::with_dtype(1, 1, 8, 1, 4, dtype);
            fill_positions(&mut cache, 5);
            assert_eq!(cache.seq_len(0), 5);
            cache.truncate_len(3);
            assert_eq!(cache.seq_len(0), 3);
            cache.truncate_len(9);
            assert_eq!(
                cache.seq_len(0),
                3,
                "truncate must not grow the populated length"
            );
            // Overwrite the truncated tail and confirm length tracks the new write.
            let k = Tensor::from_slice(&[9.0, 8.0, 7.0, 6.0], &[1, 1, 4]);
            let v = Tensor::from_slice(&[1.0, 1.0, 1.0, 1.0], &[1, 1, 4]);
            cache.update(0, 0, &k, &v, 3);
            cache.reserve(0, 3, 1);
            assert_eq!(cache.seq_len(0), 4);
            let mut row = vec![0.0f32; 4];
            cache.dequant_row(0, 0, 0, 3, true, &mut row);
            assert!((row[0] - 9.0).abs() < 0.05);
        }
    }
}
