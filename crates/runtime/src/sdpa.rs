//! Scaled dot-product attention kernels (decode and causal prefill).
//!
//! Hot loops dispatch to AVX-512, AVX2+FMA, or NEON when the CPU supports
//! them. Scalar fallbacks stay available, and `BITTY_FORCE_SCALAR=1` keeps
//! the scalar path on the same binary. Softmax is the existing numerically
//! stable max-subtracted form and reuses `fast_exp256` (with the overflow
//! clamp) through [`bitllm_tensor::simd`].

use crate::kv_cache::{fp32_batched_bare_view, fp32_view_from_tensors, KvCache, Q8_BLOCK};
use bitllm_tensor::simd;
use bitllm_tensor::{DType, Tensor};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
#[path = "sdpa_avx2.rs"]
mod avx2;
#[cfg(target_arch = "x86_64")]
#[path = "sdpa_avx512.rs"]
mod avx512;
#[cfg(target_arch = "aarch64")]
#[path = "sdpa_neon.rs"]
mod neon;

use std::cell::Cell;

thread_local! {
    static FORCE_SCALAR: Cell<bool> = const { Cell::new(false) };
}

/// Force scalar attention kernels on this thread. Used by parity tests and
/// microbenchmarks that compare AVX2 vs scalar on the same binary.
pub fn set_force_scalar(force: bool) {
    FORCE_SCALAR.with(|c| c.set(force));
}

/// True when this CPU can run the AVX2+FMA attention kernels.
#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    bitllm_quantization::simd::cpu_has_avx2_fma()
}

/// True when this CPU can run the AVX-512 attention kernels.
#[inline]
pub fn cpu_has_avx512() -> bool {
    bitllm_quantization::simd::cpu_has_avx512()
}

fn force_scalar_env() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("BITTY_FORCE_SCALAR").is_some())
}

fn attention_backend() -> bitllm_quantization::SimdBackend {
    if FORCE_SCALAR.with(|c| c.get()) || force_scalar_env() {
        return bitllm_quantization::SimdBackend::Scalar;
    }
    bitllm_quantization::simd_backend()
}

/// Name of the active attention SIMD backend.
#[inline]
pub fn attention_simd_backend_name() -> &'static str {
    attention_backend().as_str()
}

/// True when the AVX2 attention kernels should run for this call.
///
/// Set `BITTY_FORCE_SCALAR=1` to keep the scalar path.
#[inline]
pub fn attention_avx2_enabled() -> bool {
    attention_backend() == bitllm_quantization::SimdBackend::Avx2
}

/// True when the AVX-512 attention kernels should run for this call.
#[inline]
pub fn attention_avx512_enabled() -> bool {
    attention_backend() == bitllm_quantization::SimdBackend::Avx512
}

/// True when the NEON attention kernels should run for this call.
#[inline]
pub fn attention_neon_enabled() -> bool {
    attention_backend() == bitllm_quantization::SimdBackend::Neon
}

/// True when any SIMD attention backend is active.
#[inline]
pub fn attention_simd_enabled() -> bool {
    attention_backend() != bitllm_quantization::SimdBackend::Scalar
}

/// Run `f` with scalar attention kernels on this thread, then restore the flag.
pub fn with_scalar_attention<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_SCALAR.with(|c| c.get());
    set_force_scalar(true);
    let out = f();
    set_force_scalar(prev);
    out
}

/// Borrowed K/V storage for one layer.
#[derive(Clone, Copy)]
pub enum KvView<'a> {
    Fp32 {
        k: &'a [f32],
        v: &'a [f32],
        kv_stride: usize,
        batch_layout: bool,
        num_kv_heads: usize,
        head_dim: usize,
    },
    Q8 {
        k: &'a [i8],
        v: &'a [i8],
        k_scale: &'a [f32],
        v_scale: &'a [f32],
        kv_stride: usize,
        num_kv_heads: usize,
        head_dim: usize,
        n_blocks: usize,
    },
}

impl<'a> KvView<'a> {
    fn kv_stride(self) -> usize {
        match self {
            Self::Fp32 { kv_stride, .. } | Self::Q8 { kv_stride, .. } => kv_stride,
        }
    }

    fn batch_layout(self) -> bool {
        match self {
            Self::Fp32 { batch_layout, .. } => batch_layout,
            Self::Q8 { .. } => true,
        }
    }
}

/// Apply logit soft-capping `cap * tanh(score / cap)` when `softcap > 0`.
#[inline]
pub(crate) fn scale_softcap(score: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (score / softcap).tanh()
    } else {
        score
    }
}

#[inline]
fn f32_dot(q: &[f32], k: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if attention_avx512_enabled() {
            return unsafe { avx512::f32_dot(q.as_ptr(), k.as_ptr(), q.len()) };
        }
        if attention_avx2_enabled() {
            return unsafe { avx2::f32_dot(q.as_ptr(), k.as_ptr(), q.len()) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if attention_neon_enabled() {
        return unsafe { neon::f32_dot(q.as_ptr(), k.as_ptr(), q.len()) };
    }
    q.iter().zip(k.iter()).map(|(a, b)| a * b).sum()
}

#[inline]
fn q8_dot(q: &[f32], k: &[i8], scales: &[f32], n_blocks: usize) -> f32 {
    debug_assert_eq!(q.len(), k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if attention_avx512_enabled() {
            return unsafe {
                avx512::q8_dot(q.as_ptr(), k.as_ptr(), scales.as_ptr(), q.len(), n_blocks)
            };
        }
        if attention_avx2_enabled() {
            return unsafe {
                avx2::q8_dot(q.as_ptr(), k.as_ptr(), scales.as_ptr(), q.len(), n_blocks)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if attention_neon_enabled() {
        return unsafe { neon::q8_dot(q.as_ptr(), k.as_ptr(), scales.as_ptr(), q.len(), n_blocks) };
    }
    q8_dot_scalar(q, k, scales, n_blocks)
}

fn q8_dot_scalar(q: &[f32], k: &[i8], scales: &[f32], n_blocks: usize) -> f32 {
    let head_dim = q.len();
    let mut total = 0.0f32;
    for (b, &scale) in scales.iter().enumerate().take(n_blocks) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(head_dim);
        let mut block = 0.0f32;
        for i in start..end {
            block += q[i] * (k[i] as f32);
        }
        total += block * scale;
    }
    total
}

#[inline]
fn f32_axpy(v: &[f32], scale: f32, acc: &mut [f32]) {
    debug_assert_eq!(v.len(), acc.len());
    #[cfg(target_arch = "x86_64")]
    {
        if attention_avx512_enabled() {
            unsafe { avx512::f32_axpy(v.as_ptr(), scale, acc.as_mut_ptr(), v.len()) };
            return;
        }
        if attention_avx2_enabled() {
            unsafe { avx2::f32_axpy(v.as_ptr(), scale, acc.as_mut_ptr(), v.len()) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if attention_neon_enabled() {
        unsafe { neon::f32_axpy(v.as_ptr(), scale, acc.as_mut_ptr(), v.len()) };
        return;
    }
    for i in 0..v.len() {
        acc[i] += v[i] * scale;
    }
}

#[inline]
fn q8_axpy(v: &[i8], scales: &[f32], prob: f32, acc: &mut [f32], n_blocks: usize) {
    debug_assert_eq!(v.len(), acc.len());
    #[cfg(target_arch = "x86_64")]
    {
        if attention_avx512_enabled() {
            unsafe {
                avx512::q8_axpy(
                    v.as_ptr(),
                    scales.as_ptr(),
                    prob,
                    acc.as_mut_ptr(),
                    v.len(),
                    n_blocks,
                )
            };
            return;
        }
        if attention_avx2_enabled() {
            unsafe {
                avx2::q8_axpy(
                    v.as_ptr(),
                    scales.as_ptr(),
                    prob,
                    acc.as_mut_ptr(),
                    v.len(),
                    n_blocks,
                )
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if attention_neon_enabled() {
        unsafe {
            neon::q8_axpy(
                v.as_ptr(),
                scales.as_ptr(),
                prob,
                acc.as_mut_ptr(),
                v.len(),
                n_blocks,
            )
        };
        return;
    }
    q8_axpy_scalar(v, scales, prob, acc, n_blocks);
}

fn q8_axpy_scalar(v: &[i8], scales: &[f32], prob: f32, acc: &mut [f32], n_blocks: usize) {
    let head_dim = v.len();
    for (b, &block_scale) in scales.iter().enumerate().take(n_blocks) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(head_dim);
        let scale = prob * block_scale;
        for i in start..end {
            acc[i] += (v[i] as f32) * scale;
        }
    }
}

fn softmax_inplace(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let max_val = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    simd::f32_add_scalar_inplace(scores, -max_val);
    simd::f32_exp_inplace(scores);
    let sum_exp = simd::f32_sum(scores);
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    simd::f32_scale_inplace(scores, inv);
}

fn should_parallel_heads(num_heads: usize, seq_len: usize, kv_len: usize, head_dim: usize) -> bool {
    // Rayon split only pays off once each head scans a long KV cache.
    num_heads >= 4
        && kv_len >= 512
        && rayon::current_num_threads() > 1
        && seq_len
            .saturating_mul(kv_len)
            .saturating_mul(head_dim)
            .saturating_mul(num_heads)
            >= 32_768
}

thread_local! {
    static SCORES_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static ACC_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_scratch<R>(
    kv_len: usize,
    head_dim: usize,
    f: impl FnOnce(&mut [f32], &mut [f32]) -> R,
) -> R {
    SCORES_SCRATCH.with(|s| {
        ACC_SCRATCH.with(|a| {
            let mut scores = s.borrow_mut();
            let mut acc = a.borrow_mut();
            if scores.len() < kv_len {
                scores.resize(kv_len, 0.0);
            }
            if acc.len() < head_dim {
                acc.resize(head_dim, 0.0);
            }
            f(&mut scores[..kv_len], &mut acc[..head_dim])
        })
    })
}

struct HeadJob<'a> {
    q: &'a [f32],
    kv: KvView<'a>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_seq_len: usize,
    kv_start: usize,
    slot: usize,
    position: usize,
    attn_scale: f32,
    softcap: f32,
    q_seq_stride: usize,
    q_head_stride: usize,
}

fn attend_head(job: &HeadJob<'_>, h: usize, scores: &mut [f32], acc: &mut [f32], out: &mut [f32]) {
    let kv_groups = job.num_heads / job.num_kv_heads;
    let kv_h = h / kv_groups;
    // `kv_start` is computed from the last query of this call. Prefill must
    // still apply the sliding window per query position: token t attends to
    // keys in `[max(0, t+1-window), t]`, not a single suffix of the full KV.
    let window = if job.kv_start == 0 {
        None
    } else {
        Some(job.kv_seq_len.saturating_sub(job.kv_start).max(1))
    };
    let batch_layout = job.kv.batch_layout();
    let kv_stride = job.kv.kv_stride();
    let head_dim = job.head_dim;

    for pos_q in 0..job.seq_len {
        let q_base = h * job.q_head_stride + pos_q * job.q_seq_stride;
        let q_row = &job.q[q_base..q_base + head_dim];

        let max_k = if batch_layout {
            job.position + pos_q
        } else {
            pos_q
        };
        let k_end = (max_k + 1).min(job.kv_seq_len);
        let k_start = match window {
            Some(w) => k_end.saturating_sub(w),
            None => 0,
        };
        let attn_len = k_end.saturating_sub(k_start);

        let out_base = pos_q * head_dim;
        let out_row = &mut out[out_base..out_base + head_dim];
        if attn_len == 0 {
            out_row.fill(0.0);
            continue;
        }
        let mut fast_done = false;
        if let KvView::Q8 {
            k,
            v,
            k_scale,
            v_scale,
            num_kv_heads,
            n_blocks,
            ..
        } = job.kv
        {
            let head_base = (job.slot * num_kv_heads + kv_h) * kv_stride * head_dim;
            let scale_base = (job.slot * num_kv_heads + kv_h) * kv_stride * n_blocks;
            let k_ptr = unsafe { k.as_ptr().add(head_base + k_start * head_dim) };
            let ks_ptr = unsafe { k_scale.as_ptr().add(scale_base + k_start * n_blocks) };
            let v_ptr = unsafe { v.as_ptr().add(head_base + k_start * head_dim) };
            let vs_ptr = unsafe { v_scale.as_ptr().add(scale_base + k_start * n_blocks) };
            #[cfg(target_arch = "x86_64")]
            if attention_avx512_enabled() {
                unsafe {
                    avx512::q8_qk_group(
                        q_row.as_ptr(),
                        head_dim,
                        1,
                        k_ptr,
                        ks_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        job.attn_scale,
                        job.softcap,
                        scores.as_mut_ptr(),
                    );
                }
                softmax_inplace(&mut scores[..attn_len]);
                out_row.fill(0.0);
                unsafe {
                    avx512::q8_pv_group(
                        scores.as_ptr(),
                        1,
                        v_ptr,
                        vs_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        out_row.as_mut_ptr(),
                    );
                }
                fast_done = true;
            } else if attention_avx2_enabled() {
                unsafe {
                    avx2::q8_qk_group(
                        q_row.as_ptr(),
                        head_dim,
                        1,
                        k_ptr,
                        ks_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        job.attn_scale,
                        job.softcap,
                        scores.as_mut_ptr(),
                    );
                }
                softmax_inplace(&mut scores[..attn_len]);
                out_row.fill(0.0);
                unsafe {
                    avx2::q8_pv_group(
                        scores.as_ptr(),
                        1,
                        v_ptr,
                        vs_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        out_row.as_mut_ptr(),
                    );
                }
                fast_done = true;
            }
            #[cfg(target_arch = "aarch64")]
            if attention_neon_enabled() {
                unsafe {
                    neon::q8_qk_group(
                        q_row.as_ptr(),
                        head_dim,
                        1,
                        k_ptr,
                        ks_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        job.attn_scale,
                        job.softcap,
                        scores.as_mut_ptr(),
                    );
                }
                softmax_inplace(&mut scores[..attn_len]);
                out_row.fill(0.0);
                unsafe {
                    neon::q8_pv_group(
                        scores.as_ptr(),
                        1,
                        v_ptr,
                        vs_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        out_row.as_mut_ptr(),
                    );
                }
                fast_done = true;
            }
        }
        if !fast_done {
            for (t, s) in scores.iter_mut().enumerate().take(attn_len) {
                let pos_k = k_start + t;
                let dot = qk_dot(job.kv, job.slot, kv_h, pos_k, q_row, kv_stride, head_dim);
                *s = scale_softcap(dot * job.attn_scale, job.softcap);
            }
            softmax_inplace(&mut scores[..attn_len]);
            acc[..head_dim].fill(0.0);
            for (t, &score) in scores[..attn_len].iter().enumerate() {
                let pos_k = k_start + t;
                v_axpy(
                    job.kv, job.slot, kv_h, pos_k, score, acc, kv_stride, head_dim,
                );
            }
            out_row.copy_from_slice(&acc[..head_dim]);
        }
    }
}

fn qk_dot(
    kv: KvView<'_>,
    slot: usize,
    kv_h: usize,
    pos_k: usize,
    q_row: &[f32],
    kv_stride: usize,
    head_dim: usize,
) -> f32 {
    match kv {
        KvView::Fp32 {
            k,
            batch_layout,
            num_kv_heads,
            ..
        } => {
            let head_base = if batch_layout {
                (slot * num_kv_heads + kv_h) * kv_stride * head_dim
            } else {
                kv_h * kv_stride * head_dim
            };
            let k_row = &k[head_base + pos_k * head_dim..][..head_dim];
            f32_dot(q_row, k_row)
        }
        KvView::Q8 {
            k,
            k_scale,
            num_kv_heads,
            n_blocks,
            ..
        } => {
            let head_base = (slot * num_kv_heads + kv_h) * kv_stride * head_dim;
            let scale_base = (slot * num_kv_heads + kv_h) * kv_stride * n_blocks;
            let k_row = &k[head_base + pos_k * head_dim..][..head_dim];
            let scales = &k_scale[scale_base + pos_k * n_blocks..][..n_blocks];
            q8_dot(q_row, k_row, scales, n_blocks)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn v_axpy(
    kv: KvView<'_>,
    slot: usize,
    kv_h: usize,
    pos_k: usize,
    score: f32,
    acc: &mut [f32],
    kv_stride: usize,
    head_dim: usize,
) {
    match kv {
        KvView::Fp32 {
            v,
            batch_layout,
            num_kv_heads,
            ..
        } => {
            let head_base = if batch_layout {
                (slot * num_kv_heads + kv_h) * kv_stride * head_dim
            } else {
                kv_h * kv_stride * head_dim
            };
            let v_row = &v[head_base + pos_k * head_dim..][..head_dim];
            f32_axpy(v_row, score, acc);
        }
        KvView::Q8 {
            v,
            v_scale,
            num_kv_heads,
            n_blocks,
            ..
        } => {
            let head_base = (slot * num_kv_heads + kv_h) * kv_stride * head_dim;
            let scale_base = (slot * num_kv_heads + kv_h) * kv_stride * n_blocks;
            let v_row = &v[head_base + pos_k * head_dim..][..head_dim];
            let scales = &v_scale[scale_base + pos_k * n_blocks..][..n_blocks];
            q8_axpy(v_row, scales, score, acc, n_blocks);
        }
    }
}

fn should_parallel_kv_groups(
    num_kv_heads: usize,
    num_heads: usize,
    attn_len: usize,
    head_dim: usize,
) -> bool {
    num_kv_heads >= 2
        && rayon::current_num_threads() > 1
        && attn_len.saturating_mul(num_heads).saturating_mul(head_dim) >= 65_536
}

fn attend_kv_group_decode(
    job: &HeadJob<'_>,
    kv_h: usize,
    k_start: usize,
    attn_len: usize,
    scores_buf: &mut [f32],
    out_group: &mut [f32],
) {
    let kv_groups = job.num_heads / job.num_kv_heads;
    let h0 = kv_h * kv_groups;
    let head_dim = job.head_dim;
    let kv_stride = job.kv.kv_stride();
    let q_base = h0 * job.q_head_stride;
    let q_ptr = unsafe { job.q.as_ptr().add(q_base) };

    if attn_len == 0 {
        out_group.fill(0.0);
        return;
    }

    match job.kv {
        KvView::Q8 {
            k,
            v,
            k_scale,
            v_scale,
            num_kv_heads,
            n_blocks,
            ..
        } => {
            let head_base = (job.slot * num_kv_heads + kv_h) * kv_stride * head_dim;
            let scale_base = (job.slot * num_kv_heads + kv_h) * kv_stride * n_blocks;
            let k_ptr = unsafe { k.as_ptr().add(head_base + k_start * head_dim) };
            let ks_ptr = unsafe { k_scale.as_ptr().add(scale_base + k_start * n_blocks) };
            let v_ptr = unsafe { v.as_ptr().add(head_base + k_start * head_dim) };
            let vs_ptr = unsafe { v_scale.as_ptr().add(scale_base + k_start * n_blocks) };

            let mut ran_simd = false;
            #[cfg(target_arch = "x86_64")]
            {
                if attention_avx512_enabled() {
                    unsafe {
                        avx512::q8_qk_group(
                            q_ptr,
                            job.q_head_stride,
                            kv_groups,
                            k_ptr,
                            ks_ptr,
                            attn_len,
                            head_dim,
                            n_blocks,
                            job.attn_scale,
                            job.softcap,
                            scores_buf.as_mut_ptr(),
                        );
                    }
                    ran_simd = true;
                } else if attention_avx2_enabled() {
                    unsafe {
                        avx2::q8_qk_group(
                            q_ptr,
                            job.q_head_stride,
                            kv_groups,
                            k_ptr,
                            ks_ptr,
                            attn_len,
                            head_dim,
                            n_blocks,
                            job.attn_scale,
                            job.softcap,
                            scores_buf.as_mut_ptr(),
                        );
                    }
                    ran_simd = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if attention_neon_enabled() {
                unsafe {
                    neon::q8_qk_group(
                        q_ptr,
                        job.q_head_stride,
                        kv_groups,
                        k_ptr,
                        ks_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        job.attn_scale,
                        job.softcap,
                        scores_buf.as_mut_ptr(),
                    );
                }
                ran_simd = true;
            }
            if !ran_simd {
                for g in 0..kv_groups {
                    let q_row = &job.q[(h0 + g) * job.q_head_stride..][..head_dim];
                    let s_row = &mut scores_buf[g * attn_len..(g + 1) * attn_len];
                    for (t, s) in s_row.iter_mut().enumerate() {
                        let pos_k = k_start + t;
                        let k_row = &k[head_base + pos_k * head_dim..][..head_dim];
                        let scales = &k_scale[scale_base + pos_k * n_blocks..][..n_blocks];
                        let dot = q8_dot_scalar(q_row, k_row, scales, n_blocks);
                        *s = scale_softcap(dot * job.attn_scale, job.softcap);
                    }
                }
            }

            for g in 0..kv_groups {
                softmax_inplace(&mut scores_buf[g * attn_len..(g + 1) * attn_len]);
            }

            out_group.fill(0.0);
            let mut ran_pv = false;
            #[cfg(target_arch = "x86_64")]
            {
                if attention_avx512_enabled() {
                    unsafe {
                        avx512::q8_pv_group(
                            scores_buf.as_ptr(),
                            kv_groups,
                            v_ptr,
                            vs_ptr,
                            attn_len,
                            head_dim,
                            n_blocks,
                            out_group.as_mut_ptr(),
                        );
                    }
                    ran_pv = true;
                } else if attention_avx2_enabled() {
                    unsafe {
                        avx2::q8_pv_group(
                            scores_buf.as_ptr(),
                            kv_groups,
                            v_ptr,
                            vs_ptr,
                            attn_len,
                            head_dim,
                            n_blocks,
                            out_group.as_mut_ptr(),
                        );
                    }
                    ran_pv = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if attention_neon_enabled() {
                unsafe {
                    neon::q8_pv_group(
                        scores_buf.as_ptr(),
                        kv_groups,
                        v_ptr,
                        vs_ptr,
                        attn_len,
                        head_dim,
                        n_blocks,
                        out_group.as_mut_ptr(),
                    );
                }
                ran_pv = true;
            }
            if !ran_pv {
                for g in 0..kv_groups {
                    let s_row = &scores_buf[g * attn_len..(g + 1) * attn_len];
                    let og = &mut out_group[g * head_dim..(g + 1) * head_dim];
                    for (t, &score) in s_row.iter().enumerate() {
                        let pos_k = k_start + t;
                        let v_row = &v[head_base + pos_k * head_dim..][..head_dim];
                        let scales = &v_scale[scale_base + pos_k * n_blocks..][..n_blocks];
                        q8_axpy_scalar(v_row, scales, score, og, n_blocks);
                    }
                }
            }
        }
        KvView::Fp32 {
            k,
            v,
            batch_layout,
            num_kv_heads,
            ..
        } => {
            let head_base = if batch_layout {
                (job.slot * num_kv_heads + kv_h) * kv_stride * head_dim
            } else {
                kv_h * kv_stride * head_dim
            };
            let k_ptr = unsafe { k.as_ptr().add(head_base + k_start * head_dim) };
            let v_ptr = unsafe { v.as_ptr().add(head_base + k_start * head_dim) };

            let mut ran_simd = false;
            #[cfg(target_arch = "x86_64")]
            {
                if attention_avx512_enabled() {
                    unsafe {
                        avx512::f32_qk_group(
                            q_ptr,
                            job.q_head_stride,
                            kv_groups,
                            k_ptr,
                            attn_len,
                            head_dim,
                            job.attn_scale,
                            job.softcap,
                            scores_buf.as_mut_ptr(),
                        );
                    }
                    ran_simd = true;
                } else if attention_avx2_enabled() {
                    unsafe {
                        avx2::f32_qk_group(
                            q_ptr,
                            job.q_head_stride,
                            kv_groups,
                            k_ptr,
                            attn_len,
                            head_dim,
                            job.attn_scale,
                            job.softcap,
                            scores_buf.as_mut_ptr(),
                        );
                    }
                    ran_simd = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if attention_neon_enabled() {
                unsafe {
                    neon::f32_qk_group(
                        q_ptr,
                        job.q_head_stride,
                        kv_groups,
                        k_ptr,
                        attn_len,
                        head_dim,
                        job.attn_scale,
                        job.softcap,
                        scores_buf.as_mut_ptr(),
                    );
                }
                ran_simd = true;
            }
            if !ran_simd {
                for g in 0..kv_groups {
                    let q_row = &job.q[(h0 + g) * job.q_head_stride..][..head_dim];
                    let s_row = &mut scores_buf[g * attn_len..(g + 1) * attn_len];
                    for (t, s) in s_row.iter_mut().enumerate() {
                        let pos_k = k_start + t;
                        let k_row = &k[head_base + pos_k * head_dim..][..head_dim];
                        let dot: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum();
                        *s = scale_softcap(dot * job.attn_scale, job.softcap);
                    }
                }
            }

            for g in 0..kv_groups {
                softmax_inplace(&mut scores_buf[g * attn_len..(g + 1) * attn_len]);
            }

            out_group.fill(0.0);
            let mut ran_pv = false;
            #[cfg(target_arch = "x86_64")]
            {
                if attention_avx512_enabled() {
                    unsafe {
                        avx512::f32_pv_group(
                            scores_buf.as_ptr(),
                            kv_groups,
                            v_ptr,
                            attn_len,
                            head_dim,
                            out_group.as_mut_ptr(),
                        );
                    }
                    ran_pv = true;
                } else if attention_avx2_enabled() {
                    unsafe {
                        avx2::f32_pv_group(
                            scores_buf.as_ptr(),
                            kv_groups,
                            v_ptr,
                            attn_len,
                            head_dim,
                            out_group.as_mut_ptr(),
                        );
                    }
                    ran_pv = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if attention_neon_enabled() {
                unsafe {
                    neon::f32_pv_group(
                        scores_buf.as_ptr(),
                        kv_groups,
                        v_ptr,
                        attn_len,
                        head_dim,
                        out_group.as_mut_ptr(),
                    );
                }
                ran_pv = true;
            }
            if !ran_pv {
                for g in 0..kv_groups {
                    let s_row = &scores_buf[g * attn_len..(g + 1) * attn_len];
                    let og = &mut out_group[g * head_dim..(g + 1) * head_dim];
                    for (t, &score) in s_row.iter().enumerate() {
                        let pos_k = k_start + t;
                        let v_row = &v[head_base + pos_k * head_dim..][..head_dim];
                        for (a, &b) in og.iter_mut().zip(v_row) {
                            *a += score * b;
                        }
                    }
                }
            }
        }
    }
}

fn run_decode_kv_groups(job: &HeadJob<'_>, out: &mut [f32]) {
    let kv_groups = job.num_heads / job.num_kv_heads;
    let max_k = if job.kv.batch_layout() {
        job.position
    } else {
        0
    };
    let k_end = (max_k + 1).min(job.kv_seq_len);
    let k_start = if job.kv_start == 0 {
        0
    } else {
        let window = job.kv_seq_len.saturating_sub(job.kv_start).max(1);
        k_end.saturating_sub(window)
    };
    let attn_len = k_end.saturating_sub(k_start);
    let group_out_len = kv_groups * job.head_dim;
    let need_scores = kv_groups * attn_len;

    if should_parallel_kv_groups(job.num_kv_heads, job.num_heads, attn_len, job.head_dim) {
        out.par_chunks_mut(group_out_len)
            .enumerate()
            .for_each(|(kv_h, out_g)| {
                SCORES_SCRATCH.with(|s| {
                    let mut sc = s.borrow_mut();
                    if sc.len() < need_scores {
                        sc.resize(need_scores, 0.0);
                    }
                    attend_kv_group_decode(
                        job,
                        kv_h,
                        k_start,
                        attn_len,
                        &mut sc[..need_scores],
                        out_g,
                    );
                });
            });
    } else {
        SCORES_SCRATCH.with(|s| {
            let mut sc = s.borrow_mut();
            if sc.len() < need_scores {
                sc.resize(need_scores, 0.0);
            }
            for kv_h in 0..job.num_kv_heads {
                let out_g = &mut out[kv_h * group_out_len..(kv_h + 1) * group_out_len];
                attend_kv_group_decode(job, kv_h, k_start, attn_len, &mut sc[..need_scores], out_g);
            }
        });
    }
}

fn run_heads(job: &HeadJob<'_>, scores: &mut [f32], acc: &mut [f32], out: &mut [f32]) {
    if job.seq_len == 1 {
        let _ = (scores, acc);
        run_decode_kv_groups(job, out);
        return;
    }
    if should_parallel_heads(job.num_heads, job.seq_len, job.kv_seq_len, job.head_dim) {
        let kv_seq_len = job.kv_seq_len;
        let head_dim = job.head_dim;
        let seq_len = job.seq_len;
        out.par_chunks_mut(seq_len * head_dim)
            .enumerate()
            .for_each(|(h, out_h)| {
                with_scratch(kv_seq_len, head_dim, |scores_h, acc_h| {
                    attend_head(job, h, scores_h, acc_h, out_h);
                });
            });
        let _ = (scores, acc);
        return;
    }
    for h in 0..job.num_heads {
        let out_h = &mut out[h * job.seq_len * job.head_dim..(h + 1) * job.seq_len * job.head_dim];
        attend_head(job, h, scores, acc, out_h);
    }
}

/// Causal SDPA over an FP32 K/V view (cached 4-D or bare 3-D).
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_seq_len: usize,
    kv_start: usize,
    slot: usize,
    position: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    sdpa_with_view(
        q.as_f32_slice(),
        fp32_view_from_tensors(k, v),
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        kv_seq_len,
        kv_start,
        slot,
        position,
        scores,
        acc,
        attn_scale,
        softcap,
        head_dim,
        seq_len * head_dim,
        &[num_heads, seq_len, head_dim],
    )
}

/// Zero-allocation single-token causal SDPA reading K/V from a [`KvCache`]
/// and writing directly into `out` (`num_heads * head_dim` floats).
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_cached_into(
    q: &[f32],
    cache: &KvCache,
    layer_idx: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_seq_len: usize,
    kv_start: usize,
    slot: usize,
    position: usize,
    attn_scale: f32,
    softcap: f32,
    out: &mut [f32],
) {
    let job = HeadJob {
        q,
        kv: cache.kv_view(layer_idx),
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len: 1,
        kv_seq_len,
        kv_start,
        slot,
        position,
        attn_scale,
        softcap,
        q_seq_stride: head_dim,
        q_head_stride: head_dim,
    };
    run_decode_kv_groups(&job, out);
}

/// Causal SDPA reading K/V from a [`KvCache`] (FP32 or Q8).
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_cached(
    q: &Tensor,
    cache: &KvCache,
    layer_idx: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_seq_len: usize,
    kv_start: usize,
    slot: usize,
    position: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    sdpa_with_view(
        q.as_f32_slice(),
        cache.kv_view(layer_idx),
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        kv_seq_len,
        kv_start,
        slot,
        position,
        scores,
        acc,
        attn_scale,
        softcap,
        head_dim,
        seq_len * head_dim,
        &[num_heads, seq_len, head_dim],
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_with_view(
    q: &[f32],
    kv: KvView<'_>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_seq_len: usize,
    kv_start: usize,
    slot: usize,
    position: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
    q_seq_stride: usize,
    q_head_stride: usize,
    out_shape: &[usize],
) -> Tensor {
    let mut output = Tensor::zeros(out_shape, DType::F32);
    let job = HeadJob {
        q,
        kv,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        kv_seq_len,
        kv_start,
        slot,
        position,
        attn_scale,
        softcap,
        q_seq_stride,
        q_head_stride,
    };
    run_heads(&job, scores, acc, output.as_f32_slice_mut());
    output
}

/// Reused by the QAT activation recorder.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_owned(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_seq_len: usize,
    kv_start: usize,
    position: usize,
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    let mut scores = vec![0.0f32; kv_seq_len];
    let mut acc = vec![0.0f32; head_dim];
    scaled_dot_product_attention(
        q,
        k,
        v,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        kv_seq_len,
        kv_start,
        0,
        position,
        &mut scores,
        &mut acc,
        attn_scale,
        softcap,
    )
}

/// Batched decode SDPA over FP32 K/V (`q` is `[num_heads, batch, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_batched(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    batch: usize,
    kv_lens: &[usize],
    window: Option<usize>,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    let view = if k.shape().len() == 4 {
        fp32_view_from_tensors(k, v)
    } else {
        fp32_batched_bare_view(k, v)
    };
    let slots: Vec<usize> = (0..batch).collect();
    sdpa_batched_with_view(
        q,
        view,
        num_heads,
        num_kv_heads,
        head_dim,
        batch,
        &slots,
        kv_lens,
        window,
        scores,
        acc,
        attn_scale,
        softcap,
    )
}

/// Batched decode SDPA reading a [`KvCache`]. Row `b` attends cache slot `b`.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_batched_cached(
    q: &Tensor,
    cache: &KvCache,
    layer_idx: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    batch: usize,
    kv_lens: &[usize],
    window: Option<usize>,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    let slots: Vec<usize> = (0..batch).collect();
    scaled_dot_product_attention_batched_cached_slots(
        q,
        cache,
        layer_idx,
        num_heads,
        num_kv_heads,
        head_dim,
        batch,
        &slots,
        kv_lens,
        window,
        scores,
        acc,
        attn_scale,
        softcap,
    )
}

/// Like [`scaled_dot_product_attention_batched_cached`], attending cache slot
/// `slots[b]` for batch row `b`. `kv_lens[b]` is the populated length of that
/// slot.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_batched_cached_slots(
    q: &Tensor,
    cache: &KvCache,
    layer_idx: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    batch: usize,
    slots: &[usize],
    kv_lens: &[usize],
    window: Option<usize>,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    sdpa_batched_with_view(
        q,
        cache.kv_view(layer_idx),
        num_heads,
        num_kv_heads,
        head_dim,
        batch,
        slots,
        kv_lens,
        window,
        scores,
        acc,
        attn_scale,
        softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_batched_with_view(
    q: &Tensor,
    kv: KvView<'_>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    batch: usize,
    slots: &[usize],
    kv_lens: &[usize],
    window: Option<usize>,
    scores: &mut [f32],
    acc: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) -> Tensor {
    let cache_layout = kv.batch_layout();
    let kv_stride = kv.kv_stride();
    let mut output = Tensor::zeros(&[num_heads, batch, head_dim], DType::F32);
    let q_slice = q.as_f32_slice();
    let out_slice = output.as_f32_slice_mut();

    // Decode (`m = 1` per slot): attend independently per (head, slot).
    let work = num_heads.saturating_mul(batch);
    let parallel = work >= 4
        && rayon::current_num_threads() > 1
        && kv_stride >= 512
        && kv_stride.saturating_mul(head_dim).saturating_mul(work) >= 32_768;

    let run_one = |h: usize, b: usize, scores: &mut [f32], acc: &mut [f32], out_row: &mut [f32]| {
        let q_row = &q_slice[(h * batch + b) * head_dim..][..head_dim];
        let slot = slots[b];
        if cache_layout {
            let kv_len = kv_lens[b].min(kv_stride).max(1);
            let kv_start = window.map_or(0, |w| kv_len.saturating_sub(w));
            decode_cached_row(
                q_row,
                kv,
                h,
                slot,
                num_heads,
                num_kv_heads,
                head_dim,
                kv_len,
                kv_start,
                scores,
                acc,
                out_row,
                attn_scale,
                softcap,
            );
        } else {
            attend_bare_batched(
                q_row,
                kv,
                h,
                b,
                num_heads,
                num_kv_heads,
                head_dim,
                scores,
                acc,
                out_row,
                attn_scale,
                softcap,
            );
        }
    };

    if parallel {
        // Sequential over slots keeps per-slot kv_len handling simple; heads
        // still parallelize inside attend_head only for the non-batched path.
        // Parallelize the flattened (head, slot) grid here.
        let mut rows: Vec<f32> = vec![0.0; num_heads * batch * head_dim];
        rows.par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(idx, out_row)| {
                let h = idx / batch;
                let b = idx % batch;
                with_scratch(kv_stride.max(1), head_dim, |scores_h, acc_h| {
                    run_one(h, b, scores_h, acc_h, out_row);
                });
            });
        out_slice.copy_from_slice(&rows);
        let _ = (scores, acc);
    } else {
        for h in 0..num_heads {
            for b in 0..batch {
                let out_row = &mut out_slice[(h * batch + b) * head_dim..][..head_dim];
                run_one(h, b, scores, acc, out_row);
            }
        }
    }

    output
}

#[allow(clippy::too_many_arguments)]
fn decode_cached_row(
    q_row: &[f32],
    kv: KvView<'_>,
    h: usize,
    slot: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    kv_start: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    out_row: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) {
    let kv_groups = num_heads / num_kv_heads;
    let kv_h = h / kv_groups;
    let kv_stride = kv.kv_stride();
    let window_len = kv_len - kv_start;

    for (t, s) in scores.iter_mut().enumerate().take(window_len) {
        let pos_k = kv_start + t;
        let dot = qk_dot(kv, slot, kv_h, pos_k, q_row, kv_stride, head_dim);
        *s = scale_softcap(dot * attn_scale, softcap);
    }
    softmax_inplace(&mut scores[..window_len]);
    acc[..head_dim].fill(0.0);
    for (t, &score) in scores[..window_len].iter().enumerate() {
        let pos_k = kv_start + t;
        v_axpy(kv, slot, kv_h, pos_k, score, acc, kv_stride, head_dim);
    }
    out_row.copy_from_slice(&acc[..head_dim]);
}

#[allow(clippy::too_many_arguments)]
fn attend_bare_batched(
    q_row: &[f32],
    kv: KvView<'_>,
    h: usize,
    b: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    out_row: &mut [f32],
    attn_scale: f32,
    softcap: f32,
) {
    let KvView::Fp32 { k, v, .. } = kv else {
        unreachable!("bare batched K/V is FP32");
    };
    let kv_groups = num_heads / num_kv_heads;
    let kv_h = h / kv_groups;
    let batch = kv.kv_stride();
    let head_base = (kv_h * batch + b) * head_dim;
    let k_row = &k[head_base..head_base + head_dim];
    let v_row = &v[head_base..head_base + head_dim];
    let score = scale_softcap(f32_dot(q_row, k_row) * attn_scale, softcap);
    scores[0] = score;
    softmax_inplace(&mut scores[..1]);
    acc[..head_dim].fill(0.0);
    f32_axpy(v_row, scores[0], acc);
    out_row.copy_from_slice(&acc[..head_dim]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{KvCache, KvCacheDType};
    use bitllm_tensor::Tensor;

    fn patterned(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
                (x / 10000.0 - 0.5) * scale
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn fill_cache_fp32(
        cache: &mut KvCache,
        num_kv_heads: usize,
        seq: usize,
        head_dim: usize,
        seed: u32,
    ) {
        let k = Tensor::from_slice(
            &patterned(num_kv_heads * seq * head_dim, seed, 1.2),
            &[num_kv_heads, seq, head_dim],
        );
        let v = Tensor::from_slice(
            &patterned(num_kv_heads * seq * head_dim, seed + 9, 1.1),
            &[num_kv_heads, seq, head_dim],
        );
        cache.update(0, 0, &k, &v, 0);
        cache.reserve(0, 0, seq);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached(
        q: &Tensor,
        cache: &KvCache,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        kv_seq_len: usize,
        position: usize,
        attn_scale: f32,
        softcap: f32,
    ) -> Tensor {
        let mut scores = vec![0.0f32; kv_seq_len];
        let mut acc = vec![0.0f32; head_dim];
        scaled_dot_product_attention_cached(
            q,
            cache,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len,
            kv_seq_len,
            0,
            0,
            position,
            &mut scores,
            &mut acc,
            attn_scale,
            softcap,
        )
    }

    fn for_each_attn_backend(mut f: impl FnMut()) {
        for backend in bitllm_quantization::available_simd_backends() {
            if backend == bitllm_quantization::SimdBackend::Scalar {
                continue;
            }
            bitllm_quantization::simd::with_simd_backend(backend, &mut f);
        }
    }

    #[test]
    fn fp32_simd_matches_scalar_decode_prefill_mha_gqa_odd() {
        if !attention_simd_enabled() {
            return;
        }
        let cases = [
            // decode m=1, MHA, even
            (
                4usize, 4usize, 16usize, 1usize, 17usize, 16usize, 0.0f32, 0.25f32,
            ),
            // prefill, GQA, odd head_dim and seq
            (6, 2, 7, 5, 5, 0, 0.0, 1.0 / (7.0f32).sqrt()),
            // decode, GQA, odd seq, Gemma2 softcap + custom scale
            (9, 3, 8, 1, 13, 12, 50.0, 1.0 / 16.0f32.sqrt()),
            // prefill MHA odd everything
            (3, 3, 9, 7, 7, 0, 1.0, 0.3),
        ];
        for_each_attn_backend(|| {
            for (i, &(nh, nkv, hd, seq, kv, pos, softcap, scale)) in cases.iter().enumerate() {
                let mut cache = KvCache::new(1, 1, kv.max(seq), nkv, hd);
                fill_cache_fp32(&mut cache, nkv, kv, hd, 11 + i as u32);
                let q = Tensor::from_slice(
                    &patterned(nh * seq * hd, 21 + i as u32, 0.8),
                    &[nh, seq, hd],
                );
                let simd = run_cached(&q, &cache, nh, nkv, hd, seq, kv, pos, scale, softcap);
                let scalar = with_scalar_attention(|| {
                    run_cached(&q, &cache, nh, nkv, hd, seq, kv, pos, scale, softcap)
                });
                let diff = max_abs_diff(simd.as_f32_slice(), scalar.as_f32_slice());
                assert!(
                    diff <= 1e-4,
                    "fp32 {} vs scalar case {i}: max abs diff {diff}",
                    attention_simd_backend_name()
                );
            }
        });
    }

    #[test]
    fn q8_simd_matches_q8_scalar() {
        if !attention_simd_enabled() {
            return;
        }
        for_each_attn_backend(|| {
            for &(nh, nkv, hd, seq, kv) in &[
                (6usize, 2usize, 7usize, 5usize, 5usize),
                (4, 4, 16, 1, 17),
                (8, 2, 32, 3, 9),
                (3, 3, 33, 4, 4),
            ] {
                let mut cache =
                    KvCache::with_dtype(1, 1, kv.max(seq) + 1, nkv, hd, KvCacheDType::Q8);
                fill_cache_fp32(&mut cache, nkv, kv, hd, 3);
                let q = Tensor::from_slice(&patterned(nh * seq * hd, 4, 0.9), &[nh, seq, hd]);
                let simd = run_cached(&q, &cache, nh, nkv, hd, seq, kv, 0, 0.3, 50.0);
                let scalar = with_scalar_attention(|| {
                    run_cached(&q, &cache, nh, nkv, hd, seq, kv, 0, 0.3, 50.0)
                });
                let diff = max_abs_diff(simd.as_f32_slice(), scalar.as_f32_slice());
                assert!(
                    diff <= 1e-4,
                    "q8 {} vs scalar hd={hd} max abs diff {diff}",
                    attention_simd_backend_name()
                );
            }
        });
    }

    #[test]
    fn q8_attention_close_to_fp32_on_long_context() {
        let nh = 4;
        let nkv = 2;
        let hd = 32;
        let kv = 96;
        let mut fp32 = KvCache::new(1, 1, kv, nkv, hd);
        let mut q8 = KvCache::with_dtype(1, 1, kv, nkv, hd, KvCacheDType::Q8);
        fill_cache_fp32(&mut fp32, nkv, kv, hd, 8);
        fill_cache_fp32(&mut q8, nkv, kv, hd, 8);
        let q = Tensor::from_slice(&patterned(nh * hd, 5, 0.7), &[nh, 1, hd]);
        let a = run_cached(&q, &fp32, nh, nkv, hd, 1, kv, kv - 1, 0.2, 0.0);
        let b = run_cached(&q, &q8, nh, nkv, hd, 1, kv, kv - 1, 0.2, 0.0);
        let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
        let mean: f32 = a
            .as_f32_slice()
            .iter()
            .zip(b.as_f32_slice())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / a.num_elements() as f32;
        assert!(
            diff < 0.08,
            "q8 vs fp32 attention max abs diff {diff} mean {mean}"
        );
        assert!(mean < 0.02, "q8 vs fp32 attention mean abs diff {mean}");
    }

    #[test]
    fn softmax_softcap_still_bounds_logits() {
        let q = Tensor::from_slice(&[1.0, 1.0], &[1, 1, 2]);
        let k = Tensor::from_slice(&[1.0, 1.0, 2.0, 2.0], &[1, 1, 2, 2]);
        let v = Tensor::from_slice(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 2, 2]);
        let no_cap = scaled_dot_product_attention_owned(&q, &k, &v, 1, 1, 2, 1, 2, 0, 1, 1.0, 0.0);
        let capped = scaled_dot_product_attention_owned(&q, &k, &v, 1, 1, 2, 1, 2, 0, 1, 1.0, 1.0);
        assert!(no_cap.as_f32_slice()[1] > 35.0);
        assert!(capped.as_f32_slice()[1] < 32.0);
    }
}
