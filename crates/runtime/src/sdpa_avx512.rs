//! AVX-512 attention microkernels.
//!
//! FP32 Q·K uses `_mm512_fmadd_ps`. Q8 dequantizes sixteen `i8` lanes with
//! `vpmovsxbd` + `vcvtdq2ps`, then FMAs against the query; the per-block
//! scale is applied once after the horizontal sum (Q·K) or folded into the
//! probability (V accumulate).

#![cfg(target_arch = "x86_64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::x86_64::*;

/// Load 16 signed bytes, sign-extend to i32, convert to f32.
///
/// # Safety
/// `p` must be valid for 16 byte reads.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_i8x16_as_f32(p: *const i8) -> __m512 {
    let bytes = _mm_loadu_si128(p as *const __m128i);
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes))
}

/// FP32 Q·K dot product.
///
/// # Safety
/// `q` and `k` must be valid for `len` f32 reads.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f32_dot(q: *const f32, k: *const f32, len: usize) -> f32 {
    let chunks = len / 16;
    let mut acc = _mm512_setzero_ps();
    for i in 0..chunks {
        let base = i * 16;
        let vq = _mm512_loadu_ps(q.add(base));
        let vk = _mm512_loadu_ps(k.add(base));
        acc = _mm512_fmadd_ps(vq, vk, acc);
    }
    let mut result = _mm512_reduce_add_ps(acc);
    let offset = chunks * 16;
    for i in offset..len {
        result += *q.add(i) * *k.add(i);
    }
    result
}

/// Q8 Q·K: `sum_b scale_b * sum_{i in block b} q_i * k_i`.
///
/// # Safety
/// Pointers must cover `head_dim` query/key elements and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn q8_dot(
    q: *const f32,
    k: *const i8,
    scales: *const f32,
    head_dim: usize,
    n_blocks: usize,
) -> f32 {
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(head_dim);
        let len = end - start;
        let chunks = len / 16;
        let mut acc = _mm512_setzero_ps();
        for i in 0..chunks {
            let base = start + i * 16;
            let vq = _mm512_loadu_ps(q.add(base));
            let vk = load_i8x16_as_f32(k.add(base));
            acc = _mm512_fmadd_ps(vq, vk, acc);
        }
        let mut block = _mm512_reduce_add_ps(acc);
        let offset = start + chunks * 16;
        for i in offset..end {
            block += *q.add(i) * (*k.add(i) as f32);
        }
        total += block * *scales.add(b);
    }
    total
}

/// FP32 `acc += scale * v`.
///
/// # Safety
/// `v` and `acc` must be valid for `len` f32 elements.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f32_axpy(v: *const f32, scale: f32, acc: *mut f32, len: usize) {
    let vs = _mm512_set1_ps(scale);
    let chunks = len / 16;
    for i in 0..chunks {
        let base = i * 16;
        let vv = _mm512_loadu_ps(v.add(base));
        let va = _mm512_loadu_ps(acc.add(base));
        _mm512_storeu_ps(acc.add(base), _mm512_fmadd_ps(vv, vs, va));
    }
    let offset = chunks * 16;
    for i in offset..len {
        *acc.add(i) += *v.add(i) * scale;
    }
}

/// Q8 `acc += prob * (v_i * scale_block)`.
///
/// # Safety
/// Pointers must cover `head_dim` values/accumulators and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn q8_axpy(
    v: *const i8,
    scales: *const f32,
    prob: f32,
    acc: *mut f32,
    head_dim: usize,
    n_blocks: usize,
) {
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(head_dim);
        let len = end - start;
        let vs = _mm512_set1_ps(prob * *scales.add(b));
        let chunks = len / 16;
        for i in 0..chunks {
            let base = start + i * 16;
            let vv = load_i8x16_as_f32(v.add(base));
            let va = _mm512_loadu_ps(acc.add(base));
            _mm512_storeu_ps(acc.add(base), _mm512_fmadd_ps(vv, vs, va));
        }
        let scale = prob * *scales.add(b);
        let offset = start + chunks * 16;
        for i in offset..end {
            *acc.add(i) += (*v.add(i) as f32) * scale;
        }
    }
}
