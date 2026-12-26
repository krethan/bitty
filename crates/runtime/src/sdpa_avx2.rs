//! AVX2+FMA attention microkernels.
//!
//! FP32 Q·K uses `_mm256_fmadd_ps`. Q8 dequantizes eight `i8` lanes with
//! `vpmovsxbd` (`_mm256_cvtepi8_epi32`) + `vcvtdq2ps`, then FMAs against the
//! query; the per-block scale is applied once after the horizontal sum (Q·K)
//! or folded into the probability (V accumulate).

#![cfg(target_arch = "x86_64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::x86_64::*;

/// Horizontal sum of eight f32 lanes.
///
/// # Safety
/// Caller must ensure AVX is available (`target_feature`).
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(hi, lo);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps(sum64, sum64, 1);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

/// Load 8 signed bytes, sign-extend to i32, convert to f32.
///
/// # Safety
/// `p` must be valid for 8 byte reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_i8x8_as_f32(p: *const i8) -> __m256 {
    let bytes = _mm_loadl_epi64(p as *const __m128i);
    let i32s = _mm256_cvtepi8_epi32(bytes);
    _mm256_cvtepi32_ps(i32s)
}

/// FP32 Q·K dot product.
///
/// # Safety
/// `q` and `k` must be valid for `len` f32 reads.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn f32_dot(q: *const f32, k: *const f32, len: usize) -> f32 {
    let chunks = len / 8;
    let mut acc = _mm256_setzero_ps();
    for i in 0..chunks {
        let base = i * 8;
        let vq = _mm256_loadu_ps(q.add(base));
        let vk = _mm256_loadu_ps(k.add(base));
        acc = _mm256_fmadd_ps(vq, vk, acc);
    }
    let mut result = hsum256(acc);
    let offset = chunks * 8;
    for i in offset..len {
        result += *q.add(i) * *k.add(i);
    }
    result
}

/// Q8 Q·K: `sum_b scale_b * sum_{i in block b} q_i * k_i`.
///
/// # Safety
/// Pointers must cover `head_dim` query/key elements and `n_blocks` scales.
#[target_feature(enable = "avx2,fma")]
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
        let chunks = len / 8;
        let mut acc = _mm256_setzero_ps();
        for i in 0..chunks {
            let base = start + i * 8;
            let vq = _mm256_loadu_ps(q.add(base));
            let vk = load_i8x8_as_f32(k.add(base));
            acc = _mm256_fmadd_ps(vq, vk, acc);
        }
        let mut block = hsum256(acc);
        let offset = start + chunks * 8;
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
#[target_feature(enable = "avx2,fma")]
pub unsafe fn f32_axpy(v: *const f32, scale: f32, acc: *mut f32, len: usize) {
    let vs = _mm256_set1_ps(scale);
    let chunks = len / 8;
    for i in 0..chunks {
        let base = i * 8;
        let vv = _mm256_loadu_ps(v.add(base));
        let va = _mm256_loadu_ps(acc.add(base));
        _mm256_storeu_ps(acc.add(base), _mm256_fmadd_ps(vv, vs, va));
    }
    let offset = chunks * 8;
    for i in offset..len {
        *acc.add(i) += *v.add(i) * scale;
    }
}

/// Q8 `acc += prob * (v_i * scale_block)`.
///
/// # Safety
/// Pointers must cover `head_dim` values/accumulators and `n_blocks` scales.
#[target_feature(enable = "avx2,fma")]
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
        let vs = _mm256_set1_ps(prob * *scales.add(b));
        let chunks = len / 8;
        for i in 0..chunks {
            let base = start + i * 8;
            let vv = load_i8x8_as_f32(v.add(base));
            let va = _mm256_loadu_ps(acc.add(base));
            _mm256_storeu_ps(acc.add(base), _mm256_fmadd_ps(vv, vs, va));
        }
        let scale = prob * *scales.add(b);
        let offset = start + chunks * 8;
        for i in offset..end {
            *acc.add(i) += (*v.add(i) as f32) * scale;
        }
    }
}
