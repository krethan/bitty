//! AVX2+FMA `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows convert eight IEEE binary16 values at a time (F16C `vcvtph2ps`
//! when the CPU supports it, otherwise a software expand) and FMA against the
//! FP32 hidden state. Q8 rows reuse the KV-cache layout: `i8` payloads with
//! one `f32` scale per 32-dim block, dequantized with `vpmovsxbd` +
//! `vcvtdq2ps` and accumulated with FMA.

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

/// Convert 8 IEEE binary16 values to f32.
///
/// # Safety
/// `p` must be valid for 8 `u16` reads. F16C is used when `use_f16c` is true.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_f16x8_as_f32(p: *const u16, use_f16c: bool) -> __m256 {
    if use_f16c {
        let h = _mm_loadu_si128(p as *const __m128i);
        _mm256_cvtph_ps(h)
    } else {
        let mut tmp = [0f32; 8];
        for (i, slot) in tmp.iter_mut().enumerate() {
            *slot = crate::embed_quant::f16_bits_to_f32(*p.add(i));
        }
        _mm256_loadu_ps(tmp.as_ptr())
    }
}

/// FP32 · F16 row: `sum_i x_i * f16_to_f32(w_i)`.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn f16_dot(x: *const f32, w: *const u16, len: usize, use_f16c: bool) -> f32 {
    let chunks = len / 8;
    let mut acc = _mm256_setzero_ps();
    for i in 0..chunks {
        let base = i * 8;
        let vx = _mm256_loadu_ps(x.add(base));
        let vw = load_f16x8_as_f32(w.add(base), use_f16c);
        acc = _mm256_fmadd_ps(vx, vw, acc);
    }
    let mut result = hsum256(acc);
    let offset = chunks * 8;
    for i in offset..len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
    }
    result
}

/// FP32 · Q8 row: `sum_b scale_b * sum_{i in block b} x_i * q_i`.
///
/// # Safety
/// Pointers must cover `len` activations / weights and `n_blocks` scales.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q8_dot(
    x: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(len);
        let block_len = end - start;
        let chunks = block_len / 8;
        let mut acc = _mm256_setzero_ps();
        for i in 0..chunks {
            let base = start + i * 8;
            let vx = _mm256_loadu_ps(x.add(base));
            let vq = load_i8x8_as_f32(q.add(base));
            acc = _mm256_fmadd_ps(vx, vq, acc);
        }
        let mut block = hsum256(acc);
        let offset = start + chunks * 8;
        for i in offset..end {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(b);
    }
    total
}
