//! AVX-512 `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows convert sixteen IEEE binary16 values at a time (F16C `vcvtph2ps`
//! when the CPU supports it, otherwise a software expand) and FMA against the
//! FP32 hidden state. Q8 rows reuse the KV-cache layout: `i8` payloads with
//! one `f32` scale per 32-dim block.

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

/// Convert 16 IEEE binary16 values to f32 with F16C.
///
/// # Safety
/// `p` must be valid for 16 `u16` reads. Caller must ensure F16C is available.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn load_f16x16_f16c(p: *const u16) -> __m512 {
    let h = _mm256_loadu_si256(p as *const __m256i);
    _mm512_cvtph_ps(h)
}

/// Convert 16 IEEE binary16 values to f32 in software.
///
/// # Safety
/// `p` must be valid for 16 `u16` reads.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_f16x16_soft(p: *const u16) -> __m512 {
    let mut tmp = [0f32; 16];
    for (i, slot) in tmp.iter_mut().enumerate() {
        *slot = crate::embed_quant::f16_bits_to_f32(*p.add(i));
    }
    _mm512_loadu_ps(tmp.as_ptr())
}

/// FP32 · F16 row: `sum_i x_i * f16_to_f32(w_i)`.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f16_dot(x: *const f32, w: *const u16, len: usize, use_f16c: bool) -> f32 {
    let chunks = len / 16;
    let mut acc = _mm512_setzero_ps();
    for i in 0..chunks {
        let base = i * 16;
        let vx = _mm512_loadu_ps(x.add(base));
        let vw = if use_f16c {
            load_f16x16_f16c(w.add(base))
        } else {
            load_f16x16_soft(w.add(base))
        };
        acc = _mm512_fmadd_ps(vx, vw, acc);
    }
    let mut result = _mm512_reduce_add_ps(acc);
    let offset = chunks * 16;
    for i in offset..len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
    }
    result
}

/// FP32 · Q8 row: `sum_b scale_b * sum_{i in block b} x_i * q_i`.
///
/// # Safety
/// Pointers must cover `len` activations / weights and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        let chunks = block_len / 16;
        let mut acc = _mm512_setzero_ps();
        for i in 0..chunks {
            let base = start + i * 16;
            let vx = _mm512_loadu_ps(x.add(base));
            let vq = load_i8x16_as_f32(q.add(base));
            acc = _mm512_fmadd_ps(vx, vq, acc);
        }
        let mut block = _mm512_reduce_add_ps(acc);
        let offset = start + chunks * 16;
        for i in offset..end {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(b);
    }
    total
}
