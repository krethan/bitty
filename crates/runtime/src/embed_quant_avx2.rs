//! AVX2+FMA `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows convert eight IEEE binary16 values at a time (F16C `vcvtph2ps`
//! when the CPU supports it, otherwise a software expand) and FMA against the
//! FP32 hidden state. Q8 rows reuse the KV-cache layout: `i8` payloads with
//! one `f32` scale per 32-dim block. The INT8 path uses `vpmaddubsw` +
//! `vpmaddwd` against block-quantized INT8 activations.

#![cfg(target_arch = "x86_64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::x86_64::*;

#[inline]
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

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_i8x8_as_f32(p: *const i8) -> __m256 {
    let bytes = _mm_loadl_epi64(p as *const __m128i);
    let i32s = _mm256_cvtepi8_epi32(bytes);
    _mm256_cvtepi32_ps(i32s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_f16x8(p: *const u16) -> __m256 {
    _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_f16x8_soft(p: *const u16) -> __m256 {
    let mut tmp = [0f32; 8];
    for (i, slot) in tmp.iter_mut().enumerate() {
        *slot = crate::embed_quant::f16_bits_to_f32(*p.add(i));
    }
    _mm256_loadu_ps(tmp.as_ptr())
}

/// FP32 · F16 row with F16C conversion.
///
/// # Safety
/// Pointers must cover `len` elements and the CPU must support F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn f16_dot_f16c(x: *const f32, w: *const u16, len: usize) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= len {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(i)), load_f16x8(w.add(i)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(i + 8)), load_f16x8(w.add(i + 8)), a1);
        a2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.add(i + 16)),
            load_f16x8(w.add(i + 16)),
            a2,
        );
        a3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.add(i + 24)),
            load_f16x8(w.add(i + 24)),
            a3,
        );
        i += 32;
    }
    while i + 8 <= len {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(i)), load_f16x8(w.add(i)), a0);
        i += 8;
    }
    let mut result = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
        i += 1;
    }
    result
}

/// Four FP32 hidden rows (stride `len`) against one F16 row.
///
/// # Safety
/// `x` must cover `4 * len` elements, `w` `len` elements, and F16C must exist.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn f16_dot4_f16c(x: *const f32, w: *const u16, len: usize) -> [f32; 4] {
    let mut a = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 8 <= len {
        let wv = load_f16x8(w.add(i));
        for (r, acc) in a.iter_mut().enumerate() {
            *acc = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(r * len + i)), wv, *acc);
        }
        i += 8;
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = hsum256(a[r]);
        for j in i..len {
            out[r] += *x.add(r * len + j) * crate::embed_quant::f16_bits_to_f32(*w.add(j));
        }
    }
    out
}

/// FP32 · F16 row with software F16 expansion.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn f16_dot_soft(x: *const f32, w: *const u16, len: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= len {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(i)), load_f16x8_soft(w.add(i)), acc);
        i += 8;
    }
    let mut result = hsum256(acc);
    while i < len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
        i += 1;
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
    let full = len / Q8_BLOCK;
    let mut acc = _mm256_setzero_ps();
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let mut p0 = _mm256_mul_ps(_mm256_loadu_ps(x.add(s)), load_i8x8_as_f32(q.add(s)));
        let mut p1 = _mm256_mul_ps(
            _mm256_loadu_ps(x.add(s + 8)),
            load_i8x8_as_f32(q.add(s + 8)),
        );
        p0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.add(s + 16)),
            load_i8x8_as_f32(q.add(s + 16)),
            p0,
        );
        p1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.add(s + 24)),
            load_i8x8_as_f32(q.add(s + 24)),
            p1,
        );
        acc = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), _mm256_set1_ps(*scales.add(b)), acc);
    }
    let mut total = hsum256(acc);
    if full < n_blocks {
        let mut block = 0.0f32;
        for i in full * Q8_BLOCK..len {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(full);
    }
    total
}

/// INT8 activation · Q8 weight row with `vpmaddubsw` + `vpmaddwd`.
///
/// # Safety
/// `a` covers `n_blocks * 32` bytes, `q` covers `len` bytes, and the scale
/// pointers cover `n_blocks` entries.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn i8_dot(
    a: *const i8,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let o = b * Q8_BLOCK;
        let w0 = _mm256_loadu_si256(q.add(o) as *const __m256i);
        let x0 = _mm256_loadu_si256(a.add(o) as *const __m256i);
        let w1 = _mm256_loadu_si256(q.add(o + 32) as *const __m256i);
        let x1 = _mm256_loadu_si256(a.add(o + 32) as *const __m256i);
        let d0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0)),
            ones,
        );
        let d1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1)),
            ones,
        );
        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(d0),
            _mm256_set1_ps(*scales.add(b) * *a_scale.add(b)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(d1),
            _mm256_set1_ps(*scales.add(b + 1) * *a_scale.add(b + 1)),
            acc1,
        );
        b += 2;
    }
    hsum256(_mm256_add_ps(acc0, acc1))
        + crate::lm_head::i8_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// Four INT8 activation rows against one Q8 weight row.
///
/// # Safety
/// Activation rows are strided by `stride` bytes and `n_blocks` scales.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn i8_dot4(
    a: *const i8,
    stride: usize,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> [f32; 4] {
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    let full = len / Q8_BLOCK;
    for b in 0..full {
        let o = b * Q8_BLOCK;
        let w = _mm256_loadu_si256(q.add(o) as *const __m256i);
        let aw = _mm256_abs_epi8(w);
        let ws = *scales.add(b);
        for (r, acc_r) in acc.iter_mut().enumerate() {
            let x = _mm256_loadu_si256(a.add(r * stride + o) as *const __m256i);
            let d = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)), ones);
            let s = _mm256_set1_ps(ws * *a_scale.add(r * n_blocks + b));
            *acc_r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), s, *acc_r);
        }
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = hsum256(acc[r])
            + crate::lm_head::i8_dot_tail(
                a.add(r * stride),
                a_scale.add(r * n_blocks),
                q,
                scales,
                len,
                full,
                n_blocks,
            );
    }
    out
}

/// INT8 activation · Q4 weight row on AVX2+FMA.
///
/// # Safety
/// `a` covers `n_blocks * 32` bytes, `q` covers `n_blocks * 16` packed bytes,
/// and `a_scale` / `corr4` / `scales` cover `n_blocks` entries.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_dot_i8(
    a: *const i8,
    a_scale: *const f32,
    corr4: *const i32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut bias_corr = 0.0f32;
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let ao = b * Q8_BLOCK;
        let raw0 = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let raw1 = _mm_loadu_si128(q.add((b + 1) * 16) as *const __m128i);
        let w0 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f),
            _mm_and_si128(raw0, mask_0f),
        );
        let w1 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f),
            _mm_and_si128(raw1, mask_0f),
        );
        let x0 = _mm256_loadu_si256(a.add(ao) as *const __m256i);
        let x1 = _mm256_loadu_si256(a.add(ao + 32) as *const __m256i);
        let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones);
        let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones);
        let sc0 = crate::embed_quant::f16_bits_to_f32(*scales.add(b)) * *a_scale.add(b);
        let sc1 = crate::embed_quant::f16_bits_to_f32(*scales.add(b + 1)) * *a_scale.add(b + 1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(sc0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(sc1), acc1);
        bias_corr += (*corr4.add(b) as f32) * sc0 + (*corr4.add(b + 1) as f32) * sc1;
        b += 2;
    }
    hsum256(_mm256_add_ps(acc0, acc1)) - bias_corr
        + crate::lm_head::i4_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// Four INT8 activation rows against one Q4 weight row on AVX2+FMA.
///
/// # Safety
/// Activation rows are strided by `stride` bytes and `n_blocks` scales/corr4.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_dot4_i8(
    a: *const i8,
    stride: usize,
    a_scale: *const f32,
    corr4: *const i32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> [f32; 4] {
    let mask_0f = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut bias_corr = [0.0f32; 4];
    let full = len / Q8_BLOCK;
    for b in 0..full {
        let ao = b * Q8_BLOCK;
        let raw = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let w = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f),
            _mm_and_si128(raw, mask_0f),
        );
        let ws = crate::embed_quant::f16_bits_to_f32(*scales.add(b));
        for r in 0..4 {
            let x = _mm256_loadu_si256(a.add(r * stride + ao) as *const __m256i);
            let d = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones);
            let sc = ws * *a_scale.add(r * n_blocks + b);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sc), acc[r]);
            bias_corr[r] += (*corr4.add(r * n_blocks + b) as f32) * sc;
        }
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = hsum256(acc[r]) - bias_corr[r]
            + crate::lm_head::i4_dot_tail(
                a.add(r * stride),
                a_scale.add(r * n_blocks),
                q,
                scales,
                len,
                full,
                n_blocks,
            );
    }
    out
}

/// FP32 activation · Q4 weight row on AVX2+FMA.
///
/// # Safety
/// Pointers must cover `len` activations, `n_blocks * 16` packed bytes, and `n_blocks` scales.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q4_dot_f32(
    x: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi32(8);
    let full = len / Q8_BLOCK;
    let mut acc = _mm256_setzero_ps();
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let raw = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo = _mm_and_si128(raw, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
        let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)),
            eight,
        ));
        let f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
        let f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)),
            eight,
        ));
        let p0 = _mm256_mul_ps(_mm256_loadu_ps(x.add(s)), f0);
        let p1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(s + 8)), f1, p0);
        let p2 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(s + 16)), f2, p1);
        let p3 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(s + 24)), f3, p2);
        let sc = crate::embed_quant::f16_bits_to_f32(*scales.add(b));
        acc = _mm256_fmadd_ps(p3, _mm256_set1_ps(sc), acc);
    }
    let mut total = hsum256(acc);
    if full < n_blocks {
        let sc = crate::embed_quant::f16_bits_to_f32(*scales.add(full));
        let start = full * Q8_BLOCK;
        let blk = q.add(full * 16);
        let mut block = 0.0f32;
        for k in 0..16 {
            let byte = *blk.add(k);
            if start + k < len {
                block += *x.add(start + k) * (((byte & 0x0f) as i32 - 8) as f32);
            }
            if start + 16 + k < len {
                block += *x.add(start + 16 + k) * (((byte >> 4) as i32 - 8) as f32);
            }
        }
        total += block * sc;
    }
    total
}
