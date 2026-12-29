//! AVX-512 `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows convert sixteen IEEE binary16 values at a time with the AVX-512F
//! `vcvtph2ps` and FMA against the FP32 hidden state using four independent
//! accumulators. Q8 rows reuse the KV-cache layout: `i8` payloads with one
//! `f32` scale per 32-dim block. The INT8 path dots Q8 weights against
//! block-quantized INT8 activations with `vpdpbusd` (VNNI) or
//! `vpmaddubsw` + `vpmaddwd` (AVX-512BW).

#![cfg(target_arch = "x86_64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_i8x16_as_f32(p: *const i8) -> __m512 {
    let bytes = _mm_loadu_si128(p as *const __m128i);
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_f16x16(p: *const u16) -> __m512 {
    _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i))
}

/// FP32 · F16 row: `sum_i x_i * f16_to_f32(w_i)`.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f16_dot(x: *const f32, w: *const u16, len: usize) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0;
    while i + 64 <= len {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i)), load_f16x16(w.add(i)), a0);
        a1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x.add(i + 16)),
            load_f16x16(w.add(i + 16)),
            a1,
        );
        a2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x.add(i + 32)),
            load_f16x16(w.add(i + 32)),
            a2,
        );
        a3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x.add(i + 48)),
            load_f16x16(w.add(i + 48)),
            a3,
        );
        i += 64;
    }
    while i + 16 <= len {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i)), load_f16x16(w.add(i)), a0);
        i += 16;
    }
    let acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    let mut result = _mm512_reduce_add_ps(acc);
    while i < len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
        i += 1;
    }
    result
}

/// Four FP32 hidden rows (stride `len`) against one F16 row.
///
/// # Safety
/// `x` must cover `4 * len` elements and `w` `len` elements.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f16_dot4(x: *const f32, w: *const u16, len: usize) -> [f32; 4] {
    let x1 = x.add(len);
    let x2 = x1.add(len);
    let x3 = x2.add(len);
    let mut a = [_mm512_setzero_ps(); 4];
    let mut b = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= len {
        let w0 = load_f16x16(w.add(i));
        let w1 = load_f16x16(w.add(i + 16));
        a[0] = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i)), w0, a[0]);
        a[1] = _mm512_fmadd_ps(_mm512_loadu_ps(x1.add(i)), w0, a[1]);
        a[2] = _mm512_fmadd_ps(_mm512_loadu_ps(x2.add(i)), w0, a[2]);
        a[3] = _mm512_fmadd_ps(_mm512_loadu_ps(x3.add(i)), w0, a[3]);
        b[0] = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i + 16)), w1, b[0]);
        b[1] = _mm512_fmadd_ps(_mm512_loadu_ps(x1.add(i + 16)), w1, b[1]);
        b[2] = _mm512_fmadd_ps(_mm512_loadu_ps(x2.add(i + 16)), w1, b[2]);
        b[3] = _mm512_fmadd_ps(_mm512_loadu_ps(x3.add(i + 16)), w1, b[3]);
        i += 32;
    }
    while i + 16 <= len {
        let w0 = load_f16x16(w.add(i));
        a[0] = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(i)), w0, a[0]);
        a[1] = _mm512_fmadd_ps(_mm512_loadu_ps(x1.add(i)), w0, a[1]);
        a[2] = _mm512_fmadd_ps(_mm512_loadu_ps(x2.add(i)), w0, a[2]);
        a[3] = _mm512_fmadd_ps(_mm512_loadu_ps(x3.add(i)), w0, a[3]);
        i += 16;
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a[r], b[r]));
        for j in i..len {
            out[r] += *x.add(r * len + j) * crate::embed_quant::f16_bits_to_f32(*w.add(j));
        }
    }
    out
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
    let full = len / Q8_BLOCK;
    let mut acc = _mm512_setzero_ps();
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let p0 = _mm512_mul_ps(_mm512_loadu_ps(x.add(s)), load_i8x16_as_f32(q.add(s)));
        let p1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x.add(s + 16)),
            load_i8x16_as_f32(q.add(s + 16)),
            p0,
        );
        acc = _mm512_fmadd_ps(p1, _mm512_set1_ps(*scales.add(b)), acc);
    }
    let mut total = _mm512_reduce_add_ps(acc);
    if full < n_blocks {
        let mut block = 0.0f32;
        for i in full * Q8_BLOCK..len {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(full);
    }
    total
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pair_scale(s0: f32, s1: f32) -> __m512 {
    _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(s0), _mm512_set1_ps(s1))
}

/// INT8 activation · Q8 weight row using `vpdpbusd`.
///
/// Weights are biased by +128 into `u8`; `corr` holds `128 * sum(a_block)`
/// per block and is subtracted from the integer partial sums.
///
/// # Safety
/// `a` covers `n_blocks * 32` bytes (zero padded), `q` covers `len` bytes,
/// and every scale/corr pointer covers `n_blocks` entries.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn i8_dot_vnni(
    a: *const i8,
    a_scale: *const f32,
    corr: *const i32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let bias = _mm512_set1_epi8(-128);
    let zero = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 4 <= full {
        let o = b * Q8_BLOCK;
        let w0 = _mm512_xor_si512(_mm512_loadu_si512(q.add(o) as *const _), bias);
        let w1 = _mm512_xor_si512(_mm512_loadu_si512(q.add(o + 64) as *const _), bias);
        let d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(a.add(o) as *const _));
        let d1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(a.add(o + 64) as *const _));
        let c0 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d0, 0x0001, d0, _mm512_set1_epi32(*corr.add(b))),
            0x0100,
            d0,
            _mm512_set1_epi32(*corr.add(b + 1)),
        );
        let c1 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d1, 0x0001, d1, _mm512_set1_epi32(*corr.add(b + 2))),
            0x0100,
            d1,
            _mm512_set1_epi32(*corr.add(b + 3)),
        );
        let s0 = pair_scale(
            *scales.add(b) * *a_scale.add(b),
            *scales.add(b + 1) * *a_scale.add(b + 1),
        );
        let s1 = pair_scale(
            *scales.add(b + 2) * *a_scale.add(b + 2),
            *scales.add(b + 3) * *a_scale.add(b + 3),
        );
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), s0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), s1, acc1);
        b += 4;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
        + crate::lm_head::i8_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// Four INT8 activation rows against one Q8 weight row with `vpdpbusd`.
///
/// # Safety
/// Activation rows are strided by `stride` bytes and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn i8_dot4_vnni(
    a: *const i8,
    stride: usize,
    a_scale: *const f32,
    corr: *const i32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> [f32; 4] {
    let bias = _mm512_set1_epi8(-128);
    let zero = _mm512_setzero_si512();
    let mut acc = [_mm512_setzero_ps(); 4];
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let o = b * Q8_BLOCK;
        let w = _mm512_xor_si512(_mm512_loadu_si512(q.add(o) as *const _), bias);
        let ws0 = *scales.add(b);
        let ws1 = *scales.add(b + 1);
        for (r, acc_r) in acc.iter_mut().enumerate() {
            let d = _mm512_dpbusd_epi32(
                zero,
                w,
                _mm512_loadu_si512(a.add(r * stride + o) as *const _),
            );
            let cb = r * n_blocks + b;
            let c = _mm512_mask_sub_epi32(
                _mm512_mask_sub_epi32(d, 0x0001, d, _mm512_set1_epi32(*corr.add(cb))),
                0x0100,
                d,
                _mm512_set1_epi32(*corr.add(cb + 1)),
            );
            let s = pair_scale(ws0 * *a_scale.add(cb), ws1 * *a_scale.add(cb + 1));
            *acc_r = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c), s, *acc_r);
        }
        b += 2;
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = _mm512_reduce_add_ps(acc[r])
            + crate::lm_head::i8_dot_tail(
                a.add(r * stride),
                a_scale.add(r * n_blocks),
                q,
                scales,
                len,
                b,
                n_blocks,
            );
    }
    out
}

/// INT8 activation · Q8 weight row on AVX-512BW without VNNI.
///
/// # Safety
/// Same contract as [`i8_dot_vnni`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn i8_dot_bw(
    a: *const i8,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let ones = _mm512_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let mut acc = _mm512_setzero_ps();
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let o = b * Q8_BLOCK;
        let w = _mm512_loadu_si512(q.add(o) as *const _);
        let x = _mm512_loadu_si512(a.add(o) as *const _);
        let neg = _mm512_movepi8_mask(w);
        let sx = _mm512_mask_sub_epi8(x, neg, zero, x);
        let p = _mm512_maddubs_epi16(_mm512_abs_epi8(w), sx);
        let d = _mm512_madd_epi16(p, ones);
        let s = pair_scale(
            *scales.add(b) * *a_scale.add(b),
            *scales.add(b + 1) * *a_scale.add(b + 1),
        );
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), s, acc);
        b += 2;
    }
    _mm512_reduce_add_ps(acc) + crate::lm_head::i8_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// Unpack two consecutive 32-element Q4 blocks (32 packed bytes -> 64 u8 nibbles in 0..=15).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_unpack_pair(p: *const u8, mask_0f: __m256i, perm_idx: __m512i) -> __m512i {
    let raw = _mm256_loadu_si256(p as *const __m256i);
    let lo = _mm256_and_si256(raw, mask_0f);
    let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
    _mm512_permutex2var_epi64(
        _mm512_castsi256_si512(lo),
        perm_idx,
        _mm512_castsi256_si512(hi),
    )
}

/// Convert 4 IEEE F16 scales and multiply by 4 FP32 activation scales.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_load_4scales(scales: *const u16, a_scale: *const f32) -> __m512 {
    let h4 = _mm_loadl_epi64(scales as *const __m128i);
    let w4 = _mm512_castps512_ps128(_mm512_cvtph_ps(_mm256_castsi128_si256(h4)));
    let s4 = _mm_mul_ps(w4, _mm_loadu_ps(a_scale));
    _mm512_castps128_ps512(s4)
}

/// Four INT8 activation rows against one Q4 weight row using `vpdpbusd`.
///
/// # Safety
/// Activation rows are strided by `stride` bytes and `n_blocks` scales/corr4.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub unsafe fn q4_dot4_vnni(
    a: *const i8,
    stride: usize,
    a_scale: *const f32,
    corr4: *const i32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let perm_idx = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let idx01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let zero = _mm512_setzero_si512();
    let mut acc = [_mm512_setzero_ps(); 4];
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let ao = b * Q8_BLOCK;
        let w = q4_unpack_pair(q.add(b * 16), mask_0f, perm_idx);
        let h2 = _mm_cvtsi32_si128((scales.add(b) as *const i32).read_unaligned());
        let w2 = _mm512_castps512_ps128(_mm512_cvtph_ps(_mm256_castsi128_si256(h2)));
        for r in 0..4 {
            let ar = a.add(r * stride + ao);
            let sr = a_scale.add(r * n_blocks + b);
            let cr = corr4.add(r * n_blocks + b);
            let d = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(ar as *const _));
            let c = _mm512_mask_sub_epi32(
                _mm512_mask_sub_epi32(d, 0x0001, d, _mm512_set1_epi32(*cr)),
                0x0100,
                d,
                _mm512_set1_epi32(*cr.add(1)),
            );
            let s2 = _mm_mul_ps(w2, _mm_castsi128_ps(_mm_loadl_epi64(sr as *const __m128i)));
            let sc = _mm512_permutexvar_ps(idx01, _mm512_castps128_ps512(s2));
            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c), sc, acc[r]);
        }
        b += 2;
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = _mm512_reduce_add_ps(acc[r])
            + crate::lm_head::i4_dot_tail(
                a.add(r * stride),
                a_scale.add(r * n_blocks),
                q,
                scales,
                len,
                b,
                n_blocks,
            );
    }
    out
}

/// INT8 activation · Q4 weight row on AVX-512BW without VNNI.
///
/// # Safety
/// Same pointer contract as [`q4_dot_vnni`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_dot_bw(
    a: *const i8,
    a_scale: *const f32,
    corr4: *const i32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let perm_idx = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let idx01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let idx23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let ones = _mm512_set1_epi16(1);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 4 <= full {
        let ao = b * Q8_BLOCK;
        let qo = b * 16;
        let w0 = q4_unpack_pair(q.add(qo), mask_0f, perm_idx);
        let w1 = q4_unpack_pair(q.add(qo + 32), mask_0f, perm_idx);
        let x0 = _mm512_loadu_si512(a.add(ao) as *const _);
        let x1 = _mm512_loadu_si512(a.add(ao + 64) as *const _);
        let d0 = _mm512_madd_epi16(_mm512_maddubs_epi16(w0, x0), ones);
        let d1 = _mm512_madd_epi16(_mm512_maddubs_epi16(w1, x1), ones);
        let c0 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d0, 0x0001, d0, _mm512_set1_epi32(*corr4.add(b))),
            0x0100,
            d0,
            _mm512_set1_epi32(*corr4.add(b + 1)),
        );
        let c1 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d1, 0x0001, d1, _mm512_set1_epi32(*corr4.add(b + 2))),
            0x0100,
            d1,
            _mm512_set1_epi32(*corr4.add(b + 3)),
        );
        let sc4 = q4_load_4scales(scales.add(b), a_scale.add(b));
        let s0 = _mm512_permutexvar_ps(idx01, sc4);
        let s1 = _mm512_permutexvar_ps(idx23, sc4);
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), s0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), s1, acc1);
        b += 4;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
        + crate::lm_head::i4_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// FP32 activation · Q4 weight row.
///
/// # Safety
/// Pointers must cover `len` activations, `n_blocks * 16` packed bytes, and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn q4_dot_f32(
    x: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = _mm_set1_epi8(0x0f);
    let eight = _mm512_set1_epi32(8);
    let full = len / Q8_BLOCK;
    let mut acc = _mm512_setzero_ps();
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let raw = _mm_loadu_si128(q.add(b * 16) as *const __m128i);
        let lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask_0f)),
            eight,
        ));
        let hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f)),
            eight,
        ));
        let p0 = _mm512_mul_ps(_mm512_loadu_ps(x.add(s)), lo);
        let p1 = _mm512_fmadd_ps(_mm512_loadu_ps(x.add(s + 16)), hi, p0);
        let sc = crate::embed_quant::f16_bits_to_f32(*scales.add(b));
        acc = _mm512_fmadd_ps(p1, _mm512_set1_ps(sc), acc);
    }
    let mut total = _mm512_reduce_add_ps(acc);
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

/// Unpack two consecutive 32-element Q4 blocks without `vpermi2q` into
/// `[b[0..16], b1[0..16], b[16..32], b1[16..32]]` order (matching `a_perm`).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_unpack_pair_fast(p: *const u8, mask_0f: __m256i) -> __m512i {
    let raw = _mm256_loadu_si256(p as *const __m256i);
    let lo = _mm256_and_si256(raw, mask_0f);
    let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
    _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
}

/// Sequential single-row INT8 · Q4 using `a_perm` (zero `vpermi2q`), 4 blocks (64B) per iter.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q4_dot_vnni_fast(
    a_perm: *const i8,
    a_raw: *const i8,
    a_scale: *const f32,
    corr4: *const i32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let idx01 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1);
    let idx23 = _mm512_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 3);
    let zero = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 4 <= full {
        let ao = b * Q8_BLOCK;
        let qo = b * 16;
        let w0 = q4_unpack_pair_fast(q.add(qo), mask_0f);
        let w1 = q4_unpack_pair_fast(q.add(qo + 32), mask_0f);
        let d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(a_perm.add(ao) as *const _));
        let d1 = _mm512_dpbusd_epi32(
            zero,
            w1,
            _mm512_loadu_si512(a_perm.add(ao + 64) as *const _),
        );
        let c0 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d0, 0x0001, d0, _mm512_set1_epi32(*corr4.add(b))),
            0x0010,
            d0,
            _mm512_set1_epi32(*corr4.add(b + 1)),
        );
        let c1 = _mm512_mask_sub_epi32(
            _mm512_mask_sub_epi32(d1, 0x0001, d1, _mm512_set1_epi32(*corr4.add(b + 2))),
            0x0010,
            d1,
            _mm512_set1_epi32(*corr4.add(b + 3)),
        );
        let sc4 = q4_load_4scales(scales.add(b), a_scale.add(b));
        let s0 = _mm512_permutexvar_ps(idx01, sc4);
        let s1 = _mm512_permutexvar_ps(idx23, sc4);
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), s0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), s1, acc1);
        b += 4;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
        + crate::lm_head::i4_dot_tail(a_raw, a_scale, q, scales, len, b, n_blocks)
}
