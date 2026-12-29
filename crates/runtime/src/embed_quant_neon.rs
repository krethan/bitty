//! ARM NEON `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows expand eight IEEE binary16 values at a time with the baseline
//! AArch64 `fcvtl`/`fcvtl2` conversions and FMA against the FP32 hidden
//! state. Q8 rows reuse the KV-cache layout. The INT8 path uses `sdot` when
//! `dotprod` is present and `vmull_s8` otherwise.

#![cfg(target_arch = "aarch64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_i8x16_as_f32(p: *const i8) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let bytes = vld1q_s8(p);
    let lo16 = vmovl_s8(vget_low_s8(bytes));
    let hi16 = vmovl_s8(vget_high_s8(bytes));
    (
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
    )
}

/// Convert eight IEEE binary16 values to f32 with baseline AArch64 `fcvtl`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f16x8(p: *const u16) -> (float32x4_t, float32x4_t) {
    let h = vld1q_u16(p);
    let lo: float32x4_t;
    let hi: float32x4_t;
    std::arch::asm!(
        "fcvtl {lo:v}.4s, {h:v}.4h",
        "fcvtl2 {hi:v}.4s, {h:v}.8h",
        h = in(vreg) h,
        lo = out(vreg) lo,
        hi = out(vreg) hi,
        options(pure, nomem, nostack, preserves_flags),
    );
    (lo, hi)
}

/// FP32 · F16 row: `sum_i x_i * f16_to_f32(w_i)`.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "neon")]
pub unsafe fn f16_dot(x: *const f32, w: *const u16, len: usize) -> f32 {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= len {
        let (w0, w1) = load_f16x8(w.add(i));
        let (w2, w3) = load_f16x8(w.add(i + 8));
        a0 = vfmaq_f32(a0, vld1q_f32(x.add(i)), w0);
        a1 = vfmaq_f32(a1, vld1q_f32(x.add(i + 4)), w1);
        a2 = vfmaq_f32(a2, vld1q_f32(x.add(i + 8)), w2);
        a3 = vfmaq_f32(a3, vld1q_f32(x.add(i + 12)), w3);
        i += 16;
    }
    while i + 8 <= len {
        let (w0, w1) = load_f16x8(w.add(i));
        a0 = vfmaq_f32(a0, vld1q_f32(x.add(i)), w0);
        a1 = vfmaq_f32(a1, vld1q_f32(x.add(i + 4)), w1);
        i += 8;
    }
    let mut result = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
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
#[target_feature(enable = "neon")]
pub unsafe fn q8_dot(
    x: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let full = len / Q8_BLOCK;
    let mut acc = vdupq_n_f32(0.0);
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let (q0, q1, q2, q3) = load_i8x16_as_f32(q.add(s));
        let (q4, q5, q6, q7) = load_i8x16_as_f32(q.add(s + 16));
        let mut p0 = vmulq_f32(vld1q_f32(x.add(s)), q0);
        let mut p1 = vmulq_f32(vld1q_f32(x.add(s + 4)), q1);
        p0 = vfmaq_f32(p0, vld1q_f32(x.add(s + 8)), q2);
        p1 = vfmaq_f32(p1, vld1q_f32(x.add(s + 12)), q3);
        p0 = vfmaq_f32(p0, vld1q_f32(x.add(s + 16)), q4);
        p1 = vfmaq_f32(p1, vld1q_f32(x.add(s + 20)), q5);
        p0 = vfmaq_f32(p0, vld1q_f32(x.add(s + 24)), q6);
        p1 = vfmaq_f32(p1, vld1q_f32(x.add(s + 28)), q7);
        acc = vfmaq_f32(acc, vaddq_f32(p0, p1), vdupq_n_f32(*scales.add(b)));
    }
    let mut total = vaddvq_f32(acc);
    if full < n_blocks {
        let mut block = 0.0f32;
        for i in full * Q8_BLOCK..len {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(full);
    }
    total
}

/// INT8 activation · Q8 weight row with `sdot`.
///
/// # Safety
/// `a` covers `n_blocks * 32` bytes, `q` covers `len` bytes, and the scale
/// pointers cover `n_blocks` entries. The CPU must support `dotprod`.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn i8_dot_sdot(
    a: *const i8,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let o = b * Q8_BLOCK;
        let d0 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(q.add(o)), vld1q_s8(a.add(o))),
            vld1q_s8(q.add(o + 16)),
            vld1q_s8(a.add(o + 16)),
        );
        let d1 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(q.add(o + 32)), vld1q_s8(a.add(o + 32))),
            vld1q_s8(q.add(o + 48)),
            vld1q_s8(a.add(o + 48)),
        );
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), *scales.add(b) * *a_scale.add(b));
        acc1 = vfmaq_n_f32(
            acc1,
            vcvtq_f32_s32(d1),
            *scales.add(b + 1) * *a_scale.add(b + 1),
        );
        b += 2;
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
        + crate::lm_head::i8_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn mull_dot(w: int8x16_t, x: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    let hi = vmull_s8(vget_high_s8(w), vget_high_s8(x));
    vpadalq_s16(vpaddlq_s16(lo), hi)
}

/// INT8 activation · Q8 weight row on baseline NEON.
///
/// # Safety
/// Same pointer contract as [`i8_dot_sdot`].
#[target_feature(enable = "neon")]
pub unsafe fn i8_dot_mull(
    a: *const i8,
    a_scale: *const f32,
    q: *const i8,
    scales: *const f32,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mut acc = vdupq_n_f32(0.0);
    let full = len / Q8_BLOCK;
    for b in 0..full {
        let o = b * Q8_BLOCK;
        let d = vaddq_s32(
            mull_dot(vld1q_s8(q.add(o)), vld1q_s8(a.add(o))),
            mull_dot(vld1q_s8(q.add(o + 16)), vld1q_s8(a.add(o + 16))),
        );
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(d), *scales.add(b) * *a_scale.add(b));
    }
    vaddvq_f32(acc) + crate::lm_head::i8_dot_tail(a, a_scale, q, scales, len, full, n_blocks)
}

/// INT8 activation · Q4 weight row using ARMv8.2 dotprod (`sdot`).
///
/// # Safety
/// `a` covers `n_blocks * 32` bytes, `q` covers `n_blocks * 16` packed bytes,
/// and `a_scale` / `scales` cover `n_blocks` entries.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q4_dot_sdot(
    a: *const i8,
    a_scale: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = vdupq_n_u8(0x0f);
    let eight = vdupq_n_u8(8);
    let zero = vdupq_n_s32(0);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let full = len / Q8_BLOCK;
    let mut b = 0;
    while b + 2 <= full {
        let ao = b * Q8_BLOCK;
        let raw0 = vld1q_u8(q.add(b * 16));
        let lo0 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(raw0, mask_0f), eight));
        let hi0 = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(raw0, 4), eight));
        let d0 = vdotq_s32(
            vdotq_s32(zero, lo0, vld1q_s8(a.add(ao))),
            hi0,
            vld1q_s8(a.add(ao + 16)),
        );
        let raw1 = vld1q_u8(q.add((b + 1) * 16));
        let lo1 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(raw1, mask_0f), eight));
        let hi1 = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(raw1, 4), eight));
        let d1 = vdotq_s32(
            vdotq_s32(zero, lo1, vld1q_s8(a.add(ao + 32))),
            hi1,
            vld1q_s8(a.add(ao + 48)),
        );
        let sc0 = crate::embed_quant::f16_bits_to_f32(*scales.add(b)) * *a_scale.add(b);
        let sc1 = crate::embed_quant::f16_bits_to_f32(*scales.add(b + 1)) * *a_scale.add(b + 1);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), sc0);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(d1), sc1);
        b += 2;
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
        + crate::lm_head::i4_dot_tail(a, a_scale, q, scales, len, b, n_blocks)
}

/// INT8 activation · Q4 weight row on baseline NEON.
///
/// # Safety
/// Same pointer contract as [`q4_dot_sdot`].
#[target_feature(enable = "neon")]
pub unsafe fn q4_dot_mull(
    a: *const i8,
    a_scale: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = vdupq_n_u8(0x0f);
    let eight = vdupq_n_u8(8);
    let mut acc = vdupq_n_f32(0.0);
    let full = len / Q8_BLOCK;
    for b in 0..full {
        let ao = b * Q8_BLOCK;
        let raw = vld1q_u8(q.add(b * 16));
        let lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(raw, mask_0f), eight));
        let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(raw, 4), eight));
        let d = vaddq_s32(
            mull_dot(lo, vld1q_s8(a.add(ao))),
            mull_dot(hi, vld1q_s8(a.add(ao + 16))),
        );
        let sc = crate::embed_quant::f16_bits_to_f32(*scales.add(b)) * *a_scale.add(b);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(d), sc);
    }
    vaddvq_f32(acc) + crate::lm_head::i4_dot_tail(a, a_scale, q, scales, len, full, n_blocks)
}

/// FP32 activation · Q4 weight row on NEON.
///
/// # Safety
/// Pointers must cover `len` activations, `n_blocks * 16` packed bytes, and `n_blocks` scales.
#[target_feature(enable = "neon")]
pub unsafe fn q4_dot_f32(
    x: *const f32,
    q: *const u8,
    scales: *const u16,
    len: usize,
    n_blocks: usize,
) -> f32 {
    let mask_0f = vdupq_n_u8(0x0f);
    let eight = vdupq_n_u8(8);
    let mut acc = vdupq_n_f32(0.0);
    let full = len / Q8_BLOCK;
    for b in 0..full {
        let s = b * Q8_BLOCK;
        let raw = vld1q_u8(q.add(b * 16));
        let lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(raw, mask_0f), eight));
        let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(raw, 4), eight));
        let mut blk = vdupq_n_f32(0.0);
        let lo16 = vmovl_s8(vget_low_s8(lo));
        let lo16h = vmovl_s8(vget_high_s8(lo));
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 4)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 8)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16h))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 12)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16h))),
        );
        let hi16 = vmovl_s8(vget_low_s8(hi));
        let hi16h = vmovl_s8(vget_high_s8(hi));
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 16)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 20)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 24)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16h))),
        );
        blk = vfmaq_f32(
            blk,
            vld1q_f32(x.add(s + 28)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16h))),
        );
        let sc = crate::embed_quant::f16_bits_to_f32(*scales.add(b));
        acc = vfmaq_n_f32(acc, blk, sc);
    }
    let mut total = vaddvq_f32(acc);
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
