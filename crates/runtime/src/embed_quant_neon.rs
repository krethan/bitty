//! ARM NEON `lm_head` microkernels for F16 and Q8 compressed weights.
//!
//! F16 rows expand four IEEE binary16 values at a time with the software
//! converter (portable across aarch64 CPUs without FP16 arith) and FMA
//! against the FP32 hidden state. Q8 rows reuse the KV-cache layout.

#![cfg(target_arch = "aarch64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn hsum128(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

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

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f16x4_as_f32(p: *const u16) -> float32x4_t {
    let tmp = [
        crate::embed_quant::f16_bits_to_f32(*p),
        crate::embed_quant::f16_bits_to_f32(*p.add(1)),
        crate::embed_quant::f16_bits_to_f32(*p.add(2)),
        crate::embed_quant::f16_bits_to_f32(*p.add(3)),
    ];
    vld1q_f32(tmp.as_ptr())
}

/// FP32 · F16 row: `sum_i x_i * f16_to_f32(w_i)`.
///
/// # Safety
/// Pointers must cover `len` elements.
#[target_feature(enable = "neon")]
pub unsafe fn f16_dot(x: *const f32, w: *const u16, len: usize) -> f32 {
    let chunks = len / 4;
    let mut acc = vdupq_n_f32(0.0);
    for i in 0..chunks {
        let base = i * 4;
        acc = vfmaq_f32(acc, vld1q_f32(x.add(base)), load_f16x4_as_f32(w.add(base)));
    }
    let mut result = hsum128(acc);
    let offset = chunks * 4;
    for i in offset..len {
        result += *x.add(i) * crate::embed_quant::f16_bits_to_f32(*w.add(i));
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
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(len);
        let block_len = end - start;
        let chunks = block_len / 16;
        let mut acc = vdupq_n_f32(0.0);
        for i in 0..chunks {
            let base = start + i * 16;
            let (q0, q1, q2, q3) = load_i8x16_as_f32(q.add(base));
            acc = vfmaq_f32(acc, vld1q_f32(x.add(base)), q0);
            acc = vfmaq_f32(acc, vld1q_f32(x.add(base + 4)), q1);
            acc = vfmaq_f32(acc, vld1q_f32(x.add(base + 8)), q2);
            acc = vfmaq_f32(acc, vld1q_f32(x.add(base + 12)), q3);
        }
        let mut block = hsum128(acc);
        let offset = start + chunks * 16;
        for i in offset..end {
            block += *x.add(i) * (*q.add(i) as f32);
        }
        total += block * *scales.add(b);
    }
    total
}
