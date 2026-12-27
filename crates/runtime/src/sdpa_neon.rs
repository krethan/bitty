//! ARM NEON attention microkernels.
//!
//! FP32 Q·K uses `vfmaq_f32`. Q8 dequantizes sixteen `i8` lanes by widening
//! to i32 and converting to f32, then FMAs against the query; the per-block
//! scale is applied once after the horizontal sum (Q·K) or folded into the
//! probability (V accumulate).

#![cfg(target_arch = "aarch64")]

use crate::kv_cache::Q8_BLOCK;
use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn hsum128(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

/// Load 16 signed bytes and convert four groups of 4 to f32.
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

/// FP32 Q·K dot product.
///
/// # Safety
/// `q` and `k` must be valid for `len` f32 reads.
#[target_feature(enable = "neon")]
pub unsafe fn f32_dot(q: *const f32, k: *const f32, len: usize) -> f32 {
    let chunks = len / 4;
    let mut acc = vdupq_n_f32(0.0);
    for i in 0..chunks {
        let base = i * 4;
        acc = vfmaq_f32(acc, vld1q_f32(q.add(base)), vld1q_f32(k.add(base)));
    }
    let mut result = hsum128(acc);
    let offset = chunks * 4;
    for i in offset..len {
        result += *q.add(i) * *k.add(i);
    }
    result
}

/// Q8 Q·K: `sum_b scale_b * sum_{i in block b} q_i * k_i`.
///
/// # Safety
/// Pointers must cover `head_dim` query/key elements and `n_blocks` scales.
#[target_feature(enable = "neon")]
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
        let mut acc = vdupq_n_f32(0.0);
        for i in 0..chunks {
            let base = start + i * 16;
            let (k0, k1, k2, k3) = load_i8x16_as_f32(k.add(base));
            acc = vfmaq_f32(acc, vld1q_f32(q.add(base)), k0);
            acc = vfmaq_f32(acc, vld1q_f32(q.add(base + 4)), k1);
            acc = vfmaq_f32(acc, vld1q_f32(q.add(base + 8)), k2);
            acc = vfmaq_f32(acc, vld1q_f32(q.add(base + 12)), k3);
        }
        let mut block = hsum128(acc);
        let mut i = start + chunks * 16;
        while i + 4 <= end {
            block += hsum128(vfmaq_f32(vdupq_n_f32(0.0), vld1q_f32(q.add(i)), {
                let b0 = *k.add(i) as f32;
                let b1 = *k.add(i + 1) as f32;
                let b2 = *k.add(i + 2) as f32;
                let b3 = *k.add(i + 3) as f32;
                vld1q_f32([b0, b1, b2, b3].as_ptr())
            }));
            i += 4;
        }
        while i < end {
            block += *q.add(i) * (*k.add(i) as f32);
            i += 1;
        }
        total += block * *scales.add(b);
    }
    total
}

/// FP32 `acc += scale * v`.
///
/// # Safety
/// `v` and `acc` must be valid for `len` f32 elements.
#[target_feature(enable = "neon")]
pub unsafe fn f32_axpy(v: *const f32, scale: f32, acc: *mut f32, len: usize) {
    let vs = vdupq_n_f32(scale);
    let chunks = len / 4;
    for i in 0..chunks {
        let base = i * 4;
        let vv = vld1q_f32(v.add(base));
        let va = vld1q_f32(acc.add(base));
        vst1q_f32(acc.add(base), vfmaq_f32(va, vv, vs));
    }
    let offset = chunks * 4;
    for i in offset..len {
        *acc.add(i) += *v.add(i) * scale;
    }
}

/// Q8 `acc += prob * (v_i * scale_block)`.
///
/// # Safety
/// Pointers must cover `head_dim` values/accumulators and `n_blocks` scales.
#[target_feature(enable = "neon")]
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
        let vs = vdupq_n_f32(prob * *scales.add(b));
        let chunks = len / 16;
        for i in 0..chunks {
            let base = start + i * 16;
            let (v0, v1, v2, v3) = load_i8x16_as_f32(v.add(base));
            vst1q_f32(acc.add(base), vfmaq_f32(vld1q_f32(acc.add(base)), v0, vs));
            vst1q_f32(
                acc.add(base + 4),
                vfmaq_f32(vld1q_f32(acc.add(base + 4)), v1, vs),
            );
            vst1q_f32(
                acc.add(base + 8),
                vfmaq_f32(vld1q_f32(acc.add(base + 8)), v2, vs),
            );
            vst1q_f32(
                acc.add(base + 12),
                vfmaq_f32(vld1q_f32(acc.add(base + 12)), v3, vs),
            );
        }
        let scale = prob * *scales.add(b);
        let offset = start + chunks * 16;
        for i in offset..end {
            *acc.add(i) += (*v.add(i) as f32) * scale;
        }
    }
}
