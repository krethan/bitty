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

/// GQA-grouped Q8 Q·K scores on ARM NEON.
///
/// # Safety
/// Same pointer contracts as x86 `q8_qk_group`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub unsafe fn q8_qk_group(
    q: *const f32,
    q_head_stride: usize,
    kv_groups: usize,
    k: *const i8,
    k_scales: *const f32,
    attn_len: usize,
    head_dim: usize,
    n_blocks: usize,
    attn_scale: f32,
    softcap: f32,
    scores: *mut f32,
) {
    let full = head_dim / Q8_BLOCK;
    let has_tail = full < n_blocks;
    for t in 0..attn_len {
        let k_row = k.add(t * head_dim);
        let ks_row = k_scales.add(t * n_blocks);
        if kv_groups <= 8 {
            let mut acc = [vdupq_n_f32(0.0); 8];
            for b in 0..full {
                let s = b * Q8_BLOCK;
                let sc = vdupq_n_f32(*ks_row.add(b) * attn_scale);
                let (a0, a1, a2, a3) = load_i8x16_as_f32(k_row.add(s));
                let (b0, b1, b2, b3) = load_i8x16_as_f32(k_row.add(s + 16));
                let k0 = vmulq_f32(a0, sc);
                let k1 = vmulq_f32(a1, sc);
                let k2 = vmulq_f32(a2, sc);
                let k3 = vmulq_f32(a3, sc);
                let k4 = vmulq_f32(b0, sc);
                let k5 = vmulq_f32(b1, sc);
                let k6 = vmulq_f32(b2, sc);
                let k7 = vmulq_f32(b3, sc);
                for g in 0..kv_groups {
                    let qg = q.add(g * q_head_stride + s);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg), k0);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(4)), k1);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(8)), k2);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(12)), k3);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(16)), k4);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(20)), k5);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(24)), k6);
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(qg.add(28)), k7);
                }
            }
            for g in 0..kv_groups {
                let mut val = hsum128(acc[g]);
                if has_tail {
                    let start = full * Q8_BLOCK;
                    let sc = *ks_row.add(full) * attn_scale;
                    let qg = q.add(g * q_head_stride);
                    let mut blk = 0.0f32;
                    for i in start..head_dim {
                        blk += *qg.add(i) * (*k_row.add(i) as f32);
                    }
                    val += blk * sc;
                }
                if softcap > 0.0 {
                    val = softcap * (val / softcap).tanh();
                }
                *scores.add(g * attn_len + t) = val;
            }
        } else {
            for g in 0..kv_groups {
                let mut val = q8_dot(q.add(g * q_head_stride), k_row, ks_row, head_dim, n_blocks)
                    * attn_scale;
                if softcap > 0.0 {
                    val = softcap * (val / softcap).tanh();
                }
                *scores.add(g * attn_len + t) = val;
            }
        }
    }
}

/// GQA-grouped Q8 P·V accumulation on ARM NEON.
///
/// # Safety
/// Same pointer contracts as x86 `q8_pv_group`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q8_pv_group(
    scores: *const f32,
    kv_groups: usize,
    v: *const i8,
    v_scales: *const f32,
    attn_len: usize,
    head_dim: usize,
    n_blocks: usize,
    out: *mut f32,
) {
    let full = head_dim / Q8_BLOCK;
    let has_tail = full < n_blocks;
    for t in 0..attn_len {
        let v_row = v.add(t * head_dim);
        let vs_row = v_scales.add(t * n_blocks);
        for b in 0..full {
            let s = b * Q8_BLOCK;
            let vsc = vdupq_n_f32(*vs_row.add(b));
            let (a0, a1, a2, a3) = load_i8x16_as_f32(v_row.add(s));
            let (b0, b1, b2, b3) = load_i8x16_as_f32(v_row.add(s + 16));
            let v0 = vmulq_f32(a0, vsc);
            let v1 = vmulq_f32(a1, vsc);
            let v2 = vmulq_f32(a2, vsc);
            let v3 = vmulq_f32(a3, vsc);
            let v4 = vmulq_f32(b0, vsc);
            let v5 = vmulq_f32(b1, vsc);
            let v6 = vmulq_f32(b2, vsc);
            let v7 = vmulq_f32(b3, vsc);
            for g in 0..kv_groups {
                let p = *scores.add(g * attn_len + t);
                let og = out.add(g * head_dim + s);
                vst1q_f32(og, vfmaq_n_f32(vld1q_f32(og), v0, p));
                vst1q_f32(og.add(4), vfmaq_n_f32(vld1q_f32(og.add(4)), v1, p));
                vst1q_f32(og.add(8), vfmaq_n_f32(vld1q_f32(og.add(8)), v2, p));
                vst1q_f32(og.add(12), vfmaq_n_f32(vld1q_f32(og.add(12)), v3, p));
                vst1q_f32(og.add(16), vfmaq_n_f32(vld1q_f32(og.add(16)), v4, p));
                vst1q_f32(og.add(20), vfmaq_n_f32(vld1q_f32(og.add(20)), v5, p));
                vst1q_f32(og.add(24), vfmaq_n_f32(vld1q_f32(og.add(24)), v6, p));
                vst1q_f32(og.add(28), vfmaq_n_f32(vld1q_f32(og.add(28)), v7, p));
            }
        }
        if has_tail {
            let start = full * Q8_BLOCK;
            let vsc = *vs_row.add(full);
            for g in 0..kv_groups {
                let sc = *scores.add(g * attn_len + t) * vsc;
                let og = out.add(g * head_dim);
                for i in start..head_dim {
                    *og.add(i) += (*v_row.add(i) as f32) * sc;
                }
            }
        }
    }
}

/// GQA-grouped FP32 Q·K scores on ARM NEON.
///
/// # Safety
/// Same pointer contracts as x86 `f32_qk_group`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub unsafe fn f32_qk_group(
    q: *const f32,
    q_head_stride: usize,
    kv_groups: usize,
    k: *const f32,
    attn_len: usize,
    head_dim: usize,
    attn_scale: f32,
    softcap: f32,
    scores: *mut f32,
) {
    let chunks = head_dim / 4;
    let tail_start = chunks * 4;
    for t in 0..attn_len {
        let k_row = k.add(t * head_dim);
        if kv_groups <= 8 {
            let mut acc = [vdupq_n_f32(0.0); 8];
            for c in 0..chunks {
                let base = c * 4;
                let vk = vld1q_f32(k_row.add(base));
                for g in 0..kv_groups {
                    acc[g] = vfmaq_f32(acc[g], vld1q_f32(q.add(g * q_head_stride + base)), vk);
                }
            }
            for g in 0..kv_groups {
                let mut val = hsum128(acc[g]);
                let qg = q.add(g * q_head_stride);
                for i in tail_start..head_dim {
                    val += *qg.add(i) * *k_row.add(i);
                }
                val *= attn_scale;
                if softcap > 0.0 {
                    val = softcap * (val / softcap).tanh();
                }
                *scores.add(g * attn_len + t) = val;
            }
        } else {
            for g in 0..kv_groups {
                let mut val = f32_dot(q.add(g * q_head_stride), k_row, head_dim) * attn_scale;
                if softcap > 0.0 {
                    val = softcap * (val / softcap).tanh();
                }
                *scores.add(g * attn_len + t) = val;
            }
        }
    }
}

/// GQA-grouped FP32 P·V accumulation on ARM NEON.
///
/// # Safety
/// Same pointer contracts as x86 `f32_pv_group`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn f32_pv_group(
    scores: *const f32,
    kv_groups: usize,
    v: *const f32,
    attn_len: usize,
    head_dim: usize,
    out: *mut f32,
) {
    let chunks = head_dim / 4;
    let tail_start = chunks * 4;
    for t in 0..attn_len {
        let v_row = v.add(t * head_dim);
        for c in 0..chunks {
            let base = c * 4;
            let vv = vld1q_f32(v_row.add(base));
            for g in 0..kv_groups {
                let p = *scores.add(g * attn_len + t);
                let og = out.add(g * head_dim + base);
                vst1q_f32(og, vfmaq_n_f32(vld1q_f32(og), vv, p));
            }
        }
        for i in tail_start..head_dim {
            let vv = *v_row.add(i);
            for g in 0..kv_groups {
                *out.add(g * head_dim + i) += vv * *scores.add(g * attn_len + t);
            }
        }
    }
}
