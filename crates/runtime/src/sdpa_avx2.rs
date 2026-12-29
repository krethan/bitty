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

/// GQA-grouped Q8 Q·K scores on AVX2+FMA.
///
/// # Safety
/// Same pointer contracts as AVX-512 `q8_qk_group`.
#[target_feature(enable = "avx2,fma")]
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
            let mut acc = [_mm256_setzero_ps(); 8];
            for b in 0..full {
                let s = b * Q8_BLOCK;
                let sc = _mm256_set1_ps(*ks_row.add(b) * attn_scale);
                let vk0 = _mm256_mul_ps(load_i8x8_as_f32(k_row.add(s)), sc);
                let vk1 = _mm256_mul_ps(load_i8x8_as_f32(k_row.add(s + 8)), sc);
                let vk2 = _mm256_mul_ps(load_i8x8_as_f32(k_row.add(s + 16)), sc);
                let vk3 = _mm256_mul_ps(load_i8x8_as_f32(k_row.add(s + 24)), sc);
                for g in 0..kv_groups {
                    let qg = q.add(g * q_head_stride + s);
                    acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qg), vk0, acc[g]);
                    acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qg.add(8)), vk1, acc[g]);
                    acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qg.add(16)), vk2, acc[g]);
                    acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qg.add(24)), vk3, acc[g]);
                }
            }
            for g in 0..kv_groups {
                let mut val = hsum256(acc[g]);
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

/// GQA-grouped Q8 P·V accumulation on AVX2+FMA.
///
/// # Safety
/// Same pointer contracts as AVX-512 `q8_pv_group`.
#[target_feature(enable = "avx2,fma")]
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
            let vsc = _mm256_set1_ps(*vs_row.add(b));
            let vv0 = _mm256_mul_ps(load_i8x8_as_f32(v_row.add(s)), vsc);
            let vv1 = _mm256_mul_ps(load_i8x8_as_f32(v_row.add(s + 8)), vsc);
            let vv2 = _mm256_mul_ps(load_i8x8_as_f32(v_row.add(s + 16)), vsc);
            let vv3 = _mm256_mul_ps(load_i8x8_as_f32(v_row.add(s + 24)), vsc);
            for g in 0..kv_groups {
                let p = _mm256_set1_ps(*scores.add(g * attn_len + t));
                let og = out.add(g * head_dim + s);
                _mm256_storeu_ps(og, _mm256_fmadd_ps(vv0, p, _mm256_loadu_ps(og)));
                _mm256_storeu_ps(
                    og.add(8),
                    _mm256_fmadd_ps(vv1, p, _mm256_loadu_ps(og.add(8))),
                );
                _mm256_storeu_ps(
                    og.add(16),
                    _mm256_fmadd_ps(vv2, p, _mm256_loadu_ps(og.add(16))),
                );
                _mm256_storeu_ps(
                    og.add(24),
                    _mm256_fmadd_ps(vv3, p, _mm256_loadu_ps(og.add(24))),
                );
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

/// GQA-grouped FP32 Q·K scores on AVX2+FMA.
///
/// # Safety
/// Same pointer contracts as AVX-512 `f32_qk_group`.
#[target_feature(enable = "avx2,fma")]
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
    let chunks = head_dim / 8;
    let tail_start = chunks * 8;
    for t in 0..attn_len {
        let k_row = k.add(t * head_dim);
        if kv_groups <= 8 {
            let mut acc = [_mm256_setzero_ps(); 8];
            for c in 0..chunks {
                let base = c * 8;
                let vk = _mm256_loadu_ps(k_row.add(base));
                for g in 0..kv_groups {
                    acc[g] = _mm256_fmadd_ps(
                        _mm256_loadu_ps(q.add(g * q_head_stride + base)),
                        vk,
                        acc[g],
                    );
                }
            }
            for g in 0..kv_groups {
                let mut val = hsum256(acc[g]);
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

/// GQA-grouped FP32 P·V accumulation on AVX2+FMA.
///
/// # Safety
/// Same pointer contracts as AVX-512 `f32_pv_group`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn f32_pv_group(
    scores: *const f32,
    kv_groups: usize,
    v: *const f32,
    attn_len: usize,
    head_dim: usize,
    out: *mut f32,
) {
    let chunks = head_dim / 8;
    let tail_start = chunks * 8;
    for t in 0..attn_len {
        let v_row = v.add(t * head_dim);
        for c in 0..chunks {
            let base = c * 8;
            let vv = _mm256_loadu_ps(v_row.add(base));
            for g in 0..kv_groups {
                let p = _mm256_set1_ps(*scores.add(g * attn_len + t));
                let og = out.add(g * head_dim + base);
                _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, p, _mm256_loadu_ps(og)));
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
