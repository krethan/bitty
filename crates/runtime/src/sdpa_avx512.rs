//! AVX-512 attention microkernels.
//!
//! FP32 Q·K uses `_mm512_fmadd_ps`. Q8 dequantizes sixteen `i8` lanes with
//! `vpmovsxbd` + `vcvtdq2ps`, then FMAs against the query; the per-block
//! scale is applied once after the horizontal sum (Q·K) or folded into the
//! probability (V accumulate).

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

/// FP32 Q·K dot product.
///
/// # Safety
/// `q` and `k` must be valid for `len` f32 reads.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f32_dot(q: *const f32, k: *const f32, len: usize) -> f32 {
    let chunks = len / 16;
    let mut acc = _mm512_setzero_ps();
    for i in 0..chunks {
        let base = i * 16;
        let vq = _mm512_loadu_ps(q.add(base));
        let vk = _mm512_loadu_ps(k.add(base));
        acc = _mm512_fmadd_ps(vq, vk, acc);
    }
    let mut result = _mm512_reduce_add_ps(acc);
    let offset = chunks * 16;
    for i in offset..len {
        result += *q.add(i) * *k.add(i);
    }
    result
}

/// Q8 Q·K: `sum_b scale_b * sum_{i in block b} q_i * k_i`.
///
/// # Safety
/// Pointers must cover `head_dim` query/key elements and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        let mut acc = _mm512_setzero_ps();
        for i in 0..chunks {
            let base = start + i * 16;
            let vq = _mm512_loadu_ps(q.add(base));
            let vk = load_i8x16_as_f32(k.add(base));
            acc = _mm512_fmadd_ps(vq, vk, acc);
        }
        let mut block = _mm512_reduce_add_ps(acc);
        let offset = start + chunks * 16;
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn f32_axpy(v: *const f32, scale: f32, acc: *mut f32, len: usize) {
    let vs = _mm512_set1_ps(scale);
    let chunks = len / 16;
    for i in 0..chunks {
        let base = i * 16;
        let vv = _mm512_loadu_ps(v.add(base));
        let va = _mm512_loadu_ps(acc.add(base));
        _mm512_storeu_ps(acc.add(base), _mm512_fmadd_ps(vv, vs, va));
    }
    let offset = chunks * 16;
    for i in offset..len {
        *acc.add(i) += *v.add(i) * scale;
    }
}

/// Q8 `acc += prob * (v_i * scale_block)`.
///
/// # Safety
/// Pointers must cover `head_dim` values/accumulators and `n_blocks` scales.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        let vs = _mm512_set1_ps(prob * *scales.add(b));
        let chunks = len / 16;
        for i in 0..chunks {
            let base = start + i * 16;
            let vv = load_i8x16_as_f32(v.add(base));
            let va = _mm512_loadu_ps(acc.add(base));
            _mm512_storeu_ps(acc.add(base), _mm512_fmadd_ps(vv, vs, va));
        }
        let scale = prob * *scales.add(b);
        let offset = start + chunks * 16;
        for i in offset..end {
            *acc.add(i) += (*v.add(i) as f32) * scale;
        }
    }
}

/// GQA-grouped Q8 Q·K scores over `attn_len` consecutive keys for `kv_groups`
/// query heads sharing one KV head. Loads & dequantizes each K row once across
/// all query heads in the group.
///
/// # Safety
/// `q` covers `kv_groups * q_head_stride` floats (`head_dim` per head),
/// `k` covers `attn_len * head_dim` bytes, `k_scales` covers `attn_len * n_blocks`
/// floats, and `scores` covers `kv_groups * attn_len` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        if t + 2 < attn_len {
            _mm_prefetch(k.add((t + 2) * head_dim), _MM_HINT_T0);
        }
        // Fast specialized path for kv_groups <= 8 (covers GQA 2, 3, 4, 8 and MHA 1).
        if kv_groups <= 8 {
            let mut acc = [_mm512_setzero_ps(); 8];
            for b in 0..full {
                let s = b * Q8_BLOCK;
                let sc = _mm512_set1_ps(*ks_row.add(b) * attn_scale);
                let vk0 = _mm512_mul_ps(load_i8x16_as_f32(k_row.add(s)), sc);
                let vk1 = _mm512_mul_ps(load_i8x16_as_f32(k_row.add(s + 16)), sc);
                for g in 0..kv_groups {
                    let qg = q.add(g * q_head_stride + s);
                    acc[g] = _mm512_fmadd_ps(_mm512_loadu_ps(qg), vk0, acc[g]);
                    acc[g] = _mm512_fmadd_ps(_mm512_loadu_ps(qg.add(16)), vk1, acc[g]);
                }
            }
            for g in 0..kv_groups {
                let mut val = _mm512_reduce_add_ps(acc[g]);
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

/// GQA-grouped Q8 P·V accumulation over `attn_len` consecutive values for
/// `kv_groups` query heads sharing one KV head. Loads & dequantizes each V
/// row once across all query heads in the group.
///
/// # Safety
/// `scores` covers `kv_groups * attn_len` floats, `v` covers `attn_len * head_dim`
/// bytes, `v_scales` covers `attn_len * n_blocks` floats, and `out` covers
/// `kv_groups * head_dim` floats (must be zero-initialized).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        if t + 2 < attn_len {
            _mm_prefetch(v.add((t + 2) * head_dim), _MM_HINT_T0);
        }
        for b in 0..full {
            let s = b * Q8_BLOCK;
            let vsc = _mm512_set1_ps(*vs_row.add(b));
            let vv0 = _mm512_mul_ps(load_i8x16_as_f32(v_row.add(s)), vsc);
            let vv1 = _mm512_mul_ps(load_i8x16_as_f32(v_row.add(s + 16)), vsc);
            for g in 0..kv_groups {
                let p = _mm512_set1_ps(*scores.add(g * attn_len + t));
                let og = out.add(g * head_dim + s);
                _mm512_storeu_ps(og, _mm512_fmadd_ps(vv0, p, _mm512_loadu_ps(og)));
                _mm512_storeu_ps(
                    og.add(16),
                    _mm512_fmadd_ps(vv1, p, _mm512_loadu_ps(og.add(16))),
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

/// GQA-grouped FP32 Q·K scores over `attn_len` keys.
///
/// # Safety
/// Same pointer contracts as [`q8_qk_group`], with FP32 `k`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
    let chunks = head_dim / 16;
    let tail_start = chunks * 16;
    for t in 0..attn_len {
        let k_row = k.add(t * head_dim);
        if t + 2 < attn_len {
            _mm_prefetch(k.add((t + 2) * head_dim) as *const i8, _MM_HINT_T0);
        }
        if kv_groups <= 8 {
            let mut acc = [_mm512_setzero_ps(); 8];
            for c in 0..chunks {
                let base = c * 16;
                let vk = _mm512_loadu_ps(k_row.add(base));
                for g in 0..kv_groups {
                    acc[g] = _mm512_fmadd_ps(
                        _mm512_loadu_ps(q.add(g * q_head_stride + base)),
                        vk,
                        acc[g],
                    );
                }
            }
            for g in 0..kv_groups {
                let mut val = _mm512_reduce_add_ps(acc[g]);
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

/// GQA-grouped FP32 P·V accumulation over `attn_len` values.
///
/// # Safety
/// Same pointer contracts as [`q8_pv_group`], with FP32 `v`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn f32_pv_group(
    scores: *const f32,
    kv_groups: usize,
    v: *const f32,
    attn_len: usize,
    head_dim: usize,
    out: *mut f32,
) {
    let chunks = head_dim / 16;
    let tail_start = chunks * 16;
    for t in 0..attn_len {
        let v_row = v.add(t * head_dim);
        if t + 2 < attn_len {
            _mm_prefetch(v.add((t + 2) * head_dim) as *const i8, _MM_HINT_T0);
        }
        for c in 0..chunks {
            let base = c * 16;
            let vv = _mm512_loadu_ps(v_row.add(base));
            for g in 0..kv_groups {
                let p = _mm512_set1_ps(*scores.add(g * attn_len + t));
                let og = out.add(g * head_dim + base);
                _mm512_storeu_ps(og, _mm512_fmadd_ps(vv, p, _mm512_loadu_ps(og)));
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
