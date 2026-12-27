//! Overflow-free INT8 integer dots for ternary (`I2_S`) and Q4 weights.
//!
//! # Math
//!
//! Activations are symmetric `i8` in `[-127, 127]`. Signed weights are
//! ternary `w ∈ {-1, 0, +1}` or Q4 `w ∈ [-7, 7]`. The exact integer dot is
//!
//! ```text
//!     d = Σ_t w_t · a_t
//! ```
//!
//! ARM NEON (`sdot` / `vmull_s8`) and the scalar reference accumulate this
//! signed product directly.
//!
//! x86 `vpdpbusd` and `vpmaddubsw` take an **unsigned** first operand, so the
//! kernels map weights to unsigned bytes with a constant zero-point `zp`:
//!
//! ```text
//!     ternary:  w_u8 = w + 1 ∈ {0, 1, 2},   zp = 1
//!     Q4:       w_u8 = w + 8 ∈ {1, …, 15},  zp = 8
//!
//!     Σ w_u8 · a = Σ w · a + zp · Σ a
//!     d          = Σ w_u8 · a − zp · Σ a
//! ```
//!
//! `Σ a` is precomputed per activation row and weight group
//! ([`crate::act_quant::QuantizedActs::group_sums`]).
//!
//! # `vpmaddubsw` saturation bounds (AVX2 / AVX-512BW)
//!
//! `_mm256_maddubs_epi16` multiplies unsigned×signed bytes and adds adjacent
//! pairs into **saturating** `i16`. Saturation must never fire:
//!
//! | weights | max \|w_u8 · a\| | max \|pair sum\| | i16 limit |
//! |---|---|---|---|
//! | ternary `{0,1,2}` × `[-127,127]` | `2×127 = 254` | `508` | `32767` |
//! | Q4 `{1..15}` × `[-127,127]` | `15×127 = 1905` | `3810` | `32767` |
//!
//! Both pair sums sit far below `i16::MAX`, so the subsequent
//! `_mm256_madd_epi16` widen-add into `i32` is exact. `vpdpbusd` accumulates
//! four `u8×i8` products into `i32` (`4×255×127 = 129540`), also exact.
//!
//! A full group of length `G` has `|d| ≤ 127 · 7 · G`. For `G ≤ 4096` that is
//! `< 2^22`, well inside `i32`.

#![allow(clippy::too_many_arguments)]

use super::{q4_from_nibble, tern_from_2bit};
use crate::scheme::QuantizedTensor;

/// Ternary unsigned zero-point (`w_u8 = w + 1`).
pub const TERNARY_ZP: i32 = 1;
/// Q4 unsigned zero-point (`w_u8 = w + 8`).
pub const Q4_ZP: i32 = 8;

/// Scalar signed ternary×i8 dot for columns `[j_start, j_end)` and
/// reduction indices `[t0, t1)`. Writes `width` accumulators.
pub fn ternary_i8_dot_scalar(
    xq: &[i8],
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    acc.fill(0);
    for (t, &aq) in xq.iter().enumerate().take(t1).skip(t0) {
        let q = t / 4;
        let pos = t % 4;
        let a = aq as i32;
        for (jj, slot) in acc.iter_mut().enumerate() {
            let byte = data[q * n + j_start + jj];
            *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
        }
    }
}

/// Scalar signed Q4×i8 dot.
pub fn q4_i8_dot_scalar(
    xq: &[i8],
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    acc.fill(0);
    for (t, &aq) in xq.iter().enumerate().take(t1).skip(t0) {
        let pair = t / 2;
        let hi = !t.is_multiple_of(2);
        let a = aq as i32;
        for (jj, slot) in acc.iter_mut().enumerate() {
            let byte = data[pair * n + j_start + jj];
            let nibble = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
            *slot += q4_from_nibble(nibble) * a;
        }
    }
}

/// Apply ternary group / row scales to integer dots.
pub fn write_ternary_i8_scales(
    acc: &[i32],
    out: &mut [f32],
    weight: &QuantizedTensor,
    j_start: usize,
    n: usize,
    k: usize,
    act_scale: f32,
    group: Option<usize>,
    accumulate: bool,
) {
    let mode = super::ternary_scale_mode(weight, n, k);
    match (mode, group) {
        (super::ScaleMode::Grouped | super::ScaleMode::GroupedShared, Some(g)) => {
            let num_groups = k.div_ceil(weight.config.group_size);
            let shared = matches!(mode, super::ScaleMode::GroupedShared);
            for (jj, slot) in out.iter_mut().enumerate() {
                let w_scale = if shared {
                    weight.scales[g]
                } else {
                    crate::ternary::ternary_group_scale(&weight.scales, num_groups, j_start + jj, g)
                };
                // Match the historical A8 kernels: shared-scale groups fold
                // `act_scale * w_scale` into one multiply; per-row groups apply
                // `w_scale` here and `act_scale` once after the last group.
                let add = if shared {
                    acc[jj] as f32 * (act_scale * w_scale)
                } else {
                    acc[jj] as f32 * w_scale
                };
                if accumulate {
                    *slot += add;
                } else {
                    *slot = add;
                }
            }
        }
        (super::ScaleMode::PerNeuron, _) => {
            for (jj, slot) in out.iter_mut().enumerate() {
                *slot = acc[jj] as f32 * act_scale * weight.scales[j_start + jj];
            }
        }
        _ => {
            let scale = act_scale * weight.scales[0];
            for (jj, slot) in out.iter_mut().enumerate() {
                *slot = acc[jj] as f32 * scale;
            }
        }
    }
}

/// Apply Q4 group scales. `act_inv_scale` is `127 / max(|x|)`.
pub fn write_q4_i8_scales(
    acc: &[i32],
    out: &mut [f32],
    weight: &QuantizedTensor,
    j_start: usize,
    num_groups: usize,
    group: usize,
    act_inv_scale: f32,
    accumulate: bool,
) {
    for (jj, slot) in out.iter_mut().enumerate() {
        let w_scale = crate::q4::q4_scale(&weight.scales, num_groups, j_start + jj, group);
        let add = acc[jj] as f32 * (w_scale / act_inv_scale);
        if accumulate {
            *slot += add;
        } else {
            *slot = add;
        }
    }
}

/// Scalar INT8 column kernel used as the bit-exact reference.
pub fn ternary_i8_cols_scalar(
    xq: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) {
    let width = j_end - j_start;
    let mut acc = vec![0i32; width];
    let mode = super::ternary_scale_mode(weight, n, k);
    match mode {
        super::ScaleMode::Grouped | super::ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            out_chunk.fill(0.0);
            let mut t = 0usize;
            let mut first = true;
            while t < k {
                let g = t / gs;
                let t_end = ((g + 1) * gs).min(k);
                ternary_i8_dot_scalar(xq, &weight.data, &mut acc, j_start, n, t, t_end);
                write_ternary_i8_scales(
                    &acc,
                    out_chunk,
                    weight,
                    j_start,
                    n,
                    k,
                    act_scale,
                    Some(g),
                    !first,
                );
                first = false;
                t = t_end;
            }
            if !matches!(mode, super::ScaleMode::GroupedShared) {
                for v in out_chunk.iter_mut() {
                    *v *= act_scale;
                }
            }
        }
        _ => {
            ternary_i8_dot_scalar(xq, &weight.data, &mut acc, j_start, n, 0, k);
            write_ternary_i8_scales(
                &acc, out_chunk, weight, j_start, n, k, act_scale, None, false,
            );
        }
    }
}

/// Scalar Q4 INT8 column kernel.
pub fn q4_i8_cols_scalar(
    xq: &[i8],
    act_inv_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) {
    let gs = weight.config.group_size;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let width = j_end - j_start;
    let mut acc = vec![0i32; width];
    out_chunk.fill(0.0);
    for g in 0..num_groups {
        let t0 = if gs > 0 { g * gs } else { 0 };
        let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
        q4_i8_dot_scalar(xq, &weight.data, &mut acc, j_start, n, t0, t1);
        write_q4_i8_scales(
            &acc,
            out_chunk,
            weight,
            j_start,
            num_groups,
            g,
            act_inv_scale,
            g > 0,
        );
    }
}

/// Scalar multi-row INT8 GEMM (reference / fallback).
pub fn ternary_i8_gemm_scalar(
    xq: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        ternary_i8_cols_scalar(
            &xq[i * k..i * k + k],
            act_scales[i],
            weight,
            &mut out[i * n..i * n + n],
            0,
            n,
            k,
            n,
        );
    }
}

/// Scalar multi-row Q4 INT8 GEMM.
pub fn q4_i8_gemm_scalar(
    xq: &[i8],
    act_inv_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        q4_i8_cols_scalar(
            &xq[i * k..i * k + k],
            act_inv_scales[i],
            weight,
            &mut out[i * n..i * n + n],
            0,
            n,
            k,
            n,
        );
    }
}
