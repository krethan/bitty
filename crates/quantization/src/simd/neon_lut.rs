//! ARM NEON LUT ternary GEMV/GEMM kernel using `vqtbl1q_s8` + `vaddw_s8`/`vaddw_high_s8`
//! on `LutLayout::TileNx4 { nr: 16 }`.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "aarch64")]

use super::int8::write_ternary_i8_scales;
use super::{neon_enabled, ternary_scale_mode, ScaleMode};
use crate::lut::{LutLayout, LutPrepacked};
use crate::scheme::QuantizedTensor;
use std::arch::aarch64::*;

const I16_FLUSH_QUADS: usize = 64;

pub(crate) fn lut_tile_m1(
    luts_signed: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) -> bool {
    if !neon_enabled() || packed.layout != (LutLayout::TileNx4 { nr: 16 }) {
        return false;
    }
    unsafe {
        neon_tile_m1(luts_signed, act_scale, weight, packed, out_tile, tile_idx);
    }
    true
}

pub(crate) fn lut_tile_multi_m(
    luts_signed: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) -> bool {
    if !neon_enabled() || packed.layout != (LutLayout::TileNx4 { nr: 16 }) {
        return false;
    }
    unsafe {
        neon_tile_multi_m(luts_signed, act_scales, weight, packed, out, m, n, tile_idx);
    }
    true
}

unsafe fn neon_range_m1(
    wp_base: *const u8,
    lp_base: *const i8,
    q0: usize,
    q1: usize,
    acc_out: &mut [i32; 16],
) {
    let mask0f = vdupq_n_u8(0x0F);
    let mut tot0 = vdupq_n_s32(0);
    let mut tot1 = vdupq_n_s32(0);
    let mut tot2 = vdupq_n_s32(0);
    let mut tot3 = vdupq_n_s32(0);

    let mut q = q0;
    while q < q1 {
        let q_end = (q + I16_FLUSH_QUADS).min(q1);
        let mut acc_lo = vdupq_n_s16(0);
        let mut acc_hi = vdupq_n_s16(0);
        let mut wp = wp_base.add(q * 16);
        let mut lp = lp_base.add(q * 32);

        for _ in q..q_end {
            let lut0 = vld1q_s8(lp);
            let lut1 = vld1q_s8(lp.add(16));
            lp = lp.add(32);

            let b = vld1q_u8(wp);
            wp = wp.add(16);

            let p0 = vqtbl1q_s8(lut0, vandq_u8(b, mask0f));
            let p1 = vqtbl1q_s8(lut1, vshrq_n_u8(b, 4));

            acc_lo = vaddw_s8(acc_lo, vget_low_s8(p0));
            acc_hi = vaddw_high_s8(acc_hi, p0);
            acc_lo = vaddw_s8(acc_lo, vget_low_s8(p1));
            acc_hi = vaddw_high_s8(acc_hi, p1);
        }

        tot0 = vaddw_s16(tot0, vget_low_s16(acc_lo));
        tot1 = vaddw_high_s16(tot1, acc_lo);
        tot2 = vaddw_s16(tot2, vget_low_s16(acc_hi));
        tot3 = vaddw_high_s16(tot3, acc_hi);
        q = q_end;
    }

    let p = acc_out.as_mut_ptr();
    vst1q_s32(p, tot0);
    vst1q_s32(p.add(4), tot1);
    vst1q_s32(p.add(8), tot2);
    vst1q_s32(p.add(12), tot3);
}

unsafe fn neon_tile_m1(
    luts: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) {
    let n = packed.n;
    let k = packed.k;
    let k_quads = packed.k_padded / 4;
    let j_start = tile_idx * 16;
    let width = out_tile.len();
    let wp_base = packed.data.as_ptr().add(tile_idx * k_quads * 16);
    let lp_base = luts.as_ptr();
    let mode = ternary_scale_mode(weight, n, k);
    let mut acc = [0i32; 16];

    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let q_per_grp = gs / 4;
            let num_groups = k.div_ceil(gs);
            for grp in 0..num_groups {
                let q0 = grp * q_per_grp;
                let q1 = (q0 + q_per_grp).min(k_quads);
                neon_range_m1(wp_base, lp_base, q0, q1, &mut acc);
                write_ternary_i8_scales(
                    &acc[..width],
                    out_tile,
                    weight,
                    j_start,
                    n,
                    k,
                    act_scale,
                    Some(grp),
                    grp > 0,
                );
            }
            if matches!(mode, ScaleMode::Grouped) {
                for slot in out_tile.iter_mut() {
                    *slot *= act_scale;
                }
            }
        }
        _ => {
            neon_range_m1(wp_base, lp_base, 0, k_quads, &mut acc);
            write_ternary_i8_scales(
                &acc[..width],
                out_tile,
                weight,
                j_start,
                n,
                k,
                act_scale,
                None,
                false,
            );
        }
    }
}

unsafe fn neon_tile_multi_m(
    luts_all: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) {
    let k_quads = packed.k_padded / 4;
    let row_lut_len = k_quads * 32;
    let j_start = tile_idx * 16;
    let j_end = (j_start + 16).min(n);
    for i in 0..m {
        let row_lut = &luts_all[i * row_lut_len..(i + 1) * row_lut_len];
        let out_row = &mut out[i * n + j_start..i * n + j_end];
        neon_tile_m1(row_lut, act_scales[i], weight, packed, out_row, tile_idx);
    }
}
