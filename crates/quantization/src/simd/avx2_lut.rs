//! AVX2 LUT ternary GEMV/GEMM kernel using `vpshufb` (`_mm256_shuffle_epi8`)
//! on `LutLayout::TileNx4 { nr: 32 }`.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "x86_64")]

use super::int8::write_ternary_i8_scales;
use super::{avx2_enabled, ternary_scale_mode, ScaleMode};
use crate::lut::{LutLayout, LutPrepacked};
use crate::scheme::QuantizedTensor;
use std::arch::x86_64::*;

const I16_FLUSH_QUADS: usize = 64;

pub(crate) fn lut_tile_m1(
    luts_signed: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) -> bool {
    if !avx2_enabled() || packed.layout != (LutLayout::TileNx4 { nr: 32 }) {
        return false;
    }
    unsafe {
        avx2_tile_m1(luts_signed, act_scale, weight, packed, out_tile, tile_idx);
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
    if !avx2_enabled() || packed.layout != (LutLayout::TileNx4 { nr: 32 }) {
        return false;
    }
    unsafe {
        avx2_tile_multi_m(luts_signed, act_scales, weight, packed, out, m, n, tile_idx);
    }
    true
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_range_m1(
    wp_base: *const u8,
    lp_base: *const i8,
    q0: usize,
    q1: usize,
    acc_out: &mut [i32; 32],
) {
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut tot0 = _mm256_setzero_si256();
    let mut tot1 = _mm256_setzero_si256();
    let mut tot2 = _mm256_setzero_si256();
    let mut tot3 = _mm256_setzero_si256();

    let mut q = q0;
    while q < q1 {
        let q_end = (q + I16_FLUSH_QUADS).min(q1);
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();
        let mut wp = wp_base.add(q * 32);
        let mut lp = lp_base.add(q * 32);

        for _ in q..q_end {
            let l0 = _mm_loadu_si128(lp as *const __m128i);
            let l1 = _mm_loadu_si128(lp.add(16) as *const __m128i);
            let lut0 = _mm256_broadcastsi128_si256(l0);
            let lut1 = _mm256_broadcastsi128_si256(l1);
            lp = lp.add(32);

            let b = _mm256_loadu_si256(wp as *const __m256i);
            wp = wp.add(32);

            let p0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(b, mask0f));
            let p1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(b, 4), mask0f));

            acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p0)));
            acc_hi = _mm256_add_epi16(
                acc_hi,
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p0, 1)),
            );
            acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p1)));
            acc_hi = _mm256_add_epi16(
                acc_hi,
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p1, 1)),
            );
        }

        tot0 = _mm256_add_epi32(tot0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo)));
        tot1 = _mm256_add_epi32(
            tot1,
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo, 1)),
        );
        tot2 = _mm256_add_epi32(tot2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi)));
        tot3 = _mm256_add_epi32(
            tot3,
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi, 1)),
        );
        q = q_end;
    }

    let p = acc_out.as_mut_ptr();
    _mm256_storeu_si256(p as *mut __m256i, tot0);
    _mm256_storeu_si256(p.add(8) as *mut __m256i, tot1);
    _mm256_storeu_si256(p.add(16) as *mut __m256i, tot2);
    _mm256_storeu_si256(p.add(24) as *mut __m256i, tot3);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_tile_m1(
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
    let j_start = tile_idx * 32;
    let width = out_tile.len();
    let wp_base = packed.data.as_ptr().add(tile_idx * k_quads * 32);
    let lp_base = luts.as_ptr();
    let mode = ternary_scale_mode(weight, n, k);
    let mut acc = [0i32; 32];

    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let q_per_grp = gs / 4;
            let num_groups = k.div_ceil(gs);
            for grp in 0..num_groups {
                let q0 = grp * q_per_grp;
                let q1 = (q0 + q_per_grp).min(k_quads);
                avx2_range_m1(wp_base, lp_base, q0, q1, &mut acc);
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
            avx2_range_m1(wp_base, lp_base, 0, k_quads, &mut acc);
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

#[target_feature(enable = "avx2")]
unsafe fn avx2_tile_multi_m(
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
    let j_start = tile_idx * 32;
    let j_end = (j_start + 32).min(n);
    for i in 0..m {
        let row_lut = &luts_all[i * row_lut_len..(i + 1) * row_lut_len];
        let out_row = &mut out[i * n + j_start..i * n + j_end];
        avx2_tile_m1(row_lut, act_scales[i], weight, packed, out_row, tile_idx);
    }
}
