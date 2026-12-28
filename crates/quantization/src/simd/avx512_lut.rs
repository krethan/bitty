//! AVX-512 LUT ternary GEMV/GEMM kernels:
//! - VBMI + VNNI (`vpermb` + `vpdpbusd`) on `LutLayout::Vbmi64x16`
//! - AVX-512BW (`vpshufb` + `vpmovsxbw` + `vpaddw`) on `LutLayout::TileNx4 { nr: 64 }`

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "x86_64")]

use super::int8::write_ternary_i8_scales;
use super::{avx512_enabled, avx512_lut_use_vbmi_vnni, ternary_scale_mode, ScaleMode};
use crate::lut::{LutLayout, LutPrepacked};
use crate::scheme::QuantizedTensor;
use std::arch::x86_64::*;

/// Flush `i16` accumulators into `i32` every 64 quads (128 pairs = 256 k-elements).
/// Max magnitude per pair is 127, so 128 * 127 = 16,256 << 32,767 (zero overflow).
const I16_FLUSH_QUADS: usize = 64;

pub(crate) fn lut_tile_m1(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    match packed.layout {
        LutLayout::Vbmi64x16 => {
            if !avx512_lut_use_vbmi_vnni() {
                return false;
            }
            let luts = match luts_vbmi {
                Some(l) => l,
                None => return false,
            };
            unsafe {
                vbmi_vnni_tile_m1(luts, act_scale, weight, packed, out_tile, tile_idx);
            }
            true
        }
        LutLayout::TileNx4 { nr: 64 } => {
            let luts = match luts_signed {
                Some(l) => l,
                None => return false,
            };
            unsafe {
                avx512bw_tile_m1(luts, act_scale, weight, packed, out_tile, tile_idx);
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn lut_tile_multi_m(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scales: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    match packed.layout {
        LutLayout::Vbmi64x16 => {
            if !avx512_lut_use_vbmi_vnni() {
                return false;
            }
            let luts = match luts_vbmi {
                Some(l) => l,
                None => return false,
            };
            unsafe {
                vbmi_vnni_tile_multi_m(luts, act_scales, weight, packed, out, m, n, tile_idx);
            }
            true
        }
        LutLayout::TileNx4 { nr: 64 } => {
            let luts = match luts_signed {
                Some(l) => l,
                None => return false,
            };
            unsafe {
                avx512bw_tile_multi_m(luts, act_scales, weight, packed, out, m, n, tile_idx);
            }
            true
        }
        _ => false,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn vbmi_vnni_range_m1(
    wp_base: *const u8,
    lp_base: *const u8,
    g0: usize,
    g1: usize,
    acc_out: &mut [i32; 64],
) {
    let mask0f = _mm512_set1_epi8(0x0F);
    let lane_off = _mm512_set1_epi32(0x3020_1000u32 as i32);
    let ones = _mm512_set1_epi8(1);

    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut acc2 = _mm512_setzero_si512();
    let mut acc3 = _mm512_setzero_si512();

    let mut wp = wp_base.add(g0 * 256);
    let mut lp = lp_base.add(g0 * 128);
    let count = g1 - g0;

    for _ in 0..count {
        _mm_prefetch(wp.add(512) as *const i8, _MM_HINT_T0);
        _mm_prefetch(wp.add(576) as *const i8, _MM_HINT_T0);
        _mm_prefetch(wp.add(640) as *const i8, _MM_HINT_T0);
        _mm_prefetch(wp.add(704) as *const i8, _MM_HINT_T0);

        let lut_lo = _mm512_loadu_si512(lp as *const __m512i);
        let lut_hi = _mm512_loadu_si512(lp.add(64) as *const __m512i);
        lp = lp.add(128);

        let b0 = _mm512_loadu_si512(wp as *const __m512i);
        let b1 = _mm512_loadu_si512(wp.add(64) as *const __m512i);
        let b2 = _mm512_loadu_si512(wp.add(128) as *const __m512i);
        let b3 = _mm512_loadu_si512(wp.add(192) as *const __m512i);
        wp = wp.add(256);

        let lo0 = _mm512_ternarylogic_epi32(b0, mask0f, lane_off, 0xEA);
        let lo1 = _mm512_ternarylogic_epi32(b1, mask0f, lane_off, 0xEA);
        let lo2 = _mm512_ternarylogic_epi32(b2, mask0f, lane_off, 0xEA);
        let lo3 = _mm512_ternarylogic_epi32(b3, mask0f, lane_off, 0xEA);

        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_permutexvar_epi8(lo0, lut_lo), ones);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_permutexvar_epi8(lo1, lut_lo), ones);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_permutexvar_epi8(lo2, lut_lo), ones);
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_permutexvar_epi8(lo3, lut_lo), ones);

        let hi0 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b0, 4), mask0f, lane_off, 0xEA);
        let hi1 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b1, 4), mask0f, lane_off, 0xEA);
        let hi2 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b2, 4), mask0f, lane_off, 0xEA);
        let hi3 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b3, 4), mask0f, lane_off, 0xEA);

        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_permutexvar_epi8(hi0, lut_hi), ones);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_permutexvar_epi8(hi1, lut_hi), ones);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_permutexvar_epi8(hi2, lut_hi), ones);
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_permutexvar_epi8(hi3, lut_hi), ones);
    }

    let bias = _mm512_set1_epi32((count * 1024) as i32);
    let p = acc_out.as_mut_ptr();
    _mm512_storeu_si512(p as *mut __m512i, _mm512_sub_epi32(acc0, bias));
    _mm512_storeu_si512(p.add(16) as *mut __m512i, _mm512_sub_epi32(acc1, bias));
    _mm512_storeu_si512(p.add(32) as *mut __m512i, _mm512_sub_epi32(acc2, bias));
    _mm512_storeu_si512(p.add(48) as *mut __m512i, _mm512_sub_epi32(acc3, bias));
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn vbmi_vnni_tile_m1(
    luts: &[u8],
    act_scale: f32,
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) {
    let n = packed.n;
    let k = packed.k;
    let k_groups = packed.k_padded / 16;
    let j_start = tile_idx * 64;
    let width = out_tile.len();
    let wp_base = packed.data.as_ptr().add(tile_idx * k_groups * 256);
    let lp_base = luts.as_ptr();
    let mode = ternary_scale_mode(weight, n, k);
    let mut acc = [0i32; 64];

    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            debug_assert!(gs.is_multiple_of(16));
            let g_per_grp = gs / 16;
            let num_groups = k.div_ceil(gs);
            for grp in 0..num_groups {
                let g0 = grp * g_per_grp;
                let g1 = (g0 + g_per_grp).min(k_groups);
                vbmi_vnni_range_m1(wp_base, lp_base, g0, g1, &mut acc);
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
            vbmi_vnni_range_m1(wp_base, lp_base, 0, k_groups, &mut acc);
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

/// Batched VBMI+VNNI kernel: processes 4 input tokens simultaneously against
/// one 64-row tile (reusing each 64-byte weight load 4x across the 4 tokens).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn vbmi_vnni_range_mr4(
    wp_base: *const u8,
    lp0_base: *const u8,
    lp1_base: *const u8,
    lp2_base: *const u8,
    lp3_base: *const u8,
    g0: usize,
    g1: usize,
    acc_out: &mut [[i32; 64]; 4],
) {
    let mask0f = _mm512_set1_epi8(0x0F);
    let lane_off = _mm512_set1_epi32(0x3020_1000u32 as i32);
    let ones = _mm512_set1_epi8(1);
    let count = g1 - g0;
    let bias = _mm512_set1_epi32((count * 1024) as i32);

    // Process 2 sub-tiles (32 rows) x 4 tokens = 8 ZMM accumulators at a time.
    for half in 0..2usize {
        let mut a00 = _mm512_setzero_si512();
        let mut a01 = _mm512_setzero_si512();
        let mut a10 = _mm512_setzero_si512();
        let mut a11 = _mm512_setzero_si512();
        let mut a20 = _mm512_setzero_si512();
        let mut a21 = _mm512_setzero_si512();
        let mut a30 = _mm512_setzero_si512();
        let mut a31 = _mm512_setzero_si512();

        let mut wp = wp_base.add(g0 * 256 + half * 128);
        let mut lp0 = lp0_base.add(g0 * 128);
        let mut lp1 = lp1_base.add(g0 * 128);
        let mut lp2 = lp2_base.add(g0 * 128);
        let mut lp3 = lp3_base.add(g0 * 128);

        for _ in 0..count {
            let b0 = _mm512_loadu_si512(wp as *const __m512i);
            let b1 = _mm512_loadu_si512(wp.add(64) as *const __m512i);
            wp = wp.add(256);

            let lo0 = _mm512_ternarylogic_epi32(b0, mask0f, lane_off, 0xEA);
            let lo1 = _mm512_ternarylogic_epi32(b1, mask0f, lane_off, 0xEA);
            let hi0 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b0, 4), mask0f, lane_off, 0xEA);
            let hi1 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(b1, 4), mask0f, lane_off, 0xEA);

            let l0_lo = _mm512_loadu_si512(lp0 as *const __m512i);
            let l0_hi = _mm512_loadu_si512(lp0.add(64) as *const __m512i);
            lp0 = lp0.add(128);
            a00 = _mm512_dpbusd_epi32(a00, _mm512_permutexvar_epi8(lo0, l0_lo), ones);
            a01 = _mm512_dpbusd_epi32(a01, _mm512_permutexvar_epi8(lo1, l0_lo), ones);
            a00 = _mm512_dpbusd_epi32(a00, _mm512_permutexvar_epi8(hi0, l0_hi), ones);
            a01 = _mm512_dpbusd_epi32(a01, _mm512_permutexvar_epi8(hi1, l0_hi), ones);

            let l1_lo = _mm512_loadu_si512(lp1 as *const __m512i);
            let l1_hi = _mm512_loadu_si512(lp1.add(64) as *const __m512i);
            lp1 = lp1.add(128);
            a10 = _mm512_dpbusd_epi32(a10, _mm512_permutexvar_epi8(lo0, l1_lo), ones);
            a11 = _mm512_dpbusd_epi32(a11, _mm512_permutexvar_epi8(lo1, l1_lo), ones);
            a10 = _mm512_dpbusd_epi32(a10, _mm512_permutexvar_epi8(hi0, l1_hi), ones);
            a11 = _mm512_dpbusd_epi32(a11, _mm512_permutexvar_epi8(hi1, l1_hi), ones);

            let l2_lo = _mm512_loadu_si512(lp2 as *const __m512i);
            let l2_hi = _mm512_loadu_si512(lp2.add(64) as *const __m512i);
            lp2 = lp2.add(128);
            a20 = _mm512_dpbusd_epi32(a20, _mm512_permutexvar_epi8(lo0, l2_lo), ones);
            a21 = _mm512_dpbusd_epi32(a21, _mm512_permutexvar_epi8(lo1, l2_lo), ones);
            a20 = _mm512_dpbusd_epi32(a20, _mm512_permutexvar_epi8(hi0, l2_hi), ones);
            a21 = _mm512_dpbusd_epi32(a21, _mm512_permutexvar_epi8(hi1, l2_hi), ones);

            let l3_lo = _mm512_loadu_si512(lp3 as *const __m512i);
            let l3_hi = _mm512_loadu_si512(lp3.add(64) as *const __m512i);
            lp3 = lp3.add(128);
            a30 = _mm512_dpbusd_epi32(a30, _mm512_permutexvar_epi8(lo0, l3_lo), ones);
            a31 = _mm512_dpbusd_epi32(a31, _mm512_permutexvar_epi8(lo1, l3_lo), ones);
            a30 = _mm512_dpbusd_epi32(a30, _mm512_permutexvar_epi8(hi0, l3_hi), ones);
            a31 = _mm512_dpbusd_epi32(a31, _mm512_permutexvar_epi8(hi1, l3_hi), ones);
        }

        let off = half * 32;
        _mm512_storeu_si512(
            acc_out[0].as_mut_ptr().add(off) as *mut __m512i,
            _mm512_sub_epi32(a00, bias),
        );
        _mm512_storeu_si512(
            acc_out[0].as_mut_ptr().add(off + 16) as *mut __m512i,
            _mm512_sub_epi32(a01, bias),
        );
        _mm512_storeu_si512(
            acc_out[1].as_mut_ptr().add(off) as *mut __m512i,
            _mm512_sub_epi32(a10, bias),
        );
        _mm512_storeu_si512(
            acc_out[1].as_mut_ptr().add(off + 16) as *mut __m512i,
            _mm512_sub_epi32(a11, bias),
        );
        _mm512_storeu_si512(
            acc_out[2].as_mut_ptr().add(off) as *mut __m512i,
            _mm512_sub_epi32(a20, bias),
        );
        _mm512_storeu_si512(
            acc_out[2].as_mut_ptr().add(off + 16) as *mut __m512i,
            _mm512_sub_epi32(a21, bias),
        );
        _mm512_storeu_si512(
            acc_out[3].as_mut_ptr().add(off) as *mut __m512i,
            _mm512_sub_epi32(a30, bias),
        );
        _mm512_storeu_si512(
            acc_out[3].as_mut_ptr().add(off + 16) as *mut __m512i,
            _mm512_sub_epi32(a31, bias),
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn vbmi_vnni_tile_multi_m(
    luts_all: &[u8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    packed: &LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) {
    let k = packed.k;
    let k_groups = packed.k_padded / 16;
    let row_lut_bytes = k_groups * 128;
    let j_start = tile_idx * 64;
    let j_end = (j_start + 64).min(n);
    let width = j_end - j_start;
    let wp_base = packed.data.as_ptr().add(tile_idx * k_groups * 256);
    let mode = ternary_scale_mode(weight, n, k);

    let mut i = 0usize;
    while i + 4 <= m {
        let lp0 = luts_all.as_ptr().add(i * row_lut_bytes);
        let lp1 = luts_all.as_ptr().add((i + 1) * row_lut_bytes);
        let lp2 = luts_all.as_ptr().add((i + 2) * row_lut_bytes);
        let lp3 = luts_all.as_ptr().add((i + 3) * row_lut_bytes);
        let mut acc4 = [[0i32; 64]; 4];

        match mode {
            ScaleMode::Grouped | ScaleMode::GroupedShared => {
                let gs = weight.config.group_size;
                let g_per_grp = gs / 16;
                let num_groups = k.div_ceil(gs);
                for grp in 0..num_groups {
                    let g0 = grp * g_per_grp;
                    let g1 = (g0 + g_per_grp).min(k_groups);
                    vbmi_vnni_range_mr4(wp_base, lp0, lp1, lp2, lp3, g0, g1, &mut acc4);
                    for r in 0..4 {
                        let out_row = &mut out[(i + r) * n + j_start..(i + r) * n + j_end];
                        write_ternary_i8_scales(
                            &acc4[r][..width],
                            out_row,
                            weight,
                            j_start,
                            n,
                            k,
                            act_scales[i + r],
                            Some(grp),
                            grp > 0,
                        );
                    }
                }
                if matches!(mode, ScaleMode::Grouped) {
                    for r in 0..4 {
                        let s = act_scales[i + r];
                        for slot in &mut out[(i + r) * n + j_start..(i + r) * n + j_end] {
                            *slot *= s;
                        }
                    }
                }
            }
            _ => {
                vbmi_vnni_range_mr4(wp_base, lp0, lp1, lp2, lp3, 0, k_groups, &mut acc4);
                for r in 0..4 {
                    let out_row = &mut out[(i + r) * n + j_start..(i + r) * n + j_end];
                    write_ternary_i8_scales(
                        &acc4[r][..width],
                        out_row,
                        weight,
                        j_start,
                        n,
                        k,
                        act_scales[i + r],
                        None,
                        false,
                    );
                }
            }
        }
        i += 4;
    }

    while i < m {
        let row_lut = &luts_all[i * row_lut_bytes..(i + 1) * row_lut_bytes];
        let out_row = &mut out[i * n + j_start..i * n + j_end];
        vbmi_vnni_tile_m1(row_lut, act_scales[i], weight, packed, out_row, tile_idx);
        i += 1;
    }
}

// =========================================================================
// AVX-512BW vpshufb fallback (for CPUs with AVX-512BW but without VBMI)
// =========================================================================

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn avx512bw_range_m1(
    wp_base: *const u8,
    lp_base: *const i8,
    q0: usize,
    q1: usize,
    acc_out: &mut [i32; 64],
) {
    let mask0f = _mm512_set1_epi8(0x0F);
    let mut tot0 = _mm512_setzero_si512();
    let mut tot1 = _mm512_setzero_si512();
    let mut tot2 = _mm512_setzero_si512();
    let mut tot3 = _mm512_setzero_si512();

    let mut q = q0;
    while q < q1 {
        let q_end = (q + I16_FLUSH_QUADS).min(q1);
        let mut acc_lo = _mm512_setzero_si512();
        let mut acc_hi = _mm512_setzero_si512();
        let mut wp = wp_base.add(q * 64);
        let mut lp = lp_base.add(q * 32);

        for _ in q..q_end {
            let lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(lp as *const __m128i));
            let lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(lp.add(16) as *const __m128i));
            lp = lp.add(32);

            let b = _mm512_loadu_si512(wp as *const __m512i);
            wp = wp.add(64);

            let p0 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(b, mask0f));
            let p1 = _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(b, 4), mask0f));

            acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(p0)));
            acc_hi = _mm512_add_epi16(
                acc_hi,
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(p0, 1)),
            );
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(p1)));
            acc_hi = _mm512_add_epi16(
                acc_hi,
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(p1, 1)),
            );
        }

        tot0 = _mm512_add_epi32(tot0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_lo)));
        tot1 = _mm512_add_epi32(
            tot1,
            _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_lo, 1)),
        );
        tot2 = _mm512_add_epi32(tot2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_hi)));
        tot3 = _mm512_add_epi32(
            tot3,
            _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_hi, 1)),
        );
        q = q_end;
    }

    let p = acc_out.as_mut_ptr();
    _mm512_storeu_si512(p as *mut __m512i, tot0);
    _mm512_storeu_si512(p.add(16) as *mut __m512i, tot1);
    _mm512_storeu_si512(p.add(32) as *mut __m512i, tot2);
    _mm512_storeu_si512(p.add(48) as *mut __m512i, tot3);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn avx512bw_tile_m1(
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
    let j_start = tile_idx * 64;
    let width = out_tile.len();
    let wp_base = packed.data.as_ptr().add(tile_idx * k_quads * 64);
    let lp_base = luts.as_ptr();
    let mode = ternary_scale_mode(weight, n, k);
    let mut acc = [0i32; 64];

    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let q_per_grp = gs / 4;
            let num_groups = k.div_ceil(gs);
            for grp in 0..num_groups {
                let q0 = grp * q_per_grp;
                let q1 = (q0 + q_per_grp).min(k_quads);
                avx512bw_range_m1(wp_base, lp_base, q0, q1, &mut acc);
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
            avx512bw_range_m1(wp_base, lp_base, 0, k_quads, &mut acc);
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn avx512bw_tile_multi_m(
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
    let j_start = tile_idx * 64;
    let j_end = (j_start + 64).min(n);
    for i in 0..m {
        let row_lut = &luts_all[i * row_lut_len..(i + 1) * row_lut_len];
        let out_row = &mut out[i * n + j_start..i * n + j_end];
        avx512bw_tile_m1(row_lut, act_scales[i], weight, packed, out_row, tile_idx);
    }
}
