//! AVX-512 multi-token (`m > 1`) quantized GEMM.
//!
//! Packed ternary/Q4 tiles are unpacked once and reused across a block of
//! activation rows. Accumulators for a 16-column × `MR` panel stay in
//! `__m512` registers for the whole `k` (or group) range.

#![allow(clippy::too_many_arguments)]

use super::{
    q4_lut, tern_lut, ternary_scale_mode, unpack_q4_hi_64, unpack_q4_lo_64, unpack_ternary_64,
    ScaleMode,
};
use crate::scheme::QuantizedTensor;
use crate::simd::{avx512_enabled, q4_from_nibble, tern_from_2bit};
use rayon::prelude::*;
use std::arch::x86_64::*;

const NR: usize = 64;
const MR: usize = 8;
const NC: usize = 16;

/// Multi-row ternary f32 GEMM. Returns `false` if AVX-512 is off.
pub(crate) fn ternary_f32_gemm(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        ternary_f32_gemm_avx512(input, weight, out, m, k, n);
    }
    true
}

/// Multi-row ternary A8 GEMM.
pub(crate) fn ternary_i8_gemm(
    xq: &[i32],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        ternary_i8_gemm_avx512(xq, act_scales, weight, out, m, k, n);
    }
    true
}

/// Multi-row Q4 f32 GEMM.
pub(crate) fn q4_f32_gemm(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        q4_f32_gemm_avx512(input, weight, out, m, k, n);
    }
    true
}

/// Multi-row Q4 A8 GEMM. `act_inv_scales[i] = 127 / max(|x_i|)`.
pub(crate) fn q4_i8_gemm(
    xq: &[i32],
    act_inv_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        q4_i8_gemm_avx512(xq, act_inv_scales, weight, out, m, k, n);
    }
    true
}

fn map_col_tiles<F>(n: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let tiles = n.div_ceil(NR).max(1);
    if tiles > 1 && rayon::current_num_threads() > 1 {
        (0..tiles).into_par_iter().for_each(|ti| {
            let j0 = ti * NR;
            let j1 = (j0 + NR).min(n);
            f(j0, j1);
        });
    } else {
        for ti in 0..tiles {
            let j0 = ti * NR;
            let j1 = (j0 + NR).min(n);
            if j0 < n {
                f(j0, j1);
            }
        }
    }
}

fn map_gemm_tiles<F>(m: usize, n: usize, f: F)
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    map_col_tiles(n, |j0, j1| f(0, m, j0, j1));
}

#[inline]
unsafe fn out_at(out_addr: usize, idx: usize) -> *mut f32 {
    (out_addr as *mut f32).add(idx)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_f32_gemm_avx512(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data_addr = weight.data.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let mode = ternary_scale_mode(weight, n, k);
    map_gemm_tiles(m, n, |r_begin, r_end, j0, j1| {
        let data = data_addr as *const u8;
        let width = j1 - j0;
        let mut r0 = r_begin;
        while r0 < r_end {
            let mr = (r_end - r0).min(MR);
            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let num_groups = k.div_ceil(gs);
                    let shared = matches!(mode, ScaleMode::GroupedShared);
                    let mut t = 0usize;
                    while t < k {
                        let g = t / gs;
                        let t_end = ((g + 1) * gs).min(k);
                        let mut jj = 0usize;
                        while jj < width {
                            let nc = (width - jj).min(NC);
                            let mut acc = [0.0f32; MR * NC];
                            ternary_f32_panel(
                                input.as_ptr(),
                                r0,
                                mr,
                                k,
                                data,
                                acc.as_mut_ptr(),
                                j0 + jj,
                                nc,
                                n,
                                t,
                                t_end,
                            );
                            for r in 0..mr {
                                for c in 0..nc {
                                    let scale = if shared {
                                        weight.scales[g]
                                    } else {
                                        crate::ternary::ternary_group_scale(
                                            &weight.scales,
                                            num_groups,
                                            j0 + jj + c,
                                            g,
                                        )
                                    };
                                    let dst = out_at(out_addr, (r0 + r) * n + j0 + jj + c);
                                    if t == 0 {
                                        *dst = acc[r * NC + c] * scale;
                                    } else {
                                        *dst += acc[r * NC + c] * scale;
                                    }
                                }
                            }
                            jj += nc;
                        }
                        t = t_end;
                    }
                }
                ScaleMode::PerNeuron | ScaleMode::Single => {
                    let mut jj = 0usize;
                    while jj < width {
                        let nc = (width - jj).min(NC);
                        let mut acc = [0.0f32; MR * NC];
                        ternary_f32_panel(
                            input.as_ptr(),
                            r0,
                            mr,
                            k,
                            data,
                            acc.as_mut_ptr(),
                            j0 + jj,
                            nc,
                            n,
                            0,
                            k,
                        );
                        for r in 0..mr {
                            for c in 0..nc {
                                let mut v = acc[r * NC + c];
                                match mode {
                                    ScaleMode::PerNeuron => v *= weight.scales[j0 + jj + c],
                                    ScaleMode::Single => {
                                        let scale = weight.scales[0];
                                        if scale != 1.0 {
                                            v *= scale;
                                        }
                                    }
                                    ScaleMode::Grouped | ScaleMode::GroupedShared => {}
                                }
                                *out_at(out_addr, (r0 + r) * n + j0 + jj + c) = v;
                            }
                        }
                        jj += nc;
                    }
                }
            }
            r0 += mr;
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_i8_gemm_avx512(
    xq: &[i32],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data_addr = weight.data.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let mode = ternary_scale_mode(weight, n, k);
    map_gemm_tiles(m, n, |r_begin, r_end, j0, j1| {
        let data = data_addr as *const u8;
        let width = j1 - j0;
        let mut r0 = r_begin;
        while r0 < r_end {
            let mr = (r_end - r0).min(MR);
            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let num_groups = k.div_ceil(gs);
                    let shared = matches!(mode, ScaleMode::GroupedShared);
                    let mut t = 0usize;
                    while t < k {
                        let g = t / gs;
                        let t_end = ((g + 1) * gs).min(k);
                        let mut jj = 0usize;
                        while jj < width {
                            let nc = (width - jj).min(NC);
                            let mut acc = [0i32; MR * NC];
                            ternary_i8_panel(
                                xq.as_ptr(),
                                r0,
                                mr,
                                k,
                                data,
                                acc.as_mut_ptr(),
                                j0 + jj,
                                nc,
                                n,
                                t,
                                t_end,
                            );
                            for r in 0..mr {
                                for c in 0..nc {
                                    let scale = if shared {
                                        weight.scales[g]
                                    } else {
                                        crate::ternary::ternary_group_scale(
                                            &weight.scales,
                                            num_groups,
                                            j0 + jj + c,
                                            g,
                                        )
                                    };
                                    let dst = out_at(out_addr, (r0 + r) * n + j0 + jj + c);
                                    let add = acc[r * NC + c] as f32 * scale;
                                    if t == 0 {
                                        *dst = add;
                                    } else {
                                        *dst += add;
                                    }
                                }
                            }
                            jj += nc;
                        }
                        t = t_end;
                    }
                    for r in 0..mr {
                        let act = act_scales[r0 + r];
                        for c in 0..width {
                            *out_at(out_addr, (r0 + r) * n + j0 + c) *= act;
                        }
                    }
                }
                ScaleMode::PerNeuron | ScaleMode::Single => {
                    let mut jj = 0usize;
                    while jj < width {
                        let nc = (width - jj).min(NC);
                        let mut acc = [0i32; MR * NC];
                        ternary_i8_panel(
                            xq.as_ptr(),
                            r0,
                            mr,
                            k,
                            data,
                            acc.as_mut_ptr(),
                            j0 + jj,
                            nc,
                            n,
                            0,
                            k,
                        );
                        for r in 0..mr {
                            let act = act_scales[r0 + r];
                            for c in 0..nc {
                                let dot = acc[r * NC + c] as f32;
                                let v = match mode {
                                    ScaleMode::PerNeuron => dot * act * weight.scales[j0 + jj + c],
                                    ScaleMode::Single => dot * (act * weight.scales[0]),
                                    ScaleMode::Grouped | ScaleMode::GroupedShared => dot,
                                };
                                *out_at(out_addr, (r0 + r) * n + j0 + jj + c) = v;
                            }
                        }
                        jj += nc;
                    }
                }
            }
            r0 += mr;
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_f32_gemm_avx512(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let gs = weight.config.group_size;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let data_addr = weight.data.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    map_gemm_tiles(m, n, |r_begin, r_end, j0, j1| {
        let data = data_addr as *const u8;
        let width = j1 - j0;
        let mut r0 = r_begin;
        while r0 < r_end {
            let mr = (r_end - r0).min(MR);
            for g in 0..num_groups {
                let col_start = if gs > 0 { g * gs } else { 0 };
                let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
                let mut jj = 0usize;
                while jj < width {
                    let nc = (width - jj).min(NC);
                    let mut acc = [0.0f32; MR * NC];
                    q4_f32_panel(
                        input.as_ptr(),
                        r0,
                        mr,
                        k,
                        data,
                        acc.as_mut_ptr(),
                        j0 + jj,
                        nc,
                        n,
                        col_start,
                        col_end,
                    );
                    for r in 0..mr {
                        for c in 0..nc {
                            let scale =
                                crate::q4::q4_scale(&weight.scales, num_groups, j0 + jj + c, g);
                            let dst = out_at(out_addr, (r0 + r) * n + j0 + jj + c);
                            if g == 0 {
                                *dst = acc[r * NC + c] * scale;
                            } else {
                                *dst += acc[r * NC + c] * scale;
                            }
                        }
                    }
                    jj += nc;
                }
            }
            r0 += mr;
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_i8_gemm_avx512(
    xq: &[i32],
    act_inv_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let gs = weight.config.group_size;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let data_addr = weight.data.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    map_gemm_tiles(m, n, |r_begin, r_end, j0, j1| {
        let data = data_addr as *const u8;
        let width = j1 - j0;
        let mut r0 = r_begin;
        while r0 < r_end {
            let mr = (r_end - r0).min(MR);
            for g in 0..num_groups {
                let col_start = if gs > 0 { g * gs } else { 0 };
                let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
                let mut jj = 0usize;
                while jj < width {
                    let nc = (width - jj).min(NC);
                    let mut acc = [0i32; MR * NC];
                    q4_i8_panel(
                        xq.as_ptr(),
                        r0,
                        mr,
                        k,
                        data,
                        acc.as_mut_ptr(),
                        j0 + jj,
                        nc,
                        n,
                        col_start,
                        col_end,
                    );
                    for r in 0..mr {
                        let inv = act_inv_scales[r0 + r];
                        for c in 0..nc {
                            let scale =
                                crate::q4::q4_scale(&weight.scales, num_groups, j0 + jj + c, g);
                            let dst = out_at(out_addr, (r0 + r) * n + j0 + jj + c);
                            let add = acc[r * NC + c] as f32 * (scale / inv);
                            if g == 0 {
                                *dst = add;
                            } else {
                                *dst += add;
                            }
                        }
                    }
                    jj += nc;
                }
            }
            r0 += mr;
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_f32_panel(
    input: *const f32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    nc: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    if nc == NC {
        ternary_f32_panel16(input, r0, mr, k, data, acc, j_start, n, t0, t1);
        return;
    }
    for i in 0..mr * NC {
        *acc.add(i) = 0.0;
    }
    for t in t0..t1 {
        let q = t / 4;
        let pos = t % 4;
        for c in 0..nc {
            let byte = *data.add(q * n + j_start + c);
            let w = tern_from_2bit((byte >> (2 * pos)) & 0b11) as f32;
            for r in 0..mr {
                *acc.add(r * NC + c) += w * *input.add((r0 + r) * k + t);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_i8_panel(
    xq: *const i32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    nc: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    if nc == NC {
        ternary_i8_panel16(xq, r0, mr, k, data, acc, j_start, n, t0, t1);
        return;
    }
    for i in 0..mr * NC {
        *acc.add(i) = 0;
    }
    for t in t0..t1 {
        let q = t / 4;
        let pos = t % 4;
        for c in 0..nc {
            let byte = *data.add(q * n + j_start + c);
            let w = tern_from_2bit((byte >> (2 * pos)) & 0b11);
            for r in 0..mr {
                *acc.add(r * NC + c) += w * *xq.add((r0 + r) * k + t);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_f32_panel(
    input: *const f32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    nc: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    if nc == NC {
        q4_f32_panel16(input, r0, mr, k, data, acc, j_start, n, col0, col1);
        return;
    }
    for i in 0..mr * NC {
        *acc.add(i) = 0.0;
    }
    for col in col0..col1 {
        for c in 0..nc {
            let byte = *data.add((col / 2) * n + j_start + c);
            let nibble = if col.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let w = q4_from_nibble(nibble) as f32;
            for r in 0..mr {
                *acc.add(r * NC + c) += w * *input.add((r0 + r) * k + col);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_i8_panel(
    xq: *const i32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    nc: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    if nc == NC {
        q4_i8_panel16(xq, r0, mr, k, data, acc, j_start, n, col0, col1);
        return;
    }
    for i in 0..mr * NC {
        *acc.add(i) = 0;
    }
    for col in col0..col1 {
        for c in 0..nc {
            let byte = *data.add((col / 2) * n + j_start + c);
            let nibble = if col.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let w = q4_from_nibble(nibble);
            for r in 0..mr {
                *acc.add(r * NC + c) += w * *xq.add((r0 + r) * k + col);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load16(row: *const u8) -> __m512i {
    _mm512_castsi128_si512(_mm_loadu_si128(row as *const __m128i))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack16_ternary(row: *const u8, pos: u32, lut: __m512i) -> __m512 {
    let w_i8 = unpack_ternary_64(load16(row), pos, lut);
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack16_ternary_i32(row: *const u8, pos: u32, lut: __m512i) -> __m512i {
    let w_i8 = unpack_ternary_64(load16(row), pos, lut);
    _mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack16_q4(row: *const u8, hi: bool, lut: __m512i) -> __m512 {
    let bytes = load16(row);
    let w_i8 = if hi {
        unpack_q4_hi_64(bytes, lut)
    } else {
        unpack_q4_lo_64(bytes, lut)
    };
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack16_q4_i32(row: *const u8, hi: bool, lut: __m512i) -> __m512i {
    let bytes = load16(row);
    let w_i8 = if hi {
        unpack_q4_hi_64(bytes, lut)
    } else {
        unpack_q4_lo_64(bytes, lut)
    };
    _mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_f32_panel16(
    input: *const f32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut a4 = _mm512_setzero_ps();
    let mut a5 = _mm512_setzero_ps();
    let mut a6 = _mm512_setzero_ps();
    let mut a7 = _mm512_setzero_ps();
    let lut = tern_lut();

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let w = unpack16_ternary(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        fmadd_rows(
            mr, w, input, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }
    while t + 4 <= t1 {
        let row = data.add((t / 4) * n + j_start);
        for pos in 0..4 {
            let w = unpack16_ternary(row, pos, lut);
            fmadd_rows(
                mr,
                w,
                input,
                r0,
                k,
                t + pos as usize,
                &mut a0,
                &mut a1,
                &mut a2,
                &mut a3,
                &mut a4,
                &mut a5,
                &mut a6,
                &mut a7,
            );
        }
        t += 4;
    }
    while t < t1 {
        let w = unpack16_ternary(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        fmadd_rows(
            mr, w, input, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }

    store_f32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn ternary_i8_panel16(
    xq: *const i32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut a4 = _mm512_setzero_si512();
    let mut a5 = _mm512_setzero_si512();
    let mut a6 = _mm512_setzero_si512();
    let mut a7 = _mm512_setzero_si512();
    let lut = tern_lut();

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let w = unpack16_ternary_i32(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        mac_rows(
            mr, w, xq, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }
    while t + 4 <= t1 {
        let row = data.add((t / 4) * n + j_start);
        for pos in 0..4 {
            let w = unpack16_ternary_i32(row, pos, lut);
            mac_rows(
                mr,
                w,
                xq,
                r0,
                k,
                t + pos as usize,
                &mut a0,
                &mut a1,
                &mut a2,
                &mut a3,
                &mut a4,
                &mut a5,
                &mut a6,
                &mut a7,
            );
        }
        t += 4;
    }
    while t < t1 {
        let w = unpack16_ternary_i32(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        mac_rows(
            mr, w, xq, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }

    store_i32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_f32_panel16(
    input: *const f32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut a4 = _mm512_setzero_ps();
    let mut a5 = _mm512_setzero_ps();
    let mut a6 = _mm512_setzero_ps();
    let mut a7 = _mm512_setzero_ps();
    let lut = q4_lut();

    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let w = unpack16_q4(data.add((col / 2) * n + j_start), true, lut);
        fmadd_rows(
            mr, w, input, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5,
            &mut a6, &mut a7,
        );
        col += 1;
    }
    while col + 1 < col1 {
        let row = data.add((col / 2) * n + j_start);
        let w0 = unpack16_q4(row, false, lut);
        fmadd_rows(
            mr, w0, input, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5,
            &mut a6, &mut a7,
        );
        let w1 = unpack16_q4(row, true, lut);
        fmadd_rows(
            mr,
            w1,
            input,
            r0,
            k,
            col + 1,
            &mut a0,
            &mut a1,
            &mut a2,
            &mut a3,
            &mut a4,
            &mut a5,
            &mut a6,
            &mut a7,
        );
        col += 2;
    }
    if col < col1 {
        let w = unpack16_q4(
            data.add((col / 2) * n + j_start),
            !col.is_multiple_of(2),
            lut,
        );
        fmadd_rows(
            mr, w, input, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5,
            &mut a6, &mut a7,
        );
    }

    store_f32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_i8_panel16(
    xq: *const i32,
    r0: usize,
    mr: usize,
    k: usize,
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut a4 = _mm512_setzero_si512();
    let mut a5 = _mm512_setzero_si512();
    let mut a6 = _mm512_setzero_si512();
    let mut a7 = _mm512_setzero_si512();
    let lut = q4_lut();

    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let w = unpack16_q4_i32(data.add((col / 2) * n + j_start), true, lut);
        mac_rows(
            mr, w, xq, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        col += 1;
    }
    while col + 1 < col1 {
        let row = data.add((col / 2) * n + j_start);
        let w0 = unpack16_q4_i32(row, false, lut);
        mac_rows(
            mr, w0, xq, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        let w1 = unpack16_q4_i32(row, true, lut);
        mac_rows(
            mr,
            w1,
            xq,
            r0,
            k,
            col + 1,
            &mut a0,
            &mut a1,
            &mut a2,
            &mut a3,
            &mut a4,
            &mut a5,
            &mut a6,
            &mut a7,
        );
        col += 2;
    }
    if col < col1 {
        let w = unpack16_q4_i32(
            data.add((col / 2) * n + j_start),
            !col.is_multiple_of(2),
            lut,
        );
        mac_rows(
            mr, w, xq, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
    }

    store_i32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn fmadd_rows(
    mr: usize,
    w: __m512,
    input: *const f32,
    r0: usize,
    k: usize,
    t: usize,
    a0: &mut __m512,
    a1: &mut __m512,
    a2: &mut __m512,
    a3: &mut __m512,
    a4: &mut __m512,
    a5: &mut __m512,
    a6: &mut __m512,
    a7: &mut __m512,
) {
    if mr > 0 {
        *a0 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add(r0 * k + t)), *a0);
    }
    if mr > 1 {
        *a1 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 1) * k + t)), *a1);
    }
    if mr > 2 {
        *a2 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 2) * k + t)), *a2);
    }
    if mr > 3 {
        *a3 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 3) * k + t)), *a3);
    }
    if mr > 4 {
        *a4 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 4) * k + t)), *a4);
    }
    if mr > 5 {
        *a5 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 5) * k + t)), *a5);
    }
    if mr > 6 {
        *a6 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 6) * k + t)), *a6);
    }
    if mr > 7 {
        *a7 = _mm512_fmadd_ps(w, _mm512_set1_ps(*input.add((r0 + 7) * k + t)), *a7);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn mac_rows(
    mr: usize,
    w: __m512i,
    xq: *const i32,
    r0: usize,
    k: usize,
    t: usize,
    a0: &mut __m512i,
    a1: &mut __m512i,
    a2: &mut __m512i,
    a3: &mut __m512i,
    a4: &mut __m512i,
    a5: &mut __m512i,
    a6: &mut __m512i,
    a7: &mut __m512i,
) {
    if mr > 0 {
        *a0 = _mm512_add_epi32(
            *a0,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add(r0 * k + t))),
        );
    }
    if mr > 1 {
        *a1 = _mm512_add_epi32(
            *a1,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 1) * k + t))),
        );
    }
    if mr > 2 {
        *a2 = _mm512_add_epi32(
            *a2,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 2) * k + t))),
        );
    }
    if mr > 3 {
        *a3 = _mm512_add_epi32(
            *a3,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 3) * k + t))),
        );
    }
    if mr > 4 {
        *a4 = _mm512_add_epi32(
            *a4,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 4) * k + t))),
        );
    }
    if mr > 5 {
        *a5 = _mm512_add_epi32(
            *a5,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 5) * k + t))),
        );
    }
    if mr > 6 {
        *a6 = _mm512_add_epi32(
            *a6,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 6) * k + t))),
        );
    }
    if mr > 7 {
        *a7 = _mm512_add_epi32(
            *a7,
            _mm512_mullo_epi32(w, _mm512_set1_epi32(*xq.add((r0 + 7) * k + t))),
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_f32_rows(
    acc: *mut f32,
    mr: usize,
    a0: __m512,
    a1: __m512,
    a2: __m512,
    a3: __m512,
    a4: __m512,
    a5: __m512,
    a6: __m512,
    a7: __m512,
) {
    let rows = [a0, a1, a2, a3, a4, a5, a6, a7];
    for (r, row) in rows.iter().enumerate().take(mr) {
        _mm512_storeu_ps(acc.add(r * NC), *row);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_i32_rows(
    acc: *mut i32,
    mr: usize,
    a0: __m512i,
    a1: __m512i,
    a2: __m512i,
    a3: __m512i,
    a4: __m512i,
    a5: __m512i,
    a6: __m512i,
    a7: __m512i,
) {
    let rows = [a0, a1, a2, a3, a4, a5, a6, a7];
    for (r, row) in rows.iter().enumerate().take(mr) {
        _mm512_storeu_si512(acc.add(r * NC) as *mut __m512i, *row);
    }
}
