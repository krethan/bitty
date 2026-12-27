//! NEON multi-token (`m > 1`) quantized GEMM.
//!
//! Packed ternary/Q4 tiles are unpacked once and reused across a block of
//! activation rows. Accumulators for a 4-column × `MR` panel stay in NEON
//! registers for the whole `k` (or group) range.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "aarch64")]

use super::{
    q4_lut, tern_lut, ternary_scale_mode, unpack_q4_hi_16, unpack_q4_lo_16, unpack_ternary_16,
    ScaleMode,
};
use crate::scheme::QuantizedTensor;
use crate::simd::{neon_enabled, q4_from_nibble, tern_from_2bit};
use rayon::prelude::*;
use std::arch::aarch64::*;

const NR: usize = 16;
const MR: usize = 8;
const NC: usize = 4;

pub(crate) fn ternary_f32_gemm(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        ternary_f32_gemm_neon(input, weight, out, m, k, n);
    }
    true
}

pub(crate) fn ternary_i8_gemm(
    xq: &[i32],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        ternary_i8_gemm_neon(xq, act_scales, weight, out, m, k, n);
    }
    true
}

pub(crate) fn q4_f32_gemm(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        q4_f32_gemm_neon(input, weight, out, m, k, n);
    }
    true
}

pub(crate) fn q4_i8_gemm(
    xq: &[i32],
    act_inv_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        q4_i8_gemm_neon(xq, act_inv_scales, weight, out, m, k, n);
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

#[target_feature(enable = "neon")]
unsafe fn ternary_f32_gemm_neon(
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

#[target_feature(enable = "neon")]
unsafe fn ternary_i8_gemm_neon(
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

#[target_feature(enable = "neon")]
unsafe fn q4_f32_gemm_neon(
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

#[target_feature(enable = "neon")]
unsafe fn q4_i8_gemm_neon(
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

#[target_feature(enable = "neon")]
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
        ternary_f32_panel4(input, r0, mr, k, data, acc, j_start, n, t0, t1);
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

#[target_feature(enable = "neon")]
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
        ternary_i8_panel4(xq, r0, mr, k, data, acc, j_start, n, t0, t1);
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

#[target_feature(enable = "neon")]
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
        q4_f32_panel4(input, r0, mr, k, data, acc, j_start, n, col0, col1);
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

#[target_feature(enable = "neon")]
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
        q4_i8_panel4(xq, r0, mr, k, data, acc, j_start, n, col0, col1);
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

#[target_feature(enable = "neon")]
unsafe fn load4(row: *const u8) -> uint8x16_t {
    let mut tmp = [0u8; 16];
    tmp[0] = *row;
    tmp[1] = *row.add(1);
    tmp[2] = *row.add(2);
    tmp[3] = *row.add(3);
    vld1q_u8(tmp.as_ptr())
}

#[target_feature(enable = "neon")]
unsafe fn unpack4_ternary(row: *const u8, pos: u32, lut: uint8x16_t) -> float32x4_t {
    let w = unpack_ternary_16(load4(row), pos, lut);
    vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(w)))))
}

#[target_feature(enable = "neon")]
unsafe fn unpack4_ternary_i32(row: *const u8, pos: u32, lut: uint8x16_t) -> int32x4_t {
    let w = unpack_ternary_16(load4(row), pos, lut);
    vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(w))))
}

#[target_feature(enable = "neon")]
unsafe fn unpack4_q4(row: *const u8, hi: bool, lut: uint8x16_t) -> float32x4_t {
    let bytes = load4(row);
    let w = if hi {
        unpack_q4_hi_16(bytes, lut)
    } else {
        unpack_q4_lo_16(bytes, lut)
    };
    vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(w)))))
}

#[target_feature(enable = "neon")]
unsafe fn unpack4_q4_i32(row: *const u8, hi: bool, lut: uint8x16_t) -> int32x4_t {
    let bytes = load4(row);
    let w = if hi {
        unpack_q4_hi_16(bytes, lut)
    } else {
        unpack_q4_lo_16(bytes, lut)
    };
    vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(w))))
}

#[target_feature(enable = "neon")]
unsafe fn ternary_f32_panel4(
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
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let lut = tern_lut();

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let w = unpack4_ternary(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        fmadd_rows(
            mr, w, input, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }
    while t + 4 <= t1 {
        let row = data.add((t / 4) * n + j_start);
        for pos in 0..4 {
            let w = unpack4_ternary(row, pos, lut);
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
        let w = unpack4_ternary(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        fmadd_rows(
            mr, w, input, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }

    store_f32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "neon")]
unsafe fn ternary_i8_panel4(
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
    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);
    let mut a4 = vdupq_n_s32(0);
    let mut a5 = vdupq_n_s32(0);
    let mut a6 = vdupq_n_s32(0);
    let mut a7 = vdupq_n_s32(0);
    let lut = tern_lut();

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let w = unpack4_ternary_i32(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        mac_rows(
            mr, w, xq, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }
    while t + 4 <= t1 {
        let row = data.add((t / 4) * n + j_start);
        for pos in 0..4 {
            let w = unpack4_ternary_i32(row, pos, lut);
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
        let w = unpack4_ternary_i32(data.add((t / 4) * n + j_start), (t % 4) as u32, lut);
        mac_rows(
            mr, w, xq, r0, k, t, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        t += 1;
    }

    store_i32_rows(acc, mr, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[target_feature(enable = "neon")]
unsafe fn q4_f32_panel4(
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
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let lut = q4_lut();

    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let w = unpack4_q4(data.add((col / 2) * n + j_start), true, lut);
        fmadd_rows(
            mr, w, input, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5,
            &mut a6, &mut a7,
        );
        col += 1;
    }
    while col + 1 < col1 {
        let row = data.add((col / 2) * n + j_start);
        let w0 = unpack4_q4(row, false, lut);
        fmadd_rows(
            mr, w0, input, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5,
            &mut a6, &mut a7,
        );
        let w1 = unpack4_q4(row, true, lut);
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
        let w = unpack4_q4(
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

#[target_feature(enable = "neon")]
unsafe fn q4_i8_panel4(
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
    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);
    let mut a4 = vdupq_n_s32(0);
    let mut a5 = vdupq_n_s32(0);
    let mut a6 = vdupq_n_s32(0);
    let mut a7 = vdupq_n_s32(0);
    let lut = q4_lut();

    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let w = unpack4_q4_i32(data.add((col / 2) * n + j_start), true, lut);
        mac_rows(
            mr, w, xq, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        col += 1;
    }
    while col + 1 < col1 {
        let row = data.add((col / 2) * n + j_start);
        let w0 = unpack4_q4_i32(row, false, lut);
        mac_rows(
            mr, w0, xq, r0, k, col, &mut a0, &mut a1, &mut a2, &mut a3, &mut a4, &mut a5, &mut a6,
            &mut a7,
        );
        let w1 = unpack4_q4_i32(row, true, lut);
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
        let w = unpack4_q4_i32(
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

#[target_feature(enable = "neon")]
unsafe fn fmadd_rows(
    mr: usize,
    w: float32x4_t,
    input: *const f32,
    r0: usize,
    k: usize,
    t: usize,
    a0: &mut float32x4_t,
    a1: &mut float32x4_t,
    a2: &mut float32x4_t,
    a3: &mut float32x4_t,
    a4: &mut float32x4_t,
    a5: &mut float32x4_t,
    a6: &mut float32x4_t,
    a7: &mut float32x4_t,
) {
    if mr > 0 {
        *a0 = vfmaq_f32(*a0, w, vdupq_n_f32(*input.add(r0 * k + t)));
    }
    if mr > 1 {
        *a1 = vfmaq_f32(*a1, w, vdupq_n_f32(*input.add((r0 + 1) * k + t)));
    }
    if mr > 2 {
        *a2 = vfmaq_f32(*a2, w, vdupq_n_f32(*input.add((r0 + 2) * k + t)));
    }
    if mr > 3 {
        *a3 = vfmaq_f32(*a3, w, vdupq_n_f32(*input.add((r0 + 3) * k + t)));
    }
    if mr > 4 {
        *a4 = vfmaq_f32(*a4, w, vdupq_n_f32(*input.add((r0 + 4) * k + t)));
    }
    if mr > 5 {
        *a5 = vfmaq_f32(*a5, w, vdupq_n_f32(*input.add((r0 + 5) * k + t)));
    }
    if mr > 6 {
        *a6 = vfmaq_f32(*a6, w, vdupq_n_f32(*input.add((r0 + 6) * k + t)));
    }
    if mr > 7 {
        *a7 = vfmaq_f32(*a7, w, vdupq_n_f32(*input.add((r0 + 7) * k + t)));
    }
}

#[target_feature(enable = "neon")]
unsafe fn mac_rows(
    mr: usize,
    w: int32x4_t,
    xq: *const i32,
    r0: usize,
    k: usize,
    t: usize,
    a0: &mut int32x4_t,
    a1: &mut int32x4_t,
    a2: &mut int32x4_t,
    a3: &mut int32x4_t,
    a4: &mut int32x4_t,
    a5: &mut int32x4_t,
    a6: &mut int32x4_t,
    a7: &mut int32x4_t,
) {
    if mr > 0 {
        *a0 = vmlaq_s32(*a0, w, vdupq_n_s32(*xq.add(r0 * k + t)));
    }
    if mr > 1 {
        *a1 = vmlaq_s32(*a1, w, vdupq_n_s32(*xq.add((r0 + 1) * k + t)));
    }
    if mr > 2 {
        *a2 = vmlaq_s32(*a2, w, vdupq_n_s32(*xq.add((r0 + 2) * k + t)));
    }
    if mr > 3 {
        *a3 = vmlaq_s32(*a3, w, vdupq_n_s32(*xq.add((r0 + 3) * k + t)));
    }
    if mr > 4 {
        *a4 = vmlaq_s32(*a4, w, vdupq_n_s32(*xq.add((r0 + 4) * k + t)));
    }
    if mr > 5 {
        *a5 = vmlaq_s32(*a5, w, vdupq_n_s32(*xq.add((r0 + 5) * k + t)));
    }
    if mr > 6 {
        *a6 = vmlaq_s32(*a6, w, vdupq_n_s32(*xq.add((r0 + 6) * k + t)));
    }
    if mr > 7 {
        *a7 = vmlaq_s32(*a7, w, vdupq_n_s32(*xq.add((r0 + 7) * k + t)));
    }
}

#[target_feature(enable = "neon")]
unsafe fn store_f32_rows(
    acc: *mut f32,
    mr: usize,
    a0: float32x4_t,
    a1: float32x4_t,
    a2: float32x4_t,
    a3: float32x4_t,
    a4: float32x4_t,
    a5: float32x4_t,
    a6: float32x4_t,
    a7: float32x4_t,
) {
    let rows = [a0, a1, a2, a3, a4, a5, a6, a7];
    for (r, row) in rows.iter().enumerate().take(mr) {
        vst1q_f32(acc.add(r * NC), *row);
    }
}

#[target_feature(enable = "neon")]
unsafe fn store_i32_rows(
    acc: *mut i32,
    mr: usize,
    a0: int32x4_t,
    a1: int32x4_t,
    a2: int32x4_t,
    a3: int32x4_t,
    a4: int32x4_t,
    a5: int32x4_t,
    a6: int32x4_t,
    a7: int32x4_t,
) {
    let rows = [a0, a1, a2, a3, a4, a5, a6, a7];
    for (r, row) in rows.iter().enumerate().take(mr) {
        vst1q_s32(acc.add(r * NC), *row);
    }
}
