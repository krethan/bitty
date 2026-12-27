//! ARM NEON INT8 kernels: `sdot` (`dotprod`) and baseline `vmull_s8`.
//!
//! NEON dots are signed×signed, so ternary `{-1,0,+1}` and Q4 `[-7,7]`
//! accumulate exactly with no zero-point correction.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "aarch64")]

use super::int8::{write_q4_i8_scales, write_ternary_i8_scales};
use super::{
    neon_enabled, neon_int8_use_dotprod, q4_from_nibble, tern_from_2bit, ternary_scale_mode,
    ScaleMode,
};
use crate::scheme::QuantizedTensor;
use rayon::prelude::*;
use std::arch::aarch64::*;

const NR: usize = 16;
const MR: usize = 8;

pub(crate) fn ternary_i8_cols(
    xq: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        if neon_int8_use_dotprod() {
            ternary_i8_cols_dotprod(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        } else {
            ternary_i8_cols_neon(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        }
    }
    true
}

pub(crate) fn q4_i8_cols(
    xq: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) -> bool {
    if !neon_enabled() {
        return false;
    }
    unsafe {
        if neon_int8_use_dotprod() {
            q4_i8_cols_dotprod(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        } else {
            q4_i8_cols_neon(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        }
    }
    true
}

pub(crate) fn ternary_i8_gemm(
    xq: &[i8],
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
        gemm_rows(xq, act_scales, weight, out, m, k, n, false);
    }
    true
}

pub(crate) fn q4_i8_gemm(
    xq: &[i8],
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
        gemm_rows(xq, act_scales, weight, out, m, k, n, true);
    }
    true
}

unsafe fn cols_dispatch(
    xq: &[i8],
    act_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
    q4: bool,
) {
    if q4 {
        if neon_int8_use_dotprod() {
            q4_i8_cols_dotprod(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        } else {
            q4_i8_cols_neon(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        }
    } else if neon_int8_use_dotprod() {
        ternary_i8_cols_dotprod(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
    } else {
        ternary_i8_cols_neon(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
    }
}

unsafe fn out_at(addr: usize, idx: usize) -> *mut f32 {
    (addr as *mut f32).add(idx)
}

unsafe fn gemm_rows(
    xq: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    q4: bool,
) {
    let tiles = n.div_ceil(NR).max(1);
    let xq_addr = xq.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let run = |j0: usize, j1: usize| {
        let xq = std::slice::from_raw_parts(xq_addr as *const i8, m * k);
        let mut r0 = 0usize;
        while r0 < m {
            let mr = (m - r0).min(MR);
            for r in 0..mr {
                let row_out =
                    std::slice::from_raw_parts_mut(out_at(out_addr, (r0 + r) * n + j0), j1 - j0);
                cols_dispatch(
                    &xq[(r0 + r) * k..(r0 + r) * k + k],
                    act_scales[r0 + r],
                    weight,
                    row_out,
                    j0,
                    j1,
                    k,
                    n,
                    q4,
                );
            }
            r0 += mr;
        }
    };
    if tiles > 1 && rayon::current_num_threads() > 1 {
        (0..tiles).into_par_iter().for_each(|ti| {
            let j0 = ti * NR;
            let j1 = (j0 + NR).min(n);
            run(j0, j1);
        });
    } else {
        for ti in 0..tiles {
            let j0 = ti * NR;
            let j1 = (j0 + NR).min(n);
            if j0 < n {
                run(j0, j1);
            }
        }
    }
}

macro_rules! neon_cols {
    ($name:ident, $range:ident, $feat:literal) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(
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
            match ternary_scale_mode(weight, n, k) {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    out_chunk.fill(0.0);
                    let mut t = 0usize;
                    let mut first = true;
                    while t < k {
                        let g = t / gs;
                        let t_end = ((g + 1) * gs).min(k);
                        $range(xq, &weight.data, &mut acc, j_start, n, t, t_end);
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
                    if !matches!(ternary_scale_mode(weight, n, k), ScaleMode::GroupedShared) {
                        for v in out_chunk.iter_mut() {
                            *v *= act_scale;
                        }
                    }
                }
                _ => {
                    $range(xq, &weight.data, &mut acc, j_start, n, 0, k);
                    write_ternary_i8_scales(
                        &acc, out_chunk, weight, j_start, n, k, act_scale, None, false,
                    );
                }
            }
        }
    };
}

neon_cols!(ternary_i8_cols_neon, ternary_i8_range_neon, "neon");
neon_cols!(ternary_i8_cols_dotprod, ternary_i8_range_dotprod, "dotprod");

macro_rules! q4_cols {
    ($name:ident, $range:ident, $feat:literal) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(
            xq: &[i8],
            act_scale: f32,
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
                $range(xq, &weight.data, &mut acc, j_start, n, t0, t1);
                write_q4_i8_scales(
                    &acc,
                    out_chunk,
                    weight,
                    j_start,
                    num_groups,
                    g,
                    act_scale,
                    g > 0,
                );
            }
        }
    };
}

q4_cols!(q4_i8_cols_neon, q4_i8_range_neon, "neon");
q4_cols!(q4_i8_cols_dotprod, q4_i8_range_dotprod, "dotprod");

#[target_feature(enable = "neon")]
unsafe fn tern_lut() -> uint8x16_t {
    vld1q_u8(
        [
            0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ]
        .as_ptr(),
    )
}

#[target_feature(enable = "neon")]
unsafe fn q4_lut() -> uint8x16_t {
    vld1q_u8(
        [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00, 0xff, 0xfe, 0xfd, 0xfc, 0xfb,
            0xfa, 0xf9,
        ]
        .as_ptr(),
    )
}

#[target_feature(enable = "neon")]
unsafe fn unpack_ternary(bytes: uint8x16_t, pos: u32, lut: uint8x16_t) -> int8x16_t {
    let shifted = match pos {
        0 => bytes,
        1 => vshrq_n_u8::<2>(bytes),
        2 => vshrq_n_u8::<4>(bytes),
        _ => vshrq_n_u8::<6>(bytes),
    };
    let idx = vandq_u8(shifted, vdupq_n_u8(0x03));
    vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx))
}

#[target_feature(enable = "neon")]
unsafe fn unpack_q4(bytes: uint8x16_t, hi: bool, lut: uint8x16_t) -> int8x16_t {
    let idx = if hi {
        vandq_u8(vshrq_n_u8::<4>(bytes), vdupq_n_u8(0x0F))
    } else {
        vandq_u8(bytes, vdupq_n_u8(0x0F))
    };
    vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx))
}

/// Interleave 4 columns of 4 weights into one `int8x16` for `sdot` / mull.
#[target_feature(enable = "neon")]
unsafe fn interleave_4x4(w0: int8x8_t, w1: int8x8_t, w2: int8x8_t, w3: int8x8_t) -> int8x16_t {
    // w*[c] for c in 0..4 → [w0c0, w1c0, w2c0, w3c0, w0c1, ...]
    let z01 = vzip_s8(w0, w1); // w0c0, w1c0, w0c1, w1c1, ...
    let z23 = vzip_s8(w2, w3);
    let lo = vzip_s16(vreinterpret_s16_s8(z01.0), vreinterpret_s16_s8(z23.0));
    vcombine_s8(vreinterpret_s8_s16(lo.0), vreinterpret_s8_s16(lo.1))
}

#[target_feature(enable = "neon")]
unsafe fn broadcast_i8x4(a0: i8, a1: i8, a2: i8, a3: i8) -> int8x16_t {
    let bytes = [
        a0, a1, a2, a3, a0, a1, a2, a3, a0, a1, a2, a3, a0, a1, a2, a3,
    ];
    vld1q_s8(bytes.as_ptr())
}

#[target_feature(enable = "neon")]
unsafe fn dot4_baseline(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    let prod = vmull_s8(vget_low_s8(w), vget_low_s8(a));
    let prod_hi = vmull_s8(vget_high_s8(w), vget_high_s8(a));
    // Each 4 adjacent i16 products belong to one column; pairwise-add to i32.
    let p0 = vpaddlq_s16(prod);
    let p1 = vpaddlq_s16(prod_hi);
    // p0 lanes: col0 (k0+k1), col0 (k2+k3), col1 ...
    let s0 = vpadd_s32(vget_low_s32(p0), vget_high_s32(p0));
    let s1 = vpadd_s32(vget_low_s32(p1), vget_high_s32(p1));
    vaddq_s32(acc, vcombine_s32(s0, s1))
}

#[target_feature(enable = "neon")]
unsafe fn ternary_quad_4(
    row: *const u8,
    acc: *mut i32,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
    dotprod: bool,
) {
    // Load 4 packed bytes.
    let packed = [
        *row,
        *row.add(1),
        *row.add(2),
        *row.add(3),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let b = vld1q_u8(packed.as_ptr());
    let lut = tern_lut();
    let w0 = unpack_ternary(b, 0, lut);
    let w1 = unpack_ternary(b, 1, lut);
    let w2 = unpack_ternary(b, 2, lut);
    let w3 = unpack_ternary(b, 3, lut);
    let w = interleave_4x4(
        vget_low_s8(w0),
        vget_low_s8(w1),
        vget_low_s8(w2),
        vget_low_s8(w3),
    );
    let a = broadcast_i8x4(a0, a1, a2, a3);
    let prev = vld1q_s32(acc);
    let next = if dotprod {
        ternary_sdot(prev, w, a)
    } else {
        dot4_baseline(prev, w, a)
    };
    vst1q_s32(acc, next);
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn ternary_sdot(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    vdotq_s32(acc, w, a)
}

#[target_feature(enable = "neon")]
unsafe fn q4_quad_4(
    row0: *const u8,
    row1: *const u8,
    acc: *mut i32,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
    dotprod: bool,
) {
    let p0 = [
        *row0,
        *row0.add(1),
        *row0.add(2),
        *row0.add(3),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let p1 = [
        *row1,
        *row1.add(1),
        *row1.add(2),
        *row1.add(3),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let b0 = vld1q_u8(p0.as_ptr());
    let b1 = vld1q_u8(p1.as_ptr());
    let lut = q4_lut();
    let w0 = unpack_q4(b0, false, lut);
    let w1 = unpack_q4(b0, true, lut);
    let w2 = unpack_q4(b1, false, lut);
    let w3 = unpack_q4(b1, true, lut);
    let w = interleave_4x4(
        vget_low_s8(w0),
        vget_low_s8(w1),
        vget_low_s8(w2),
        vget_low_s8(w3),
    );
    let a = broadcast_i8x4(a0, a1, a2, a3);
    let prev = vld1q_s32(acc);
    let next = if dotprod {
        ternary_sdot(prev, w, a)
    } else {
        dot4_baseline(prev, w, a)
    };
    vst1q_s32(acc, next);
}

macro_rules! ternary_range {
    ($name:ident, $feat:literal, $dotprod:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(
            xq: &[i8],
            data: &[u8],
            acc: &mut [i32],
            j_start: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            acc.fill(0);
            let width = acc.len();
            let mut t = t0;
            while t < t1 && !t.is_multiple_of(4) {
                let q = t / 4;
                let pos = t % 4;
                let a = xq[t] as i32;
                for (jj, slot) in acc.iter_mut().enumerate() {
                    let byte = data[q * n + j_start + jj];
                    *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
                }
                t += 1;
            }
            while t + 4 <= t1 {
                let a0 = xq[t];
                let a1 = xq[t + 1];
                let a2 = xq[t + 2];
                let a3 = xq[t + 3];
                let row = data.as_ptr().add((t / 4) * n + j_start);
                let mut jj = 0usize;
                while jj + 4 <= width {
                    ternary_quad_4(
                        row.add(jj),
                        acc.as_mut_ptr().add(jj),
                        a0,
                        a1,
                        a2,
                        a3,
                        $dotprod,
                    );
                    jj += 4;
                }
                while jj < width {
                    let byte = *row.add(jj);
                    acc[jj] += tern_from_2bit(byte & 0b11) * a0 as i32
                        + tern_from_2bit((byte >> 2) & 0b11) * a1 as i32
                        + tern_from_2bit((byte >> 4) & 0b11) * a2 as i32
                        + tern_from_2bit((byte >> 6) & 0b11) * a3 as i32;
                    jj += 1;
                }
                t += 4;
            }
            while t < t1 {
                let q = t / 4;
                let pos = t % 4;
                let a = xq[t] as i32;
                for (jj, slot) in acc.iter_mut().enumerate() {
                    let byte = data[q * n + j_start + jj];
                    *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
                }
                t += 1;
            }
        }
    };
}

ternary_range!(ternary_i8_range_neon, "neon", false);
ternary_range!(ternary_i8_range_dotprod, "dotprod", true);

macro_rules! q4_range {
    ($name:ident, $feat:literal, $dotprod:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(
            xq: &[i8],
            data: &[u8],
            acc: &mut [i32],
            j_start: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            acc.fill(0);
            let width = acc.len();
            let mut t = t0;
            while t < t1 {
                if t + 4 <= t1 && t.is_multiple_of(4) {
                    let a0 = xq[t];
                    let a1 = xq[t + 1];
                    let a2 = xq[t + 2];
                    let a3 = xq[t + 3];
                    let row0 = data.as_ptr().add((t / 2) * n + j_start);
                    let row1 = data.as_ptr().add((t / 2 + 1) * n + j_start);
                    let mut jj = 0usize;
                    while jj + 4 <= width {
                        q4_quad_4(
                            row0.add(jj),
                            row1.add(jj),
                            acc.as_mut_ptr().add(jj),
                            a0,
                            a1,
                            a2,
                            a3,
                            $dotprod,
                        );
                        jj += 4;
                    }
                    while jj < width {
                        let b0 = *row0.add(jj);
                        let b1 = *row1.add(jj);
                        acc[jj] += q4_from_nibble(b0 & 0x0F) * a0 as i32
                            + q4_from_nibble((b0 >> 4) & 0x0F) * a1 as i32
                            + q4_from_nibble(b1 & 0x0F) * a2 as i32
                            + q4_from_nibble((b1 >> 4) & 0x0F) * a3 as i32;
                        jj += 1;
                    }
                    t += 4;
                } else {
                    let pair = t / 2;
                    let hi = !t.is_multiple_of(2);
                    let a = xq[t] as i32;
                    for (jj, slot) in acc.iter_mut().enumerate() {
                        let byte = data[pair * n + j_start + jj];
                        let nibble = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
                        *slot += q4_from_nibble(nibble) * a;
                    }
                    t += 1;
                }
            }
        }
    };
}

q4_range!(q4_i8_range_neon, "neon", false);
q4_range!(q4_i8_range_dotprod, "dotprod", true);
