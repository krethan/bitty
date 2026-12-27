//! AVX-512 INT8 kernels: VNNI `vpdpbusd` and AVX-512BW `vpmaddubsw`.
//!
//! Weights stay chunk-major. Each aligned k-quad is unpacked for 16 (or 64)
//! consecutive output columns, interleaved so each `i32` lane holds the four
//! k-weights of one column, then reduced with an unsigned×signed dot.
//! See [`super::int8`] for the zero-point correction and saturation bounds.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "x86_64")]

use super::int8::{write_q4_i8_scales, write_ternary_i8_scales, Q4_ZP, TERNARY_ZP};
use super::{
    avx512_enabled, avx512_int8_use_vnni, q4_from_nibble, tern_from_2bit, ternary_scale_mode,
    ScaleMode,
};
use crate::scheme::QuantizedTensor;
use rayon::prelude::*;
use std::arch::x86_64::*;

const NR: usize = 64;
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        ternary_i8_cols_avx512(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        q4_i8_cols_avx512(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        ternary_i8_gemm_avx512(xq, act_scales, weight, out, m, k, n);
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        q4_i8_gemm_avx512(xq, act_scales, weight, out, m, k, n);
    }
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn ternary_i8_cols_avx512(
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
    let mode = ternary_scale_mode(weight, n, k);
    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            out_chunk.fill(0.0);
            let mut t = 0usize;
            let mut first = true;
            while t < k {
                let g = t / gs;
                let t_end = ((g + 1) * gs).min(k);
                ternary_i8_range(xq, &weight.data, &mut acc, j_start, n, t, t_end);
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
            if !matches!(mode, ScaleMode::GroupedShared) {
                for v in out_chunk.iter_mut() {
                    *v *= act_scale;
                }
            }
        }
        _ => {
            ternary_i8_range(xq, &weight.data, &mut acc, j_start, n, 0, k);
            write_ternary_i8_scales(
                &acc, out_chunk, weight, j_start, n, k, act_scale, None, false,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_i8_cols_avx512(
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
        q4_i8_range(xq, &weight.data, &mut acc, j_start, n, t0, t1);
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

unsafe fn out_at(addr: usize, idx: usize) -> *mut f32 {
    (addr as *mut f32).add(idx)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn ternary_i8_gemm_avx512(
    xq: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let xq_addr = xq.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    map_col_tiles(n, |j0, j1| {
        let xq = std::slice::from_raw_parts(xq_addr as *const i8, m * k);
        let mut r0 = 0usize;
        while r0 < m {
            let mr = (m - r0).min(MR);
            ternary_i8_panel_mr(xq, act_scales, weight, out_addr, r0, mr, k, n, j0, j1);
            r0 += mr;
        }
    });
}

/// Unpack each 16-column weight panel once and reuse it across `mr` rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn ternary_i8_panel_mr(
    xq: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out_addr: usize,
    r0: usize,
    mr: usize,
    k: usize,
    n: usize,
    j0: usize,
    j1: usize,
) {
    let width = j1 - j0;
    let mode = ternary_scale_mode(weight, n, k);
    let grouped = matches!(mode, ScaleMode::Grouped | ScaleMode::GroupedShared);
    let gs = if grouped {
        weight.config.group_size
    } else {
        k.max(1)
    };
    let mut t = 0usize;
    let mut first = true;
    while t < k {
        let g = if grouped { t / gs } else { 0 };
        let t_end = if grouped { ((g + 1) * gs).min(k) } else { k };
        let mut acc = vec![0i32; mr * width];
        ternary_i8_range_mr(
            xq,
            r0,
            mr,
            k,
            &weight.data,
            &mut acc,
            j0,
            width,
            n,
            t,
            t_end,
        );
        for r in 0..mr {
            let row_out =
                std::slice::from_raw_parts_mut(out_at(out_addr, (r0 + r) * n + j0), width);
            if grouped {
                write_ternary_i8_scales(
                    &acc[r * width..(r + 1) * width],
                    row_out,
                    weight,
                    j0,
                    n,
                    k,
                    act_scales[r0 + r],
                    Some(g),
                    !first,
                );
            } else {
                write_ternary_i8_scales(
                    &acc[r * width..(r + 1) * width],
                    row_out,
                    weight,
                    j0,
                    n,
                    k,
                    act_scales[r0 + r],
                    None,
                    false,
                );
            }
        }
        first = false;
        t = t_end;
        if !grouped {
            break;
        }
    }
    if grouped && !matches!(mode, ScaleMode::GroupedShared) {
        for r in 0..mr {
            let row_out =
                std::slice::from_raw_parts_mut(out_at(out_addr, (r0 + r) * n + j0), width);
            let scale = act_scales[r0 + r];
            for v in row_out.iter_mut() {
                *v *= scale;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_i8_gemm_avx512(
    xq: &[i8],
    act_scales: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let xq_addr = xq.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    map_col_tiles(n, |j0, j1| {
        let xq = std::slice::from_raw_parts(xq_addr as *const i8, m * k);
        let mut r0 = 0usize;
        while r0 < m {
            let mr = (m - r0).min(MR);
            q4_i8_panel_mr(xq, act_scales, weight, out_addr, r0, mr, k, n, j0, j1);
            r0 += mr;
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_i8_panel_mr(
    xq: &[i8],
    act_inv_scales: &[f32],
    weight: &QuantizedTensor,
    out_addr: usize,
    r0: usize,
    mr: usize,
    k: usize,
    n: usize,
    j0: usize,
    j1: usize,
) {
    let gs = weight.config.group_size;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let width = j1 - j0;
    for g in 0..num_groups {
        let t0 = if gs > 0 { g * gs } else { 0 };
        let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
        let mut acc = vec![0i32; mr * width];
        q4_i8_range_mr(xq, r0, mr, k, &weight.data, &mut acc, j0, width, n, t0, t1);
        for r in 0..mr {
            let row_out =
                std::slice::from_raw_parts_mut(out_at(out_addr, (r0 + r) * n + j0), width);
            write_q4_i8_scales(
                &acc[r * width..(r + 1) * width],
                row_out,
                weight,
                j0,
                num_groups,
                g,
                act_inv_scales[r0 + r],
                g > 0,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[allow(clippy::needless_range_loop)]
unsafe fn ternary_i8_range_mr(
    xq: &[i8],
    r0: usize,
    mr: usize,
    k: usize,
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    width: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    acc.fill(0);
    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        for r in 0..mr {
            scalar_ternary_step(
                &xq[(r0 + r) * k..(r0 + r) * k + k],
                data,
                &mut acc[r * width..(r + 1) * width],
                j_start,
                n,
                t,
            );
        }
        t += 1;
    }
    let use_vnni = avx512_int8_use_vnni();
    let mut vnni_sum = vec![0i32; mr];
    while t + 4 <= t1 {
        let q = t / 4;
        let row = data.as_ptr().add(q * n + j_start);
        let mut jj = 0usize;
        for r in 0..mr {
            let base = (r0 + r) * k + t;
            vnni_sum[r] +=
                xq[base] as i32 + xq[base + 1] as i32 + xq[base + 2] as i32 + xq[base + 3] as i32;
        }
        // Unpack 16 columns once, then VNNI against every activation row.
        while jj + 16 <= width {
            let bytes = _mm_loadu_si128(row.add(jj) as *const __m128i);
            let lut = tern_lut_u8();
            let w = interleave_4x16(
                unpack_ternary_u8_16(bytes, 0, lut),
                unpack_ternary_u8_16(bytes, 1, lut),
                unpack_ternary_u8_16(bytes, 2, lut),
                unpack_ternary_u8_16(bytes, 3, lut),
            );
            for r in 0..mr {
                let base = (r0 + r) * k + t;
                let a0 = xq[base];
                let a1 = xq[base + 1];
                let a2 = xq[base + 2];
                let a3 = xq[base + 3];
                let a = broadcast_i8x4(a0, a1, a2, a3);
                let ptr = acc.as_mut_ptr().add(r * width + jj);
                let prev = _mm512_loadu_si512(ptr as *const __m512i);
                let next = dpbusd_or_maddubs(prev, w, a, use_vnni);
                _mm512_storeu_si512(ptr as *mut __m512i, next);
            }
            jj += 16;
        }
        while jj < width {
            for r in 0..mr {
                let base = (r0 + r) * k + t;
                unsigned_ternary_quad(
                    data,
                    &mut acc[r * width..(r + 1) * width],
                    j_start,
                    n,
                    jj,
                    t,
                    xq[base],
                    xq[base + 1],
                    xq[base + 2],
                    xq[base + 3],
                );
            }
            jj += 1;
        }
        t += 4;
    }
    for r in 0..mr {
        let corr = TERNARY_ZP * vnni_sum[r];
        if corr != 0 {
            for jj in 0..width {
                acc[r * width + jj] -= corr;
            }
        }
    }
    while t < t1 {
        for r in 0..mr {
            scalar_ternary_step(
                &xq[(r0 + r) * k..(r0 + r) * k + k],
                data,
                &mut acc[r * width..(r + 1) * width],
                j_start,
                n,
                t,
            );
        }
        t += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[allow(clippy::needless_range_loop)]
unsafe fn q4_i8_range_mr(
    xq: &[i8],
    r0: usize,
    mr: usize,
    k: usize,
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    width: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    // Fall back to per-row ranges for the uncommon unaligned tails; the
    // aligned 4-wide body still unpacks once per column tile.
    if t0.is_multiple_of(4) && t1.saturating_sub(t0) >= 4 {
        acc.fill(0);
        let mut t = t0;
        let use_vnni = avx512_int8_use_vnni();
        let mut vnni_sum = vec![0i32; mr];
        while t + 4 <= t1 {
            let row0 = data.as_ptr().add((t / 2) * n + j_start);
            let row1 = data.as_ptr().add((t / 2 + 1) * n + j_start);
            let mut jj = 0usize;
            for r in 0..mr {
                let base = (r0 + r) * k + t;
                vnni_sum[r] += xq[base] as i32
                    + xq[base + 1] as i32
                    + xq[base + 2] as i32
                    + xq[base + 3] as i32;
            }
            while jj + 16 <= width {
                let b0 = _mm_loadu_si128(row0.add(jj) as *const __m128i);
                let b1 = _mm_loadu_si128(row1.add(jj) as *const __m128i);
                let lut = q4_lut_u8();
                let w = interleave_4x16(
                    unpack_q4_u8_16(b0, false, lut),
                    unpack_q4_u8_16(b0, true, lut),
                    unpack_q4_u8_16(b1, false, lut),
                    unpack_q4_u8_16(b1, true, lut),
                );
                for r in 0..mr {
                    let base = (r0 + r) * k + t;
                    let a0 = xq[base];
                    let a1 = xq[base + 1];
                    let a2 = xq[base + 2];
                    let a3 = xq[base + 3];
                    let a = broadcast_i8x4(a0, a1, a2, a3);
                    let ptr = acc.as_mut_ptr().add(r * width + jj);
                    let prev = _mm512_loadu_si512(ptr as *const __m512i);
                    let next = dpbusd_or_maddubs(prev, w, a, use_vnni);
                    _mm512_storeu_si512(ptr as *mut __m512i, next);
                }
                jj += 16;
            }
            while jj < width {
                for r in 0..mr {
                    let base = (r0 + r) * k + t;
                    unsigned_q4_quad(
                        data,
                        &mut acc[r * width..(r + 1) * width],
                        j_start,
                        n,
                        jj,
                        t,
                        xq[base],
                        xq[base + 1],
                        xq[base + 2],
                        xq[base + 3],
                    );
                }
                jj += 1;
            }
            t += 4;
        }
        for r in 0..mr {
            let corr = Q4_ZP * vnni_sum[r];
            if corr != 0 {
                for jj in 0..width {
                    acc[r * width + jj] -= corr;
                }
            }
        }
        while t < t1 {
            for r in 0..mr {
                scalar_q4_step(
                    &xq[(r0 + r) * k..(r0 + r) * k + k],
                    data,
                    &mut acc[r * width..(r + 1) * width],
                    j_start,
                    n,
                    t,
                );
            }
            t += 1;
        }
        return;
    }
    for r in 0..mr {
        q4_i8_range(
            &xq[(r0 + r) * k..(r0 + r) * k + k],
            data,
            &mut acc[r * width..(r + 1) * width],
            j_start,
            n,
            t0,
            t1,
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn ternary_i8_range(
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
        scalar_ternary_step(xq, data, acc, j_start, n, t);
        t += 1;
    }
    let mut vnni_sum = 0i32;
    let use_vnni = avx512_int8_use_vnni();
    while t + 4 <= t1 {
        let a0 = xq[t];
        let a1 = xq[t + 1];
        let a2 = xq[t + 2];
        let a3 = xq[t + 3];
        vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
        let q = t / 4;
        let row = data.as_ptr().add(q * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            ternary_quad_u8_16(
                row.add(jj),
                acc.as_mut_ptr().add(jj),
                a0,
                a1,
                a2,
                a3,
                use_vnni,
            );
            jj += 16;
        }
        while jj < width {
            unsigned_ternary_quad(data, acc, j_start, n, jj, t, a0, a1, a2, a3);
            jj += 1;
        }
        t += 4;
    }
    if vnni_sum != 0 || t > t0 {
        // Correct every column for the unsigned-shifted quads.
        let corr = TERNARY_ZP * vnni_sum;
        if corr != 0 {
            for slot in acc.iter_mut() {
                *slot -= corr;
            }
        }
    }
    while t < t1 {
        scalar_ternary_step(xq, data, acc, j_start, n, t);
        t += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_i8_range(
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
    if t < t1 && !t.is_multiple_of(2) {
        scalar_q4_step(xq, data, acc, j_start, n, t);
        t += 1;
    }
    // Align to a 4-wide VNNI group when possible.
    if t + 2 <= t1 && !t.is_multiple_of(4) {
        q4_pair_range(xq, data, acc, j_start, n, t, true);
        t += 2;
    }
    let mut vnni_sum = 0i32;
    let use_vnni = avx512_int8_use_vnni();
    while t + 4 <= t1 {
        let a0 = xq[t];
        let a1 = xq[t + 1];
        let a2 = xq[t + 2];
        let a3 = xq[t + 3];
        vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
        let row0 = data.as_ptr().add((t / 2) * n + j_start);
        let row1 = data.as_ptr().add((t / 2 + 1) * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            q4_quad_u8_16(
                row0.add(jj),
                row1.add(jj),
                acc.as_mut_ptr().add(jj),
                a0,
                a1,
                a2,
                a3,
                use_vnni,
            );
            jj += 16;
        }
        while jj < width {
            unsigned_q4_quad(data, acc, j_start, n, jj, t, a0, a1, a2, a3);
            jj += 1;
        }
        t += 4;
    }
    let corr = Q4_ZP * vnni_sum;
    if corr != 0 {
        for slot in acc.iter_mut() {
            *slot -= corr;
        }
    }
    while t + 2 <= t1 {
        q4_pair_range(xq, data, acc, j_start, n, t, false);
        t += 2;
    }
    if t < t1 {
        scalar_q4_step(xq, data, acc, j_start, n, t);
    }
}

#[inline]
fn scalar_ternary_step(
    xq: &[i8],
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    t: usize,
) {
    let q = t / 4;
    let pos = t % 4;
    let a = xq[t] as i32;
    for (jj, slot) in acc.iter_mut().enumerate() {
        let byte = data[q * n + j_start + jj];
        *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
    }
}

#[inline]
fn scalar_q4_step(xq: &[i8], data: &[u8], acc: &mut [i32], j_start: usize, n: usize, t: usize) {
    let pair = t / 2;
    let hi = !t.is_multiple_of(2);
    let a = xq[t] as i32;
    for (jj, slot) in acc.iter_mut().enumerate() {
        let byte = data[pair * n + j_start + jj];
        let nibble = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
        *slot += q4_from_nibble(nibble) * a;
    }
}

fn unsigned_ternary_quad(
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    jj: usize,
    t: usize,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
) {
    let byte = data[(t / 4) * n + j_start + jj];
    let w0 = tern_from_2bit(byte & 0b11) + TERNARY_ZP;
    let w1 = tern_from_2bit((byte >> 2) & 0b11) + TERNARY_ZP;
    let w2 = tern_from_2bit((byte >> 4) & 0b11) + TERNARY_ZP;
    let w3 = tern_from_2bit((byte >> 6) & 0b11) + TERNARY_ZP;
    acc[jj] += w0 * a0 as i32 + w1 * a1 as i32 + w2 * a2 as i32 + w3 * a3 as i32;
}

fn unsigned_q4_quad(
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    jj: usize,
    t: usize,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
) {
    let b0 = data[(t / 2) * n + j_start + jj];
    let b1 = data[(t / 2 + 1) * n + j_start + jj];
    let w0 = q4_from_nibble(b0 & 0x0F) + Q4_ZP;
    let w1 = q4_from_nibble((b0 >> 4) & 0x0F) + Q4_ZP;
    let w2 = q4_from_nibble(b1 & 0x0F) + Q4_ZP;
    let w3 = q4_from_nibble((b1 >> 4) & 0x0F) + Q4_ZP;
    acc[jj] += w0 * a0 as i32 + w1 * a1 as i32 + w2 * a2 as i32 + w3 * a3 as i32;
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_pair_range(
    xq: &[i8],
    data: &[u8],
    acc: &mut [i32],
    j_start: usize,
    n: usize,
    t: usize,
    unsigned: bool,
) {
    let a0 = xq[t];
    let a1 = xq[t + 1];
    if unsigned {
        // Two-wide unsigned path still needs a matching correction.
        let zp_sum = Q4_ZP * (a0 as i32 + a1 as i32);
        for jj in 0..acc.len() {
            let byte = data[(t / 2) * n + j_start + jj];
            let w0 = q4_from_nibble(byte & 0x0F) + Q4_ZP;
            let w1 = q4_from_nibble((byte >> 4) & 0x0F) + Q4_ZP;
            acc[jj] += w0 * a0 as i32 + w1 * a1 as i32 - zp_sum;
        }
    } else {
        scalar_q4_step(xq, data, acc, j_start, n, t);
        scalar_q4_step(xq, data, acc, j_start, n, t + 1);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn tern_lut_u8() -> __m512i {
    // {0,1,2} = signed {-1,0,+1} + 1. Encoding: 00 → −1, 01 → +1, else 0.
    let lane = _mm_setr_epi8(0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    _mm512_broadcast_i32x4(lane)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q4_lut_u8() -> __m512i {
    // signed LUT + 8: 0..7 → 8..15, then 8, 7, …, 1 for 0,−1,..,−7.
    let lane = _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1);
    _mm512_broadcast_i32x4(lane)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack_ternary_u8_16(bytes: __m128i, pos: u32, lut: __m512i) -> __m128i {
    let z = _mm512_castsi128_si512(bytes);
    let shifted = match pos {
        0 => z,
        1 => _mm512_srli_epi16(z, 2),
        2 => _mm512_srli_epi16(z, 4),
        _ => _mm512_srli_epi16(z, 6),
    };
    let idx = _mm512_and_si512(shifted, _mm512_set1_epi8(0x03));
    _mm512_castsi512_si128(_mm512_shuffle_epi8(lut, idx))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn unpack_q4_u8_16(bytes: __m128i, hi: bool, lut: __m512i) -> __m128i {
    let z = _mm512_castsi128_si512(bytes);
    let idx = if hi {
        _mm512_and_si512(_mm512_srli_epi16(z, 4), _mm512_set1_epi8(0x0F))
    } else {
        _mm512_and_si512(z, _mm512_set1_epi8(0x0F))
    };
    _mm512_castsi512_si128(_mm512_shuffle_epi8(lut, idx))
}

/// Interleave four 16-column weight vectors into VNNI layout:
/// lane `j` holds `[w0[j], w1[j], w2[j], w3[j]]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn interleave_4x16(w0: __m128i, w1: __m128i, w2: __m128i, w3: __m128i) -> __m512i {
    let t0 = _mm_unpacklo_epi8(w0, w1);
    let t1 = _mm_unpackhi_epi8(w0, w1);
    let t2 = _mm_unpacklo_epi8(w2, w3);
    let t3 = _mm_unpackhi_epi8(w2, w3);
    let u0 = _mm_unpacklo_epi16(t0, t2);
    let u1 = _mm_unpackhi_epi16(t0, t2);
    let u2 = _mm_unpacklo_epi16(t1, t3);
    let u3 = _mm_unpackhi_epi16(t1, t3);
    let mut z = _mm512_castsi128_si512(u0);
    z = _mm512_inserti32x4(z, u1, 1);
    z = _mm512_inserti32x4(z, u2, 2);
    z = _mm512_inserti32x4(z, u3, 3);
    z
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn broadcast_i8x4(a0: i8, a1: i8, a2: i8, a3: i8) -> __m512i {
    let packed = i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]);
    _mm512_set1_epi32(packed)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dpbusd_or_maddubs(acc: __m512i, w: __m512i, a: __m512i, use_vnni: bool) -> __m512i {
    if use_vnni {
        dpbusd_vnni(acc, w, a)
    } else {
        let pairs = _mm512_maddubs_epi16(w, a);
        _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)))
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dpbusd_vnni(acc: __m512i, w: __m512i, a: __m512i) -> __m512i {
    _mm512_dpbusd_epi32(acc, w, a)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn ternary_quad_u8_16(
    row: *const u8,
    acc: *mut i32,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
    use_vnni: bool,
) {
    let bytes = _mm_loadu_si128(row as *const __m128i);
    let lut = tern_lut_u8();
    let w0 = unpack_ternary_u8_16(bytes, 0, lut);
    let w1 = unpack_ternary_u8_16(bytes, 1, lut);
    let w2 = unpack_ternary_u8_16(bytes, 2, lut);
    let w3 = unpack_ternary_u8_16(bytes, 3, lut);
    let w = interleave_4x16(w0, w1, w2, w3);
    let a = broadcast_i8x4(a0, a1, a2, a3);
    let prev = _mm512_loadu_si512(acc as *const __m512i);
    let next = dpbusd_or_maddubs(prev, w, a, use_vnni);
    _mm512_storeu_si512(acc as *mut __m512i, next);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q4_quad_u8_16(
    row0: *const u8,
    row1: *const u8,
    acc: *mut i32,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
    use_vnni: bool,
) {
    let b0 = _mm_loadu_si128(row0 as *const __m128i);
    let b1 = _mm_loadu_si128(row1 as *const __m128i);
    let lut = q4_lut_u8();
    let w0 = unpack_q4_u8_16(b0, false, lut);
    let w1 = unpack_q4_u8_16(b0, true, lut);
    let w2 = unpack_q4_u8_16(b1, false, lut);
    let w3 = unpack_q4_u8_16(b1, true, lut);
    let w = interleave_4x16(w0, w1, w2, w3);
    let a = broadcast_i8x4(a0, a1, a2, a3);
    let prev = _mm512_loadu_si512(acc as *const __m512i);
    let next = dpbusd_or_maddubs(prev, w, a, use_vnni);
    _mm512_storeu_si512(acc as *mut __m512i, next);
}
