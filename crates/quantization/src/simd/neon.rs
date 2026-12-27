//! ARM NEON kernels for packed ternary and Q4 decode.
//!
//! Weights are stored chunk-major (`data[q * n + j]`). The kernels unpack 16
//! consecutive output columns with `vqtbl1q_u8`, widen to f32/i32, and
//! FMA/MAC against a broadcast activation.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "aarch64")]

use super::{neon_enabled, q4_from_nibble, tern_from_2bit};
use crate::scheme::QuantizedTensor;
use std::arch::aarch64::*;

/// Column-range ternary f32 matmul. Returns `false` if NEON is off.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ternary_f32_cols(
    in_row: &[f32],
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
        ternary_f32_cols_neon(in_row, weight, out_chunk, j_start, j_end, k, n);
    }
    true
}

/// Column-range ternary A8 matmul.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ternary_i8_cols(
    xq: &[i32],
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
        ternary_i8_cols_neon(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
    }
    true
}

/// Column-range Q4 f32 matmul.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4_f32_cols(
    in_row: &[f32],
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
        q4_f32_cols_neon(in_row, weight, out_chunk, j_start, j_end, k, n);
    }
    true
}

/// Column-range Q4 A8 matmul.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4_i8_cols(
    xq: &[i32],
    act_inv_scale: f32,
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
        q4_i8_cols_neon(xq, act_inv_scale, weight, out_chunk, j_start, j_end, k, n);
    }
    true
}

#[inline]
pub(super) fn ternary_scale_mode(weight: &QuantizedTensor, n: usize, k: usize) -> ScaleMode {
    let gs = weight.config.group_size;
    if gs > 0 {
        if weight.scales.len() == k.div_ceil(gs) {
            ScaleMode::GroupedShared
        } else {
            ScaleMode::Grouped
        }
    } else if weight.scales.len() == n {
        ScaleMode::PerNeuron
    } else {
        ScaleMode::Single
    }
}

#[derive(Clone, Copy)]
pub(super) enum ScaleMode {
    Single,
    PerNeuron,
    Grouped,
    GroupedShared,
}

#[target_feature(enable = "neon")]
unsafe fn ternary_f32_cols_neon(
    in_row: &[f32],
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) {
    let data = weight.data.as_ptr();
    let width = j_end - j_start;
    let mode = ternary_scale_mode(weight, n, k);
    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let num_groups = k.div_ceil(gs);
            let shared = matches!(mode, ScaleMode::GroupedShared);
            out_chunk.fill(0.0);
            let mut gacc = vec![0.0f32; width];
            let mut t = 0usize;
            while t < k {
                let g = t / gs;
                let t_end = ((g + 1) * gs).min(k);
                gacc.fill(0.0);
                ternary_f32_range(in_row, data, gacc.as_mut_ptr(), j_start, width, n, t, t_end);
                if shared {
                    let scale = weight.scales[g];
                    for (jj, v) in out_chunk.iter_mut().enumerate() {
                        *v += gacc[jj] * scale;
                    }
                } else {
                    for jj in 0..width {
                        let scale = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j_start + jj,
                            g,
                        );
                        out_chunk[jj] += gacc[jj] * scale;
                    }
                }
                t = t_end;
            }
        }
        ScaleMode::PerNeuron => {
            ternary_f32_range(
                in_row,
                data,
                out_chunk.as_mut_ptr(),
                j_start,
                width,
                n,
                0,
                k,
            );
            for jj in 0..width {
                out_chunk[jj] *= weight.scales[j_start + jj];
            }
        }
        ScaleMode::Single => {
            let scale = weight.scales[0];
            ternary_f32_range(
                in_row,
                data,
                out_chunk.as_mut_ptr(),
                j_start,
                width,
                n,
                0,
                k,
            );
            if scale != 1.0 {
                for v in out_chunk.iter_mut() {
                    *v *= scale;
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn ternary_i8_cols_neon(
    xq: &[i32],
    act_scale: f32,
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) {
    let data = weight.data.as_ptr();
    let width = j_end - j_start;
    let mode = ternary_scale_mode(weight, n, k);
    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let num_groups = k.div_ceil(gs);
            let shared = matches!(mode, ScaleMode::GroupedShared);
            let mut acc_i = vec![0i32; width];
            out_chunk.fill(0.0);
            let mut t = 0usize;
            while t < k {
                let g = t / gs;
                let t_end = ((g + 1) * gs).min(k);
                acc_i.fill(0);
                ternary_i8_range(xq, data, acc_i.as_mut_ptr(), j_start, width, n, t, t_end);
                if shared {
                    let scale = act_scale * weight.scales[g];
                    for (jj, v) in out_chunk.iter_mut().enumerate() {
                        *v += acc_i[jj] as f32 * scale;
                    }
                } else {
                    for jj in 0..width {
                        let scale = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j_start + jj,
                            g,
                        );
                        out_chunk[jj] += acc_i[jj] as f32 * scale;
                    }
                }
                t = t_end;
            }
            if !shared {
                for v in out_chunk.iter_mut() {
                    *v *= act_scale;
                }
            }
        }
        ScaleMode::PerNeuron => {
            let mut acc_i = vec![0i32; width];
            ternary_i8_range(xq, data, acc_i.as_mut_ptr(), j_start, width, n, 0, k);
            for jj in 0..width {
                out_chunk[jj] = acc_i[jj] as f32 * act_scale * weight.scales[j_start + jj];
            }
        }
        ScaleMode::Single => {
            let mut acc_i = vec![0i32; width];
            ternary_i8_range(xq, data, acc_i.as_mut_ptr(), j_start, width, n, 0, k);
            let scale = act_scale * weight.scales[0];
            for jj in 0..width {
                out_chunk[jj] = acc_i[jj] as f32 * scale;
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4_f32_cols_neon(
    in_row: &[f32],
    weight: &QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) {
    let gs = weight.config.group_size;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };
    let data = weight.data.as_ptr();
    let width = j_end - j_start;
    let mut gacc = vec![0.0f32; width];
    out_chunk.fill(0.0);

    for g in 0..num_groups {
        let col_start = if gs > 0 { g * gs } else { 0 };
        let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
        gacc.fill(0.0);
        q4_f32_range(
            in_row,
            data,
            gacc.as_mut_ptr(),
            j_start,
            width,
            n,
            col_start,
            col_end,
        );
        for jj in 0..width {
            let scale = crate::q4::q4_scale(&weight.scales, num_groups, j_start + jj, g);
            out_chunk[jj] += gacc[jj] * scale;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4_i8_cols_neon(
    xq: &[i32],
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
    let data = weight.data.as_ptr();
    let width = j_end - j_start;
    let mut gacc = vec![0i32; width];
    out_chunk.fill(0.0);

    for g in 0..num_groups {
        let col_start = if gs > 0 { g * gs } else { 0 };
        let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
        gacc.fill(0);
        q4_i8_range(
            xq,
            data,
            gacc.as_mut_ptr(),
            j_start,
            width,
            n,
            col_start,
            col_end,
        );
        for jj in 0..width {
            let scale = crate::q4::q4_scale(&weight.scales, num_groups, j_start + jj, g);
            out_chunk[jj] += gacc[jj] as f32 * (scale / act_inv_scale);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn ternary_f32_range(
    in_row: &[f32],
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    width: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    for jj in 0..width {
        *acc.add(jj) = 0.0;
    }

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let q = t / 4;
        let pos = t % 4;
        let x = in_row[t];
        for jj in 0..width {
            let byte = *data.add(q * n + j_start + jj);
            let w = tern_from_2bit((byte >> (2 * pos)) & 0b11) as f32;
            *acc.add(jj) += w * x;
        }
        t += 1;
    }
    while t + 4 <= t1 {
        let q = t / 4;
        let x0 = in_row[t];
        let x1 = in_row[t + 1];
        let x2 = in_row[t + 2];
        let x3 = in_row[t + 3];
        let row = data.add(q * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            ternary_f32_quad_16(row.add(jj), acc.add(jj), x0, x1, x2, x3);
            jj += 16;
        }
        while jj < width {
            let byte = *row.add(jj);
            let mut sum = 0.0f32;
            for pos in 0..4 {
                let w = tern_from_2bit((byte >> (2 * pos)) & 0b11) as f32;
                sum += w * in_row[t + pos];
            }
            *acc.add(jj) += sum;
            jj += 1;
        }
        t += 4;
    }
    while t < t1 {
        let q = t / 4;
        let pos = t % 4;
        let x = in_row[t];
        for jj in 0..width {
            let byte = *data.add(q * n + j_start + jj);
            let w = tern_from_2bit((byte >> (2 * pos)) & 0b11) as f32;
            *acc.add(jj) += w * x;
        }
        t += 1;
    }
}

#[target_feature(enable = "neon")]
unsafe fn ternary_i8_range(
    xq: &[i32],
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    width: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    for jj in 0..width {
        *acc.add(jj) = 0;
    }

    let mut t = t0;
    while t < t1 && !t.is_multiple_of(4) {
        let q = t / 4;
        let pos = t % 4;
        let x = xq[t];
        for jj in 0..width {
            let byte = *data.add(q * n + j_start + jj);
            *acc.add(jj) += tern_from_2bit((byte >> (2 * pos)) & 0b11) * x;
        }
        t += 1;
    }
    while t + 4 <= t1 {
        let q = t / 4;
        let x0 = xq[t];
        let x1 = xq[t + 1];
        let x2 = xq[t + 2];
        let x3 = xq[t + 3];
        let row = data.add(q * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            ternary_i8_quad_16(row.add(jj), acc.add(jj), x0, x1, x2, x3);
            jj += 16;
        }
        while jj < width {
            let byte = *row.add(jj);
            let mut sum = 0i32;
            for pos in 0..4 {
                sum += tern_from_2bit((byte >> (2 * pos)) & 0b11) * xq[t + pos];
            }
            *acc.add(jj) += sum;
            jj += 1;
        }
        t += 4;
    }
    while t < t1 {
        let q = t / 4;
        let pos = t % 4;
        let x = xq[t];
        for jj in 0..width {
            let byte = *data.add(q * n + j_start + jj);
            *acc.add(jj) += tern_from_2bit((byte >> (2 * pos)) & 0b11) * x;
        }
        t += 1;
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4_f32_range(
    in_row: &[f32],
    data: *const u8,
    acc: *mut f32,
    j_start: usize,
    width: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let x = in_row[col];
        for jj in 0..width {
            let byte = *data.add((col / 2) * n + j_start + jj);
            *acc.add(jj) += q4_from_nibble((byte >> 4) & 0x0F) as f32 * x;
        }
        col += 1;
    }
    while col + 1 < col1 {
        let pair = col / 2;
        let x0 = in_row[col];
        let x1 = in_row[col + 1];
        let row = data.add(pair * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            q4_f32_pair_16(row.add(jj), acc.add(jj), x0, x1);
            jj += 16;
        }
        while jj < width {
            let byte = *row.add(jj);
            let w0 = q4_from_nibble(byte & 0x0F) as f32;
            let w1 = q4_from_nibble((byte >> 4) & 0x0F) as f32;
            *acc.add(jj) += w0 * x0 + w1 * x1;
            jj += 1;
        }
        col += 2;
    }
    if col < col1 {
        let x = in_row[col];
        for jj in 0..width {
            let byte = *data.add((col / 2) * n + j_start + jj);
            let nibble = if col.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            *acc.add(jj) += q4_from_nibble(nibble) as f32 * x;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4_i8_range(
    xq: &[i32],
    data: *const u8,
    acc: *mut i32,
    j_start: usize,
    width: usize,
    n: usize,
    col0: usize,
    col1: usize,
) {
    let mut col = col0;
    if col < col1 && !col.is_multiple_of(2) {
        let x = xq[col];
        for jj in 0..width {
            let byte = *data.add((col / 2) * n + j_start + jj);
            *acc.add(jj) += q4_from_nibble((byte >> 4) & 0x0F) * x;
        }
        col += 1;
    }
    while col + 1 < col1 {
        let pair = col / 2;
        let x0 = xq[col];
        let x1 = xq[col + 1];
        let row = data.add(pair * n + j_start);
        let mut jj = 0usize;
        while jj + 16 <= width {
            q4_i8_pair_16(row.add(jj), acc.add(jj), x0, x1);
            jj += 16;
        }
        while jj < width {
            let byte = *row.add(jj);
            let w0 = q4_from_nibble(byte & 0x0F);
            let w1 = q4_from_nibble((byte >> 4) & 0x0F);
            *acc.add(jj) += w0 * x0 + w1 * x1;
            jj += 1;
        }
        col += 2;
    }
    if col < col1 {
        let x = xq[col];
        for jj in 0..width {
            let byte = *data.add((col / 2) * n + j_start + jj);
            let nibble = if col.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            *acc.add(jj) += q4_from_nibble(nibble) * x;
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn tern_lut() -> uint8x16_t {
    vld1q_u8(
        [
            0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ]
        .as_ptr(),
    )
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn q4_lut() -> uint8x16_t {
    vld1q_u8(
        [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00, 0xff, 0xfe, 0xfd, 0xfc, 0xfb,
            0xfa, 0xf9,
        ]
        .as_ptr(),
    )
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack_ternary_16(bytes: uint8x16_t, pos: u32, lut: uint8x16_t) -> int8x16_t {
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
pub(super) unsafe fn unpack_q4_lo_16(bytes: uint8x16_t, lut: uint8x16_t) -> int8x16_t {
    let idx = vandq_u8(bytes, vdupq_n_u8(0x0F));
    vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx))
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack_q4_hi_16(bytes: uint8x16_t, lut: uint8x16_t) -> int8x16_t {
    let idx = vandq_u8(vshrq_n_u8::<4>(bytes), vdupq_n_u8(0x0F));
    vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx))
}

#[target_feature(enable = "neon")]
unsafe fn i8x16_fmadd_f32(acc: *mut f32, w: int8x16_t, x: f32) {
    let xv = vdupq_n_f32(x);
    let lo16 = vmovl_s8(vget_low_s8(w));
    let hi16 = vmovl_s8(vget_high_s8(w));
    let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
    let w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
    vst1q_f32(acc, vfmaq_f32(vld1q_f32(acc), w0, xv));
    vst1q_f32(acc.add(4), vfmaq_f32(vld1q_f32(acc.add(4)), w1, xv));
    vst1q_f32(acc.add(8), vfmaq_f32(vld1q_f32(acc.add(8)), w2, xv));
    vst1q_f32(acc.add(12), vfmaq_f32(vld1q_f32(acc.add(12)), w3, xv));
}

#[target_feature(enable = "neon")]
unsafe fn i8x16_mac_i32(acc: *mut i32, w: int8x16_t, x: i32) {
    let xv = vdupq_n_s32(x);
    let lo16 = vmovl_s8(vget_low_s8(w));
    let hi16 = vmovl_s8(vget_high_s8(w));
    let w0 = vmovl_s16(vget_low_s16(lo16));
    let w1 = vmovl_s16(vget_high_s16(lo16));
    let w2 = vmovl_s16(vget_low_s16(hi16));
    let w3 = vmovl_s16(vget_high_s16(hi16));
    vst1q_s32(acc, vmlaq_s32(vld1q_s32(acc), w0, xv));
    vst1q_s32(acc.add(4), vmlaq_s32(vld1q_s32(acc.add(4)), w1, xv));
    vst1q_s32(acc.add(8), vmlaq_s32(vld1q_s32(acc.add(8)), w2, xv));
    vst1q_s32(acc.add(12), vmlaq_s32(vld1q_s32(acc.add(12)), w3, xv));
}

#[target_feature(enable = "neon")]
unsafe fn ternary_f32_quad_16(row: *const u8, acc: *mut f32, x0: f32, x1: f32, x2: f32, x3: f32) {
    let bytes = vld1q_u8(row);
    let lut = tern_lut();
    i8x16_fmadd_f32(acc, unpack_ternary_16(bytes, 0, lut), x0);
    i8x16_fmadd_f32(acc, unpack_ternary_16(bytes, 1, lut), x1);
    i8x16_fmadd_f32(acc, unpack_ternary_16(bytes, 2, lut), x2);
    i8x16_fmadd_f32(acc, unpack_ternary_16(bytes, 3, lut), x3);
}

#[target_feature(enable = "neon")]
unsafe fn ternary_i8_quad_16(row: *const u8, acc: *mut i32, x0: i32, x1: i32, x2: i32, x3: i32) {
    let bytes = vld1q_u8(row);
    let lut = tern_lut();
    i8x16_mac_i32(acc, unpack_ternary_16(bytes, 0, lut), x0);
    i8x16_mac_i32(acc, unpack_ternary_16(bytes, 1, lut), x1);
    i8x16_mac_i32(acc, unpack_ternary_16(bytes, 2, lut), x2);
    i8x16_mac_i32(acc, unpack_ternary_16(bytes, 3, lut), x3);
}

#[target_feature(enable = "neon")]
unsafe fn q4_f32_pair_16(row: *const u8, acc: *mut f32, x0: f32, x1: f32) {
    let bytes = vld1q_u8(row);
    let lut = q4_lut();
    i8x16_fmadd_f32(acc, unpack_q4_lo_16(bytes, lut), x0);
    i8x16_fmadd_f32(acc, unpack_q4_hi_16(bytes, lut), x1);
}

#[target_feature(enable = "neon")]
unsafe fn q4_i8_pair_16(row: *const u8, acc: *mut i32, x0: i32, x1: i32) {
    let bytes = vld1q_u8(row);
    let lut = q4_lut();
    i8x16_mac_i32(acc, unpack_q4_lo_16(bytes, lut), x0);
    i8x16_mac_i32(acc, unpack_q4_hi_16(bytes, lut), x1);
}

mod gemm;

pub(crate) use gemm::{q4_f32_gemm, q4_i8_gemm, ternary_f32_gemm, ternary_i8_gemm};
