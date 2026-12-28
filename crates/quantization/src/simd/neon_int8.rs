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
use std::mem::MaybeUninit;

const STRIP_W: usize = 2048;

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

macro_rules! neon_dot4_step {
    (dotprod, $acc:expr, $w:expr, $a:expr) => {
        vdotq_s32($acc, $w, $a)
    };
    (baseline, $acc:expr, $w:expr, $a:expr) => {
        dot4_baseline($acc, $w, $a)
    };
}

macro_rules! define_neon_int8_impl {
    ($kind:ident, $feat:literal, $tern_cols:ident, $q4_cols:ident, $tern_strip:ident, $q4_strip:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn $tern_strip(
            xq: &[i8],
            data: &[u8],
            acc_buf: &mut [i32],
            col_start: usize,
            width16: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            let mut t = t0;
            let mut has_leading = false;
            while t < t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_buf[..width16].fill(0);
                    has_leading = true;
                }
                let q = t / 4;
                let pos = t % 4;
                let a = xq[t] as i32;
                let base = q * n + col_start;
                for jj in 0..width16 {
                    let byte = data[base + jj];
                    acc_buf[jj] += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
                }
                t += 1;
            }

            let lut = tern_lut();
            let mask3 = vdupq_n_u8(0x03);
            let mut raw = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let raw_ptr = raw.as_mut_ptr() as *mut i32;
            let data_ptr = data.as_ptr();
            let xq_ptr = xq.as_ptr();

            let mut q = t / 4;
            let q_end = t1 / 4;
            let mut first_block = true;

            while q < q_end {
                let q_blk = (q_end - q).min(8);
                let mut avs = [vdupq_n_s8(0); 8];
                let mut rptrs = [data_ptr; 8];
                for bi in 0..q_blk {
                    let tc = (q + bi) * 4;
                    avs[bi] = broadcast_i8x4(
                        *xq_ptr.add(tc),
                        *xq_ptr.add(tc + 1),
                        *xq_ptr.add(tc + 2),
                        *xq_ptr.add(tc + 3),
                    );
                    rptrs[bi] = data_ptr.add((q + bi) * n + col_start);
                }

                let mut jj = 0usize;
                while jj < width16 {
                    let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                        (
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                        )
                    } else {
                        let ap = raw_ptr.add(jj);
                        (
                            vld1q_s32(ap),
                            vld1q_s32(ap.add(4)),
                            vld1q_s32(ap.add(8)),
                            vld1q_s32(ap.add(12)),
                        )
                    };
                    for bi in 0..q_blk {
                        let b = vld1q_u8(rptrs[bi].add(jj));
                        let av = avs[bi];
                        let w0 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, vandq_u8(b, mask3)));
                        let w1 = vreinterpretq_s8_u8(vqtbl1q_u8(
                            lut,
                            vandq_u8(vshrq_n_u8::<2>(b), mask3),
                        ));
                        let w2 = vreinterpretq_s8_u8(vqtbl1q_u8(
                            lut,
                            vandq_u8(vshrq_n_u8::<4>(b), mask3),
                        ));
                        let w3 = vreinterpretq_s8_u8(vqtbl1q_u8(
                            lut,
                            vandq_u8(vshrq_n_u8::<6>(b), mask3),
                        ));
                        let z01_lo = vzip1q_s8(w0, w1);
                        let z01_hi = vzip2q_s8(w0, w1);
                        let z23_lo = vzip1q_s8(w2, w3);
                        let z23_hi = vzip2q_s8(w2, w3);
                        let u0 = vreinterpretq_s8_s16(vzip1q_s16(
                            vreinterpretq_s16_s8(z01_lo),
                            vreinterpretq_s16_s8(z23_lo),
                        ));
                        let u1 = vreinterpretq_s8_s16(vzip2q_s16(
                            vreinterpretq_s16_s8(z01_lo),
                            vreinterpretq_s16_s8(z23_lo),
                        ));
                        let u2 = vreinterpretq_s8_s16(vzip1q_s16(
                            vreinterpretq_s16_s8(z01_hi),
                            vreinterpretq_s16_s8(z23_hi),
                        ));
                        let u3 = vreinterpretq_s8_s16(vzip2q_s16(
                            vreinterpretq_s16_s8(z01_hi),
                            vreinterpretq_s16_s8(z23_hi),
                        ));
                        acc0 = neon_dot4_step!($kind, acc0, u0, av);
                        acc1 = neon_dot4_step!($kind, acc1, u1, av);
                        acc2 = neon_dot4_step!($kind, acc2, u2, av);
                        acc3 = neon_dot4_step!($kind, acc3, u3, av);
                    }
                    let ap = raw_ptr.add(jj);
                    vst1q_s32(ap, acc0);
                    vst1q_s32(ap.add(4), acc1);
                    vst1q_s32(ap.add(8), acc2);
                    vst1q_s32(ap.add(12), acc3);
                    jj += 16;
                }
                first_block = false;
                q += q_blk;
            }

            let dst_base = acc_buf.as_mut_ptr();
            if first_block {
                if !has_leading {
                    acc_buf[..width16].fill(0);
                }
            } else {
                let mut jj = 0usize;
                while jj < width16 {
                    let ap = raw_ptr.add(jj);
                    let dst = dst_base.add(jj);
                    let mut o0 = vld1q_s32(ap);
                    let mut o1 = vld1q_s32(ap.add(4));
                    let mut o2 = vld1q_s32(ap.add(8));
                    let mut o3 = vld1q_s32(ap.add(12));
                    if has_leading {
                        o0 = vaddq_s32(o0, vld1q_s32(dst));
                        o1 = vaddq_s32(o1, vld1q_s32(dst.add(4)));
                        o2 = vaddq_s32(o2, vld1q_s32(dst.add(8)));
                        o3 = vaddq_s32(o3, vld1q_s32(dst.add(12)));
                    }
                    vst1q_s32(dst, o0);
                    vst1q_s32(dst.add(4), o1);
                    vst1q_s32(dst.add(8), o2);
                    vst1q_s32(dst.add(12), o3);
                    jj += 16;
                }
            }

            t = q * 4;
            while t < t1 {
                let q_idx = t / 4;
                let pos = t % 4;
                let a = xq[t] as i32;
                let base = q_idx * n + col_start;
                for jj in 0..width16 {
                    let byte = data[base + jj];
                    acc_buf[jj] += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
                }
                t += 1;
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $q4_strip(
            xq: &[i8],
            data: &[u8],
            acc_buf: &mut [i32],
            col_start: usize,
            width16: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            let mut t = t0;
            let mut has_leading = false;
            while t < t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_buf[..width16].fill(0);
                    has_leading = true;
                }
                let pair = t / 2;
                let hi = !t.is_multiple_of(2);
                let a = xq[t] as i32;
                let base = pair * n + col_start;
                for jj in 0..width16 {
                    let byte = data[base + jj];
                    let nib = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
                    acc_buf[jj] += q4_from_nibble(nib) * a;
                }
                t += 1;
            }

            let lut = q4_lut();
            let mask_lo = vdupq_n_u8(0x0F);
            let mut raw = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let raw_ptr = raw.as_mut_ptr() as *mut i32;
            let data_ptr = data.as_ptr();
            let xq_ptr = xq.as_ptr();

            let mut first_block = true;
            while t + 4 <= t1 {
                let q_blk = ((t1 - t) / 4).min(4);
                let mut avs = [vdupq_n_s8(0); 4];
                let mut r0ptrs = [data_ptr; 4];
                for bi in 0..q_blk {
                    let tc = t + bi * 4;
                    avs[bi] = broadcast_i8x4(
                        *xq_ptr.add(tc),
                        *xq_ptr.add(tc + 1),
                        *xq_ptr.add(tc + 2),
                        *xq_ptr.add(tc + 3),
                    );
                    r0ptrs[bi] = data_ptr.add((tc / 2) * n + col_start);
                }

                let mut jj = 0usize;
                while jj < width16 {
                    let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                        (
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                            vdupq_n_s32(0),
                        )
                    } else {
                        let ap = raw_ptr.add(jj);
                        (
                            vld1q_s32(ap),
                            vld1q_s32(ap.add(4)),
                            vld1q_s32(ap.add(8)),
                            vld1q_s32(ap.add(12)),
                        )
                    };
                    for bi in 0..q_blk {
                        let r0p = r0ptrs[bi].add(jj);
                        let b0 = vld1q_u8(r0p);
                        let b1 = vld1q_u8(r0p.add(n));
                        let av = avs[bi];
                        let w0 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, vandq_u8(b0, mask_lo)));
                        let w1 = vreinterpretq_s8_u8(vqtbl1q_u8(
                            lut,
                            vandq_u8(vshrq_n_u8::<4>(b0), mask_lo),
                        ));
                        let w2 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, vandq_u8(b1, mask_lo)));
                        let w3 = vreinterpretq_s8_u8(vqtbl1q_u8(
                            lut,
                            vandq_u8(vshrq_n_u8::<4>(b1), mask_lo),
                        ));
                        let z01_lo = vzip1q_s8(w0, w1);
                        let z01_hi = vzip2q_s8(w0, w1);
                        let z23_lo = vzip1q_s8(w2, w3);
                        let z23_hi = vzip2q_s8(w2, w3);
                        let u0 = vreinterpretq_s8_s16(vzip1q_s16(
                            vreinterpretq_s16_s8(z01_lo),
                            vreinterpretq_s16_s8(z23_lo),
                        ));
                        let u1 = vreinterpretq_s8_s16(vzip2q_s16(
                            vreinterpretq_s16_s8(z01_lo),
                            vreinterpretq_s16_s8(z23_lo),
                        ));
                        let u2 = vreinterpretq_s8_s16(vzip1q_s16(
                            vreinterpretq_s16_s8(z01_hi),
                            vreinterpretq_s16_s8(z23_hi),
                        ));
                        let u3 = vreinterpretq_s8_s16(vzip2q_s16(
                            vreinterpretq_s16_s8(z01_hi),
                            vreinterpretq_s16_s8(z23_hi),
                        ));
                        acc0 = neon_dot4_step!($kind, acc0, u0, av);
                        acc1 = neon_dot4_step!($kind, acc1, u1, av);
                        acc2 = neon_dot4_step!($kind, acc2, u2, av);
                        acc3 = neon_dot4_step!($kind, acc3, u3, av);
                    }
                    let ap = raw_ptr.add(jj);
                    vst1q_s32(ap, acc0);
                    vst1q_s32(ap.add(4), acc1);
                    vst1q_s32(ap.add(8), acc2);
                    vst1q_s32(ap.add(12), acc3);
                    jj += 16;
                }
                first_block = false;
                t += q_blk * 4;
            }

            let dst_base = acc_buf.as_mut_ptr();
            if first_block {
                if !has_leading {
                    acc_buf[..width16].fill(0);
                }
            } else {
                let mut jj = 0usize;
                while jj < width16 {
                    let ap = raw_ptr.add(jj);
                    let dst = dst_base.add(jj);
                    let mut o0 = vld1q_s32(ap);
                    let mut o1 = vld1q_s32(ap.add(4));
                    let mut o2 = vld1q_s32(ap.add(8));
                    let mut o3 = vld1q_s32(ap.add(12));
                    if has_leading {
                        o0 = vaddq_s32(o0, vld1q_s32(dst));
                        o1 = vaddq_s32(o1, vld1q_s32(dst.add(4)));
                        o2 = vaddq_s32(o2, vld1q_s32(dst.add(8)));
                        o3 = vaddq_s32(o3, vld1q_s32(dst.add(12)));
                    }
                    vst1q_s32(dst, o0);
                    vst1q_s32(dst.add(4), o1);
                    vst1q_s32(dst.add(8), o2);
                    vst1q_s32(dst.add(12), o3);
                    jj += 16;
                }
            }

            while t < t1 {
                let pair = t / 2;
                let hi = !t.is_multiple_of(2);
                let a = xq[t] as i32;
                let base = pair * n + col_start;
                for jj in 0..width16 {
                    let byte = data[base + jj];
                    let nib = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
                    acc_buf[jj] += q4_from_nibble(nib) * a;
                }
                t += 1;
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $tern_cols(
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
            let mode = ternary_scale_mode(weight, n, k);
            let mut strip_uninit = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let strip_acc =
                std::slice::from_raw_parts_mut(strip_uninit.as_mut_ptr() as *mut i32, STRIP_W);
            let mut tail_acc = [0i32; 16];

            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let shared = matches!(mode, ScaleMode::GroupedShared);
                    let mut jj = 0usize;
                    while jj + 16 <= width {
                        let w16 = ((width - jj) & !15).min(STRIP_W);
                        let col = j_start + jj;
                        let out_tile = &mut out_chunk[jj..jj + w16];
                        let mut t = 0usize;
                        let mut first = true;
                        while t < k {
                            let g = t / gs;
                            let t_end = ((g + 1) * gs).min(k);
                            $tern_strip(
                                xq,
                                &weight.data,
                                &mut strip_acc[..w16],
                                col,
                                w16,
                                n,
                                t,
                                t_end,
                            );
                            write_ternary_i8_scales(
                                &strip_acc[..w16],
                                out_tile,
                                weight,
                                col,
                                n,
                                k,
                                act_scale,
                                Some(g),
                                !first,
                            );
                            first = false;
                            t = t_end;
                        }
                        if !shared {
                            for v in out_tile.iter_mut() {
                                *v *= act_scale;
                            }
                        }
                        jj += w16;
                    }
                    if jj < width {
                        let rem = width - jj;
                        let col = j_start + jj;
                        let out_tile = &mut out_chunk[jj..width];
                        let mut t = 0usize;
                        let mut first = true;
                        while t < k {
                            let g = t / gs;
                            let t_end = ((g + 1) * gs).min(k);
                            super::int8::ternary_i8_dot_scalar(
                                xq,
                                &weight.data,
                                &mut tail_acc[..rem],
                                col,
                                n,
                                t,
                                t_end,
                            );
                            write_ternary_i8_scales(
                                &tail_acc[..rem],
                                out_tile,
                                weight,
                                col,
                                n,
                                k,
                                act_scale,
                                Some(g),
                                !first,
                            );
                            first = false;
                            t = t_end;
                        }
                        if !shared {
                            for v in out_tile.iter_mut() {
                                *v *= act_scale;
                            }
                        }
                    }
                }
                _ => {
                    let mut jj = 0usize;
                    while jj + 16 <= width {
                        let w16 = ((width - jj) & !15).min(STRIP_W);
                        let col = j_start + jj;
                        $tern_strip(xq, &weight.data, &mut strip_acc[..w16], col, w16, n, 0, k);
                        write_ternary_i8_scales(
                            &strip_acc[..w16],
                            &mut out_chunk[jj..jj + w16],
                            weight,
                            col,
                            n,
                            k,
                            act_scale,
                            None,
                            false,
                        );
                        jj += w16;
                    }
                    if jj < width {
                        let rem = width - jj;
                        let col = j_start + jj;
                        super::int8::ternary_i8_dot_scalar(
                            xq,
                            &weight.data,
                            &mut tail_acc[..rem],
                            col,
                            n,
                            0,
                            k,
                        );
                        write_ternary_i8_scales(
                            &tail_acc[..rem],
                            &mut out_chunk[jj..width],
                            weight,
                            col,
                            n,
                            k,
                            act_scale,
                            None,
                            false,
                        );
                    }
                }
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $q4_cols(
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
            let mut strip_uninit = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let strip_acc =
                std::slice::from_raw_parts_mut(strip_uninit.as_mut_ptr() as *mut i32, STRIP_W);
            let mut tail_acc = [0i32; 16];

            let mut jj = 0usize;
            while jj + 16 <= width {
                let w16 = ((width - jj) & !15).min(STRIP_W);
                let col = j_start + jj;
                let out_tile = &mut out_chunk[jj..jj + w16];
                for g in 0..num_groups {
                    let t0 = if gs > 0 { g * gs } else { 0 };
                    let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
                    $q4_strip(xq, &weight.data, &mut strip_acc[..w16], col, w16, n, t0, t1);
                    write_q4_i8_scales(
                        &strip_acc[..w16],
                        out_tile,
                        weight,
                        col,
                        num_groups,
                        g,
                        act_scale,
                        g > 0,
                    );
                }
                jj += w16;
            }
            if jj < width {
                let rem = width - jj;
                let col = j_start + jj;
                let out_tile = &mut out_chunk[jj..width];
                for g in 0..num_groups {
                    let t0 = if gs > 0 { g * gs } else { 0 };
                    let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
                    super::int8::q4_i8_dot_scalar(
                        xq,
                        &weight.data,
                        &mut tail_acc[..rem],
                        col,
                        n,
                        t0,
                        t1,
                    );
                    write_q4_i8_scales(
                        &tail_acc[..rem],
                        out_tile,
                        weight,
                        col,
                        num_groups,
                        g,
                        act_scale,
                        g > 0,
                    );
                }
            }
        }
    };
}

define_neon_int8_impl!(
    baseline,
    "neon",
    ternary_i8_cols_neon,
    q4_i8_cols_neon,
    ternary_i8_strip_neon,
    q4_i8_strip_neon
);
define_neon_int8_impl!(
    dotprod,
    "neon,dotprod",
    ternary_i8_cols_dotprod,
    q4_i8_cols_dotprod,
    ternary_i8_strip_dotprod,
    q4_i8_strip_dotprod
);

#[target_feature(enable = "neon")]
unsafe fn tern_lut() -> uint8x16_t {
    // Signed {-1, +1, 0, 0} as u8 bits: 00→-1 (0xFF), 01→+1, 10→0, 11→0.
    let tbl: [u8; 16] = [0xFF, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    vld1q_u8(tbl.as_ptr())
}

#[target_feature(enable = "neon")]
unsafe fn q4_lut() -> uint8x16_t {
    let tbl: [u8; 16] = [
        0, 1, 2, 3, 4, 5, 6, 7, 0, 0xFF, 0xFE, 0xFD, 0xFC, 0xFB, 0xFA, 0xF9,
    ];
    vld1q_u8(tbl.as_ptr())
}

#[target_feature(enable = "neon")]
unsafe fn broadcast_i8x4(a0: i8, a1: i8, a2: i8, a3: i8) -> int8x16_t {
    let packed = i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]);
    vreinterpretq_s8_s32(vdupq_n_s32(packed))
}

#[target_feature(enable = "neon")]
unsafe fn dot4_baseline(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    let prod = vmull_s8(vget_low_s8(w), vget_low_s8(a));
    let prod_hi = vmull_high_s8(w, a);
    let p0 = vpaddlq_s16(prod);
    let p1 = vpaddlq_s16(prod_hi);
    let s0 = vpadd_s32(vget_low_s32(p0), vget_high_s32(p0));
    let s1 = vpadd_s32(vget_low_s32(p1), vget_high_s32(p1));
    vaddq_s32(acc, vcombine_s32(s0, s1))
}
