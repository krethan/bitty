//! AVX2 INT8 kernels using `vpmaddubsw` + `vpmaddwd`.
//!
//! See [`super::int8`] for the unsigned-shift math and the proof that
//! adjacent pair sums cannot saturate `i16`.

#![allow(clippy::too_many_arguments)]
#![cfg(target_arch = "x86_64")]

use super::int8::{write_q4_i8_scales, write_ternary_i8_scales, Q4_ZP, TERNARY_ZP};
use super::{avx2_enabled, q4_from_nibble, tern_from_2bit, ternary_scale_mode, ScaleMode};
use crate::scheme::QuantizedTensor;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const STRIP_W: usize = 2048;

const NR: usize = 32;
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
    if !avx2_enabled() {
        return false;
    }
    unsafe {
        ternary_i8_cols_avx2(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx2_enabled() {
        return false;
    }
    unsafe {
        q4_i8_cols_avx2(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx2_enabled() {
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
    if !avx2_enabled() {
        return false;
    }
    unsafe {
        gemm_rows(xq, act_scales, weight, out, m, k, n, true);
    }
    true
}

/// Stream `width32` (multiple of 32, <= STRIP_W) ternary×i8 columns over `[t0, t1)`
/// using `Q_BLK = 8` sequential weight streams and 4 YMM accumulators in pre-transpose lane order.
#[target_feature(enable = "avx2")]
unsafe fn ternary_i8_strip_avx2(
    xq: &[i8],
    data: &[u8],
    acc_buf: &mut [i32],
    col_start: usize,
    width32: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    let mut t = t0;
    let mut has_leading = false;
    while t < t1 && !t.is_multiple_of(4) {
        if !has_leading {
            acc_buf[..width32].fill(0);
            has_leading = true;
        }
        let q = t / 4;
        let pos = t % 4;
        let a = xq[t] as i32;
        let base = q * n + col_start;
        for jj in 0..width32 {
            let byte = data[base + jj];
            acc_buf[jj] += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
        }
        t += 1;
    }

    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ));
    let mask3 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);

    let mut raw = MaybeUninit::<[i32; STRIP_W]>::uninit();
    let raw_ptr = raw.as_mut_ptr() as *mut i32;
    let data_ptr = data.as_ptr();
    let xq_ptr = xq.as_ptr();

    let mut q = t / 4;
    let q_end = t1 / 4;
    let mut vnni_sum = 0i32;
    let mut first_block = true;

    while q < q_end {
        let q_blk = (q_end - q).min(8);
        let mut avs = [_mm256_setzero_si256(); 8];
        let mut rptrs = [data_ptr; 8];
        for bi in 0..q_blk {
            let tc = (q + bi) * 4;
            let a0 = *xq_ptr.add(tc);
            let a1 = *xq_ptr.add(tc + 1);
            let a2 = *xq_ptr.add(tc + 2);
            let a3 = *xq_ptr.add(tc + 3);
            vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
            avs[bi] =
                _mm256_set1_epi32(i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]));
            rptrs[bi] = data_ptr.add((q + bi) * n + col_start);
        }

        let mut jj = 0usize;
        while jj < width32 {
            let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                (
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                )
            } else {
                let ap = raw_ptr.add(jj);
                (
                    _mm256_loadu_si256(ap as *const __m256i),
                    _mm256_loadu_si256(ap.add(8) as *const __m256i),
                    _mm256_loadu_si256(ap.add(16) as *const __m256i),
                    _mm256_loadu_si256(ap.add(24) as *const __m256i),
                )
            };
            for bi in 0..q_blk {
                let b = _mm256_loadu_si256(rptrs[bi].add(jj) as *const __m256i);
                let av = avs[bi];
                let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
                let w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 2), mask3));
                let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 4), mask3));
                let w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 6), mask3));
                let s0 = _mm256_unpacklo_epi8(w0, w1);
                let s1 = _mm256_unpackhi_epi8(w0, w1);
                let s2 = _mm256_unpacklo_epi8(w2, w3);
                let s3 = _mm256_unpackhi_epi8(w2, w3);
                let u0 = _mm256_unpacklo_epi16(s0, s2);
                let u1 = _mm256_unpackhi_epi16(s0, s2);
                let u2 = _mm256_unpacklo_epi16(s1, s3);
                let u3 = _mm256_unpackhi_epi16(s1, s3);
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u0, av), ones16),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u1, av), ones16),
                );
                acc2 = _mm256_add_epi32(
                    acc2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u2, av), ones16),
                );
                acc3 = _mm256_add_epi32(
                    acc3,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u3, av), ones16),
                );
            }
            let ap = raw_ptr.add(jj);
            _mm256_storeu_si256(ap as *mut __m256i, acc0);
            _mm256_storeu_si256(ap.add(8) as *mut __m256i, acc1);
            _mm256_storeu_si256(ap.add(16) as *mut __m256i, acc2);
            _mm256_storeu_si256(ap.add(24) as *mut __m256i, acc3);
            jj += 32;
        }
        first_block = false;
        q += q_blk;
    }

    let corr = _mm256_set1_epi32(TERNARY_ZP * vnni_sum);
    let dst_base = acc_buf.as_mut_ptr();
    if first_block {
        if !has_leading {
            acc_buf[..width32].fill(0);
        }
    } else {
        let mut jj = 0usize;
        while jj < width32 {
            let ap = raw_ptr.add(jj);
            let acc0 = _mm256_loadu_si256(ap as *const __m256i);
            let acc1 = _mm256_loadu_si256(ap.add(8) as *const __m256i);
            let acc2 = _mm256_loadu_si256(ap.add(16) as *const __m256i);
            let acc3 = _mm256_loadu_si256(ap.add(24) as *const __m256i);
            let mut o0 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc0, acc1, 0x20), corr);
            let mut o1 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc2, acc3, 0x20), corr);
            let mut o2 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc0, acc1, 0x31), corr);
            let mut o3 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc2, acc3, 0x31), corr);
            let dst = dst_base.add(jj);
            if has_leading {
                o0 = _mm256_add_epi32(o0, _mm256_loadu_si256(dst as *const __m256i));
                o1 = _mm256_add_epi32(o1, _mm256_loadu_si256(dst.add(8) as *const __m256i));
                o2 = _mm256_add_epi32(o2, _mm256_loadu_si256(dst.add(16) as *const __m256i));
                o3 = _mm256_add_epi32(o3, _mm256_loadu_si256(dst.add(24) as *const __m256i));
            }
            _mm256_storeu_si256(dst as *mut __m256i, o0);
            _mm256_storeu_si256(dst.add(8) as *mut __m256i, o1);
            _mm256_storeu_si256(dst.add(16) as *mut __m256i, o2);
            _mm256_storeu_si256(dst.add(24) as *mut __m256i, o3);
            jj += 32;
        }
    }

    t = q * 4;
    while t < t1 {
        let q_idx = t / 4;
        let pos = t % 4;
        let a = xq[t] as i32;
        let base = q_idx * n + col_start;
        for jj in 0..width32 {
            let byte = data[base + jj];
            acc_buf[jj] += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
        }
        t += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn q4_i8_strip_avx2(
    xq: &[i8],
    data: &[u8],
    acc_buf: &mut [i32],
    col_start: usize,
    width32: usize,
    n: usize,
    t0: usize,
    t1: usize,
) {
    let mut t = t0;
    let mut has_leading = false;
    if t < t1 && !t.is_multiple_of(2) {
        acc_buf[..width32].fill(0);
        has_leading = true;
        let a = xq[t] as i32;
        let base = (t / 2) * n + col_start;
        for jj in 0..width32 {
            acc_buf[jj] += q4_from_nibble((data[base + jj] >> 4) & 0x0F) * a;
        }
        t += 1;
    }
    if t + 2 <= t1 && !t.is_multiple_of(4) {
        if !has_leading {
            acc_buf[..width32].fill(0);
            has_leading = true;
        }
        let a0 = xq[t] as i32;
        let a1 = xq[t + 1] as i32;
        let base = (t / 2) * n + col_start;
        for jj in 0..width32 {
            let byte = data[base + jj];
            acc_buf[jj] +=
                q4_from_nibble(byte & 0x0F) * a0 + q4_from_nibble((byte >> 4) & 0x0F) * a1;
        }
        t += 2;
    }

    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1,
    ));
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    let mut raw = MaybeUninit::<[i32; STRIP_W]>::uninit();
    let raw_ptr = raw.as_mut_ptr() as *mut i32;
    let data_ptr = data.as_ptr();
    let xq_ptr = xq.as_ptr();

    let mut vnni_sum = 0i32;
    let mut first_block = true;

    while t + 4 <= t1 {
        let q_blk = ((t1 - t) / 4).min(4);
        let mut avs = [_mm256_setzero_si256(); 4];
        let mut r0ptrs = [data_ptr; 4];
        for bi in 0..q_blk {
            let tc = t + bi * 4;
            let a0 = *xq_ptr.add(tc);
            let a1 = *xq_ptr.add(tc + 1);
            let a2 = *xq_ptr.add(tc + 2);
            let a3 = *xq_ptr.add(tc + 3);
            vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
            avs[bi] =
                _mm256_set1_epi32(i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]));
            r0ptrs[bi] = data_ptr.add((tc / 2) * n + col_start);
        }

        let mut jj = 0usize;
        while jj < width32 {
            let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                (
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                )
            } else {
                let ap = raw_ptr.add(jj);
                (
                    _mm256_loadu_si256(ap as *const __m256i),
                    _mm256_loadu_si256(ap.add(8) as *const __m256i),
                    _mm256_loadu_si256(ap.add(16) as *const __m256i),
                    _mm256_loadu_si256(ap.add(24) as *const __m256i),
                )
            };
            for bi in 0..q_blk {
                let r0p = r0ptrs[bi].add(jj);
                let b0 = _mm256_loadu_si256(r0p as *const __m256i);
                let b1 = _mm256_loadu_si256(r0p.add(n) as *const __m256i);
                let av = avs[bi];
                let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b0, mask_lo));
                let w1 =
                    _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask_lo));
                let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b1, mask_lo));
                let w3 =
                    _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask_lo));
                let s0 = _mm256_unpacklo_epi8(w0, w1);
                let s1 = _mm256_unpackhi_epi8(w0, w1);
                let s2 = _mm256_unpacklo_epi8(w2, w3);
                let s3 = _mm256_unpackhi_epi8(w2, w3);
                let u0 = _mm256_unpacklo_epi16(s0, s2);
                let u1 = _mm256_unpackhi_epi16(s0, s2);
                let u2 = _mm256_unpacklo_epi16(s1, s3);
                let u3 = _mm256_unpackhi_epi16(s1, s3);
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u0, av), ones16),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u1, av), ones16),
                );
                acc2 = _mm256_add_epi32(
                    acc2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u2, av), ones16),
                );
                acc3 = _mm256_add_epi32(
                    acc3,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u3, av), ones16),
                );
            }
            let ap = raw_ptr.add(jj);
            _mm256_storeu_si256(ap as *mut __m256i, acc0);
            _mm256_storeu_si256(ap.add(8) as *mut __m256i, acc1);
            _mm256_storeu_si256(ap.add(16) as *mut __m256i, acc2);
            _mm256_storeu_si256(ap.add(24) as *mut __m256i, acc3);
            jj += 32;
        }
        first_block = false;
        t += q_blk * 4;
    }

    let corr = _mm256_set1_epi32(Q4_ZP * vnni_sum);
    let dst_base = acc_buf.as_mut_ptr();
    if first_block {
        if !has_leading {
            acc_buf[..width32].fill(0);
        }
    } else {
        let mut jj = 0usize;
        while jj < width32 {
            let ap = raw_ptr.add(jj);
            let acc0 = _mm256_loadu_si256(ap as *const __m256i);
            let acc1 = _mm256_loadu_si256(ap.add(8) as *const __m256i);
            let acc2 = _mm256_loadu_si256(ap.add(16) as *const __m256i);
            let acc3 = _mm256_loadu_si256(ap.add(24) as *const __m256i);
            let mut o0 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc0, acc1, 0x20), corr);
            let mut o1 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc2, acc3, 0x20), corr);
            let mut o2 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc0, acc1, 0x31), corr);
            let mut o3 = _mm256_sub_epi32(_mm256_permute2x128_si256(acc2, acc3, 0x31), corr);
            let dst = dst_base.add(jj);
            if has_leading {
                o0 = _mm256_add_epi32(o0, _mm256_loadu_si256(dst as *const __m256i));
                o1 = _mm256_add_epi32(o1, _mm256_loadu_si256(dst.add(8) as *const __m256i));
                o2 = _mm256_add_epi32(o2, _mm256_loadu_si256(dst.add(16) as *const __m256i));
                o3 = _mm256_add_epi32(o3, _mm256_loadu_si256(dst.add(24) as *const __m256i));
            }
            _mm256_storeu_si256(dst as *mut __m256i, o0);
            _mm256_storeu_si256(dst.add(8) as *mut __m256i, o1);
            _mm256_storeu_si256(dst.add(16) as *mut __m256i, o2);
            _mm256_storeu_si256(dst.add(24) as *mut __m256i, o3);
            jj += 32;
        }
    }

    while t + 2 <= t1 {
        let a0 = xq[t] as i32;
        let a1 = xq[t + 1] as i32;
        let base = (t / 2) * n + col_start;
        for jj in 0..width32 {
            let byte = data[base + jj];
            acc_buf[jj] +=
                q4_from_nibble(byte & 0x0F) * a0 + q4_from_nibble((byte >> 4) & 0x0F) * a1;
        }
        t += 2;
    }
    if t < t1 {
        let a = xq[t] as i32;
        let base = (t / 2) * n + col_start;
        let hi = !t.is_multiple_of(2);
        for jj in 0..width32 {
            let byte = data[base + jj];
            let nib = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
            acc_buf[jj] += q4_from_nibble(nib) * a;
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn ternary_i8_cols_avx2(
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
    let strip_acc = std::slice::from_raw_parts_mut(strip_uninit.as_mut_ptr() as *mut i32, STRIP_W);
    let mut tail_acc = [0i32; 32];

    match mode {
        ScaleMode::Grouped | ScaleMode::GroupedShared => {
            let gs = weight.config.group_size;
            let shared = matches!(mode, ScaleMode::GroupedShared);
            let mut jj = 0usize;
            while jj + 32 <= width {
                let w32 = ((width - jj) & !31).min(STRIP_W);
                let col = j_start + jj;
                let out_tile = &mut out_chunk[jj..jj + w32];
                let mut t = 0usize;
                let mut first = true;
                while t < k {
                    let g = t / gs;
                    let t_end = ((g + 1) * gs).min(k);
                    ternary_i8_strip_avx2(
                        xq,
                        &weight.data,
                        &mut strip_acc[..w32],
                        col,
                        w32,
                        n,
                        t,
                        t_end,
                    );
                    write_ternary_i8_scales(
                        &strip_acc[..w32],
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
                jj += w32;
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
            while jj + 32 <= width {
                let w32 = ((width - jj) & !31).min(STRIP_W);
                let col = j_start + jj;
                ternary_i8_strip_avx2(xq, &weight.data, &mut strip_acc[..w32], col, w32, n, 0, k);
                write_ternary_i8_scales(
                    &strip_acc[..w32],
                    &mut out_chunk[jj..jj + w32],
                    weight,
                    col,
                    n,
                    k,
                    act_scale,
                    None,
                    false,
                );
                jj += w32;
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

#[target_feature(enable = "avx2")]
unsafe fn q4_i8_cols_avx2(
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
    let strip_acc = std::slice::from_raw_parts_mut(strip_uninit.as_mut_ptr() as *mut i32, STRIP_W);
    let mut tail_acc = [0i32; 32];

    let mut jj = 0usize;
    while jj + 32 <= width {
        let w32 = ((width - jj) & !31).min(STRIP_W);
        let col = j_start + jj;
        let out_tile = &mut out_chunk[jj..jj + w32];
        for g in 0..num_groups {
            let t0 = if gs > 0 { g * gs } else { 0 };
            let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
            q4_i8_strip_avx2(xq, &weight.data, &mut strip_acc[..w32], col, w32, n, t0, t1);
            write_q4_i8_scales(
                &strip_acc[..w32],
                out_tile,
                weight,
                col,
                num_groups,
                g,
                act_scale,
                g > 0,
            );
        }
        jj += w32;
    }
    if jj < width {
        let rem = width - jj;
        let col = j_start + jj;
        let out_tile = &mut out_chunk[jj..width];
        for g in 0..num_groups {
            let t0 = if gs > 0 { g * gs } else { 0 };
            let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
            super::int8::q4_i8_dot_scalar(xq, &weight.data, &mut tail_acc[..rem], col, n, t0, t1);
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

unsafe fn out_at(addr: usize, idx: usize) -> *mut f32 {
    (addr as *mut f32).add(idx)
}

#[target_feature(enable = "avx2")]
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
                if q4 {
                    q4_i8_cols_avx2(
                        &xq[(r0 + r) * k..(r0 + r) * k + k],
                        act_scales[r0 + r],
                        weight,
                        row_out,
                        j0,
                        j1,
                        k,
                        n,
                    );
                } else {
                    ternary_i8_cols_avx2(
                        &xq[(r0 + r) * k..(r0 + r) * k + k],
                        act_scales[r0 + r],
                        weight,
                        row_out,
                        j0,
                        j1,
                        k,
                        n,
                    );
                }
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
