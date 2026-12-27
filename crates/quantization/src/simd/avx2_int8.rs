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
            if !matches!(ternary_scale_mode(weight, n, k), ScaleMode::GroupedShared) {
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

#[target_feature(enable = "avx2")]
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
        let q = t / 4;
        let pos = t % 4;
        let a = xq[t] as i32;
        for (jj, slot) in acc.iter_mut().enumerate() {
            let byte = data[q * n + j_start + jj];
            *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
        }
        t += 1;
    }
    let mut vnni_sum = 0i32;
    while t + 4 <= t1 {
        let a0 = xq[t];
        let a1 = xq[t + 1];
        let a2 = xq[t + 2];
        let a3 = xq[t + 3];
        vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
        let row = data.as_ptr().add((t / 4) * n + j_start);
        let mut jj = 0usize;
        while jj + 8 <= width {
            ternary_quad_u8_8(row.add(jj), acc.as_mut_ptr().add(jj), a0, a1, a2, a3);
            jj += 8;
        }
        while jj < width {
            let byte = *row.add(jj);
            let w0 = tern_from_2bit(byte & 0b11) + TERNARY_ZP;
            let w1 = tern_from_2bit((byte >> 2) & 0b11) + TERNARY_ZP;
            let w2 = tern_from_2bit((byte >> 4) & 0b11) + TERNARY_ZP;
            let w3 = tern_from_2bit((byte >> 6) & 0b11) + TERNARY_ZP;
            acc[jj] += w0 * a0 as i32 + w1 * a1 as i32 + w2 * a2 as i32 + w3 * a3 as i32;
            jj += 1;
        }
        t += 4;
    }
    let corr = TERNARY_ZP * vnni_sum;
    if corr != 0 {
        for slot in acc.iter_mut() {
            *slot -= corr;
        }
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

#[target_feature(enable = "avx2")]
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
    let step_signed = |acc: &mut [i32], t: usize| {
        let pair = t / 2;
        let hi = !t.is_multiple_of(2);
        let a = xq[t] as i32;
        for (jj, slot) in acc.iter_mut().enumerate() {
            let byte = data[pair * n + j_start + jj];
            let nibble = if hi { (byte >> 4) & 0x0F } else { byte & 0x0F };
            *slot += q4_from_nibble(nibble) * a;
        }
    };
    if t < t1 && !t.is_multiple_of(2) {
        step_signed(acc, t);
        t += 1;
    }
    if t + 2 <= t1 && !t.is_multiple_of(4) {
        let a0 = xq[t] as i32;
        let a1 = xq[t + 1] as i32;
        for jj in 0..width {
            let byte = data[(t / 2) * n + j_start + jj];
            acc[jj] += q4_from_nibble(byte & 0x0F) * a0 + q4_from_nibble((byte >> 4) & 0x0F) * a1;
        }
        t += 2;
    }
    let mut vnni_sum = 0i32;
    while t + 4 <= t1 {
        let a0 = xq[t];
        let a1 = xq[t + 1];
        let a2 = xq[t + 2];
        let a3 = xq[t + 3];
        vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
        let row0 = data.as_ptr().add((t / 2) * n + j_start);
        let row1 = data.as_ptr().add((t / 2 + 1) * n + j_start);
        let mut jj = 0usize;
        while jj + 8 <= width {
            q4_quad_u8_8(
                row0.add(jj),
                row1.add(jj),
                acc.as_mut_ptr().add(jj),
                a0,
                a1,
                a2,
                a3,
            );
            jj += 8;
        }
        while jj < width {
            let b0 = *row0.add(jj);
            let b1 = *row1.add(jj);
            let w0 = q4_from_nibble(b0 & 0x0F) + Q4_ZP;
            let w1 = q4_from_nibble((b0 >> 4) & 0x0F) + Q4_ZP;
            let w2 = q4_from_nibble(b1 & 0x0F) + Q4_ZP;
            let w3 = q4_from_nibble((b1 >> 4) & 0x0F) + Q4_ZP;
            acc[jj] += w0 * a0 as i32 + w1 * a1 as i32 + w2 * a2 as i32 + w3 * a3 as i32;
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
        let a0 = xq[t] as i32;
        let a1 = xq[t + 1] as i32;
        for jj in 0..width {
            let byte = data[(t / 2) * n + j_start + jj];
            acc[jj] += q4_from_nibble(byte & 0x0F) * a0 + q4_from_nibble((byte >> 4) & 0x0F) * a1;
        }
        t += 2;
    }
    if t < t1 {
        step_signed(acc, t);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn tern_lut_u8() -> __m256i {
    let lane = _mm_setr_epi8(0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    _mm256_broadcastsi128_si256(lane)
}

#[target_feature(enable = "avx2")]
unsafe fn q4_lut_u8() -> __m256i {
    let lane = _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1);
    _mm256_broadcastsi128_si256(lane)
}

#[target_feature(enable = "avx2")]
unsafe fn unpack_ternary_u8_8(bytes: __m128i, pos: u32, lut: __m256i) -> __m128i {
    let z = _mm256_castsi128_si256(bytes);
    let shifted = match pos {
        0 => z,
        1 => _mm256_srli_epi16(z, 2),
        2 => _mm256_srli_epi16(z, 4),
        _ => _mm256_srli_epi16(z, 6),
    };
    let idx = _mm256_and_si256(shifted, _mm256_set1_epi8(0x03));
    _mm256_castsi256_si128(_mm256_shuffle_epi8(lut, idx))
}

#[target_feature(enable = "avx2")]
unsafe fn unpack_q4_u8_8(bytes: __m128i, hi: bool, lut: __m256i) -> __m128i {
    let z = _mm256_castsi128_si256(bytes);
    let idx = if hi {
        _mm256_and_si256(_mm256_srli_epi16(z, 4), _mm256_set1_epi8(0x0F))
    } else {
        _mm256_and_si256(z, _mm256_set1_epi8(0x0F))
    };
    _mm256_castsi256_si128(_mm256_shuffle_epi8(lut, idx))
}

/// Interleave 8 columns × 4 k-weights into 32 bytes.
#[target_feature(enable = "avx2")]
unsafe fn interleave_4x8(w0: __m128i, w1: __m128i, w2: __m128i, w3: __m128i) -> __m256i {
    let t0 = _mm_unpacklo_epi8(w0, w1);
    let t1 = _mm_unpackhi_epi8(w0, w1);
    let t2 = _mm_unpacklo_epi8(w2, w3);
    let t3 = _mm_unpackhi_epi8(w2, w3);
    let u0 = _mm_unpacklo_epi16(t0, t2);
    let u1 = _mm_unpackhi_epi16(t0, t2);
    let u2 = _mm_unpacklo_epi16(t1, t3);
    let u3 = _mm_unpackhi_epi16(t1, t3);
    // 8 columns: u0 has cols 0-3, u1 has cols 4-7.
    let _ = (u2, u3);
    _mm256_set_m128i(u1, u0)
}

#[target_feature(enable = "avx2")]
unsafe fn maddubs_i32(w: __m256i, a: __m256i) -> __m256i {
    let pairs = _mm256_maddubs_epi16(w, a);
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

#[target_feature(enable = "avx2")]
unsafe fn ternary_quad_u8_8(row: *const u8, acc: *mut i32, a0: i8, a1: i8, a2: i8, a3: i8) {
    let bytes = _mm_loadl_epi64(row as *const __m128i);
    let lut = tern_lut_u8();
    let w0 = unpack_ternary_u8_8(bytes, 0, lut);
    let w1 = unpack_ternary_u8_8(bytes, 1, lut);
    let w2 = unpack_ternary_u8_8(bytes, 2, lut);
    let w3 = unpack_ternary_u8_8(bytes, 3, lut);
    let w = interleave_4x8(w0, w1, w2, w3);
    let packed = i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]);
    let a = _mm256_set1_epi32(packed);
    let add = maddubs_i32(w, a);
    let prev = _mm256_loadu_si256(acc as *const __m256i);
    _mm256_storeu_si256(acc as *mut __m256i, _mm256_add_epi32(prev, add));
}

#[target_feature(enable = "avx2")]
unsafe fn q4_quad_u8_8(
    row0: *const u8,
    row1: *const u8,
    acc: *mut i32,
    a0: i8,
    a1: i8,
    a2: i8,
    a3: i8,
) {
    let b0 = _mm_loadl_epi64(row0 as *const __m128i);
    let b1 = _mm_loadl_epi64(row1 as *const __m128i);
    let lut = q4_lut_u8();
    let w0 = unpack_q4_u8_8(b0, false, lut);
    let w1 = unpack_q4_u8_8(b0, true, lut);
    let w2 = unpack_q4_u8_8(b1, false, lut);
    let w3 = unpack_q4_u8_8(b1, true, lut);
    let w = interleave_4x8(w0, w1, w2, w3);
    let packed = i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]);
    let a = _mm256_set1_epi32(packed);
    let add = maddubs_i32(w, a);
    let prev = _mm256_loadu_si256(acc as *const __m256i);
    _mm256_storeu_si256(acc as *mut __m256i, _mm256_add_epi32(prev, add));
}
