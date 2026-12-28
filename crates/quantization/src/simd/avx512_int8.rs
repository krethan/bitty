//! AVX-512 INT8 kernels: VNNI `vpdpbusd` and AVX-512BW `vpmaddubsw`.
//!
//! Weights stay chunk-major `[k/4, n]`. To keep the hardware stream prefetcher
//! fed and avoid TLB thrashing on large `n` (e.g. 6912), the single-row kernel
//! blocks `k` in strips of `Q_BLK = 8` quads and streams contiguously across
//! output columns in 64-column (1 cache line) tiles, keeping the `i32`
//! accumulators in an L1-resident stack buffer in pre-transpose lane order and
//! transposing once at the end.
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
use std::mem::MaybeUninit;

const NR: usize = 64;
const MR: usize = 8;
/// Maximum output columns accumulated per L1-resident stack strip (2048 × 4B = 8 KiB).
const STRIP_W: usize = 2048;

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
        if avx512_int8_use_vnni() {
            ternary_i8_cols_avx512_vnni(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        } else {
            ternary_i8_cols_avx512_bw(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        if avx512_int8_use_vnni() {
            q4_i8_cols_avx512_vnni(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
        } else {
            q4_i8_cols_avx512_bw(xq, act_scale, weight, out_chunk, j_start, j_end, k, n);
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
    if !avx512_enabled() {
        return false;
    }
    unsafe {
        if avx512_int8_use_vnni() {
            ternary_i8_gemm_avx512_vnni(xq, act_scales, weight, out, m, k, n);
        } else {
            ternary_i8_gemm_avx512_bw(xq, act_scales, weight, out, m, k, n);
        }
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
        if avx512_int8_use_vnni() {
            q4_i8_gemm_avx512_vnni(xq, act_scales, weight, out, m, k, n);
        } else {
            q4_i8_gemm_avx512_bw(xq, act_scales, weight, out, m, k, n);
        }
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

unsafe fn out_at(addr: usize, idx: usize) -> *mut f32 {
    (addr as *mut f32).add(idx)
}

macro_rules! dpbusd_step {
    (vnni, $acc:expr, $w:expr, $a:expr, $ones:expr) => {{
        let _ = $ones;
        _mm512_dpbusd_epi32($acc, $w, $a)
    }};
    (bw, $acc:expr, $w:expr, $a:expr, $ones:expr) => {{
        let pairs = _mm512_maddubs_epi16($w, $a);
        _mm512_add_epi32($acc, _mm512_madd_epi16(pairs, $ones))
    }};
}

/// Generate a complete target-feature-specialized set of AVX-512 INT8 kernels
/// so `_mm512_dpbusd_epi32` is inlined directly in the inner loop with zero
/// function-call or register-spill overhead.
macro_rules! define_avx512_int8_impl {
    (
        $kind:ident,
        $feat:literal,
        $tern_cols:ident,
        $q4_cols:ident,
        $tern_strip:ident,
        $tern_tile16:ident,
        $q4_strip:ident,
        $q4_tile16:ident,
        $tern_gemm:ident,
        $tern_panel:ident,
        $tern_range_mr:ident,
        $q4_gemm:ident,
        $q4_panel:ident,
        $q4_range_mr:ident,
        $q4_range_row:ident,
        $q4_pair_range:ident
    ) => {
        /// Stream `width64` (a multiple of 64, <= STRIP_W) output columns over
        /// `[t0, t1)` using `Q_BLK = 8` sequential weight streams per pass.
        #[target_feature(enable = $feat)]
        unsafe fn $tern_strip(
            xq: &[i8],
            data: &[u8],
            acc_buf: &mut [i32],
            col_start: usize,
            width64: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            debug_assert!(width64.is_multiple_of(64) && width64 <= acc_buf.len());
            let mut t = t0;
            let mut has_leading = false;
            while t < t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_buf[..width64].fill(0);
                    has_leading = true;
                }
                scalar_ternary_step(xq, data, &mut acc_buf[..width64], col_start, n, t);
                t += 1;
            }

            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ));
            let mask3 = _mm512_set1_epi8(0x03);
            let ones16 = _mm512_set1_epi16(1);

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
                let mut avs = [_mm512_setzero_si512(); 8];
                let mut rptrs = [data_ptr; 8];
                for bi in 0..q_blk {
                    let t_cur = (q + bi) * 4;
                    let a0 = *xq_ptr.add(t_cur);
                    let a1 = *xq_ptr.add(t_cur + 1);
                    let a2 = *xq_ptr.add(t_cur + 2);
                    let a3 = *xq_ptr.add(t_cur + 3);
                    vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
                    avs[bi] = _mm512_set1_epi32(i32::from_le_bytes([
                        a0 as u8, a1 as u8, a2 as u8, a3 as u8,
                    ]));
                    rptrs[bi] = data_ptr.add((q + bi) * n + col_start);
                }

                let mut jj = 0usize;
                if q_blk == 8 {
                    while jj < width64 {
                        let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                            (
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                            )
                        } else {
                            let ap = raw_ptr.add(jj);
                            (
                                _mm512_loadu_si512(ap as *const __m512i),
                                _mm512_loadu_si512(ap.add(16) as *const __m512i),
                                _mm512_loadu_si512(ap.add(32) as *const __m512i),
                                _mm512_loadu_si512(ap.add(48) as *const __m512i),
                            )
                        };
                        for bi in 0..8 {
                            let b = _mm512_loadu_si512(rptrs[bi].add(jj) as *const __m512i);
                            let av = avs[bi];
                            let w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(b, mask3));
                            let w1 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 2), mask3),
                            );
                            let w2 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 4), mask3),
                            );
                            let w3 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 6), mask3),
                            );
                            let s0 = _mm512_unpacklo_epi8(w0, w1);
                            let s1 = _mm512_unpackhi_epi8(w0, w1);
                            let s2 = _mm512_unpacklo_epi8(w2, w3);
                            let s3 = _mm512_unpackhi_epi8(w2, w3);
                            acc0 = dpbusd_step!(
                                $kind,
                                acc0,
                                _mm512_unpacklo_epi16(s0, s2),
                                av,
                                ones16
                            );
                            acc1 = dpbusd_step!(
                                $kind,
                                acc1,
                                _mm512_unpackhi_epi16(s0, s2),
                                av,
                                ones16
                            );
                            acc2 = dpbusd_step!(
                                $kind,
                                acc2,
                                _mm512_unpacklo_epi16(s1, s3),
                                av,
                                ones16
                            );
                            acc3 = dpbusd_step!(
                                $kind,
                                acc3,
                                _mm512_unpackhi_epi16(s1, s3),
                                av,
                                ones16
                            );
                        }
                        let ap = raw_ptr.add(jj);
                        _mm512_storeu_si512(ap as *mut __m512i, acc0);
                        _mm512_storeu_si512(ap.add(16) as *mut __m512i, acc1);
                        _mm512_storeu_si512(ap.add(32) as *mut __m512i, acc2);
                        _mm512_storeu_si512(ap.add(48) as *mut __m512i, acc3);
                        jj += 64;
                    }
                } else {
                    while jj < width64 {
                        let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                            (
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                                _mm512_setzero_si512(),
                            )
                        } else {
                            let ap = raw_ptr.add(jj);
                            (
                                _mm512_loadu_si512(ap as *const __m512i),
                                _mm512_loadu_si512(ap.add(16) as *const __m512i),
                                _mm512_loadu_si512(ap.add(32) as *const __m512i),
                                _mm512_loadu_si512(ap.add(48) as *const __m512i),
                            )
                        };
                        for bi in 0..q_blk {
                            let b = _mm512_loadu_si512(rptrs[bi].add(jj) as *const __m512i);
                            let av = avs[bi];
                            let w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(b, mask3));
                            let w1 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 2), mask3),
                            );
                            let w2 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 4), mask3),
                            );
                            let w3 = _mm512_shuffle_epi8(
                                lut,
                                _mm512_and_si512(_mm512_srli_epi16(b, 6), mask3),
                            );
                            let s0 = _mm512_unpacklo_epi8(w0, w1);
                            let s1 = _mm512_unpackhi_epi8(w0, w1);
                            let s2 = _mm512_unpacklo_epi8(w2, w3);
                            let s3 = _mm512_unpackhi_epi8(w2, w3);
                            acc0 = dpbusd_step!(
                                $kind,
                                acc0,
                                _mm512_unpacklo_epi16(s0, s2),
                                av,
                                ones16
                            );
                            acc1 = dpbusd_step!(
                                $kind,
                                acc1,
                                _mm512_unpackhi_epi16(s0, s2),
                                av,
                                ones16
                            );
                            acc2 = dpbusd_step!(
                                $kind,
                                acc2,
                                _mm512_unpacklo_epi16(s1, s3),
                                av,
                                ones16
                            );
                            acc3 = dpbusd_step!(
                                $kind,
                                acc3,
                                _mm512_unpackhi_epi16(s1, s3),
                                av,
                                ones16
                            );
                        }
                        let ap = raw_ptr.add(jj);
                        _mm512_storeu_si512(ap as *mut __m512i, acc0);
                        _mm512_storeu_si512(ap.add(16) as *mut __m512i, acc1);
                        _mm512_storeu_si512(ap.add(32) as *mut __m512i, acc2);
                        _mm512_storeu_si512(ap.add(48) as *mut __m512i, acc3);
                        jj += 64;
                    }
                }
                first_block = false;
                q += q_blk;
            }

            // Transpose each 64-column tile once and apply zero-point correction.
            let corr = _mm512_set1_epi32(TERNARY_ZP * vnni_sum);
            let dst_base = acc_buf.as_mut_ptr();
            if first_block {
                if !has_leading {
                    acc_buf[..width64].fill(0);
                }
            } else {
                let mut jj = 0usize;
                while jj < width64 {
                    let ap = raw_ptr.add(jj);
                    let acc0 = _mm512_loadu_si512(ap as *const __m512i);
                    let acc1 = _mm512_loadu_si512(ap.add(16) as *const __m512i);
                    let acc2 = _mm512_loadu_si512(ap.add(32) as *const __m512i);
                    let acc3 = _mm512_loadu_si512(ap.add(48) as *const __m512i);
                    let p0 = _mm512_shuffle_i32x4(acc0, acc1, 0x44);
                    let p1 = _mm512_shuffle_i32x4(acc2, acc3, 0x44);
                    let p2 = _mm512_shuffle_i32x4(acc0, acc1, 0xEE);
                    let p3 = _mm512_shuffle_i32x4(acc2, acc3, 0xEE);
                    let mut o0 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p0, p1, 0x88), corr);
                    let mut o1 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p0, p1, 0xDD), corr);
                    let mut o2 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p2, p3, 0x88), corr);
                    let mut o3 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p2, p3, 0xDD), corr);
                    let dst = dst_base.add(jj);
                    if has_leading {
                        o0 = _mm512_add_epi32(o0, _mm512_loadu_si512(dst as *const __m512i));
                        o1 =
                            _mm512_add_epi32(o1, _mm512_loadu_si512(dst.add(16) as *const __m512i));
                        o2 =
                            _mm512_add_epi32(o2, _mm512_loadu_si512(dst.add(32) as *const __m512i));
                        o3 =
                            _mm512_add_epi32(o3, _mm512_loadu_si512(dst.add(48) as *const __m512i));
                    }
                    _mm512_storeu_si512(dst as *mut __m512i, o0);
                    _mm512_storeu_si512(dst.add(16) as *mut __m512i, o1);
                    _mm512_storeu_si512(dst.add(32) as *mut __m512i, o2);
                    _mm512_storeu_si512(dst.add(48) as *mut __m512i, o3);
                    jj += 64;
                }
            }

            t = q * 4;
            while t < t1 {
                scalar_ternary_step(xq, data, &mut acc_buf[..width64], col_start, n, t);
                t += 1;
            }
        }

        /// Register-blocked 16-column ternary×i8 reduction over `[t0, t1)`.
        #[target_feature(enable = $feat)]
        unsafe fn $tern_tile16(
            xq: &[i8],
            data: &[u8],
            acc_out: &mut [i32; 16],
            col_start: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            let mut t = t0;
            let mut has_leading = false;
            while t < t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_out.fill(0);
                    has_leading = true;
                }
                scalar_ternary_step(xq, data, acc_out, col_start, n, t);
                t += 1;
            }

            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ));
            let ones16 = _mm512_set1_epi16(1);
            let mut acc = _mm512_setzero_si512();
            let mut vnni_sum = 0i32;

            while t + 4 <= t1 {
                let a0 = xq[t];
                let a1 = xq[t + 1];
                let a2 = xq[t + 2];
                let a3 = xq[t + 3];
                vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
                let av =
                    _mm512_set1_epi32(i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]));
                let row = data.as_ptr().add((t / 4) * n + col_start);
                let bytes = _mm_loadu_si128(row as *const __m128i);
                let w = interleave_4x16(
                    unpack_ternary_u8_16(bytes, 0, lut),
                    unpack_ternary_u8_16(bytes, 1, lut),
                    unpack_ternary_u8_16(bytes, 2, lut),
                    unpack_ternary_u8_16(bytes, 3, lut),
                );
                acc = dpbusd_step!($kind, acc, w, av, ones16);
                t += 4;
            }

            let corr = _mm512_set1_epi32(TERNARY_ZP * vnni_sum);
            let mut o = _mm512_sub_epi32(acc, corr);
            let dst = acc_out.as_mut_ptr();
            if has_leading {
                o = _mm512_add_epi32(o, _mm512_loadu_si512(dst as *const __m512i));
            }
            _mm512_storeu_si512(dst as *mut __m512i, o);

            while t < t1 {
                scalar_ternary_step(xq, data, acc_out, col_start, n, t);
                t += 1;
            }
        }

        /// Stream `width64` (multiple of 64, <= STRIP_W) Q4×i8 columns over `[t0, t1)`.
        #[target_feature(enable = $feat)]
        unsafe fn $q4_strip(
            xq: &[i8],
            data: &[u8],
            acc_buf: &mut [i32],
            col_start: usize,
            width64: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            let mut t = t0;
            let mut has_leading = false;
            if t < t1 && !t.is_multiple_of(2) {
                acc_buf[..width64].fill(0);
                has_leading = true;
                scalar_q4_step(xq, data, &mut acc_buf[..width64], col_start, n, t);
                t += 1;
            }
            if t + 2 <= t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_buf[..width64].fill(0);
                    has_leading = true;
                }
                $q4_pair_range(xq, data, &mut acc_buf[..width64], col_start, n, t, true);
                t += 2;
            }

            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1,
            ));
            let mask_lo = _mm512_set1_epi8(0x0F);
            let ones16 = _mm512_set1_epi16(1);

            let mut raw = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let raw_ptr = raw.as_mut_ptr() as *mut i32;
            let data_ptr = data.as_ptr();
            let xq_ptr = xq.as_ptr();

            let mut vnni_sum = 0i32;
            let mut first_block = true;

            while t + 4 <= t1 {
                let q_blk = ((t1 - t) / 4).min(4);
                let mut avs = [_mm512_setzero_si512(); 4];
                let mut r0ptrs = [data_ptr; 4];
                for bi in 0..q_blk {
                    let tc = t + bi * 4;
                    let a0 = *xq_ptr.add(tc);
                    let a1 = *xq_ptr.add(tc + 1);
                    let a2 = *xq_ptr.add(tc + 2);
                    let a3 = *xq_ptr.add(tc + 3);
                    vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
                    avs[bi] = _mm512_set1_epi32(i32::from_le_bytes([
                        a0 as u8, a1 as u8, a2 as u8, a3 as u8,
                    ]));
                    r0ptrs[bi] = data_ptr.add((tc / 2) * n + col_start);
                }

                let mut jj = 0usize;
                while jj < width64 {
                    let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_block {
                        (
                            _mm512_setzero_si512(),
                            _mm512_setzero_si512(),
                            _mm512_setzero_si512(),
                            _mm512_setzero_si512(),
                        )
                    } else {
                        let ap = raw_ptr.add(jj);
                        (
                            _mm512_loadu_si512(ap as *const __m512i),
                            _mm512_loadu_si512(ap.add(16) as *const __m512i),
                            _mm512_loadu_si512(ap.add(32) as *const __m512i),
                            _mm512_loadu_si512(ap.add(48) as *const __m512i),
                        )
                    };
                    for bi in 0..q_blk {
                        let r0p = r0ptrs[bi].add(jj);
                        let b0 = _mm512_loadu_si512(r0p as *const __m512i);
                        let b1 = _mm512_loadu_si512(r0p.add(n) as *const __m512i);
                        let av = avs[bi];
                        let w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(b0, mask_lo));
                        let w1 = _mm512_shuffle_epi8(
                            lut,
                            _mm512_and_si512(_mm512_srli_epi16(b0, 4), mask_lo),
                        );
                        let w2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(b1, mask_lo));
                        let w3 = _mm512_shuffle_epi8(
                            lut,
                            _mm512_and_si512(_mm512_srli_epi16(b1, 4), mask_lo),
                        );
                        let s0 = _mm512_unpacklo_epi8(w0, w1);
                        let s1 = _mm512_unpackhi_epi8(w0, w1);
                        let s2 = _mm512_unpacklo_epi8(w2, w3);
                        let s3 = _mm512_unpackhi_epi8(w2, w3);
                        acc0 = dpbusd_step!($kind, acc0, _mm512_unpacklo_epi16(s0, s2), av, ones16);
                        acc1 = dpbusd_step!($kind, acc1, _mm512_unpackhi_epi16(s0, s2), av, ones16);
                        acc2 = dpbusd_step!($kind, acc2, _mm512_unpacklo_epi16(s1, s3), av, ones16);
                        acc3 = dpbusd_step!($kind, acc3, _mm512_unpackhi_epi16(s1, s3), av, ones16);
                    }
                    let ap = raw_ptr.add(jj);
                    _mm512_storeu_si512(ap as *mut __m512i, acc0);
                    _mm512_storeu_si512(ap.add(16) as *mut __m512i, acc1);
                    _mm512_storeu_si512(ap.add(32) as *mut __m512i, acc2);
                    _mm512_storeu_si512(ap.add(48) as *mut __m512i, acc3);
                    jj += 64;
                }
                first_block = false;
                t += q_blk * 4;
            }

            let corr = _mm512_set1_epi32(Q4_ZP * vnni_sum);
            let dst_base = acc_buf.as_mut_ptr();
            if first_block {
                if !has_leading {
                    acc_buf[..width64].fill(0);
                }
            } else {
                let mut jj = 0usize;
                while jj < width64 {
                    let ap = raw_ptr.add(jj);
                    let acc0 = _mm512_loadu_si512(ap as *const __m512i);
                    let acc1 = _mm512_loadu_si512(ap.add(16) as *const __m512i);
                    let acc2 = _mm512_loadu_si512(ap.add(32) as *const __m512i);
                    let acc3 = _mm512_loadu_si512(ap.add(48) as *const __m512i);
                    let p0 = _mm512_shuffle_i32x4(acc0, acc1, 0x44);
                    let p1 = _mm512_shuffle_i32x4(acc2, acc3, 0x44);
                    let p2 = _mm512_shuffle_i32x4(acc0, acc1, 0xEE);
                    let p3 = _mm512_shuffle_i32x4(acc2, acc3, 0xEE);
                    let mut o0 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p0, p1, 0x88), corr);
                    let mut o1 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p0, p1, 0xDD), corr);
                    let mut o2 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p2, p3, 0x88), corr);
                    let mut o3 = _mm512_sub_epi32(_mm512_shuffle_i32x4(p2, p3, 0xDD), corr);
                    let dst = dst_base.add(jj);
                    if has_leading {
                        o0 = _mm512_add_epi32(o0, _mm512_loadu_si512(dst as *const __m512i));
                        o1 =
                            _mm512_add_epi32(o1, _mm512_loadu_si512(dst.add(16) as *const __m512i));
                        o2 =
                            _mm512_add_epi32(o2, _mm512_loadu_si512(dst.add(32) as *const __m512i));
                        o3 =
                            _mm512_add_epi32(o3, _mm512_loadu_si512(dst.add(48) as *const __m512i));
                    }
                    _mm512_storeu_si512(dst as *mut __m512i, o0);
                    _mm512_storeu_si512(dst.add(16) as *mut __m512i, o1);
                    _mm512_storeu_si512(dst.add(32) as *mut __m512i, o2);
                    _mm512_storeu_si512(dst.add(48) as *mut __m512i, o3);
                    jj += 64;
                }
            }

            while t + 2 <= t1 {
                $q4_pair_range(xq, data, &mut acc_buf[..width64], col_start, n, t, false);
                t += 2;
            }
            if t < t1 {
                scalar_q4_step(xq, data, &mut acc_buf[..width64], col_start, n, t);
            }
        }

        /// Register-blocked 16-column Q4×i8 reduction over `[t0, t1)`.
        #[target_feature(enable = $feat)]
        unsafe fn $q4_tile16(
            xq: &[i8],
            data: &[u8],
            acc_out: &mut [i32; 16],
            col_start: usize,
            n: usize,
            t0: usize,
            t1: usize,
        ) {
            let mut t = t0;
            let mut has_leading = false;
            if t < t1 && !t.is_multiple_of(2) {
                acc_out.fill(0);
                has_leading = true;
                scalar_q4_step(xq, data, acc_out, col_start, n, t);
                t += 1;
            }
            if t + 2 <= t1 && !t.is_multiple_of(4) {
                if !has_leading {
                    acc_out.fill(0);
                    has_leading = true;
                }
                $q4_pair_range(xq, data, acc_out, col_start, n, t, true);
                t += 2;
            }

            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1,
            ));
            let ones16 = _mm512_set1_epi16(1);
            let mut acc = _mm512_setzero_si512();
            let mut vnni_sum = 0i32;

            while t + 4 <= t1 {
                let a0 = xq[t];
                let a1 = xq[t + 1];
                let a2 = xq[t + 2];
                let a3 = xq[t + 3];
                vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
                let av =
                    _mm512_set1_epi32(i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]));
                let row0 = data.as_ptr().add((t / 2) * n + col_start);
                let row1 = row0.add(n);
                let b0 = _mm_loadu_si128(row0 as *const __m128i);
                let b1 = _mm_loadu_si128(row1 as *const __m128i);
                let w = interleave_4x16(
                    unpack_q4_u8_16(b0, false, lut),
                    unpack_q4_u8_16(b0, true, lut),
                    unpack_q4_u8_16(b1, false, lut),
                    unpack_q4_u8_16(b1, true, lut),
                );
                acc = dpbusd_step!($kind, acc, w, av, ones16);
                t += 4;
            }

            let corr = _mm512_set1_epi32(Q4_ZP * vnni_sum);
            let mut o = _mm512_sub_epi32(acc, corr);
            let dst = acc_out.as_mut_ptr();
            if has_leading {
                o = _mm512_add_epi32(o, _mm512_loadu_si512(dst as *const __m512i));
            }
            _mm512_storeu_si512(dst as *mut __m512i, o);

            while t + 2 <= t1 {
                $q4_pair_range(xq, data, acc_out, col_start, n, t, false);
                t += 2;
            }
            if t < t1 {
                scalar_q4_step(xq, data, acc_out, col_start, n, t);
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
            let mut strip_acc_uninit = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let strip_acc =
                std::slice::from_raw_parts_mut(strip_acc_uninit.as_mut_ptr() as *mut i32, STRIP_W);
            let mut acc16 = [0i32; 16];

            match mode {
                ScaleMode::Grouped | ScaleMode::GroupedShared => {
                    let gs = weight.config.group_size;
                    let shared = matches!(mode, ScaleMode::GroupedShared);
                    let mut jj = 0usize;
                    while jj + 64 <= width {
                        let w64 = ((width - jj) & !63).min(STRIP_W);
                        let col = j_start + jj;
                        let out_tile = &mut out_chunk[jj..jj + w64];
                        let mut t = 0usize;
                        let mut first = true;
                        while t < k {
                            let g = t / gs;
                            let t_end = ((g + 1) * gs).min(k);
                            $tern_strip(
                                xq,
                                &weight.data,
                                &mut strip_acc[..w64],
                                col,
                                w64,
                                n,
                                t,
                                t_end,
                            );
                            write_ternary_i8_scales(
                                &strip_acc[..w64],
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
                        jj += w64;
                    }
                    while jj + 16 <= width {
                        let col = j_start + jj;
                        let out_tile = &mut out_chunk[jj..jj + 16];
                        let mut t = 0usize;
                        let mut first = true;
                        while t < k {
                            let g = t / gs;
                            let t_end = ((g + 1) * gs).min(k);
                            $tern_tile16(xq, &weight.data, &mut acc16, col, n, t, t_end);
                            write_ternary_i8_scales(
                                &acc16,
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
                        jj += 16;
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
                                &mut acc16[..rem],
                                col,
                                n,
                                t,
                                t_end,
                            );
                            write_ternary_i8_scales(
                                &acc16[..rem],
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
                    while jj + 64 <= width {
                        let w64 = ((width - jj) & !63).min(STRIP_W);
                        let col = j_start + jj;
                        $tern_strip(xq, &weight.data, &mut strip_acc[..w64], col, w64, n, 0, k);
                        write_ternary_i8_scales(
                            &strip_acc[..w64],
                            &mut out_chunk[jj..jj + w64],
                            weight,
                            col,
                            n,
                            k,
                            act_scale,
                            None,
                            false,
                        );
                        jj += w64;
                    }
                    while jj + 16 <= width {
                        let col = j_start + jj;
                        $tern_tile16(xq, &weight.data, &mut acc16, col, n, 0, k);
                        write_ternary_i8_scales(
                            &acc16,
                            &mut out_chunk[jj..jj + 16],
                            weight,
                            col,
                            n,
                            k,
                            act_scale,
                            None,
                            false,
                        );
                        jj += 16;
                    }
                    if jj < width {
                        let rem = width - jj;
                        let col = j_start + jj;
                        super::int8::ternary_i8_dot_scalar(
                            xq,
                            &weight.data,
                            &mut acc16[..rem],
                            col,
                            n,
                            0,
                            k,
                        );
                        write_ternary_i8_scales(
                            &acc16[..rem],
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
            let mut strip_acc_uninit = MaybeUninit::<[i32; STRIP_W]>::uninit();
            let strip_acc =
                std::slice::from_raw_parts_mut(strip_acc_uninit.as_mut_ptr() as *mut i32, STRIP_W);
            let mut acc16 = [0i32; 16];

            let mut jj = 0usize;
            while jj + 64 <= width {
                let w64 = ((width - jj) & !63).min(STRIP_W);
                let col = j_start + jj;
                let out_tile = &mut out_chunk[jj..jj + w64];
                for g in 0..num_groups {
                    let t0 = if gs > 0 { g * gs } else { 0 };
                    let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
                    $q4_strip(xq, &weight.data, &mut strip_acc[..w64], col, w64, n, t0, t1);
                    write_q4_i8_scales(
                        &strip_acc[..w64],
                        out_tile,
                        weight,
                        col,
                        num_groups,
                        g,
                        act_scale,
                        g > 0,
                    );
                }
                jj += w64;
            }
            while jj + 16 <= width {
                let col = j_start + jj;
                let out_tile = &mut out_chunk[jj..jj + 16];
                for g in 0..num_groups {
                    let t0 = if gs > 0 { g * gs } else { 0 };
                    let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
                    $q4_tile16(xq, &weight.data, &mut acc16, col, n, t0, t1);
                    write_q4_i8_scales(
                        &acc16,
                        out_tile,
                        weight,
                        col,
                        num_groups,
                        g,
                        act_scale,
                        g > 0,
                    );
                }
                jj += 16;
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
                        &mut acc16[..rem],
                        col,
                        n,
                        t0,
                        t1,
                    );
                    write_q4_i8_scales(
                        &acc16[..rem],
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

        #[target_feature(enable = $feat)]
        unsafe fn $tern_gemm(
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
                    $tern_panel(xq, act_scales, weight, out_addr, r0, mr, k, n, j0, j1);
                    r0 += mr;
                }
            });
        }

        #[target_feature(enable = $feat)]
        unsafe fn $tern_panel(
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
            let mut acc = [0i32; MR * NR];
            let mut t = 0usize;
            let mut first = true;
            while t < k {
                let g = if grouped { t / gs } else { 0 };
                let t_end = if grouped { ((g + 1) * gs).min(k) } else { k };
                $tern_range_mr(
                    xq,
                    r0,
                    mr,
                    k,
                    &weight.data,
                    &mut acc[..mr * width],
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

        #[target_feature(enable = $feat)]
        #[allow(clippy::needless_range_loop)]
        unsafe fn $tern_range_mr(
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
            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ));
            let ones16 = _mm512_set1_epi16(1);
            let mut vnni_sum = [0i32; MR];
            while t + 4 <= t1 {
                let q = t / 4;
                let row = data.as_ptr().add(q * n + j_start);
                let mut jj = 0usize;
                for r in 0..mr {
                    let base = (r0 + r) * k + t;
                    vnni_sum[r] += xq[base] as i32
                        + xq[base + 1] as i32
                        + xq[base + 2] as i32
                        + xq[base + 3] as i32;
                }
                while jj + 16 <= width {
                    let bytes = _mm_loadu_si128(row.add(jj) as *const __m128i);
                    let w = interleave_4x16(
                        unpack_ternary_u8_16(bytes, 0, lut),
                        unpack_ternary_u8_16(bytes, 1, lut),
                        unpack_ternary_u8_16(bytes, 2, lut),
                        unpack_ternary_u8_16(bytes, 3, lut),
                    );
                    for r in 0..mr {
                        let base = (r0 + r) * k + t;
                        let a = _mm512_set1_epi32(i32::from_le_bytes([
                            xq[base] as u8,
                            xq[base + 1] as u8,
                            xq[base + 2] as u8,
                            xq[base + 3] as u8,
                        ]));
                        let ptr = acc.as_mut_ptr().add(r * width + jj);
                        let prev = _mm512_loadu_si512(ptr as *const __m512i);
                        let next = dpbusd_step!($kind, prev, w, a, ones16);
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

        #[target_feature(enable = $feat)]
        unsafe fn $q4_gemm(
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
                    $q4_panel(xq, act_scales, weight, out_addr, r0, mr, k, n, j0, j1);
                    r0 += mr;
                }
            });
        }

        #[target_feature(enable = $feat)]
        unsafe fn $q4_panel(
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
            let mut acc = [0i32; MR * NR];
            for g in 0..num_groups {
                let t0 = if gs > 0 { g * gs } else { 0 };
                let t1 = if gs > 0 { (t0 + gs).min(k) } else { k };
                $q4_range_mr(
                    xq,
                    r0,
                    mr,
                    k,
                    &weight.data,
                    &mut acc[..mr * width],
                    j0,
                    width,
                    n,
                    t0,
                    t1,
                );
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

        #[target_feature(enable = $feat)]
        #[allow(clippy::needless_range_loop)]
        unsafe fn $q4_range_mr(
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
            if t0.is_multiple_of(4) && t1.saturating_sub(t0) >= 4 {
                acc.fill(0);
                let mut t = t0;
                let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                    8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1,
                ));
                let ones16 = _mm512_set1_epi16(1);
                let mut vnni_sum = [0i32; MR];
                while t + 4 <= t1 {
                    let row0 = data.as_ptr().add((t / 2) * n + j_start);
                    let row1 = row0.add(n);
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
                        let w = interleave_4x16(
                            unpack_q4_u8_16(b0, false, lut),
                            unpack_q4_u8_16(b0, true, lut),
                            unpack_q4_u8_16(b1, false, lut),
                            unpack_q4_u8_16(b1, true, lut),
                        );
                        for r in 0..mr {
                            let base = (r0 + r) * k + t;
                            let a = _mm512_set1_epi32(i32::from_le_bytes([
                                xq[base] as u8,
                                xq[base + 1] as u8,
                                xq[base + 2] as u8,
                                xq[base + 3] as u8,
                            ]));
                            let ptr = acc.as_mut_ptr().add(r * width + jj);
                            let prev = _mm512_loadu_si512(ptr as *const __m512i);
                            let next = dpbusd_step!($kind, prev, w, a, ones16);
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
                while t + 2 <= t1 {
                    for r in 0..mr {
                        $q4_pair_range(
                            &xq[(r0 + r) * k..(r0 + r) * k + k],
                            data,
                            &mut acc[r * width..(r + 1) * width],
                            j_start,
                            n,
                            t,
                            false,
                        );
                    }
                    t += 2;
                }
                if t < t1 {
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
                }
                return;
            }
            for r in 0..mr {
                $q4_range_row(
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

        #[target_feature(enable = $feat)]
        unsafe fn $q4_range_row(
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
            if t + 2 <= t1 && !t.is_multiple_of(4) {
                $q4_pair_range(xq, data, acc, j_start, n, t, true);
                t += 2;
            }
            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                8, 9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1,
            ));
            let ones16 = _mm512_set1_epi16(1);
            let mut vnni_sum = 0i32;
            while t + 4 <= t1 {
                let a0 = xq[t];
                let a1 = xq[t + 1];
                let a2 = xq[t + 2];
                let a3 = xq[t + 3];
                vnni_sum += a0 as i32 + a1 as i32 + a2 as i32 + a3 as i32;
                let a =
                    _mm512_set1_epi32(i32::from_le_bytes([a0 as u8, a1 as u8, a2 as u8, a3 as u8]));
                let row0 = data.as_ptr().add((t / 2) * n + j_start);
                let row1 = row0.add(n);
                let mut jj = 0usize;
                while jj + 16 <= width {
                    let b0 = _mm_loadu_si128(row0.add(jj) as *const __m128i);
                    let b1 = _mm_loadu_si128(row1.add(jj) as *const __m128i);
                    let w = interleave_4x16(
                        unpack_q4_u8_16(b0, false, lut),
                        unpack_q4_u8_16(b0, true, lut),
                        unpack_q4_u8_16(b1, false, lut),
                        unpack_q4_u8_16(b1, true, lut),
                    );
                    let ptr = acc.as_mut_ptr().add(jj);
                    let prev = _mm512_loadu_si512(ptr as *const __m512i);
                    let next = dpbusd_step!($kind, prev, w, a, ones16);
                    _mm512_storeu_si512(ptr as *mut __m512i, next);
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
                $q4_pair_range(xq, data, acc, j_start, n, t, false);
                t += 2;
            }
            if t < t1 {
                scalar_q4_step(xq, data, acc, j_start, n, t);
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $q4_pair_range(
            xq: &[i8],
            data: &[u8],
            acc: &mut [i32],
            j_start: usize,
            n: usize,
            t: usize,
            _leading: bool,
        ) {
            let a0 = xq[t] as i32;
            let a1 = xq[t + 1] as i32;
            let pair = t / 2;
            let base = pair * n + j_start;
            for (jj, slot) in acc.iter_mut().enumerate() {
                let byte = data[base + jj];
                *slot += q4_from_nibble(byte & 0x0F) * a0 + q4_from_nibble((byte >> 4) & 0x0F) * a1;
            }
        }
    };
}

define_avx512_int8_impl!(
    vnni,
    "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni",
    ternary_i8_cols_avx512_vnni,
    q4_i8_cols_avx512_vnni,
    ternary_i8_strip_vnni,
    ternary_i8_tile16_vnni,
    q4_i8_strip_vnni,
    q4_i8_tile16_vnni,
    ternary_i8_gemm_avx512_vnni,
    ternary_i8_panel_mr_vnni,
    ternary_i8_range_mr_vnni,
    q4_i8_gemm_avx512_vnni,
    q4_i8_panel_mr_vnni,
    q4_i8_range_mr_vnni,
    q4_i8_range_row_vnni,
    q4_pair_range_vnni
);

define_avx512_int8_impl!(
    bw,
    "avx512f,avx512bw,avx512vl,avx512dq",
    ternary_i8_cols_avx512_bw,
    q4_i8_cols_avx512_bw,
    ternary_i8_strip_bw,
    ternary_i8_tile16_bw,
    q4_i8_strip_bw,
    q4_i8_tile16_bw,
    ternary_i8_gemm_avx512_bw,
    ternary_i8_panel_mr_bw,
    ternary_i8_range_mr_bw,
    q4_i8_gemm_avx512_bw,
    q4_i8_panel_mr_bw,
    q4_i8_range_mr_bw,
    q4_i8_range_row_bw,
    q4_pair_range_bw
);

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
    let base = q * n + j_start;
    for (jj, slot) in acc.iter_mut().enumerate() {
        let byte = data[base + jj];
        *slot += tern_from_2bit((byte >> (2 * pos)) & 0b11) * a;
    }
}

#[inline]
fn scalar_q4_step(xq: &[i8], data: &[u8], acc: &mut [i32], j_start: usize, n: usize, t: usize) {
    let pair = t / 2;
    let hi = !t.is_multiple_of(2);
    let a = xq[t] as i32;
    let base = pair * n + j_start;
    for (jj, slot) in acc.iter_mut().enumerate() {
        let byte = data[base + jj];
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
