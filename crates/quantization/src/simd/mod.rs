//! SIMD quantized decode and prefill kernels.
//!
//! On x86_64, AVX-512 or AVX2+FMA implementations unpack chunk-major
//! ternary/Q4 weights across consecutive output columns and accumulate with
//! vector FMAs (f32) or integer MACs (A8). On aarch64 the same work uses
//! NEON. Multi-token prefill (`m > 1`) unpacks each weight panel once and
//! reuses it across a block of activation rows. Other targets, and CPUs
//! without a supported SIMD backend, keep the scalar LUT kernels in
//! [`crate::qmatmul`].
//!
//! Dispatch: `x86_64` INT8 is `AVX-512 VNNI → AVX-512BW → AVX2 → scalar`;
//! f32 stays `AVX-512 → AVX2+FMA → scalar`. `aarch64` INT8 is
//! `NEON dotprod → NEON → scalar`. See [`simd_backend`] and `BITTY_SIMD_BACKEND`.

mod backend;
mod int8;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_int8;
#[cfg(target_arch = "x86_64")]
mod avx2_lut;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod avx512_int8;
#[cfg(target_arch = "x86_64")]
mod avx512_lut;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_int8;
#[cfg(target_arch = "aarch64")]
mod neon_lut;

pub use backend::{
    auto_simd_backend, available_simd_backends, avx2_enabled, avx512_enabled, avx512_int8_use_vnni,
    avx512_lut_use_vbmi_vnni, cpu_has_avx2_fma, cpu_has_avx512, cpu_has_avx512vbmi,
    cpu_has_avx512vnni, cpu_has_neon, cpu_has_neon_dotprod, neon_enabled, neon_int8_use_dotprod,
    set_backend_override, set_force_int8_nodotprod, set_force_int8_novnni, set_force_scalar,
    simd_backend, simd_backend_name, simd_col_align, simd_kernels_enabled, with_scalar_kernels,
    with_simd_backend, SimdBackend,
};
pub(crate) use int8::write_ternary_i8_scales;
pub use int8::{
    q4_i8_cols_scalar, q4_i8_gemm_scalar, ternary_i8_cols_scalar, ternary_i8_gemm_scalar, Q4_ZP,
    TERNARY_ZP,
};

/// Decode a 2-bit packed ternary field: `01 → +1`, `00 → −1`, `10`/`11 → 0`.
#[inline(always)]
pub(crate) fn tern_from_2bit(v: u8) -> i32 {
    match v {
        0b01 => 1,
        0b00 => -1,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ScaleMode {
    Single,
    PerNeuron,
    Grouped,
    GroupedShared,
}

#[inline]
pub(crate) fn ternary_scale_mode(
    weight: &crate::scheme::QuantizedTensor,
    n: usize,
    k: usize,
) -> ScaleMode {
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

/// Decode a Q4 nibble to a signed level in `[-7, 7]`.
#[inline(always)]
pub(crate) fn q4_from_nibble(v: u8) -> i32 {
    crate::q4::q4_decode_nibble(v)
}

macro_rules! dispatch_cols {
    ($name:ident, $($arg:ident : $ty:ty),+) => {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name($($arg: $ty),+) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                if avx512::$name($($arg),+) {
                    return true;
                }
                if avx2::$name($($arg),+) {
                    return true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if neon::$name($($arg),+) {
                    return true;
                }
            }
            false
        }
    };
}

macro_rules! dispatch_gemm {
    ($name:ident, $($arg:ident : $ty:ty),+) => {
        pub(crate) fn $name($($arg: $ty),+) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                if avx512::$name($($arg),+) {
                    return true;
                }
                if avx2::$name($($arg),+) {
                    return true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if neon::$name($($arg),+) {
                    return true;
                }
            }
            false
        }
    };
}

dispatch_cols!(
    ternary_f32_cols,
    in_row: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize
);
/// Column-range ternary A8 matmul. Tries AVX-512 / AVX2 / NEON INT8 kernels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ternary_i8_cols(
    xq: &[i8],
    act_scale: f32,
    weight: &crate::scheme::QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_int8::ternary_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
        if avx2_int8::ternary_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_int8::ternary_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
    }
    false
}
dispatch_cols!(
    q4_f32_cols,
    in_row: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize
);
/// Column-range Q4 A8 matmul. `act_scale` is `127 / max(|x|)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4_i8_cols(
    xq: &[i8],
    act_scale: f32,
    weight: &crate::scheme::QuantizedTensor,
    out_chunk: &mut [f32],
    j_start: usize,
    j_end: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_int8::q4_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
        if avx2_int8::q4_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_int8::q4_i8_cols(xq, act_scale, weight, out_chunk, j_start, j_end, k, n) {
            return true;
        }
    }
    false
}

dispatch_gemm!(
    ternary_f32_gemm,
    input: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize
);
pub(crate) fn ternary_i8_gemm(
    xq: &[i8],
    act_scales: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_int8::ternary_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
        if avx2_int8::ternary_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_int8::ternary_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
    }
    false
}
dispatch_gemm!(
    q4_f32_gemm,
    input: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize
);
pub(crate) fn q4_i8_gemm(
    xq: &[i8],
    act_scales: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_int8::q4_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
        if avx2_int8::q4_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_int8::q4_i8_gemm(xq, act_scales, weight, out, m, k, n) {
            return true;
        }
    }
    false
}

/// Dispatch one prepacked LUT tile (`m == 1`) to AVX-512 / AVX2 / NEON.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lut_tile_m1(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scale: f32,
    weight: &crate::scheme::QuantizedTensor,
    packed: &crate::lut::LutPrepacked,
    out_tile: &mut [f32],
    tile_idx: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_lut::lut_tile_m1(
            luts_vbmi,
            luts_signed,
            act_scale,
            weight,
            packed,
            out_tile,
            tile_idx,
        ) {
            return true;
        }
        if let Some(ls) = luts_signed {
            if avx2_lut::lut_tile_m1(ls, act_scale, weight, packed, out_tile, tile_idx) {
                return true;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = luts_vbmi;
        if let Some(ls) = luts_signed {
            if neon_lut::lut_tile_m1(ls, act_scale, weight, packed, out_tile, tile_idx) {
                return true;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (
        luts_vbmi,
        luts_signed,
        act_scale,
        weight,
        packed,
        out_tile,
        tile_idx,
    );
    false
}

/// Dispatch one prepacked LUT tile (`m > 1`) to AVX-512 / AVX2 / NEON.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lut_tile_multi_m(
    luts_vbmi: Option<&[u8]>,
    luts_signed: Option<&[i8]>,
    act_scales: &[f32],
    weight: &crate::scheme::QuantizedTensor,
    packed: &crate::lut::LutPrepacked,
    out: &mut [f32],
    m: usize,
    n: usize,
    tile_idx: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_lut::lut_tile_multi_m(
            luts_vbmi,
            luts_signed,
            act_scales,
            weight,
            packed,
            out,
            m,
            n,
            tile_idx,
        ) {
            return true;
        }
        if let Some(ls) = luts_signed {
            if avx2_lut::lut_tile_multi_m(ls, act_scales, weight, packed, out, m, n, tile_idx) {
                return true;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = luts_vbmi;
        if let Some(ls) = luts_signed {
            if neon_lut::lut_tile_multi_m(ls, act_scales, weight, packed, out, m, n, tile_idx) {
                return true;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (
        luts_vbmi,
        luts_signed,
        act_scales,
        weight,
        packed,
        out,
        m,
        n,
        tile_idx,
    );
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4::quantize_q4_grouped;
    use crate::qmatmul::{
        fused_q4_int8_matmul, fused_q4_matmul, fused_ternary_int8_matmul, fused_ternary_matmul,
    };
    use crate::scheme::{QuantConfig, ScaleMode};
    use crate::ternary::{
        quantize_grouped_with_outliers_threshold_and_scale, quantize_per_neuron_with_threshold,
        quantize_ternary_with_config,
    };
    use bitllm_tensor::Tensor;

    fn patterned(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
                (x / 10000.0 - 0.5) * scale
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn run_pair(
        input: &[f32],
        weight: &crate::scheme::QuantizedTensor,
        m: usize,
        k: usize,
        n: usize,
        a8: bool,
        q4: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut scalar = vec![0.0f32; m * n];
        let mut simd = vec![0.0f32; m * n];
        with_scalar_kernels(|| {
            if q4 {
                if a8 {
                    fused_q4_int8_matmul(input, weight, &mut scalar, m, k, n);
                } else {
                    fused_q4_matmul(input, weight, &mut scalar, m, k, n);
                }
            } else if a8 {
                fused_ternary_int8_matmul(input, weight, &mut scalar, m, k, n);
            } else {
                fused_ternary_matmul(input, weight, &mut scalar, m, k, n);
            }
        });
        if q4 {
            if a8 {
                fused_q4_int8_matmul(input, weight, &mut simd, m, k, n);
            } else {
                fused_q4_matmul(input, weight, &mut simd, m, k, n);
            }
        } else if a8 {
            fused_ternary_int8_matmul(input, weight, &mut simd, m, k, n);
        } else {
            fused_ternary_matmul(input, weight, &mut simd, m, k, n);
        }
        (scalar, simd)
    }

    fn assert_close(scalar: &[f32], simd: &[f32], a8: bool, label: &str) {
        if a8 {
            for (i, (s, v)) in scalar.iter().zip(simd).enumerate() {
                assert_eq!(
                    s.to_bits(),
                    v.to_bits(),
                    "{label}: A8 mismatch at {i}: scalar {s} simd {v}"
                );
            }
            return;
        }
        let scale = scalar
            .iter()
            .chain(simd)
            .map(|v| v.abs())
            .fold(1.0f32, f32::max);
        let tol = 1e-4 * scale;
        let diff = max_abs_diff(scalar, simd);
        assert!(
            diff <= tol,
            "{label}: max abs diff {diff} exceeds tol {tol} (scale {scale})"
        );
    }

    fn for_each_simd_backend(mut f: impl FnMut(SimdBackend)) {
        for backend in available_simd_backends() {
            if backend == SimdBackend::Scalar {
                continue;
            }
            with_simd_backend(backend, || f(backend));
        }
        // Also exercise the AVX-512BW INT8 path when VNNI is present.
        #[cfg(target_arch = "x86_64")]
        if cpu_has_avx512() {
            with_simd_backend(SimdBackend::Avx512, || {
                set_force_int8_novnni(true);
                f(SimdBackend::Avx512);
                set_force_int8_novnni(false);
            });
        }
    }

    #[test]
    fn simd_matches_scalar_ternary_and_q4_odd_shapes() {
        let shapes = [
            (1usize, 1usize, 1usize),
            (1, 3, 5),
            (1, 4, 7),
            (1, 7, 8),
            (1, 8, 9),
            (1, 15, 16),
            (1, 16, 17),
            (1, 31, 31),
            (1, 32, 33),
            (1, 33, 32),
            (1, 63, 65),
            (1, 64, 63),
            (2, 17, 19),
            (3, 48, 40),
            (4, 65, 7),
            (5, 9, 11),
            (7, 13, 15),
            (8, 31, 33),
            (13, 17, 19),
            (17, 33, 7),
            (33, 8, 9),
            (64, 65, 63),
        ];
        for_each_simd_backend(|backend| {
            for &(m, k, n) in &shapes {
                let w = Tensor::from_slice(&patterned(n * k, 11, 2.0), &[n, k]);
                let input = patterned(m * k, 29, 1.5);

                for gs in [0usize, 4, 8, 16, 32, 64] {
                    let cfg = if gs == 0 {
                        QuantConfig::ternary().without_a8()
                    } else {
                        QuantConfig::ternary_grouped(gs).without_a8()
                    };
                    let wq = quantize_ternary_with_config(&w, &cfg);
                    for a8 in [false, true] {
                        let (s, v) = run_pair(&input, &wq, m, k, n, a8, false);
                        assert_close(
                            &s,
                            &v,
                            a8,
                            &format!(
                                "{} ternary m={m} k={k} n={n} gs={gs} a8={a8}",
                                backend.as_str()
                            ),
                        );
                    }
                }

                for gs in [2usize, 4, 6, 8, 16, 32, 64] {
                    let wq = quantize_q4_grouped(&w, gs);
                    for a8 in [false, true] {
                        let (s, v) = run_pair(&input, &wq, m, k, n, a8, true);
                        assert_close(
                            &s,
                            &v,
                            a8,
                            &format!("{} q4 m={m} k={k} n={n} gs={gs} a8={a8}", backend.as_str()),
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn simd_matches_scalar_bitnet_and_per_neuron() {
        let k = 67;
        let n = 35;
        let w = Tensor::from_slice(&patterned(n * k, 3, 3.0), &[n, k]);
        let bitnet =
            quantize_ternary_with_config(&w, &QuantConfig::ternary_bitnet_grouped(16).without_a8());
        let per = quantize_per_neuron_with_threshold(&w, 0.0, 0.0);
        for_each_simd_backend(|backend| {
            for m in [1usize, 2, 5, 8, 13, 17] {
                let input = patterned(m * k, 5, 2.0);
                for a8 in [false, true] {
                    let (s, v) = run_pair(&input, &bitnet, m, k, n, a8, false);
                    assert_close(
                        &s,
                        &v,
                        a8,
                        &format!("{} bitnet m={m} a8={a8}", backend.as_str()),
                    );
                    let (s, v) = run_pair(&input, &per, m, k, n, a8, false);
                    assert_close(
                        &s,
                        &v,
                        a8,
                        &format!("{} per-neuron m={m} a8={a8}", backend.as_str()),
                    );
                }
            }
        });
    }

    #[test]
    fn simd_matches_scalar_extreme_values() {
        let m = 7;
        let k = 24;
        let n = 18;
        let mut weights = vec![0.0f32; n * k];
        for (i, w) in weights.iter_mut().enumerate() {
            *w = match i % 6 {
                0 => 0.0,
                1 => 1e-8,
                2 => -1e-8,
                3 => 50.0,
                4 => -50.0,
                _ => 0.25,
            };
        }
        let w = Tensor::from_slice(&weights, &[n, k]);
        let mut input = patterned(m * k, 9, 1.0);
        input[0] = 0.0;
        input[1] = -0.0;
        input[2] = 1e-6;
        input[3] = -1e-6;
        input[4] = 80.0;
        input[5] = -80.0;

        let tern =
            quantize_grouped_with_outliers_threshold_and_scale(&w, 0.0, 8, 0.5, ScaleMode::MeanAbs);
        let q4 = quantize_q4_grouped(&w, 8);
        for_each_simd_backend(|backend| {
            for a8 in [false, true] {
                let (s, v) = run_pair(&input, &tern, m, k, n, a8, false);
                assert_close(
                    &s,
                    &v,
                    a8,
                    &format!("{} extreme ternary a8={a8}", backend.as_str()),
                );
            }
            for a8 in [false, true] {
                let (s, v) = run_pair(&input, &q4, m, k, n, a8, true);
                assert_close(
                    &s,
                    &v,
                    a8,
                    &format!("{} extreme q4 a8={a8}", backend.as_str()),
                );
            }
        });
    }

    #[test]
    fn simd_matches_scalar_grouped_shared_scales() {
        for_each_simd_backend(|backend| {
            for &(m, k, n, gs) in &[
                (1usize, 24usize, 16usize, 8usize),
                (2, 64, 35, 16),
                (5, 48, 18, 32),
                (13, 67, 35, 8),
                (17, 64, 16, 16),
            ] {
                let w = Tensor::from_slice(&patterned(n * k, 17, 2.5), &[n, k]);
                let mut wq = quantize_ternary_with_config(&w, &QuantConfig::ternary_grouped(gs));
                let num_groups = k.div_ceil(gs);
                assert_eq!(wq.scales.len(), n * num_groups);
                wq.scales = (0..num_groups)
                    .map(|g| {
                        (0..n)
                            .map(|j| wq.scales[j * num_groups + g])
                            .fold(0.0f32, f32::max)
                    })
                    .collect();
                let input = patterned(m * k, 23, 1.5);
                for a8 in [false, true] {
                    let (s, v) = run_pair(&input, &wq, m, k, n, a8, false);
                    let scale = s
                        .iter()
                        .chain(v.iter())
                        .map(|x| x.abs())
                        .fold(1.0f32, f32::max);
                    let tol = 1e-6 * scale;
                    for (i, (a, b)) in s.iter().zip(v.iter()).enumerate() {
                        assert!(
                            (a - b).abs() <= tol,
                            "{} grouped shared m={m} k={k} n={n} gs={gs} a8={a8} idx={i}: scalar {a} simd {b}",
                            backend.as_str()
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn simd_zero_input_is_zero() {
        let k = 32;
        let n = 16;
        let w = Tensor::from_slice(&patterned(n * k, 1, 1.0), &[n, k]);
        let tern = quantize_ternary_with_config(&w, &QuantConfig::ternary_grouped(8));
        let q4 = quantize_q4_grouped(&w, 8);
        for_each_simd_backend(|backend| {
            for m in [1usize, 4, 13] {
                let input = vec![0.0f32; m * k];
                for a8 in [false, true] {
                    let (s, v) = run_pair(&input, &tern, m, k, n, a8, false);
                    assert_close(
                        &s,
                        &v,
                        a8,
                        &format!("{} zero ternary m={m}", backend.as_str()),
                    );
                    assert!(v.iter().all(|x| *x == 0.0));
                    let (s, v) = run_pair(&input, &q4, m, k, n, a8, true);
                    assert_close(&s, &v, a8, &format!("{} zero q4 m={m}", backend.as_str()));
                    assert!(v.iter().all(|x| *x == 0.0));
                }
            }
        });
    }

    #[test]
    fn backend_name_is_nonempty() {
        assert!(!simd_backend_name().is_empty());
        assert!(available_simd_backends().contains(&SimdBackend::Scalar));
    }

    #[test]
    fn int8_backends_match_scalar_integer_dots() {
        let m = 5;
        let k = 67;
        let n = 35;
        let w = Tensor::from_slice(&patterned(n * k, 41, 2.0), &[n, k]);
        let tern = quantize_ternary_with_config(&w, &QuantConfig::ternary_grouped(8));
        let q4 = quantize_q4_grouped(&w, 8);
        let input = patterned(m * k, 7, 1.7);
        for_each_simd_backend(|backend| {
            let (s, v) = run_pair(&input, &tern, m, k, n, true, false);
            assert_close(
                &s,
                &v,
                true,
                &format!("{} ternary int8 integer parity", backend.as_str()),
            );
            let (s, v) = run_pair(&input, &q4, m, k, n, true, true);
            assert_close(
                &s,
                &v,
                true,
                &format!("{} q4 int8 integer parity", backend.as_str()),
            );
        });
        // AVX-512BW (non-VNNI) INT8 path.
        #[cfg(target_arch = "x86_64")]
        if cpu_has_avx512() {
            with_simd_backend(SimdBackend::Avx512, || {
                set_force_int8_novnni(true);
                let (s, v) = run_pair(&input, &tern, m, k, n, true, false);
                assert_close(&s, &v, true, "avx512bw ternary int8");
                let (s, v) = run_pair(&input, &q4, m, k, n, true, true);
                assert_close(&s, &v, true, "avx512bw q4 int8");
                set_force_int8_novnni(false);
            });
        }
    }
}
