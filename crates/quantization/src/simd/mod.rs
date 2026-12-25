//! SIMD quantized decode and prefill kernels.
//!
//! On x86_64, AVX2+FMA implementations unpack chunk-major ternary/Q4 weights
//! across consecutive output columns and accumulate with vector FMAs (f32) or
//! integer MACs (A8). Multi-token prefill (`m > 1`) unpacks each weight panel
//! once and reuses it across a block of activation rows. Other targets, and
//! CPUs without AVX2+FMA, keep the scalar LUT kernels in [`crate::qmatmul`].

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static FORCE_SCALAR: Cell<bool> = const { Cell::new(false) };
}

/// Force the scalar LUT kernels on this thread. Used by parity tests.
#[cfg(test)]
pub fn set_force_scalar(force: bool) {
    FORCE_SCALAR.with(|c| c.set(force));
}

/// True when this CPU can run the AVX2+FMA kernels.
#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn force_scalar_env() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("BITTY_FORCE_SCALAR").is_some())
}

/// True when the AVX2 kernels should run for this call.
///
/// Set `BITTY_FORCE_SCALAR=1` to keep the scalar LUT path (used to compare
/// before/after kernel speed on the same binary).
#[inline]
pub fn avx2_enabled() -> bool {
    #[cfg(test)]
    {
        if FORCE_SCALAR.with(|c| c.get()) {
            return false;
        }
    }
    if force_scalar_env() {
        return false;
    }
    cpu_has_avx2_fma()
}

/// Run `f` with scalar kernels on this thread, then restore the previous flag.
#[cfg(test)]
pub fn with_scalar_kernels<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_SCALAR.with(|c| c.get());
    set_force_scalar(true);
    let out = f();
    set_force_scalar(prev);
    out
}

/// Decode a 2-bit packed ternary field: `01 → +1`, `00 → −1`, `10`/`11 → 0`.
#[inline(always)]
pub(crate) fn tern_from_2bit(v: u8) -> i32 {
    match v {
        0b01 => 1,
        0b00 => -1,
        _ => 0,
    }
}

/// Decode a Q4 nibble to a signed level in `[-7, 7]`.
#[inline(always)]
pub(crate) fn q4_from_nibble(v: u8) -> i32 {
    crate::q4::q4_decode_nibble(v)
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::{
    q4_f32_cols, q4_f32_gemm, q4_i8_cols, q4_i8_gemm, ternary_f32_cols, ternary_f32_gemm,
    ternary_i8_cols, ternary_i8_gemm,
};

/// Column-range ternary f32 kernel. Returns `false` when AVX2 is unavailable
/// so the caller can run the scalar path.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ternary_f32_cols(
    _in_row: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out_chunk: &mut [f32],
    _j_start: usize,
    _j_end: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Column-range ternary A8 kernel.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ternary_i8_cols(
    _xq: &[i32],
    _act_scale: f32,
    _weight: &crate::scheme::QuantizedTensor,
    _out_chunk: &mut [f32],
    _j_start: usize,
    _j_end: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Column-range Q4 f32 kernel.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4_f32_cols(
    _in_row: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out_chunk: &mut [f32],
    _j_start: usize,
    _j_end: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Column-range Q4 A8 kernel.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4_i8_cols(
    _xq: &[i32],
    _act_inv_scale: f32,
    _weight: &crate::scheme::QuantizedTensor,
    _out_chunk: &mut [f32],
    _j_start: usize,
    _j_end: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Multi-row ternary f32 GEMM.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn ternary_f32_gemm(
    _input: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out: &mut [f32],
    _m: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Multi-row ternary A8 GEMM.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn ternary_i8_gemm(
    _xq: &[i32],
    _act_scales: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out: &mut [f32],
    _m: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Multi-row Q4 f32 GEMM.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn q4_f32_gemm(
    _input: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out: &mut [f32],
    _m: usize,
    _k: usize,
    _n: usize,
) -> bool {
    false
}

/// Multi-row Q4 A8 GEMM.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn q4_i8_gemm(
    _xq: &[i32],
    _act_inv_scales: &[f32],
    _weight: &crate::scheme::QuantizedTensor,
    _out: &mut [f32],
    _m: usize,
    _k: usize,
    _n: usize,
) -> bool {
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

    #[test]
    fn avx2_matches_scalar_ternary_and_q4_odd_shapes() {
        if !cpu_has_avx2_fma() {
            return;
        }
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
                        &format!("ternary m={m} k={k} n={n} gs={gs} a8={a8}"),
                    );
                }
            }

            for gs in [2usize, 4, 6, 8, 16, 32, 64] {
                let wq = quantize_q4_grouped(&w, gs);
                for a8 in [false, true] {
                    let (s, v) = run_pair(&input, &wq, m, k, n, a8, true);
                    assert_close(&s, &v, a8, &format!("q4 m={m} k={k} n={n} gs={gs} a8={a8}"));
                }
            }
        }
    }

    #[test]
    fn avx2_matches_scalar_bitnet_and_per_neuron() {
        if !cpu_has_avx2_fma() {
            return;
        }
        let k = 67;
        let n = 35;
        let w = Tensor::from_slice(&patterned(n * k, 3, 3.0), &[n, k]);
        let bitnet =
            quantize_ternary_with_config(&w, &QuantConfig::ternary_bitnet_grouped(16).without_a8());
        let per = quantize_per_neuron_with_threshold(&w, 0.0, 0.0);
        for m in [1usize, 2, 5, 8, 13, 17] {
            let input = patterned(m * k, 5, 2.0);
            for a8 in [false, true] {
                let (s, v) = run_pair(&input, &bitnet, m, k, n, a8, false);
                assert_close(&s, &v, a8, &format!("bitnet m={m} a8={a8}"));
                let (s, v) = run_pair(&input, &per, m, k, n, a8, false);
                assert_close(&s, &v, a8, &format!("per-neuron m={m} a8={a8}"));
            }
        }
    }

    #[test]
    fn avx2_matches_scalar_extreme_values() {
        if !cpu_has_avx2_fma() {
            return;
        }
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
        for a8 in [false, true] {
            let (s, v) = run_pair(&input, &tern, m, k, n, a8, false);
            assert_close(&s, &v, a8, &format!("extreme ternary a8={a8}"));
        }

        let q4 = quantize_q4_grouped(&w, 8);
        for a8 in [false, true] {
            let (s, v) = run_pair(&input, &q4, m, k, n, a8, true);
            assert_close(&s, &v, a8, &format!("extreme q4 a8={a8}"));
        }
    }

    #[test]
    fn avx2_zero_input_is_zero() {
        if !cpu_has_avx2_fma() {
            return;
        }
        let k = 32;
        let n = 16;
        let w = Tensor::from_slice(&patterned(n * k, 1, 1.0), &[n, k]);
        let tern = quantize_ternary_with_config(&w, &QuantConfig::ternary_grouped(8));
        let q4 = quantize_q4_grouped(&w, 8);
        for m in [1usize, 4, 13] {
            let input = vec![0.0f32; m * k];
            for a8 in [false, true] {
                let (s, v) = run_pair(&input, &tern, m, k, n, a8, false);
                assert_close(&s, &v, a8, &format!("zero ternary m={m}"));
                assert!(v.iter().all(|x| *x == 0.0));
                let (s, v) = run_pair(&input, &q4, m, k, n, a8, true);
                assert_close(&s, &v, a8, &format!("zero q4 m={m}"));
                assert!(v.iter().all(|x| *x == 0.0));
            }
        }
    }
}
