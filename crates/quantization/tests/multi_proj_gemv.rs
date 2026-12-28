//! Regression tests for register-blocked INT8 GEMV kernels, shared single-row
//! INT8 activation quantization, and co-scheduled multi-projection dispatch.

use bitllm_quantization::simd::{set_force_int8_novnni, with_simd_backend, SimdBackend};
use bitllm_quantization::{
    fused_q4_int8_matmul, fused_q4_int8_matmul_multi, fused_q4_matmul, fused_q4_matmul_multi,
    fused_ternary_int8_matmul, fused_ternary_int8_matmul_multi, fused_ternary_matmul,
    fused_ternary_matmul_multi, quantize_q4_grouped_with_threshold, quantize_ternary_with_config,
    QuantConfig, QuantizedTensor,
};
use bitllm_tensor::Tensor;

fn det_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            (bits - 0.5) * 2.4
        })
        .collect()
}

fn make_ternary(n: usize, k: usize, gs: usize, seed: u64) -> QuantizedTensor {
    let w = Tensor::from_slice(&det_vec(n * k, seed), &[n, k]);
    let mut cfg = QuantConfig::ternary();
    cfg.group_size = gs;
    quantize_ternary_with_config(&w, &cfg)
}

fn make_q4(n: usize, k: usize, gs: usize, seed: u64) -> QuantizedTensor {
    let w = Tensor::from_slice(&det_vec(n * k, seed), &[n, k]);
    quantize_q4_grouped_with_threshold(&w, gs, 0.0)
}

#[test]
fn ternary_int8_multi_matches_individual_across_shapes_and_backends() {
    // Cover GQA-like asymmetric widths, non-64/32/16-aligned tails, and odd k.
    let cases: &[(usize, &[usize], usize, usize)] = &[
        (1, &[256, 64, 64], 128, 0),
        (1, &[13, 37, 65, 130], 77, 0),
        (1, &[192, 192], 96, 32),
        (1, &[71, 29], 67, 16),
        (4, &[128, 64, 64], 64, 0),
        (3, &[45, 73], 51, 32),
    ];

    for &(m, ns, k, gs) in cases {
        let input = det_vec(m * k, 100 + k as u64);
        let weights: Vec<QuantizedTensor> = ns
            .iter()
            .enumerate()
            .map(|(idx, &n)| make_ternary(n, k, gs, 1000 + idx as u64 * 97 + n as u64))
            .collect();

        // Reference: individual calls on current default backend
        let refs: Vec<Vec<f32>> = weights
            .iter()
            .map(|w| {
                let n = w.shape[0];
                let mut out = vec![0.0f32; m * n];
                fused_ternary_int8_matmul(&input, w, &mut out, m, k, n);
                out
            })
            .collect();

        // Multi-projection call on current backend
        let mut outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; m * n]).collect();
        {
            let mut projs: Vec<(&QuantizedTensor, &mut [f32])> = weights
                .iter()
                .zip(outs.iter_mut())
                .map(|(w, o)| (w, o.as_mut_slice()))
                .collect();
            fused_ternary_int8_matmul_multi(&input, &mut projs, m, k);
        }

        for (p, (got, exp)) in outs.iter().zip(refs.iter()).enumerate() {
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5,
                    "ternary int8 multi mismatch m={m} k={k} gs={gs} proj={p} idx={i}: got={g} exp={e}"
                );
            }
        }

        // Also verify FP32 multi matches individual for m == 1
        if m == 1 {
            let fp_refs: Vec<Vec<f32>> = weights
                .iter()
                .map(|w| {
                    let n = w.shape[0];
                    let mut out = vec![0.0f32; n];
                    fused_ternary_matmul(&input, w, &mut out, 1, k, n);
                    out
                })
                .collect();
            let mut fp_outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; n]).collect();
            {
                let mut projs: Vec<(&QuantizedTensor, &mut [f32])> = weights
                    .iter()
                    .zip(fp_outs.iter_mut())
                    .map(|(w, o)| (w, o.as_mut_slice()))
                    .collect();
                fused_ternary_matmul_multi(&input, &mut projs, 1, k);
            }
            for (p, (got, exp)) in fp_outs.iter().zip(fp_refs.iter()).enumerate() {
                for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-4,
                        "ternary f32 multi mismatch k={k} gs={gs} proj={p} idx={i}: got={g} exp={e}"
                    );
                }
            }
        }
    }
}

#[test]
fn q4_int8_multi_matches_individual_and_scalar() {
    let cases: &[(usize, &[usize], usize, usize)] = &[
        (1, &[128, 64, 64], 128, 64),
        (1, &[19, 65, 33], 75, 32),
        (4, &[96, 96], 64, 32),
    ];

    for &(m, ns, k, gs) in cases {
        let input = det_vec(m * k, 500 + k as u64);
        let weights: Vec<QuantizedTensor> = ns
            .iter()
            .enumerate()
            .map(|(idx, &n)| make_q4(n, k, gs, 2000 + idx as u64 * 53 + n as u64))
            .collect();

        let refs: Vec<Vec<f32>> = weights
            .iter()
            .map(|w| {
                let n = w.shape[0];
                let mut out = vec![0.0f32; m * n];
                fused_q4_int8_matmul(&input, w, &mut out, m, k, n);
                out
            })
            .collect();

        let mut outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; m * n]).collect();
        {
            let mut projs: Vec<(&QuantizedTensor, &mut [f32])> = weights
                .iter()
                .zip(outs.iter_mut())
                .map(|(w, o)| (w, o.as_mut_slice()))
                .collect();
            fused_q4_int8_matmul_multi(&input, &mut projs, m, k);
        }

        for (p, (got, exp)) in outs.iter().zip(refs.iter()).enumerate() {
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4,
                    "q4 int8 multi mismatch m={m} k={k} gs={gs} proj={p} idx={i}: got={g} exp={e}"
                );
            }
        }

        if m == 1 {
            let fp_refs: Vec<Vec<f32>> = weights
                .iter()
                .map(|w| {
                    let n = w.shape[0];
                    let mut out = vec![0.0f32; n];
                    fused_q4_matmul(&input, w, &mut out, 1, k, n);
                    out
                })
                .collect();
            let mut fp_outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0f32; n]).collect();
            {
                let mut projs: Vec<(&QuantizedTensor, &mut [f32])> = weights
                    .iter()
                    .zip(fp_outs.iter_mut())
                    .map(|(w, o)| (w, o.as_mut_slice()))
                    .collect();
                fused_q4_matmul_multi(&input, &mut projs, 1, k);
            }
            for (p, (got, exp)) in fp_outs.iter().zip(fp_refs.iter()).enumerate() {
                for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-4,
                        "q4 f32 multi mismatch k={k} gs={gs} proj={p} idx={i}: got={g} exp={e}"
                    );
                }
            }
        }
    }
}

#[test]
fn streaming_int8_kernels_match_scalar_across_large_and_edge_dims() {
    // Test dimensions that span > STRIP_W (2048), exact multiples of 64/32/16,
    // and odd tails across every available x86_64/scalar backend.
    let shapes: &[(usize, usize, usize)] =
        &[(2113, 131, 0), (135, 67, 32), (64, 256, 0), (33, 17, 16)];

    for &(n, k, gs) in shapes {
        let input = det_vec(k, 777 + n as u64);
        let wt = make_ternary(n, k, gs, 888 + n as u64);
        let wq = make_q4(n, k, gs.max(16), 999 + n as u64);

        let mut ref_t = vec![0.0f32; n];
        let mut ref_q = vec![0.0f32; n];
        with_simd_backend(SimdBackend::Scalar, || {
            fused_ternary_int8_matmul(&input, &wt, &mut ref_t, 1, k, n);
            fused_q4_int8_matmul(&input, &wq, &mut ref_q, 1, k, n);
        });

        for backend in bitllm_quantization::available_simd_backends() {
            let mut got_t = vec![0.0f32; n];
            let mut got_q = vec![0.0f32; n];
            with_simd_backend(backend, || {
                fused_ternary_int8_matmul(&input, &wt, &mut got_t, 1, k, n);
                fused_q4_int8_matmul(&input, &wq, &mut got_q, 1, k, n);
            });
            for i in 0..n {
                assert!(
                    (got_t[i] - ref_t[i]).abs() <= 1e-4,
                    "ternary backend={backend:?} n={n} k={k} gs={gs} i={i}: got={} ref={}",
                    got_t[i],
                    ref_t[i]
                );
                assert!(
                    (got_q[i] - ref_q[i]).abs() <= 1e-4,
                    "q4 backend={backend:?} n={n} k={k} gs={gs} i={i}: got={} ref={}",
                    got_q[i],
                    ref_q[i]
                );
            }
        }

        // Also test AVX-512BW (non-VNNI) explicitly when AVX-512 is present.
        #[cfg(target_arch = "x86_64")]
        if bitllm_quantization::simd::cpu_has_avx512() {
            set_force_int8_novnni(true);
            let mut got_t = vec![0.0f32; n];
            let mut got_q = vec![0.0f32; n];
            with_simd_backend(SimdBackend::Avx512, || {
                fused_ternary_int8_matmul(&input, &wt, &mut got_t, 1, k, n);
                fused_q4_int8_matmul(&input, &wq, &mut got_q, 1, k, n);
            });
            set_force_int8_novnni(false);
            for i in 0..n {
                assert!(
                    (got_t[i] - ref_t[i]).abs() <= 1e-4,
                    "ternary avx512-bw n={n} k={k} i={i}: got={} ref={}",
                    got_t[i],
                    ref_t[i]
                );
                assert!(
                    (got_q[i] - ref_q[i]).abs() <= 1e-4,
                    "q4 avx512-bw n={n} k={k} i={i}: got={} ref={}",
                    got_q[i],
                    ref_q[i]
                );
            }
        }
    }
}
