//! Microbenchmark for single-token decode (`m = 1`) quantized matmul.
//!
//! Usage:
//!   cargo run --release -p bitllm-quantization --example decode_matmul_bench
//!   BITTY_FORCE_SCALAR=1 cargo run --release -p bitllm-quantization --example decode_matmul_bench

use bitllm_quantization::q4::quantize_q4_grouped;
use bitllm_quantization::qmatmul::{
    fused_q4_int8_matmul, fused_q4_matmul, fused_ternary_int8_matmul, fused_ternary_matmul,
};
use bitllm_quantization::ternary::quantize_grouped_with_outliers;
use bitllm_tensor::simd::f32_matmul;
use bitllm_tensor::Tensor;
use std::hint::black_box;
use std::time::Instant;

fn time_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn main() {
    // Decode GEMV shapes: small hidden, SmolLM2-135M projections, and square
    // LLM-class widths where packed-weight bandwidth dominates.
    let shapes = [
        (1usize, 256usize, 256usize),
        (1, 576, 576),
        (1, 576, 1536),
        (1, 1024, 1024),
        (1, 2048, 2048),
        (1, 4096, 4096),
    ];
    let threads = rayon::current_num_threads();
    let scalar = std::env::var_os("BITTY_FORCE_SCALAR").is_some();
    println!("rayon threads: {threads}");
    println!(
        "kernels: {}",
        if scalar {
            "scalar (BITTY_FORCE_SCALAR)"
        } else {
            "AVX2 when available"
        }
    );
    println!(
        "{:<28} {:>6} {:>6} {:>6} {:>12}",
        "kernel", "m", "k", "n", "ms/iter"
    );

    for &(m, k, n) in &shapes {
        let weight: Vec<f32> = (0..n * k)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let w_tensor = Tensor::from_slice(&weight, &[n, k]);
        let input: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 15.0)
            .collect();
        let mut out = vec![0.0f32; m * n];
        let iters = if k <= 576 {
            80
        } else if k <= 2048 {
            40
        } else {
            12
        };

        let ms = time_ms(iters, || {
            f32_matmul(&input, &weight, &mut out, m, k, n);
            black_box(&out);
        });
        println!("{:<28} {:>6} {:>6} {:>6} {:>12.3}", "fp32", m, k, n, ms);

        let w_tern = quantize_grouped_with_outliers(&w_tensor, 0.0, 64);
        let ms = time_ms(iters, || {
            fused_ternary_matmul(&input, &w_tern, &mut out, m, k, n);
            black_box(&out);
        });
        println!(
            "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
            "ternary_f32_grouped", m, k, n, ms
        );

        let ms = time_ms(iters, || {
            fused_ternary_int8_matmul(&input, &w_tern, &mut out, m, k, n);
            black_box(&out);
        });
        println!(
            "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
            "ternary_int8_grouped", m, k, n, ms
        );

        let w_q4 = quantize_q4_grouped(&w_tensor, 64);
        let ms = time_ms(iters, || {
            fused_q4_matmul(&input, &w_q4, &mut out, m, k, n);
            black_box(&out);
        });
        println!(
            "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
            "q4_f32_grouped", m, k, n, ms
        );

        let ms = time_ms(iters, || {
            fused_q4_int8_matmul(&input, &w_q4, &mut out, m, k, n);
            black_box(&out);
        });
        println!(
            "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
            "q4_int8_grouped", m, k, n, ms
        );

        if m == 1 && k >= 2048 {
            let m_pref = 32usize;
            let input_pref: Vec<f32> = (0..m_pref * k)
                .map(|i| ((i * 7 % 31) as f32 - 15.0) / 15.0)
                .collect();
            let mut out_pref = vec![0.0f32; m_pref * n];
            let pref_iters = if k <= 2048 { 8 } else { 3 };
            let ms = time_ms(pref_iters, || {
                fused_ternary_matmul(&input_pref, &w_tern, &mut out_pref, m_pref, k, n);
                black_box(&out_pref);
            });
            println!(
                "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
                "ternary_f32_prefill", m_pref, k, n, ms
            );
            let ms = time_ms(pref_iters, || {
                fused_q4_matmul(&input_pref, &w_q4, &mut out_pref, m_pref, k, n);
                black_box(&out_pref);
            });
            println!(
                "{:<28} {:>6} {:>6} {:>6} {:>12.3}",
                "q4_f32_prefill", m_pref, k, n, ms
            );
        }
        println!();
    }
}
