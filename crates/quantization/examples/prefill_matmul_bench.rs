//! Microbenchmark for multi-token (`m > 1`) quantized matmul.
//!
//! Usage:
//!   cargo run --release -p bitllm-quantization --example prefill_matmul_bench
//!   BITTY_FORCE_SCALAR=1 cargo run --release -p bitllm-quantization --example prefill_matmul_bench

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
    // Prefill GEMM shapes: small hidden, SmolLM2-135M projections, and square
    // LLM-class widths. `m` covers typical prompt tiles.
    let shapes = [
        (16usize, 256usize, 256usize),
        (32, 256, 256),
        (16, 576, 576),
        (32, 576, 576),
        (16, 576, 1536),
        (32, 576, 1536),
        (64, 576, 1536),
        (16, 1024, 1024),
        (32, 1024, 1024),
        (64, 1024, 1024),
        (16, 2048, 2048),
        (32, 2048, 2048),
        (64, 2048, 2048),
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
        let work = m * k * n;
        let iters = if work <= 16 * 576 * 1536 {
            40
        } else if work <= 32 * 1024 * 1024 {
            16
        } else {
            6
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
        println!();
    }
}
