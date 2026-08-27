use bitllm_quantization::qmatmul::{
    fused_binary_matmul, fused_ternary_matmul, fused_ternary_matmul_direct,
    fused_ternary_matmul_gather,
};
use bitllm_quantization::scheme::QuantConfig;
use bitllm_quantization::ternary::{binary_quantize, ternary_quantize};
use bitllm_runtime::BitLinear;
use bitllm_tensor::simd;
use bitllm_tensor::{DType, Tensor};

#[cfg(feature = "rocm")]
use bitllm_rocm::{GpuBuffer, GpuOps};

use crate::helpers::{
    auto_iters, print_compute_raw, print_throughput_raw, time_iters, BenchmarkResult,
};

fn bench_f32_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    time_iters(iterations, || {
        let _ = a.dot(&b).unwrap();
    })
}

fn bench_f32_matmul_raw(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_t = b.transpose();
    let a_slice = a.as_f32_slice();
    let b_slice = b_t.as_f32_slice();
    let mut out = vec![0.0f32; size * size];
    time_iters(iterations, || {
        simd::f32_matmul(a_slice, b_slice, &mut out, size, size, size);
    })
}

fn bench_ternary_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_q = ternary_quantize(&b);
    let mut out = vec![0.0f32; size * size];
    let input_slice = a.as_f32_slice();
    time_iters(iterations, || {
        fused_ternary_matmul(input_slice, &b_q, &mut out, size, size, size);
    })
}

fn bench_bitlinear_forward(size: usize, iterations: usize) -> BenchmarkResult {
    let w = Tensor::random(&[size, size], DType::F32);
    let bl = BitLinear::quantize(&w, &QuantConfig::ternary());
    let input = Tensor::from_slice(&vec![0.5f32; size], &[1, size]);
    time_iters(iterations, || {
        let _ = bl.forward(&input);
    })
}

fn bench_bitlinear_forward_binary(size: usize, iterations: usize) -> BenchmarkResult {
    let w = Tensor::random(&[size, size], DType::F32);
    let bl = BitLinear::quantize(&w, &QuantConfig::binary());
    let input = Tensor::from_slice(&vec![0.5f32; size], &[1, size]);
    time_iters(iterations, || {
        let _ = bl.forward(&input);
    })
}

fn bench_direct_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_q = ternary_quantize(&b);
    let mut out = vec![0.0f32; size * size];
    let input_slice = a.as_f32_slice();
    time_iters(iterations, || {
        fused_ternary_matmul_direct(input_slice, &b_q, &mut out, size, size, size);
    })
}

fn bench_gather_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_q = ternary_quantize(&b);
    let mut out = vec![0.0f32; size * size];
    let input_slice = a.as_f32_slice();
    time_iters(iterations, || {
        fused_ternary_matmul_gather(input_slice, &b_q, &mut out, size, size, size);
    })
}

fn bench_binary_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_bin = binary_quantize(&b);
    let mut out = vec![0.0f32; size * size];
    let input_slice = a.as_f32_slice();
    time_iters(iterations, || {
        fused_binary_matmul(input_slice, &b_bin, &mut out, size, size, size);
    })
}

#[cfg(feature = "rocm")]
fn bench_gpu_ternary_matmul(size: usize, iterations: usize) -> BenchmarkResult {
    let a = Tensor::random(&[size, size], DType::F32);
    let b = Tensor::random(&[size, size], DType::F32);
    let b_q = ternary_quantize(&b);
    let a_slice = a.as_f32_slice();
    let w_slice = b_q.data.as_slice();

    let a_bytes = unsafe {
        std::slice::from_raw_parts(
            a_slice.as_ptr() as *const u8,
            a_slice.len() * std::mem::size_of::<f32>(),
        )
    };
    let w_bytes = unsafe {
        std::slice::from_raw_parts(
            w_slice.as_ptr() as *const u8,
            w_slice.len() * std::mem::size_of::<u8>(),
        )
    };
    let scales_bytes = unsafe {
        std::slice::from_raw_parts(
            b_q.scales.as_ptr() as *const u8,
            b_q.scales.len() * std::mem::size_of::<f32>(),
        )
    };

    let a_gpu = GpuBuffer::from_host(a_bytes).expect("GPU alloc for input");
    let w_gpu = GpuBuffer::from_host(w_bytes).expect("GPU alloc for weight");
    let scales_gpu = GpuBuffer::new(b_q.scales.len() * 4).expect("GPU alloc for scales");
    scales_gpu.copy_from_host(scales_bytes).expect("H2D scales");
    let out_gpu = GpuBuffer::new(size * size * 4).expect("GPU alloc for output");

    // Warmup
    GpuOps::bit1_matmul(
        &a_gpu,
        &w_gpu,
        &scales_gpu,
        &out_gpu,
        size,
        size,
        size,
        0,
        None,
        None,
    )
    .expect("GPU matmul warmup");

    time_iters(iterations, || {
        GpuOps::bit1_matmul(
            &a_gpu,
            &w_gpu,
            &scales_gpu,
            &out_gpu,
            size,
            size,
            size,
            0,
            None,
            None,
        )
        .expect("GPU matmul");
    })
}

pub fn bench_matmul_suite() {
    println!("\n=== MatMul Benchmark (transformer-relevant sizes) ===");
    println!("  (compute-bound: lower ms = better, GFLOPS = 2*M*N*K / time)\n");

    // Full comparison at moderate sizes — auto-scale iterations
    for &size in &[512, 1024] {
        let n = size * size;
        println!("  {}x{}:", size, size);

        let (iters, _) = auto_iters(|| {
            let _ = bench_f32_matmul(size, 1);
        });

        let avg = bench_f32_matmul(size, iters).mean;
        print_compute_raw(
            &format!("FP32 Tensor::dot ({})", size),
            (size, size, size),
            avg,
        );

        let avg = bench_f32_matmul_raw(size, iters).mean;
        print_compute_raw(
            &format!("FP32 SIMD raw ({})", size),
            (size, size, size),
            avg,
        );

        let avg = bench_ternary_matmul(size, iters).mean;
        print_throughput_raw(
            &format!("Ternary fused_ternary_matmul ({})", size),
            n / 8 + 4,
            avg,
        );

        let avg = bench_direct_matmul(size, iters).mean;
        print_throughput_raw(
            &format!("Direct dot-product ({})", size),
            n / 8 + 4,
            avg,
        );

        let avg = bench_gather_matmul(size, iters).mean;
        print_throughput_raw(
            &format!("Neuron-major gather ({})", size),
            n / 8 + 4,
            avg,
        );

        let avg = bench_binary_matmul(size, iters).mean;
        print_throughput_raw(
            &format!("Binary XNOR+popcount ({})", size),
            n / 16 + 4,
            avg,
        );

        let avg = bench_bitlinear_forward(size, iters).mean;
        print_throughput_raw(
            &format!("BitLinear::forward fused ({})", size),
            n / 8 + 4,
            avg,
        );

        #[cfg(feature = "rocm")]
        {
            let avg = bench_gpu_ternary_matmul(size, iters).mean;
            print_throughput_raw(&format!("GPU ternary_matmul ({})", size), n / 8 + 4, avg);
        }

        println!();
    }

    // Transformer-scale: only practical methods
    println!("  --- Transformer-scale (fused methods only) ---\n");
    for &size in &[2048, 4096, 11008] {
        let n = size * size;
        println!("  {}x{}:", size, size);

        let (iters, _) = auto_iters(|| {
            let _ = bench_bitlinear_forward(size, 1);
        });

        if size <= 2048 {
            let avg = bench_f32_matmul(size, 1).mean;
            print_compute_raw(
                &format!("FP32 Tensor::dot ({})", size),
                (size, size, size),
                avg,
            );
        }

        // Only benchmark ternary variants at 2048 (gather transpose too expensive at 4096+)
        if size <= 2048 {
            let avg = bench_direct_matmul(size, iters).mean;
            print_throughput_raw(
                &format!("Direct dot-product ({})", size),
                n / 8 + 4,
                avg,
            );

            let avg = bench_gather_matmul(size, iters).mean;
            print_throughput_raw(
                &format!("Neuron-major gather ({})", size),
                n / 8 + 4,
                avg,
            );

            let avg = bench_binary_matmul(size, iters).mean;
            print_throughput_raw(
                &format!("Binary XNOR+popcount ({})", size),
                n / 16 + 4,
                avg,
            );
        }

        let avg = bench_bitlinear_forward(size, iters).mean;
        print_throughput_raw(
            &format!("BitLinear::forward fused ({})", size),
            n / 8 + 4,
            avg,
        );

        let avg = bench_bitlinear_forward_binary(size, iters).mean;
        print_throughput_raw(
            &format!("BitLinear::forward binary ({})", size),
            n / 16 + 4,
            avg,
        );

        #[cfg(feature = "rocm")]
        {
            let avg = bench_gpu_ternary_matmul(size, iters).mean;
            print_throughput_raw(&format!("GPU ternary_matmul ({})", size), n / 8 + 4, avg);
        }

        println!();
    }
}
