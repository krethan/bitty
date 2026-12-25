//! Release-mode QAT / teacher-forward microbenchmark.
//!
//! Uses a synthetic transformer (no downloaded weights) sized to exercise the
//! FP32 teacher path, `Tensor::dot`, and a short STE-QAT loop with eval +
//! resampled windows.
//!
//! ```bash
//! cargo run --release -p bitllm-train --example qat_speed_bench
//! ```

use std::time::Instant;

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::ModelConfig;
use bitllm_runtime::Model;
use bitllm_tensor::{DType, Tensor};
use bitllm_train::{QATConfig, QATLoss, QATModel};

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32 / u32::MAX as f32) * 0.4 - 0.2
        })
        .collect()
}

fn random_model(config: &ModelConfig, seed: u64) -> Model {
    let mut model = Model::new(config.clone());
    let mut s = seed;
    let mut next = |n: usize| {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        fill(n, s)
    };
    let n_emb = model.embedding.weight.num_elements();
    model.embedding.weight = Tensor::from_slice(&next(n_emb), model.embedding.weight.shape());
    let n_head = model.lm_head.weight.num_elements();
    model.lm_head.weight = Tensor::from_slice(&next(n_head), model.lm_head.weight.shape());
    for layer in &mut model.layers {
        for w in [
            &mut layer.attention.q_proj.weight,
            &mut layer.attention.k_proj.weight,
            &mut layer.attention.v_proj.weight,
            &mut layer.attention.o_proj.weight,
            &mut layer.ffn_up.weight,
            &mut layer.ffn_gate.weight,
            &mut layer.ffn_down.weight,
        ] {
            *w = Tensor::from_slice(&next(w.num_elements()), w.shape());
        }
        let n_an = layer.attn_norm.weight.num_elements();
        layer.attn_norm.weight =
            Tensor::from_slice(&vec![1.0; n_an], layer.attn_norm.weight.shape());
        let n_fn = layer.ffn_norm.weight.num_elements();
        layer.ffn_norm.weight = Tensor::from_slice(&vec![1.0; n_fn], layer.ffn_norm.weight.shape());
    }
    let n_norm = model.norm.weight.num_elements();
    model.norm.weight = Tensor::from_slice(&vec![1.0; n_norm], model.norm.weight.shape());
    model
}

fn bench_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 4096,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: Some(4),
        intermediate_size: 512,
        max_seq_len: 256,
        ..ModelConfig::tiny_test()
    }
}

fn time_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    // Warmup
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn main() {
    let config = bench_config();
    println!(
        "qat_speed_bench  vocab={} hidden={} layers={} seq=32 windows=8  threads={}",
        config.vocab_size,
        config.hidden_size,
        config.num_layers,
        rayon_threads()
    );

    // --- Tensor::dot microbench (lm_head-backward-like shapes) ---
    let m = 32usize;
    let k = 4096usize;
    let n = 256usize;
    let a = Tensor::from_slice(&fill(m * k, 1), &[m, k]);
    let b = Tensor::from_slice(&fill(k * n, 2), &[k, n]);
    let dot_ms = time_ms(20, || {
        let _ = a.dot(&b).unwrap();
    });
    println!("tensor_dot  [{m},{k}]x[{k},{n}]  {dot_ms:.3} ms/iter");

    let a1 = Tensor::from_slice(&fill(k, 3), &[1, k]);
    let b1 = Tensor::from_slice(&fill(k * n, 4), &[k, n]);
    let dot1_ms = time_ms(50, || {
        let _ = a1.dot(&b1).unwrap();
    });
    println!("tensor_dot  [1,{k}]x[{k},{n}]  {dot1_ms:.3} ms/iter");

    // Correctness of m==1 vs naive GEMM (the fast path is easy to get wrong).
    {
        let got = a1.dot(&b1).unwrap();
        let a_s = a1.as_f32_slice();
        let b_s = b1.as_f32_slice();
        let g = got.as_f32_slice();
        let mut max_err = 0.0f32;
        for j in 0..n {
            let mut acc = 0.0f32;
            for t in 0..k {
                acc += a_s[t] * b_s[t * n + j];
            }
            max_err = max_err.max((g[j] - acc).abs());
        }
        println!("tensor_dot  m=1 max_abs_err vs naive  {max_err:.6e}");
    }

    // --- FP32 teacher forward ---
    let mut teacher = random_model(&config, 7);
    let window: Vec<u32> = (0..32)
        .map(|i| (i * 17) % config.vocab_size as u32)
        .collect();
    let eval_window: Vec<u32> = (0..64)
        .map(|i| (i * 13) % config.vocab_size as u32)
        .collect();
    let teacher_ms = time_ms(10, || {
        teacher.clear_cache();
        let _ = teacher.forward(&window);
    });
    println!("teacher_forward  seq=32  {teacher_ms:.3} ms/iter");
    let teacher_eval_ms = time_ms(8, || {
        teacher.clear_cache();
        let _ = teacher.forward(&eval_window);
    });
    println!("teacher_forward  seq=64  {teacher_eval_ms:.3} ms/iter");

    // --- Linear / f32_matmul via lm_head ---
    let hidden = Tensor::zeros(&[32, config.hidden_size], DType::F32);
    let head_ms = time_ms(20, || {
        let _ = teacher.lm_head.forward(&hidden);
    });
    println!(
        "lm_head_forward  [32,{}]x[{},{}]  {head_ms:.3} ms/iter",
        config.hidden_size, config.vocab_size, config.hidden_size
    );

    // --- Short QAT: fixed windows (teacher logits cached once today) ---
    let windows: Vec<Vec<u32>> = (0..8)
        .map(|w| {
            (0..32)
                .map(|i| ((w * 40 + i * 7) % config.vocab_size) as u32)
                .collect()
        })
        .collect();
    let qat_cfg = QATConfig::new()
        .with_quant(QuantConfig::ternary_grouped(8).without_a8())
        .with_loss(QATLoss::Kl)
        .with_lr(0.01)
        .with_steps(8)
        .with_eval_window(eval_window.clone())
        .with_patience(100_000)
        .with_log_interval(8);
    let mut qat = QATModel::new(random_model(&config, 11), qat_cfg);
    let t0 = Instant::now();
    let _ = qat.train(&windows);
    let fixed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "qat_fixed_windows  8 steps  {fixed_ms:.1} ms  ({:.1} ms/step)",
        fixed_ms / 8.0
    );

    // --- Short QAT: resample from a small corpus (repeated windows likely) ---
    let corpus: Vec<u32> = (0..512)
        .map(|i| (i * 3) % config.vocab_size as u32)
        .collect();
    let qat_cfg = QATConfig::new()
        .with_quant(QuantConfig::ternary_grouped(8).without_a8())
        .with_loss(QATLoss::Kl)
        .with_lr(0.01)
        .with_steps(8)
        .with_eval_window(eval_window)
        .with_patience(100_000)
        .with_resample_corpus(corpus)
        .with_log_interval(8);
    let mut qat = QATModel::new(random_model(&config, 11), qat_cfg);
    let t0 = Instant::now();
    let _ = qat.train(&windows);
    let resample_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "qat_resample  8 steps  {resample_ms:.1} ms  ({:.1} ms/step)",
        resample_ms / 8.0
    );
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}
