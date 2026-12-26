//! KV-cache memory footprint and attention / decode latency:
//! FP32 vs Q8, scalar vs AVX2.
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example attention_kv_bench
//! BITTY_FORCE_SCALAR=1 cargo run --release -p bitllm-runtime --example attention_kv_bench
//! ```

use bitllm_quantization::QuantConfig;
use bitllm_runtime::attention::{set_force_scalar, KvCacheDType};
use bitllm_runtime::sdpa::scaled_dot_product_attention_cached;
use bitllm_runtime::{KvCache, Model, ModelConfig};
use bitllm_tensor::Tensor;
use std::time::Instant;

fn smollm2() -> ModelConfig {
    ModelConfig {
        vocab_size: 49152,
        hidden_size: 576,
        num_layers: 30,
        num_heads: 9,
        num_kv_heads: Some(3),
        intermediate_size: 1536,
        max_seq_len: 4096,
        tie_word_embeddings: true,
        ..ModelConfig::tiny_test()
    }
}

fn h1024() -> ModelConfig {
    ModelConfig {
        vocab_size: 4096,
        hidden_size: 1024,
        num_layers: 8,
        num_heads: 16,
        num_kv_heads: Some(16),
        intermediate_size: 4096,
        max_seq_len: 4096,
        ..ModelConfig::tiny_test()
    }
}

fn h2048() -> ModelConfig {
    ModelConfig {
        vocab_size: 4096,
        hidden_size: 2048,
        num_layers: 4,
        num_heads: 16,
        num_kv_heads: Some(16),
        intermediate_size: 8192,
        max_seq_len: 4096,
        ..ModelConfig::tiny_test()
    }
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn patterned(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
            (x / 10000.0 - 0.5) * scale
        })
        .collect()
}

fn fill_model(model: &mut Model) {
    fn fill(t: &mut Tensor, seed: u32, scale: f32) {
        let n = t.num_elements();
        *t = Tensor::from_slice(&patterned(n, seed, scale), t.shape());
    }
    fill(&mut model.embedding.weight, 1, 0.08);
    fill(&mut model.lm_head.weight, 2, 0.08);
    model.norm.weight = Tensor::from_slice(
        &vec![1.0f32; model.config.hidden_size],
        &[model.config.hidden_size],
    );
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let s = 10 + i as u32 * 20;
        fill(&mut layer.attention.q_proj.weight, s, 0.08);
        fill(&mut layer.attention.k_proj.weight, s + 1, 0.08);
        fill(&mut layer.attention.v_proj.weight, s + 2, 0.08);
        fill(&mut layer.attention.o_proj.weight, s + 3, 0.08);
        fill(&mut layer.ffn_up.weight, s + 4, 0.08);
        fill(&mut layer.ffn_gate.weight, s + 5, 0.08);
        fill(&mut layer.ffn_down.weight, s + 6, 0.08);
        layer.attn_norm.weight = Tensor::from_slice(
            &vec![1.0f32; model.config.hidden_size],
            &[model.config.hidden_size],
        );
        layer.ffn_norm.weight = Tensor::from_slice(
            &vec![1.0f32; model.config.hidden_size],
            &[model.config.hidden_size],
        );
    }
}

fn print_memory_table() {
    println!("=== KV-cache memory (MiB, capacity) ===");
    println!(
        "{:<12} {:>8} {:>10} {:>10} {:>8}",
        "shape", "ctx", "fp32", "q8", "ratio"
    );
    for (name, cfg) in [
        ("smollm2", smollm2()),
        ("h1024", h1024()),
        ("h2048", h2048()),
    ] {
        for ctx in [512usize, 2048, 4096] {
            let fp32 = KvCache::new(cfg.num_layers, 1, ctx, cfg.num_kv_heads(), cfg.head_dim());
            let q8 = KvCache::with_dtype(
                cfg.num_layers,
                1,
                ctx,
                cfg.num_kv_heads(),
                cfg.head_dim(),
                KvCacheDType::Q8,
            );
            let ratio = fp32.nbytes() as f64 / q8.nbytes().max(1) as f64;
            println!(
                "{:<12} {:>8} {:>10.2} {:>10.2} {:>7.2}x",
                name,
                ctx,
                mib(fp32.nbytes()),
                mib(q8.nbytes()),
                ratio
            );
        }
    }
}

fn attn_step_us(
    dtype: KvCacheDType,
    scalar: bool,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ctx: usize,
    iters: usize,
) -> f64 {
    set_force_scalar(scalar);
    let mut cache = KvCache::with_dtype(1, 1, ctx, num_kv_heads, head_dim, dtype);
    let k = Tensor::from_slice(
        &patterned(num_kv_heads * ctx * head_dim, 3, 0.8),
        &[num_kv_heads, ctx, head_dim],
    );
    let v = Tensor::from_slice(
        &patterned(num_kv_heads * ctx * head_dim, 5, 0.8),
        &[num_kv_heads, ctx, head_dim],
    );
    cache.update(0, 0, &k, &v, 0);
    cache.reserve(0, 0, ctx);
    let q = Tensor::from_slice(
        &patterned(num_heads * head_dim, 7, 0.7),
        &[num_heads, 1, head_dim],
    );
    let scale = (head_dim as f32).sqrt().recip();
    let mut scores = vec![0.0f32; ctx];
    let mut acc = vec![0.0f32; head_dim];
    for _ in 0..4 {
        let _ = scaled_dot_product_attention_cached(
            &q,
            &cache,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            1,
            ctx,
            0,
            0,
            ctx - 1,
            &mut scores,
            &mut acc,
            scale,
            0.0,
        );
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = scaled_dot_product_attention_cached(
            &q,
            &cache,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            1,
            ctx,
            0,
            0,
            ctx - 1,
            &mut scores,
            &mut acc,
            scale,
            0.0,
        );
    }
    set_force_scalar(false);
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn print_attn_table() {
    println!("\n=== Attention decode microbench (us/step, m=1) ===");
    println!(
        "{:<10} {:>6} {:>12} {:>12} {:>12} {:>12}",
        "shape", "ctx", "fp32_scalar", "fp32_avx2", "q8_scalar", "q8_avx2"
    );
    let shapes = [
        ("smollm2", 9usize, 3usize, 64usize),
        ("h1024", 16, 16, 64),
        ("h2048", 16, 16, 128),
    ];
    for (name, nh, nkv, hd) in shapes {
        for ctx in [256usize, 1024, 2048, 4096] {
            let iters = if ctx >= 2048 { 80 } else { 200 };
            let fp32_s = attn_step_us(KvCacheDType::Fp32, true, nh, nkv, hd, ctx, iters);
            let fp32_v = attn_step_us(KvCacheDType::Fp32, false, nh, nkv, hd, ctx, iters);
            let q8_s = attn_step_us(KvCacheDType::Q8, true, nh, nkv, hd, ctx, iters);
            let q8_v = attn_step_us(KvCacheDType::Q8, false, nh, nkv, hd, ctx, iters);
            println!(
                "{:<10} {:>6} {:>12.1} {:>12.1} {:>12.1} {:>12.1}",
                name, ctx, fp32_s, fp32_v, q8_s, q8_v
            );
        }
    }
}

fn decode_tok_s(model: &mut Model, prefill: usize, decode: usize) -> f64 {
    let vocab = model.config.vocab_size as u32;
    let prompt: Vec<u32> = (0..prefill).map(|i| (i as u32 * 7 + 3) % vocab).collect();
    model.clear_cache();
    let logits = model.forward(&prompt);
    let mut tok = {
        let v = model.config.vocab_size;
        let row = &logits.as_f32_slice()[(logits.shape()[0] - 1) * v..];
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
            % vocab
    };
    let t0 = Instant::now();
    for _ in 0..decode {
        let logits = model.forward(&[tok]);
        let v = model.config.vocab_size;
        let row = &logits.as_f32_slice()[(logits.shape()[0] - 1) * v..];
        tok = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
            % vocab;
    }
    decode as f64 / t0.elapsed().as_secs_f64().max(1e-9)
}

fn print_e2e() {
    println!("\n=== End-to-end decode tok/s (prefill then decode) ===");
    println!(
        "{:<10} {:>8} {:>8} {:>12} {:>12} {:>12}",
        "shape", "prefill", "decode", "fp32_kv", "q8_kv", "q8_kv_q4"
    );
    // Smaller synthetic nets so the long-context decode finishes quickly, with
    // SmolLM2-like GQA on the first row.
    let cases = [
        (
            "gqa576",
            ModelConfig {
                vocab_size: 2048,
                hidden_size: 576,
                num_layers: 4,
                num_heads: 9,
                num_kv_heads: Some(3),
                intermediate_size: 1536,
                max_seq_len: 2048,
                ..ModelConfig::tiny_test()
            },
        ),
        (
            "h1024",
            ModelConfig {
                vocab_size: 2048,
                hidden_size: 1024,
                num_layers: 2,
                num_heads: 16,
                num_kv_heads: Some(16),
                intermediate_size: 4096,
                max_seq_len: 2048,
                ..ModelConfig::tiny_test()
            },
        ),
    ];
    for (name, cfg) in cases {
        let prefill = 1024usize;
        let decode = 32usize;
        let mut fp32 = Model::new(cfg.clone());
        fill_model(&mut fp32);
        fp32.set_kv_cache_dtype(KvCacheDType::Fp32);
        let fp32_tok = decode_tok_s(&mut fp32, prefill, decode);

        let mut q8 = Model::new(cfg.clone());
        fill_model(&mut q8);
        q8.set_kv_cache_dtype(KvCacheDType::Q8);
        let q8_tok = decode_tok_s(&mut q8, prefill, decode);

        let mut q4 = Model::new(cfg);
        fill_model(&mut q4);
        q4.quantize_with_config(&QuantConfig::q4_grouped(64));
        q4.set_kv_cache_dtype(KvCacheDType::Q8);
        let q4_tok = decode_tok_s(&mut q4, prefill, decode);

        println!(
            "{:<10} {:>8} {:>8} {:>12.1} {:>12.1} {:>12.1}",
            name, prefill, decode, fp32_tok, q8_tok, q4_tok
        );
    }
}

fn main() {
    println!(
        "attention kernels: {}",
        if bitllm_runtime::attention_avx2_enabled() {
            "AVX2+FMA"
        } else {
            "scalar"
        }
    );
    print_memory_table();
    print_attn_table();
    print_e2e();
}
