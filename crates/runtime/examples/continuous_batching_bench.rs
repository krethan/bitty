//! Continuous-batching throughput, TTFT, and inter-token latency vs sequential
//! serving on the active SIMD backend.
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example continuous_batching_bench
//! ```

use bitllm_quantization::{simd_backend_name, QuantConfig};
use bitllm_runtime::{ContinuousBatch, EmbedDType, Model, ModelConfig, PrefixCacheConfig, Sampler};
use bitllm_tensor::Tensor;
use std::time::Instant;

fn fill_model(model: &mut Model) {
    fn fill(t: &mut Tensor, seed: u32, scale: f32) {
        let n = t.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
                (x / 10000.0 - 0.5) * scale
            })
            .collect();
        *t = Tensor::from_slice(&data, t.shape());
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

fn make_model() -> Model {
    let mut model = Model::new(ModelConfig {
        vocab_size: 1024,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 8,
        num_kv_heads: Some(8),
        intermediate_size: 512,
        max_seq_len: 256,
        ..ModelConfig::tiny_test()
    });
    fill_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(64));
    model
        .compress_embed_lm_head(EmbedDType::Q8, EmbedDType::Q8)
        .expect("q8 embed");
    model.enable_prefix_cache(PrefixCacheConfig::with_mb(64));
    model
}

fn prompts(n: usize) -> Vec<Vec<u32>> {
    (0..n)
        .map(|i| {
            let len = 8 + (i % 5) * 4;
            (0..len).map(|t| ((i * 17 + t) % 1000) as u32).collect()
        })
        .collect()
}

fn sequential(model: &mut Model, prompts: &[Vec<u32>], decode: usize) -> (f64, f64, f64) {
    let sampler = Sampler::greedy();
    let start = Instant::now();
    let mut ttft_sum = 0.0;
    let mut itl_sum = 0.0;
    let mut tokens = 0usize;
    for prompt in prompts {
        let t0 = Instant::now();
        let out = model.generate(prompt, decode, &sampler);
        let elapsed = t0.elapsed().as_secs_f64();
        ttft_sum += elapsed / decode.max(1) as f64;
        if decode > 1 {
            itl_sum += elapsed / decode as f64;
        }
        tokens += out.len();
        model.clear_cache();
    }
    let wall = start.elapsed().as_secs_f64();
    let tok_s = tokens as f64 / wall.max(1e-9);
    (
        tok_s,
        ttft_sum / prompts.len() as f64 * 1000.0,
        itl_sum / prompts.len() as f64 * 1000.0,
    )
}

fn continuous(
    model: &mut Model,
    prompts: &[Vec<u32>],
    decode: usize,
    batch: usize,
) -> (f64, f64, f64) {
    let sampler = Sampler::greedy();
    let mut sched = ContinuousBatch::new(batch);
    for p in prompts {
        sched.submit(p, decode, None);
    }
    let start = Instant::now();
    let mut first_token_at: Option<f64> = None;
    let mut last_token_at = 0.0;
    let mut tokens = 0usize;
    let mut steps = 0usize;
    while sched.is_running() && steps < 10_000 {
        model.continuous_step(&mut sched, &sampler, None);
        let now = start.elapsed().as_secs_f64();
        for seq in sched.pop_completed() {
            tokens += seq.tokens.len();
        }
        if first_token_at.is_none() && (tokens > 0 || sched.active_count() > 0) {
            first_token_at = Some(now);
        }
        last_token_at = now;
        steps += 1;
    }
    let wall = start.elapsed().as_secs_f64();
    let tok_s = tokens as f64 / wall.max(1e-9);
    let ttft_ms = first_token_at.unwrap_or(wall) * 1000.0;
    let itl_ms = if steps > 1 {
        last_token_at / steps as f64 * 1000.0
    } else {
        0.0
    };
    (tok_s, ttft_ms, itl_ms)
}

fn main() {
    println!("simd backend: {}", simd_backend_name());
    let decode = 16usize;
    let n = 8usize;
    let ps = prompts(n);

    let mut seq_model = make_model();
    let _ = sequential(&mut seq_model, &ps, 2); // warmup
    let mut seq_model = make_model();
    let (seq_tok, seq_ttft, seq_itl) = sequential(&mut seq_model, &ps, decode);
    println!("sequential: aggregate_tok_s={seq_tok:.2} ttft_ms={seq_ttft:.2} itl_ms={seq_itl:.2}");

    println!(
        "{:>4} {:>16} {:>12} {:>12}",
        "B", "aggregate_tok_s", "ttft_ms", "itl_ms"
    );
    for b in [1usize, 2, 4, 8] {
        let mut model = make_model();
        let _ = continuous(&mut model, &ps, 2, b);
        let mut model = make_model();
        let (tok, ttft, itl) = continuous(&mut model, &ps, decode, b);
        println!("{b:>4} {tok:>16.2} {ttft:>12.2} {itl:>12.2}");
    }
}
