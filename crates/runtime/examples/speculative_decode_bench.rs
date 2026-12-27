//! Standard autoregressive decode vs draft-model and n-gram speculative decode.
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example speculative_decode_bench
//! cargo run --release -p bitllm-runtime --example speculative_decode_bench -- --decode 64 --k 4
//! ```

use bitllm_quantization::QuantConfig;
use bitllm_runtime::layers::Linear;
use bitllm_runtime::{
    simd_backend_name, KvCacheDType, Model, ModelConfig, Sampler, SpeculativeDecoder,
};
use bitllm_tensor::Tensor;
use std::env;
use std::time::Instant;

struct Args {
    decode: usize,
    warmup: usize,
    k: usize,
    ngram: usize,
    prefill: usize,
}

fn parse_args() -> Args {
    let mut args = env::args().skip(1);
    let mut out = Args {
        decode: 48,
        warmup: 1,
        k: 4,
        ngram: 3,
        prefill: 16,
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--decode" => out.decode = args.next().and_then(|s| s.parse().ok()).unwrap_or(48),
            "--warmup" => out.warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--k" => out.k = args.next().and_then(|s| s.parse().ok()).unwrap_or(4),
            "--ngram" => out.ngram = args.next().and_then(|s| s.parse().ok()).unwrap_or(3),
            "--prefill" => out.prefill = args.next().and_then(|s| s.parse().ok()).unwrap_or(16),
            other => eprintln!("unknown arg {other}"),
        }
    }
    out
}

fn fill_linear(linear: &mut Linear, seed: u32) {
    let n = linear.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1103515245).wrapping_add(seed) % 1000) as f32;
            (x / 1000.0 - 0.5) * 0.15
        })
        .collect();
    linear.weight = Tensor::from_slice(&data, linear.weight.shape());
}

fn randomize(model: &mut Model, salt: u32) {
    let n = model.embedding.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| ((((i as u32).wrapping_add(salt) * 17) % 97) as f32 / 97.0 - 0.5) * 0.25)
        .collect();
    model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());
    fill_linear(&mut model.lm_head, 50 + salt);
    for (li, layer) in model.layers.iter_mut().enumerate() {
        let s = (li as u32 + 1) * 13 + salt;
        fill_linear(&mut layer.attention.q_proj, s);
        fill_linear(&mut layer.attention.k_proj, s + 1);
        fill_linear(&mut layer.attention.v_proj, s + 2);
        fill_linear(&mut layer.attention.o_proj, s + 3);
        fill_linear(&mut layer.ffn_up, s + 4);
        fill_linear(&mut layer.ffn_gate, s + 5);
        fill_linear(&mut layer.ffn_down, s + 6);
    }
}

fn target_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 512,
        hidden_size: 128,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: Some(2),
        intermediate_size: 256,
        max_seq_len: 256,
        ..ModelConfig::tiny_test()
    }
}

fn draft_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 512,
        hidden_size: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: Some(2),
        intermediate_size: 128,
        max_seq_len: 256,
        ..ModelConfig::tiny_test()
    }
}

fn make_target() -> Model {
    let mut m = Model::new(target_config());
    randomize(&mut m, 1);
    m.quantize_with_config(&QuantConfig::ternary_grouped(8));
    m.set_kv_cache_dtype(KvCacheDType::Fp32);
    m
}

fn make_draft() -> Model {
    let mut m = Model::new(draft_config());
    randomize(&mut m, 2);
    m.quantize_with_config(&QuantConfig::ternary_grouped(8));
    m.set_kv_cache_dtype(KvCacheDType::Fp32);
    m
}

fn tok_s(tokens: usize, secs: f64) -> f64 {
    if secs <= 0.0 {
        0.0
    } else {
        tokens as f64 / secs
    }
}

fn main() {
    let args = parse_args();
    println!("=== Speculative decode bench ===");
    println!("simd backend: {}", simd_backend_name());
    println!(
        "prefill={} decode={} k={} ngram={} warmup={}",
        args.prefill, args.decode, args.k, args.ngram, args.warmup
    );

    let prompt: Vec<u32> = (0..args.prefill as u32).collect();
    let sampler = Sampler::greedy();

    let mut target = make_target();
    for _ in 0..args.warmup {
        let _ = target.generate(&prompt, 8, &sampler);
    }

    let start = Instant::now();
    let baseline = target.generate(&prompt, args.decode, &sampler);
    let baseline_s = start.elapsed().as_secs_f64();
    let baseline_toks = tok_s(baseline.len(), baseline_s);

    let mut target = make_target();
    let mut draft = make_draft();
    for _ in 0..args.warmup {
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, args.k);
        let _ = decoder.generate(&prompt, 8, None);
    }
    let start = Instant::now();
    let (draft_out, draft_stats) = {
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, args.k);
        let out = decoder.generate(&prompt, args.decode, None);
        (out, decoder.stats())
    };
    let draft_s = start.elapsed().as_secs_f64();
    let draft_toks = tok_s(draft_out.len(), draft_s);

    // Identical drafter: every proposal matches, so each step can emit K+1
    // tokens from one batched verification plus a bonus decode.
    let mut target = make_target();
    let mut twin = make_target();
    for _ in 0..args.warmup {
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut twin, args.k);
        let _ = decoder.generate(&prompt, 8, None);
    }
    let start = Instant::now();
    let (twin_out, twin_stats) = {
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut twin, args.k);
        let out = decoder.generate(&prompt, args.decode, None);
        (out, decoder.stats())
    };
    let twin_s = start.elapsed().as_secs_f64();
    let twin_toks = tok_s(twin_out.len(), twin_s);

    let mut target = make_target();
    // Seed a repeating prompt so the n-gram drafter has matches.
    let ngram_prompt: Vec<u32> = (0..args.prefill).map(|i| (i % 6) as u32).collect();
    for _ in 0..args.warmup {
        let mut decoder = SpeculativeDecoder::ngram(&mut target, args.k, args.ngram);
        let _ = decoder.generate(&ngram_prompt, 8, None);
    }
    let start = Instant::now();
    let (ngram_out, ngram_stats) = {
        let mut decoder = SpeculativeDecoder::ngram(&mut target, args.k, args.ngram);
        let out = decoder.generate(&ngram_prompt, args.decode, None);
        (out, decoder.stats())
    };
    let ngram_s = start.elapsed().as_secs_f64();
    let ngram_toks = tok_s(ngram_out.len(), ngram_s);

    let ngram_base_start = Instant::now();
    let ngram_baseline = {
        let mut t = make_target();
        t.generate(&ngram_prompt, args.decode, &sampler)
    };
    let ngram_base_toks = tok_s(
        ngram_baseline.len(),
        ngram_base_start.elapsed().as_secs_f64(),
    );

    println!(
        "{:<22} {:>10} {:>12} {:>12} {:>10} {:>10}",
        "mode", "tok/s", "accept", "tok/step", "speedup", "match"
    );
    println!(
        "{:<22} {:>10.1} {:>12} {:>12} {:>10.2} {:>10}",
        "autoregressive", baseline_toks, "-", "1.00", 1.0, "yes"
    );
    let draft_match = draft_out == baseline;
    println!(
        "{:<22} {:>10.1} {:>12.3} {:>12.2} {:>10.2} {:>10}",
        "draft-model spec",
        draft_toks,
        draft_stats.acceptance_rate(),
        draft_stats.mean_accepted_per_step(),
        if baseline_toks > 0.0 {
            draft_toks / baseline_toks
        } else {
            0.0
        },
        if draft_match { "yes" } else { "NO" }
    );
    let twin_match = twin_out == baseline;
    println!(
        "{:<22} {:>10.1} {:>12.3} {:>12.2} {:>10.2} {:>10}",
        "identical-draft spec",
        twin_toks,
        twin_stats.acceptance_rate(),
        twin_stats.mean_accepted_per_step(),
        if baseline_toks > 0.0 {
            twin_toks / baseline_toks
        } else {
            0.0
        },
        if twin_match { "yes" } else { "NO" }
    );
    let ngram_match = ngram_out == ngram_baseline;
    println!(
        "{:<22} {:>10.1} {:>12.3} {:>12.2} {:>10.2} {:>10}",
        "n-gram spec",
        ngram_toks,
        ngram_stats.acceptance_rate(),
        ngram_stats.mean_accepted_per_step(),
        if ngram_base_toks > 0.0 {
            ngram_toks / ngram_base_toks
        } else {
            0.0
        },
        if ngram_match { "yes" } else { "NO" }
    );
    println!(
        "draft proposed={} accepted={} steps={}",
        draft_stats.proposed, draft_stats.accepted, draft_stats.verification_steps
    );
    println!(
        "identical proposed={} accepted={} steps={}",
        twin_stats.proposed, twin_stats.accepted, twin_stats.verification_steps
    );
    println!(
        "ngram proposed={} accepted={} steps={}",
        ngram_stats.proposed, ngram_stats.accepted, ngram_stats.verification_steps
    );
}
