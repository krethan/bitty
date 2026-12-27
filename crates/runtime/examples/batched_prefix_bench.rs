//! Batched quantized decode throughput and KV-cache prefix-cache TTFT.
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example batched_prefix_bench
//! cargo run --release -p bitllm-runtime --example batched_prefix_bench -- --shape smollm2
//! cargo run --release -p bitllm-runtime --example batched_prefix_bench -- --all-shapes
//! ```

use bitllm_quantization::QuantConfig;
use bitllm_runtime::{EmbedDType, KvCacheDType, Model, ModelConfig, PrefixCacheConfig};
use bitllm_tensor::Tensor;
use std::env;
use std::time::Instant;

struct Args {
    shape: String,
    all_shapes: bool,
    decode: usize,
    warmup: usize,
}

fn parse_args() -> Args {
    let mut args = env::args().skip(1);
    let mut out = Args {
        shape: "smollm2".to_string(),
        all_shapes: false,
        decode: 16,
        warmup: 1,
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--shape" => out.shape = args.next().unwrap_or_else(|| "smollm2".to_string()),
            "--all-shapes" => out.all_shapes = true,
            "--decode" => {
                out.decode = args.next().and_then(|s| s.parse().ok()).unwrap_or(16);
            }
            "--warmup" => {
                out.warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            other => eprintln!("unknown arg {other}"),
        }
    }
    out
}

fn shape_config(name: &str) -> ModelConfig {
    match name {
        "smollm2" | "h576" => ModelConfig {
            vocab_size: 49152,
            hidden_size: 576,
            num_layers: 30,
            num_heads: 9,
            num_kv_heads: Some(3),
            intermediate_size: 1536,
            max_seq_len: 640,
            tie_word_embeddings: true,
            ..ModelConfig::tiny_test()
        },
        "h1024" => ModelConfig {
            vocab_size: 4096,
            hidden_size: 1024,
            num_layers: 8,
            num_heads: 16,
            num_kv_heads: Some(16),
            intermediate_size: 4096,
            max_seq_len: 640,
            ..ModelConfig::tiny_test()
        },
        _ => ModelConfig {
            vocab_size: 1024,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: Some(8),
            intermediate_size: 512,
            max_seq_len: 640,
            ..ModelConfig::tiny_test()
        },
    }
}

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

fn make_model(shape: &str) -> Model {
    let mut model = Model::new(shape_config(shape));
    fill_model(&mut model);
    if model.config.tie_word_embeddings {
        model.tie_embeddings();
    }
    model.quantize_with_config(&QuantConfig::ternary_grouped(64));
    model
        .compress_embed_lm_head(EmbedDType::Q8, EmbedDType::Q8)
        .expect("q8 embed");
    model
}

fn hetero_prompts(batch: usize, vocab: u32) -> Vec<Vec<u32>> {
    let lens = [8usize, 12, 6, 16, 10, 14, 9, 11];
    (0..batch)
        .map(|b| {
            (0..lens[b])
                .map(|i| ((b * 17 + i * 3 + 1) as u32) % vocab.max(1))
                .collect()
        })
        .collect()
}

fn bench_batched_decode(
    model: &mut Model,
    batch: usize,
    decode: usize,
    warmup: usize,
) -> (f64, f64) {
    let vocab = model.config.vocab_size as u32;
    let prompts = hetero_prompts(batch, vocab);
    let prompt_refs: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();

    let run = |model: &mut Model| {
        model.reserve_cache_batch(batch);
        let logits = model.prefill_batch(&prompt_refs, None);
        let mut next: Vec<u32> = (0..batch)
            .map(|b| {
                let vocab_n = model.config.vocab_size;
                let row = &logits.as_f32_slice()[b * vocab_n..(b + 1) * vocab_n];
                row.iter()
                    .enumerate()
                    .max_by(|a, c| a.1.partial_cmp(c.1).unwrap())
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0)
                    % vocab
            })
            .collect();
        let t0 = Instant::now();
        for _ in 0..decode {
            let logits = model.decode_batch(&next, None);
            let vocab_n = model.config.vocab_size;
            for (b, tok) in next.iter_mut().enumerate() {
                let row = &logits.as_f32_slice()[b * vocab_n..(b + 1) * vocab_n];
                *tok = row
                    .iter()
                    .enumerate()
                    .max_by(|a, c| a.1.partial_cmp(c.1).unwrap())
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0)
                    % vocab;
            }
        }
        t0.elapsed().as_secs_f64()
    };

    for _ in 0..warmup {
        let _ = run(model);
    }
    let secs = run(model);
    let agg = (batch * decode) as f64 / secs.max(1e-9);
    let per = decode as f64 / secs.max(1e-9);
    (agg, per)
}

fn tokens(len: usize, vocab: u32, seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| (seed.wrapping_add(i as u32 * 7 + 3)) % vocab.max(1))
        .collect()
}

fn bench_prefix_ttft(
    model: &mut Model,
    kv: KvCacheDType,
    shared: usize,
    suffix: usize,
) -> (f64, f64, u64) {
    model.set_kv_cache_dtype(kv);
    model.enable_prefix_cache(PrefixCacheConfig::with_mb(512));
    let vocab = model.config.vocab_size as u32;
    let shared_prompt = tokens(shared, vocab, 11);
    let mut prompt = shared_prompt.clone();
    prompt.extend(tokens(suffix, vocab, 99));

    // Cold: empty prefix cache, full prefill of shared + suffix.
    model.invalidate_prefix_cache();
    let t0 = Instant::now();
    let _ = model.prefill_with_prefix_cache(&prompt);
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Warm: store the shared system prompt, then prefill shared + suffix.
    model.invalidate_prefix_cache();
    let _ = model.prefill_with_prefix_cache(&shared_prompt);
    let t1 = Instant::now();
    let _ = model.prefill_with_prefix_cache(&prompt);
    let warm_ms = t1.elapsed().as_secs_f64() * 1e3;
    let hits = model.prefix_cache_stats().map(|s| s.hits).unwrap_or(0);
    (cold_ms, warm_ms, hits)
}

fn run_shape(shape: &str, decode: usize, warmup: usize) {
    println!("=== shape {shape} (ternary + Q8 embed) ===");
    let mut model = make_model(shape);

    println!("batched decode:");
    println!("{:<6} {:>12} {:>14}", "B", "agg tok/s", "per-seq tok/s");
    for &batch in &[1usize, 2, 4, 8] {
        let (agg, per) = bench_batched_decode(&mut model, batch, decode, warmup);
        println!("{batch:<6} {agg:>12.2} {per:>14.2}");
    }

    println!("prefix-cache TTFT (ms):");
    println!(
        "{:<8} {:>8} {:>10} {:>10} {:>8}",
        "kv", "shared", "cold", "warm", "hits"
    );
    for kv in [KvCacheDType::Fp32, KvCacheDType::Q8] {
        for &(shared, suffix) in &[(256usize, 32usize), (512, 32)] {
            let (cold, warm, hits) = bench_prefix_ttft(&mut model, kv, shared, suffix);
            println!(
                "{:<8} {shared:>8} {cold:>10.2} {warm:>10.2} {hits:>8}",
                kv.as_str()
            );
        }
    }
    println!();
}

fn main() {
    let args = parse_args();
    let shapes: Vec<&str> = if args.all_shapes {
        vec!["smollm2", "h1024"]
    } else {
        vec![args.shape.as_str()]
    };
    for shape in shapes {
        run_shape(shape, args.decode, args.warmup);
    }
}
