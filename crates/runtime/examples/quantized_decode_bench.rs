//! End-to-end prefill + autoregressive KV-cache decode: FP32 vs Q4 vs ternary.
//!
//! Runs on a synthetic transformer (no external weights required). Pass a
//! real checkpoint to score a loaded model:
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example quantized_decode_bench
//! cargo run --release -p bitllm-runtime --example quantized_decode_bench -- --shape smollm2
//! cargo run --release -p bitllm-runtime --example quantized_decode_bench -- --all-shapes
//! cargo run --release -p bitllm-runtime --example quantized_decode_bench -- \
//!     --safetensors /path/to/model.safetensors --config-json /path/to/config.json
//! cargo run --release -p bitllm-runtime --example quantized_decode_bench -- \
//!     --gguf /path/to/model.gguf
//! ```
//!
//! Set `BITTY_FORCE_SCALAR=1` to keep the scalar quantized kernels.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::gguf::GgufLoader;
use bitllm_runtime::{load_safetensors_weights, Model, ModelConfig, SafeTensorsLoader};
use bitllm_tensor::Tensor;
use std::env;
use std::time::Instant;

struct Args {
    safetensors: Option<String>,
    config_json: Option<String>,
    gguf: Option<String>,
    prefill: usize,
    decode: usize,
    warmup: usize,
    shape: String,
    all_shapes: bool,
}

fn parse_args() -> Args {
    let mut args = env::args().skip(1);
    let mut out = Args {
        safetensors: None,
        config_json: None,
        gguf: None,
        prefill: 32,
        decode: 64,
        warmup: 2,
        shape: "small".to_string(),
        all_shapes: false,
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--safetensors" => out.safetensors = args.next(),
            "--config-json" => out.config_json = args.next(),
            "--gguf" => out.gguf = args.next(),
            "--prefill" => {
                out.prefill = args.next().and_then(|s| s.parse().ok()).unwrap_or(32);
            }
            "--decode" => {
                out.decode = args.next().and_then(|s| s.parse().ok()).unwrap_or(64);
            }
            "--warmup" => {
                out.warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(2);
            }
            "--shape" => {
                out.shape = args.next().unwrap_or_else(|| "small".to_string());
            }
            "--all-shapes" => out.all_shapes = true,
            other => {
                eprintln!("unknown arg {other}");
            }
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
            max_seq_len: 256,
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
            max_seq_len: 256,
            ..ModelConfig::tiny_test()
        },
        "h2048" => ModelConfig {
            vocab_size: 4096,
            hidden_size: 2048,
            num_layers: 4,
            num_heads: 16,
            num_kv_heads: Some(16),
            intermediate_size: 8192,
            max_seq_len: 256,
            ..ModelConfig::tiny_test()
        },
        _ => ModelConfig {
            vocab_size: 1024,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: Some(8),
            intermediate_size: 512,
            max_seq_len: 256,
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
    fill(&mut model.norm.weight, 3, 0.0);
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

fn load_fp32(args: &Args) -> Model {
    if let Some(path) = &args.gguf {
        let loader = GgufLoader::load(path).expect("load gguf");
        let config = loader.config_from_metadata().expect("gguf config metadata");
        let mut model = Model::new(config.clone());
        // Reuse the same mapping as the server GGUF path.
        let mut lm_head_loaded = false;
        for name in loader.tensor_names() {
            let target = bitllm_runtime::gguf::GgufWeightMapper::map_weight(name);
            if matches!(target, bitllm_runtime::WeightTarget::LmHead) {
                lm_head_loaded = true;
            }
            if let Ok(t) = loader.load_tensor(name) {
                let t = bitllm_runtime::gguf::to_torch_layout(t);
                let _ = bitllm_runtime::apply_weight_target(&mut model, &target, t);
            }
        }
        if config.tie_word_embeddings || !lm_head_loaded {
            model.tie_embeddings();
        }
        model
    } else if let Some(path) = &args.safetensors {
        let loader = SafeTensorsLoader::load(path).expect("load safetensors");
        let config = if let Some(cj) = &args.config_json {
            let json = std::fs::read_to_string(cj).expect("read config json");
            ModelConfig::from_huggingface_json(&json).expect("parse config")
        } else {
            let sibling = std::path::Path::new(path)
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .join("config.json");
            let json = std::fs::read_to_string(&sibling).expect("read sibling config.json");
            ModelConfig::from_huggingface_json(&json).expect("parse config")
        };
        let mut model = Model::new(config.clone());
        load_safetensors_weights(&mut model, &loader, &config, None);
        model
    } else {
        let mut model = Model::new(shape_config(&args.shape));
        fill_model(&mut model);
        if model.config.tie_word_embeddings {
            model.tie_embeddings();
        }
        model
    }
}

fn clone_fp32(src: &Model) -> Model {
    src.deep_clone()
}

fn ln_softmax(row: &[f32], target: usize) -> f64 {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    row[target] as f64 - lse
}

fn perplexity(model: &mut Model, tokens: &[u32]) -> f64 {
    model.clear_cache();
    let logits = model.forward(tokens);
    let v = model.config.vocab_size;
    let s = logits.as_f32_slice();
    let mut nll = 0.0f64;
    let mut n = 0usize;
    for i in 1..tokens.len() {
        let row = &s[(i - 1) * v..i * v];
        nll += -ln_softmax(row, tokens[i] as usize);
        n += 1;
    }
    (nll / n.max(1) as f64).exp()
}

struct RunStats {
    prefill_tok_s: f64,
    decode_tok_s: f64,
    e2e_tok_s: f64,
    ppl: f64,
    weight_mib: f64,
}

fn bench_mode(model: &mut Model, prompt: &[u32], decode: usize, warmup: usize) -> RunStats {
    let vocab = model.config.vocab_size as u32;
    for _ in 0..warmup {
        model.clear_cache();
        let _ = model.forward(prompt);
        let mut tok = 1u32;
        for _ in 0..decode.min(4) {
            let logits = model.forward(&[tok]);
            tok = argmax_last(&logits, model.config.vocab_size) % vocab;
        }
    }

    model.clear_cache();
    let t0 = Instant::now();
    let logits = model.forward(prompt);
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut tok = argmax_last(&logits, model.config.vocab_size) % vocab;

    let t1 = Instant::now();
    for _ in 0..decode {
        let logits = model.forward(&[tok]);
        tok = argmax_last(&logits, model.config.vocab_size) % vocab;
    }
    let decode_s = t1.elapsed().as_secs_f64();

    let ppl_tokens: Vec<u32> = (0..prompt.len() + decode)
        .map(|i| ((i * 7 + 3) as u32) % vocab)
        .collect();
    let ppl = perplexity(model, &ppl_tokens);

    let prefill_tok_s = prompt.len() as f64 / prefill_s.max(1e-9);
    let decode_tok_s = decode as f64 / decode_s.max(1e-9);
    let e2e_tok_s = (prompt.len() + decode) as f64 / (prefill_s + decode_s).max(1e-9);
    RunStats {
        prefill_tok_s,
        decode_tok_s,
        e2e_tok_s,
        ppl,
        weight_mib: model.weight_nbytes() as f64 / (1024.0 * 1024.0),
    }
}

fn argmax_last(logits: &Tensor, vocab: usize) -> u32 {
    let rows = logits.shape()[0];
    let row = &logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab];
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn print_row(name: &str, s: &RunStats) {
    println!(
        "{:<10} {:>12.1} {:>12.1} {:>12.1} {:>10.2} {:>10.2}",
        name, s.prefill_tok_s, s.decode_tok_s, s.e2e_tok_s, s.ppl, s.weight_mib
    );
}

fn run_one(args: &Args) {
    let fp32_src = load_fp32(args);
    let cfg = fp32_src.config.clone();
    println!("=== Quantized decode bench ===");
    println!(
        "shape: layers={} hidden={} heads={} kv_heads={} ff={} vocab={} max_seq={}",
        cfg.num_layers,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.num_kv_heads(),
        cfg.ff_dim(),
        cfg.vocab_size,
        cfg.max_seq_len
    );
    println!(
        "prefill={} decode={} warmup={} rayon_threads={}",
        args.prefill,
        args.decode,
        args.warmup,
        rayon::current_num_threads()
    );
    if std::env::var_os("BITTY_FORCE_SCALAR").is_some() {
        println!("quant kernels: scalar (BITTY_FORCE_SCALAR)");
    } else {
        println!("quant kernels: AVX2 when available");
    }
    if args.gguf.is_none() && args.safetensors.is_none() {
        println!("weights: synthetic representative transformer (no external checkpoint)");
    }

    let prompt: Vec<u32> = (0..args.prefill)
        .map(|i| ((i * 5 + 1) as u32) % cfg.vocab_size as u32)
        .collect();

    println!(
        "{:<10} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "mode", "prefill t/s", "decode t/s", "e2e t/s", "ppl", "weights MiB"
    );

    let mut fp32 = clone_fp32(&fp32_src);
    let fp32_stats = bench_mode(&mut fp32, &prompt, args.decode, args.warmup);
    print_row("fp32", &fp32_stats);

    let mut q4 = clone_fp32(&fp32_src);
    q4.quantize_with_config(&QuantConfig::q4_grouped(Model::DEFAULT_GROUP_SIZE));
    let q4_stats = bench_mode(&mut q4, &prompt, args.decode, args.warmup);
    print_row("q4", &q4_stats);

    let mut ternary = clone_fp32(&fp32_src);
    ternary.quantize_with_config(&QuantConfig::ternary_bitnet_grouped(
        Model::DEFAULT_GROUP_SIZE,
    ));
    let tern_stats = bench_mode(&mut ternary, &prompt, args.decode, args.warmup);
    print_row("ternary", &tern_stats);

    if let Some(rss) = rss_mib() {
        println!("process RSS after runs: {rss:.1} MiB");
    }
    println!(
        "compression vs fp32 weights: q4 {:.2}x  ternary {:.2}x",
        fp32_stats.weight_mib / q4_stats.weight_mib.max(1e-9),
        fp32_stats.weight_mib / tern_stats.weight_mib.max(1e-9)
    );
}

fn main() {
    let mut args = parse_args();
    if args.all_shapes && args.gguf.is_none() && args.safetensors.is_none() {
        for shape in ["small", "smollm2", "h1024", "h2048"] {
            args.shape = shape.to_string();
            run_one(&args);
            println!();
        }
    } else {
        run_one(&args);
    }
}
