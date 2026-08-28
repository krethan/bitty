use bitllm_runtime::loader::{load_safetensors_weights, SafeTensorsLoader};
use bitllm_runtime::{Model, Sampler};
use bitllm_tensor::Tensor;
use bitllm_tokenizer::BpeTokenizer as Tokenizer;
use std::fs;
use std::time::Instant;

const MODEL_DIR: &str = "/tmp/opencode/models/smollm2";
const PROMPT: &str = "The quick brown fox";
const MAX_NEW_TOKENS: usize = 64;
const WARMUP_PROMPT_LEN: usize = 1;

#[derive(Clone, Copy)]
enum QuantMode {
    Fp32,
    Ternary,
    TernaryA8,
    Binary,
}

fn load_model(mode: QuantMode) -> (Model, Tokenizer) {
    let config_path = format!("{}/config.json", MODEL_DIR);
    let safetensors_path = format!("{}/model.safetensors", MODEL_DIR);
    let tokenizer_path = format!("{}/tokenizer.json", MODEL_DIR);

    let config_json = fs::read_to_string(&config_path).expect("failed to read config.json");
    let config =
        bitllm_runtime::ModelConfig::from_huggingface_json(&config_json).expect("bad config");

    let loader =
        SafeTensorsLoader::load(&safetensors_path).expect("failed to load safetensors");

    let mut model = Model::new(config.clone());

    let quant_str = match mode {
        QuantMode::Fp32 => None,
        QuantMode::Ternary => Some("ternary"),
        QuantMode::TernaryA8 => None, // quantize_ternary_a8() handles quantization
        QuantMode::Binary => None,
    };

    let stats = load_safetensors_weights(&mut model, &loader, &config, quant_str);
    println!(
        "    Loaded {} tensors ({} skipped)",
        stats.loaded,
        stats.skipped.len()
    );

    match mode {
        QuantMode::TernaryA8 => model.quantize_ternary_a8(),
        QuantMode::Binary => model.quantize_binary(),
        _ => {}
    }

    let tokenizer = Tokenizer::load(&tokenizer_path).expect("failed to load tokenizer");
    (model, tokenizer)
}

fn run_inference(mode: QuantMode) -> (f64, String, f64) {
    let mode_name = match mode {
        QuantMode::Fp32 => "FP32",
        QuantMode::Ternary => "Ternary",
        QuantMode::TernaryA8 => "Ternary-A8",
        QuantMode::Binary => "Binary (W1A1)",
    };
    println!("\n  --- {} ---", mode_name);

    let (mut model, tokenizer) = load_model(mode);

    // Tokenize prompt
    let prompt_tokens = tokenizer.encode_with_special(PROMPT, true, false);
    println!(
        "    Prompt: \"{}\" ({} tokens)",
        PROMPT,
        prompt_tokens.len()
    );

    let sampler = Sampler::greedy();

    // Warmup: single forward pass
    let warmup_tokens = &prompt_tokens[..WARMUP_PROMPT_LEN.min(prompt_tokens.len())];
    let _ = model.forward(warmup_tokens);
    model.clear_cache();

    // Prefill: process full prompt, measure time
    let prefill_start = Instant::now();
    let _ = model.forward(&prompt_tokens);
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_tps = prompt_tokens.len() as f64 / (prefill_ms / 1000.0);

    // Decode: generate tokens one at a time, measure time
    model.clear_cache();
    let _ = model.forward(&prompt_tokens); // re-populate cache
    let decode_start = Instant::now();
    let generated = model.generate(&prompt_tokens, MAX_NEW_TOKENS, &sampler);
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let decode_tps = generated.len() as f64 / (decode_ms / 1000.0);

    let text = tokenizer
        .decode(&generated)
        .unwrap_or_else(|_| "<decode error>".to_string());
    let full_text = format!("{}{}", PROMPT, text);

    println!(
        "    Prefill: {:.1} ms ({:.0} tok/s, {} tokens)",
        prefill_ms,
        prefill_tps,
        prompt_tokens.len()
    );
    println!(
        "    Decode:  {:.1} ms ({:.2} tok/s, {} tokens)",
        decode_ms,
        decode_tps,
        generated.len()
    );
    println!("    Total:   {:.1} ms", prefill_ms + decode_ms);
    println!("    Output:  {:?}", full_text);

    let total_tps = (prompt_tokens.len() + generated.len()) as f64
        / ((prefill_ms + decode_ms) / 1000.0);
    (total_tps, full_text, prefill_ms + decode_ms)
}

use bitllm_quantization::scheme::QuantConfig;

use bitllm_quantization::qmatmul::{fused_binary_matmul, fused_ternary_int8_matmul, fused_ternary_matmul};
use bitllm_quantization::ternary::{binary_quantize, ternary_quantize};

fn bench_kernels_at_model_sizes() {
    use bitllm_tensor::simd;

    println!("  --- Kernel benchmark at SmolLM2-135M matrix sizes (m=1 decode) ---\n");

    let sizes: &[(usize, usize, usize, &str)] = &[
        (1, 576, 576, "Q/K/V proj"),
        (1, 576, 1536, "FFN up/gate"),
        (1, 1536, 576, "FFN down"),
        (1, 576, 49152, "LM head"),
    ];

    println!(
        "  {:>14} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Projection", "FP32", "Ternary", "Tern-A8", "Binary", "Bin/FP32"
    );
    println!(
        "  {:>14} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "----------", "----", "-------", "-------", "------", "--------"
    );

    for &(m, k, n, label) in sizes {
        let iters = 200;

        // FP32
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.001).collect();
        let b: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.001).collect();
        let mut out = vec![0.0f32; m * n];
        let t0 = Instant::now();
        for _ in 0..iters {
            simd::f32_matmul(&a, &b, &mut out, m, k, n);
        }
        let fp32_us = t0.elapsed().as_micros() as f64 / iters as f64;

        // Ternary
        let b_tensor = Tensor::from_slice(&b, &[n, k]);
        let b_q = ternary_quantize(&b_tensor);
        let mut out2 = vec![0.0f32; m * n];
        let t0 = Instant::now();
        for _ in 0..iters {
            fused_ternary_matmul(&a, &b_q, &mut out2, m, k, n);
        }
        let tern_us = t0.elapsed().as_micros() as f64 / iters as f64;

        // Binary
        let b_bin = binary_quantize(&b_tensor);
        let mut out3 = vec![0.0f32; m * n];
        let t0 = Instant::now();
        for _ in 0..iters {
            fused_binary_matmul(&a, &b_bin, &mut out3, m, k, n);
        }
        let bin_us = t0.elapsed().as_micros() as f64 / iters as f64;

        // Ternary-A8
        let mut out4 = vec![0.0f32; m * n];
        let t0 = Instant::now();
        for _ in 0..iters {
            fused_ternary_int8_matmul(&a, &b_q, &mut out4, m, k, n);
        }
        let a8_us = t0.elapsed().as_micros() as f64 / iters as f64;

        println!(
            "  {:>14} {:>8.1}us {:>8.1}us {:>8.1}us {:>8.1}us {:>9.1}x",
            label,
            fp32_us,
            tern_us,
            a8_us,
            bin_us,
            bin_us / fp32_us
        );
    }
    println!();
}

fn bench_zero_threshold_sweep() {
    println!("\n  --- zero_threshold sweep (Ternary-A8) ---\n");

    let thresholds: &[f32] = &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5];

    println!(
        "  {:>10} {:>10} {:>12} {:>40}",
        "Threshold", "tok/s", "decode ms", "Output preview"
    );
    println!(
        "  {:>10} {:>10} {:>12} {:>40}",
        "---------", "-----", "---------", "--------------"
    );

    for &threshold in thresholds {
        let (mut model, tokenizer) = load_model_for_threshold(threshold);

        let prompt_tokens = tokenizer.encode_with_special(PROMPT, true, false);
        let sampler = Sampler::greedy();

        let warmup_tokens = &prompt_tokens[..WARMUP_PROMPT_LEN.min(prompt_tokens.len())];
        let _ = model.forward(warmup_tokens);
        model.clear_cache();

        let _ = model.forward(&prompt_tokens);
        let decode_start = Instant::now();
        let generated = model.generate(&prompt_tokens, MAX_NEW_TOKENS, &sampler);
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_tps = generated.len() as f64 / (decode_ms / 1000.0);

        let text = tokenizer
            .decode(&generated)
            .unwrap_or_else(|_| "<decode error>".to_string());
        let preview = if text.len() > 40 {
            format!("{}...", &text[..40])
        } else {
            text
        };

        println!(
            "  {:>10.1} {:>10.2} {:>12.1} {:>40?}",
            threshold, decode_tps, decode_ms, preview
        );
    }
    println!();
}

fn load_model_for_threshold(threshold: f32) -> (Model, Tokenizer) {
    let config_path = format!("{}/config.json", MODEL_DIR);
    let safetensors_path = format!("{}/model.safetensors", MODEL_DIR);
    let tokenizer_path = format!("{}/tokenizer.json", MODEL_DIR);

    let config_json = fs::read_to_string(&config_path).expect("failed to read config.json");
    let config =
        bitllm_runtime::ModelConfig::from_huggingface_json(&config_json).expect("bad config");

    let loader =
        SafeTensorsLoader::load(&safetensors_path).expect("failed to load safetensors");

    let mut model = Model::new(config.clone());
    let _stats = load_safetensors_weights(&mut model, &loader, &config, None);
    println!(
        "    Loaded {} tensors (threshold={:.1})",
        _stats.loaded, threshold
    );

    let qconfig = QuantConfig::ternary_with_threshold(threshold);
    model.quantize_ternary_with_config(&qconfig);
    model.enable_a8();

    let tokenizer = Tokenizer::load(&tokenizer_path).expect("failed to load tokenizer");
    (model, tokenizer)
}

pub fn bench_real_inference() {
    println!("\n=== End-to-End Inference (SmolLM2-135M) ===\n");

    println!(
        "  Model:   {}/model.safetensors",
        MODEL_DIR
    );
    println!("  Prompt:  {:?}", PROMPT);
    println!("  Tokens:  {} new (greedy)", MAX_NEW_TOKENS);

    // Kernel-level comparison at actual model sizes (m=1 decode)
    bench_kernels_at_model_sizes();

    let mut results: Vec<(QuantMode, &str, f64, String, f64)> = Vec::new();

    for mode in &[
        QuantMode::Fp32,
        QuantMode::Ternary,
        QuantMode::TernaryA8,
        QuantMode::Binary,
    ] {
        let (total_tps, text, total_ms) = run_inference(*mode);
        let name = match mode {
            QuantMode::Fp32 => "FP32",
            QuantMode::Ternary => "Ternary",
            QuantMode::TernaryA8 => "Ternary-A8",
            QuantMode::Binary => "Binary",
        };
        results.push((*mode, name, total_tps, text, total_ms));
    }

    // Summary table
    println!("\n  === Summary ===\n");
    println!(
        "  {:<12} {:>10} {:>12} {:>10}",
        "Mode", "tok/s", "total ms", "vs FP32"
    );
    println!(
        "  {:<12} {:>10} {:>12} {:>10}",
        "----", "-----", "--------", "-------"
    );

    let fp32_tps = results[0].2;
    for (_, name, tps, _, total_ms) in &results {
        let speedup = tps / fp32_tps;
        println!(
            "  {:<12} {:>10.2} {:>12.1} {:>9.2}x",
            name,
            tps,
            total_ms,
            speedup
        );
    }

    // Show that FP32 and Binary produce different outputs
    println!("\n  Output comparison:");
    for (_, name, _, text, _) in &results {
        let preview = if text.len() > 120 {
            format!("{}...", &text[..120])
        } else {
            text.clone()
        };
        println!("    {:<12} {:?}", name, preview);
    }
    println!();

    bench_zero_threshold_sweep();
}
