//! Packed quantized checkpoint size and load time vs FP32 quantize-on-load.
//! Also reports F16/Q8 embedding compression and `lm_head` decode latency.
//!
//! ```bash
//! cargo run --release -p bitllm-runtime --example packed_checkpoint_bench
//! cargo run --release -p bitllm-runtime --example packed_checkpoint_bench -- --shape smollm2
//! cargo run --release -p bitllm-runtime --example packed_checkpoint_bench -- --all-shapes
//! ```

use bitllm_quantization::QuantConfig;
use bitllm_runtime::{EmbedDType, Model, ModelConfig};
use bitllm_tensor::Tensor;
use std::env;
use std::time::Instant;

fn shape_config(name: &str) -> ModelConfig {
    match name {
        "smollm2" | "h576" => ModelConfig {
            vocab_size: 49152,
            hidden_size: 576,
            num_layers: 30,
            num_heads: 9,
            num_kv_heads: Some(3),
            intermediate_size: 1536,
            max_seq_len: 64,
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
            max_seq_len: 64,
            ..ModelConfig::tiny_test()
        },
        _ => ModelConfig {
            vocab_size: 1024,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: Some(8),
            intermediate_size: 512,
            max_seq_len: 64,
            ..ModelConfig::tiny_test()
        },
    }
}

fn fill_linear(weight: &mut Tensor, seed: u32) {
    let n = weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
            (x / 10000.0 - 0.5) * 0.2
        })
        .collect();
    *weight = Tensor::from_slice(&data, weight.shape());
}

fn fill_model(model: &mut Model) {
    fill_linear(&mut model.embedding.weight, 1);
    fill_linear(&mut model.lm_head.weight, 2);
    if model.config.tie_word_embeddings {
        model.tie_embeddings();
    }
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let s = (i as u32 + 1) * 31;
        fill_linear(&mut layer.attention.q_proj.weight, s);
        fill_linear(&mut layer.attention.k_proj.weight, s + 1);
        fill_linear(&mut layer.attention.v_proj.weight, s + 2);
        fill_linear(&mut layer.attention.o_proj.weight, s + 3);
        fill_linear(&mut layer.ffn_up.weight, s + 4);
        fill_linear(&mut layer.ffn_gate.weight, s + 5);
        fill_linear(&mut layer.ffn_down.weight, s + 6);
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn bench_shape(name: &str) {
    let config = shape_config(name);
    println!(
        "\n=== {name}: hidden={} layers={} heads={}/{} vocab={} ===",
        config.hidden_size,
        config.num_layers,
        config.num_heads,
        config.num_kv_heads(),
        config.vocab_size
    );
    let hidden_size = config.hidden_size;

    let t0 = Instant::now();
    let mut fp32 = Model::new(config);
    fill_model(&mut fp32);
    println!("FP32 construct+fill: {:.2?}", t0.elapsed());
    let fp32_bytes = fp32.weight_nbytes() as u64;

    for (label, quant) in [
        ("ternary", QuantConfig::ternary_grouped(64)),
        ("q4", QuantConfig::q4_grouped(64)),
    ] {
        let mut quantized = fp32.deep_clone();
        // deep_clone drops packed state; clone from FP32 then quantize.
        let t_q = Instant::now();
        quantized.quantize_with_config(&quant);
        let quantize_elapsed = t_q.elapsed();
        assert!(quantized.is_quantized());

        // Quantize-on-load analog: clone FP32 weights and pack them.
        let t_onload = Instant::now();
        let mut onload = fp32.deep_clone();
        onload.quantize_with_config(&quant);
        let onload_elapsed = t_onload.elapsed();

        for embed_dtype in [EmbedDType::Fp32, EmbedDType::F16, EmbedDType::Q8] {
            let mut packed = fp32.deep_clone();
            packed.quantize_with_config(&quant);
            packed
                .compress_embed_lm_head(embed_dtype, embed_dtype)
                .unwrap();

            let path = env::temp_dir().join(format!(
                "bitty_ckpt_bench_{name}_{label}_{}.bittyq",
                embed_dtype.as_str()
            ));
            let t_save = Instant::now();
            packed.save_quantized(&path).unwrap();
            let save_elapsed = t_save.elapsed();
            let file_bytes = std::fs::metadata(&path).unwrap().len();

            let t_load = Instant::now();
            let mut loaded = Model::load_quantized(&path).unwrap();
            let load_elapsed = t_load.elapsed();
            assert!(loaded.is_quantized());
            assert_eq!(loaded.embed_dtype(), embed_dtype);

            let prompt = [1u32, 2, 3, 4];
            loaded.clear_cache();
            let _ = loaded.forward(&prompt);
            let decode_steps = 8usize;
            let t_dec = Instant::now();
            for i in 0..decode_steps {
                let _ = loaded.forward(&[((i % 7) + 1) as u32]);
            }
            let decode_us = t_dec.elapsed().as_secs_f64() * 1e6 / decode_steps as f64;
            let tok_s = 1e6 / decode_us.max(1e-9);

            loaded.clear_cache();
            let hidden = loaded.forward_hidden(&prompt, 0, None);
            let last = hidden.shape()[0] - 1;
            let row = Tensor::from_slice(
                &hidden.as_f32_slice()[last * hidden_size..(last + 1) * hidden_size],
                &[1, hidden_size],
            );
            let _ = loaded.lm_head_logits(&row);
            let head_iters = 32usize;
            let t_head = Instant::now();
            for _ in 0..head_iters {
                let _ = loaded.lm_head_logits(&row);
            }
            let head_us = t_head.elapsed().as_secs_f64() * 1e6 / head_iters as f64;

            println!(
                "{label} embed={}: file {:.2} MiB  vs FP32 weights {:.2} MiB  ratio {:.2}x",
                embed_dtype.as_str(),
                mib(file_bytes),
                mib(fp32_bytes),
                fp32_bytes as f64 / file_bytes.max(1) as f64
            );
            println!(
                "  quantize {:.2?}  save {:.2?}  packed load {:.2?} ({:.1} ms)  FP32 clone+quantize {:.2?}  load speedup {:.2}x",
                quantize_elapsed,
                save_elapsed,
                load_elapsed,
                load_elapsed.as_secs_f64() * 1e3,
                onload_elapsed,
                onload_elapsed.as_secs_f64() / load_elapsed.as_secs_f64().max(1e-9)
            );
            println!(
                "  lm_head decode {:.1} µs/step  end-to-end decode {:.1} tok/s ({:.1} µs/step)",
                head_us, tok_s, decode_us
            );
            std::fs::remove_file(&path).ok();
        }
    }
}

fn main() {
    let mut shape = "smollm2".to_string();
    let mut all = false;
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--shape" => shape = args.next().unwrap_or_else(|| "smollm2".to_string()),
            "--all-shapes" => all = true,
            other => eprintln!("unknown arg {other}"),
        }
    }
    if all {
        for name in ["smollm2", "h1024"] {
            bench_shape(name);
        }
    } else {
        bench_shape(&shape);
    }
}
