//! Packed quantized checkpoint size and load time vs FP32 quantize-on-load.
//! Also reports F16/Q8 embedding compression, mmap vs eager load, RSS, and
//! `lm_head` decode latency.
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
use std::fs;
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

fn rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn drop_file_cache(path: &std::path::Path) {
    if let Ok(file) = fs::File::open(path) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            libc_fadvise_dontneed(file.as_raw_fd());
        }
        let _ = file;
    }
}

#[cfg(unix)]
fn libc_fadvise_dontneed(fd: i32) {
    // POSIX_FADV_DONTNEED = 4 on Linux. Best-effort; ignore failures.
    unsafe {
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        let _ = posix_fadvise(fd, 0, 0, 4);
    }
}

fn mapped_packed_bytes(model: &Model) -> (u64, u64) {
    let mut mapped = 0u64;
    let mut copied = 0u64;
    if let Some(layers) = model.bit_layers.as_ref() {
        for layer in layers {
            for lin in [
                &layer.attention.q_proj,
                &layer.attention.k_proj,
                &layer.attention.v_proj,
                &layer.attention.o_proj,
                &layer.ffn_up,
                &layer.ffn_gate,
                &layer.ffn_down,
            ] {
                let n = lin.weight_q.data.len() as u64;
                if lin.weight_q.data.is_mapped() {
                    mapped += n;
                } else {
                    copied += n;
                }
            }
        }
    }
    if let Some(head) = model.lm_head_q.as_ref() {
        let n = head.weight_q.data.len() as u64;
        if head.weight_q.data.is_mapped() {
            mapped += n;
        } else {
            copied += n;
        }
    }
    if let Some(table) = model.embedding.compressed.as_ref() {
        let n = table.nbytes() as u64;
        if table.payload_is_mapped() {
            mapped += n;
        } else {
            copied += n;
        }
    }
    (mapped, copied)
}

fn decode_metrics(model: &mut Model, hidden_size: usize) -> (f64, f64, f64) {
    let prompt = [1u32, 2, 3, 4];
    model.clear_cache();
    let t_first = Instant::now();
    let _ = model.forward(&prompt);
    let first_ms = t_first.elapsed().as_secs_f64() * 1e3;
    let decode_steps = 8usize;
    let t_dec = Instant::now();
    for i in 0..decode_steps {
        let _ = model.forward(&[((i % 7) + 1) as u32]);
    }
    let decode_us = t_dec.elapsed().as_secs_f64() * 1e6 / decode_steps as f64;
    let tok_s = 1e6 / decode_us.max(1e-9);

    model.clear_cache();
    let hidden = model.forward_hidden(&prompt, 0, None);
    let last = hidden.shape()[0] - 1;
    let row = Tensor::from_slice(
        &hidden.as_f32_slice()[last * hidden_size..(last + 1) * hidden_size],
        &[1, hidden_size],
    );
    let _ = model.lm_head_logits(&row);
    (first_ms, tok_s, decode_us)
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

            drop_file_cache(&path);
            let rss_before_eager = rss_kb();
            let t_eager = Instant::now();
            let mut eager = Model::load_quantized_eager(&path).unwrap();
            let eager_cold = t_eager.elapsed();
            let rss_after_eager = rss_kb();
            let t_eager_warm = Instant::now();
            let eager_warm_model = Model::load_quantized_eager(&path).unwrap();
            let eager_warm = t_eager_warm.elapsed();
            drop(eager_warm_model);
            let (eager_mapped, eager_copied) = mapped_packed_bytes(&eager);
            let (eager_first_ms, eager_tok_s, eager_decode_us) =
                decode_metrics(&mut eager, hidden_size);
            drop(eager);

            drop_file_cache(&path);
            let rss_before_mmap = rss_kb();
            let t_mmap = Instant::now();
            let mut loaded = Model::load_quantized_mmap(&path).unwrap();
            let mmap_cold = t_mmap.elapsed();
            let rss_after_mmap = rss_kb();
            let t_mmap_warm = Instant::now();
            let mmap_warm_model = Model::load_quantized_mmap(&path).unwrap();
            let mmap_warm = t_mmap_warm.elapsed();
            drop(mmap_warm_model);

            assert!(loaded.is_quantized());
            assert_eq!(loaded.embed_dtype(), embed_dtype);
            let (mapped_bytes, copied_bytes) = mapped_packed_bytes(&loaded);
            let (mmap_first_ms, mmap_tok_s, mmap_decode_us) =
                decode_metrics(&mut loaded, hidden_size);

            loaded.clear_cache();
            let prompt = [1u32, 2, 3, 4];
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
                "  quantize {:.2?}  save {:.2?}  FP32 clone+quantize {:.2?}",
                quantize_elapsed, save_elapsed, onload_elapsed
            );
            println!(
                "  eager load cold {:.1} ms  warm {:.1} ms  RSS {:+} KiB  mapped {} B  copied {} B",
                eager_cold.as_secs_f64() * 1e3,
                eager_warm.as_secs_f64() * 1e3,
                rss_after_eager as i64 - rss_before_eager as i64,
                eager_mapped,
                eager_copied
            );
            println!(
                "  mmap  load cold {:.1} ms  warm {:.1} ms  RSS {:+} KiB  mapped {} B  copied {} B  speedup {:.2}x",
                mmap_cold.as_secs_f64() * 1e3,
                mmap_warm.as_secs_f64() * 1e3,
                rss_after_mmap as i64 - rss_before_mmap as i64,
                mapped_bytes,
                copied_bytes,
                eager_cold.as_secs_f64() / mmap_cold.as_secs_f64().max(1e-9)
            );
            println!(
                "  eager first-token {:.1} ms  decode {:.1} tok/s ({:.1} µs/step)",
                eager_first_ms, eager_tok_s, eager_decode_us
            );
            println!(
                "  mmap  first-token {:.1} ms  decode {:.1} tok/s ({:.1} µs/step)  lm_head {:.1} µs/step",
                mmap_first_ms, mmap_tok_s, mmap_decode_us, head_us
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
