//! Server/CLI quantized config wiring: load_model must pack every layer for
//! ternary and Q4 (including BitNet knobs and GGUF) and generate without panics.

use bitllm_runtime::Sampler;
use bitllm_server::loader::{load_model, ModelLoadOptions};

fn tiny_opts(quantize: Option<&str>) -> ModelLoadOptions {
    ModelLoadOptions {
        config: "tiny".to_string(),
        quantize: quantize.map(|s| s.to_string()),
        ..Default::default()
    }
}

fn assert_quantized_generate(opts: &ModelLoadOptions, label: &str) {
    let loaded = load_model(opts).unwrap_or_else(|e| panic!("{label}: load failed: {e}"));
    let mut model = loaded.model;
    assert!(
        model.is_quantized(),
        "{label}: expected packed bit_layers after --quantize"
    );
    assert!(
        model.layers.is_empty(),
        "{label}: FP32 layers were not consumed"
    );
    assert_eq!(
        model.bit_layers.as_ref().unwrap().len(),
        model.config.num_layers,
        "{label}: skipped quantized layers"
    );
    let sampler = Sampler::greedy();
    let generated = model.generate(&[1, 2, 3, 4], 6, &sampler);
    assert_eq!(generated.len(), 6, "{label}: generate length");
    model.clear_cache();
    let logits = model.forward(&[1, 2, 3]);
    assert!(
        logits.as_f32_slice().iter().all(|v| v.is_finite()),
        "{label}: non-finite logits"
    );
}

#[test]
fn serve_tiny_ternary_wiring() {
    assert_quantized_generate(&tiny_opts(Some("ternary")), "ternary");
}

#[test]
fn serve_tiny_q4_wiring() {
    let mut opts = tiny_opts(Some("q4"));
    opts.quant_group_size = Some(8);
    opts.quant_a8 = Some(false);
    assert_quantized_generate(&opts, "q4");
}

#[test]
fn serve_tiny_bitnet_ternary_wiring() {
    let mut opts = tiny_opts(Some("ternary"));
    opts.quant_bitnet = true;
    opts.quant_group_size = Some(8);
    opts.quant_a8 = Some(true);
    assert_quantized_generate(&opts, "bitnet ternary");
}

#[test]
fn serve_quant_knobs_require_scheme() {
    let mut opts = tiny_opts(None);
    opts.quant_bitnet = true;
    let err = match load_model(&opts) {
        Ok(_) => panic!("expected missing-scheme error"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("--quantize"),
        "expected missing-scheme error, got {err}"
    );
}

#[test]
fn serve_latent_then_q4() {
    let mut teacher = bitllm_runtime::Model::new(bitllm_runtime::ModelConfig::tiny_test());
    teacher.layers[0].ffn_up.weight =
        bitllm_tensor::Tensor::from_slice(&vec![0.125f32; 128 * 64], &[128, 64]);
    let path = std::env::temp_dir().join(format!(
        "bitty_serve_latent_{:?}.bin",
        std::thread::current().id()
    ));
    teacher.save_latent(&path).unwrap();

    let mut opts = tiny_opts(Some("q4"));
    opts.quant_group_size = Some(8);
    opts.latent = Some(path.display().to_string());
    assert_quantized_generate(&opts, "latent+q4");
    std::fs::remove_file(&path).ok();
}

// --- minimal GGUF used to prove the GGUF serve path honors --quantize ---

fn w_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn w_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn w_str(buf: &mut Vec<u8>, s: &str) {
    w_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}
fn w_kv_string(buf: &mut Vec<u8>, key: &str, val: &str) {
    w_str(buf, key);
    w_u32(buf, 8);
    w_str(buf, val);
}
fn w_kv_u64(buf: &mut Vec<u8>, key: &str, val: u64) {
    w_str(buf, key);
    w_u32(buf, 10);
    w_u64(buf, val);
}
fn w_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    w_str(buf, key);
    w_u32(buf, 6);
    buf.extend_from_slice(&val.to_le_bytes());
}
fn w_kv_string_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
    w_str(buf, key);
    w_u32(buf, 9);
    w_u32(buf, 8);
    w_u64(buf, items.len() as u64);
    for s in items {
        w_str(buf, s);
    }
}

fn seq(n: usize, base: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((base + i as f32) * 0.01).sin() * 0.2)
        .collect()
}

fn build_tiny_llama_gguf() -> Vec<u8> {
    let hidden = 64u64;
    let kv = 64u64;
    let ff = 128u64;
    let vocab = 8u64;
    let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
        (
            "token_embd.weight",
            vec![hidden, vocab],
            seq((hidden * vocab) as usize, 1.0),
        ),
        (
            "output_norm.weight",
            vec![hidden],
            vec![1.0; hidden as usize],
        ),
        (
            "blk.0.attn_q.weight",
            vec![hidden, hidden],
            seq((hidden * hidden) as usize, 2.0),
        ),
        (
            "blk.0.attn_k.weight",
            vec![hidden, kv],
            seq((kv * hidden) as usize, 3.0),
        ),
        (
            "blk.0.attn_v.weight",
            vec![hidden, kv],
            seq((kv * hidden) as usize, 4.0),
        ),
        (
            "blk.0.attn_output.weight",
            vec![hidden, hidden],
            seq((hidden * hidden) as usize, 5.0),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![hidden, ff],
            seq((ff * hidden) as usize, 6.0),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![ff, hidden],
            seq((hidden * ff) as usize, 7.0),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![hidden, ff],
            seq((ff * hidden) as usize, 8.0),
        ),
        (
            "blk.0.attn_norm.weight",
            vec![hidden],
            vec![1.0; hidden as usize],
        ),
        (
            "blk.0.ffn_norm.weight",
            vec![hidden],
            vec![1.0; hidden as usize],
        ),
    ];

    let mut buf = Vec::new();
    w_u32(&mut buf, 0x4655_4747);
    w_u32(&mut buf, 3);
    w_u64(&mut buf, tensors.len() as u64);
    w_u64(&mut buf, 10);
    w_kv_string(&mut buf, "general.architecture", "llama");
    w_kv_u64(&mut buf, "general.alignment", 32);
    w_kv_u64(&mut buf, "llama.block_count", 1);
    w_kv_u64(&mut buf, "llama.embedding_length", hidden);
    w_kv_u64(&mut buf, "llama.attention.head_count", 4);
    w_kv_u64(&mut buf, "llama.attention.head_count_kv", 4);
    w_kv_u64(&mut buf, "llama.feed_forward_length", ff);
    w_kv_u64(&mut buf, "llama.context_length", 32);
    w_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    w_kv_string_array(
        &mut buf,
        "tokenizer.ggml.tokens",
        &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"],
    );

    let mut data_offset = 0u64;
    for (name, dims, data) in &tensors {
        w_str(&mut buf, name);
        w_u32(&mut buf, dims.len() as u32);
        for &d in dims {
            w_u64(&mut buf, d);
        }
        w_u32(&mut buf, 0);
        w_u64(&mut buf, data_offset);
        data_offset += (data.len() * 4) as u64;
    }
    let header_end = buf.len() as u64;
    let data_start = (header_end + 31) & !31;
    buf.extend(std::iter::repeat_n(0u8, (data_start - header_end) as usize));
    for (_name, _dims, data) in &tensors {
        for &val in data {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
    buf
}

#[test]
fn serve_gguf_ternary_and_q4_quantize() {
    let dir = std::env::temp_dir().join("bitllm_quant_serve");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("tiny_llama_{:?}.gguf", std::thread::current().id()));
    std::fs::write(&path, build_tiny_llama_gguf()).unwrap();

    for scheme in ["ternary", "q4"] {
        let opts = ModelLoadOptions {
            gguf: Some(path.display().to_string()),
            quantize: Some(scheme.to_string()),
            quant_group_size: Some(8),
            quant_a8: Some(false),
            ..Default::default()
        };
        assert_quantized_generate(&opts, &format!("gguf {scheme}"));
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn serve_packed_f16_and_q8_embeddings_load_without_flags() {
    for dtype in ["f16", "q8"] {
        let mut opts = tiny_opts(Some("ternary"));
        opts.quant_group_size = Some(8);
        opts.embed_dtype = Some(dtype.to_string());
        let loaded = load_model(&opts).unwrap();
        assert_eq!(loaded.model.embed_dtype().as_str(), dtype);
        let path = std::env::temp_dir().join(format!(
            "bitty_serve_packed_{dtype}_{:?}.bittyq",
            std::thread::current().id()
        ));
        loaded.model.save_quantized(&path).unwrap();

        let packed = ModelLoadOptions {
            model: Some(path.display().to_string()),
            ..Default::default()
        };
        let packed_loaded = load_model(&packed).unwrap();
        assert_eq!(packed_loaded.model.embed_dtype().as_str(), dtype);
        assert_quantized_generate(&packed, &format!("packed {dtype} embed"));
        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn serve_packed_checkpoint_loads_without_requantize() {
    let mut opts = tiny_opts(Some("ternary"));
    opts.quant_group_size = Some(8);
    let loaded = load_model(&opts).unwrap();
    let path = std::env::temp_dir().join(format!(
        "bitty_serve_packed_{:?}.bittyq",
        std::thread::current().id()
    ));
    loaded.model.save_quantized(&path).unwrap();

    let packed = ModelLoadOptions {
        model: Some(path.display().to_string()),
        ..Default::default()
    };
    assert_quantized_generate(&packed, "packed ternary");

    let mut requant = packed.clone();
    requant.quantize = Some("q4".to_string());
    let err = match load_model(&requant) {
        Ok(_) => panic!("packed load must reject --quantize"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("already contain packed weights"),
        "expected packed requant error, got {err}"
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn serve_packed_checkpoint_eager_load_without_mmap() {
    let mut opts = tiny_opts(Some("ternary"));
    opts.quant_group_size = Some(8);
    let loaded = load_model(&opts).unwrap();
    let path = std::env::temp_dir().join(format!(
        "bitty_serve_packed_eager_{:?}.bittyq",
        std::thread::current().id()
    ));
    loaded.model.save_quantized(&path).unwrap();

    let packed = ModelLoadOptions {
        model: Some(path.display().to_string()),
        mmap: false,
        ..Default::default()
    };
    assert_quantized_generate(&packed, "packed ternary eager");
    std::fs::remove_file(&path).ok();
}

#[test]
fn serve_kv_cache_q8_flag_smoke() {
    let mut opts = tiny_opts(None);
    opts.kv_cache = Some("q8".to_string());
    let loaded = load_model(&opts).expect("q8 kv load");
    let mut model = loaded.model;
    assert_eq!(model.kv_cache_dtype, bitllm_runtime::KvCacheDType::Q8);
    assert_eq!(
        model.cache.as_ref().map(|c| c.dtype),
        Some(bitllm_runtime::KvCacheDType::Q8)
    );
    let sampler = Sampler::greedy();
    let generated = model.generate(&[1, 2, 3, 4], 4, &sampler);
    assert_eq!(generated.len(), 4);
    model.clear_cache();
    let logits = model.forward(&[1, 2, 3]);
    assert!(logits.as_f32_slice().iter().all(|v| v.is_finite()));

    let mut bad = tiny_opts(None);
    bad.kv_cache = Some("fp16".to_string());
    let err = match load_model(&bad) {
        Ok(_) => panic!("expected unknown kv-cache dtype error"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("fp32 or q8"),
        "expected dtype parse error, got {err}"
    );
}
