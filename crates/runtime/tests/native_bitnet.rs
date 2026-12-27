//! Native HuggingFace BitNet U8 and GGUF TQ1_0/TQ2_0 load, FP32 vs quantized
//! parity, and `.bittyq` v3 round-trip.

use bitllm_quantization::ternary_dequantize;
use bitllm_runtime::config::{Activation, Architecture, ModelConfig};
use bitllm_runtime::gguf::GgufLoader;
use bitllm_runtime::gguf_ternary::{encode_tq2_0_block, TQ2_0_BLOCK_BYTES};
use bitllm_runtime::hf_bitnet::{hf_pack_ternary, hf_packed_to_quantized};
use bitllm_runtime::native_ternary::{load_hf_bitnet_fp32, load_hf_bitnet_native};
use bitllm_runtime::{Model, SafeTensorsArchive};
use std::fs;
use std::path::{Path, PathBuf};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bitty_native_bitnet_{tag}_{:?}",
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_bitnet_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 16,
        hidden_size: 8,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: Some(2),
        intermediate_size: 16,
        norm_eps: 1e-5,
        max_seq_len: 32,
        rope_theta: 500000.0,
        tie_word_embeddings: true,
        sub_ln: true,
        architecture: Architecture::BitNet,
        activation: Activation::Relu2Gated,
        ..ModelConfig::tiny_test()
    }
}

fn ternary_pattern(n: usize, seed: u32) -> Vec<i8> {
    (0..n)
        .map(|i| match (i as u32).wrapping_add(seed) % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect()
}

fn write_safetensors_mixed(path: &Path, tensors: &[(String, &'static str, Vec<u8>, Vec<usize>)]) {
    let mut header_map = serde_json::Map::new();
    let mut data = Vec::new();
    let mut offset = 0usize;
    for (name, dtype, bytes, shape) in tensors {
        header_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()]
            }),
        );
        offset += bytes.len();
        data.extend_from_slice(bytes);
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    fs::write(path, file).unwrap();
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_tiny_hf_bitnet(dir: &Path, scale: f32) -> ModelConfig {
    let cfg = tiny_bitnet_config();
    let hidden = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let vocab = cfg.vocab_size;
    let mut tensors: Vec<(String, &'static str, Vec<u8>, Vec<usize>)> = Vec::new();

    let embed: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    tensors.push((
        "model.embed_tokens.weight".into(),
        "F32",
        f32_bytes(&embed),
        vec![vocab, hidden],
    ));
    tensors.push((
        "model.norm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    ));

    let projections = [
        ("self_attn.q_proj", hidden, hidden, 1u32),
        ("self_attn.k_proj", hidden, hidden, 2),
        ("self_attn.v_proj", hidden, hidden, 3),
        ("self_attn.o_proj", hidden, hidden, 4),
        ("mlp.gate_proj", ff, hidden, 5),
        ("mlp.up_proj", ff, hidden, 6),
        ("mlp.down_proj", hidden, ff, 7),
    ];
    for (name, out, inn, seed) in projections {
        let ternary = ternary_pattern(out * inn, seed);
        let packed = hf_pack_ternary(&ternary, out, inn).unwrap();
        tensors.push((
            format!("model.layers.0.{name}.weight"),
            "U8",
            packed,
            vec![out / 4, inn],
        ));
        tensors.push((
            format!("model.layers.0.{name}.weight_scale"),
            "F32",
            f32_bytes(&[scale]),
            vec![1],
        ));
    }
    tensors.push((
        "model.layers.0.input_layernorm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    ));
    tensors.push((
        "model.layers.0.post_attention_layernorm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    ));
    tensors.push((
        "model.layers.0.self_attn.attn_sub_norm.weight".into(),
        "F32",
        f32_bytes(&vec![0.9; hidden]),
        vec![hidden],
    ));
    tensors.push((
        "model.layers.0.mlp.ffn_sub_norm.weight".into(),
        "F32",
        f32_bytes(&vec![1.1; ff]),
        vec![ff],
    ));

    write_safetensors_mixed(&dir.join("model.safetensors"), &tensors);
    fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "architectures": ["BitNetForCausalLM"],
            "model_type": "bitnet",
            "hidden_act": "relu2",
            "hidden_size": hidden,
            "intermediate_size": ff,
            "num_attention_heads": cfg.num_heads,
            "num_hidden_layers": 1,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 32,
            "rope_theta": 500000.0,
            "tie_word_embeddings": true,
            "vocab_size": vocab
        })
        .to_string(),
    )
    .unwrap();
    cfg
}

fn max_abs_diff(a: &bitllm_tensor::Tensor, b: &bitllm_tensor::Tensor) -> f32 {
    a.as_f32_slice()
        .iter()
        .zip(b.as_f32_slice())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn hf_native_load_matches_fp32_dequant_prefill_and_decode() {
    let dir = temp_dir("hf");
    let cfg = write_tiny_hf_bitnet(&dir, 1.21875);
    let archive = SafeTensorsArchive::open(dir.join("model.safetensors")).unwrap();

    let native = load_hf_bitnet_native(&archive, &cfg).unwrap();
    assert!(native.is_quantized());
    assert!(native.layers.is_empty());
    let layer = &native.bit_layers.as_ref().unwrap()[0];
    assert!(layer.attention.attn_sub_norm.is_some());
    assert!(layer.ffn_sub_norm.is_some());
    assert_eq!(layer.attention.q_proj.weight_q.scales, vec![1.21875]);

    let mut fp32 = Model::new(cfg.clone());
    load_hf_bitnet_fp32(&mut fp32, &archive, &cfg).unwrap();
    assert!(!fp32.is_quantized());
    assert!(fp32.layers[0].attention.attn_sub_norm.is_some());
    assert!(fp32.layers[0].ffn_sub_norm.is_some());

    // Native packed weights dequantized with the checkpoint scale must match
    // the FP32 reconstruction exactly (no requant).
    let dequant = ternary_dequantize(&layer.attention.q_proj.weight_q);
    let diff = max_abs_diff(&dequant, &fp32.layers[0].attention.q_proj.weight);
    assert!(diff < 1e-6, "native vs FP32 q_proj max abs {diff}");

    let tokens = [1u32, 2, 3, 4];
    let mut native = native;
    native.bit_layers.as_mut().unwrap()[0].attention.q_proj.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].attention.k_proj.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].attention.v_proj.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].attention.o_proj.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].ffn_up.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].ffn_gate.a8 = false;
    native.bit_layers.as_mut().unwrap()[0].ffn_down.a8 = false;

    let fp_logits = fp32.forward(&tokens);
    let q_logits = native.forward(&tokens);
    let logit_diff = max_abs_diff(&fp_logits, &q_logits);
    assert!(
        logit_diff < 5e-3,
        "FP32 vs native ternary prefill diverged: {logit_diff}"
    );

    fp32.clear_cache();
    native.clear_cache();
    let _ = fp32.forward(&tokens[..3]);
    let _ = native.forward(&tokens[..3]);
    let fp_dec = fp32.forward(&[tokens[3]]);
    let q_dec = native.forward(&[tokens[3]]);
    let dec_diff = max_abs_diff(&fp_dec, &q_dec);
    assert!(
        dec_diff < 5e-3,
        "FP32 vs native ternary decode diverged: {dec_diff}"
    );

    native.clear_cache();
    let sampler = bitllm_runtime::Sampler::greedy();
    let prompts: Vec<&[u32]> = vec![&[1, 2], &[3, 4, 5], &[6], &[7, 8]];
    let batched = native.generate_batch(&prompts, 3, &sampler, None);
    assert_eq!(batched.len(), 4);
    for seq in &batched {
        assert_eq!(seq.len(), 3);
    }
}

#[test]
fn hf_native_bittyq_roundtrip_mmap() {
    let dir = temp_dir("bittyq");
    let cfg = write_tiny_hf_bitnet(&dir, 0.75);
    let archive = SafeTensorsArchive::open(dir.join("model.safetensors")).unwrap();
    let native = load_hf_bitnet_native(&archive, &cfg).unwrap();
    let path = dir.join("model.bittyq");
    native.save_quantized(&path).unwrap();

    let loaded = Model::load_quantized_mmap(&path).unwrap();
    assert!(loaded.is_quantized());
    assert!(loaded.config.sub_ln);
    assert_eq!(loaded.config.activation, Activation::Relu2Gated);
    let a = &native.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .weight_q;
    let b = &loaded.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .weight_q;
    assert_eq!(a.data.as_slice(), b.data.as_slice());
    assert_eq!(a.scales, b.scales);

    let tokens = [1u32, 3, 5];
    let mut native = native;
    let mut loaded = loaded;
    let d = max_abs_diff(&native.forward(&tokens), &loaded.forward(&tokens));
    assert!(d < 1e-5, "bittyq mmap reload diverged: {d}");
}

#[test]
fn hf_pack_to_quantized_helper_matches_loader() {
    let ternary = ternary_pattern(8 * 8, 9);
    let packed = hf_pack_ternary(&ternary, 8, 8).unwrap();
    let qt = hf_packed_to_quantized(&packed, &[2, 8], 1.5).unwrap();
    let dequant = ternary_dequantize(&qt);
    for (i, &t) in ternary.iter().enumerate() {
        assert!((dequant.get_flat_f32(i) - t as f32 * 1.5).abs() < 1e-6);
    }
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}
fn write_kv_string(buf: &mut Vec<u8>, key: &str, val: &str) {
    write_str(buf, key);
    write_u32(buf, 8);
    write_str(buf, val);
}
fn write_kv_u64(buf: &mut Vec<u8>, key: &str, val: u64) {
    write_str(buf, key);
    write_u32(buf, 10);
    write_u64(buf, val);
}
fn write_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    write_str(buf, key);
    write_u32(buf, 6);
    buf.extend_from_slice(&val.to_le_bytes());
}

#[test]
fn gguf_tq2_native_dequant_matches_loader_math() {
    // One TQ2_0 row of 256 ternary values, ggml dims [256, 1] → torch [1, 256].
    let mut ternary = [0i8; 256];
    for (i, slot) in ternary.iter_mut().enumerate() {
        *slot = match i % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
    }
    let block = encode_tq2_0_block(&ternary, 1.25);
    assert_eq!(block.len(), TQ2_0_BLOCK_BYTES);

    let mut buf = Vec::new();
    write_u32(&mut buf, 0x4655_4747);
    write_u32(&mut buf, 3);
    write_u64(&mut buf, 1); // tensors
    write_u64(&mut buf, 8); // metadata
    write_kv_string(&mut buf, "general.architecture", "bitnet");
    write_kv_u64(&mut buf, "general.alignment", 32);
    write_kv_u64(&mut buf, "bitnet.block_count", 1);
    write_kv_u64(&mut buf, "bitnet.embedding_length", 256);
    write_kv_u64(&mut buf, "bitnet.attention.head_count", 4);
    write_kv_u64(&mut buf, "bitnet.feed_forward_length", 256);
    write_kv_f32(&mut buf, "bitnet.rope.freq_base", 500000.0);
    write_kv_string(&mut buf, "bitnet.hidden_activation", "relu2");

    write_str(&mut buf, "blk.0.attn_q.weight");
    write_u32(&mut buf, 2);
    write_u64(&mut buf, 256); // ne0 = in
    write_u64(&mut buf, 1); // ne1 = out
    write_u32(&mut buf, 35); // TQ2_0
    write_u64(&mut buf, 0);

    let header_end = buf.len() as u64;
    let data_start = (header_end + 31) & !31;
    buf.extend(std::iter::repeat_n(0u8, (data_start - header_end) as usize));
    buf.extend_from_slice(&block);

    let path = temp_dir("gguf").join("tiny.gguf");
    fs::write(&path, &buf).unwrap();
    let loader = GgufLoader::load(&path).unwrap();
    let cfg = loader.config_from_metadata().unwrap();
    assert_eq!(cfg.architecture, Architecture::BitNet);
    assert!(cfg.sub_ln);
    assert_eq!(cfg.activation, Activation::Relu2Gated);

    let t = loader.load_tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(t.shape(), &[256, 1]);
    for (i, &trit) in ternary.iter().enumerate() {
        let expect = trit as f32 * 1.25;
        assert!(
            (t.get_flat_f32(i) - expect).abs() < 1e-4,
            "TQ2_0 dequant idx {i}: {} vs {expect}",
            t.get_flat_f32(i)
        );
    }
}
