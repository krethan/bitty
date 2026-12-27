//! Synthetic end-to-end coverage for Llama 3, Qwen 2.5, and Gemma 2:
//! SafeTensors (including sharded) → forward → `.bittyq` ternary/Q4 with
//! F16/Q8 embeddings → mmap reload → decode / prefill / batched / KV parity,
//! plus GGUF fixtures that match the SafeTensors reference.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::{Architecture, ModelConfig};
use bitllm_runtime::{
    load_safetensors_archive_weights, EmbedDType, KvCacheDType, Model, SafeTensorsArchive,
};
use bitllm_tensor::Tensor;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const VOCAB: usize = 32;
const HIDDEN: usize = 16;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const LAYERS: usize = 2;
const FF: usize = 32;
const TOKENS: [u32; 6] = [1, 3, 5, 7, 2, 4];

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bitty_multi_arch_{tag}_{:?}",
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn seq(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1103515245).wrapping_add(seed) % 1000) as f32;
            (x / 1000.0 - 0.5) * 0.25
        })
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<f32>, Vec<usize>)]) {
    let mut header_map = serde_json::Map::new();
    let mut data_blob = Vec::new();
    let mut offset = 0usize;
    for (name, data, shape) in tensors {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let len = bytes.len();
        header_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + len]
            }),
        );
        data_blob.extend_from_slice(&bytes);
        offset += len;
    }
    let header = serde_json::Value::Object(header_map);
    let header_bytes = serde_json::to_string(&header).unwrap().into_bytes();
    let mut file = Vec::new();
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&data_blob);
    fs::write(path, file).unwrap();
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn last_row(logits: &Tensor) -> Vec<f32> {
    let vocab = logits.shape()[1];
    let rows = logits.shape()[0];
    logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
}

fn llama3_config_json() -> String {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "intermediate_size": FF,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8
        }
    })
    .to_string()
}

fn qwen_config_json() -> String {
    serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "intermediate_size": FF,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": true
    })
    .to_string()
}

fn gemma2_config_json() -> String {
    serde_json::json!({
        "architectures": ["Gemma2ForCausalLM"],
        "model_type": "gemma2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": FF,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "sliding_window": 4,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "query_pre_attn_scalar": 16.0,
        "tie_word_embeddings": true,
        "hidden_act": "gelu_pytorch_tanh"
    })
    .to_string()
}

#[derive(Clone, Copy)]
enum Family {
    Llama3,
    Qwen25,
    Gemma2,
}

fn hf_tensors(family: Family) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let q_out = HEADS * HEAD_DIM;
    let kv_out = KV_HEADS * HEAD_DIM;
    let mut tensors = Vec::new();
    tensors.push((
        "model.embed_tokens.weight".into(),
        seq(VOCAB * HIDDEN, 1),
        vec![VOCAB, HIDDEN],
    ));
    tensors.push(("model.norm.weight".into(), vec![1.0; HIDDEN], vec![HIDDEN]));
    if !matches!(family, Family::Qwen25 | Family::Gemma2) {
        tensors.push((
            "lm_head.weight".into(),
            seq(VOCAB * HIDDEN, 2),
            vec![VOCAB, HIDDEN],
        ));
    }
    for i in 0..LAYERS {
        let s = (i as u32 + 1) * 17;
        tensors.push((
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            seq(q_out * HIDDEN, s),
            vec![q_out, HIDDEN],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            seq(kv_out * HIDDEN, s + 1),
            vec![kv_out, HIDDEN],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            seq(kv_out * HIDDEN, s + 2),
            vec![kv_out, HIDDEN],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            seq(HIDDEN * q_out, s + 3),
            vec![HIDDEN, q_out],
        ));
        if matches!(family, Family::Qwen25) {
            tensors.push((
                format!("model.layers.{i}.self_attn.q_proj.bias"),
                seq(q_out, s + 4).into_iter().map(|v| v + 0.05).collect(),
                vec![q_out],
            ));
            tensors.push((
                format!("model.layers.{i}.self_attn.k_proj.bias"),
                seq(kv_out, s + 5).into_iter().map(|v| v - 0.03).collect(),
                vec![kv_out],
            ));
            tensors.push((
                format!("model.layers.{i}.self_attn.v_proj.bias"),
                seq(kv_out, s + 6).into_iter().map(|v| v + 0.02).collect(),
                vec![kv_out],
            ));
        }
        tensors.push((
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            seq(FF * HIDDEN, s + 7),
            vec![FF, HIDDEN],
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.up_proj.weight"),
            seq(FF * HIDDEN, s + 8),
            vec![FF, HIDDEN],
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.down_proj.weight"),
            seq(HIDDEN * FF, s + 9),
            vec![HIDDEN, FF],
        ));
        tensors.push((
            format!("model.layers.{i}.input_layernorm.weight"),
            vec![0.9; HIDDEN],
            vec![HIDDEN],
        ));
        match family {
            Family::Gemma2 => {
                tensors.push((
                    format!("model.layers.{i}.post_attention_layernorm.weight"),
                    vec![0.1; HIDDEN],
                    vec![HIDDEN],
                ));
                tensors.push((
                    format!("model.layers.{i}.pre_feedforward_layernorm.weight"),
                    vec![0.2; HIDDEN],
                    vec![HIDDEN],
                ));
                tensors.push((
                    format!("model.layers.{i}.post_feedforward_layernorm.weight"),
                    vec![0.3; HIDDEN],
                    vec![HIDDEN],
                ));
            }
            _ => {
                tensors.push((
                    format!("model.layers.{i}.post_attention_layernorm.weight"),
                    vec![1.1; HIDDEN],
                    vec![HIDDEN],
                ));
            }
        }
    }
    tensors
}

fn write_hf_dir(dir: &Path, family: Family, sharded: bool) {
    let config = match family {
        Family::Llama3 => llama3_config_json(),
        Family::Qwen25 => qwen_config_json(),
        Family::Gemma2 => gemma2_config_json(),
    };
    fs::write(dir.join("config.json"), config).unwrap();
    let tensors = hf_tensors(family);
    if sharded {
        let mid = tensors.len() / 2;
        let shard0 = "model-00001-of-00002.safetensors";
        let shard1 = "model-00002-of-00002.safetensors";
        write_safetensors(&dir.join(shard0), &tensors[..mid]);
        write_safetensors(&dir.join(shard1), &tensors[mid..]);
        let mut weight_map = HashMap::new();
        for (name, _, _) in &tensors[..mid] {
            weight_map.insert(name.clone(), shard0);
        }
        for (name, _, _) in &tensors[mid..] {
            weight_map.insert(name.clone(), shard1);
        }
        let index = serde_json::json!({
            "metadata": {"total_size": 1},
            "weight_map": weight_map
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();
    } else {
        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }
}

fn load_hf(dir: &Path) -> Model {
    let json = fs::read_to_string(dir.join("config.json")).unwrap();
    let config = ModelConfig::from_huggingface_json(&json).unwrap();
    let archive = SafeTensorsArchive::open(dir).unwrap();
    let mut model = Model::new(config.clone());
    let stats = load_safetensors_archive_weights(&mut model, &archive, &config, None);
    assert!(
        stats.skipped.is_empty(),
        "skipped tensors: {:?}",
        stats.skipped
    );
    model
}

fn assert_decode_matches_prefill(model: &mut Model, label: &str, tol: f32) {
    model.clear_cache();
    let full = model.forward(&TOKENS);
    let rows: Vec<Vec<f32>> = (0..TOKENS.len())
        .map(|i| {
            let v = model.config.vocab_size;
            full.as_f32_slice()[i * v..(i + 1) * v].to_vec()
        })
        .collect();
    model.clear_cache();
    for (i, _) in TOKENS.iter().enumerate() {
        let step = model.forward(&TOKENS[i..i + 1]);
        let diff = max_abs_diff(&last_row(&step), &rows[i]);
        assert!(
            diff < tol,
            "{label}: decode step {i} diverged from prefill (max abs {diff}, tol {tol})"
        );
    }
}

fn assert_batched_matches_single(model: &mut Model, label: &str, tol: f32) {
    model.reserve_cache_batch(1);
    model.clear_cache();
    let _ = model.forward(&TOKENS[..3]);
    let single = last_row(&model.forward(&[TOKENS[3]]));

    model.reserve_cache_batch(2);
    model.cache.as_mut().unwrap().clear_slot(0);
    model.cache.as_mut().unwrap().clear_slot(1);
    let _ = model.forward_slot(&TOKENS[..3], 0, None);
    let _ = model.forward_slot(&TOKENS[..2], 1, None);
    let batched = model.forward_batch_decode_slots(&[TOKENS[3], TOKENS[2]], &[0, 1], &[3, 2], None);
    let vocab = model.config.vocab_size;
    let row0 = &batched.as_f32_slice()[..vocab];
    let diff = max_abs_diff(row0, &single);
    assert!(
        diff < tol,
        "{label}: batched decode diverged from single decode (max abs {diff})"
    );
}

fn quantize_round_trip(fp32: &Model, scheme: &str, embed: EmbedDType, dir: &Path, label: &str) {
    let mut quantized = fp32.deep_clone();
    match scheme {
        "ternary" => quantized.quantize_with_config(&QuantConfig::ternary_grouped(8).without_a8()),
        "q4" => quantized.quantize_with_config(&QuantConfig::q4_grouped(8).without_a8()),
        other => panic!("unknown scheme {other}"),
    }
    quantized
        .compress_embed_lm_head(embed, embed)
        .expect("compress embeddings");
    let path = dir.join(format!("{label}.bittyq"));
    quantized.save_quantized(&path).unwrap();
    let mut loaded = Model::load_quantized_mmap(&path).unwrap();
    assert!(loaded.is_quantized());
    assert_eq!(loaded.embed_dtype(), embed);

    loaded.set_kv_cache_dtype(KvCacheDType::Fp32);
    assert_decode_matches_prefill(&mut loaded, &format!("{label} fp32-kv"), 3e-4);
    loaded.set_kv_cache_dtype(KvCacheDType::Q8);
    assert_decode_matches_prefill(&mut loaded, &format!("{label} q8-kv"), 3e-3);
    loaded.set_kv_cache_dtype(KvCacheDType::Fp32);
    assert_batched_matches_single(&mut loaded, label, 3e-4);

    // Architecture knobs must survive the packed round-trip.
    assert_eq!(loaded.config.architecture, fp32.config.architecture);
    assert_eq!(loaded.config.rope_theta, fp32.config.rope_theta);
    assert_eq!(loaded.config.post_attn_norm, fp32.config.post_attn_norm);
    assert_eq!(loaded.config.post_ffn_norm, fp32.config.post_ffn_norm);
    assert_eq!(
        loaded.config.sliding_window_alternating,
        fp32.config.sliding_window_alternating
    );
    if fp32.config.architecture == Architecture::Qwen2 {
        assert!(
            loaded.bit_layers.as_ref().unwrap()[0]
                .attention
                .q_proj
                .bias
                .is_some(),
            "{label}: Qwen QKV bias missing after mmap reload"
        );
    }
    if fp32.config.post_attn_norm {
        assert!(
            loaded.bit_layers.as_ref().unwrap()[0]
                .post_attn_norm
                .is_some(),
            "{label}: Gemma2 post-attn norm missing after mmap reload"
        );
    }
}

fn run_safetensors_family(family: Family, sharded: bool, tag: &str) {
    let dir = temp_dir(tag);
    write_hf_dir(&dir, family, sharded);
    let mut fp32 = load_hf(&dir);
    fp32.clear_cache();
    let logits = fp32.forward(&TOKENS);
    assert!(
        logits.as_f32_slice().iter().all(|v| v.is_finite()),
        "{tag}: non-finite FP32 logits"
    );
    match family {
        Family::Llama3 => {
            assert_eq!(fp32.config.rope_theta, 500000.0);
            assert!(fp32.config.rope_scaling.as_ref().unwrap().is_llama3());
            assert_eq!(fp32.config.num_kv_heads(), KV_HEADS);
        }
        Family::Qwen25 => {
            assert_eq!(fp32.config.architecture, Architecture::Qwen2);
            assert!(fp32.layers[0].attention.q_proj.bias.is_some());
            assert!(fp32.layers[0].attention.k_proj.bias.is_some());
            assert!(fp32.layers[0].attention.v_proj.bias.is_some());
            let mut no_bias = fp32.deep_clone();
            for layer in &mut no_bias.layers {
                layer.attention.q_proj.bias = None;
                layer.attention.k_proj.bias = None;
                layer.attention.v_proj.bias = None;
            }
            fp32.clear_cache();
            no_bias.clear_cache();
            let a = fp32.forward(&TOKENS);
            let b = no_bias.forward(&TOKENS);
            assert!(
                max_abs_diff(a.as_f32_slice(), b.as_f32_slice()) > 1e-4,
                "Qwen QKV biases must change the forward pass"
            );
        }
        Family::Gemma2 => {
            assert!(fp32.config.post_attn_norm);
            assert!(fp32.config.post_ffn_norm);
            assert!(fp32.config.one_centered_norm);
            assert!(fp32.config.sliding_window_alternating);
            assert_eq!(fp32.config.attn_logit_softcap, Some(50.0));
            assert_eq!(fp32.config.query_pre_attn_scalar, Some(16.0));
            assert!(fp32.layers[0].post_attn_norm.is_some());
            assert!((fp32.config.embed_scale_value() - (HIDDEN as f32).sqrt()).abs() < 1e-6);
        }
    }

    {
        let mut probe = fp32.deep_clone();
        assert_decode_matches_prefill(&mut probe, &format!("{tag} fp32"), 2e-4);
    }
    quantize_round_trip(
        &fp32,
        "ternary",
        EmbedDType::F16,
        &dir,
        &format!("{tag}_tern_f16"),
    );
    quantize_round_trip(&fp32, "q4", EmbedDType::Q8, &dir, &format!("{tag}_q4_q8"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn llama3_sharded_safetensors_quantized_round_trip() {
    run_safetensors_family(Family::Llama3, true, "llama3");
}

#[test]
fn qwen25_safetensors_qkv_bias_quantized_round_trip() {
    run_safetensors_family(Family::Qwen25, false, "qwen25");
}

#[test]
fn gemma2_safetensors_sandwich_quantized_round_trip() {
    run_safetensors_family(Family::Gemma2, false, "gemma2");
}

// --- GGUF fixtures ---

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

fn gguf_from_hf(family: Family) -> Vec<u8> {
    let arch = match family {
        Family::Llama3 => "llama",
        Family::Qwen25 => "qwen2",
        Family::Gemma2 => "gemma2",
    };
    let hf = hf_tensors(family);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for (name, data, shape) in hf {
        let gguf_name = hf_to_gguf_name(&name, family);
        let mut dims: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        dims.reverse();
        tensors.push((gguf_name, dims, data));
    }

    let mut n_meta = 12u64;
    if matches!(family, Family::Llama3) {
        n_meta += 5;
    }
    if matches!(family, Family::Gemma2) {
        n_meta += 4;
    }
    if matches!(family, Family::Qwen25 | Family::Gemma2) {
        n_meta += 1;
    }
    let theta = match family {
        Family::Llama3 => 500000.0,
        Family::Qwen25 => 1_000_000.0,
        Family::Gemma2 => 10000.0,
    };
    let eps = match family {
        Family::Llama3 => 1e-5,
        Family::Qwen25 | Family::Gemma2 => 1e-6,
    };
    let tokens: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
    let token_refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();

    let mut buf = Vec::new();
    w_u32(&mut buf, 0x4655_4747);
    w_u32(&mut buf, 3);
    w_u64(&mut buf, tensors.len() as u64);
    w_u64(&mut buf, n_meta);
    w_kv_string(&mut buf, "general.architecture", arch);
    w_kv_u64(&mut buf, "general.alignment", 32);
    w_kv_u64(&mut buf, &format!("{arch}.block_count"), LAYERS as u64);
    w_kv_u64(&mut buf, &format!("{arch}.embedding_length"), HIDDEN as u64);
    w_kv_u64(
        &mut buf,
        &format!("{arch}.attention.head_count"),
        HEADS as u64,
    );
    w_kv_u64(
        &mut buf,
        &format!("{arch}.attention.head_count_kv"),
        KV_HEADS as u64,
    );
    w_kv_u64(
        &mut buf,
        &format!("{arch}.attention.key_length"),
        HEAD_DIM as u64,
    );
    w_kv_u64(&mut buf, &format!("{arch}.feed_forward_length"), FF as u64);
    w_kv_u64(&mut buf, &format!("{arch}.context_length"), 64);
    w_kv_f32(
        &mut buf,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        eps,
    );
    w_kv_f32(&mut buf, &format!("{arch}.rope.freq_base"), theta);
    if matches!(family, Family::Llama3) {
        w_kv_string(&mut buf, "llama.rope.scaling.type", "llama3");
        w_kv_f32(&mut buf, "llama.rope.scaling.factor", 8.0);
        w_kv_f32(&mut buf, "llama.rope.scaling.low_freq_factor", 1.0);
        w_kv_f32(&mut buf, "llama.rope.scaling.high_freq_factor", 4.0);
        w_kv_u64(&mut buf, "llama.rope.scaling.original_context_length", 8);
    }
    if matches!(family, Family::Gemma2) {
        w_kv_u64(&mut buf, "gemma2.attention.sliding_window", 4);
        w_kv_f32(&mut buf, "gemma2.attention.logit_softcapping", 50.0);
        w_kv_f32(&mut buf, "gemma2.final_logit_softcapping", 30.0);
        w_kv_f32(&mut buf, "gemma2.attention.query_pre_attn_scalar", 16.0);
    }
    if matches!(family, Family::Qwen25 | Family::Gemma2) {
        w_str(&mut buf, &format!("{arch}.tie_word_embeddings"));
        w_u32(&mut buf, 7);
        buf.push(1);
    }
    w_kv_string_array(&mut buf, "tokenizer.ggml.tokens", &token_refs);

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
    for (_, _, data) in &tensors {
        for &val in data {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
    buf
}

fn hf_to_gguf_name(name: &str, family: Family) -> String {
    if name == "model.embed_tokens.weight" {
        return "token_embd.weight".into();
    }
    if name == "model.norm.weight" {
        return "output_norm.weight".into();
    }
    if name == "lm_head.weight" {
        return "output.weight".into();
    }
    let rest = name.strip_prefix("model.layers.").unwrap();
    let (idx, tail) = rest.split_once('.').unwrap();
    let mapped = match tail {
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => {
            if matches!(family, Family::Gemma2) {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            }
        }
        "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
        "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
        other => other,
    };
    format!("blk.{idx}.{mapped}")
}

fn load_gguf(path: &Path) -> Model {
    let loader = bitllm_runtime::gguf::GgufLoader::load(path).unwrap();
    let config = loader.config_from_metadata().unwrap();
    let mut model = Model::new(config.clone());
    let mut lm_head_loaded = false;
    for name in loader.tensor_names() {
        let target = bitllm_runtime::gguf::GgufWeightMapper::map_weight(name);
        if matches!(target, bitllm_runtime::WeightTarget::LmHead) {
            lm_head_loaded = true;
        }
        let tensor = loader.load_tensor(name).unwrap();
        let tensor = bitllm_runtime::gguf::to_torch_layout(tensor);
        assert!(
            bitllm_runtime::apply_weight_target(&mut model, &target, tensor),
            "failed to apply {name} -> {target:?}"
        );
    }
    if config.tie_word_embeddings || !lm_head_loaded {
        model.tie_embeddings();
    }
    model
}

fn gguf_matches_safetensors(family: Family, tag: &str) {
    let dir = temp_dir(tag);
    write_hf_dir(&dir, family, false);
    let mut st = load_hf(&dir);
    let gguf_path = dir.join("model.gguf");
    fs::write(&gguf_path, gguf_from_hf(family)).unwrap();
    let mut gg = load_gguf(&gguf_path);
    st.clear_cache();
    gg.clear_cache();
    let a = st.forward(&TOKENS);
    let b = gg.forward(&TOKENS);
    let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    assert!(
        diff < 1e-5,
        "{tag}: GGUF logits diverged from SafeTensors (max abs {diff})"
    );

    gg.quantize_with_config(&QuantConfig::ternary_grouped(8).without_a8());
    let packed = dir.join("from_gguf.bittyq");
    gg.save_quantized(&packed).unwrap();
    let mut loaded = Model::load_quantized_mmap(&packed).unwrap();
    assert_decode_matches_prefill(&mut loaded, tag, 3e-4);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn llama3_gguf_matches_safetensors_and_converts() {
    gguf_matches_safetensors(Family::Llama3, "llama3_gguf");
}

#[test]
fn qwen25_gguf_qkv_bias_matches_safetensors() {
    gguf_matches_safetensors(Family::Qwen25, "qwen25_gguf");
}

#[test]
fn gemma2_gguf_matches_safetensors_and_converts() {
    gguf_matches_safetensors(Family::Gemma2, "gemma2_gguf");
}
