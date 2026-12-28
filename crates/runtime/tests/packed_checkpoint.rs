//! Packed quantized checkpoint round-trip: save/load must reconstruct the
//! exact in-memory packed model (prefill + KV-cache decode logits) for ternary
//! and Q4, including BitNet, outliers, A8, and multi-architecture graphs.

use bitllm_quantization::{QuantConfig, QuantScheme, ScaleMode};
use bitllm_runtime::config::{Activation, Architecture, ModelConfig, NormType};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::Model;
use bitllm_tensor::Tensor;
use std::fs;
use std::io;
use std::path::PathBuf;

fn fill_linear(linear: &mut Linear, seed: u32) {
    let n = linear.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1103515245).wrapping_add(seed) % 1000) as f32;
            (x / 1000.0 - 0.5) * 0.2
        })
        .collect();
    linear.weight = Tensor::from_slice(&data, linear.weight.shape());
    if let Some(bias) = linear.bias.as_mut() {
        let b: Vec<f32> = (0..bias.num_elements())
            .map(|i| 0.01 * ((i as i32 % 5) - 2) as f32)
            .collect();
        *bias = Tensor::from_slice(&b, bias.shape());
    }
}

fn fill_norm(weight: &mut Tensor, seed: u32) {
    let n = weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| 0.8 + 0.05 * (((i as u32).wrapping_add(seed) % 7) as f32))
        .collect();
    *weight = Tensor::from_slice(&data, weight.shape());
}

fn randomize_model(model: &mut Model) {
    let n = model.embedding.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| (((i * 17) % 97) as f32 / 97.0 - 0.5) * 0.3)
        .collect();
    model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());

    if let Some(ref mut pe) = model.pos_embedding {
        let n = pe.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i * 13) % 89) as f32 / 89.0 - 0.5) * 0.1)
            .collect();
        *pe = Tensor::from_slice(&data, pe.shape());
    }

    fill_norm(&mut model.norm.weight, 3);
    if let Some(bias) = model.norm.bias.as_mut() {
        let b = vec![0.02f32; bias.num_elements()];
        *bias = Tensor::from_slice(&b, bias.shape());
    }
    fill_linear(&mut model.lm_head, 99);

    for (li, layer) in model.layers.iter_mut().enumerate() {
        let s = (li as u32 + 1) * 17;
        fill_linear(&mut layer.attention.q_proj, s);
        fill_linear(&mut layer.attention.k_proj, s + 1);
        fill_linear(&mut layer.attention.v_proj, s + 2);
        fill_linear(&mut layer.attention.o_proj, s + 3);
        fill_linear(&mut layer.ffn_up, s + 4);
        fill_linear(&mut layer.ffn_gate, s + 5);
        fill_linear(&mut layer.ffn_down, s + 6);
        fill_norm(&mut layer.attn_norm.weight, s + 7);
        fill_norm(&mut layer.ffn_norm.weight, s + 8);
        if let Some(ref mut n) = layer.post_ffn_norm {
            fill_norm(&mut n.weight, s + 9);
        }
        if let Some(ref mut n) = layer.attention.q_norm {
            fill_norm(&mut n.weight, s + 10);
        }
        if let Some(ref mut n) = layer.attention.k_norm {
            fill_norm(&mut n.weight, s + 11);
        }
        if let Some(bias) = layer.attn_norm.bias.as_mut() {
            let b = vec![0.01f32; bias.num_elements()];
            *bias = Tensor::from_slice(&b, bias.shape());
        }
        if let Some(bias) = layer.ffn_norm.bias.as_mut() {
            let b = vec![0.01f32; bias.num_elements()];
            *bias = Tensor::from_slice(&b, bias.shape());
        }
    }
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bitty_ckpt_{tag}_{:?}.bittyq",
        std::thread::current().id()
    ))
}

fn last_row(logits: &Tensor) -> Vec<f32> {
    let shape = logits.shape();
    let vocab = shape[1];
    let rows = shape[0];
    logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_forward_parity(original: &mut Model, loaded: &mut Model, label: &str) {
    let tokens = [1u32, 2, 3, 4, 5];
    original.clear_cache();
    loaded.clear_cache();
    let a = original.forward(&tokens);
    let b = loaded.forward(&tokens);
    let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    assert!(
        diff == 0.0,
        "{label}: prefill logits diverged after packed load (max abs diff {diff})"
    );

    original.clear_cache();
    loaded.clear_cache();
    let _ = original.forward(&tokens[..3]);
    let _ = loaded.forward(&tokens[..3]);
    for tok in &tokens[3..] {
        let da = original.forward(&[*tok]);
        let db = loaded.forward(&[*tok]);
        let step = max_abs_diff(&last_row(&da), &last_row(&db));
        assert!(
            step == 0.0,
            "{label}: decode logits diverged after packed load (max abs diff {step})"
        );
    }
}

fn round_trip(config: ModelConfig, quant: &QuantConfig, label: &str, tied: bool) {
    let mut model = Model::new(config);
    randomize_model(&mut model);
    if tied {
        model.config.tie_word_embeddings = true;
        model.tie_embeddings();
    }
    model.quantize_with_config(quant);
    assert!(model.is_quantized());

    let path = temp_path(label);
    model.save_quantized(&path).unwrap();
    let mut loaded = Model::load_quantized(&path).unwrap();
    fs::remove_file(&path).ok();

    assert!(loaded.is_quantized());
    assert!(loaded.layers.is_empty());
    assert_eq!(
        loaded.bit_layers.as_ref().unwrap().len(),
        loaded.config.num_layers
    );
    assert_eq!(loaded.config.architecture, model.config.architecture);
    assert_eq!(loaded.config.tie_word_embeddings, tied);
    assert_eq!(
        loaded.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .data,
        model.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .data
    );
    assert_eq!(
        loaded.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .scales,
        model.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .scales
    );
    assert_eq!(
        loaded.embedding.weight.as_f32_slice(),
        model.embedding.weight.as_f32_slice()
    );
    if tied {
        assert_eq!(
            loaded.fp32_lm_head_weight().as_f32_slice(),
            loaded.embedding.weight.as_f32_slice()
        );
    }
    let orig_q = &model.bit_layers.as_ref().unwrap()[0].attention.q_proj;
    let load_q = &loaded.bit_layers.as_ref().unwrap()[0].attention.q_proj;
    assert_eq!(orig_q.a8, load_q.a8);
    assert_eq!(orig_q.weight_q.config.scheme, load_q.weight_q.config.scheme);
    assert_eq!(
        orig_q.weight_q.config.group_size,
        load_q.weight_q.config.group_size
    );
    match (&orig_q.weight_q.outliers, &load_q.weight_q.outliers) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.indices, b.indices);
            assert_eq!(a.values, b.values);
        }
        _ => panic!("{label}: outlier map mismatch"),
    }

    assert_forward_parity(&mut model, &mut loaded, label);
}

fn llama_cfg() -> ModelConfig {
    ModelConfig::tiny_test()
}

fn gemma_cfg() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Gemma,
        activation: Activation::GeluGated,
        qk_norm: true,
        post_ffn_norm: true,
        one_centered_norm: true,
        sliding_window: Some(16),
        attn_logit_softcap: Some(50.0),
        final_logit_softcap: Some(30.0),
        query_pre_attn_scalar: Some(16.0),
        ..ModelConfig::tiny_test()
    }
}

fn qwen_cfg() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Qwen2,
        num_kv_heads: Some(2),
        ..ModelConfig::tiny_test()
    }
}

fn phi_cfg() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Phi,
        activation: Activation::Gelu,
        norm_type: NormType::LayerNorm,
        use_rope: false,
        position_embeddings: Some(128),
        ..ModelConfig::tiny_test()
    }
}

fn gpt2_cfg() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Gpt2,
        activation: Activation::Gelu,
        norm_type: NormType::LayerNorm,
        use_rope: false,
        position_embeddings: Some(128),
        ..ModelConfig::tiny_test()
    }
}

fn mistral_cfg() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Mistral,
        num_kv_heads: Some(2),
        sliding_window: Some(16),
        ..ModelConfig::tiny_test()
    }
}

fn with_qwen_biases(model: &mut Model) {
    let hidden = model.config.hidden_size;
    let kv = model.config.num_kv_heads() * model.config.head_dim();
    for layer in model.layers.iter_mut() {
        layer.attention.q_proj.bias = Some(Tensor::from_slice(&vec![0.01f32; hidden], &[hidden]));
        layer.attention.k_proj.bias = Some(Tensor::from_slice(&vec![-0.02f32; kv], &[kv]));
        layer.attention.v_proj.bias = Some(Tensor::from_slice(&vec![0.015f32; kv], &[kv]));
    }
}

#[test]
fn ternary_default_round_trip() {
    round_trip(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8),
        "ternary_default",
        false,
    );
}

#[test]
fn ternary_bitnet_zero_threshold_round_trip() {
    let cfg = QuantConfig::ternary_bitnet_grouped(8);
    assert_eq!(cfg.scale_mode, ScaleMode::MeanAbs);
    assert_eq!(cfg.zero_threshold, 0.5);
    round_trip(llama_cfg(), &cfg, "ternary_bitnet", false);
}

#[test]
fn ternary_ungrouped_per_tensor_scale_round_trip() {
    round_trip(
        llama_cfg(),
        &QuantConfig::ternary(),
        "ternary_global",
        false,
    );
}

#[test]
fn ternary_outliers_round_trip() {
    round_trip(
        llama_cfg(),
        &QuantConfig::ternary_grouped_with_outliers(0.05, 8),
        "ternary_outliers",
        false,
    );
}

#[test]
fn ternary_a8_off_round_trip() {
    round_trip(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        "ternary_no_a8",
        false,
    );
}

#[test]
fn q4_group_sizes_and_a8_round_trip() {
    for gs in [2usize, 8, 16] {
        for a8 in [true, false] {
            let mut cfg = QuantConfig::q4_grouped(gs);
            cfg.a8 = a8;
            round_trip(llama_cfg(), &cfg, &format!("q4_gs{gs}_a8{a8}"), false);
        }
    }
}

#[test]
fn gemma2_post_ffn_softcap_round_trip() {
    round_trip(
        gemma_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        "gemma2",
        true,
    );
}

#[test]
fn qwen_gqa_biases_round_trip() {
    let mut model = Model::new(qwen_cfg());
    randomize_model(&mut model);
    with_qwen_biases(&mut model);
    model.quantize_with_config(&QuantConfig::q4_grouped(8));
    let path = temp_path("qwen_bias");
    model.save_quantized(&path).unwrap();
    let mut loaded = Model::load_quantized(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!(loaded.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .bias
        .is_some());
    assert_eq!(loaded.config.num_kv_heads(), 2);
    assert_forward_parity(&mut model, &mut loaded, "qwen_bias");
}

#[test]
fn phi_layernorm_positions_round_trip() {
    round_trip(
        phi_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        "phi",
        false,
    );
}

#[test]
fn gpt2_untied_head_round_trip() {
    round_trip(
        gpt2_cfg(),
        &QuantConfig::q4_grouped(8).without_a8(),
        "gpt2",
        false,
    );
}

#[test]
fn mistral_gqa_tied_round_trip() {
    round_trip(
        mistral_cfg(),
        &QuantConfig::ternary_grouped(8),
        "mistral_tied",
        true,
    );
}

#[test]
fn quantized_lm_head_per_neuron_round_trip() {
    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    let cfg = QuantConfig::ternary_grouped(8).without_a8();
    model.quantize_with_config(&cfg);
    model.quantize_lm_head(&cfg);
    assert!(model.lm_head_q.is_some());
    let path = temp_path("lm_head_q");
    model.save_quantized(&path).unwrap();
    let mut loaded = Model::load_quantized(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!(loaded.lm_head_q.is_some());
    assert_eq!(
        loaded.lm_head_q.as_ref().unwrap().weight_q.scales.len(),
        loaded.config.vocab_size
    );
    assert_forward_parity(&mut model, &mut loaded, "lm_head_q");
}

#[test]
fn packed_bytes_keep_chunk_major_layout() {
    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8));
    let q = &model.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .weight_q;
    let n = q.shape[0];
    let k = q.shape[1];
    assert_eq!(q.data.len(), n * k.div_ceil(4));
    let path = temp_path("layout");
    model.save_quantized(&path).unwrap();
    let loaded = Model::load_quantized(&path).unwrap();
    fs::remove_file(&path).ok();
    let lq = &loaded.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .weight_q;
    assert_eq!(lq.data, q.data);
    assert_eq!(lq.config.scheme, QuantScheme::Ternary);
}

#[test]
fn load_rejects_bad_magic_version_and_truncation() {
    let err = match Model::load_quantized_from_bytes(b"XXXXXXXXXX") {
        Ok(_) => panic!("expected bad magic to fail"),
        Err(e) => e,
    };
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8));
    let path = temp_path("errors");
    model.save_quantized(&path).unwrap();
    let bytes = fs::read(&path).unwrap();

    let mut bad_ver = bytes.clone();
    bad_ver[10..14].copy_from_slice(&7u32.to_le_bytes());
    let err = match Model::load_quantized_from_bytes(&bad_ver) {
        Ok(_) => panic!("expected unsupported version to fail"),
        Err(e) => e,
    };
    assert!(err
        .to_string()
        .contains("unsupported packed checkpoint version"));

    let err = match Model::load_quantized_from_bytes(&bytes[..bytes.len() - 8]) {
        Ok(_) => panic!("expected truncated checkpoint to fail"),
        Err(e) => e,
    };
    assert!(err.kind() == io::ErrorKind::UnexpectedEof || err.kind() == io::ErrorKind::InvalidData);

    let mut trailing = bytes.clone();
    trailing.extend_from_slice(&[1, 2, 3]);
    let err = match Model::load_quantized_from_bytes(&trailing) {
        Ok(_) => panic!("expected trailing bytes to fail"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("trailing"));

    fs::remove_file(&path).ok();
}

#[test]
fn save_requires_quantized_model() {
    let model = Model::new(llama_cfg());
    let path = temp_path("unquant");
    let err = model.save_quantized(&path).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
}
