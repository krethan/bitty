//! Hybrid INT8/FP32 dispatch, compact tied embeddings, and packed-checkpoint
//! compatibility for the 2B-scale inference path.

use bitllm_quantization::{
    use_int8_activations_for, with_act_quant_mode, ActQuantMode, QuantConfig,
};
use bitllm_runtime::embed_quant::CompressedMatrix;
use bitllm_runtime::{
    EmbedDType, Model, ModelConfig, PACKED_VERSION, PACKED_VERSION_V2, PACKED_VERSION_V3,
};
use bitllm_tensor::Tensor;
use std::fs;
use std::path::PathBuf;

fn patterned(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 10000) as f32;
            (x / 10000.0 - 0.5) * scale
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

fn fill_linear(weight: &mut Tensor, seed: u32) {
    let data = patterned(weight.num_elements(), seed, 0.2);
    *weight = Tensor::from_slice(&data, weight.shape());
}

fn randomize(model: &mut Model) {
    let data = patterned(model.embedding.weight.num_elements(), 3, 0.3);
    model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());
    fill_linear(&mut model.lm_head.weight, 9);
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let s = (i as u32 + 1) * 11;
        fill_linear(&mut layer.attention.q_proj.weight, s);
        fill_linear(&mut layer.attention.k_proj.weight, s + 1);
        fill_linear(&mut layer.attention.v_proj.weight, s + 2);
        fill_linear(&mut layer.attention.o_proj.weight, s + 3);
        fill_linear(&mut layer.ffn_up.weight, s + 4);
        fill_linear(&mut layer.ffn_gate.weight, s + 5);
        fill_linear(&mut layer.ffn_down.weight, s + 6);
    }
}

fn tiny_tied() -> ModelConfig {
    let mut cfg = ModelConfig::tiny_test();
    cfg.tie_word_embeddings = true;
    cfg
}

fn quantized_tied() -> Model {
    let mut model = Model::new(tiny_tied());
    randomize(&mut model);
    model.tie_embeddings();
    model.quantize_ternary_with_config(&QuantConfig::ternary_grouped(8));
    model.tie_embeddings();
    model
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bitty_hybrid_{tag}_{:?}.bittyq",
        std::thread::current().id()
    ))
}

#[test]
fn hybrid_dispatch_selects_int8_only_for_single_token_auto() {
    with_act_quant_mode(ActQuantMode::Auto, || {
        assert!(use_int8_activations_for(true, 1));
        assert!(!use_int8_activations_for(true, 4));
        assert!(!use_int8_activations_for(true, 16));
    });
    with_act_quant_mode(ActQuantMode::Int8, || {
        assert!(use_int8_activations_for(true, 8));
    });
    with_act_quant_mode(ActQuantMode::Fp32, || {
        assert!(!use_int8_activations_for(true, 1));
    });
}

#[test]
fn tied_fp32_lm_head_shares_embedding_storage() {
    let model = quantized_tied();
    assert_eq!(model.lm_head.weight.num_elements(), 0);
    assert_eq!(
        model.fp32_lm_head_weight().as_f32_slice(),
        model.embedding.weight.as_f32_slice()
    );
    let before = model.embed_lm_head_nbytes();
    let table = model.embedding.nbytes();
    assert_eq!(before, table, "tied FP32 head must not clone the table");
}

#[test]
fn compact_f16_tied_embeddings_match_fp32_greedy_tokens() {
    let mut fp32 = quantized_tied();
    let mut compact = quantized_tied();
    compact
        .compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
        .unwrap();
    assert_eq!(compact.embed_dtype(), EmbedDType::F16);
    assert_eq!(compact.lm_head_dtype(), EmbedDType::F16);
    assert!(compact.embed_lm_head_nbytes() * 2 <= fp32.embed_lm_head_nbytes() + 16);

    let tokens = [1u32, 4, 7, 9, 2, 5];
    fp32.clear_cache();
    compact.clear_cache();
    let a = fp32.forward(&tokens);
    let b = compact.forward(&tokens);
    let vocab = fp32.config.vocab_size;
    let a_last = &a.as_f32_slice()[(tokens.len() - 1) * vocab..];
    let b_last = &b.as_f32_slice()[(tokens.len() - 1) * vocab..];
    let cos = cosine(a_last, b_last);
    assert!(cos > 0.999, "F16 tied lm_head cosine {cos}");
    assert_eq!(argmax(a_last), argmax(b_last));

    fp32.clear_cache();
    compact.clear_cache();
    let _ = fp32.forward(&tokens[..4]);
    let _ = compact.forward(&tokens[..4]);
    let da = fp32.forward(&[tokens[4]]);
    let db = compact.forward(&[tokens[4]]);
    assert_eq!(
        argmax(da.as_f32_slice()),
        argmax(db.as_f32_slice()),
        "greedy decode token diverged after F16 compact"
    );
}

#[test]
fn bf16_bytes_convert_to_f16_table() {
    let values = [0.0f32, 1.0, -0.5, 0.25, 2.0, -1.5];
    let mut bytes = Vec::new();
    for &v in &values {
        let bf = (v.to_bits() >> 16) as u16;
        bytes.extend_from_slice(&bf.to_le_bytes());
    }
    let table = CompressedMatrix::from_bf16_bytes(&bytes, 2, 3);
    let mut row = [0.0f32; 3];
    table.dequant_row(0, &mut row);
    assert!((row[1] - 1.0).abs() < 1e-3);
}

#[test]
fn packed_v1_v2_v3_round_trip_after_tie_share() {
    for version in [PACKED_VERSION, PACKED_VERSION_V2, PACKED_VERSION_V3] {
        let mut model = quantized_tied();
        if version != PACKED_VERSION {
            model
                .compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
                .unwrap();
        }
        let path = temp_path(&format!("v{version}"));
        model.save_quantized_version(&path, version).unwrap();
        let mut loaded = Model::load_quantized(&path).unwrap();
        assert!(loaded.is_quantized());
        let tokens = [2u32, 3, 5];
        model.clear_cache();
        loaded.clear_cache();
        let a = model.forward(&tokens);
        let b = loaded.forward(&tokens);
        let diff = a
            .as_f32_slice()
            .iter()
            .zip(b.as_f32_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "v{version} reload diverged: {diff}");
        let _ = fs::remove_file(&path);
    }
}
