//! Memory-mapped `.bittyq` load: bit-for-bit parity with eager load, v1/v2
//! backward compatibility, and malformed-file errors.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::{Activation, Architecture, ModelConfig, NormType};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::{
    load_packed_mmap, EmbedDType, Model, PACKED_VERSION, PACKED_VERSION_V2, PACKED_VERSION_V3,
};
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
}

fn randomize_model(model: &mut Model) {
    let n = model.embedding.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| (((i * 17) % 97) as f32 / 97.0 - 0.5) * 0.3)
        .collect();
    model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());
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
    }
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bitty_mmap_{tag}_{:?}.bittyq",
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

fn assert_forward_parity(a_model: &mut Model, b_model: &mut Model, label: &str) {
    let tokens = [1u32, 2, 3, 4, 5];
    a_model.clear_cache();
    b_model.clear_cache();
    let a = a_model.forward(&tokens);
    let b = b_model.forward(&tokens);
    let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    assert!(
        diff == 0.0,
        "{label}: prefill logits diverged (max abs diff {diff})"
    );

    a_model.clear_cache();
    b_model.clear_cache();
    let _ = a_model.forward(&tokens[..3]);
    let _ = b_model.forward(&tokens[..3]);
    for tok in &tokens[3..] {
        let da = a_model.forward(&[*tok]);
        let db = b_model.forward(&[*tok]);
        let step = max_abs_diff(&last_row(&da), &last_row(&db));
        assert!(
            step == 0.0,
            "{label}: decode logits diverged (max abs diff {step})"
        );
    }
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

fn assert_mapped_packed(model: &Model, label: &str) {
    let layers = model.bit_layers.as_ref().expect("quantized layers");
    assert!(
        layers[0].attention.q_proj.weight_q.data.is_mapped(),
        "{label}: packed q_proj bytes should be mmap-backed"
    );
}

fn mmap_vs_eager(
    config: ModelConfig,
    quant: &QuantConfig,
    embed: EmbedDType,
    tied: bool,
    version: u32,
    label: &str,
) {
    let mut model = Model::new(config);
    randomize_model(&mut model);
    if tied {
        model.config.tie_word_embeddings = true;
        model.tie_embeddings();
    }
    model.quantize_with_config(quant);
    if embed != EmbedDType::Fp32 {
        model.compress_embed_lm_head(embed, embed).unwrap();
    }
    let path = temp_path(label);
    model.save_quantized_version(&path, version).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes[10..14].try_into().unwrap()),
        version,
        "{label}: unexpected on-disk version"
    );

    let mut eager = Model::load_quantized_eager(&path).unwrap();
    let mut mapped = load_packed_mmap(&path).unwrap();
    fs::remove_file(&path).ok();

    assert!(eager.is_quantized() && mapped.is_quantized());
    assert_eq!(
        eager.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .data
            .as_slice(),
        mapped.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .data
            .as_slice()
    );
    assert!(
        !eager.bit_layers.as_ref().unwrap()[0]
            .attention
            .q_proj
            .weight_q
            .data
            .is_mapped(),
        "{label}: eager load must copy packed bytes"
    );
    assert_mapped_packed(&mapped, label);
    if embed != EmbedDType::Fp32 {
        assert_eq!(mapped.embed_dtype(), embed);
        let table = mapped.embedding.compressed.as_ref().unwrap();
        if version == PACKED_VERSION_V3 {
            assert!(
                table.payload_is_mapped(),
                "{label}: v3 compressed embeddings should mmap when aligned"
            );
        }
        match embed {
            EmbedDType::F16 => assert_eq!(
                eager.embedding.compressed.as_ref().unwrap().f16_bits(),
                table.f16_bits()
            ),
            EmbedDType::Q8 | EmbedDType::Q4 => {
                assert_eq!(
                    eager.embedding.compressed.as_ref().unwrap().q8_data(),
                    table.q8_data()
                );
                assert_eq!(
                    eager.embedding.compressed.as_ref().unwrap().q8_scales(),
                    table.q8_scales()
                );
            }
            EmbedDType::Fp32 => {}
        }
    }
    if tied && embed == EmbedDType::Fp32 {
        assert_eq!(
            mapped.fp32_lm_head_weight().as_f32_slice(),
            mapped.embedding.weight.as_f32_slice()
        );
    }
    assert_forward_parity(&mut eager, &mut mapped, label);
}

#[test]
fn mmap_matches_eager_ternary_fp32() {
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8),
        EmbedDType::Fp32,
        false,
        PACKED_VERSION_V3,
        "ternary_fp32_v3",
    );
}

#[test]
fn mmap_matches_eager_q4_f16_tied() {
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::q4_grouped(8),
        EmbedDType::F16,
        true,
        PACKED_VERSION_V3,
        "q4_f16_tied_v3",
    );
}

#[test]
fn mmap_matches_eager_ternary_q8_untied() {
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        EmbedDType::Q8,
        false,
        PACKED_VERSION_V3,
        "ternary_q8_untied_v3",
    );
}

#[test]
fn mmap_v1_fp32_backward_compat() {
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8),
        EmbedDType::Fp32,
        true,
        PACKED_VERSION,
        "ternary_fp32_v1",
    );
}

#[test]
fn mmap_v2_f16_and_q8_backward_compat() {
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8),
        EmbedDType::F16,
        true,
        PACKED_VERSION_V2,
        "f16_v2",
    );
    mmap_vs_eager(
        llama_cfg(),
        &QuantConfig::q4_grouped(8),
        EmbedDType::Q8,
        false,
        PACKED_VERSION_V2,
        "q8_v2",
    );
}

#[test]
fn mmap_multi_architecture_parity() {
    mmap_vs_eager(
        gemma_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        EmbedDType::F16,
        true,
        PACKED_VERSION_V3,
        "gemma_f16",
    );
    mmap_vs_eager(
        qwen_cfg(),
        &QuantConfig::q4_grouped(8),
        EmbedDType::Q8,
        false,
        PACKED_VERSION_V3,
        "qwen_q8",
    );
    mmap_vs_eager(
        phi_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        EmbedDType::Fp32,
        false,
        PACKED_VERSION_V3,
        "phi_fp32",
    );
}

#[test]
fn mmap_quantized_lm_head_parity() {
    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    let cfg = QuantConfig::ternary_grouped(8).without_a8();
    model.quantize_with_config(&cfg);
    model.quantize_lm_head(&cfg);
    let path = temp_path("lm_head_q");
    model.save_quantized(&path).unwrap();
    let mut eager = Model::load_quantized_eager(&path).unwrap();
    let mut mapped = Model::load_quantized_mmap(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!(mapped.lm_head_q.is_some());
    assert!(mapped.lm_head_q.as_ref().unwrap().weight_q.data.is_mapped());
    assert_forward_parity(&mut eager, &mut mapped, "lm_head_q");
}

#[test]
fn mmap_rejects_bad_magic_version_and_truncation() {
    let path = temp_path("bad_magic");
    fs::write(&path, b"XXXXXXXXXX").unwrap();
    let err = match Model::load_quantized_mmap(&path) {
        Ok(_) => panic!("expected bad magic to fail"),
        Err(e) => e,
    };
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    fs::remove_file(&path).ok();

    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8));
    let path = temp_path("errors");
    model.save_quantized(&path).unwrap();
    let bytes = fs::read(&path).unwrap();

    let mut bad_ver = bytes.clone();
    bad_ver[10..14].copy_from_slice(&7u32.to_le_bytes());
    fs::write(&path, &bad_ver).unwrap();
    let err = match Model::load_quantized_mmap(&path) {
        Ok(_) => panic!("expected unsupported version to fail"),
        Err(e) => e,
    };
    assert!(err
        .to_string()
        .contains("unsupported packed checkpoint version"));

    fs::write(&path, &bytes[..bytes.len() - 8]).unwrap();
    let err = match Model::load_quantized_mmap(&path) {
        Ok(_) => panic!("expected truncated checkpoint to fail"),
        Err(e) => e,
    };
    assert!(err.kind() == io::ErrorKind::UnexpectedEof || err.kind() == io::ErrorKind::InvalidData);

    let mut trailing = bytes.clone();
    trailing.extend_from_slice(&[1, 2, 3]);
    fs::write(&path, &trailing).unwrap();
    let err = match Model::load_quantized_mmap(&path) {
        Ok(_) => panic!("expected trailing bytes to fail"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("trailing"));

    fs::remove_file(&path).ok();
}

#[test]
fn mmap_v3_payloads_are_64_byte_aligned() {
    let mut model = Model::new(llama_cfg());
    randomize_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8));
    model
        .compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
        .unwrap();
    let path = temp_path("align");
    model.save_quantized(&path).unwrap();
    let loaded = Model::load_quantized_mmap(&path).unwrap();
    fs::remove_file(&path).ok();
    let bits = loaded.embedding.compressed.as_ref().unwrap().f16_bits();
    assert_eq!((bits.as_ptr() as usize) % 64, 0);
    let packed = loaded.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .weight_q
        .data
        .as_ptr() as usize;
    assert_eq!(packed % 64, 0);
}
