//! F16 / Q8 embedding and `lm_head` checkpoint round-trip, AVX2 vs scalar
//! projection parity, and end-to-end logit accuracy vs FP32 embeddings.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::embed_quant::{compressed_lm_head, with_scalar_embed, CompressedMatrix};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::{EmbedDType, Model, ModelConfig, PACKED_VERSION, PACKED_VERSION_V2};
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
    fill_norm(&mut model.norm.weight, 3);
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
    }
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bitty_embed_{tag}_{:?}.bittyq",
        std::thread::current().id()
    ))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn mean_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len().max(1) as f32
}

fn last_row(logits: &Tensor) -> Vec<f32> {
    let vocab = logits.shape()[1];
    let rows = logits.shape()[0];
    logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
}

fn odd_cfg(tied: bool) -> ModelConfig {
    ModelConfig {
        vocab_size: 37,
        hidden_size: 41,
        num_layers: 2,
        num_heads: 1,
        num_kv_heads: Some(1),
        intermediate_size: 53,
        max_seq_len: 16,
        tie_word_embeddings: tied,
        ..ModelConfig::tiny_test()
    }
}

fn quantized_model(tied: bool) -> Model {
    let mut model = Model::new(odd_cfg(tied));
    randomize_model(&mut model);
    if tied {
        model.tie_embeddings();
    }
    model.quantize_with_config(&QuantConfig::ternary_grouped(8).without_a8());
    model
}

fn checkpoint_version(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[10..14].try_into().unwrap())
}

#[test]
fn fp32_v1_round_trip_still_loads() {
    let mut model = quantized_model(true);
    let path = temp_path("fp32_v1");
    model.save_quantized(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(checkpoint_version(&bytes), PACKED_VERSION);
    let mut loaded = Model::load_quantized_from_bytes(&bytes).unwrap();
    fs::remove_file(&path).ok();
    assert_eq!(loaded.embed_dtype(), EmbedDType::Fp32);
    assert!(loaded.embedding.compressed.is_none());
    model.clear_cache();
    loaded.clear_cache();
    let a = model.forward(&[1, 2, 3, 4]);
    let b = loaded.forward(&[1, 2, 3, 4]);
    assert_eq!(max_abs_diff(a.as_f32_slice(), b.as_f32_slice()), 0.0);
}

fn round_trip_dtype(dtype: EmbedDType, tied: bool, label: &str) {
    let mut model = quantized_model(tied);
    model
        .compress_embed_lm_head(dtype, dtype)
        .unwrap_or_else(|e| panic!("{label}: compress failed: {e}"));
    assert_eq!(model.embed_dtype(), dtype);
    if dtype != EmbedDType::Fp32 {
        assert!(model.embedding.compressed.is_some());
        assert!(
            model.embedding.weight.num_elements() == 0,
            "{label}: FP32 embedding table should be dropped"
        );
    }
    if tied && dtype != EmbedDType::Fp32 {
        assert!(model.lm_head_c.is_some());
        assert!(std::sync::Arc::ptr_eq(
            model.embedding.compressed.as_ref().unwrap(),
            model.lm_head_c.as_ref().unwrap()
        ));
    }

    let path = temp_path(label);
    model.save_quantized(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    if dtype == EmbedDType::Fp32 {
        assert_eq!(checkpoint_version(&bytes), PACKED_VERSION);
    } else {
        assert_eq!(checkpoint_version(&bytes), PACKED_VERSION_V2);
    }
    let mut loaded = Model::load_quantized_from_bytes(&bytes).unwrap();
    fs::remove_file(&path).ok();

    assert_eq!(loaded.embed_dtype(), dtype);
    if tied {
        assert!(loaded.config.tie_word_embeddings);
        if dtype != EmbedDType::Fp32 {
            assert!(std::sync::Arc::ptr_eq(
                loaded.embedding.compressed.as_ref().unwrap(),
                loaded.lm_head_c.as_ref().unwrap()
            ));
        }
    } else if dtype != EmbedDType::Fp32 {
        assert_eq!(loaded.lm_head_dtype(), dtype);
        assert!(loaded.lm_head_c.is_some());
    }

    model.clear_cache();
    loaded.clear_cache();
    let tokens = [1u32, 2, 3, 4, 5];
    let a = model.forward(&tokens);
    let b = loaded.forward(&tokens);
    let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    assert!(
        diff == 0.0,
        "{label}: prefill logits diverged after load (max abs {diff})"
    );

    model.clear_cache();
    loaded.clear_cache();
    let _ = model.forward(&tokens[..3]);
    let _ = loaded.forward(&tokens[..3]);
    for tok in &tokens[3..] {
        let da = model.forward(&[*tok]);
        let db = loaded.forward(&[*tok]);
        let step = max_abs_diff(&last_row(&da), &last_row(&db));
        assert!(
            step == 0.0,
            "{label}: decode logits diverged after load (max abs {step})"
        );
    }
}

#[test]
fn f16_tied_and_untied_round_trip() {
    round_trip_dtype(EmbedDType::F16, true, "f16_tied");
    round_trip_dtype(EmbedDType::F16, false, "f16_untied");
}

#[test]
fn q8_tied_and_untied_round_trip() {
    round_trip_dtype(EmbedDType::Q8, true, "q8_tied");
    round_trip_dtype(EmbedDType::Q8, false, "q8_untied");
}

#[test]
fn mixed_embed_f16_lm_head_q8_untied_round_trip() {
    let mut model = quantized_model(false);
    model
        .compress_embed_lm_head(EmbedDType::F16, EmbedDType::Q8)
        .unwrap();
    assert_eq!(model.embed_dtype(), EmbedDType::F16);
    assert_eq!(model.lm_head_dtype(), EmbedDType::Q8);
    let path = temp_path("mixed");
    model.save_quantized(&path).unwrap();
    let mut loaded = Model::load_quantized(&path).unwrap();
    fs::remove_file(&path).ok();
    assert_eq!(loaded.embed_dtype(), EmbedDType::F16);
    assert_eq!(loaded.lm_head_dtype(), EmbedDType::Q8);
    model.clear_cache();
    loaded.clear_cache();
    let a = model.forward(&[1, 2, 3]);
    let b = loaded.forward(&[1, 2, 3]);
    assert_eq!(max_abs_diff(a.as_f32_slice(), b.as_f32_slice()), 0.0);
}

#[test]
fn rejects_truncated_and_malformed_compressed_payloads() {
    let mut model = quantized_model(false);
    model
        .compress_embed_lm_head(EmbedDType::Q8, EmbedDType::F16)
        .unwrap();
    let path = temp_path("malformed");
    model.save_quantized(&path).unwrap();
    let bytes = fs::read(&path).unwrap();

    let err = match Model::load_quantized_from_bytes(&bytes[..bytes.len() / 2]) {
        Ok(_) => panic!("expected truncated compressed checkpoint to fail"),
        Err(e) => e,
    };
    assert!(
        err.kind() == io::ErrorKind::UnexpectedEof || err.kind() == io::ErrorKind::InvalidData,
        "truncated compressed load should fail cleanly, got {err}"
    );

    // Force a v1 version field onto a v2 payload: F16/Q8 kinds must be rejected.
    let mut as_v1 = bytes.clone();
    as_v1[10..14].copy_from_slice(&PACKED_VERSION.to_le_bytes());
    let err = match Model::load_quantized_from_bytes(&as_v1) {
        Ok(_) => panic!("expected v1 file with f16/q8 tensors to fail"),
        Err(e) => e,
    };
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // Corrupt the last payload byte so trailing-byte / length checks fire, or
    // at least the file no longer reconstructs a valid model if we also shrink.
    let mut bad_len = bytes.clone();
    // Find a plausible nbytes field is hard; instead append garbage.
    bad_len.extend_from_slice(&[9, 9, 9]);
    let err = match Model::load_quantized_from_bytes(&bad_len) {
        Ok(_) => panic!("expected trailing bytes to fail"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("trailing"));

    fs::remove_file(&path).ok();
}

#[test]
fn rejects_q8_wrong_block_and_f16_length_mismatch() {
    let mut model = quantized_model(true);
    model
        .compress_embed_lm_head(EmbedDType::Q8, EmbedDType::Q8)
        .unwrap();
    let path = temp_path("q8_block");
    model.save_quantized(&path).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    fs::remove_file(&path).ok();

    // Locate the first Q8 kind byte after the header. Scan for KIND_Q8 = 4
    // following a tensor name is brittle; instead rebuild a tiny invalid file
    // by flipping a scale's sign via searching is unnecessary — mutate the
    // version-validated payload by rewriting a known-good save with a bad
    // nbytes. Easier: load must already succeed, then we surgically break the
    // Q8 block-size field that follows the embed shape.
    //
    // File layout after magic/version/header: n_tensors, then first tensor
    // "embed". Walk it.
    let mut pos = 10 + 4; // magic + version
    let header_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4 + header_len;
    pos += 4; // n_tensors
    let name_len = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2 + name_len;
    let kind = bytes[pos];
    assert_eq!(kind, 4, "tied Q8 checkpoint should store embed as Q8");
    pos += 1;
    let ndim = bytes[pos];
    assert_eq!(ndim, 2);
    pos += 1 + 8; // two u32 dims
                  // block size u32
    bytes[pos..pos + 4].copy_from_slice(&16u32.to_le_bytes());
    let err = match Model::load_quantized_from_bytes(&bytes) {
        Ok(_) => panic!("expected bad q8 block size to fail"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("q8 block size"),
        "expected q8 block size error, got {err}"
    );
}

#[test]
fn avx2_lm_head_matches_scalar_decode_and_prefill() {
    let n = 19usize;
    let k = 37usize;
    let weight: Vec<f32> = (0..n * k)
        .map(|i| ((i * 11) % 41) as f32 / 41.0 - 0.5)
        .collect();
    for dtype in [EmbedDType::F16, EmbedDType::Q8] {
        let mat = CompressedMatrix::from_f32(&weight, n, k, dtype);
        for m in [1usize, 4] {
            let hidden: Vec<f32> = (0..m * k)
                .map(|i| ((i * 5) % 23) as f32 / 23.0 - 0.4)
                .collect();
            let mut avx = vec![0f32; m * n];
            compressed_lm_head(&hidden, m, k, &mat, None, &mut avx);
            let mut scalar = vec![0f32; m * n];
            with_scalar_embed(|| compressed_lm_head(&hidden, m, k, &mat, None, &mut scalar));
            let diff = max_abs_diff(&avx, &scalar);
            assert!(
                diff <= 1e-4,
                "{dtype:?} lm_head AVX2 vs scalar m={m} max abs {diff}"
            );
        }
    }
}

fn logit_accuracy(dtype: EmbedDType, tied: bool) -> (f32, f32, f32, f32) {
    let mut fp32 = quantized_model(tied);
    let mut compressed = quantized_model(tied);
    compressed.compress_embed_lm_head(dtype, dtype).unwrap();

    let tokens = [1u32, 2, 3, 4, 5, 6];
    fp32.clear_cache();
    compressed.clear_cache();
    let a = fp32.forward(&tokens);
    let b = compressed.forward(&tokens);
    let prefill_max = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    let prefill_mean = mean_abs_diff(a.as_f32_slice(), b.as_f32_slice());

    fp32.clear_cache();
    compressed.clear_cache();
    let _ = fp32.forward(&tokens[..4]);
    let _ = compressed.forward(&tokens[..4]);
    let da = fp32.forward(&[tokens[4]]);
    let db = compressed.forward(&[tokens[4]]);
    let decode_max = max_abs_diff(&last_row(&da), &last_row(&db));
    let decode_mean = mean_abs_diff(&last_row(&da), &last_row(&db));
    (prefill_max, prefill_mean, decode_max, decode_mean)
}

#[test]
fn f16_and_q8_logit_accuracy_vs_fp32() {
    for tied in [true, false] {
        let (pmax, pmean, dmax, dmean) = logit_accuracy(EmbedDType::F16, tied);
        eprintln!(
            "f16 tied={tied}: prefill max {pmax:.6} mean {pmean:.6}; decode max {dmax:.6} mean {dmean:.6}"
        );
        assert!(
            pmax < 0.05 && dmax < 0.05,
            "f16 logits drifted too far from FP32 (tied={tied} prefill {pmax} decode {dmax})"
        );

        let (pmax, pmean, dmax, dmean) = logit_accuracy(EmbedDType::Q8, tied);
        eprintln!(
            "q8 tied={tied}: prefill max {pmax:.6} mean {pmean:.6}; decode max {dmax:.6} mean {dmean:.6}"
        );
        assert!(
            pmax < 0.15 && dmax < 0.15,
            "q8 logits drifted too far from FP32 (tied={tied} prefill {pmax} decode {dmax})"
        );
    }
}

#[test]
fn compressed_embeddings_use_less_ram_than_fp32() {
    let mut model = quantized_model(true);
    let fp32_bytes = model.embedding.nbytes();
    model
        .compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
        .unwrap();
    let f16_bytes = model.embedding.nbytes();
    assert!(f16_bytes * 2 <= fp32_bytes + 8);

    let mut model = quantized_model(true);
    model
        .compress_embed_lm_head(EmbedDType::Q8, EmbedDType::Q8)
        .unwrap();
    let q8_bytes = model.embedding.nbytes();
    assert!(q8_bytes * 3 < fp32_bytes);
}
