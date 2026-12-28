//! End-to-end quantized decode: KV-cache autoregressive steps must match a
//! full-prefill forward for ternary and Q4 `BitTransformerLayer` graphs,
//! including multi-architecture knobs (post-FFN norm, bias, GELU).

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::{Activation, Architecture, ModelConfig, NormType};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::Model;
use bitllm_tensor::Tensor;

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

fn assert_decode_matches_prefill(model: &mut Model, tokens: &[u32], label: &str, tol: f32) {
    model.clear_cache();
    let full = model.forward(tokens);
    assert_eq!(full.shape()[0], tokens.len());
    let expected_last = last_row(&full);
    let vocab = model.config.vocab_size;
    let full_rows: Vec<Vec<f32>> = (0..tokens.len())
        .map(|i| full.as_f32_slice()[i * vocab..(i + 1) * vocab].to_vec())
        .collect();

    model.clear_cache();
    for (i, _) in tokens.iter().enumerate() {
        let step = model.forward(&tokens[i..i + 1]);
        let got = last_row(&step);
        let diff = max_abs_diff(&got, &full_rows[i]);
        assert!(
            diff < tol,
            "{label}: decode step {i} diverged from full prefill (max abs diff {diff}, tol {tol})"
        );
        for &v in &got {
            assert!(
                v.is_finite(),
                "{label}: non-finite decode logit at step {i}"
            );
        }
    }

    model.clear_cache();
    let prompt = &tokens[..tokens.len() - 1];
    let _ = model.forward(prompt);
    let decoded = model.forward(&tokens[tokens.len() - 1..]);
    let diff = max_abs_diff(&last_row(&decoded), &expected_last);
    assert!(
        diff < tol,
        "{label}: prefill+one decode diverged from full prefill (max abs diff {diff}, tol {tol})"
    );
}

fn quantized_model(config: ModelConfig, quant: &QuantConfig) -> Model {
    let mut model = Model::new(config);
    randomize_model(&mut model);
    model.quantize_with_config(quant);
    assert!(model.is_quantized());
    assert!(model.layers.is_empty());
    assert_eq!(
        model.bit_layers.as_ref().unwrap().len(),
        model.config.num_layers
    );
    model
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

fn with_qwen_biases(model: &mut Model) {
    let hidden = model.config.hidden_size;
    let kv = model.config.num_kv_heads() * model.config.head_dim();
    let ff = model.config.ff_dim();
    for (li, layer) in model.layers.iter_mut().enumerate() {
        // Dummy layers now allocate GQA K/V as `[kv_out, hidden]`; keep the
        // explicit rewrite so this fixture stays independent of Model::new.
        let k_data: Vec<f32> = (0..kv * hidden)
            .map(|i| ((((i + li) * 17) % 97) as f32 / 97.0 - 0.5) * 0.2)
            .collect();
        let v_data: Vec<f32> = (0..kv * hidden)
            .map(|i| ((((i + li) * 13) % 89) as f32 / 89.0 - 0.5) * 0.2)
            .collect();
        layer.attention.k_proj.weight = Tensor::from_slice(&k_data, &[kv, hidden]);
        layer.attention.v_proj.weight = Tensor::from_slice(&v_data, &[kv, hidden]);
        layer.attention.q_proj.bias = Some(Tensor::from_slice(&vec![0.02; hidden], &[hidden]));
        layer.attention.k_proj.bias = Some(Tensor::from_slice(&vec![-0.01; kv], &[kv]));
        layer.attention.v_proj.bias = Some(Tensor::from_slice(&vec![0.015; kv], &[kv]));
        layer.ffn_up.bias = Some(Tensor::from_slice(&vec![0.01; ff], &[ff]));
        layer.ffn_down.bias = Some(Tensor::from_slice(&vec![-0.005; hidden], &[hidden]));
    }
}

const TOKENS: &[u32] = &[3, 7, 11, 5, 9, 1];

#[test]
fn ternary_kv_decode_matches_prefill_llama() {
    let mut model = quantized_model(llama_cfg(), &QuantConfig::ternary_grouped(8).without_a8());
    assert_decode_matches_prefill(&mut model, TOKENS, "ternary llama", 2e-4);
}

#[test]
fn q4_kv_decode_matches_prefill_llama() {
    let mut model = quantized_model(llama_cfg(), &QuantConfig::q4_grouped(8).without_a8());
    assert_decode_matches_prefill(&mut model, TOKENS, "q4 llama", 2e-4);
}

#[test]
fn ternary_kv_decode_matches_prefill_gemma_post_ffn() {
    let mut model = quantized_model(gemma_cfg(), &QuantConfig::ternary_grouped(8).without_a8());
    let bit = &model.bit_layers.as_ref().unwrap()[0];
    assert!(bit.post_ffn_norm.is_some());
    assert!(bit.attention.q_norm.is_some());
    assert_decode_matches_prefill(&mut model, TOKENS, "ternary gemma", 2e-4);
}

#[test]
fn q4_kv_decode_matches_prefill_gemma_post_ffn() {
    let mut model = quantized_model(gemma_cfg(), &QuantConfig::q4_grouped(8).without_a8());
    assert!(model.bit_layers.as_ref().unwrap()[0]
        .post_ffn_norm
        .is_some());
    assert_decode_matches_prefill(&mut model, TOKENS, "q4 gemma", 2e-4);
}

#[test]
fn ternary_kv_decode_matches_prefill_qwen_bias() {
    let mut model = Model::new(qwen_cfg());
    randomize_model(&mut model);
    with_qwen_biases(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8).without_a8());
    assert!(model.bit_layers.as_ref().unwrap()[0]
        .attention
        .q_proj
        .bias
        .is_some());
    assert_decode_matches_prefill(&mut model, TOKENS, "ternary qwen bias", 2e-4);
}

#[test]
fn q4_kv_decode_matches_prefill_qwen_bias() {
    let mut model = Model::new(qwen_cfg());
    randomize_model(&mut model);
    with_qwen_biases(&mut model);
    model.quantize_with_config(&QuantConfig::q4_grouped(8).without_a8());
    assert_decode_matches_prefill(&mut model, TOKENS, "q4 qwen bias", 2e-4);
}

#[test]
fn ternary_kv_decode_matches_prefill_phi_gelu() {
    let mut model = quantized_model(phi_cfg(), &QuantConfig::ternary_grouped(8).without_a8());
    assert_eq!(model.config.activation, Activation::Gelu);
    assert_decode_matches_prefill(&mut model, TOKENS, "ternary phi gelu", 2e-4);
}

#[test]
fn q4_kv_decode_matches_prefill_phi_gelu() {
    let mut model = quantized_model(phi_cfg(), &QuantConfig::q4_grouped(8).without_a8());
    assert_decode_matches_prefill(&mut model, TOKENS, "q4 phi gelu", 2e-4);
}

#[test]
fn bitnet_ternary_a8_decode_is_finite_and_stable() {
    bitllm_runtime::with_act_quant_mode(bitllm_runtime::ActQuantMode::Int8, || {
        let mut model = quantized_model(
            llama_cfg(),
            &QuantConfig::ternary_bitnet_grouped(8).with_a8(true),
        );
        model.clear_cache();
        let full = model.forward(TOKENS);
        assert!(full.as_f32_slice().iter().all(|v| v.is_finite()));

        model.clear_cache();
        let mut last = Vec::new();
        for i in 0..TOKENS.len() {
            last = last_row(&model.forward(&TOKENS[i..i + 1]));
            assert!(last.iter().all(|v| v.is_finite()));
        }
        // A8 is per-row, so decode and prefill should still agree closely.
        let diff = max_abs_diff(&last, &last_row(&full));
        assert!(
            diff < 5e-3,
            "BitNet A8 decode diverged from prefill (max abs diff {diff})"
        );
    });
}

#[test]
fn q4_a8_decode_is_finite_and_stable() {
    bitllm_runtime::with_act_quant_mode(bitllm_runtime::ActQuantMode::Int8, || {
        let mut model = quantized_model(llama_cfg(), &QuantConfig::q4_grouped(8).with_a8(true));
        model.clear_cache();
        let full = model.forward(TOKENS);
        model.clear_cache();
        let mut last = Vec::new();
        for i in 0..TOKENS.len() {
            last = last_row(&model.forward(&TOKENS[i..i + 1]));
        }
        let diff = max_abs_diff(&last, &last_row(&full));
        assert!(
            diff < 5e-3,
            "Q4 A8 decode diverged from prefill (max abs diff {diff})"
        );
    });
}

#[test]
fn quantized_generate_clears_cache_between_calls() {
    let mut model = quantized_model(llama_cfg(), &QuantConfig::ternary_grouped(8).without_a8());
    let sampler = bitllm_runtime::Sampler::greedy();
    let a = model.generate(&[1, 2, 3], 4, &sampler);
    let b = model.generate(&[1, 2, 3], 4, &sampler);
    assert_eq!(a, b, "second generate must not continue a stale KV cache");
}

#[test]
fn sub_ln_quantized_decode_matches_prefill() {
    let config = ModelConfig {
        sub_ln: true,
        ..ModelConfig::tiny_test()
    };
    let mut model = quantized_model(config, &QuantConfig::ternary_grouped(8).without_a8());
    assert!(model.bit_layers.as_ref().unwrap()[0]
        .attention
        .attn_sub_norm
        .is_some());
    assert_decode_matches_prefill(&mut model, TOKENS, "ternary sub_ln", 2e-4);
}

#[test]
fn simd_backends_match_scalar_e2e_decode() {
    let tokens = [1u32, 7, 3, 9, 2, 4];
    for backend in bitllm_quantization::available_simd_backends() {
        if backend == bitllm_quantization::SimdBackend::Scalar {
            continue;
        }
        bitllm_quantization::simd::with_simd_backend(backend, || {
            let mut tern = quantized_model(llama_cfg(), &QuantConfig::ternary_grouped(8));
            let simd_logits = {
                tern.clear_cache();
                tern.forward(&tokens)
            };
            let scalar_logits = bitllm_runtime::attention::with_scalar_attention(|| {
                bitllm_quantization::simd::with_scalar_kernels(|| {
                    bitllm_runtime::embed_quant::with_scalar_embed(|| {
                        tern.clear_cache();
                        tern.forward(&tokens)
                    })
                })
            });
            let diff = max_abs_diff(simd_logits.as_f32_slice(), scalar_logits.as_f32_slice());
            assert!(
                diff < 2e-4,
                "{} ternary e2e vs scalar max abs diff {diff}",
                backend.as_str()
            );

            let mut q4 = quantized_model(gemma_cfg(), &QuantConfig::q4_grouped(8));
            let simd_q4 = {
                q4.clear_cache();
                q4.forward(&tokens)
            };
            let scalar_q4 = bitllm_runtime::attention::with_scalar_attention(|| {
                bitllm_quantization::simd::with_scalar_kernels(|| {
                    bitllm_runtime::embed_quant::with_scalar_embed(|| {
                        q4.clear_cache();
                        q4.forward(&tokens)
                    })
                })
            });
            let diff = max_abs_diff(simd_q4.as_f32_slice(), scalar_q4.as_f32_slice());
            assert!(
                diff < 3e-4,
                "{} q4/gemma e2e vs scalar max abs diff {diff}",
                backend.as_str()
            );
        });
    }
}

#[test]
fn latent_checkpoint_survives_q4_deploy() {
    let mut teacher = Model::new(llama_cfg());
    randomize_model(&mut teacher);
    let path = std::env::temp_dir().join(format!(
        "bitty_e2e_latent_{:?}.bin",
        std::thread::current().id()
    ));
    teacher.save_latent(&path).unwrap();

    let mut deployed = Model::new(llama_cfg());
    deployed.load_latent(&path).unwrap();
    deployed.quantize_q4();
    assert!(deployed.is_quantized());
    deployed.clear_cache();
    let logits = deployed.forward(TOKENS);
    assert!(logits.as_f32_slice().iter().all(|v| v.is_finite()));
    std::fs::remove_file(&path).ok();
}
