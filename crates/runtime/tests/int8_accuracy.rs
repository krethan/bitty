//! FP32-activation vs INT8-activation accuracy on quantized layers and a
//! tiny ternary / Q4 model: cosine similarity, max abs diff, greedy tokens.

use bitllm_quantization::q4::quantize_q4_grouped;
use bitllm_quantization::qmatmul::{
    fused_q4_int8_matmul, fused_q4_matmul, fused_ternary_int8_matmul, fused_ternary_matmul,
};
use bitllm_quantization::ternary::quantize_ternary_with_config;
use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::ModelConfig;
use bitllm_runtime::Model;
use bitllm_tensor::Tensor;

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

#[test]
fn ternary_and_q4_int8_close_to_fp32_activations() {
    let m = 8;
    let k = 64;
    let n = 48;
    let w = Tensor::from_slice(&patterned(n * k, 11, 1.5), &[n, k]);
    let input = patterned(m * k, 29, 1.2);

    let tern = quantize_ternary_with_config(&w, &QuantConfig::ternary_grouped(16));
    let mut fp32 = vec![0.0f32; m * n];
    let mut int8 = vec![0.0f32; m * n];
    fused_ternary_matmul(&input, &tern, &mut fp32, m, k, n);
    fused_ternary_int8_matmul(&input, &tern, &mut int8, m, k, n);
    let cos = cosine(&fp32, &int8);
    let diff = max_abs_diff(&fp32, &int8);
    eprintln!("ternary layer cosine={cos:.6} max_abs={diff:.6}");
    assert!(cos > 0.995, "ternary cosine {cos} max_abs {diff}");
    assert!(diff < 0.35, "ternary max abs diff {diff} cosine {cos}");

    let q4 = quantize_q4_grouped(&w, 16);
    fused_q4_matmul(&input, &q4, &mut fp32, m, k, n);
    fused_q4_int8_matmul(&input, &q4, &mut int8, m, k, n);
    let cos = cosine(&fp32, &int8);
    let diff = max_abs_diff(&fp32, &int8);
    eprintln!("q4 layer cosine={cos:.6} max_abs={diff:.6}");
    assert!(cos > 0.997, "q4 cosine {cos} max_abs {diff}");
    assert!(diff < 0.25, "q4 max abs diff {diff} cosine {cos}");
}

fn randomize(model: &mut Model) {
    let fill = |t: &mut Tensor, seed: u32| {
        let n = t.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1103515245).wrapping_add(seed) % 1000) as f32;
                (x / 1000.0 - 0.5) * 0.25
            })
            .collect();
        *t = Tensor::from_slice(&data, t.shape());
    };
    fill(&mut model.embedding.weight, 1);
    fill(&mut model.lm_head.weight, 2);
    fill(&mut model.norm.weight, 3);
    for (li, layer) in model.layers.iter_mut().enumerate() {
        let s = (li as u32 + 1) * 13;
        fill(&mut layer.attention.q_proj.weight, s);
        fill(&mut layer.attention.k_proj.weight, s + 1);
        fill(&mut layer.attention.v_proj.weight, s + 2);
        fill(&mut layer.attention.o_proj.weight, s + 3);
        fill(&mut layer.ffn_up.weight, s + 4);
        fill(&mut layer.ffn_gate.weight, s + 5);
        fill(&mut layer.ffn_down.weight, s + 6);
    }
}

fn greedy_tokens(model: &mut Model, prompt: &[u32], n: usize) -> Vec<u32> {
    model.clear_cache();
    let mut logits = model.forward(prompt);
    let vocab = model.config.vocab_size;
    let mut out = Vec::new();
    for _ in 0..n {
        let last = &logits.as_f32_slice()[(logits.shape()[0] - 1) * vocab..];
        let tok = argmax(last) as u32;
        out.push(tok);
        logits = model.forward(&[tok]);
    }
    out
}

#[test]
fn quantized_model_int8_vs_fp32_activation_agreement() {
    let tokens = [1u32, 4, 7, 2, 9, 3];
    for (label, cfg) in [
        ("ternary", QuantConfig::ternary_grouped(8)),
        ("q4", QuantConfig::q4_grouped(8)),
    ] {
        let mut fp32 = Model::new(ModelConfig::tiny_test());
        randomize(&mut fp32);
        fp32.quantize_with_config(&cfg.clone().without_a8());

        let mut int8 = Model::new(ModelConfig::tiny_test());
        randomize(&mut int8);
        int8.quantize_with_config(&cfg);

        fp32.clear_cache();
        int8.clear_cache();
        let a = fp32.forward(&tokens);
        let b = int8.forward(&tokens);
        let cos = cosine(a.as_f32_slice(), b.as_f32_slice());
        let diff = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
        eprintln!("{label} model cosine={cos:.6} max_abs={diff:.6}");
        assert!(cos > 0.98, "{label} model cosine {cos} max_abs {diff}");

        let ga = greedy_tokens(&mut fp32, &tokens, 6);
        let gb = greedy_tokens(&mut int8, &tokens, 6);
        let agree = ga.iter().zip(&gb).filter(|(x, y)| x == y).count();
        eprintln!("{label} greedy agreement {agree}/6 fp32={ga:?} int8={gb:?}");
        assert!(
            agree >= 4,
            "{label} greedy agreement {agree}/6 fp32={ga:?} int8={gb:?} cosine={cos}"
        );
    }
}
