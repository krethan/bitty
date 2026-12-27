//! Speculative decoding parity: greedy identity, KV rollback, stochastic
//! residual sampling, and prefix-cache composition.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::{Activation, Architecture, ModelConfig};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::{
    residual_distribution, KvCacheDType, Model, PrefixCacheConfig, Sampler, SpeculativeConfig,
    SpeculativeDecoder,
};
use bitllm_tensor::Tensor;
use rand::rngs::StdRng;
use rand::SeedableRng;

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

fn randomize_model(model: &mut Model, salt: u32) {
    let n = model.embedding.weight.num_elements();
    let data: Vec<f32> = (0..n)
        .map(|i| ((((i as u32).wrapping_add(salt) * 17) % 97) as f32 / 97.0 - 0.5) * 0.3)
        .collect();
    model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());
    fill_norm(&mut model.norm.weight, 3 + salt);
    fill_linear(&mut model.lm_head, 99 + salt);
    for (li, layer) in model.layers.iter_mut().enumerate() {
        let s = (li as u32 + 1) * 17 + salt;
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
    }
}

fn llama_cfg() -> ModelConfig {
    ModelConfig::tiny_test()
}

fn gqa_cfg() -> ModelConfig {
    ModelConfig {
        num_kv_heads: Some(2),
        ..ModelConfig::tiny_test()
    }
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

fn build_model(
    config: ModelConfig,
    salt: u32,
    kv: KvCacheDType,
    quant: Option<&QuantConfig>,
) -> Model {
    let mut model = Model::new(config);
    randomize_model(&mut model, salt);
    if let Some(q) = quant {
        model.quantize_with_config(q);
    }
    model.set_kv_cache_dtype(kv);
    model
}

fn greedy_baseline(model: &mut Model, prompt: &[u32], n: usize) -> Vec<u32> {
    model.generate(prompt, n, &Sampler::greedy())
}

fn assert_draft_matches(
    config: ModelConfig,
    kv: KvCacheDType,
    quant: Option<&QuantConfig>,
    label: &str,
) {
    let prompt = [1u32, 4, 7, 2, 9];
    let n = 18;
    let k = 4;

    let mut target = build_model(config.clone(), 1, kv, quant);
    let expected = greedy_baseline(&mut target, &prompt, n);

    let mut target = build_model(config.clone(), 1, kv, quant);
    let mut draft = build_model(config.clone(), 99, kv, quant);
    let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, k);
    let got = decoder.generate(&prompt, n, None);
    assert_eq!(got, expected, "{label}: draft-model greedy mismatch");

    let mut target = build_model(config.clone(), 1, kv, quant);
    let mut twin = build_model(config, 1, kv, quant);
    let mut decoder = SpeculativeDecoder::new(&mut target, &mut twin, k);
    let got = decoder.generate(&prompt, n, None);
    assert_eq!(got, expected, "{label}: identical-draft greedy mismatch");
    assert_eq!(
        decoder.acceptance_rate(),
        1.0,
        "{label}: identical draft should accept every proposal"
    );
}

fn assert_ngram_matches(
    config: ModelConfig,
    kv: KvCacheDType,
    quant: Option<&QuantConfig>,
    label: &str,
) {
    let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2];
    let n = 16;
    let mut target = build_model(config.clone(), 2, kv, quant);
    let expected = greedy_baseline(&mut target, &prompt, n);

    let mut target = build_model(config, 2, kv, quant);
    let mut decoder = SpeculativeDecoder::ngram(&mut target, 4, 3);
    let got = decoder.generate(&prompt, n, None);
    assert_eq!(got, expected, "{label}: n-gram greedy mismatch");
}

#[test]
fn greedy_identity_ternary_q4_fp32_q8_mha_gqa_gemma() {
    let ternary = QuantConfig::ternary_grouped(8).without_a8();
    let q4 = QuantConfig::q4_grouped(8).without_a8();
    let cases: &[(&str, ModelConfig, KvCacheDType, Option<&QuantConfig>)] = &[
        ("fp32 mha", llama_cfg(), KvCacheDType::Fp32, None),
        ("q8 mha", llama_cfg(), KvCacheDType::Q8, None),
        (
            "ternary fp32 mha",
            llama_cfg(),
            KvCacheDType::Fp32,
            Some(&ternary),
        ),
        (
            "ternary q8 mha",
            llama_cfg(),
            KvCacheDType::Q8,
            Some(&ternary),
        ),
        ("q4 fp32 mha", llama_cfg(), KvCacheDType::Fp32, Some(&q4)),
        ("q4 q8 mha", llama_cfg(), KvCacheDType::Q8, Some(&q4)),
        ("gqa fp32", gqa_cfg(), KvCacheDType::Fp32, None),
        (
            "gqa q8 ternary",
            gqa_cfg(),
            KvCacheDType::Q8,
            Some(&ternary),
        ),
        ("gemma2 fp32", gemma_cfg(), KvCacheDType::Fp32, None),
        ("gemma2 q8 q4", gemma_cfg(), KvCacheDType::Q8, Some(&q4)),
    ];
    for (label, cfg, kv, quant) in cases {
        assert_draft_matches(cfg.clone(), *kv, *quant, label);
        assert_ngram_matches(cfg.clone(), *kv, *quant, label);
    }
}

fn last_logits_after(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    model.clear_cache();
    let logits = model.forward(tokens);
    let vocab = model.config.vocab_size;
    let rows = logits.shape()[0];
    logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn kv_rollback_parity_all_rejection_indices() {
    let k = 4usize;
    let prompt = [3u32, 1, 4, 1, 5];
    let mut target = build_model(llama_cfg(), 11, KvCacheDType::Fp32, None);
    target.clear_cache();
    let prefill = target.forward(&prompt);
    let vocab = target.config.vocab_size;
    let logits = {
        let rows = prefill.shape()[0];
        prefill.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
    };

    // Force a draft that disagrees so every rejection index can be simulated
    // by proposing the target greedy token for the accepted prefix and a
    // wrong token at the rejection index.
    for reject_at in 0..=k {
        let mut drafted = Vec::new();
        let mut probe = build_model(llama_cfg(), 11, KvCacheDType::Fp32, None);
        probe.clear_cache();
        let _ = probe.forward(&prompt);
        let mut row = logits.clone();
        for i in 0..k {
            let t = Sampler::greedy().sample(&row);
            if i == reject_at {
                drafted.push((t + 1) % vocab as u32);
            } else {
                drafted.push(t);
            }
            if i + 1 < k || reject_at == k {
                let next = probe.forward(&[drafted[i]]);
                row = next.as_f32_slice()[..vocab].to_vec();
            }
        }

        let mut model = build_model(llama_cfg(), 11, KvCacheDType::Fp32, None);
        model.clear_cache();
        let _ = model.forward(&prompt);
        let verify = model.forward(&drafted);
        let v = verify.as_f32_slice();

        let mut accepted = 0usize;
        while accepted < k {
            let dist = if accepted == 0 {
                logits.as_slice()
            } else {
                &v[(accepted - 1) * vocab..accepted * vocab]
            };
            if Sampler::greedy().sample(dist) == drafted[accepted] {
                accepted += 1;
            } else {
                break;
            }
        }
        assert_eq!(
            accepted, reject_at,
            "constructed draft should reject at {reject_at}"
        );

        let keep = prompt.len() + accepted;
        model.truncate_cache_len(keep);
        let replacement = if accepted < k {
            let dist = if accepted == 0 {
                logits.as_slice()
            } else {
                &v[(accepted - 1) * vocab..accepted * vocab]
            };
            Sampler::greedy().sample(dist)
        } else {
            Sampler::greedy().sample(&v[(k - 1) * vocab..k * vocab])
        };
        let after = model.forward(&[replacement]);
        let got = after.as_f32_slice()[..vocab].to_vec();

        let mut committed = prompt.to_vec();
        committed.extend_from_slice(&drafted[..accepted.min(k)]);
        committed.push(replacement);
        let mut fresh = build_model(llama_cfg(), 11, KvCacheDType::Fp32, None);
        let expected = last_logits_after(&mut fresh, &committed);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 2e-4,
            "rollback at reject_at={reject_at} left stale KV (max abs diff {diff})"
        );
    }

    // Same rollback check on a Q8 cache.
    let mut q8 = build_model(llama_cfg(), 11, KvCacheDType::Q8, None);
    q8.clear_cache();
    let _ = q8.forward(&prompt);
    let drafted = vec![0u32, 1, 2, 3];
    let _ = q8.forward(&drafted);
    q8.truncate_cache_len(prompt.len() + 1);
    let got = q8.forward(&[7]);
    let mut seq = prompt.to_vec();
    seq.push(drafted[0]);
    seq.push(7);
    let mut fresh = build_model(llama_cfg(), 11, KvCacheDType::Q8, None);
    let expected = last_logits_after(&mut fresh, &seq);
    let diff = max_abs_diff(got.as_f32_slice(), &expected);
    assert!(diff < 5e-2, "Q8 rollback diverged (max abs diff {diff})");

    let _ = logits;
}

#[test]
fn stochastic_residual_matches_target_distribution() {
    // Toy vocab: speculative decoding of one token with Leviathan acceptance
    // must recover p_target, independent of p_draft.
    let p_target = [0.50f32, 0.30, 0.15, 0.05];
    let p_draft = [0.10f32, 0.40, 0.40, 0.10];
    let n = 40_000usize;
    let mut rng = StdRng::seed_from_u64(7);
    let mut counts = [0u64; 4];

    for _ in 0..n {
        // Sample draft token.
        let r: f32 = rand::Rng::gen(&mut rng);
        let mut cum = 0.0;
        let mut d = 3usize;
        for (i, p) in p_draft.iter().enumerate() {
            cum += *p;
            if r <= cum {
                d = i;
                break;
            }
        }
        let accept_p = (p_target[d] / p_draft[d]).min(1.0);
        let u: f32 = rand::Rng::gen(&mut rng);
        let token = if u < accept_p {
            d
        } else {
            let residual = residual_distribution(&p_target, &p_draft);
            let r2: f32 = rand::Rng::gen(&mut rng);
            let mut c = 0.0;
            let mut t = 3usize;
            for (i, p) in residual.iter().enumerate() {
                c += *p;
                if r2 <= c {
                    t = i;
                    break;
                }
            }
            t
        };
        counts[token] += 1;
    }

    for i in 0..4 {
        let freq = counts[i] as f32 / n as f32;
        assert!(
            (freq - p_target[i]).abs() < 0.02,
            "token {i}: empirical {freq} vs target {}",
            p_target[i]
        );
    }
}

#[test]
fn stochastic_speculative_decode_runs_and_emits() {
    let prompt = [2u32, 4, 6];
    let mut target = build_model(llama_cfg(), 4, KvCacheDType::Fp32, None);
    let mut draft = build_model(llama_cfg(), 8, KvCacheDType::Fp32, None);
    let mut cfg = SpeculativeConfig::draft_model(3);
    cfg.seed = Some(42);
    let mut decoder = SpeculativeDecoder::with_sampler(
        &mut target,
        Some(&mut draft),
        cfg,
        Sampler::temperature(0.9),
    );
    let got = decoder.generate(&prompt, 12, None);
    assert_eq!(got.len(), 12);
    assert!(decoder.stats().proposed > 0);
}

#[test]
fn prefix_cache_composes_with_speculative_decode() {
    let prompt = [5u32, 6, 7, 8, 9, 10];
    let n = 12;

    let mut baseline = build_model(llama_cfg(), 6, KvCacheDType::Fp32, None);
    baseline.enable_prefix_cache(PrefixCacheConfig::default());
    let expected = baseline.generate(&prompt, n, &Sampler::greedy());
    // Second call restores the cached prefix.
    let expected2 = baseline.generate(&prompt, n, &Sampler::greedy());
    assert_eq!(expected, expected2);
    let stats = baseline.prefix_cache_stats().unwrap();
    assert!(
        stats.hits >= 1,
        "prefix cache should hit on the second generate"
    );

    let mut target = build_model(llama_cfg(), 6, KvCacheDType::Fp32, None);
    target.enable_prefix_cache(PrefixCacheConfig::default());
    // Warm the prefix cache with a standard generate.
    let _ = target.generate(&prompt, 2, &Sampler::greedy());
    let mut draft = build_model(llama_cfg(), 21, KvCacheDType::Fp32, None);
    let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, 4);
    let got = decoder.generate(&prompt, n, None);
    assert_eq!(got, expected, "prefix cache + speculative greedy mismatch");
    let stats = target.prefix_cache_stats().unwrap();
    assert!(stats.hits >= 1);

    let mut target = build_model(llama_cfg(), 6, KvCacheDType::Q8, None);
    target.enable_prefix_cache(PrefixCacheConfig::default());
    let _ = target.generate(&prompt, 2, &Sampler::greedy());
    let mut decoder = SpeculativeDecoder::ngram(&mut target, 3, 2);
    let got = decoder.generate(&prompt, n, None);
    let mut q8 = build_model(llama_cfg(), 6, KvCacheDType::Q8, None);
    let expected_q8 = q8.generate(&prompt, n, &Sampler::greedy());
    assert_eq!(got, expected_q8, "Q8 prefix + n-gram speculative mismatch");
}

#[test]
fn mmap_bittyq_draft_and_target_greedy_identity() {
    let dir = std::env::temp_dir();
    let target_path = dir.join("bitty_spec_target.bittyq");
    let draft_path = dir.join("bitty_spec_draft.bittyq");

    let target = build_model(
        llama_cfg(),
        13,
        KvCacheDType::Fp32,
        Some(&QuantConfig::ternary_grouped(8).without_a8()),
    );
    target.save_quantized(&target_path).unwrap();
    let draft = build_model(
        llama_cfg(),
        17,
        KvCacheDType::Fp32,
        Some(&QuantConfig::ternary_grouped(8).without_a8()),
    );
    draft.save_quantized(&draft_path).unwrap();

    let prompt = [1u32, 2, 3, 4];
    let mut loaded_target = Model::load_quantized_mmap(&target_path).unwrap();
    let expected = loaded_target.generate(&prompt, 10, &Sampler::greedy());

    let mut loaded_target = Model::load_quantized_mmap(&target_path).unwrap();
    let mut loaded_draft = Model::load_quantized_mmap(&draft_path).unwrap();
    let mut decoder = SpeculativeDecoder::new(&mut loaded_target, &mut loaded_draft, 4);
    let got = decoder.generate(&prompt, 10, None);
    assert_eq!(got, expected);

    let _ = std::fs::remove_file(&target_path);
    let _ = std::fs::remove_file(&draft_path);
}
