//! Batched quantized decode parity and KV-cache prefix-cache lifecycle tests.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::config::{Activation, Architecture, ModelConfig};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::{EmbedDType, KvCacheDType, Model, PrefixCacheConfig};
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
    }
}

fn last_row(logits: &Tensor) -> Vec<f32> {
    let vocab = logits.shape()[1];
    let rows = logits.shape()[0];
    logits.as_f32_slice()[(rows - 1) * vocab..rows * vocab].to_vec()
}

fn row(logits: &Tensor, i: usize) -> Vec<f32> {
    let vocab = logits.shape()[1];
    logits.as_f32_slice()[i * vocab..(i + 1) * vocab].to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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

fn gemma2_cfg() -> ModelConfig {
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

fn quantized(config: ModelConfig, quant: &QuantConfig, kv: KvCacheDType) -> Model {
    let mut model = Model::new(config);
    randomize_model(&mut model);
    model.quantize_with_config(quant);
    model.set_kv_cache_dtype(kv);
    model
}

fn hetero_prompts(batch: usize) -> Vec<Vec<u32>> {
    let base: [&[u32]; 8] = [
        &[1, 2, 3],
        &[4, 5, 6, 7, 8],
        &[9, 1],
        &[2, 4, 6, 8, 10, 12, 14],
        &[3, 3, 3, 3],
        &[7],
        &[8, 6, 4, 2, 1],
        &[5, 5, 1, 9, 2, 8],
    ];
    (0..batch).map(|i| base[i].to_vec()).collect()
}

fn decode_tokens(batch: usize) -> Vec<u32> {
    (0..batch).map(|i| ((i as u32) * 3 + 11) % 31 + 1).collect()
}

fn assert_batched_decode_parity(mut model: Model, batch: usize, label: &str, tol: f32) {
    let prompts = hetero_prompts(batch);
    let next = decode_tokens(batch);

    let mut independent = Vec::with_capacity(batch);
    for (i, prompt) in prompts.iter().enumerate() {
        model.reserve_cache_batch(1);
        model.clear_cache();
        let _ = model.forward(prompt);
        let logits = model.forward(&[next[i]]);
        independent.push(last_row(&logits));
    }

    model.reserve_cache_batch(batch);
    for (slot, prompt) in prompts.iter().enumerate() {
        model.cache.as_mut().unwrap().clear_slot(slot);
        let _ = model.forward_slot(prompt, slot, None);
    }
    let positions: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let slots: Vec<usize> = (0..batch).collect();
    let batched = model.forward_batch_decode_slots(&next, &slots, &positions, None);
    assert_eq!(batched.shape(), &[batch, model.config.vocab_size]);

    for i in 0..batch {
        let diff = max_abs_diff(&row(&batched, i), &independent[i]);
        assert!(
            diff <= tol,
            "{label}: batch row {i} (prompt_len={}) diverged (max abs diff {diff}, tol {tol})",
            prompts[i].len()
        );
        assert!(
            row(&batched, i).iter().all(|v| v.is_finite()),
            "{label}: non-finite logits in row {i}"
        );
    }
}

fn run_batched_matrix(quant: QuantConfig, embed: Option<EmbedDType>, kv: KvCacheDType, arch: &str) {
    let tol = 1e-4;
    for &batch in &[1usize, 2, 4, 8] {
        for (cfg, name) in [
            (llama_cfg(), "mha"),
            (gqa_cfg(), "gqa"),
            (gemma2_cfg(), "gemma2"),
        ] {
            let mut model = quantized(cfg, &quant, kv);
            if let Some(dtype) = embed {
                model.compress_embed_lm_head(dtype, dtype).unwrap();
            }
            let label = format!(
                "{arch} {name} B={batch} kv={} embed={}",
                kv.as_str(),
                embed.map(|d| d.as_str()).unwrap_or("fp32")
            );
            assert_batched_decode_parity(model, batch, &label, tol);
        }
    }
}

#[test]
fn batched_decode_ternary_fp32_kv() {
    run_batched_matrix(
        QuantConfig::ternary_grouped(8).without_a8(),
        None,
        KvCacheDType::Fp32,
        "ternary",
    );
}

#[test]
fn batched_decode_q4_fp32_kv() {
    run_batched_matrix(
        QuantConfig::q4_grouped(8).without_a8(),
        None,
        KvCacheDType::Fp32,
        "q4",
    );
}

#[test]
fn batched_decode_ternary_q8_kv() {
    run_batched_matrix(
        QuantConfig::ternary_grouped(8).without_a8(),
        None,
        KvCacheDType::Q8,
        "ternary",
    );
}

#[test]
fn batched_decode_q4_q8_kv() {
    run_batched_matrix(
        QuantConfig::q4_grouped(8).without_a8(),
        None,
        KvCacheDType::Q8,
        "q4",
    );
}

#[test]
fn batched_decode_f16_q8_embeddings() {
    for embed in [EmbedDType::F16, EmbedDType::Q8] {
        for kv in [KvCacheDType::Fp32, KvCacheDType::Q8] {
            run_batched_matrix(
                QuantConfig::ternary_grouped(8).without_a8(),
                Some(embed),
                kv,
                "ternary",
            );
        }
    }
}

#[test]
fn batched_decode_noncontiguous_slots() {
    let mut model = quantized(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        KvCacheDType::Fp32,
    );
    model.reserve_cache_batch(4);
    let prompts = hetero_prompts(2);
    let next = decode_tokens(2);
    let slots = [1usize, 3];

    let mut expected = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        model.reserve_cache_batch(1);
        model.clear_cache();
        let _ = model.forward(prompt);
        expected.push(last_row(&model.forward(&[next[i]])));
    }

    model.reserve_cache_batch(4);
    for (i, prompt) in prompts.iter().enumerate() {
        model.cache.as_mut().unwrap().clear_slot(slots[i]);
        let _ = model.forward_slot(prompt, slots[i], None);
    }
    let positions: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let logits = model.forward_batch_decode_slots(&next, &slots, &positions, None);
    for (i, expected_row) in expected.iter().enumerate() {
        let diff = max_abs_diff(&row(&logits, i), expected_row);
        assert!(diff <= 1e-4, "noncontiguous slot {i} diff {diff}");
    }
}

fn uncached_prefill_logits(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    model.clear_cache();
    last_row(&model.forward(tokens))
}

fn cached_prefill_logits(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    last_row(&model.prefill_with_prefix_cache(tokens))
}

fn assert_prefix_parity(model: &mut Model, tokens: &[u32], label: &str, tol: f32) {
    let expected = uncached_prefill_logits(model, tokens);
    let got = cached_prefill_logits(model, tokens);
    let diff = max_abs_diff(&got, &expected);
    assert!(
        diff <= tol,
        "{label}: prefix-cache prefill diverged (max abs diff {diff}, tol {tol})"
    );
}

fn prefix_model(kv: KvCacheDType, budget_entries: usize, max_bytes: usize) -> Model {
    let mut model = quantized(
        llama_cfg(),
        &QuantConfig::ternary_grouped(8).without_a8(),
        kv,
    );
    model.enable_prefix_cache(PrefixCacheConfig {
        max_entries: budget_entries,
        max_bytes,
    });
    model
}

#[test]
fn prefix_cache_full_partial_and_miss_parity() {
    for kv in [KvCacheDType::Fp32, KvCacheDType::Q8] {
        let tol = if kv == KvCacheDType::Fp32 { 0.0 } else { 1e-5 };
        let mut model = prefix_model(kv, 8, 8 << 20);
        let prompt = vec![1u32, 2, 3, 4, 5, 6, 7, 8];

        // Cold miss: full prefill, then store.
        assert_prefix_parity(&mut model, &prompt, &format!("{kv:?} cold"), tol);
        let stats = model.prefix_cache_stats().unwrap();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 0);

        // Full prefix hit minus last token: same prompt again.
        assert_prefix_parity(&mut model, &prompt, &format!("{kv:?} full hit"), tol);
        let stats = model.prefix_cache_stats().unwrap();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.cached_prefix_tokens, (prompt.len() - 1) as u64);

        // Partial hit: shared prefix plus a new suffix.
        let grown = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_prefix_parity(&mut model, &grown, &format!("{kv:?} partial"), tol);
        let stats = model.prefix_cache_stats().unwrap();
        assert_eq!(stats.hits, 2);

        // Zero-overlap miss.
        let other = vec![20u32, 21, 22, 23];
        assert_prefix_parity(&mut model, &other, &format!("{kv:?} miss"), tol);
        let stats = model.prefix_cache_stats().unwrap();
        assert_eq!(stats.misses, 2);
    }
}

#[test]
fn prefix_cache_multiturn_growing_prefix() {
    for kv in [KvCacheDType::Fp32, KvCacheDType::Q8] {
        let tol = if kv == KvCacheDType::Fp32 { 0.0 } else { 1e-5 };
        let mut model = prefix_model(kv, 8, 8 << 20);
        let turn1 = vec![1u32, 2, 3, 4, 5];
        let turn2 = vec![1u32, 2, 3, 4, 5, 9, 8, 7];
        let turn3 = vec![1u32, 2, 3, 4, 5, 9, 8, 7, 6, 6];
        assert_prefix_parity(&mut model, &turn1, "turn1", tol);
        assert_prefix_parity(&mut model, &turn2, "turn2", tol);
        assert_prefix_parity(&mut model, &turn3, "turn3", tol);
        let stats = model.prefix_cache_stats().unwrap();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 2);
        assert!(stats.cached_prefix_tokens >= (turn1.len() + turn2.len()) as u64);
    }
}

#[test]
fn prefix_cache_lru_eviction_under_tight_budget() {
    let mut probe = prefix_model(KvCacheDType::Fp32, 8, 8 << 20);
    let a = vec![1u32, 2, 3, 4];
    let _ = probe.prefill_with_prefix_cache(&a);
    let entry_bytes = probe.prefix_cache_stats().unwrap().bytes;
    assert!(entry_bytes > 0);

    let mut model = prefix_model(KvCacheDType::Fp32, 8, entry_bytes);
    let b = vec![5u32, 6, 7, 8];
    let c = vec![9u32, 10, 11, 12];
    let _ = model.prefill_with_prefix_cache(&a);
    let _ = model.prefill_with_prefix_cache(&b);
    let stats = model.prefix_cache_stats().unwrap();
    assert_eq!(stats.entries, 1, "tight budget should keep a single entry");
    assert!(stats.evictions >= 1);

    // `a` was evicted: looking it up is a miss, and logits still match.
    assert_prefix_parity(&mut model, &a, "after eviction", 0.0);
    let _ = model.prefill_with_prefix_cache(&c);
    assert_eq!(model.prefix_cache_stats().unwrap().entries, 1);
}

#[test]
fn prefix_cache_invalidates_on_kv_mode_and_reload() {
    let mut model = prefix_model(KvCacheDType::Fp32, 8, 8 << 20);
    let prompt = vec![1u32, 2, 3, 4, 5];
    let _ = model.prefill_with_prefix_cache(&prompt);
    assert_eq!(model.prefix_cache_stats().unwrap().entries, 1);

    model.set_kv_cache_dtype(KvCacheDType::Q8);
    assert_eq!(model.prefix_cache_stats().unwrap().entries, 0);
    assert_prefix_parity(&mut model, &prompt, "after kv switch", 1e-5);
    assert_eq!(model.prefix_cache_stats().unwrap().misses, 2);

    model.invalidate_prefix_cache();
    assert_eq!(model.prefix_cache_stats().unwrap().entries, 0);
    assert_prefix_parity(&mut model, &prompt, "after reload invalidate", 1e-5);
}

#[test]
fn prefix_cache_generate_matches_uncached() {
    let sampler = bitllm_runtime::Sampler::greedy();
    let prompt = [1u32, 2, 3, 4, 5, 6];
    for kv in [KvCacheDType::Fp32, KvCacheDType::Q8] {
        let mut cold = quantized(
            llama_cfg(),
            &QuantConfig::ternary_grouped(8).without_a8(),
            kv,
        );
        let expected = cold.generate(&prompt, 6, &sampler);

        let mut cached = quantized(
            llama_cfg(),
            &QuantConfig::ternary_grouped(8).without_a8(),
            kv,
        );
        cached.enable_prefix_cache(PrefixCacheConfig::default());
        let first = cached.generate(&prompt, 6, &sampler);
        let second = cached.generate(&prompt, 6, &sampler);
        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert!(cached.prefix_cache_stats().unwrap().hits >= 1);
    }
}
