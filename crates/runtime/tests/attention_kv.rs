//! Q8 KV-cache and AVX2 attention parity: decode vs prefill, Q8 vs FP32
//! logits on a synthetic multi-layer model, and cache reset/growth.

use bitllm_quantization::QuantConfig;
use bitllm_runtime::attention::{with_scalar_attention, KvCacheDType};
use bitllm_runtime::config::{Activation, Architecture, ModelConfig};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::sdpa::scaled_dot_product_attention_cached;
use bitllm_runtime::{KvCache, Model};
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn mean_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len().max(1) as f32
}

fn gqa_cfg() -> ModelConfig {
    ModelConfig {
        num_kv_heads: Some(2),
        max_seq_len: 64,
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
        attn_logit_softcap: Some(50.0),
        final_logit_softcap: Some(30.0),
        query_pre_attn_scalar: Some(16.0),
        max_seq_len: 64,
        ..ModelConfig::tiny_test()
    }
}

fn decode_matches_prefill(model: &mut Model, tokens: &[u32], label: &str, tol: f32) {
    model.clear_cache();
    let full = model.forward(tokens);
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
            "{label}: decode step {i} diverged from prefill (max abs {diff}, tol {tol})"
        );
    }

    model.clear_cache();
    let _ = model.forward(&tokens[..tokens.len() - 1]);
    let decoded = model.forward(&tokens[tokens.len() - 1..]);
    let diff = max_abs_diff(&last_row(&decoded), &expected_last);
    assert!(
        diff < tol,
        "{label}: prefill+decode diverged (max abs {diff}, tol {tol})"
    );
}

const TOKENS: &[u32] = &[3, 7, 11, 5, 9, 1, 4, 8];

#[test]
fn q8_fp32_model_decode_matches_prefill() {
    let mut model = Model::new(gqa_cfg());
    randomize_model(&mut model);
    model.set_kv_cache_dtype(KvCacheDType::Q8);
    decode_matches_prefill(&mut model, TOKENS, "fp32 weights + q8 kv", 2e-3);
}

#[test]
fn q8_quantized_model_decode_matches_prefill() {
    let mut model = Model::new(gqa_cfg());
    randomize_model(&mut model);
    model.quantize_with_config(&QuantConfig::ternary_grouped(8).without_a8());
    model.set_kv_cache_dtype(KvCacheDType::Q8);
    decode_matches_prefill(&mut model, TOKENS, "ternary + q8 kv", 3e-3);
}

#[test]
fn q8_gemma_softcap_decode_matches_prefill() {
    let mut model = Model::new(gemma_cfg());
    randomize_model(&mut model);
    model.set_kv_cache_dtype(KvCacheDType::Q8);
    decode_matches_prefill(&mut model, TOKENS, "gemma2 q8 kv", 3e-3);
}

#[test]
fn q8_vs_fp32_kv_logits_documented_diff() {
    let tokens: Vec<u32> = (0..32).map(|i| (i * 3 + 1) % 200).collect();
    let mut fp32 = Model::new(gqa_cfg());
    randomize_model(&mut fp32);
    let mut q8 = fp32.deep_clone();
    q8.set_kv_cache_dtype(KvCacheDType::Q8);

    fp32.clear_cache();
    q8.clear_cache();
    let a = fp32.forward(&tokens);
    let b = q8.forward(&tokens);
    let max = max_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    let mean = mean_abs_diff(a.as_f32_slice(), b.as_f32_slice());
    eprintln!("q8 vs fp32 KV prefill logits: max_abs={max:.6} mean_abs={mean:.6}");
    assert!(
        max < 0.35,
        "Q8 KV cache drifted too far from FP32 (max abs {max}, mean {mean})"
    );
    assert!(mean < 0.08, "Q8 KV mean abs diff {mean} too large");

    // Multi-step decode after a shorter prefill.
    fp32.clear_cache();
    q8.clear_cache();
    let _ = fp32.forward(&tokens[..16]);
    let _ = q8.forward(&tokens[..16]);
    let mut max_dec = 0.0f32;
    let mut sum_dec = 0.0f32;
    let mut n = 0usize;
    for t in &tokens[16..] {
        let la = last_row(&fp32.forward(&[*t]));
        let lb = last_row(&q8.forward(&[*t]));
        max_dec = max_dec.max(max_abs_diff(&la, &lb));
        sum_dec += mean_abs_diff(&la, &lb);
        n += 1;
    }
    let mean_dec = sum_dec / n.max(1) as f32;
    eprintln!("q8 vs fp32 KV decode logits: max_abs={max_dec:.6} mean_abs={mean_dec:.6}");
    assert!(max_dec < 0.45, "Q8 decode max abs {max_dec}");
}

#[test]
fn q8_cache_clear_and_slot_reuse() {
    let mut cache = KvCache::with_dtype(1, 2, 8, 1, 4, KvCacheDType::Q8);
    let k = Tensor::from_slice(&[0.5, -0.25, 0.1, 0.2], &[1, 1, 4]);
    let v = Tensor::from_slice(&[1.0, 0.0, -1.0, 0.5], &[1, 1, 4]);
    cache.update(0, 0, &k, &v, 0);
    cache.reserve(0, 0, 1);
    cache.update(0, 1, &k, &v, 0);
    cache.reserve(1, 0, 1);
    cache.clear_slot(0);
    assert_eq!(cache.seq_len(0), 0);
    assert_eq!(cache.seq_len(1), 1);
    cache.clear();
    assert_eq!(cache.seq_len(0), 0);
    assert_eq!(cache.seq_len(1), 0);
}

#[test]
fn fp32_cached_sdpa_avx2_matches_scalar_gqa() {
    let nh = 4;
    let nkv = 2;
    let hd = 8;
    let seq = 6;
    let mut cache = KvCache::new(1, 1, 16, nkv, hd);
    let k: Vec<f32> = (0..nkv * seq * hd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.07)
        .collect();
    let v: Vec<f32> = (0..nkv * seq * hd)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    cache.update(
        0,
        0,
        &Tensor::from_slice(&k, &[nkv, seq, hd]),
        &Tensor::from_slice(&v, &[nkv, seq, hd]),
        0,
    );
    cache.reserve(0, 0, seq);
    let qdata: Vec<f32> = (0..nh * seq * hd)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.08)
        .collect();
    let q = Tensor::from_slice(&qdata, &[nh, seq, hd]);
    let mut scores = vec![0.0f32; seq];
    let mut acc = vec![0.0f32; hd];
    let simd = scaled_dot_product_attention_cached(
        &q,
        &cache,
        0,
        nh,
        nkv,
        hd,
        seq,
        seq,
        0,
        0,
        0,
        &mut scores,
        &mut acc,
        0.35,
        50.0,
    );
    let scalar = with_scalar_attention(|| {
        let mut scores = vec![0.0f32; seq];
        let mut acc = vec![0.0f32; hd];
        scaled_dot_product_attention_cached(
            &q,
            &cache,
            0,
            nh,
            nkv,
            hd,
            seq,
            seq,
            0,
            0,
            0,
            &mut scores,
            &mut acc,
            0.35,
            50.0,
        )
    });
    let diff = max_abs_diff(simd.as_f32_slice(), scalar.as_f32_slice());
    assert!(diff <= 1e-4, "cached SDPA AVX2 vs scalar max abs {diff}");
}

#[test]
fn kv_cache_quant_parse_and_auto_threshold() {
    use bitllm_runtime::{KvCacheDType, KvCacheQuant, ModelConfig};

    assert_eq!(KvCacheQuant::parse("auto").unwrap(), KvCacheQuant::Auto);
    assert_eq!(KvCacheQuant::parse("int8").unwrap(), KvCacheQuant::Int8);
    assert_eq!(KvCacheQuant::parse("q8").unwrap(), KvCacheQuant::Int8);
    assert_eq!(KvCacheQuant::parse("fp32").unwrap(), KvCacheQuant::Fp32);
    assert!(KvCacheQuant::parse("fp16").is_err());

    let mut small = ModelConfig::tiny_test();
    small.num_heads = 9;
    small.num_kv_heads = Some(3);
    small.hidden_size = 576; // kv_width = 3 * 64 = 192 < 512
    assert_eq!(
        KvCacheQuant::Auto.to_dtype_for_config(&small),
        KvCacheDType::Fp32
    );

    let mut large = ModelConfig::tiny_test();
    large.num_heads = 20;
    large.num_kv_heads = Some(5);
    large.hidden_size = 2560; // kv_width = 5 * 128 = 640 >= 512
    assert_eq!(
        KvCacheQuant::Auto.to_dtype_for_config(&large),
        KvCacheDType::Q8
    );
    assert_eq!(
        KvCacheQuant::Fp32.to_dtype_for_config(&large),
        KvCacheDType::Fp32
    );
    assert_eq!(
        KvCacheQuant::Int8.to_dtype_for_config(&small),
        KvCacheDType::Q8
    );
}

#[test]
fn gqa_grouped_q8_and_fp32_decode_attention_matches_scalar_at_long_context() {
    use bitllm_runtime::kv_cache::{KvCache, KvCacheDType};
    use bitllm_runtime::sdpa::{scaled_dot_product_attention_cached_into, with_scalar_attention};

    for dtype in [KvCacheDType::Fp32, KvCacheDType::Q8] {
        for (num_heads, num_kv_heads, head_dim, ctx_len, softcap) in [
            (20usize, 5usize, 128usize, 256usize, 0.0f32),
            (8, 2, 64, 96, 30.0),
            (4, 4, 48, 40, 0.0),
        ] {
            let mut cache = KvCache::with_dtype(1, 1, ctx_len + 4, num_kv_heads, head_dim, dtype);
            cache.reserve(0, 0, ctx_len);
            for pos in 0..ctx_len {
                let k: Vec<f32> = (0..num_kv_heads * head_dim)
                    .map(|i| (((pos * 31 + i) as f32) * 0.017).sin() * 0.7)
                    .collect();
                let v: Vec<f32> = (0..num_kv_heads * head_dim)
                    .map(|i| (((pos * 19 + i) as f32) * 0.023).cos() * 0.7)
                    .collect();
                cache.update_single_token(0, 0, &k, &v, pos);
            }
            let q: Vec<f32> = (0..num_heads * head_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.9)
                .collect();
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut out_simd = vec![0.0f32; num_heads * head_dim];
            let mut out_scalar = vec![0.0f32; num_heads * head_dim];
            scaled_dot_product_attention_cached_into(
                &q,
                &cache,
                0,
                num_heads,
                num_kv_heads,
                head_dim,
                ctx_len,
                0,
                0,
                ctx_len - 1,
                scale,
                softcap,
                &mut out_simd,
            );
            with_scalar_attention(|| {
                scaled_dot_product_attention_cached_into(
                    &q,
                    &cache,
                    0,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    ctx_len,
                    0,
                    0,
                    ctx_len - 1,
                    scale,
                    softcap,
                    &mut out_scalar,
                );
            });
            let max_err = out_simd
                .iter()
                .zip(out_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "GQA decode SIMD vs scalar mismatch dtype={dtype:?} heads={num_heads}/{num_kv_heads} dim={head_dim} ctx={ctx_len}: {max_err}"
            );
        }
    }
}
