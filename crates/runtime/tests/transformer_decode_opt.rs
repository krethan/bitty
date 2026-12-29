//! Regression tests for BitLinear::forward_multi / forward_multi_into and
//! single-token CPU BitTransformerLayer decode parity across architectures.

use bitllm_runtime::layers::Linear;
use bitllm_runtime::{Activation, BitLinear, KvCache, Model, ModelConfig, QuantConfig};
use bitllm_tensor::Tensor;

fn det_tensor(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let data: Vec<f32> = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            (u - 0.5) * 1.5
        })
        .collect();
    Tensor::from_slice(&data, shape)
}

#[test]
fn bitlinear_forward_multi_matches_individual_with_biases() {
    let cfg = QuantConfig::ternary();
    let mut l0 = Linear::new(det_tensor(&[128, 64], 1), Some(det_tensor(&[128], 11)));
    let mut l1 = Linear::new(det_tensor(&[32, 64], 2), Some(det_tensor(&[32], 12)));
    let mut l2 = Linear::new(det_tensor(&[32, 64], 3), None);
    let _ = (&mut l0, &mut l1, &mut l2);

    let b0 = BitLinear::from_linear_with_config(&l0, &cfg);
    let b1 = BitLinear::from_linear_with_config(&l1, &cfg);
    let b2 = BitLinear::from_linear_with_config(&l2, &cfg);

    for m in [1usize, 3] {
        let x = det_tensor(&[m, 64], 42 + m as u64);
        let r0 = b0.forward(&x);
        let r1 = b1.forward(&x);
        let r2 = b2.forward(&x);

        let multi = BitLinear::forward_multi(&x, &[&b0, &b1, &b2]);
        assert_eq!(multi.len(), 3);
        for (got, exp) in multi.iter().zip([&r0, &r1, &r2].iter()) {
            assert_eq!(got.shape(), exp.shape());
            for (i, (&g, &e)) in got
                .as_f32_slice()
                .iter()
                .zip(exp.as_f32_slice().iter())
                .enumerate()
            {
                assert!((g - e).abs() <= 1e-5, "m={m} i={i}: got={g} exp={e}");
            }
        }
    }
}

#[test]
fn single_token_decode_matches_batched_slot_decode_across_activations() {
    for (act, sub_ln) in [
        (Activation::Relu2Gated, true),
        (Activation::SiluGated, false),
        (Activation::GeluGated, false),
        (Activation::Gelu, false),
    ] {
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 2;
        cfg.hidden_size = 64;
        cfg.num_heads = 4;
        cfg.num_kv_heads = Some(2);
        cfg.intermediate_size = 128;
        cfg.activation = act;
        cfg.sub_ln = sub_ln;

        let mut model = Model::new(cfg.clone());
        model.quantize_ternary();
        let bit_layers = model.bit_layers.as_ref().unwrap();

        let prompt = det_tensor(&[4, cfg.hidden_size], 100);
        let step_tok = det_tensor(&[1, cfg.hidden_size], 200);

        let mut cache_single = KvCache::new(
            cfg.num_layers,
            1,
            cfg.max_seq_len,
            cfg.num_kv_heads(),
            cfg.head_dim(),
        );
        let mut cache_batch = KvCache::new(
            cfg.num_layers,
            1,
            cfg.max_seq_len,
            cfg.num_kv_heads(),
            cfg.head_dim(),
        );

        let mut h1 = prompt.clone();
        let mut h2 = prompt.clone();
        for (idx, layer) in bit_layers.iter().enumerate() {
            h1 = layer.forward(&h1, Some(&mut cache_single), idx, 0);
            h2 = layer.forward(&h2, Some(&mut cache_batch), idx, 0);
        }

        // Single-token CPU fast path vs forward_batch_gpu(batch=1)
        let mut out_single = step_tok.clone();
        let mut out_batch = step_tok.clone();
        for (idx, layer) in bit_layers.iter().enumerate() {
            out_single = layer.forward(&out_single, Some(&mut cache_single), idx, 4);
            out_batch =
                layer.forward_batch_gpu(&out_batch, Some(&mut cache_batch), idx, &[4], None, None);
        }

        let max_diff = out_single
            .as_f32_slice()
            .iter()
            .zip(out_batch.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "act={act:?} sub_ln={sub_ln}: single-token vs batch-1 max_diff={max_diff}"
        );
    }
}

#[test]
fn simd_relu2_mul_sum_sq_and_inplace_norm_helpers_match_scalar() {
    for n in [1usize, 7, 15, 16, 31, 32, 33, 128, 257, 6912] {
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.5).collect();
        let up_init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos() * 1.2).collect();
        let w: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i as f32) * 0.05).sin() * 0.3)
            .collect();

        // Scalar reference
        let mut up_ref = up_init.clone();
        let mut sum_sq_ref = 0.0f32;
        for i in 0..n {
            let r = gate[i].max(0.0);
            let v = up_ref[i] * (r * r);
            up_ref[i] = v;
            sum_sq_ref += v * v;
        }
        let inv_rms = 1.0 / (sum_sq_ref / n as f32 + 1e-5).sqrt();
        for i in 0..n {
            up_ref[i] = up_ref[i] * w[i] * inv_rms;
        }

        // SIMD fused path
        let mut up_simd = up_init.clone();
        let sum_sq_simd = bitllm_tensor::simd::f32_relu2_mul_sum_sq(&gate, &mut up_simd);
        let rel_sum = (sum_sq_simd - sum_sq_ref).abs() / sum_sq_ref.abs().max(1.0);
        assert!(rel_sum < 1e-5, "n={n} sum_sq rel_err={rel_sum}");
        let inv_rms_simd = 1.0 / (sum_sq_simd / n as f32 + 1e-5).sqrt();
        bitllm_tensor::simd::f32_mul_scaled_inplace(&mut up_simd, &w, inv_rms_simd);

        let max_err = up_simd
            .iter()
            .zip(up_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "n={n} fused relu2+subln max_err={max_err}");

        // f32_add_inplace parity
        let mut acc = up_init.clone();
        bitllm_tensor::simd::f32_add_inplace(&mut acc, &w);
        for i in 0..n {
            assert!((acc[i] - (up_init[i] + w[i])).abs() < 1e-6);
        }
    }
}
