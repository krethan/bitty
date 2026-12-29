//! INT8 / F16 `lm_head` kernels, fused greedy argmax, and runtime
//! `lm-head-quant` selection across `.bittyq` v1/v2/v3.

use bitllm_quantization::simd::{
    set_force_int8_nodotprod, set_force_int8_novnni, with_simd_backend,
};
use bitllm_quantization::{available_simd_backends, QuantConfig};
use bitllm_runtime::embed_quant::{compressed_lm_head, with_scalar_embed, CompressedMatrix};
use bitllm_runtime::layers::Linear;
use bitllm_runtime::sampler::{argmax, top_k_indices};
use bitllm_runtime::{
    compressed_lm_head_argmax, compressed_lm_head_argmax_batch, EmbedDType, LmHeadQuant, Model,
    ModelConfig, Sampler, PACKED_VERSION, PACKED_VERSION_V2, PACKED_VERSION_V3,
};
use bitllm_tensor::Tensor;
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

fn lcg(n: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * amp
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn reference(h: &[f32], m: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|t| h[i * k + t] * w[j * k + t]).sum();
        }
    }
    out
}

fn for_each_backend(mut f: impl FnMut(&str)) {
    for backend in available_simd_backends() {
        with_simd_backend(backend, || {
            f(backend.as_str());
            set_force_int8_novnni(true);
            set_force_int8_nodotprod(true);
            f("no-dot");
            set_force_int8_novnni(false);
            set_force_int8_nodotprod(false);
        });
    }
}

#[test]
fn int8_and_f16_kernels_match_reference_on_every_backend() {
    let n = 300;
    for k in [32usize, 37, 64, 100, 256, 320] {
        let w = lcg(n * k, 7 + k as u32, 0.1);
        let f16 = CompressedMatrix::from_f32(&w, n, k, EmbedDType::F16);
        let q8 = CompressedMatrix::from_f32(&w, n, k, EmbedDType::Q8).with_int8_acts(true);
        let bias = lcg(n, 3, 0.05);
        for m in [1usize, 2, 4, 5, 8] {
            let h = lcg(m * k, 11 + m as u32, 1.0);
            let mut want = reference(&h, m, k, &w, n);
            for row in want.chunks_mut(n) {
                for (v, b) in row.iter_mut().zip(&bias) {
                    *v += b;
                }
            }
            let mut scalar = vec![0f32; m * n];
            with_scalar_embed(|| compressed_lm_head(&h, m, k, &q8, Some(&bias), &mut scalar));
            for_each_backend(|name| {
                let mut got = vec![0f32; m * n];
                compressed_lm_head(&h, m, k, &f16, Some(&bias), &mut got);
                assert!(max_abs(&got, &want) < 5e-3, "f16 {name} k={k} m={m}");
                compressed_lm_head(&h, m, k, &q8, Some(&bias), &mut got);
                assert!(
                    max_abs(&got, &scalar) < 1e-4,
                    "int8 {name} vs scalar k={k} m={m}"
                );
                assert!(
                    cosine(&got, &want) > 0.999,
                    "int8 {name} cosine k={k} m={m}"
                );
                assert!(max_abs(&got, &want) < 0.1, "int8 {name} abs k={k} m={m}");
            });
        }
    }
}

#[test]
fn fused_argmax_matches_full_logits() {
    let (n, k) = (2000, 160);
    let w = lcg(n * k, 21, 0.2);
    let bias = lcg(n, 5, 0.1);
    let tables = [
        CompressedMatrix::from_f32(&w, n, k, EmbedDType::F16),
        CompressedMatrix::from_f32(&w, n, k, EmbedDType::Q8),
        CompressedMatrix::from_f32(&w, n, k, EmbedDType::Q8).with_int8_acts(true),
    ];
    for_each_backend(|name| {
        for t in &tables {
            for cap in [0.0f32, 0.5] {
                let h = lcg(6 * k, 99, 1.0);
                let mut logits = vec![0f32; 6 * n];
                compressed_lm_head(&h, 6, k, t, Some(&bias), &mut logits);
                let mut batch = [0u32; 6];
                compressed_lm_head_argmax_batch(&h, 6, t, Some(&bias), cap, &mut batch);
                for i in 0..6 {
                    let mut row = logits[i * n..(i + 1) * n].to_vec();
                    if cap > 0.0 {
                        row.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
                    }
                    assert_eq!(batch[i], argmax(&row), "batch {name}");
                    let x = &h[i * k..(i + 1) * k];
                    let mut one = vec![0f32; n];
                    compressed_lm_head(x, 1, k, t, Some(&bias), &mut one);
                    if cap > 0.0 {
                        one.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
                    }
                    assert_eq!(
                        compressed_lm_head_argmax(x, t, Some(&bias), cap),
                        argmax(&one),
                        "single {name}"
                    );
                }
            }
        }
    });
}

#[test]
fn fused_argmax_breaks_ties_by_lowest_index() {
    let (n, k) = (1000, 64);
    let row = lcg(k, 1, 0.5);
    let w: Vec<f32> = (0..n).flat_map(|_| row.iter().copied()).collect();
    for dtype in [EmbedDType::F16, EmbedDType::Q8] {
        let t = CompressedMatrix::from_f32(&w, n, k, dtype).with_int8_acts(true);
        assert_eq!(compressed_lm_head_argmax(&row, &t, None, 0.0), 0);
        let zeros = vec![0f32; k];
        assert_eq!(compressed_lm_head_argmax(&zeros, &t, None, 0.0), 0);
    }
}

#[test]
fn top_k_heap_selects_largest() {
    let logits = lcg(5000, 4, 10.0);
    let mut top: Vec<usize> = top_k_indices(&logits, 40)
        .into_iter()
        .map(|e| e.0)
        .collect();
    let mut want: Vec<usize> = (0..logits.len()).collect();
    want.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    want.truncate(40);
    top.sort_unstable();
    want.sort_unstable();
    assert_eq!(top, want);
    let s = Sampler::top_k(40, 0.8).with_seed(1);
    for _ in 0..50 {
        assert!(want.contains(&(s.sample(&logits) as usize)));
    }
}

fn model(tied: bool) -> Model {
    let cfg = ModelConfig {
        vocab_size: 512,
        hidden_size: 96,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: Some(2),
        intermediate_size: 128,
        max_seq_len: 64,
        tie_word_embeddings: tied,
        ..ModelConfig::tiny_test()
    };
    let mut model = Model::new(cfg);
    randomize_model(&mut model);
    model.embedding.weight = Tensor::from_slice(&lcg(512 * 96, 17, 0.2), &[512, 96]);
    model.lm_head.weight = Tensor::from_slice(&lcg(512 * 96, 23, 0.2), &[512, 96]);
    if tied {
        model.tie_embeddings();
    }
    model.quantize_with_config(&QuantConfig::ternary_grouped(32).without_a8());
    model
}

fn temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bitty_lmhead_{tag}_{:?}.bittyq",
        std::thread::current().id()
    ))
}

#[test]
fn lm_head_quant_parses_modes() {
    assert_eq!(LmHeadQuant::parse("auto").unwrap(), LmHeadQuant::Auto);
    assert_eq!(LmHeadQuant::parse("INT8").unwrap(), LmHeadQuant::Int8);
    assert_eq!(LmHeadQuant::parse("f16").unwrap(), LmHeadQuant::F16);
    assert_eq!(LmHeadQuant::parse("fp32").unwrap(), LmHeadQuant::Fp32);
    assert!(LmHeadQuant::parse("q3").is_err());
    assert_eq!(LmHeadQuant::resolve(Some("f16")).unwrap(), LmHeadQuant::F16);
}

#[test]
fn int8_lm_head_accuracy_and_greedy_parity() {
    for tied in [true, false] {
        let mut reference_model = model(tied);
        let mut int8 = model(tied);
        int8.compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
            .unwrap();
        let before = int8.embed_lm_head_nbytes();
        int8.apply_lm_head_quant(LmHeadQuant::Auto).unwrap();
        assert_eq!(
            int8.lm_head_dtype(),
            EmbedDType::F16,
            "small tables stay f16"
        );
        int8.apply_lm_head_quant(LmHeadQuant::Int8).unwrap();
        assert_eq!(int8.lm_head_dtype(), EmbedDType::Q8);
        assert!(int8.lm_head_int8_acts());
        assert!(int8.embed_lm_head_nbytes() < before);
        if tied {
            assert!(std::sync::Arc::ptr_eq(
                int8.embedding.compressed.as_ref().unwrap(),
                int8.lm_head_c.as_ref().unwrap()
            ));
        } else {
            assert_eq!(int8.embed_dtype(), EmbedDType::F16);
        }

        let prompt: Vec<u32> = (0..24).map(|i| (i * 37 + 5) % 512).collect();
        let a = reference_model.forward(&prompt);
        let b = int8.forward(&prompt);
        let (a, b) = (a.as_f32_slice(), b.as_f32_slice());
        assert!(cosine(a, b) > 0.99, "cosine {}", cosine(a, b));
        assert!(max_abs(a, b) < 0.5, "max abs {}", max_abs(a, b));
        let (mut top1, mut top5) = (0, 0);
        for (ra, rb) in a.chunks(512).zip(b.chunks(512)) {
            top1 += usize::from(argmax(ra) == argmax(rb));
            let ta = top_k_indices(ra, 5);
            let tb = top_k_indices(rb, 5);
            top5 += ta.iter().filter(|x| tb.iter().any(|y| y.0 == x.0)).count();
        }
        assert!(top1 >= 18, "top1 {top1}/24");
        assert!(top5 >= 90, "top5 {top5}/120");

        // Greedy generation through the fused path equals full-logit argmax.
        let fused = int8.generate(&prompt, 8, &Sampler::greedy());
        int8.clear_cache();
        let logits = int8.forward(&prompt);
        let mut next = argmax(&logits.as_f32_slice()[23 * 512..]);
        let mut slow = vec![next];
        for _ in 1..8 {
            let l = int8.forward(&[next]);
            next = argmax(l.as_f32_slice());
            slow.push(next);
        }
        assert_eq!(fused, slow);

        let batched = int8.generate_batch(&[&prompt, &prompt], 8, &Sampler::temperature(0.0), None);
        assert_eq!(batched[0].len(), 8);
        assert_eq!(batched[0], batched[1]);
        assert_eq!(batched[0][0], fused[0]);
    }
}

#[test]
fn lm_head_quant_round_trips_v1_v2_v3() {
    for tied in [true, false] {
        for version in [PACKED_VERSION, PACKED_VERSION_V2, PACKED_VERSION_V3] {
            let mut src = model(tied);
            if version != PACKED_VERSION {
                src.compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
                    .unwrap();
            }
            let path = temp(&format!("v{version}_{tied}"));
            src.save_quantized_version(&path, version).unwrap();
            let mut loaded = Model::load_quantized_mmap(&path).unwrap();
            loaded.apply_lm_head_quant(LmHeadQuant::Int8).unwrap();
            assert!(loaded.lm_head_int8_acts());

            let out = temp(&format!("out{version}_{tied}"));
            loaded.save_quantized(&out).unwrap();
            let mut again = Model::load_quantized(&out).unwrap();
            assert_eq!(again.lm_head_dtype(), EmbedDType::Q8);
            again.apply_lm_head_quant(LmHeadQuant::Int8).unwrap();
            let toks = [3u32, 9, 27, 81];
            let x = loaded.forward(&toks);
            let y = again.forward(&toks);
            assert_eq!(max_abs(x.as_f32_slice(), y.as_f32_slice()), 0.0);

            again.apply_lm_head_quant(LmHeadQuant::F16).unwrap();
            assert_eq!(again.lm_head_dtype(), EmbedDType::F16);
            assert!(!again.lm_head_int8_acts());
            again.apply_lm_head_quant(LmHeadQuant::Fp32).unwrap();
            assert_eq!(again.lm_head_dtype(), EmbedDType::Fp32);
            again.clear_cache();
            let z = again.forward(&toks);
            assert!(cosine(x.as_f32_slice(), z.as_f32_slice()) > 0.999);
            std::fs::remove_file(&path).ok();
            std::fs::remove_file(&out).ok();
        }
    }
}

#[test]
fn q4_lm_head_parse_and_roundtrip() {
    assert_eq!(LmHeadQuant::parse("q4").unwrap(), LmHeadQuant::Q4);
    assert_eq!(LmHeadQuant::parse("int4").unwrap(), LmHeadQuant::Q4);
    assert_eq!(LmHeadQuant::parse("q4_0").unwrap(), LmHeadQuant::Q4);
    assert_eq!(LmHeadQuant::Q4.as_str(), "q4");

    for cols in [17usize, 32, 64, 77, 128, 256] {
        let src: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.23).sin()) * 0.8).collect();
        let nb = bitllm_runtime::kv_cache::q8_n_blocks(cols);
        let rb = bitllm_runtime::embed_quant::q4_row_bytes(cols);
        let mut q = vec![0u8; rb];
        let mut sc = vec![0u16; nb];
        let mut back = vec![0.0f32; cols];
        bitllm_runtime::embed_quant::quantize_q4_row(&src, &mut q, &mut sc);
        bitllm_runtime::embed_quant::dequantize_q4_row(&q, &sc, &mut back);
        let max_err = src
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.12, "cols={cols} roundtrip max_err={max_err}");
    }
}

#[test]
fn q4_lm_head_simd_matches_scalar_and_fused_argmax() {
    use bitllm_runtime::embed_quant::{
        compressed_lm_head, with_scalar_embed, CompressedMatrix, EmbedDType,
    };
    use bitllm_runtime::lm_head::{compressed_lm_head_argmax, compressed_lm_head_argmax_batch};

    for (rows, cols) in [(32usize, 64usize), (48, 77), (64, 256)] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.0173).sin()) * 0.6)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|i| (i as f32 * 0.11).cos() * 0.1).collect();
        let cm = CompressedMatrix::from_f32(&w, rows, cols, EmbedDType::Q4).with_int8_acts(true);

        // m = 1 and m = 4 (exercises q4_dot_vnni_fast, q4_dot4_vnni, AVX2, NEON, scalar)
        for m in [1usize, 4usize] {
            let x: Vec<f32> = (0..m * cols)
                .map(|i| ((i as f32 * 0.0317).cos()) * 1.1)
                .collect();
            let mut out_simd = vec![0.0f32; m * rows];
            let mut out_scalar = vec![0.0f32; m * rows];
            compressed_lm_head(&x, m, cols, &cm, Some(&bias), &mut out_simd);
            with_scalar_embed(|| {
                compressed_lm_head(&x, m, cols, &cm, Some(&bias), &mut out_scalar);
            });
            let max_err = out_simd
                .iter()
                .zip(out_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "Q4 INT8 SIMD vs scalar mismatch for rows={rows} cols={cols} m={m}: {max_err}"
            );

            // Fused argmax parity
            if m == 1 {
                let expected = out_simd
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .unwrap()
                    .0 as u32;
                let got = compressed_lm_head_argmax(&x, &cm, Some(&bias), 0.0);
                assert_eq!(got, expected, "Q4 fused argmax mismatch");
            } else {
                let mut got = vec![0u32; m];
                compressed_lm_head_argmax_batch(&x, m, &cm, Some(&bias), 0.0, &mut got);
                for r in 0..m {
                    let row = &out_simd[r * rows..(r + 1) * rows];
                    let expected = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                        .unwrap()
                        .0 as u32;
                    assert_eq!(got[r], expected, "Q4 batch argmax mismatch row {r}");
                }
            }
        }

        // Also test FP32-activation Q4 path (int8_acts = false)
        let cm_f32 = CompressedMatrix::from_f32(&w, rows, cols, EmbedDType::Q4);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.041).sin()).collect();
        let mut out_simd = vec![0.0f32; rows];
        let mut out_scalar = vec![0.0f32; rows];
        compressed_lm_head(&x, 1, cols, &cm_f32, None, &mut out_simd);
        with_scalar_embed(|| {
            compressed_lm_head(&x, 1, cols, &cm_f32, None, &mut out_scalar);
        });
        let max_err = out_simd
            .iter()
            .zip(out_scalar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Q4 F32-act SIMD vs scalar mismatch for rows={rows} cols={cols}: {max_err}"
        );
    }
}
