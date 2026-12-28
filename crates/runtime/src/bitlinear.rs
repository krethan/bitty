use crate::layers::Linear;
use bitllm_quantization::QuantConfig;
use bitllm_quantization::QuantScheme;
use bitllm_quantization::QuantizedTensor;
use bitllm_quantization::{
    binary_quantize, binary_quantize_per_neuron, fused_binary_matmul, fused_q4_int8_matmul,
    fused_q4_int8_matmul_multi, fused_q4_matmul, fused_q4_matmul_multi, fused_ternary_int8_matmul,
    fused_ternary_int8_matmul_multi, fused_ternary_matmul, fused_ternary_matmul_multi,
    quantize_per_neuron_with_threshold_and_scale, quantize_q4_grouped_with_threshold,
    quantize_ternary_with_config, QuantizedTensor as QT,
};
use bitllm_tensor::{DType, Tensor};

/// One-bit (ternary -1/0/+1) Linear layer.
/// Weights are stored as packed ternary (2 bits/weight, sign + zero), with per-tensor scale.
/// With `QuantScheme::Binary`, weights are packed 1 bit/weight (sign only,
/// BitNet b1-style) and the forward pass uses the XNOR+popcount kernel.
pub struct BitLinear {
    pub weight_q: QuantizedTensor,
    pub scale: Tensor,
    pub bias: Option<Tensor>,
    /// When true (the default), activations are quantized to int8 (per-token
    /// absmax) before the fused matmul (`fused_ternary_int8_matmul`). Set to
    /// false to use the exact f32-activation path.
    pub a8: bool,
}

impl BitLinear {
    /// Quantize a full-precision weight tensor to packed ternary (or 1-bit
    /// binary when `config.scheme` is [`QuantScheme::Binary`]), honoring the
    /// config's `outlier_frac` (top-fraction of weights kept exact),
    /// `group_size` (per-group scale if > 0), `zero_threshold`, and
    /// `scale_mode` (absmax or BitNet mean-abs). Activations default to W1A8.
    pub fn quantize(weight: &Tensor, config: &QuantConfig) -> Self {
        let weight_q = match config.scheme {
            QuantScheme::Binary => binary_quantize(weight),
            QuantScheme::Q4 => {
                quantize_q4_grouped_with_threshold(weight, config.group_size, config.zero_threshold)
            }
            QuantScheme::Ternary => quantize_ternary_with_config(weight, config),
        };
        let n = weight_q.shape[0];
        let scale_vec = if weight_q.scales.len() == 1 {
            Tensor::from_slice(&vec![weight_q.scales[0]; n], &[n])
        } else {
            Tensor::from_slice(&weight_q.scales, &[weight_q.scales.len()])
        };
        Self {
            weight_q,
            scale: scale_vec,
            bias: None,
            a8: config.a8,
        }
    }

    /// Construct from pre-quantized weights.
    pub fn from_quantized(weight_q: QuantizedTensor, scale: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            weight_q,
            scale,
            bias,
            a8: true,
        }
    }

    /// Create a BitLinear from a standard Linear by quantizing its weights.
    pub fn from_linear(linear: &Linear) -> Self {
        Self::from_linear_with_config(linear, &QuantConfig::ternary())
    }

    /// Like [`from_linear`], honoring the config's outlier fraction and
    /// group size.
    pub fn from_linear_with_config(linear: &Linear, config: &QuantConfig) -> Self {
        let weight_q = match config.scheme {
            QuantScheme::Binary => binary_quantize(&linear.weight),
            QuantScheme::Q4 => quantize_q4_grouped_with_threshold(
                &linear.weight,
                config.group_size,
                config.zero_threshold,
            ),
            QuantScheme::Ternary => quantize_ternary_with_config(&linear.weight, config),
        };
        let n = weight_q.shape[0];
        let scale_vec = if weight_q.scales.len() == 1 {
            Tensor::from_slice(&vec![weight_q.scales[0]; n], &[n])
        } else {
            Tensor::from_slice(&weight_q.scales, &[weight_q.scales.len()])
        };
        Self {
            weight_q,
            scale: scale_vec,
            bias: linear.bias.clone(),
            a8: config.a8,
        }
    }

    /// Create a BitLinear from a `Linear` using **per-neuron** scales: each
    /// output row (neuron) scales its own ternary (or binary) weights. This is
    /// the right choice for wide readouts such as the `lm_head` (`[vocab, k]`),
    /// where a single global scale collapses the large per-logit magnitude
    /// variation. Adds negligible runtime cost: the ternary dot is accumulated
    /// un-scaled and each neuron is multiplied by its scale once at the end.
    pub fn from_linear_per_neuron(linear: &Linear, config: &QuantConfig) -> Self {
        let weight_q = match config.scheme {
            QuantScheme::Binary => binary_quantize_per_neuron(&linear.weight),
            // Q4 uses per-group scales (per-neuron not implemented for Q4);
            // fall back to grouped so kernels stay consistent.
            QuantScheme::Q4 => quantize_q4_grouped_with_threshold(
                &linear.weight,
                config.group_size,
                config.zero_threshold,
            ),
            QuantScheme::Ternary => quantize_per_neuron_with_threshold_and_scale(
                &linear.weight,
                config.outlier_frac,
                config.zero_threshold,
                config.scale_mode,
            ),
        };
        let scale_vec = Tensor::from_slice(&weight_q.scales, &[weight_q.scales.len()]);
        Self {
            weight_q,
            scale: scale_vec,
            bias: linear.bias.clone(),
            a8: config.a8,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let m = input.shape()[0];
        let k = input.shape()[1];
        let n = self.weight_q.shape[0];
        let mut result = Tensor::zeros(&[m, n], DType::F32);
        self.forward_into(input.as_f32_slice(), result.as_f32_slice_mut(), m, k);
        result
    }

    /// Forward pass writing directly into caller-provided `out` (`m * n` floats),
    /// avoiding intermediate `Tensor` allocations in the decode loop.
    pub fn forward_into(&self, input_slice: &[f32], out_slice: &mut [f32], m: usize, k: usize) {
        let n = self.weight_q.shape[0];
        assert_eq!(k, self.weight_q.shape[1]);
        debug_assert!(out_slice.len() >= m * n);

        match self.weight_q.config.scheme {
            QuantScheme::Binary => {
                fused_binary_matmul(
                    input_slice,
                    &self.weight_q,
                    &mut out_slice[..m * n],
                    m,
                    k,
                    n,
                );
            }
            QuantScheme::Q4 => {
                if bitllm_quantization::use_int8_activations_for(self.a8, m) {
                    fused_q4_int8_matmul(
                        input_slice,
                        &self.weight_q,
                        &mut out_slice[..m * n],
                        m,
                        k,
                        n,
                    );
                } else {
                    fused_q4_matmul(
                        input_slice,
                        &self.weight_q,
                        &mut out_slice[..m * n],
                        m,
                        k,
                        n,
                    );
                }
            }
            QuantScheme::Ternary => {
                if bitllm_quantization::use_int8_activations_for(self.a8, m) {
                    fused_ternary_int8_matmul(
                        input_slice,
                        &self.weight_q,
                        &mut out_slice[..m * n],
                        m,
                        k,
                        n,
                    );
                } else {
                    fused_ternary_matmul(
                        input_slice,
                        &self.weight_q,
                        &mut out_slice[..m * n],
                        m,
                        k,
                        n,
                    );
                }
            }
        }

        if let Some(ref bias) = self.bias {
            add_bias_slice(&mut out_slice[..m * n], bias.as_f32_slice(), m, n);
        }
    }

    /// Co-schedule multiple projections sharing the same input activations (`[m, k]`),
    /// quantizing activations to INT8 once and using a single parallel dispatch
    /// barrier across all output columns when all layers share scheme and `a8`.
    pub fn forward_multi_into(
        input_slice: &[f32],
        layers: &[&BitLinear],
        outs: &mut [&mut [f32]],
        m: usize,
        k: usize,
    ) {
        assert_eq!(layers.len(), outs.len());
        if layers.is_empty() {
            return;
        }
        if layers.len() == 1 {
            layers[0].forward_into(input_slice, outs[0], m, k);
            return;
        }
        let scheme = layers[0].weight_q.config.scheme;
        let a8 = layers[0].a8;
        let same = layers
            .iter()
            .all(|l| l.weight_q.config.scheme == scheme && l.a8 == a8 && l.weight_q.shape[1] == k);

        if !same || scheme == QuantScheme::Binary {
            for (layer, out) in layers.iter().zip(outs.iter_mut()) {
                layer.forward_into(input_slice, out, m, k);
            }
            return;
        }

        let mut projs: Vec<(&QT, &mut [f32])> = layers
            .iter()
            .zip(outs.iter_mut())
            .map(|(l, out)| {
                let n = l.weight_q.shape[0];
                (&l.weight_q, &mut out[..m * n])
            })
            .collect();

        match scheme {
            QuantScheme::Ternary => {
                if bitllm_quantization::use_int8_activations_for(a8, m) {
                    fused_ternary_int8_matmul_multi(input_slice, &mut projs, m, k);
                } else {
                    fused_ternary_matmul_multi(input_slice, &mut projs, m, k);
                }
            }
            QuantScheme::Q4 => {
                if bitllm_quantization::use_int8_activations_for(a8, m) {
                    fused_q4_int8_matmul_multi(input_slice, &mut projs, m, k);
                } else {
                    fused_q4_matmul_multi(input_slice, &mut projs, m, k);
                }
            }
            QuantScheme::Binary => unreachable!(),
        }

        drop(projs);
        for (layer, out) in layers.iter().zip(outs.iter_mut()) {
            if let Some(ref bias) = layer.bias {
                let n = layer.weight_q.shape[0];
                add_bias_slice(&mut out[..m * n], bias.as_f32_slice(), m, n);
            }
        }
    }

    /// Convenience wrapper around [`Self::forward_multi_into`] returning one `Tensor`
    /// per projection.
    pub fn forward_multi(input: &Tensor, layers: &[&BitLinear]) -> Vec<Tensor> {
        let m = input.shape()[0];
        let k = input.shape()[1];
        let mut results: Vec<Tensor> = layers
            .iter()
            .map(|l| Tensor::zeros(&[m, l.weight_q.shape[0]], DType::F32))
            .collect();
        let mut out_slices: Vec<&mut [f32]> =
            results.iter_mut().map(|t| t.as_f32_slice_mut()).collect();
        Self::forward_multi_into(input.as_f32_slice(), layers, &mut out_slices, m, k);
        results
    }
}

#[inline]
fn add_bias_slice(out: &mut [f32], bias: &[f32], m: usize, n: usize) {
    debug_assert_eq!(bias.len(), n);
    for row in 0..m {
        let base = row * n;
        for j in 0..n {
            out[base + j] += bias[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference dequantized ternary matmul for a single input row.
    fn ref_bitlinear(x: &[f32], wq: &QuantizedTensor) -> Vec<f32> {
        let n = wq.shape[0];
        let w_scale = wq.scales[0];
        let mut out = vec![0.0f32; n];
        for (j, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for (t, &xt) in x.iter().enumerate() {
                let q = t / 4;
                let pos = t % 4;
                let byte = wq.data[q * n + j];
                let sign = (byte >> (2 * pos)) & 1;
                let zero = (byte >> (2 * pos + 1)) & 1;
                let w = if zero == 1 {
                    0.0f64
                } else if sign == 1 {
                    w_scale as f64
                } else {
                    -w_scale as f64
                };
                sum += xt as f64 * w;
            }
            *o = sum as f32;
        }
        out
    }

    #[test]
    fn forward_scales_weights_exactly_once() {
        let w = Tensor::from_slice(&[2.0, -2.0, 1.0, -1.0, 3.0, -3.0], &[2, 3]);
        let lin = BitLinear::quantize(&w, &QuantConfig::ternary().without_a8());
        let x = Tensor::from_slice(&[1.0, -1.0, 0.5], &[1, 3]);
        let out = lin.forward(&x);

        let expected = ref_bitlinear(x.as_f32_slice(), &lin.weight_q);
        for (j, (&got, &exp)) in out.as_f32_slice().iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-3,
                "j={}: got {} expected {}",
                j,
                got,
                exp
            );
        }
    }

    #[test]
    fn forward_a8_matches_manual_int8() {
        let w = Tensor::from_slice(&[2.0, -2.0, 1.0, -1.0, 3.0, -3.0], &[2, 3]);
        let lin = BitLinear::quantize(&w, &QuantConfig::ternary());
        let x = Tensor::from_slice(&[1.0, -1.0, 0.5], &[1, 3]);
        let out = lin.forward(&x);

        // Manual int8: act_scale = 1.0/127, xq = [127, -127, 64] (rounded).
        // dot vs signs [-1,1,-1]? w row0 signs: [2->+, -2->-, 1->+] -> [+1,-1,+1]
        // dot = 127*+1 + (-127)*(-1) + 64*1 = 318; *w_scale(3) * act_scale(1/127).
        // = 318 * 3 / 127 = 7.5118...
        let got = out.as_f32_slice()[0];
        let expected = 318.0 * 3.0 / 127.0;
        assert!(
            (got - expected).abs() < 1e-3,
            "a8 j=0: got {} expected {}",
            got,
            expected
        );
    }

    #[test]
    fn forward_grouped_matches_reference() {
        // [2, 16] weight with two magnitude bands: cols 0..8 are ~10x larger
        // than cols 8..16. Grouped quantize with gs=8 should give two scales.
        let mut data = Vec::with_capacity(32);
        for _row in 0..2 {
            for col in 0..8 {
                data.push((col as f32 - 4.0) * 1.0);
            }
            for col in 0..8 {
                data.push((col as f32 - 4.0) * 0.1);
            }
        }
        let w = Tensor::from_slice(&data, &[2, 16]);
        let config = QuantConfig::ternary_grouped(8);
        let lin = BitLinear::quantize(&w, &config);
        // One scale per output row per group: 2 rows × 2 groups.
        assert_eq!(lin.weight_q.scales.len(), 4);

        let x = Tensor::from_slice(&[1.0f32; 16], &[1, 16]);

        // Manual grouped reference.
        let n = lin.weight_q.shape[0];
        let gs = 8;
        let num_groups = 16 / gs;
        let mut expected = [0.0f32; 2];
        for (j, exp) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for t in 0..16 {
                let q = t / 4;
                let pos = t % 4;
                let g = t / gs;
                let scale = lin.weight_q.scales[j * num_groups + g];
                let byte = lin.weight_q.data[q * n + j];
                let sign = (byte >> (2 * pos)) & 1;
                let zero = (byte >> (2 * pos + 1)) & 1;
                let w = if zero == 1 {
                    0.0f64
                } else if sign == 1 {
                    scale as f64
                } else {
                    -scale as f64
                };
                sum += 1.0f64 * w;
            }
            *exp = sum as f32;
        }

        // Both the exact f32 path and the W1A8 path must reproduce it. With
        // all-ones input the int8 quantization is lossless (127 * 1/127 = 1),
        // so the two paths agree exactly on this input.
        for a8 in [false, true] {
            let lin = BitLinear::quantize(&w, &config.clone().with_a8(a8));
            let out = lin.forward(&x);
            for (j, (&got, &exp)) in out.as_f32_slice().iter().zip(expected.iter()).enumerate() {
                let diff = (got - exp).abs();
                assert!(
                    diff < 1e-3,
                    "a8={}: j={}: got {} expected {}",
                    a8,
                    j,
                    got,
                    exp
                );
            }
        }
    }

    #[test]
    fn grouped_quantize_honors_zero_threshold() {
        // Grouped BitLinear used to drop `zero_threshold`, collapsing ternary
        // to ±scale. Threshold 0.5 must emit genuine zeros on the grouped path.
        let w = Tensor::from_slice(
            &[
                1.0f32, 0.1, -0.1, -1.0, 4.0, 0.2, -0.2, -4.0, // row 0, gs=4
            ],
            &[1, 8],
        );
        let cfg = QuantConfig::ternary_grouped(4)
            .with_zero_threshold(0.5)
            .without_a8();
        let lin = BitLinear::quantize(&w, &cfg);
        let recon = bitllm_quantization::ternary_dequantize(&lin.weight_q);
        assert_eq!(recon.get_flat_f32(1), 0.0);
        assert_eq!(recon.get_flat_f32(2), 0.0);
        assert_eq!(recon.get_flat_f32(5), 0.0);
        assert_eq!(recon.get_flat_f32(6), 0.0);
        assert!(recon.get_flat_f32(0) > 0.0);
        assert!(recon.get_flat_f32(3) < 0.0);
    }

    #[test]
    fn q4_zero_threshold_propagates_through_bitlinear_paths() {
        let data = [7.0f32, 1.49, 1.5, 0.0, -7.0, -1.49, -1.5, 0.0];
        let w = Tensor::from_slice(&data, &[2, 4]);
        let lin = crate::layers::Linear::from_f32(&data, &[2, 4]);
        let cfg = QuantConfig::q4_grouped_with_threshold(4, 1.5).without_a8();
        let paths = [
            BitLinear::quantize(&w, &cfg),
            BitLinear::from_linear_with_config(&lin, &cfg),
            BitLinear::from_linear_per_neuron(&lin, &cfg),
        ];

        for bl in paths {
            assert_eq!(bl.weight_q.config.zero_threshold, 1.5);
            let recon = bitllm_quantization::q4_dequantize(&bl.weight_q);
            assert_eq!(recon.get_flat_f32(1), 0.0);
            assert_eq!(recon.get_flat_f32(2), 2.0);
            assert_eq!(recon.get_flat_f32(5), 0.0);
            assert_eq!(recon.get_flat_f32(6), -2.0);

            let x = Tensor::from_slice(&[1.0f32, 1.0, 1.0, 1.0], &[1, 4]);
            let out = bl.forward(&x);
            assert!((out.as_f32_slice()[0] - 9.0).abs() < 1e-4);
            assert!((out.as_f32_slice()[1] + 9.0).abs() < 1e-4);
        }
    }

    #[test]
    fn bitnet_mean_abs_grouped_roundtrip_matches_forward() {
        let w = Tensor::from_slice(&[1.0f32, 0.1, -0.1, -1.0, 0.8, -0.05, 0.05, -0.8], &[2, 4]);
        let cfg = QuantConfig::ternary_bitnet_grouped(4).without_a8();
        let lin = BitLinear::quantize(&w, &cfg);
        assert_eq!(
            lin.weight_q.config.scale_mode,
            bitllm_quantization::ScaleMode::MeanAbs
        );
        let recon = bitllm_quantization::ternary_dequantize(&lin.weight_q);
        let zeros = (0..8).filter(|&i| recon.get_flat_f32(i) == 0.0).count();
        assert!(
            zeros >= 2,
            "BitNet threshold must produce zeros, got {zeros}"
        );

        let x = Tensor::from_slice(&[1.0f32, -1.0, 0.5, 0.25], &[1, 4]);
        let out = lin.forward(&x);
        // Reference: dequantized matmul.
        for j in 0..2 {
            let mut expected = 0.0f32;
            for t in 0..4 {
                expected += x.get_flat_f32(t) * recon.get_flat_f32(j * 4 + t);
            }
            let got = out.as_f32_slice()[j];
            assert!(
                (got - expected).abs() < 1e-4,
                "j={j}: got {got} expected {expected}"
            );
        }
    }

    #[test]
    fn default_path_is_a8() {
        // W1A8 is the default: a plain ternary config selects the int8 kernel.
        let w = Tensor::from_slice(&[2.0, -2.0, 1.0, -1.0, 3.0, -3.0], &[2, 3]);
        let lin = BitLinear::quantize(&w, &QuantConfig::ternary());
        assert!(lin.a8, "W1A8 should be the default quantized path");
        let lin2 = BitLinear::quantize(&w, &QuantConfig::ternary().without_a8());
        assert!(!lin2.a8);
    }

    #[test]
    fn forward_binary_matches_w1a1_reference() {
        // Binary scheme: 1 bit/weight, activations binarized to ±1 signs.
        // k=20 is not a multiple of 8 to exercise the partial tail byte.
        let k = 20;
        let n = 6;
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
            .collect();
        let input_data: Vec<f32> = (0..k)
            .map(|i| (i as f32 - k as f32 / 2.0) / k as f32 * 2.0)
            .collect();
        let w = Tensor::from_slice(&weight_data, &[n, k]);
        let x = Tensor::from_slice(&input_data, &[1, k]);

        // a8=true exercises the "scheme check before a8 check" dispatch.
        for a8 in [false, true] {
            let config = QuantConfig::binary().with_a8(a8);
            let lin = BitLinear::quantize(&w, &config);
            assert_eq!(lin.weight_q.data.len(), n * k.div_ceil(8));
            let out = lin.forward(&x);

            let scale = lin.weight_q.scales[0];
            let k_bytes = k.div_ceil(8);
            for j in 0..n {
                let mut expected = 0.0f32;
                for (t, &in_val) in input_data.iter().enumerate() {
                    let byte = lin.weight_q.data[j * k_bytes + t / 8];
                    let wv = if (byte >> (t % 8)) & 1 == 1 {
                        scale
                    } else {
                        -scale
                    };
                    let xv = if in_val > 0.0 { 1.0 } else { -1.0 };
                    expected += xv * wv;
                }
                let got = out.as_f32_slice()[j];
                assert!(
                    (got - expected).abs() < 1e-3 * expected.abs().max(1.0),
                    "a8={a8}: j={j}: got {got} expected {expected}"
                );
            }
        }
    }
}
