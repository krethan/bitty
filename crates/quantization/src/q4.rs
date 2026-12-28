use crate::scheme::{QuantConfig, QuantizedTensor};
use bitllm_tensor::Tensor;

/// 4-bit symmetric quantization with per-group scales.
///
/// Each weight is clipped to [-7, 7] (symmetric int4, 8 magnitude levels × 2
/// signs = 16 values). Weights with |w| < zero_threshold × scale are snapped
/// to zero, where `scale = absmax / 7` is the per-row, per-group int4 step.
/// Two weights are packed per byte: low nibble (bits 0-3) = weight[k],
/// high nibble (bits 4-7) = weight[k+1].
///
/// Nibble layout: bits 0-2 = magnitude (0..7), bit 3 = sign (0=+, 1=-).
/// A zero magnitude always decodes to 0 regardless of sign.
///
/// Weights in `quantize_q4_grouped` follow the chunk-major layout used by the
/// ternary quantizer: byte index is `(col/2) * num_neurons + neuron`, where col
/// is the column (reduction-dim) index and neuron is the output row.
pub fn quantize_q4_grouped(tensor: &Tensor, group_size: usize) -> QuantizedTensor {
    quantize_q4_grouped_with_threshold(tensor, group_size, 0.0)
}

/// Like [`quantize_q4_grouped`], snapping weights with
/// `|w| < zero_threshold * scale` to zero, where `scale = absmax / 7` is the
/// per-row, per-group int4 step. `zero_threshold` must be finite and >= 0.
pub fn quantize_q4_grouped_with_threshold(
    tensor: &Tensor,
    group_size: usize,
    zero_threshold: f32,
) -> QuantizedTensor {
    assert!(
        group_size > 0 && group_size.is_multiple_of(2),
        "q4 group_size must be > 0 and even (got {group_size})"
    );
    assert!(
        zero_threshold.is_finite() && zero_threshold >= 0.0,
        "q4 zero_threshold must be finite and >= 0 (got {zero_threshold})"
    );

    let src = tensor.to_f32();
    let n = src.num_elements();
    let k = if tensor.shape().len() >= 2 {
        tensor.shape()[1]
    } else {
        n
    };
    let num_groups = k.div_ceil(group_size);
    let num_neurons = if tensor.shape().len() >= 2 { n / k } else { 1 };
    let src_slice = src.as_f32_slice();

    // Compute per-output-row, per-group quantization steps. The step is
    // absmax / 7 so the largest weight in each row/group maps to the ±7 int4
    // level (16 levels total). Dividing by the absmax directly would normalize
    // everything into [-1, 1] and collapse the encoding to {-1, 0, +1}.
    //
    // Scales are indexed `row * num_groups + g`: every output neuron gets its
    // own scale per group. Sharing one scale across all output rows (the old
    // layout) is far too coarse — rows with smaller weights get crushed by the
    // global absmax.
    let mut scales = vec![0.0f32; num_neurons * num_groups];
    for row in 0..num_neurons {
        for g in 0..num_groups {
            let lo = g * group_size;
            let hi = (lo + group_size).min(k);
            let mut max_val = 0.0f32;
            for col in lo..hi {
                let v = src_slice[row * k + col].abs();
                if v > max_val {
                    max_val = v;
                }
            }
            scales[row * num_groups + g] = max_val / 7.0;
        }
    }

    // Pack 2 weights per byte (low nibble = first weight, high = second).
    // Chunk-major: byte_idx = (col/2) * num_neurons + neuron.
    let k_pairs = k.div_ceil(2);
    let data_len = num_neurons * k_pairs;
    let mut data = vec![0u8; data_len];

    for row in 0..num_neurons {
        for col in 0..k {
            let g = col / group_size;
            let scale = scales[row * num_groups + g];
            let inv_scale = if scale == 0.0 { 1.0 } else { 1.0 / scale };
            let v = src_slice[row * k + col];
            let normalized = v * inv_scale;
            let nibble = if zero_threshold > 0.0 && normalized.abs() < zero_threshold {
                0
            } else {
                q4_encode(normalized)
            };

            let byte_idx = (col / 2) * num_neurons + row;
            if col % 2 == 0 {
                data[byte_idx] = nibble;
            } else {
                data[byte_idx] |= nibble << 4;
            }
        }
    }

    let config = QuantConfig::q4_grouped_with_threshold(group_size, zero_threshold);
    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales,
        config,
        outliers: None,
        lut_packed: None,
    }
}

/// Encode a normalized weight value to a 4-bit nibble.
///
/// Nibble layout: bits 0-2 = magnitude (0..7), bit 3 = sign (0=+, 1=-).
/// Zero magnitude always decodes to 0 regardless of sign.
#[inline]
pub fn q4_encode(w: f32) -> u8 {
    let rounded = w.round().clamp(-7.0, 7.0) as i32;
    if rounded == 0 {
        0
    } else if rounded > 0 {
        rounded as u8
    } else {
        // Negative: magnitude in bits 0-2, sign bit set
        ((-rounded) as u8) | 0x08
    }
}

/// Decode a 4-bit nibble to the quantized integer level (before scaling).
#[inline]
pub fn q4_decode_nibble(nibble: u8) -> i32 {
    let mag = (nibble & 0x07) as i32;
    if mag == 0 || nibble & 0x08 == 0 {
        mag
    } else {
        -mag
    }
}

/// Look up the quantization step for output row `row`, group `g`.
///
/// Current tensors store one scale per output row per group
/// (`len == num_neurons * num_groups`). Tensors produced by the older layout
/// stored a single scale per group (`len == num_groups`); support both so any
/// pre-existing packed weights still dequantize correctly.
#[inline]
pub(crate) fn q4_scale(scales: &[f32], num_groups: usize, row: usize, g: usize) -> f32 {
    if scales.len() == num_groups {
        scales[g]
    } else {
        scales[row * num_groups + g]
    }
}

/// Dequantize a 4-bit packed QuantizedTensor back to f32.
pub fn q4_dequantize(qtensor: &QuantizedTensor) -> Tensor {
    let n = qtensor.num_elements();
    let k = if qtensor.shape.len() >= 2 {
        qtensor.shape[1]
    } else {
        n
    };
    let num_neurons = if qtensor.shape.len() >= 2 { n / k } else { 1 };

    let mut result = Tensor::new(&qtensor.shape, bitllm_tensor::DType::F32);
    let out_slice = result.as_f32_slice_mut();

    let group_size = qtensor.config.group_size;
    let num_groups = k.div_ceil(group_size);

    for row in 0..num_neurons {
        for col in 0..k {
            let g = col / group_size;
            let scale = q4_scale(&qtensor.scales, num_groups, row, g);
            let byte_idx = (col / 2) * num_neurons + row;
            let byte = qtensor.data[byte_idx];
            let nibble = if col % 2 == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let level = q4_decode_nibble(nibble) as f32;
            out_slice[row * k + col] = level * scale;
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_roundtrip() {
        // Single group (scale ~7). All values are >= 3 levels (7*3/8) so
        // nothing collapses to 0; verify sign and distinct levels.
        let data = vec![7.0f32, -7.0, 6.0, -6.0, 5.0, -5.0, 4.0, -4.0];
        let t = Tensor::from_slice(&data, &[8]);
        let qt = quantize_q4_grouped(&t, 8);
        let reconstructed = q4_dequantize(&qt);

        for (i, &orig) in data.iter().enumerate() {
            let recon = reconstructed.get_flat_f32(i);
            if orig == 0.0 {
                assert!(recon.abs() < 1e-6, "index {i}: expected ~0, got {recon}");
            } else if orig > 0.0 {
                assert!(recon > 0.0, "index {i}: expected positive, got {recon}");
            } else {
                assert!(recon < 0.0, "index {i}: expected negative, got {recon}");
            }
        }
    }

    #[test]
    fn test_q4_encode_decode_roundtrip() {
        for v in -7i32..=7 {
            let encoded = q4_encode(v as f32);
            let decoded = q4_decode_nibble(encoded);
            assert_eq!(decoded, v, "encode/decode mismatch for {v}");
        }
    }

    #[test]
    fn test_q4_uses_full_int4_range() {
        // Absmax maps to the ±7 level, so the per-group scale must be
        // absmax / 7 (the quantization step), not absmax itself. With the
        // wrong scale every value normalizes into [-1, 1] and only three
        // levels {-1, 0, +1} survive.
        let step = 0.125f32;
        let levels = [
            -7.0f32, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
            7.0,
        ];
        let data: Vec<f32> = levels.iter().map(|l| l * step).collect();
        let t = Tensor::from_slice(&data, &[16]);
        let qt = quantize_q4_grouped(&t, 16);

        assert!(
            (qt.scales[0] - step).abs() < 1e-6,
            "scale {} should equal absmax/7 = {}",
            qt.scales[0],
            step
        );

        let reconstructed = q4_dequantize(&qt);
        let mut distinct = std::collections::BTreeSet::new();
        for (i, &orig) in data.iter().enumerate() {
            let recon = reconstructed.get_flat_f32(i);
            assert!(
                (orig - recon).abs() <= step * 0.5 + 1e-6,
                "index {i}: orig {orig} reconstructed {recon}"
            );
            distinct.insert((recon / step).round() as i32);
        }
        assert!(
            distinct.len() >= 15,
            "expected the full int4 range, got {} distinct levels",
            distinct.len()
        );
    }

    #[test]
    fn test_q4_compression() {
        let data: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 512.0).collect();
        let t = Tensor::from_slice(&data, &[1024]);
        let qt = quantize_q4_grouped(&t, 64);
        // 4-bit = 8x compression; scales add overhead, so expect > 5x.
        assert!(
            qt.compression_ratio() > 5.0,
            "q4 should compress > 5x, got {}",
            qt.compression_ratio()
        );
    }

    #[test]
    fn test_q4_grouped_2d_roundtrip() {
        // [2, 8] tensor with 2 groups of 4 columns each.
        let mut data = Vec::with_capacity(16);
        for row in 0..2 {
            for col in 0..4 {
                data.push((col as f32 - 1.5) * 2.0 + row as f32 * 0.5);
            }
            for col in 0..4 {
                data.push((col as f32 - 1.5) * 0.2);
            }
        }
        let t = Tensor::from_slice(&data, &[2, 8]);
        let qt = quantize_q4_grouped(&t, 4);
        // One scale per output row per group: 2 rows x 2 groups.
        assert_eq!(qt.scales.len(), 4);
        // Within each row, group 0 (magnitude ~3) dominates group 1 (~0.3).
        assert!(
            qt.scales[0] > 5.0 * qt.scales[1],
            "row 0 group 0 scale ({}) should dominate group 1 ({})",
            qt.scales[0],
            qt.scales[1]
        );
        assert!(
            qt.scales[2] > 5.0 * qt.scales[3],
            "row 1 group 0 scale ({}) should dominate group 1 ({})",
            qt.scales[2],
            qt.scales[3]
        );
        // Rows get independent scales: row 1's group 0 is larger.
        assert!(
            qt.scales[2] > qt.scales[0],
            "row 1 scale ({}) should exceed row 0 scale ({})",
            qt.scales[2],
            qt.scales[0]
        );
    }

    #[test]
    fn test_q4_zero_threshold_snaps_small_weights_and_keeps_scale() {
        let data = [7.0f32, 1.49, 1.5, 0.0, -7.0, -1.49, -1.5, 0.0];
        let t = Tensor::from_slice(&data, &[8]);
        let plain = quantize_q4_grouped(&t, 8);
        let thresh = quantize_q4_grouped_with_threshold(&t, 8, 1.5);

        assert_ne!(plain.data.as_slice(), thresh.data.as_slice());
        assert_eq!(plain.scales, thresh.scales);
        assert_eq!(thresh.config.zero_threshold, 1.5);

        let recon = q4_dequantize(&thresh);
        assert_eq!(recon.get_flat_f32(0), 7.0);
        assert_eq!(recon.get_flat_f32(1), 0.0);
        assert_eq!(recon.get_flat_f32(2), 2.0);
        assert_eq!(recon.get_flat_f32(3), 0.0);
        assert_eq!(recon.get_flat_f32(4), -7.0);
        assert_eq!(recon.get_flat_f32(5), 0.0);
        assert_eq!(recon.get_flat_f32(6), -2.0);
        assert_eq!(recon.get_flat_f32(7), 0.0);

        let recon_plain = q4_dequantize(&plain);
        assert_eq!(recon_plain.get_flat_f32(1), 1.0);
        assert_eq!(recon_plain.get_flat_f32(5), -1.0);
    }

    #[test]
    fn test_q4_zero_threshold_boundary_is_strict() {
        let data = [7.0f32, 0.5, 0.499999, 0.0];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = quantize_q4_grouped_with_threshold(&t, 4, 0.5);
        let recon = q4_dequantize(&qt);
        assert_eq!(qt.scales[0], 1.0);
        assert_eq!(recon.get_flat_f32(0), 7.0);
        assert_eq!(recon.get_flat_f32(1), 1.0);
        assert_eq!(recon.get_flat_f32(2), 0.0);
        assert_eq!(recon.get_flat_f32(3), 0.0);
    }

    #[test]
    fn test_q4_zero_threshold_is_relative_to_each_group_scale() {
        let data = [
            7.0f32, 1.49, 1.5, 0.0, // row 0 group 0: scale = 1.0
            0.07, 0.0149, 0.015, 0.0, // row 0 group 1: scale = 0.01
            -7.0, -1.49, -1.5, 0.0, // row 1 group 0
            -0.07, -0.0149, -0.015, 0.0, // row 1 group 1
        ];
        let t = Tensor::from_slice(&data, &[2, 8]);
        let qt = quantize_q4_grouped_with_threshold(&t, 4, 1.5);
        let recon = q4_dequantize(&qt);

        assert!((qt.scales[0] - 1.0).abs() < 1e-6);
        assert!((qt.scales[1] - 0.01).abs() < 1e-6);
        assert_eq!(recon.get_flat_f32(1), 0.0);
        assert_eq!(recon.get_flat_f32(2), 2.0);
        assert_eq!(recon.get_flat_f32(5), 0.0);
        assert!((recon.get_flat_f32(6) - 0.02).abs() < 1e-6);
        assert_eq!(recon.get_flat_f32(9), 0.0);
        assert_eq!(recon.get_flat_f32(10), -2.0);
        assert_eq!(recon.get_flat_f32(13), 0.0);
        assert!((recon.get_flat_f32(14) + 0.02).abs() < 1e-6);
    }

    #[test]
    fn test_q4_zero_threshold_zero_matches_legacy() {
        let data: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.37).collect();
        let t = Tensor::from_slice(&data, &[2, 8]);
        let legacy = quantize_q4_grouped(&t, 4);
        let explicit = quantize_q4_grouped_with_threshold(&t, 4, 0.0);
        assert_eq!(legacy.data.as_slice(), explicit.data.as_slice());
        assert_eq!(legacy.scales, explicit.scales);
        assert_eq!(legacy.config.zero_threshold, 0.0);
    }

    #[test]
    fn test_q4_zero_threshold_rejects_invalid_values() {
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4]);
        for invalid in [-0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                quantize_q4_grouped_with_threshold(&t, 4, invalid)
            }));
            assert!(
                result.is_err(),
                "expected panic for invalid zero_threshold {invalid}"
            );
            let cfg_result =
                std::panic::catch_unwind(|| QuantConfig::q4_grouped_with_threshold(4, invalid));
            assert!(
                cfg_result.is_err(),
                "expected config panic for invalid zero_threshold {invalid}"
            );
        }
    }
}
