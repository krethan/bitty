use crate::scheme::{QuantConfig, QuantizedTensor};
use bitllm_tensor::Tensor;

/// 4-bit symmetric quantization with per-group scales.
///
/// Each weight is clipped to [-7, 7] (symmetric int4, 8 magnitude levels × 2
/// signs = 16 values). Weights with |w| < zero_threshold × scale are snapped
/// to zero. Two weights are packed per byte: low nibble (bits 0-3) = weight[k],
/// high nibble (bits 4-7) = weight[k+1].
///
/// Nibble layout: bits 0-2 = magnitude (0..7), bit 3 = sign (0=+, 1=-).
/// A zero magnitude always decodes to 0 regardless of sign.
///
/// Weights in `quantize_q4_grouped` follow the chunk-major layout used by the
/// ternary quantizer: byte index is `(col/2) * num_neurons + neuron`, where col
/// is the column (reduction-dim) index and neuron is the output row.
pub fn quantize_q4_grouped(tensor: &Tensor, group_size: usize) -> QuantizedTensor {
    assert!(
        group_size > 0 && group_size.is_multiple_of(2),
        "q4 group_size must be > 0 and even (got {group_size})"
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
            let nibble = q4_encode(v * inv_scale);

            let byte_idx = (col / 2) * num_neurons + row;
            if col % 2 == 0 {
                data[byte_idx] = nibble;
            } else {
                data[byte_idx] |= nibble << 4;
            }
        }
    }

    let config = QuantConfig::q4_grouped(group_size);
    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales,
        config,
        outliers: None,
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
}
