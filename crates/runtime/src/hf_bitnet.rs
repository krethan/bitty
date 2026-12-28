//! HuggingFace BitNet b1.58 packed `U8` ternary weights.
//!
//! Verified against `microsoft/BitNet-b1.58-2B-4T` (`model_type: "bitnet"`,
//! `BitNetForCausalLM`) and `transformers.integrations.bitnet`:
//!
//! - Linear weights are stored as `U8` with shape `[out_features / 4, in_features]`.
//! - Each byte packs four ternary codes along the **output** axis:
//!   bits `2*i .. 2*i+1` hold output row `packed_row + i * packed_rows`.
//! - Codes are `{0, 1, 2}` mapping to `{-1, 0, +1}` (`code - 1`). Code `3` is unused.
//! - Companion `weight_scale` is a BF16/`F32` tensor of shape `[1]`.
//!   `transformers` `AutoBitLinear` reconstructs `W = ternary * weight_scale`.
//! - Embeddings, RMSNorms, `attn_sub_norm`, and `ffn_sub_norm` stay BF16.
//!
//! Bitty's native packed layout is different: 2-bit fields `00 → −1`, `01 → +1`,
//! `1x → 0`, chunk-major `data[q * n + j]` over groups of four **input** columns.
//! Loading remaps codes into that layout and keeps the checkpoint scale exactly,
//! so there is no FP32 dequant/requant step.

use bitllm_quantization::{QuantConfig, QuantScheme, QuantizedTensor, ScaleMode};
use bitllm_tensor::Tensor;

/// Values packed into one HuggingFace BitNet `U8` weight byte.
pub const HF_BITNET_VALUES_PER_BYTE: usize = 4;

/// Decode one HuggingFace BitNet packed byte into four ternary values in
/// `{-1, 0, +1}`. Index `i` is output-row slot `i` (bits `2*i`).
pub fn hf_unpack_byte(byte: u8) -> [i8; 4] {
    let mut out = [0i8; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let code = (byte >> (2 * i)) & 0b11;
        *slot = match code {
            0 => -1,
            1 => 0,
            2 => 1,
            _ => 0,
        };
    }
    out
}

/// Pack four ternary values `{-1, 0, +1}` into the HuggingFace BitNet byte
/// layout (`{-1,0,+1} → {0,1,2}`, low bits = first slot).
pub fn hf_pack_byte(values: [i8; 4]) -> u8 {
    let mut byte = 0u8;
    for (i, &v) in values.iter().enumerate() {
        let code = match v {
            -1 => 0u8,
            0 => 1u8,
            1 => 2u8,
            _ => 1u8,
        };
        byte |= code << (2 * i);
    }
    byte
}

/// Unpack a HuggingFace BitNet `U8` matrix `[out/4, in]` into row-major
/// ternary values `[out, in]` in `{-1, 0, +1}`.
pub fn hf_unpack_ternary(
    packed: &[u8],
    packed_rows: usize,
    cols: usize,
) -> Result<Vec<i8>, String> {
    let expected = packed_rows
        .checked_mul(cols)
        .ok_or_else(|| "packed BitNet shape overflow".to_string())?;
    if packed.len() < expected {
        return Err(format!(
            "packed BitNet tensor truncated: got {} bytes, need {expected}",
            packed.len()
        ));
    }
    let out_features = packed_rows * HF_BITNET_VALUES_PER_BYTE;
    let mut ternary = vec![0i8; out_features * cols];
    for r in 0..packed_rows {
        for c in 0..cols {
            let vals = hf_unpack_byte(packed[r * cols + c]);
            for (i, &v) in vals.iter().enumerate() {
                let out_row = r + i * packed_rows;
                ternary[out_row * cols + c] = v;
            }
        }
    }
    Ok(ternary)
}

/// Pack row-major ternary `[out, in]` into HuggingFace BitNet `U8` layout.
pub fn hf_pack_ternary(
    ternary: &[i8],
    out_features: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    if !out_features.is_multiple_of(HF_BITNET_VALUES_PER_BYTE) {
        return Err(format!(
            "BitNet out_features {out_features} is not divisible by {HF_BITNET_VALUES_PER_BYTE}"
        ));
    }
    if ternary.len() != out_features * cols {
        return Err(format!(
            "ternary length {} != out*in {}",
            ternary.len(),
            out_features * cols
        ));
    }
    let packed_rows = out_features / HF_BITNET_VALUES_PER_BYTE;
    let mut packed = vec![0u8; packed_rows * cols];
    for r in 0..packed_rows {
        for c in 0..cols {
            let mut vals = [0i8; 4];
            for (i, slot) in vals.iter_mut().enumerate() {
                let out_row = r + i * packed_rows;
                *slot = ternary[out_row * cols + c];
            }
            packed[r * cols + c] = hf_pack_byte(vals);
        }
    }
    Ok(packed)
}

/// Encode row-major ternary `{-1,0,+1}` into bitty's native packed layout.
///
/// 2-bit field: bit0 = sign (1 = +1), bit1 = zero. Chunk-major:
/// packed byte `q` of output row `j` lives at `data[q * n + j]`.
pub fn pack_native_ternary(ternary: &[i8], n: usize, k: usize) -> Vec<u8> {
    let k_quads = k.div_ceil(4);
    let mut data = vec![0u8; n * k_quads];
    for j in 0..n {
        for t in 0..k {
            let q = t / 4;
            let pos = t % 4;
            let byte_idx = q * n + j;
            match ternary[j * k + t] {
                0 => data[byte_idx] |= 1 << (2 * pos + 1),
                1 => data[byte_idx] |= 1 << (2 * pos),
                _ => {}
            }
        }
    }
    data
}

/// Decode bitty native packed ternary back to row-major `{-1,0,+1}`.
pub fn unpack_native_ternary(data: &[u8], n: usize, k: usize) -> Vec<i8> {
    let mut ternary = vec![0i8; n * k];
    for j in 0..n {
        for t in 0..k {
            let q = t / 4;
            let pos = t % 4;
            let byte = data[q * n + j];
            let sign_bit = (byte >> (2 * pos)) & 1;
            let zero_bit = (byte >> (2 * pos + 1)) & 1;
            ternary[j * k + t] = if zero_bit == 1 {
                0
            } else if sign_bit == 1 {
                1
            } else {
                -1
            };
        }
    }
    ternary
}

/// Native BitNet ternary config: exact checkpoint scale, W1A8 activations.
pub fn native_bitnet_quant_config(group_size: usize) -> QuantConfig {
    QuantConfig {
        scheme: QuantScheme::Ternary,
        outlier_frac: 0.0,
        group_size,
        a8: true,
        zero_threshold: 0.5,
        scale_mode: ScaleMode::MeanAbs,
    }
}

/// Convert a HuggingFace packed BitNet weight plus its scalar `weight_scale`
/// into a bitty [`QuantizedTensor`] with **no** FP32 requantization.
pub fn hf_packed_to_quantized(
    packed: &[u8],
    packed_shape: &[usize],
    scale: f32,
) -> Result<QuantizedTensor, String> {
    if packed_shape.len() != 2 {
        return Err(format!(
            "packed BitNet weight must be 2-D, got shape {packed_shape:?}"
        ));
    }
    let packed_rows = packed_shape[0];
    let k = packed_shape[1];
    let n = packed_rows * HF_BITNET_VALUES_PER_BYTE;
    let data = hf_packed_to_native(packed, packed_rows, k)?;
    Ok(QuantizedTensor {
        data: data.into(),
        shape: vec![n, k],
        scales: vec![scale],
        config: native_bitnet_quant_config(0),
        outliers: None,
        lut_packed: None,
    })
}

/// Remap HuggingFace `[out/4, in]` packed bytes directly into bitty's
/// chunk-major native layout without materializing an `i8` unpack buffer.
pub fn hf_packed_to_native(
    packed: &[u8],
    packed_rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let expected = packed_rows
        .checked_mul(cols)
        .ok_or_else(|| "packed BitNet shape overflow".to_string())?;
    if packed.len() < expected {
        return Err(format!(
            "packed BitNet tensor truncated: got {} bytes, need {expected}",
            packed.len()
        ));
    }
    let n = packed_rows * HF_BITNET_VALUES_PER_BYTE;
    let k_quads = cols.div_ceil(4);
    let mut data = vec![0u8; n * k_quads];
    for r in 0..packed_rows {
        for c in 0..cols {
            let vals = hf_unpack_byte(packed[r * cols + c]);
            let q = c / 4;
            let pos = c % 4;
            for (i, &v) in vals.iter().enumerate() {
                let j = r + i * packed_rows;
                let byte_idx = q * n + j;
                match v {
                    0 => data[byte_idx] |= 1 << (2 * pos + 1),
                    1 => data[byte_idx] |= 1 << (2 * pos),
                    _ => {}
                }
            }
        }
    }
    Ok(data)
}

/// Reconstruct an FP32 weight matrix from HuggingFace packed ternary + scale.
/// Used by inspect / parity checks.
pub fn hf_packed_to_f32(
    packed: &[u8],
    packed_shape: &[usize],
    scale: f32,
) -> Result<Tensor, String> {
    let qt = hf_packed_to_quantized(packed, packed_shape, scale)?;
    Ok(bitllm_quantization::ternary_dequantize(&qt))
}

/// True when `dtype` is a HuggingFace BitNet packed weight dtype.
pub fn is_hf_packed_dtype(dtype: &str) -> bool {
    matches!(dtype, "U8" | "u8" | "uint8" | "Uint8")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_byte_roundtrip_matches_transformers_example() {
        // transformers unpack_weights docstring:
        // packed = [[0b10100001, 0b00011000], [0b10010000, 0b00001010]]
        // first column of first byte 0b10100001:
        //   bits 01 → 0, 00 → -1, 10 → 1, 10 → 1  (after code-1)
        let vals = hf_unpack_byte(0b1010_0001);
        assert_eq!(vals, [0, -1, 1, 1]);
        assert_eq!(hf_pack_byte(vals), 0b1010_0001);
        // 0b00_01_10_00 = 0x18: codes 0,2,1,0 → -1, +1, 0, -1
        assert_eq!(hf_unpack_byte(0b0001_1000), [-1, 1, 0, -1]);
    }

    #[test]
    fn hf_pack_unpack_matrix_roundtrip() {
        // out=8, in=3 → packed [2, 3]
        let ternary: Vec<i8> = vec![
            -1, 0, 1, // row 0
            0, 1, -1, // row 1
            1, -1, 0, // row 2
            0, 0, 1, // row 3
            1, 1, -1, // row 4
            -1, 0, 0, // row 5
            0, -1, 1, // row 6
            1, 0, -1, // row 7
        ];
        let packed = hf_pack_ternary(&ternary, 8, 3).unwrap();
        assert_eq!(packed.len(), 2 * 3);
        let unpacked = hf_unpack_ternary(&packed, 2, 3).unwrap();
        assert_eq!(unpacked, ternary);
    }

    #[test]
    fn hf_to_native_preserves_ternary_and_scale() {
        let ternary: Vec<i8> = (0..8 * 8)
            .map(|i| match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let packed = hf_pack_ternary(&ternary, 8, 8).unwrap();
        let scale = 1.21875f32;
        let qt = hf_packed_to_quantized(&packed, &[2, 8], scale).unwrap();
        assert_eq!(qt.shape, vec![8, 8]);
        assert_eq!(qt.scales, vec![scale]);
        let native = unpack_native_ternary(&qt.data, 8, 8);
        assert_eq!(native, ternary);
        let dequant = bitllm_quantization::ternary_dequantize(&qt);
        for (i, &t) in ternary.iter().enumerate() {
            let expect = t as f32 * scale;
            assert!(
                (dequant.get_flat_f32(i) - expect).abs() < 1e-6,
                "idx {i}: got {} expect {expect}",
                dequant.get_flat_f32(i)
            );
        }
    }

    #[test]
    fn real_checkpoint_q_proj_sample_unpacks_without_code_3() {
        // First packed bytes of microsoft/BitNet-b1.58-2B-4T layer-0 q_proj,
        // fetched from the SafeTensors payload. Histogram over 4096 bytes
        // contained codes {0,1,2} only.
        let sample = [0x55u8, 0x41, 0x55, 0x50, 0x55, 0x54, 0x55, 0x45];
        for &b in &sample {
            for i in 0..4 {
                let code = (b >> (2 * i)) & 3;
                assert!(code <= 2, "unexpected code {code} in {b:#04x}");
            }
        }
        assert_eq!(hf_unpack_byte(0x55), [0, 0, 0, 0]);
        assert_eq!(hf_unpack_byte(0x41), [0, -1, -1, 0]);
    }
}
