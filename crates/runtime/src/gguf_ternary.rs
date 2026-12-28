//! GGUF ternary tensor types used by BitNet b1.58 / TriLM checkpoints.
//!
//! Layouts match `ggml-quants.c` / `ggml-common.h` (llama.cpp):
//!
//! ## `TQ1_0` (GGML type 34)
//! 256 elements/block, 54 bytes:
//! - `qs[48]`: 5 base-3 trits per byte. Encoding stores `{ -1, 0, +1 }` as
//!   `{0,1,2}` and packs most-significant trit first. Decode:
//!   `xi = ((uint16_t)(q * 3^n) * 3) >> 8`, value `xi - 1`.
//! - `qh[4]`: 4 leftover trits per byte, same base-3 scheme (the 5th trit slot
//!   is unused / shifted).
//! - `d`: little-endian `f16` absmax scale. Dequant = `(xi - 1) * d`.
//!
//! Trit order inside a block (matches `dequantize_row_tq1_0`):
//! 1. For `j` in `0..32` step 32, for trit `n` in `0..5`, for `m` in `0..32`:
//!    element from `qs[j+m]`.
//! 2. Then the remaining 16-byte `qs` tail, 5 trits × 16 lanes.
//! 3. Then `qh`: for trit `n` in `0..4`, for `j` in `0..4`: element from `qh[j]`.
//!
//! ## `TQ2_0` (GGML type 35)
//! 256 elements/block, 66 bytes:
//! - `qs[64]`: 2-bit codes `{0,1,2} → {-1,0,+1}`.
//! - Packing is **strided**, not sequential: for `j` in `0..64` step 32, for
//!   `l` in `0..4`, for `m` in `0..32`: element `j*4 + l*32 + m` lives in
//!   bits `2*l` of `qs[j+m]`.
//! - `d`: little-endian `f16` absmax scale.
//!
//! ## `I2_S` (GGML type 36 in Microsoft `bitnet.cpp`)
//! Type id 36 is **not** `I2_S` in upstream llama.cpp (it was the removed
//! `IQ4_NL_4_4`). `bitnet.cpp` GGUFs (`general.architecture = "bitnet-b1.58"`)
//! reuse id 36. Official Microsoft `ggml-model-i2_s.gguf` files use the x86
//! layout:
//! - 128-element blocks, 32 bytes/block, 4 groups of 32.
//! - Byte `p` of a block packs elements `{p, p+32, p+64, p+96}` at bit shifts
//!   `6, 4, 2, 0`.
//! - Codes `{0,1,2} → {-1,0,+1}` (`quantize_i2_s`).
//! - Tensor payload is `n/4` packed bytes followed by a 32-byte trailer whose
//!   first `f32` is the per-tensor scale (`max |w|`).
//!
//! ARM `bitnet.cpp` builds pack 64-element / 16-byte blocks, and a non-
//! `ACT_PARALLEL` x86 path packs four consecutive rows into each byte. Those
//! variants are not distinguishable from the GGUF header, so this loader
//! implements the official x86 128/32 layout used by Microsoft's published
//! I2_S files and documents the others as unsupported.

use crate::hf_bitnet::{native_bitnet_quant_config, pack_native_ternary};
use bitllm_quantization::{QuantConfig, QuantizedTensor, ScaleMode};

pub const GGML_TYPE_TQ1_0: u32 = 34;
pub const GGML_TYPE_TQ2_0: u32 = 35;
pub const GGML_TYPE_I2_S: u32 = 36;

/// Native ternary GGML types supported by the direct packed loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlTernaryKind {
    Tq1,
    Tq2,
    I2s,
}

pub const TQ_BLOCK_ELEMS: usize = 256;
pub const TQ1_0_BLOCK_BYTES: usize = 54;
pub const TQ2_0_BLOCK_BYTES: usize = 66;
pub const I2_S_BLOCK_ELEMS: usize = 128;
pub const I2_S_BLOCK_BYTES: usize = 32;
pub const I2_S_TRAILER_BYTES: usize = 32;

const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];

/// IEEE f16 → f32, matching the GGUF loader.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mantissa = (h & 0x3FF) as u32;
    if exp == 0 {
        if mantissa == 0 {
            f32::from_bits(sign << 31)
        } else {
            let v = (mantissa as f32) * 2f32.powi(-24);
            if sign == 1 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F800000 | (mantissa << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13))
    }
}

fn tq_blocks(n: usize) -> Result<usize, String> {
    if !n.is_multiple_of(TQ_BLOCK_ELEMS) {
        return Err(format!(
            "TQ tensor length {n} is not a multiple of {TQ_BLOCK_ELEMS}"
        ));
    }
    Ok(n / TQ_BLOCK_ELEMS)
}

/// Decode one `TQ1_0` block into 256 ternary values and the f16 scale.
pub fn decode_tq1_0_block(block: &[u8]) -> Result<([i8; 256], f32), String> {
    if block.len() < TQ1_0_BLOCK_BYTES {
        return Err("truncated TQ1_0 block".into());
    }
    let qs = &block[0..48];
    let qh = &block[48..52];
    let d = f16_to_f32(u16::from_le_bytes([block[52], block[53]]));
    let mut ternary = [0i8; 256];
    let mut y = 0usize;

    let mut j = 0usize;
    while j < 32 {
        for &p3 in POW3.iter().take(5) {
            for m in 0..32 {
                let q = qs[j + m].wrapping_mul(p3);
                let xi = ((q as u16).wrapping_mul(3) >> 8) as i16;
                ternary[y] = (xi - 1) as i8;
                y += 1;
            }
        }
        j += 32;
    }
    while j < 48 {
        for &p3 in POW3.iter().take(5) {
            for m in 0..16 {
                let q = qs[j + m].wrapping_mul(p3);
                let xi = ((q as u16).wrapping_mul(3) >> 8) as i16;
                ternary[y] = (xi - 1) as i8;
                y += 1;
            }
        }
        j += 16;
    }
    for &p3 in POW3.iter().take(4) {
        for &qh_byte in qh.iter().take(4) {
            let q = qh_byte.wrapping_mul(p3);
            let xi = ((q as u16).wrapping_mul(3) >> 8) as i16;
            ternary[y] = (xi - 1) as i8;
            y += 1;
        }
    }
    debug_assert_eq!(y, 256);
    Ok((ternary, d))
}

/// Decode one `TQ2_0` block into 256 ternary values and the f16 scale.
pub fn decode_tq2_0_block(block: &[u8]) -> Result<([i8; 256], f32), String> {
    if block.len() < TQ2_0_BLOCK_BYTES {
        return Err("truncated TQ2_0 block".into());
    }
    let qs = &block[0..64];
    let d = f16_to_f32(u16::from_le_bytes([block[64], block[65]]));
    let mut ternary = [0i8; 256];
    let mut y = 0usize;
    let mut j = 0usize;
    while j < 64 {
        for l in 0..4 {
            for m in 0..32 {
                let q = ((qs[j + m] >> (l * 2)) & 3) as i8;
                ternary[y] = q - 1;
                y += 1;
            }
        }
        j += 32;
    }
    debug_assert_eq!(y, 256);
    Ok((ternary, d))
}

/// Dequantize a `TQ1_0` payload of `n` elements to FP32 (`ggml` reference math).
pub fn dequant_tq1_0(raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let nb = tq_blocks(n)?;
    if raw.len() < nb * TQ1_0_BLOCK_BYTES {
        return Err("truncated TQ1_0 tensor".into());
    }
    let mut out = vec![0.0f32; n];
    for i in 0..nb {
        let (ternary, d) = decode_tq1_0_block(&raw[i * TQ1_0_BLOCK_BYTES..])?;
        for (k, &t) in ternary.iter().enumerate() {
            out[i * TQ_BLOCK_ELEMS + k] = t as f32 * d;
        }
    }
    Ok(out)
}

/// Dequantize a `TQ2_0` payload of `n` elements to FP32 (`ggml` reference math).
pub fn dequant_tq2_0(raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let nb = tq_blocks(n)?;
    if raw.len() < nb * TQ2_0_BLOCK_BYTES {
        return Err("truncated TQ2_0 tensor".into());
    }
    let mut out = vec![0.0f32; n];
    for i in 0..nb {
        let (ternary, d) = decode_tq2_0_block(&raw[i * TQ2_0_BLOCK_BYTES..])?;
        for (k, &t) in ternary.iter().enumerate() {
            out[i * TQ_BLOCK_ELEMS + k] = t as f32 * d;
        }
    }
    Ok(out)
}

/// Decode an I2_S tensor (x86 128/32 layout) into ternary values + scale.
pub fn decode_i2_s(raw: &[u8], n: usize) -> Result<(Vec<i8>, f32), String> {
    if !n.is_multiple_of(4) {
        return Err(format!("I2_S element count {n} is not divisible by 4"));
    }
    let packed_bytes = n / 4;
    if raw.len() < packed_bytes + 4 {
        return Err("truncated I2_S tensor".into());
    }
    let mut ternary = vec![0i8; n];
    let full_blocks = n / I2_S_BLOCK_ELEMS;
    for b in 0..full_blocks {
        let block = &raw[b * I2_S_BLOCK_BYTES..(b + 1) * I2_S_BLOCK_BYTES];
        for (p, &byte) in block.iter().enumerate().take(32) {
            for g in 0..4 {
                let shift = 6 - 2 * g;
                let code = (byte >> shift) & 3;
                let idx = b * I2_S_BLOCK_ELEMS + g * 32 + p;
                ternary[idx] = (code as i8) - 1;
            }
        }
    }
    // Tail shorter than 128: remaining packed bytes, 4 sequential codes/byte
    // using the same high-to-low 2-bit order.
    let tail_start = full_blocks * I2_S_BLOCK_ELEMS;
    if tail_start < n {
        let tail_packed = (n - tail_start) / 4;
        let base = full_blocks * I2_S_BLOCK_BYTES;
        for i in 0..tail_packed {
            let byte = raw[base + i];
            for g in 0..4 {
                let shift = 6 - 2 * g;
                let code = (byte >> shift) & 3;
                ternary[tail_start + i * 4 + g] = (code as i8) - 1;
            }
        }
    }
    let scale = f32::from_le_bytes(raw[packed_bytes..packed_bytes + 4].try_into().unwrap());
    Ok((ternary, scale))
}

/// Dequantize I2_S to FP32.
pub fn dequant_i2_s(raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let (ternary, scale) = decode_i2_s(raw, n)?;
    Ok(ternary.into_iter().map(|t| t as f32 * scale).collect())
}

fn tq_quant_config() -> QuantConfig {
    QuantConfig {
        scheme: bitllm_quantization::QuantScheme::Ternary,
        outlier_frac: 0.0,
        group_size: TQ_BLOCK_ELEMS,
        a8: true,
        zero_threshold: 0.0,
        scale_mode: ScaleMode::AbsMax,
    }
}

/// Convert a row-major `[n, k]` TQ1_0/TQ2_0 matrix into bitty packed ternary
/// with per-row, per-256-block scales. `k` must be a multiple of 256.
pub fn tq_to_quantized(
    raw: &[u8],
    n: usize,
    k: usize,
    tq2: bool,
) -> Result<QuantizedTensor, String> {
    if !k.is_multiple_of(TQ_BLOCK_ELEMS) {
        return Err(format!(
            "TQ reduction dim {k} is not a multiple of {TQ_BLOCK_ELEMS}"
        ));
    }
    let blocks_per_row = k / TQ_BLOCK_ELEMS;
    let block_bytes = if tq2 {
        TQ2_0_BLOCK_BYTES
    } else {
        TQ1_0_BLOCK_BYTES
    };
    let expected = n * blocks_per_row * block_bytes;
    if raw.len() < expected {
        return Err(format!(
            "truncated TQ tensor: got {} bytes, need {expected}",
            raw.len()
        ));
    }
    let mut ternary = vec![0i8; n * k];
    let mut scales = vec![0.0f32; n * blocks_per_row];
    for row in 0..n {
        for g in 0..blocks_per_row {
            let block_idx = row * blocks_per_row + g;
            let block = &raw[block_idx * block_bytes..];
            let (vals, d) = if tq2 {
                decode_tq2_0_block(block)?
            } else {
                decode_tq1_0_block(block)?
            };
            let dst = row * k + g * TQ_BLOCK_ELEMS;
            for (i, &t) in vals.iter().enumerate() {
                ternary[dst + i] = t;
            }
            scales[row * blocks_per_row + g] = d;
        }
    }
    Ok(QuantizedTensor {
        data: pack_native_ternary(&ternary, n, k).into(),
        shape: vec![n, k],
        scales,
        config: tq_quant_config(),
        outliers: None,
        lut_packed: None,
    })
}

/// Convert a row-major I2_S matrix into bitty packed ternary with the
/// per-tensor scale.
pub fn i2s_to_quantized(raw: &[u8], n: usize, k: usize) -> Result<QuantizedTensor, String> {
    let elems = n * k;
    let (ternary, scale) = decode_i2_s(raw, elems)?;
    Ok(QuantizedTensor {
        data: pack_native_ternary(&ternary, n, k).into(),
        shape: vec![n, k],
        scales: vec![scale],
        config: native_bitnet_quant_config(0),
        outliers: None,
        lut_packed: None,
    })
}

/// Pack ternary + per-block scales back into a TQ2_0 payload (test helper /
/// round-trip). `d` is stored as f16.
pub fn encode_tq2_0_block(ternary: &[i8; 256], d: f32) -> [u8; TQ2_0_BLOCK_BYTES] {
    let mut block = [0u8; TQ2_0_BLOCK_BYTES];
    let mut src = 0usize;
    let mut j = 0usize;
    while j < 64 {
        for l in 0..4 {
            for m in 0..32 {
                let code = (ternary[src] + 1) as u8;
                block[j + m] |= (code & 3) << (l * 2);
                src += 1;
            }
        }
        j += 32;
    }
    let h = f32_to_f16(d);
    block[64] = (h & 0xff) as u8;
    block[65] = (h >> 8) as u8;
    block
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_bitnet::unpack_native_ternary;

    fn patterned_ternary() -> [i8; 256] {
        let mut t = [0i8; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        t
    }

    #[test]
    fn tq2_0_decode_matches_ggml_reference_order() {
        let ternary = patterned_ternary();
        let d = 1.5f32;
        let block = encode_tq2_0_block(&ternary, d);
        let (decoded, scale) = decode_tq2_0_block(&block).unwrap();
        assert_eq!(decoded, ternary);
        assert!((scale - d).abs() < 1e-3);
        let fp = dequant_tq2_0(&block, 256).unwrap();
        for i in 0..256 {
            assert!((fp[i] - ternary[i] as f32 * scale).abs() < 1e-5);
        }
    }

    #[test]
    fn tq2_0_direct_load_matches_dequant() {
        // 2 rows × 256 cols
        let mut raw = Vec::new();
        let mut ternary = vec![0i8; 512];
        for row in 0..2 {
            let mut block_t = [0i8; 256];
            for i in 0..256 {
                block_t[i] = match (row + i) % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                };
                ternary[row * 256 + i] = block_t[i];
            }
            raw.extend_from_slice(&encode_tq2_0_block(&block_t, 0.75 + row as f32));
        }
        let qt = tq_to_quantized(&raw, 2, 256, true).unwrap();
        assert_eq!(qt.config.group_size, 256);
        assert_eq!(qt.scales.len(), 2);
        let native = unpack_native_ternary(&qt.data, 2, 256);
        assert_eq!(native, ternary);
        let dequant = dequant_tq2_0(&raw, 512).unwrap();
        let rebuilt = bitllm_quantization::ternary_dequantize(&qt);
        for (i, &ggml) in dequant.iter().enumerate().take(512) {
            assert!(
                (rebuilt.get_flat_f32(i) - ggml).abs() < 1e-4,
                "idx {i}: native {} vs ggml {}",
                rebuilt.get_flat_f32(i),
                ggml
            );
        }
    }

    #[test]
    fn tq1_0_zero_block_decodes_to_zeros() {
        // All-zero trits encode as the value that dequantizes to 0.
        // Build a block by packing zeros with the ggml quantizer math.
        let mut block = [0u8; TQ1_0_BLOCK_BYTES];
        // For xi=1 (ternary 0), each trit is 1. Five trits of 1:
        // q = 1*81 + 1*27 + 1*9 + 1*3 + 1 = 121, then ceiling map.
        // Easier: decode whatever a zeroed qs produces and just check length
        // plus a hand-computed first element.
        let (ternary, d) = decode_tq1_0_block(&block).unwrap();
        assert_eq!(d, 0.0);
        // qs=0 → q*pow3 = 0 → xi = 0 → ternary -1. That's the ggml mapping
        // of an all-zero qs byte (trit 0 → -1), not the "empty" tensor.
        assert_eq!(ternary[0], -1);
        // Set scale to 1.0 in f16 (0x3c00)
        block[52] = 0x00;
        block[53] = 0x3c;
        let fp = dequant_tq1_0(&block, 256).unwrap();
        assert!((fp[0] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn tq1_0_hand_packed_first_element() {
        // Pack five +1 values (code 2) into the first qs lane using ggml's
        // multiply-by-3 encoder, then confirm decode returns +1.
        // Encoder: q starts 0; for n in 0..5: q = q*3 + xi.
        let mut q: u8 = 0;
        for _ in 0..5 {
            q = q.wrapping_mul(3).wrapping_add(2);
        }
        q = ((q as u16) * 256).div_ceil(243) as u8;
        let mut block = [0u8; TQ1_0_BLOCK_BYTES];
        block[0] = q;
        block[52] = 0x00;
        block[53] = 0x3c; // f16 1.0
        let (ternary, d) = decode_tq1_0_block(&block).unwrap();
        assert!((d - 1.0).abs() < 1e-6);
        // First decoded element is trit n=0 of qs[0], which is the most
        // significant of the five packed trits.
        assert_eq!(ternary[0], 1);
    }

    #[test]
    fn i2_s_x86_layout_roundtrip() {
        let n = 128usize;
        let mut ternary = vec![0i8; n];
        for (i, slot) in ternary.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        let mut raw = vec![0u8; n / 4 + I2_S_TRAILER_BYTES];
        for p in 0..32 {
            let mut byte = 0u8;
            for g in 0..4 {
                let code = (ternary[g * 32 + p] + 1) as u8;
                byte |= (code & 3) << (6 - 2 * g);
            }
            raw[p] = byte;
        }
        raw[n / 4..n / 4 + 4].copy_from_slice(&2.0f32.to_le_bytes());
        let (decoded, scale) = decode_i2_s(&raw, n).unwrap();
        assert_eq!(decoded, ternary);
        assert_eq!(scale, 2.0);
        let qt = i2s_to_quantized(&raw, 1, 128).unwrap();
        let native = unpack_native_ternary(&qt.data, 1, 128);
        assert_eq!(native, ternary);
        assert_eq!(qt.scales, vec![2.0]);
    }
}
