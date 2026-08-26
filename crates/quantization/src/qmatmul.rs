use crate::scheme::QuantizedTensor;
use rayon::prelude::*;

/// Adds back the exact values of outlier channels (see [`OutlierMap`]).
///
/// The packed ternary still contributes a value (±w_scale or 0) at these
/// positions, so the correction subtracts that ternary value and adds the
/// exact f32 value instead. `O(m · |outliers|)` — ~1% of the base matmul
/// work at the default fraction.
///
/// For the int8 path (`act_scale`/`inv_scale` set), the activation is the
/// int8-quantized value `xq`, so the correction is `xq · act_scale · (val −
/// ternary)`, keeping the integer path exact except for this final f32 add.
#[allow(clippy::too_many_arguments)]
fn apply_outlier_correction(
    out: &mut [f32],
    input: &[f32],
    weight: &QuantizedTensor,
    m: usize,
    k: usize,
    n: usize,
    act_scale: Option<f32>,
    inv_scale: Option<f32>,
) {
    let Some(outliers) = weight.outliers.as_ref() else {
        return;
    };
    let data = &weight.data;
    let gs = weight.config.group_size;

    for (idx, exact_val) in outliers.indices.iter().zip(outliers.values.iter()) {
        let idx_usize = *idx as usize;
        let j = idx_usize / k;
        let t = idx_usize % k;
        let g = if gs == 0 { 0 } else { t / gs };
        let w_scale = weight.scales[g];
        // 2-bit packing: byte q of neuron j is at data[q*n + j].
        let q = t / 4;
        let pos = t % 4;
        let byte = data[q * n + j];
        let sign_bit = (byte >> (2 * pos)) & 1;
        let zero_bit = (byte >> (2 * pos + 1)) & 1;
        let ternary_val = if zero_bit == 1 {
            0.0
        } else if sign_bit == 1 {
            w_scale
        } else {
            -w_scale
        };
        let correction = exact_val - ternary_val;

        for row in 0..m {
            let a = match (act_scale, inv_scale) {
                (Some(scale), Some(inv)) => {
                    let q = (input[row * k + t] * inv).round().clamp(-127.0, 127.0);
                    q * scale
                }
                _ => input[row * k + t],
            };
            out[row * n + j] += a * correction;
        }
    }
}

/// Unpack a 2-bit ternary weight byte into sign and zero masks.
///
/// Byte layout: [sign0, zero0, sign1, zero1, sign2, zero2, sign3, zero3]
/// Returns (sign_mask, zero_mask) as 4-bit values.
#[inline]
fn unpack_ternary_byte(byte: u8) -> (u8, u8) {
    let sign_mask = ((byte >> 0) & 1)
        | (((byte >> 2) & 1) << 1)
        | (((byte >> 4) & 1) << 2)
        | (((byte >> 6) & 1) << 3);
    let zero_mask = ((byte >> 1) & 1)
        | (((byte >> 3) & 1) << 1)
        | (((byte >> 5) & 1) << 2)
        | (((byte >> 7) & 1) << 3);
    (sign_mask, zero_mask)
}

/// Fused packed-ternary matmul using sign/zero masks + subset-sum LUT for the inner loop.
///
/// Weight is shape [n, k], each byte stores 4 ternary values using 2 bits:
/// sign (1=positive, 0=negative) and zero (1=zero, 0=non-zero).
///
/// For each group of 4 input elements we build a small LUT (16 entries) that
/// maps every possible 4-bit sign-match mask to the matching-position magnitude
/// sum. Per output neuron we unpack the ternary byte, build the non-zero and
/// positive-non-zero masks, look up the LUT, and compute the dot product in
/// O(1) per group.
pub fn fused_ternary_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    if weight.scales.len() == 1 {
        fused_ternary_matmul_single_scale(input, weight, out, m, k, n);
    } else {
        fused_ternary_matmul_grouped(input, weight, out, m, k, n);
    }
}

/// Single global scale variant of [`fused_ternary_matmul`].
fn fused_ternary_matmul_single_scale(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;

    // Fast path for tiny matrices (avoids LUT overhead)
    if k <= 4 && n <= 4 {
        let w_scale = weight.scales[0];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    let q = t / 4;
                    let pos = t % 4;
                    let byte = data[q * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        w_scale
                    } else {
                        -w_scale
                    };
                    sum += input[i * k + t] * w;
                }
                out[i * n + j] = sum;
            }
        }
        apply_outlier_correction(out, input, weight, m, k, n, None, None);
        return;
    }

    if k.is_multiple_of(4) {
        fused_ternary_matmul_single_scale_aligned(input, weight, out, m, k, n);
    } else {
        fused_ternary_matmul_single_scale_fallback(input, weight, out, m, k, n);
    }
}

/// Fast byte-aligned path for [`fused_ternary_matmul_single_scale`].
/// Processes 4 weights per byte using a 16-entry subset-sum LUT.
fn fused_ternary_matmul_single_scale_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let w_scale = weight.scales[0];
    let k_quads = k / 4;
    out.fill(0.0);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            for q in 0..k_quads {
                let chunk_start = q * 4;

                // Pack input signs and collect magnitudes for this 4-element chunk.
                let mut in_byte = 0u8;
                let mut mag = [0.0f32; 4];
                for off in 0..4 {
                    let val = in_row[chunk_start + off];
                    if val > 0.0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                // Build subset-sum LUT for this 4-element chunk (16 entries).
                let mut lut = [0.0f32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + mag[off];
                        }
                    }
                }

                // Weight data is chunk-major: byte q of neuron j is at data[q*n + j].
                let w_row = &data[q * n..];
                for j in 0..n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row[j]);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte ^ sign_mask) & nz;
                    out_row[j] += 2.0 * lut[match_mask as usize] - lut[nz as usize];
                }
            }

            if w_scale != 1.0 {
                for v in out_row.iter_mut() {
                    *v *= w_scale;
                }
            }
        });

    apply_outlier_correction(out, input, weight, m, k, n, None, None);
}

/// Reference bit-extraction path for [`fused_ternary_matmul_single_scale`].
/// Correct for any k, but slower because it extracts individual weight bits.
fn fused_ternary_matmul_single_scale_fallback(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let w_scale = weight.scales[0];
    out.fill(0.0);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            for t in (0..k).step_by(4) {
                let nweights = (k - t).min(4);

                let mut in_byte = 0u8;
                let mut mag = [0.0f32; 4];
                for off in 0..nweights {
                    let val = in_row[t + off];
                    if val > 0.0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                let nlut = 1usize << nweights;
                let mut lut = [0.0f32; 16];
                for (off, m) in mag.iter().enumerate().take(nweights) {
                    let step = 1 << off;
                    for mask in (step..nlut).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + *m;
                        }
                    }
                }

                let mut j = 0;
                while j < n {
                    let rem = n - j;
                    let ncols = rem.min(4);

                    let mut sign0 = 0u8;
                    let mut zero0 = 0u8;
                    let mut sign1 = 0u8;
                    let mut zero1 = 0u8;
                    let mut sign2 = 0u8;
                    let mut zero2 = 0u8;
                    let mut sign3 = 0u8;
                    let mut zero3 = 0u8;
                    for off in 0..nweights {
                        let bit_pos = t + off;
                        let q = bit_pos / 4;
                        let pos = bit_pos % 4;
                        let byte0 = q * n + j;
                        let b0 = data[byte0];
                        if ((b0 >> (2 * pos)) & 1) == 1 {
                            sign0 |= 1 << off;
                        }
                        if ((b0 >> (2 * pos + 1)) & 1) == 1 {
                            zero0 |= 1 << off;
                        }
                        if rem > 1 {
                            let byte1 = q * n + (j + 1);
                            let b1 = data[byte1];
                            if ((b1 >> (2 * pos)) & 1) == 1 {
                                sign1 |= 1 << off;
                            }
                            if ((b1 >> (2 * pos + 1)) & 1) == 1 {
                                zero1 |= 1 << off;
                            }
                        }
                        if rem > 2 {
                            let byte2 = q * n + (j + 2);
                            let b2 = data[byte2];
                            if ((b2 >> (2 * pos)) & 1) == 1 {
                                sign2 |= 1 << off;
                            }
                            if ((b2 >> (2 * pos + 1)) & 1) == 1 {
                                zero2 |= 1 << off;
                            }
                        }
                        if rem > 3 {
                            let byte3 = q * n + (j + 3);
                            let b3 = data[byte3];
                            if ((b3 >> (2 * pos)) & 1) == 1 {
                                sign3 |= 1 << off;
                            }
                            if ((b3 >> (2 * pos + 1)) & 1) == 1 {
                                zero3 |= 1 << off;
                            }
                        }
                    }

                    let chunk_mask = !0u8 >> (8 - nweights);
                    let nz0 = !zero0 & chunk_mask;
                    let match0 = !(in_byte ^ sign0) & nz0;
                    out_row[j] += 2.0 * lut[match0 as usize] - lut[nz0 as usize];

                    if rem > 1 {
                        let nz1 = !zero1 & chunk_mask;
                        let match1 = !(in_byte ^ sign1) & nz1;
                        out_row[j + 1] += 2.0 * lut[match1 as usize] - lut[nz1 as usize];
                    }
                    if rem > 2 {
                        let nz2 = !zero2 & chunk_mask;
                        let match2 = !(in_byte ^ sign2) & nz2;
                        out_row[j + 2] += 2.0 * lut[match2 as usize] - lut[nz2 as usize];
                    }
                    if rem > 3 {
                        let nz3 = !zero3 & chunk_mask;
                        let match3 = !(in_byte ^ sign3) & nz3;
                        out_row[j + 3] += 2.0 * lut[match3 as usize] - lut[nz3 as usize];
                    }

                    j += ncols;
                }
            }

            if w_scale != 1.0 {
                for v in out_row.iter_mut() {
                    *v *= w_scale;
                }
            }
        });

    apply_outlier_correction(out, input, weight, m, k, n, None, None);
}

/// Group-wise scale variant of [`fused_ternary_matmul`].
///
/// Each 4-element chunk of `k` lies wholly inside one scale group (groups are
/// byte-aligned, `group_size` is a multiple of 4), so the group's scale is
/// applied to the chunk's contribution inline. There is no final global
/// multiply.
fn fused_ternary_matmul_grouped(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let gs = weight.config.group_size;
    assert!(
        gs > 0 && gs.is_multiple_of(4),
        "grouped kernels require a multiple-of-4 group_size"
    );

    out.fill(0.0);

    if k <= 4 && n <= 4 {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    let q = t / 4;
                    let pos = t % 4;
                    let w_scale = weight.scales[t / gs];
                    let byte = data[q * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        w_scale
                    } else {
                        -w_scale
                    };
                    sum += input[i * k + t] * w;
                }
                out[i * n + j] = sum;
            }
        }
        apply_outlier_correction(out, input, weight, m, k, n, None, None);
        return;
    }

    if k.is_multiple_of(4) {
        fused_ternary_matmul_grouped_aligned(input, weight, out, m, k, n);
    } else {
        fused_ternary_matmul_grouped_fallback(input, weight, out, m, k, n);
    }
}

/// Fast byte-aligned path for [`fused_ternary_matmul_grouped`].
fn fused_ternary_matmul_grouped_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let gs = weight.config.group_size;
    let k_quads = k / 4;

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            for q in 0..k_quads {
                let chunk_start = q * 4;
                let w_scale = weight.scales[chunk_start / gs];

                let mut in_byte = 0u8;
                let mut mag = [0.0f32; 4];
                for off in 0..4 {
                    let val = in_row[chunk_start + off];
                    if val > 0.0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                let mut lut = [0.0f32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + mag[off];
                        }
                    }
                }

                let w_row = &data[q * n..];
                for j in 0..n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row[j]);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte ^ sign_mask) & nz;
                    out_row[j] += w_scale * (2.0 * lut[match_mask as usize] - lut[nz as usize]);
                }
            }
        });

    apply_outlier_correction(out, input, weight, m, k, n, None, None);
}

/// Reference bit-extraction path for [`fused_ternary_matmul_grouped`].
fn fused_ternary_matmul_grouped_fallback(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let gs = weight.config.group_size;

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            for t in (0..k).step_by(4) {
                let nweights = (k - t).min(4);
                let w_scale = weight.scales[t / gs];

                let mut in_byte = 0u8;
                let mut mag = [0.0f32; 4];
                for off in 0..nweights {
                    let val = in_row[t + off];
                    if val > 0.0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                let nlut = 1usize << nweights;
                let mut lut = [0.0f32; 16];
                for (off, m) in mag.iter().enumerate().take(nweights) {
                    let step = 1 << off;
                    for mask in (step..nlut).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + *m;
                        }
                    }
                }

                let chunk_mask = !0u8 >> (8 - nweights);
                let mut j = 0;
                while j < n {
                    let rem = n - j;
                    let ncols = rem.min(4);

                    let mut sign0 = 0u8;
                    let mut zero0 = 0u8;
                    let mut sign1 = 0u8;
                    let mut zero1 = 0u8;
                    let mut sign2 = 0u8;
                    let mut zero2 = 0u8;
                    let mut sign3 = 0u8;
                    let mut zero3 = 0u8;
                    for off in 0..nweights {
                        let bit_pos = t + off;
                        let q = bit_pos / 4;
                        let pos = bit_pos % 4;
                        let byte0 = q * n + j;
                        let b0 = data[byte0];
                        if ((b0 >> (2 * pos)) & 1) == 1 {
                            sign0 |= 1 << off;
                        }
                        if ((b0 >> (2 * pos + 1)) & 1) == 1 {
                            zero0 |= 1 << off;
                        }
                        if rem > 1 {
                            let byte1 = q * n + (j + 1);
                            let b1 = data[byte1];
                            if ((b1 >> (2 * pos)) & 1) == 1 {
                                sign1 |= 1 << off;
                            }
                            if ((b1 >> (2 * pos + 1)) & 1) == 1 {
                                zero1 |= 1 << off;
                            }
                        }
                        if rem > 2 {
                            let byte2 = q * n + (j + 2);
                            let b2 = data[byte2];
                            if ((b2 >> (2 * pos)) & 1) == 1 {
                                sign2 |= 1 << off;
                            }
                            if ((b2 >> (2 * pos + 1)) & 1) == 1 {
                                zero2 |= 1 << off;
                            }
                        }
                        if rem > 3 {
                            let byte3 = q * n + (j + 3);
                            let b3 = data[byte3];
                            if ((b3 >> (2 * pos)) & 1) == 1 {
                                sign3 |= 1 << off;
                            }
                            if ((b3 >> (2 * pos + 1)) & 1) == 1 {
                                zero3 |= 1 << off;
                            }
                        }
                    }

                    let nz0 = !zero0 & chunk_mask;
                    let match0 = !(in_byte ^ sign0) & nz0;
                    out_row[j] += w_scale * (2.0 * lut[match0 as usize] - lut[nz0 as usize]);

                    if rem > 1 {
                        let nz1 = !zero1 & chunk_mask;
                        let match1 = !(in_byte ^ sign1) & nz1;
                        out_row[j + 1] +=
                            w_scale * (2.0 * lut[match1 as usize] - lut[nz1 as usize]);
                    }
                    if rem > 2 {
                        let nz2 = !zero2 & chunk_mask;
                        let match2 = !(in_byte ^ sign2) & nz2;
                        out_row[j + 2] +=
                            w_scale * (2.0 * lut[match2 as usize] - lut[nz2 as usize]);
                    }
                    if rem > 3 {
                        let nz3 = !zero3 & chunk_mask;
                        let match3 = !(in_byte ^ sign3) & nz3;
                        out_row[j + 3] +=
                            w_scale * (2.0 * lut[match3 as usize] - lut[nz3 as usize]);
                    }

                    j += ncols;
                }
            }
        });

    apply_outlier_correction(out, input, weight, m, k, n, None, None);
}

/// Packed-ternary matmul with per-token int8 activation quantization.
///
/// Same packed weight layout and LUT inner loop as [`fused_ternary_matmul`],
/// but each input row is first quantized to int8 with per-token absmax scaling:
///
///   act_scale = max(|input[i, :]|) / 127
///   xq        = clamp(round(input / act_scale), -127, 127)
///
/// The int8·ternary products are integers, so the dot products accumulate in
/// exact `i32` and are dequantized once per output row by
/// `act_scale * w_scale` (weight_scale * activation_scale).
///
/// Reference (f32-input) [`fused_ternary_matmul`] remains the default path; this
/// variant trades a small logit error (~1-2% relative for Gaussian inputs) for
/// an integer-only inner loop.
pub fn fused_ternary_int8_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    if weight.scales.len() == 1 {
        if k.is_multiple_of(4) {
            fused_ternary_int8_matmul_single_scale_aligned(input, weight, out, m, k, n);
        } else {
            fused_ternary_int8_matmul_single_scale_fallback(input, weight, out, m, k, n);
        }
    } else if k.is_multiple_of(4) {
        fused_ternary_int8_matmul_grouped_aligned(input, weight, out, m, k, n);
    } else {
        fused_ternary_int8_matmul_grouped_fallback(input, weight, out, m, k, n);
    }
}

/// Fast byte-aligned path for [`fused_ternary_int8_matmul_single_scale`].
fn fused_ternary_int8_matmul_single_scale_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let w_scale = weight.scales[0];
    let k_quads = k / 4;

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut max_abs = 0.0f32;
            for a in in_row.iter().take(k).map(|v| v.abs()) {
                if a > max_abs {
                    max_abs = a;
                }
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;

            let mut acc = vec![0i32; n];

            for q in 0..k_quads {
                let chunk_start = q * 4;

                let mut in_byte = 0u8;
                let mut mag = [0i32; 4];
                for off in 0..4 {
                    let v = in_row[chunk_start + off] * inv_scale;
                    let val = (v.round() as i32).clamp(-127, 127);
                    if val > 0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                let mut lut = [0i32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + mag[off];
                        }
                    }
                }

                let w_row = &data[q * n..];
                for j in 0..n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row[j]);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte ^ sign_mask) & nz;
                    acc[j] += 2 * lut[match_mask as usize] - lut[nz as usize];
                }
            }

            let scale = act_scale * w_scale;
            for j in 0..n {
                out_row[j] = acc[j] as f32 * scale;
            }

            apply_outlier_correction(
                out_row,
                in_row,
                weight,
                1,
                k,
                n,
                Some(act_scale),
                Some(inv_scale),
            );
        });
}

/// Reference bit-extraction path for [`fused_ternary_int8_matmul_single_scale`].
fn fused_ternary_int8_matmul_single_scale_fallback(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let w_scale = weight.scales[0];

    // Parallelize over input rows
    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            // Per-token absmax int8 activation scale.
            let mut max_abs = 0.0f32;
            for a in in_row.iter().take(k).map(|v| v.abs()) {
                if a > max_abs {
                    max_abs = a;
                }
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;

            let mut acc = vec![0i32; n];
            let mut lut = [0i32; 16];

            for t in (0..k).step_by(4) {
                let nweights = (k - t).min(4);

                let mut in_byte = 0u8;
                let mut mag = [0i32; 4];
                for off in 0..nweights {
                    let v = in_row[t + off] * inv_scale;
                    let q = (v.round() as i32).clamp(-127, 127);
                    if q > 0 {
                        in_byte |= 1 << off;
                    }
                    let m_abs = if q >= 0 { q } else { -q };
                    mag[off] = m_abs;
                }

                let nlut = 1usize << nweights;
                lut[0] = 0;
                for (off, m) in mag.iter().enumerate().take(nweights) {
                    let step = 1 << off;
                    for mask in (step..nlut).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + *m;
                        }
                    }
                }

                let chunk_mask = !0u8 >> (8 - nweights);
                let mut j = 0;
                while j < n {
                    let rem = n - j;
                    let ncols = rem.min(4);

                    let mut sign0 = 0u8;
                    let mut zero0 = 0u8;
                    let mut sign1 = 0u8;
                    let mut zero1 = 0u8;
                    let mut sign2 = 0u8;
                    let mut zero2 = 0u8;
                    let mut sign3 = 0u8;
                    let mut zero3 = 0u8;
                    for off in 0..nweights {
                        let bit_pos = t + off;
                        let q = bit_pos / 4;
                        let pos = bit_pos % 4;
                        let byte0 = q * n + j;
                        let b0 = data[byte0];
                        if ((b0 >> (2 * pos)) & 1) == 1 {
                            sign0 |= 1 << off;
                        }
                        if ((b0 >> (2 * pos + 1)) & 1) == 1 {
                            zero0 |= 1 << off;
                        }
                        if rem > 1 {
                            let byte1 = q * n + (j + 1);
                            let b1 = data[byte1];
                            if ((b1 >> (2 * pos)) & 1) == 1 {
                                sign1 |= 1 << off;
                            }
                            if ((b1 >> (2 * pos + 1)) & 1) == 1 {
                                zero1 |= 1 << off;
                            }
                        }
                        if rem > 2 {
                            let byte2 = q * n + (j + 2);
                            let b2 = data[byte2];
                            if ((b2 >> (2 * pos)) & 1) == 1 {
                                sign2 |= 1 << off;
                            }
                            if ((b2 >> (2 * pos + 1)) & 1) == 1 {
                                zero2 |= 1 << off;
                            }
                        }
                        if rem > 3 {
                            let byte3 = q * n + (j + 3);
                            let b3 = data[byte3];
                            if ((b3 >> (2 * pos)) & 1) == 1 {
                                sign3 |= 1 << off;
                            }
                            if ((b3 >> (2 * pos + 1)) & 1) == 1 {
                                zero3 |= 1 << off;
                            }
                        }
                    }

                    let nz0 = !zero0 & chunk_mask;
                    let match0 = !(in_byte ^ sign0) & nz0;
                    acc[j] += 2 * lut[match0 as usize] - lut[nz0 as usize];
                    if rem > 1 {
                        let nz1 = !zero1 & chunk_mask;
                        let match1 = !(in_byte ^ sign1) & nz1;
                        acc[j + 1] += 2 * lut[match1 as usize] - lut[nz1 as usize];
                    }
                    if rem > 2 {
                        let nz2 = !zero2 & chunk_mask;
                        let match2 = !(in_byte ^ sign2) & nz2;
                        acc[j + 2] += 2 * lut[match2 as usize] - lut[nz2 as usize];
                    }
                    if rem > 3 {
                        let nz3 = !zero3 & chunk_mask;
                        let match3 = !(in_byte ^ sign3) & nz3;
                        acc[j + 3] += 2 * lut[match3 as usize] - lut[nz3 as usize];
                    }

                    j += ncols;
                }
            }

            let scale = act_scale * w_scale;
            for j in 0..n {
                out_row[j] = acc[j] as f32 * scale;
            }

            apply_outlier_correction(
                out_row,
                in_row,
                weight,
                1,
                k,
                n,
                Some(act_scale),
                Some(inv_scale),
            );
        });
}

/// Fast byte-aligned path for [`fused_ternary_int8_matmul_grouped`].
fn fused_ternary_int8_matmul_grouped_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let gs = weight.config.group_size;
    assert!(
        gs > 0 && gs.is_multiple_of(4),
        "grouped kernels require a multiple-of-4 group_size"
    );
    let k_quads = k / 4;

    out.fill(0.0);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut max_abs = 0.0f32;
            for a in in_row.iter().take(k).map(|v| v.abs()) {
                if a > max_abs {
                    max_abs = a;
                }
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;

            for q in 0..k_quads {
                let chunk_start = q * 4;
                let w_scale = weight.scales[chunk_start / gs];

                let mut in_byte = 0u8;
                let mut mag = [0i32; 4];
                for off in 0..4 {
                    let v = in_row[chunk_start + off] * inv_scale;
                    let val = (v.round() as i32).clamp(-127, 127);
                    if val > 0 {
                        in_byte |= 1 << off;
                    }
                    mag[off] = val.abs();
                }

                let mut lut = [0i32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + mag[off];
                        }
                    }
                }

                let w_row = &data[q * n..];
                for j in 0..n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row[j]);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte ^ sign_mask) & nz;
                    out_row[j] += w_scale * (2 * lut[match_mask as usize] - lut[nz as usize]) as f32;
                }
            }

            for o in out_row.iter_mut().take(n) {
                *o *= act_scale;
            }

            apply_outlier_correction(
                out_row,
                in_row,
                weight,
                1,
                k,
                n,
                Some(act_scale),
                Some(inv_scale),
            );
        });
}

/// Reference bit-extraction path for [`fused_ternary_int8_matmul_grouped`].
///
/// The integer dot product accumulates in `i32` per scale group; whenever the
/// `k`-index crosses into a new group the previous group's accumulator is
/// flushed into the f32 output row with that group's scale. The activation
/// scale is applied once at the end of the row.
fn fused_ternary_int8_matmul_grouped_fallback(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let gs = weight.config.group_size;
    assert!(
        gs > 0 && gs.is_multiple_of(4),
        "grouped kernels require a multiple-of-4 group_size"
    );

    out.fill(0.0);

    // Parallelize over input rows
    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut max_abs = 0.0f32;
            for a in in_row.iter().take(k).map(|v| v.abs()) {
                if a > max_abs {
                    max_abs = a;
                }
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;

            let mut acc = vec![0i32; n];
            let mut lut = [0i32; 16];
            let mut cur_g = 0;

            for t in (0..k).step_by(4) {
                let g = t / gs;
                if g != cur_g {
                    for j in 0..n {
                        out_row[j] += acc[j] as f32 * weight.scales[cur_g];
                    }
                    acc.fill(0);
                    cur_g = g;
                }

                let nweights = (k - t).min(4);

                let mut in_byte = 0u8;
                let mut mag = [0i32; 4];
                for off in 0..nweights {
                    let v = in_row[t + off] * inv_scale;
                    let q = (v.round() as i32).clamp(-127, 127);
                    if q > 0 {
                        in_byte |= 1 << off;
                    }
                    let m_abs = if q >= 0 { q } else { -q };
                    mag[off] = m_abs;
                }

                let nlut = 1usize << nweights;
                lut[0] = 0;
                for (off, m) in mag.iter().enumerate().take(nweights) {
                    let step = 1 << off;
                    for mask in (step..nlut).rev() {
                        if (mask & step) != 0 {
                            lut[mask] = lut[mask ^ step] + *m;
                        }
                    }
                }

                let chunk_mask = !0u8 >> (8 - nweights);
                let mut j = 0;
                while j < n {
                    let rem = n - j;
                    let ncols = rem.min(4);

                    let mut sign0 = 0u8;
                    let mut zero0 = 0u8;
                    let mut sign1 = 0u8;
                    let mut zero1 = 0u8;
                    let mut sign2 = 0u8;
                    let mut zero2 = 0u8;
                    let mut sign3 = 0u8;
                    let mut zero3 = 0u8;
                    for off in 0..nweights {
                        let bit_pos = t + off;
                        let q = bit_pos / 4;
                        let pos = bit_pos % 4;
                        let byte0 = q * n + j;
                        let b0 = data[byte0];
                        if ((b0 >> (2 * pos)) & 1) == 1 {
                            sign0 |= 1 << off;
                        }
                        if ((b0 >> (2 * pos + 1)) & 1) == 1 {
                            zero0 |= 1 << off;
                        }
                        if rem > 1 {
                            let byte1 = q * n + (j + 1);
                            let b1 = data[byte1];
                            if ((b1 >> (2 * pos)) & 1) == 1 {
                                sign1 |= 1 << off;
                            }
                            if ((b1 >> (2 * pos + 1)) & 1) == 1 {
                                zero1 |= 1 << off;
                            }
                        }
                        if rem > 2 {
                            let byte2 = q * n + (j + 2);
                            let b2 = data[byte2];
                            if ((b2 >> (2 * pos)) & 1) == 1 {
                                sign2 |= 1 << off;
                            }
                            if ((b2 >> (2 * pos + 1)) & 1) == 1 {
                                zero2 |= 1 << off;
                            }
                        }
                        if rem > 3 {
                            let byte3 = q * n + (j + 3);
                            let b3 = data[byte3];
                            if ((b3 >> (2 * pos)) & 1) == 1 {
                                sign3 |= 1 << off;
                            }
                            if ((b3 >> (2 * pos + 1)) & 1) == 1 {
                                zero3 |= 1 << off;
                            }
                        }
                    }

                    let nz0 = !zero0 & chunk_mask;
                    let match0 = !(in_byte ^ sign0) & nz0;
                    acc[j] += 2 * lut[match0 as usize] - lut[nz0 as usize];
                    if rem > 1 {
                        let nz1 = !zero1 & chunk_mask;
                        let match1 = !(in_byte ^ sign1) & nz1;
                        acc[j + 1] += 2 * lut[match1 as usize] - lut[nz1 as usize];
                    }
                    if rem > 2 {
                        let nz2 = !zero2 & chunk_mask;
                        let match2 = !(in_byte ^ sign2) & nz2;
                        acc[j + 2] += 2 * lut[match2 as usize] - lut[nz2 as usize];
                    }
                    if rem > 3 {
                        let nz3 = !zero3 & chunk_mask;
                        let match3 = !(in_byte ^ sign3) & nz3;
                        acc[j + 3] += 2 * lut[match3 as usize] - lut[nz3 as usize];
                    }

                    j += ncols;
                }
            }

            for j in 0..n {
                out_row[j] += acc[j] as f32 * weight.scales[cur_g];
            }
            for o in out_row.iter_mut().take(n) {
                *o *= act_scale;
            }

            apply_outlier_correction(
                out_row,
                in_row,
                weight,
                1,
                k,
                n,
                Some(act_scale),
                Some(inv_scale),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::{
        quantize_grouped_with_outliers, quantize_with_outliers, ternary_quantize,
    };
    use bitllm_tensor::Tensor;

    /// Reference ternary matmul using float operations (unpack each 2-bit ternary)
    fn ternary_matmul_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let data = &weight.data;
        let scale = weight.scales[0];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    let q = t / 4;
                    let pos = t % 4;
                    let byte = data[q * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        scale
                    } else {
                        -scale
                    };
                    sum += input[i * k + t] * w;
                }
                out[i * n + j] = sum;
            }
        }
    }

    /// Plain fp32 matmul over an f32 weight slice (exact reference).
    fn fp32_matmul_ref(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    sum += input[i * k + t] as f64 * weight[j * k + t] as f64;
                }
                out[i * n + j] = sum as f32;
            }
        }
    }

    fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            num += (*x as f64 - *y as f64).powi(2);
            den += *y as f64 * *y as f64;
        }
        (num / den).sqrt()
    }

    #[test]
    fn test_outlier_channels_recover_fat_tailed_weights() {
        // Real pretrained weights are fat-tailed: mostly small values with a
        // few large-magnitude entries. With a single global scale, plain
        // ternary lets the tail define `scale`, collapsing the bulk to ±scale;
        // keeping the top 1% exact (with the bulk scale computed excluding
        // them) removes that tail-dominated error and gets much closer to the
        // exact fp32 matmul.
        let mut rng = Rng::new(7);
        let k = 256;
        let n = 128;
        let m = 4;

        let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.1).collect();
        // Inject 1% outliers at ~100x the typical magnitude.
        let mut weight_data = weight_data;
        let outlier_count = ((n * k) as f64 * 0.01).ceil() as usize;
        for i in 0..outlier_count {
            let idx = i * 37 % weight_data.len();
            weight_data[idx] = rng.next_gaussian() * 10.0;
        }
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);

        let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();

        let exact = {
            let mut e = vec![0.0f32; m * n];
            fp32_matmul_ref(&input_data, &weight_data, &mut e, m, k, n);
            e
        };

        let w_plain = ternary_quantize(&w_tensor);
        let mut plain = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_plain, &mut plain, m, k, n);

        let w_outlier = quantize_with_outliers(&w_tensor, 0.01);
        assert_eq!(
            w_outlier.outliers.as_ref().unwrap().indices.len(),
            outlier_count
        );
        let mut outlier = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_outlier, &mut outlier, m, k, n);

        let plain_err = rel_rmse(&plain, &exact);
        let outlier_err = rel_rmse(&outlier, &exact);
        assert!(
            plain_err > 0.5,
            "plain ternary should be far off when the tail sets the scale, got {plain_err}"
        );
        assert!(
            outlier_err < 0.3 * plain_err,
            "outlier channels should cut the error dramatically, got {outlier_err} vs plain {plain_err}"
        );
    }

    #[test]
    fn test_outlier_channels_int8_path() {
        // The W1A8 path with outlier channels must still agree with the
        // manual int8 reference on a fat-tailed weight matrix.
        let mut rng = Rng::new(9);
        let k = 256;
        let n = 64;
        let m = 3;

        let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.1).collect();
        let mut weight_data = weight_data;
        for i in 0..(n * k / 100).max(1) {
            let idx = i * 31 % weight_data.len();
            weight_data[idx] = rng.next_gaussian() * 2.0;
        }
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = quantize_with_outliers(&w_tensor, 0.01);

        let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();

        let mut fused = vec![0.0f32; m * n];
        fused_ternary_int8_matmul(&input_data, &w_q, &mut fused, m, k, n);

        // Manual int8 reference that also honors outliers.
        let inv_scale_s = w_q.scales[0];
        for i in 0..m {
            let mut max_abs = 0.0f32;
            for t in 0..k {
                max_abs = max_abs.max(input_data[i * k + t].abs());
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    let q_idx = t / 4;
                    let pos = t % 4;
                    let byte = w_q.data[q_idx * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        inv_scale_s
                    } else {
                        -inv_scale_s
                    };
                    let q = (input_data[i * k + t] * inv_scale).round() as i32;
                    let q = q.clamp(-127, 127);
                    sum += q as f64 * w as f64;
                }
                sum *= act_scale as f64;
                // Outlier correction: exact value minus ternary value.
                if let Some(ref o) = w_q.outliers {
                    for (idx, val) in o.indices.iter().zip(o.values.iter()) {
                        let jj = (*idx as usize) / k;
                        if jj == j {
                            let t = (*idx as usize) % k;
                            let q_idx = t / 4;
                            let pos = t % 4;
                            let byte = w_q.data[q_idx * n + jj];
                            let sign_bit = (byte >> (2 * pos)) & 1;
                            let zero_bit = (byte >> (2 * pos + 1)) & 1;
                            let ternary_val = if zero_bit == 1 {
                                0.0
                            } else if sign_bit == 1 {
                                inv_scale_s
                            } else {
                                -inv_scale_s
                            };
                            let q = (input_data[i * k + t] * inv_scale).round() as i32;
                            let q = q.clamp(-127, 127);
                            sum += q as f64 * (*val as f64 - ternary_val as f64) * act_scale as f64;
                        }
                    }
                }
                let ref_val = sum as f32;
                let diff = (fused[i * n + j] - ref_val).abs();
                assert!(
                    diff < 1e-2,
                    "int8+outlier mismatch at i={},j={}: fused {} ref {}",
                    i,
                    j,
                    fused[i * n + j],
                    ref_val
                );
            }
        }
    }

    #[test]
    fn test_fused_ternary_matmul() {
        // Weight shape [n=2, k=3], input shape [m=1, k=3]
        let a = Tensor::from_slice(&[1.0, -1.0, 0.5], &[1, 3]);
        let b = Tensor::from_slice(&[1.0, -1.0, 2.0, -2.0, 0.5, -0.5], &[2, 3]);
        let b_q = ternary_quantize(&b);

        let n = b_q.shape[0];
        let k = b_q.shape[1];
        let m = 1;
        let mut result = vec![0.0f32; m * n];
        fused_ternary_matmul(a.as_f32_slice(), &b_q, &mut result, m, k, n);

        assert!(
            (result[0] - 5.0).abs() < 1e-4,
            "got {} expected 5.0",
            result[0]
        );
        assert!(
            (result[1] - (-5.0)).abs() < 1e-4,
            "got {} expected -5.0",
            result[1]
        );
    }

    #[test]
    fn test_fused_ternary_matches_reference_various_sizes() {
        let sizes = vec![
            (1, 1),
            (3, 3),
            (7, 7),
            (8, 8),
            (9, 9),
            (10, 10),
            (15, 15),
            (16, 16),
            (17, 17),
            (32, 32),
            (64, 64),
            (128, 128),
            (5, 3),
            (3, 5),
            (10, 20),
            (20, 10),
            (64, 128),
            (128, 64),
            (100, 100),
            (200, 200),
        ];

        for &(k, n) in &sizes {
            let m = 3;
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
                .collect();

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = ternary_quantize(&w_tensor);

            let mut xnor_result = vec![0.0f32; m * n];
            fused_ternary_matmul(&input_data, &w_q, &mut xnor_result, m, k, n);

            let mut ref_result = vec![0.0f32; m * n];
            ternary_matmul_ref(&input_data, &w_q, &mut ref_result, m, k, n);

            for idx in 0..m * n {
                let diff = (xnor_result[idx] - ref_result[idx]).abs();
                assert!(
                    diff < 1e-3,
                    "Mismatch at size k={}, n={}, idx={}: XNOR got {}, ref got {}",
                    k,
                    n,
                    idx,
                    xnor_result[idx],
                    ref_result[idx]
                );
            }
        }
    }

    #[test]
    fn test_fused_ternary_non_byte_aligned() {
        let k = 10;
        let n = 6;
        let m = 2;
        let input_data: Vec<f32> = (0..m * k).map(|i| (i as f32 - 5.0) * 0.3).collect();
        let weight_data: Vec<f32> = (0..n * k).map(|i| (i as f32 - 15.0) * 0.2).collect();

        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = ternary_quantize(&w_tensor);

        let mut xnor_result = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_q, &mut xnor_result, m, k, n);

        let mut ref_result = vec![0.0f32; m * n];
        ternary_matmul_ref(&input_data, &w_q, &mut ref_result, m, k, n);

        for idx in 0..m * n {
            let diff = (xnor_result[idx] - ref_result[idx]).abs();
            assert!(
                diff < 1e-3,
                "Non-byte-aligned mismatch at idx={}: XNOR got {}, ref got {}",
                idx,
                xnor_result[idx],
                ref_result[idx]
            );
        }
    }

    #[test]
    fn test_fused_ternary_single_activation() {
        let k = 64;
        let n = 8;
        let m = 1;

        let input_data = vec![1.0f32; k];
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = ternary_quantize(&w_tensor);

        let mut result = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_q, &mut result, m, k, n);

        let mut ref_result = vec![0.0f32; m * n];
        ternary_matmul_ref(&input_data, &w_q, &mut ref_result, m, k, n);

        for j in 0..n {
            let diff = (result[j] - ref_result[j]).abs();
            assert!(
                diff < 1e-3,
                "Single activation mismatch at j={}: got {} expected {}",
                j,
                result[j],
                ref_result[j]
            );
        }
    }

    /// Reference int8-activation ternary matmul: per-token absmax quantization,
    /// then a plain float loop over the quantized values.
    fn ternary_int8_matmul_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let data = &weight.data;
        let w_scale = weight.scales[0];
        for i in 0..m {
            let mut max_abs = 0.0f32;
            for t in 0..k {
                max_abs = max_abs.max(input[i * k + t].abs());
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    let q_idx = t / 4;
                    let pos = t % 4;
                    let byte = data[q_idx * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        w_scale
                    } else {
                        -w_scale
                    };
                    let q = (input[i * k + t] * inv_scale).round() as i32;
                    let q = q.clamp(-127, 127);
                    sum += q as f64 * w as f64;
                }
                out[i * n + j] = (sum * act_scale as f64) as f32;
            }
        }
    }

    #[test]
    fn test_fused_ternary_int8_matches_reference() {
        let sizes = vec![
            (1, 1),
            (3, 3),
            (7, 7),
            (8, 8),
            (9, 9),
            (10, 10),
            (16, 16),
            (17, 17),
            (32, 32),
            (64, 64),
            (128, 128),
            (5, 3),
            (10, 20),
            (64, 128),
            (128, 64),
            (200, 200),
        ];

        for &(k, n) in &sizes {
            let m = 3;
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
                .collect();

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = ternary_quantize(&w_tensor);

            let mut fused_result = vec![0.0f32; m * n];
            fused_ternary_int8_matmul(&input_data, &w_q, &mut fused_result, m, k, n);

            let mut ref_result = vec![0.0f32; m * n];
            ternary_int8_matmul_ref(&input_data, &w_q, &mut ref_result, m, k, n);

            for idx in 0..m * n {
                let diff = (fused_result[idx] - ref_result[idx]).abs();
                let scale = fused_result[idx].abs().max(1e-6);
                assert!(
                    diff / scale < 1e-3,
                    "int8 mismatch at k={}, n={}, idx={}: fused {} ref {}",
                    k,
                    n,
                    idx,
                    fused_result[idx],
                    ref_result[idx]
                );
            }
        }
    }

    #[test]
    fn test_fused_ternary_int8_single_activation() {
        let k = 64;
        let n = 8;
        let m = 1;

        let input_data = vec![1.0f32; k];
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = ternary_quantize(&w_tensor);

        let mut result = vec![0.0f32; m * n];
        fused_ternary_int8_matmul(&input_data, &w_q, &mut result, m, k, n);

        let mut ref_result = vec![0.0f32; m * n];
        ternary_int8_matmul_ref(&input_data, &w_q, &mut ref_result, m, k, n);

        for j in 0..n {
            let diff = (result[j] - ref_result[j]).abs();
            assert!(
                diff < 1e-3,
                "int8 single activation mismatch at j={}: got {} expected {}",
                j,
                result[j],
                ref_result[j]
            );
        }
    }

    #[test]
    fn test_fused_ternary_int8_close_to_exact() {
        // Per-token int8 quantization of Gaussian inputs introduces ~1-2%
        // relative logit error vs. the exact f32-input kernel. This pins the
        // approximation quality of the W1A8 path.
        let mut rng = Rng::new(42);
        let k = 256;
        let n = 128;
        let m = 4;

        let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();
        let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian()).collect();

        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = ternary_quantize(&w_tensor);

        let mut exact = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_q, &mut exact, m, k, n);

        let mut int8 = vec![0.0f32; m * n];
        fused_ternary_int8_matmul(&input_data, &w_q, &mut int8, m, k, n);

        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for idx in 0..m * n {
            num += (exact[idx] as f64 - int8[idx] as f64).powi(2);
            den += exact[idx] as f64 * exact[idx] as f64;
        }
        let rel_rmse = (num / den).sqrt();
        assert!(
            rel_rmse < 0.05,
            "W1A8 relative logit error too large: {:.4}",
            rel_rmse
        );
    }

    /// Reference grouped ternary matmul: unpacks each 2-bit ternary, applies the
    /// group's scale, and accumulates the dot product.
    fn ternary_matmul_grouped_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let data = &weight.data;
        let gs = weight.config.group_size;
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    let q_idx = t / 4;
                    let pos = t % 4;
                    let g = t / gs;
                    let scale = weight.scales[g];
                    let byte = data[q_idx * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        scale
                    } else {
                        -scale
                    };
                    sum += input[i * k + t] as f64 * w as f64;
                }
                out[i * n + j] = sum as f32;
            }
        }
        // Outlier correction.
        if let Some(ref outliers) = weight.outliers {
            for (idx, exact_val) in outliers.indices.iter().zip(outliers.values.iter()) {
                let j = (*idx as usize) / k;
                let t = (*idx as usize) % k;
                let g = t / gs;
                let scale = weight.scales[g];
                let q_idx = t / 4;
                let pos = t % 4;
                let byte = data[q_idx * n + j];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                let ternary_val = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
                let correction = exact_val - ternary_val;
                for row in 0..m {
                    out[row * n + j] += input[row * k + t] * correction;
                }
            }
        }
    }

    /// Reference grouped int8-activation ternary matmul.
    fn ternary_int8_matmul_grouped_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let data = &weight.data;
        let gs = weight.config.group_size;
        for i in 0..m {
            let mut max_abs = 0.0f32;
            for t in 0..k {
                max_abs = max_abs.max(input[i * k + t].abs());
            }
            let act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let inv_scale = 1.0 / act_scale;
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    let q_idx = t / 4;
                    let pos = t % 4;
                    let g = t / gs;
                    let scale = weight.scales[g];
                    let byte = data[q_idx * n + j];
                    let sign_bit = (byte >> (2 * pos)) & 1;
                    let zero_bit = (byte >> (2 * pos + 1)) & 1;
                    let w = if zero_bit == 1 {
                        0.0
                    } else if sign_bit == 1 {
                        scale
                    } else {
                        -scale
                    };
                    let q = (input[i * k + t] * inv_scale).round() as i32;
                    let q = q.clamp(-127, 127);
                    sum += q as f64 * w as f64;
                }
                out[i * n + j] = (sum * act_scale as f64) as f32;
            }
        }
        if let Some(ref outliers) = weight.outliers {
            for (idx, exact_val) in outliers.indices.iter().zip(outliers.values.iter()) {
                let j = (*idx as usize) / k;
                let t = (*idx as usize) % k;
                let g = t / gs;
                let scale = weight.scales[g];
                let q_idx = t / 4;
                let pos = t % 4;
                let byte = data[q_idx * n + j];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                let ternary_val = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
                let correction = exact_val - ternary_val;
                for row in 0..m {
                    let mut max_abs = 0.0f32;
                    for tt in 0..k {
                        max_abs = max_abs.max(input[row * k + tt].abs());
                    }
                    let row_act_scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
                    let row_inv_scale = 1.0 / row_act_scale;
                    let q = (input[row * k + t] * row_inv_scale).round() as i32;
                    let q = q.clamp(-127, 127);
                    out[row * n + j] += q as f32 * correction * row_act_scale;
                }
            }
        }
    }

    #[test]
    fn test_grouped_ternary_matches_reference() {
        let sizes = vec![
            (32, 8, 8),
            (64, 16, 16),
            (128, 32, 32),
            (256, 32, 32),
            (128, 32, 64),
            (64, 128, 64),
            (128, 64, 128),
        ];

        for &(k, n, gs) in &sizes {
            let m = 3;
            let mut rng = Rng::new(100 + k as u64);
            let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();
            let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian()).collect();

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = quantize_grouped_with_outliers(&w_tensor, 0.0, gs);
            assert_eq!(w_q.scales.len(), k.div_ceil(gs));

            let mut fused_result = vec![0.0f32; m * n];
            fused_ternary_matmul(&input_data, &w_q, &mut fused_result, m, k, n);

            let mut ref_result = vec![0.0f32; m * n];
            ternary_matmul_grouped_ref(&input_data, &w_q, &mut ref_result, m, k, n);

            for idx in 0..m * n {
                let diff = (fused_result[idx] - ref_result[idx]).abs();
                assert!(
                    diff < 1e-3,
                    "grouped mismatch at k={}, n={}, gs={}, idx={}: fused {}, ref {}",
                    k,
                    n,
                    gs,
                    idx,
                    fused_result[idx],
                    ref_result[idx]
                );
            }
        }
    }

    #[test]
    fn test_grouped_ternary_int8_matches_reference() {
        let sizes = vec![
            (32, 8, 8),
            (64, 16, 16),
            (128, 32, 32),
            (256, 32, 32),
            (128, 32, 64),
            (64, 128, 64),
        ];

        for &(k, n, gs) in &sizes {
            let m = 3;
            let mut rng = Rng::new(200 + k as u64);
            let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();
            let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian()).collect();

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = quantize_grouped_with_outliers(&w_tensor, 0.0, gs);

            let mut fused_result = vec![0.0f32; m * n];
            fused_ternary_int8_matmul(&input_data, &w_q, &mut fused_result, m, k, n);

            let mut ref_result = vec![0.0f32; m * n];
            ternary_int8_matmul_grouped_ref(&input_data, &w_q, &mut ref_result, m, k, n);

            for idx in 0..m * n {
                let diff = (fused_result[idx] - ref_result[idx]).abs();
                let scale = fused_result[idx].abs().max(1e-6);
                assert!(
                    diff / scale < 1e-3,
                    "grouped int8 mismatch at k={}, n={}, gs={}, idx={}: fused {}, ref {}",
                    k,
                    n,
                    gs,
                    idx,
                    fused_result[idx],
                    ref_result[idx]
                );
            }
        }
    }

    #[test]
    fn test_grouped_scales_fat_tailed_groups() {
        // Weight matrix where the first half of k columns are ~100x magnitude
        // of the second half. Global ternary collapses the small group;
        // grouped ternary preserves both groups.
        let mut rng = Rng::new(7);
        let k = 256;
        let n = 128;
        let m = 4;
        let gs = 64;

        let mut weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.01).collect();
        // First half of columns (groups 0,1) are 100x magnitude.
        for row in 0..n {
            for col in 0..k / 2 {
                weight_data[row * k + col] *= 100.0;
            }
        }
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);

        let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();

        let exact = {
            let mut e = vec![0.0f32; m * n];
            fp32_matmul_ref(&input_data, &weight_data, &mut e, m, k, n);
            e
        };

        let w_global = ternary_quantize(&w_tensor);
        let mut global = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_global, &mut global, m, k, n);

        let w_grouped = quantize_grouped_with_outliers(&w_tensor, 0.0, gs);
        assert_eq!(w_grouped.scales.len(), k / gs);
        let mut grouped = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_grouped, &mut grouped, m, k, n);

        let global_err = rel_rmse(&global, &exact);
        let grouped_err = rel_rmse(&grouped, &exact);
        assert!(
            grouped_err <= 1.05 * global_err,
            "grouped scales should not regress much, got {grouped_err} vs global {global_err}"
        );
    }

    #[test]
    fn test_grouped_scales_homogeneous_matches_global() {
        // With uniform magnitudes across groups, grouped ≈ global (both have
        // similar error). This pins no regression in the homogeneous case.
        let mut rng = Rng::new(11);
        let k = 256;
        let n = 128;
        let m = 4;
        let gs = 64;

        let weight_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.1).collect();
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);

        let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();

        let exact = {
            let mut e = vec![0.0f32; m * n];
            fp32_matmul_ref(&input_data, &weight_data, &mut e, m, k, n);
            e
        };

        let w_global = ternary_quantize(&w_tensor);
        let mut global = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_global, &mut global, m, k, n);

        let w_grouped = quantize_grouped_with_outliers(&w_tensor, 0.0, gs);
        let mut grouped = vec![0.0f32; m * n];
        fused_ternary_matmul(&input_data, &w_grouped, &mut grouped, m, k, n);

        let global_err = rel_rmse(&global, &exact);
        let grouped_err = rel_rmse(&grouped, &exact);
        assert!(
            grouped_err <= 1.3 * global_err,
            "grouped ≈ global for homogeneous, got {grouped_err} vs {global_err}"
        );
    }

    /// Small deterministic xorshift RNG for tests.
    struct Rng {
        state: u64,
    }

    impl Rng {
        fn new(seed: u64) -> Self {
            Self {
                state: if seed == 0 { 1 } else { seed },
            }
        }

        fn next_u64(&mut self) -> u64 {
            self.state ^= self.state >> 12;
            self.state ^= self.state << 25;
            self.state ^= self.state >> 27;
            self.state.wrapping_mul(0x2545F4914F6CDD1D)
        }

        fn next_gaussian(&mut self) -> f32 {
            let u1 = (self.next_u64() as f64 / u64::MAX as f64).max(1e-10);
            let u2 = (self.next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0;
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        }
    }
}
