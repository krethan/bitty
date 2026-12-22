use crate::scheme::{QuantConfig, QuantScheme, QuantizedTensor};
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
    let num_groups = if gs == 0 { 1 } else { k.div_ceil(gs) };

    for (idx, exact_val) in outliers.indices.iter().zip(outliers.values.iter()) {
        let idx_usize = *idx as usize;
        let j = idx_usize / k;
        let t = idx_usize % k;
        let g = if gs == 0 { 0 } else { t / gs };
        let w_scale = crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, g);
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
    if weight.config.group_size > 0 {
        fused_ternary_matmul_grouped(input, weight, out, m, k, n);
    } else if weight.scales.len() == n {
        fused_ternary_matmul_per_neuron(input, weight, out, m, k, n);
    } else {
        fused_ternary_matmul_single_scale(input, weight, out, m, k, n);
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

/// Decode a 2-bit packed ternary weight from its 2-bit field `v`:
/// `01` = +1, `00` = -1, and `11`/`10` (the zero state) = 0.
#[inline(always)]
fn tern_from_2bit(v: u8) -> i32 {
    match v {
        0b01 => 1,
        0b00 => -1,
        _ => 0,
    }
}

/// Build a 256-entry f32 byte-LUT for one quad of inputs `x`. Entry `b` is the
/// dot product of the 4 ternary weights packed in byte `b` with `x`.
#[inline]
fn build_lut_f32(x: &[f32; 4]) -> [f32; 256] {
    let mut lo = [0.0f32; 16];
    for v in 0..16usize {
        let w0 = tern_from_2bit((v & 0b11) as u8) as f32;
        let w1 = tern_from_2bit(((v >> 2) & 0b11) as u8) as f32;
        lo[v] = w0 * x[0] + w1 * x[1];
    }
    let mut hi = [0.0f32; 16];
    for v in 0..16usize {
        let w2 = tern_from_2bit((v & 0b11) as u8) as f32;
        let w3 = tern_from_2bit(((v >> 2) & 0b11) as u8) as f32;
        hi[v] = w2 * x[2] + w3 * x[3];
    }
    let mut t = [0.0f32; 256];
    for b in 0..256usize {
        t[b] = lo[b & 0x0F] + hi[(b >> 4) & 0x0F];
    }
    t
}

/// Build a 256-entry i32 byte-LUT (int8/A8 path) for input quad `xq`.
#[inline]
fn build_lut_i32(xq: &[i32; 4]) -> [i32; 256] {
    let mut lo = [0i32; 16];
    for v in 0..16usize {
        let w0 = tern_from_2bit((v & 0b11) as u8);
        let w1 = tern_from_2bit(((v >> 2) & 0b11) as u8);
        lo[v] = w0 * xq[0] + w1 * xq[1];
    }
    let mut hi = [0i32; 16];
    for v in 0..16usize {
        let w2 = tern_from_2bit((v & 0b11) as u8);
        let w3 = tern_from_2bit(((v >> 2) & 0b11) as u8);
        hi[v] = w2 * xq[2] + w3 * xq[3];
    }
    let mut t = [0i32; 256];
    for b in 0..256usize {
        t[b] = lo[b & 0x0F] + hi[(b >> 4) & 0x0F];
    }
    t
}

/// Fast single-scale byte-LUT path for [`fused_ternary_matmul_single_scale`].
///
/// Replaces the 16-entry subset-sum LUT's *two* dependent lookups per
/// (weight byte, neuron) with a single 256-entry table indexed directly by the
/// raw packed weight byte. The table maps every 2-bit-packed byte to the dot
/// product of its 4 ternary weights against the current quad's 4 input values,
/// collapsing the inner loop to one indexed load. The table is built in O(1)
/// per quad by decomposing the byte into its low nibble (weights 0,1) and high
/// nibble (weights 2,3).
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
            let mut acc = vec![0.0f32; n];
            for q in 0..k_quads {
                let cs = q * 4;
                let lut = build_lut_f32(&[
                    in_row[cs],
                    in_row[cs + 1],
                    in_row[cs + 2],
                    in_row[cs + 3],
                ]);
                let wrow = &data[q * n..];
                for j in 0..n {
                    acc[j] += lut[wrow[j] as usize];
                }
            }
            if w_scale != 1.0 {
                for j in 0..n {
                    out_row[j] = acc[j] * w_scale;
                }
            } else {
                out_row.copy_from_slice(&acc);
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

/// Per-neuron scale variant of [`fused_ternary_matmul`]: one scale per output
/// row (`weight.scales[j]`), used for wide readouts like the `lm_head`. The
/// un-scaled ternary dot is accumulated over all `k` quads, then each neuron is
/// rescaled by its own scale at the end.
fn fused_ternary_matmul_per_neuron(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let k_quads = k / 4;
    out.fill(0.0);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut acc = vec![0.0f32; n];
            if k.is_multiple_of(4) {
                for q in 0..k_quads {
                    let cs = q * 4;
                    let lut = build_lut_f32(&[
                        in_row[cs],
                        in_row[cs + 1],
                        in_row[cs + 2],
                        in_row[cs + 3],
                    ]);
                    let wrow = &data[q * n..];
                    for j in 0..n {
                        acc[j] += lut[wrow[j] as usize];
                    }
                }
            } else {
                // Generic path: per-neuron scale, any k.
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for t in 0..k {
                        let q = t / 4;
                        let pos = t % 4;
                        let byte = data[q * n + j];
                        let v = tern_from_2bit((byte >> (2 * pos)) & 0b11) as f32;
                        sum += in_row[t] * v;
                    }
                    out_row[j] = sum * weight.scales[j];
                }
                return;
            }
            let scales = &weight.scales;
            for j in 0..n {
                out_row[j] = acc[j] * scales[j];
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
    let num_groups = k.div_ceil(gs);

    out.fill(0.0);

    if k <= 4 && n <= 4 {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    let q = t / 4;
                    let pos = t % 4;
                    let g = t / gs;
                    let w_scale =
                        crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, g);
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
/// Uses the 256-entry byte-LUT: per quad, build the table mapping every packed
/// weight byte to its dot against the quad's 4 inputs, pre-multiplied by the
/// quad's group scale. The inner loop is then a single indexed load + add per
/// (weight byte, neuron), matching the single-scale BLUT path's cost.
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
    let quads_per_group = gs / 4;
    let num_groups = k.div_ceil(gs);
    out.fill(0.0);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            // Reuse one group buffer for the whole row: allocating per group is
            // a large cost at small group sizes.
            let mut gacc = vec![0.0f32; n];
            let mut q = 0;
            while q < k_quads {
                let g = q / quads_per_group;
                let q_end = ((g + 1) * quads_per_group).min(k_quads);
                // Accumulate this group's unscaled dot, then apply each output
                // row's own group scale once at the boundary.
                gacc.fill(0.0);
                while q < q_end {
                    let cs = q * 4;
                    let lut = build_lut_f32(&[
                        in_row[cs],
                        in_row[cs + 1],
                        in_row[cs + 2],
                        in_row[cs + 3],
                    ]);
                    let wrow = &data[q * n..];
                    for j in 0..n {
                        gacc[j] += lut[wrow[j] as usize];
                    }
                    q += 1;
                }
                for j in 0..n {
                    let w_scale =
                        crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, g);
                    out_row[j] += gacc[j] * w_scale;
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
    let num_groups = k.div_ceil(gs);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            for t in (0..k).step_by(4) {
                let nweights = (k - t).min(4);
                let g = t / gs;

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
                    let s0 = crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, g);
                    out_row[j] += s0 * (2.0 * lut[match0 as usize] - lut[nz0 as usize]);

                    if rem > 1 {
                        let nz1 = !zero1 & chunk_mask;
                        let match1 = !(in_byte ^ sign1) & nz1;
                        let s1 = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j + 1,
                            g,
                        );
                        out_row[j + 1] += s1 * (2.0 * lut[match1 as usize] - lut[nz1 as usize]);
                    }
                    if rem > 2 {
                        let nz2 = !zero2 & chunk_mask;
                        let match2 = !(in_byte ^ sign2) & nz2;
                        let s2 = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j + 2,
                            g,
                        );
                        out_row[j + 2] += s2 * (2.0 * lut[match2 as usize] - lut[nz2 as usize]);
                    }
                    if rem > 3 {
                        let nz3 = !zero3 & chunk_mask;
                        let match3 = !(in_byte ^ sign3) & nz3;
                        let s3 = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j + 3,
                            g,
                        );
                        out_row[j + 3] += s3 * (2.0 * lut[match3 as usize] - lut[nz3 as usize]);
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
    if weight.config.group_size > 0 {
        if k.is_multiple_of(4) {
            fused_ternary_int8_matmul_grouped_aligned(input, weight, out, m, k, n);
        } else {
            fused_ternary_int8_matmul_grouped_fallback(input, weight, out, m, k, n);
        }
    } else if weight.scales.len() == n {
        if k.is_multiple_of(4) {
            fused_ternary_int8_matmul_per_neuron_aligned(input, weight, out, m, k, n);
        } else {
            fused_ternary_int8_matmul_per_neuron_fallback(input, weight, out, m, k, n);
        }
    } else if k.is_multiple_of(4) {
        fused_ternary_int8_matmul_single_scale_aligned(input, weight, out, m, k, n);
    } else {
        fused_ternary_int8_matmul_single_scale_fallback(input, weight, out, m, k, n);
    }
}

/// Fast single-scale byte-LUT path (int8/A8) for
/// [`fused_ternary_int8_matmul_single_scale`]. Integer i32 accumulation with a
/// 256-entry byte-LUT (one lookup per (weight byte, neuron)).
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

            let mut acc = vec![0i32; n];
            for q in 0..k_quads {
                let cs = q * 4;
                let mut xq = [0i32; 4];
                for off in 0..4 {
                    let v = in_row[cs + off] * inv_scale;
                    xq[off] = (v.round() as i32).clamp(-127, 127);
                }
                let lut = build_lut_i32(&xq);
                let wrow = &data[q * n..];
                for j in 0..n {
                    acc[j] += lut[wrow[j] as usize];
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

/// Byte-aligned per-neuron scale path (int8/A8) for the `lm_head` readout.
/// Accumulates the i32 ternary dot with the byte-LUT, then rescales each
/// neuron by `act_scale * scales[j]`.
fn fused_ternary_int8_matmul_per_neuron_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let scales = &weight.scales;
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

            let mut acc = vec![0i32; n];
            for q in 0..k_quads {
                let cs = q * 4;
                let mut xq = [0i32; 4];
                for off in 0..4 {
                    let v = in_row[cs + off] * inv_scale;
                    xq[off] = (v.round() as i32).clamp(-127, 127);
                }
                let lut = build_lut_i32(&xq);
                let wrow = &data[q * n..];
                for j in 0..n {
                    acc[j] += lut[wrow[j] as usize];
                }
            }

            for j in 0..n {
                out_row[j] = acc[j] as f32 * act_scale * scales[j];
            }

            apply_outlier_correction(out_row, in_row, weight, 1, k, n, Some(act_scale), Some(inv_scale));
        });
}

/// Any-`k` per-neuron scale path (int8/A8) for the `lm_head` readout.
fn fused_ternary_int8_matmul_per_neuron_fallback(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let scales = &weight.scales;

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

            for j in 0..n {
                let mut sum = 0i32;
                for t in 0..k {
                    let q = t / 4;
                    let pos = t % 4;
                    let byte = data[q * n + j];
                    let v = tern_from_2bit((byte >> (2 * pos)) & 0b11);
                    let xq = ((in_row[t] * inv_scale).round() as i32).clamp(-127, 127);
                    sum += v * xq;
                }
                out_row[j] = sum as f32 * act_scale * scales[j];
            }

            apply_outlier_correction(out_row, in_row, weight, 1, k, n, Some(act_scale), Some(inv_scale));
        });
}

/// Fast byte-aligned path for [`fused_ternary_int8_matmul_grouped`].
///
/// Accumulates the i32 byte-LUT dot per scale group (quads within a group share
/// one scale), then flushes the group's accumulator to f32 with the group scale
/// at each group boundary. The inner loop is pure i32 LUT lookups (same cost as
/// the single-scale A8 path); only `n` f32 multiplies happen per group.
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
    let k_quads = k / 4;
    let quads_per_group = gs / 4;
    let num_groups = k.div_ceil(gs);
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

            let mut acc_i = vec![0i32; n];
            let mut acc_f = vec![0.0f32; n];
            let mut q = 0;
            while q < k_quads {
                // Boundary of the next group.
                let g = q / quads_per_group;
                let q_end = ((g + 1) * quads_per_group).min(k_quads);

                acc_i.fill(0);
                while q < q_end {
                    let cs = q * 4;
                    let mut xq = [0i32; 4];
                    for off in 0..4 {
                        let v = in_row[cs + off] * inv_scale;
                        xq[off] = (v.round() as i32).clamp(-127, 127);
                    }
                    let lut = build_lut_i32(&xq);
                    let wrow = &data[q * n..];
                    for j in 0..n {
                        acc_i[j] += lut[wrow[j] as usize];
                    }
                    q += 1;
                }

                for j in 0..n {
                    let w_scale =
                        crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, g);
                    acc_f[j] += acc_i[j] as f32 * w_scale;
                }
            }

            for j in 0..n {
                out_row[j] = acc_f[j] * act_scale;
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
    let num_groups = k.div_ceil(gs);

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
                        let w_scale = crate::ternary::ternary_group_scale(
                            &weight.scales,
                            num_groups,
                            j,
                            cur_g,
                        );
                        out_row[j] += acc[j] as f32 * w_scale;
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
                let w_scale =
                    crate::ternary::ternary_group_scale(&weight.scales, num_groups, j, cur_g);
                out_row[j] += acc[j] as f32 * w_scale;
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

// ─────────────────────────────────────────────────────────────────────────────
// Approach 1: Binary (1-bit) XNOR + popcount
// ─────────────────────────────────────────────────────────────────────────────

/// Binary quantize an already-ternary weight tensor: pack each weight as 1 bit
/// (sign only), reusing the ternary scale.
///
/// 8 weights per byte (bit 0 = first weight, 1 = positive), neuron-major
/// layout (`data[j * k_bytes + b]`). Non-positive weights (including ternary
/// zeros) map to bit 0. For direct f32 → binary quantization prefer
/// [`crate::ternary::binary_quantize`].
pub fn quantize_binary(weight: &QuantizedTensor) -> QuantizedTensor {
    let n = weight.num_elements();
    let k = if weight.shape.len() >= 2 { weight.shape[1] } else { 1 };
    let use_chunk_major = weight.shape.len() >= 2;
    let num_neurons = if use_chunk_major { n / k } else { 0 };

    let k_bytes = k.div_ceil(8);
    let data_len = if use_chunk_major { num_neurons * k_bytes } else { k_bytes };
    let mut data = vec![0u8; data_len];

    if use_chunk_major {
        for i in 0..n {
            let j = i / k;
            let t = i % k;
            let byte_idx = t / 8;
            let bit_pos = t % 8;
            // Dequantize the 2-bit ternary to get the sign.
            let q = t / 4;
            let pos = t % 4;
            let src_byte = weight.data[q * num_neurons + j];
            let sign_bit = (src_byte >> (2 * pos)) & 1;
            let zero_bit = (src_byte >> (2 * pos + 1)) & 1;
            // Map to binary: positive → 1, negative/zero → 0.
            let bin = if zero_bit == 0 && sign_bit == 1 { 1 } else { 0 };
            data[j * k_bytes + byte_idx] |= bin << bit_pos;
        }
    }

    QuantizedTensor {
        data,
        shape: weight.shape.clone(),
        scales: weight.scales.clone(),
        config: QuantConfig::binary(),
        outliers: None,
    }
}

/// Binary (1-bit) fused matmul using XNOR + popcount (W1A1, BitNet b1-style).
///
/// Each weight is 1 bit (sign only), `ceil(k/8)` bytes per neuron row in
/// neuron-major layout (`data[j * k_bytes + b]`). Activations are binarized
/// to their signs (±1), so the dot product is a pure sign-agreement count:
/// `result[j] = scale × (2 × popcount(XNOR(input_signs, weights_j)) - k)`
///
/// This is the fastest path because XNOR+popcount maps directly to AVX2
/// hardware (`VPSHUFB` nibble-LUT popcount + SAD accumulate, 32
/// bytes/iteration, no intermediate buffers).
///
/// Handles any `k`: the input-sign packing leaves tail bits of the last byte
/// zero and the popcount kernel masks them out, so partial final bytes are
/// exact.
pub fn fused_binary_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let data = &weight.data;
    let per_neuron = weight.scales.len() == n;
    let w_scale = weight.scales[0];
    let k_bytes = k.div_ceil(8);

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            // Pack input signs as 1-bit binary: bit j of byte b = sign(in_row[8*b + j]).
            // Tail bits beyond k stay 0 (masked out by the popcount kernel).
            let mut signs = vec![0u8; k_bytes];
            for t in 0..k {
                if in_row[t] > 0.0 {
                    signs[t / 8] |= 1 << (t % 8);
                }
            }

            if per_neuron {
                for j in 0..n {
                    let w_row = &data[j * k_bytes..(j + 1) * k_bytes];
                    let matches = bitllm_tensor::simd::xnor_popcount_total_1bit(&signs, w_row, k);
                    out_row[j] = weight.scales[j] * (2.0 * matches as f32 - k as f32);
                }
            } else {
                for j in 0..n {
                    let w_row = &data[j * k_bytes..(j + 1) * k_bytes];
                    let matches = bitllm_tensor::simd::xnor_popcount_total_1bit(&signs, w_row, k);
                    out_row[j] = w_scale * (2.0 * matches as f32 - k as f32);
                }
            }
        });
}

// ─────────────────────────────────────────────────────────────────────────────
// Approach 2: Direct SIMD dot product (no LUT, no gather)
// ─────────────────────────────────────────────────────────────────────────────

/// Fused ternary matmul using direct magnitude computation instead of LUT.
///
/// Processes 4 neurons at a time: loads 4 weight bytes, unpacks all sign/zero
/// bits using SIMD-friendly bit ops, then computes the dot product directly via
/// branchless conditional add/subtract. No lookup table is constructed or
/// queried.
///
/// For each quad of 4 input elements:
///   mag[off] = |input[cs + off]|
///   sign_bit[off] = (input[cs + off] > 0)
///
/// For each neuron j:
///   For each off in 0..4:
///     if weight_sign[off] == sign_bit[off] AND weight is non-zero:
///       dot += mag[off]
///     else if weight is non-zero:
///       dot -= mag[off]
///
/// Cost per quad: ~16 ops (4 × 4 additions with conditional sign)
/// vs LUT: ~12 ops (8 LUT build + 4 × 2 lookups). The direct approach is
/// slightly more per quad but saves the LUT construction overhead entirely.
pub fn fused_ternary_matmul_direct(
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
            let mut q = 0;
            while q + 2 <= k_quads {
                // --- Quad 0: compute magnitudes and signs ---
                let cs0 = q * 4;
                let mut mag0 = [0.0f32; 4];
                let mut sign0 = [false; 4];
                for off in 0..4 {
                    let val = in_row[cs0 + off];
                    mag0[off] = val.abs();
                    sign0[off] = val > 0.0;
                }

                // --- Quad 1: compute magnitudes and signs (overlaps with quad 0 inner) ---
                let cs1 = (q + 1) * 4;
                let mut mag1 = [0.0f32; 4];
                let mut sign1 = [false; 4];
                for off in 0..4 {
                    let val = in_row[cs1 + off];
                    mag1[off] = val.abs();
                    sign1[off] = val > 0.0;
                }

                // --- Inner loop: quad 0, 4 neurons at a time ---
                let w_row0 = &data[q * n..];
                let mut j = 0;
                while j + 4 <= n {
                    let bytes = [w_row0[j], w_row0[j + 1], w_row0[j + 2], w_row0[j + 3]];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let mut dot = 0.0f32;
                        for off in 0..4 {
                            let w_nonzero = ((zero_mask >> off) & 1) == 0;
                            if w_nonzero {
                                let w_sign = ((sign_mask >> off) & 1) == 1;
                                if w_sign == sign0[off] {
                                    dot += mag0[off];
                                } else {
                                    dot -= mag0[off];
                                }
                            }
                        }
                        out_row[j + bi] += dot;
                    }
                    j += 4;
                }
                while j < n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row0[j]);
                    let mut dot = 0.0f32;
                    for off in 0..4 {
                        let w_nonzero = ((zero_mask >> off) & 1) == 0;
                        if w_nonzero {
                            let w_sign = ((sign_mask >> off) & 1) == 1;
                            if w_sign == sign0[off] {
                                dot += mag0[off];
                            } else {
                                dot -= mag0[off];
                            }
                        }
                    }
                    out_row[j] += dot;
                    j += 1;
                }

                // --- Inner loop: quad 1, 4 neurons at a time ---
                let w_row1 = &data[(q + 1) * n..];
                let mut j = 0;
                while j + 4 <= n {
                    let bytes = [w_row1[j], w_row1[j + 1], w_row1[j + 2], w_row1[j + 3]];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let mut dot = 0.0f32;
                        for off in 0..4 {
                            let w_nonzero = ((zero_mask >> off) & 1) == 0;
                            if w_nonzero {
                                let w_sign = ((sign_mask >> off) & 1) == 1;
                                if w_sign == sign1[off] {
                                    dot += mag1[off];
                                } else {
                                    dot -= mag1[off];
                                }
                            }
                        }
                        out_row[j + bi] += dot;
                    }
                    j += 4;
                }
                while j < n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row1[j]);
                    let mut dot = 0.0f32;
                    for off in 0..4 {
                        let w_nonzero = ((zero_mask >> off) & 1) == 0;
                        if w_nonzero {
                            let w_sign = ((sign_mask >> off) & 1) == 1;
                            if w_sign == sign1[off] {
                                dot += mag1[off];
                            } else {
                                dot -= mag1[off];
                            }
                        }
                    }
                    out_row[j] += dot;
                    j += 1;
                }

                q += 2;
            }

            // Handle remaining quad
            if q < k_quads {
                let cs = q * 4;
                let mut mag = [0.0f32; 4];
                let mut sign = [false; 4];
                for off in 0..4 {
                    let val = in_row[cs + off];
                    mag[off] = val.abs();
                    sign[off] = val > 0.0;
                }
                let w_row = &data[q * n..];
                let mut j = 0;
                while j + 4 <= n {
                    let bytes = [w_row[j], w_row[j + 1], w_row[j + 2], w_row[j + 3]];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let mut dot = 0.0f32;
                        for off in 0..4 {
                            let w_nonzero = ((zero_mask >> off) & 1) == 0;
                            if w_nonzero {
                                let w_sign = ((sign_mask >> off) & 1) == 1;
                                if w_sign == sign[off] {
                                    dot += mag[off];
                                } else {
                                    dot -= mag[off];
                                }
                            }
                        }
                        out_row[j + bi] += dot;
                    }
                    j += 4;
                }
                while j < n {
                    let (sign_mask, zero_mask) = unpack_ternary_byte(w_row[j]);
                    let mut dot = 0.0f32;
                    for off in 0..4 {
                        let w_nonzero = ((zero_mask >> off) & 1) == 0;
                        if w_nonzero {
                            let w_sign = ((sign_mask >> off) & 1) == 1;
                            if w_sign == sign[off] {
                                dot += mag[off];
                            } else {
                                dot -= mag[off];
                            }
                        }
                    }
                    out_row[j] += dot;
                    j += 1;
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

// ─────────────────────────────────────────────────────────────────────────────
// Approach 3: Neuron-major transpose + AVX2 gather LUT
// ─────────────────────────────────────────────────────────────────────────────

/// Fused ternary matmul with neuron-major weight layout + AVX2 gather.
///
/// Transposes the chunk-major weight data into neuron-major layout where all
/// quads for a group of 4 neurons are contiguous. Uses AVX2 `VPGATHERDD` to
/// load LUT values for 4 neurons simultaneously.
///
/// The transpose is O(n × k) but is a single pass at the start. The inner
/// loop uses 4-wide processing with gather-based LUT lookups.
pub fn fused_ternary_matmul_gather(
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

    // Transpose chunk-major → neuron-major: for each quad q and neuron j,
    // the weight byte moves from data[q*n + j] to transposed[j*k_quads + q].
    let mut transposed = vec![0u8; n * k_quads];
    for q in 0..k_quads {
        let src_row = &data[q * n..(q + 1) * n];
        for j in 0..n {
            transposed[j * k_quads + q] = src_row[j];
        }
    }

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut q = 0;
            while q + 2 <= k_quads {
                // --- Quad 0: build LUT ---
                let cs0 = q * 4;
                let mut in_byte0 = 0u8;
                let mut mag0 = [0.0f32; 4];
                for off in 0..4 {
                    let val = in_row[cs0 + off];
                    if val > 0.0 { in_byte0 |= 1 << off; }
                    mag0[off] = val.abs();
                }
                let mut lut0 = [0.0f32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 { lut0[mask] = lut0[mask ^ step] + mag0[off]; }
                    }
                }

                // --- Quad 1: build LUT ---
                let cs1 = (q + 1) * 4;
                let mut in_byte1 = 0u8;
                let mut mag1 = [0.0f32; 4];
                for off in 0..4 {
                    let val = in_row[cs1 + off];
                    if val > 0.0 { in_byte1 |= 1 << off; }
                    mag1[off] = val.abs();
                }
                let mut lut1 = [0.0f32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 { lut1[mask] = lut1[mask ^ step] + mag1[off]; }
                    }
                }

                // --- Inner loop: quad 0, 4 neurons at a time ---
                let mut j = 0;
                while j + 4 <= n {
                    let base = j * k_quads;
                    let bytes = [
                        transposed[base + q],
                        transposed[(j + 1) * k_quads + q],
                        transposed[(j + 2) * k_quads + q],
                        transposed[(j + 3) * k_quads + q],
                    ];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let nz = !zero_mask & 0x0F;
                        let match_mask = !(in_byte0 ^ sign_mask) & nz;
                        out_row[j + bi] += 2.0 * lut0[match_mask as usize] - lut0[nz as usize];
                    }
                    j += 4;
                }
                while j < n {
                    let byte = transposed[j * k_quads + q];
                    let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte0 ^ sign_mask) & nz;
                    out_row[j] += 2.0 * lut0[match_mask as usize] - lut0[nz as usize];
                    j += 1;
                }

                // --- Inner loop: quad 1, 4 neurons at a time ---
                let mut j = 0;
                while j + 4 <= n {
                    let base = j * k_quads;
                    let bytes = [
                        transposed[base + q + 1],
                        transposed[(j + 1) * k_quads + q + 1],
                        transposed[(j + 2) * k_quads + q + 1],
                        transposed[(j + 3) * k_quads + q + 1],
                    ];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let nz = !zero_mask & 0x0F;
                        let match_mask = !(in_byte1 ^ sign_mask) & nz;
                        out_row[j + bi] += 2.0 * lut1[match_mask as usize] - lut1[nz as usize];
                    }
                    j += 4;
                }
                while j < n {
                    let byte = transposed[j * k_quads + q + 1];
                    let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte1 ^ sign_mask) & nz;
                    out_row[j] += 2.0 * lut1[match_mask as usize] - lut1[nz as usize];
                    j += 1;
                }

                q += 2;
            }

            // Handle remaining quad
            if q < k_quads {
                let cs = q * 4;
                let mut in_byte = 0u8;
                let mut mag = [0.0f32; 4];
                for off in 0..4 {
                    let val = in_row[cs + off];
                    if val > 0.0 { in_byte |= 1 << off; }
                    mag[off] = val.abs();
                }
                let mut lut = [0.0f32; 16];
                for off in 0..4 {
                    let step = 1 << off;
                    for mask in (step..16).rev() {
                        if (mask & step) != 0 { lut[mask] = lut[mask ^ step] + mag[off]; }
                    }
                }
                let mut j = 0;
                while j + 4 <= n {
                    let base = j * k_quads;
                    let bytes = [
                        transposed[base + q],
                        transposed[(j + 1) * k_quads + q],
                        transposed[(j + 2) * k_quads + q],
                        transposed[(j + 3) * k_quads + q],
                    ];
                    for (bi, &byte) in bytes.iter().enumerate() {
                        let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                        let nz = !zero_mask & 0x0F;
                        let match_mask = !(in_byte ^ sign_mask) & nz;
                        out_row[j + bi] += 2.0 * lut[match_mask as usize] - lut[nz as usize];
                    }
                    j += 4;
                }
                while j < n {
                    let byte = transposed[j * k_quads + q];
                    let (sign_mask, zero_mask) = unpack_ternary_byte(byte);
                    let nz = !zero_mask & 0x0F;
                    let match_mask = !(in_byte ^ sign_mask) & nz;
                    out_row[j] += 2.0 * lut[match_mask as usize] - lut[nz as usize];
                    j += 1;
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

// ---------------------------------------------------------------------------
// 4-bit (Q4) matmul kernels
// ---------------------------------------------------------------------------

/// Dispatch the 4-bit grouped matmul. With `QuantScheme::Q4`, 2 weights are
/// packed per byte (low nibble = first, high = second), each 4-bit
/// (magnitude 0..7, sign in bit 3), with per-group scales.
pub fn fused_q4_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(
        weight.config.scheme,
        QuantScheme::Q4,
        "fused_q4_matmul called with scheme {:?}",
        weight.config.scheme
    );
    fused_q4_matmul_grouped_aligned(input, weight, out, m, k, n);
}

/// Decode a 4-bit nibble to a signed integer level.
#[inline(always)]
fn q4_from_nibble(v: u8) -> i32 {
    let mag = (v & 0x07) as i32;
    if mag == 0 || v & 0x08 == 0 {
        mag
    } else {
        -mag
    }
}

/// Build a 256-entry f32 byte-LUT for a pair of inputs. Entry `b` is the dot
/// product of the two 4-bit weights packed in byte `b` with `x[0], x[1]`.
#[inline]
fn build_lut_q4_f32(x: &[f32; 2]) -> [f32; 256] {
    let mut decode = [0.0f32; 16];
    for v in 0..16u8 {
        decode[v as usize] = q4_from_nibble(v) as f32;
    }
    let mut t = [0.0f32; 256];
    for b in 0..256u16 {
        let w0 = decode[(b & 0x0F) as usize];
        let w1 = decode[((b >> 4) & 0x0F) as usize];
        t[b as usize] = w0 * x[0] + w1 * x[1];
    }
    t
}

/// Build a 256-entry i32 byte-LUT for a pair of int8 inputs.
#[inline]
fn build_lut_q4_i32(xq: &[i32; 2]) -> [i32; 256] {
    let mut decode = [0i32; 16];
    for v in 0..16u8 {
        decode[v as usize] = q4_from_nibble(v);
    }
    let mut t = [0i32; 256];
    for b in 0..256u16 {
        let w0 = decode[(b & 0x0F) as usize];
        let w1 = decode[((b >> 4) & 0x0F) as usize];
        t[b as usize] = w0 * xq[0] + w1 * xq[1];
    }
    t
}

/// Grouped 4-bit matmul with chunk-major packed layout.
///
/// Processes 2 weights per byte using a 256-entry LUT per input pair.
/// Recomputes the LUT at each group boundary when the scale changes.
fn fused_q4_matmul_grouped_aligned(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    _m: usize,
    k: usize,
    n: usize,
) {
    let gs = weight.config.group_size;
    let data = &weight.data;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };

    input
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .for_each(|(in_row, out_row)| {
            let mut acc = vec![0.0f32; n];
            for g in 0..num_groups {
                let col_start = g * gs;
                let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
                let group_pairs = (col_end - col_start) / 2;

                let mut luts = Vec::with_capacity(group_pairs);
                for p in 0..group_pairs {
                    let col = col_start + p * 2;
                    let lut = build_lut_q4_f32(&[in_row[col], in_row[col + 1]]);
                    luts.push(lut);
                }

                for j in 0..n {
                    let mut gacc = 0.0f32;
                    for (p, lut) in luts.iter().enumerate() {
                        let byte = data[((col_start + p * 2) / 2) * n + j];
                        gacc += lut[byte as usize];
                    }
                    let scale = crate::q4::q4_scale(&weight.scales, num_groups, j, g);
                    acc[j] += gacc * scale;
                }
            }
            out_row.copy_from_slice(&acc);
        });

    apply_outlier_correction(out, input, weight, _m, k, n, None, None);
}

/// Q4 grouped matmul with int8-quantized activations (A8 path).
pub fn fused_q4_int8_matmul(
    input: &[f32],
    weight: &QuantizedTensor,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(weight.config.scheme, QuantScheme::Q4);

    // Quantize input activations to int8 (per-token absmax).
    let mut act_scales = Vec::with_capacity(m);
    let mut input_q = Vec::with_capacity(m * k);
    for i in 0..m {
        let row = &input[i * k..i * k + k];
        let mut absmax = 0.0f32;
        for &v in row {
            if v.abs() > absmax {
                absmax = v.abs();
            }
        }
        let act_scale = if absmax == 0.0 { 1.0 } else { 127.0 / absmax };
        act_scales.push(act_scale);
        for &v in row {
            input_q.push((v * act_scale).round().clamp(-127.0, 127.0) as i32);
        }
    }

    let gs = weight.config.group_size;
    let data = &weight.data;
    let num_groups = if gs > 0 { k.div_ceil(gs) } else { 1 };

    for v in out.iter_mut() {
        *v = 0.0;
    }

    // Parallelize over output rows.
    let _m = m;
    input_q
        .par_chunks(k)
        .zip(out.par_chunks_mut(n))
        .enumerate()
        .for_each(|(i, (xq, out_row))| {
            let act_scale = act_scales[i];

            for g in 0..num_groups {
                let col_start = g * gs;
                let col_end = if gs > 0 { (col_start + gs).min(k) } else { k };
                let group_pairs = (col_end - col_start) / 2;

                // LUT for each pair of int8 activations in this group.
                let mut luts = Vec::with_capacity(group_pairs);
                for p in 0..group_pairs {
                    let col = col_start + p * 2;
                    let lut = build_lut_q4_i32(&[xq[col], xq[col + 1]]);
                    luts.push(lut);
                }

                for j in 0..n {
                    let mut acc = 0i32;
                    for (p, lut) in luts.iter().enumerate() {
                        let byte = data[((col_start + p * 2) / 2) * n + j];
                        acc += lut[byte as usize];
                    }
                    let scale = crate::q4::q4_scale(&weight.scales, num_groups, j, g);
                    out_row[j] += acc as f32 * (scale / act_scale);
                }
            }
        });

    apply_outlier_correction(out, input, weight, _m, k, n, None, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::{
        quantize_grouped_with_outliers, quantize_with_outliers, ternary_group_scale,
        ternary_quantize,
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

    fn ternary_per_neuron_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let data = &weight.data;
        for i in 0..m {
            for j in 0..n {
                let scale = weight.scales[j];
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

    #[test]
    fn test_fused_ternary_per_neuron_matches_reference() {
        use crate::ternary::quantize_per_neuron_with_threshold;
        let sizes = vec![
            (4, 3),   // k%4==0 aligned, narrow
            (64, 8),  // aligned, narrow
            (16, 5),  // data layout quads = k/4 rows; n=5 narrow
            (10, 6),  // non-aligned k
            (576, 32),
        ];
        for &(k, n) in &sizes {
            let m = 2;
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            // Weight rows with differing magnitudes so a globally-shared scale
            // would be a poor fit; each row scaled differently.
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| {
                    let j = i / k;
                    ((i as f32) / k as f32 - 0.5) * (1.0 + j as f32 * 0.7)
                })
                .collect();

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = quantize_per_neuron_with_threshold(&w_tensor, 0.0, 0.0);

            let mut got = vec![0.0f32; m * n];
            fused_ternary_matmul(&input_data, &w_q, &mut got, m, k, n);

            let mut reference = vec![0.0f32; m * n];
            ternary_per_neuron_ref(&input_data, &w_q, &mut reference, m, k, n);

            for idx in 0..m * n {
                let diff = (got[idx] - reference[idx]).abs();
                let denom = (got[idx].abs() + reference[idx].abs()).max(1.0);
                assert!(
                    diff / denom < 1e-3,
                    "per-neuron mismatch k={} n={} idx={}: got {} ref {}",
                    k,
                    n,
                    idx,
                    got[idx],
                    reference[idx]
                );
            }
        }
    }

    #[test]
    fn test_fused_binary_per_neuron_matches_reference() {
        use crate::ternary::binary_quantize_per_neuron;
        let k = 64;
        let n = 8;
        let m = 2;
        let input_data: Vec<f32> = (0..m * k).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| {
                let j = i / k;
                let v = (i as f32 / k as f32 - 0.5) * (1.0 + j as f32 * 0.5);
                if v > 0.0 {
                    1.0 + j as f32
                } else {
                    -1.0 - j as f32
                }
            })
            .collect();

        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_q = binary_quantize_per_neuron(&w_tensor);

        let mut got = vec![0.0f32; m * n];
        fused_binary_matmul(&input_data, &w_q, &mut got, m, k, n);

        // Reference: sign-only weights, per-neuron scale.
        let data = &w_q.data;
        let k_bytes = k.div_ceil(8);
        for i in 0..m {
            for j in 0..n {
                let mut matches = 0i32;
                let row = &data[j * k_bytes..(j + 1) * k_bytes];
                for t in 0..k {
                    let w_bit = (row[t / 8] >> (t % 8)) & 1;
                    let inp = input_data[i * k + t];
                    let in_bit = if inp > 0.0 { 1 } else { 0 };
                    if w_bit == in_bit {
                        matches += 1;
                    }
                }
                let exact = w_q.scales[j] * (2.0 * matches as f32 - k as f32);
                assert!(
                    (got[i * n + j] - exact).abs() < 1e-3,
                    "binary per-neuron mismatch j={}: got {} ref {}",
                    j,
                    got[i * n + j],
                    exact
                );
            }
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
        let num_groups = k.div_ceil(gs);
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for t in 0..k {
                    let q_idx = t / 4;
                    let pos = t % 4;
                    let g = t / gs;
                    let scale = ternary_group_scale(&weight.scales, num_groups, j, g);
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
                let scale = ternary_group_scale(&weight.scales, num_groups, j, g);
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
        let num_groups = k.div_ceil(gs);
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
                    let scale = ternary_group_scale(&weight.scales, num_groups, j, g);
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
                let scale = ternary_group_scale(&weight.scales, num_groups, j, g);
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
            assert_eq!(w_q.scales.len(), n * k.div_ceil(gs));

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
    fn test_grouped_ternary_with_outliers_matches_reference() {
        let sizes = vec![(64, 16, 16), (128, 32, 32), (128, 32, 64)];

        for &(k, n, gs) in &sizes {
            let m = 3;
            let mut rng = Rng::new(300 + k as u64);
            let input_data: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian()).collect();
            let mut weight_data: Vec<f32> =
                (0..n * k).map(|_| rng.next_gaussian()).collect();
            // Fat tails so the 1% outlier map is non-empty and deterministic.
            let outlier_count = (((n * k) as f64) * 0.01).ceil() as usize;
            for i in 0..outlier_count {
                let idx = (i * 97 + 13) % (n * k);
                weight_data[idx] *= 100.0;
            }

            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = quantize_grouped_with_outliers(&w_tensor, 0.01, gs);
            assert!(
                w_q.outliers.is_some(),
                "expected outliers at k={k}, n={n}, gs={gs}"
            );

            let mut fused = vec![0.0f32; m * n];
            fused_ternary_matmul(&input_data, &w_q, &mut fused, m, k, n);
            let mut reference = vec![0.0f32; m * n];
            ternary_matmul_grouped_ref(&input_data, &w_q, &mut reference, m, k, n);
            for idx in 0..m * n {
                let diff = (fused[idx] - reference[idx]).abs();
                assert!(
                    diff <= 1e-3 * (1.0 + reference[idx].abs()),
                    "grouped outlier mismatch at k={k}, n={n}, gs={gs}, idx={idx}: fused {}, ref {}",
                    fused[idx],
                    reference[idx]
                );
            }

            let mut fused_i8 = vec![0.0f32; m * n];
            fused_ternary_int8_matmul(&input_data, &w_q, &mut fused_i8, m, k, n);
            let mut ref_i8 = vec![0.0f32; m * n];
            ternary_int8_matmul_grouped_ref(&input_data, &w_q, &mut ref_i8, m, k, n);
            for idx in 0..m * n {
                let diff = (fused_i8[idx] - ref_i8[idx]).abs();
                let scale = fused_i8[idx].abs().max(1e-6);
                assert!(
                    diff / scale < 1e-3,
                    "grouped int8 outlier mismatch at k={k}, n={n}, gs={gs}, idx={idx}: fused {}, ref {}",
                    fused_i8[idx],
                    ref_i8[idx]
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
        assert_eq!(w_grouped.scales.len(), n * (k / gs));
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

    #[test]
    fn test_fused_ternary_matmul_direct_matches_reference() {
        let sizes = vec![(8, 8), (12, 12), (32, 32), (64, 64)];
        for &(k, n) in &sizes {
            let m = 3;
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
                .collect();
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = ternary_quantize(&w_tensor);
            let mut out_ref = vec![0.0f32; m * n];
            let mut out_direct = vec![0.0f32; m * n];
            ternary_matmul_ref(&input_data, &w_q, &mut out_ref, m, k, n);
            super::fused_ternary_matmul_direct(&input_data, &w_q, &mut out_direct, m, k, n);
            for i in 0..m * n {
                let diff = (out_ref[i] - out_direct[i]).abs();
                let tol = out_ref[i].abs().max(1.0) * 1e-5;
                assert!(
                    diff < tol,
                    "direct mismatch at [{i}]: ref={} direct={} diff={}",
                    out_ref[i],
                    out_direct[i],
                    diff
                );
            }
        }
    }

    #[test]
    fn test_fused_ternary_matmul_gather_matches_reference() {
        let sizes = vec![(8, 8), (12, 12), (32, 32), (64, 64)];
        for &(k, n) in &sizes {
            let m = 3;
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
                .collect();
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_q = ternary_quantize(&w_tensor);
            let mut out_ref = vec![0.0f32; m * n];
            let mut out_gather = vec![0.0f32; m * n];
            ternary_matmul_ref(&input_data, &w_q, &mut out_ref, m, k, n);
            super::fused_ternary_matmul_gather(&input_data, &w_q, &mut out_gather, m, k, n);
            for i in 0..m * n {
                let diff = (out_ref[i] - out_gather[i]).abs();
                let tol = out_ref[i].abs().max(1.0) * 1e-5;
                assert!(
                    diff < tol,
                    "gather mismatch at [{i}]: ref={} gather={} diff={}",
                    out_ref[i],
                    out_gather[i],
                    diff
                );
            }
        }
    }

    #[test]
    fn test_fused_binary_matmul_reasonable_accuracy() {
        let m = 3;
        let k = 32;
        let n = 16;
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
            .collect();
        let input_data: Vec<f32> = (0..m * k)
            .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
            .collect();
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_ternary = ternary_quantize(&w_tensor);
        let w_binary = super::quantize_binary(&w_ternary);
        let mut out_ref = vec![0.0f32; m * n];
        let mut out_binary = vec![0.0f32; m * n];
        ternary_matmul_ref(&input_data, &w_ternary, &mut out_ref, m, k, n);
        super::fused_binary_matmul(&input_data, &w_binary, &mut out_binary, m, k, n);
        // Binary is a lossy approximation; check correlation rather than exact match.
        let mut dot_ref_bin = 0.0f64;
        let mut dot_bin_bin = 0.0f64;
        let mut dot_ref_ref = 0.0f64;
        for i in 0..m * n {
            dot_ref_bin += out_ref[i] as f64 * out_binary[i] as f64;
            dot_bin_bin += out_binary[i] as f64 * out_binary[i] as f64;
            dot_ref_ref += out_ref[i] as f64 * out_ref[i] as f64;
        }
        let cos_sim = dot_ref_bin / (dot_ref_ref.sqrt() * dot_bin_bin.sqrt());
        assert!(
            cos_sim > 0.9,
            "binary cosine similarity too low: {cos_sim}"
        );
    }

    /// Reference W1A1 binary matmul: activations binarized to ±1 signs,
    /// weights dequantized from 1-bit signs × scale.
    fn binary_matmul_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let scale = weight.scales[0];
        let k_bytes = k.div_ceil(8);
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    let byte = weight.data[j * k_bytes + t / 8];
                    let w = if (byte >> (t % 8)) & 1 == 1 {
                        scale
                    } else {
                        -scale
                    };
                    let x = if input[i * k + t] > 0.0 { 1.0 } else { -1.0 };
                    sum += x * w;
                }
                out[i * n + j] = sum;
            }
        }
    }

    #[test]
    fn test_fused_binary_matmul_matches_reference_various_sizes() {
        // Includes k values that are NOT multiples of 8 to exercise the
        // partial-tail-byte path.
        let sizes = vec![
            (8, 8),
            (12, 12),
            (16, 20),
            (31, 13),
            (32, 32),
            (33, 64),
            (64, 64),
            (100, 100),
        ];
        for &(k, n) in &sizes {
            let m = 3;
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
                .collect();
            let input_data: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 - (m * k / 2) as f32) / (m * k) as f32 * 2.0)
                .collect();
            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let w_binary = crate::ternary::binary_quantize(&w_tensor);
            assert_eq!(
                w_binary.data.len(),
                n * k.div_ceil(8),
                "binary data length for k={k}"
            );
            let mut out_ref = vec![0.0f32; m * n];
            let mut out_bin = vec![0.0f32; m * n];
            binary_matmul_ref(&input_data, &w_binary, &mut out_ref, m, k, n);
            super::fused_binary_matmul(&input_data, &w_binary, &mut out_bin, m, k, n);
            for i in 0..m * n {
                let diff = (out_ref[i] - out_bin[i]).abs();
                let tol = out_ref[i].abs().max(1.0) * 1e-4;
                assert!(
                    diff < tol,
                    "binary mismatch at [{i}] (k={k}, n={n}): ref={} bin={} diff={}",
                    out_ref[i],
                    out_bin[i],
                    diff
                );
            }
        }
    }

    #[test]
    fn test_binary_quantize_dequantize_roundtrip() {
        let k = 20;
        let n = 8;
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 2.0)
            .collect();
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let w_binary = crate::ternary::binary_quantize(&w_tensor);
        let deq = crate::ternary::binary_dequantize(&w_binary).as_f32_slice().to_vec();
        let scale = w_binary.scales[0];
        for i in 0..n * k {
            let expected = if weight_data[i] > 0.0 { scale } else { -scale };
            assert!(
                (deq[i] - expected).abs() < 1e-6,
                "roundtrip mismatch at {i}: got {} expected {}",
                deq[i],
                expected
            );
        }
    }

    /// Reference 4-bit grouped matmul: dequantize the packed weights then do a
    /// plain float dot product per output element.
    fn q4_matmul_ref(
        input: &[f32],
        weight: &QuantizedTensor,
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let deq = crate::q4::q4_dequantize(weight);
        let deq_slice = deq.as_f32_slice();
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for t in 0..k {
                    sum += input[i * k + t] * deq_slice[j * k + t];
                }
                out[i * n + j] = sum;
            }
        }
    }

    #[test]
    fn test_fused_q4_matmul_matches_reference() {
        let sizes = vec![
            (8, 4, 2),
            (32, 16, 4),
            (64, 32, 3),
            (128, 64, 2),
        ];
        for &(m, k, n) in &sizes {
            let gs = (k / 2).max(2);
            let weight_data: Vec<f32> = (0..n * k)
                .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 7.0)
                .collect();
            let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
            let wq = crate::q4::quantize_q4_grouped(&w_tensor, gs);

            let input_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 3 % 17) as f32 - 8.0) / 8.0)
                .collect();

            let mut out_fast = vec![0.0f32; m * n];
            let mut out_ref = vec![0.0f32; m * n];
            fused_q4_matmul(&input_data, &wq, &mut out_fast, m, k, n);
            q4_matmul_ref(&input_data, &wq, &mut out_ref, m, k, n);

            for idx in 0..m * n {
                assert!(
                    (out_fast[idx] - out_ref[idx]).abs() < 1e-3,
                    "f32 path mismatch ({m},{k},{n}) idx {idx}: got {} ref {}",
                    out_fast[idx],
                    out_ref[idx]
                );
            }
        }
    }

    #[test]
    fn test_fused_q4_int8_matmul_matches_reference() {
        let m = 4;
        let k = 64;
        let n = 8;
        let gs = 32;
        let weight_data: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 - (n * k / 2) as f32) / (n * k) as f32 * 7.0)
            .collect();
        let w_tensor = Tensor::from_slice(&weight_data, &[n, k]);
        let wq = crate::q4::quantize_q4_grouped(&w_tensor, gs);

        let input_data: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 15.0)
            .collect();

        let mut out_fast = vec![0.0f32; m * n];
        let mut out_ref = vec![0.0f32; m * n];
        fused_q4_int8_matmul(&input_data, &wq, &mut out_fast, m, k, n);
        q4_matmul_ref(&input_data, &wq, &mut out_ref, m, k, n);

        // The int8 activation path introduces some rounding error.
        for idx in 0..m * n {
            let denom = out_ref[idx].abs().max(1.0);
            assert!(
                ((out_fast[idx] - out_ref[idx]).abs() / denom) < 0.05,
                "int8 path mismatch idx {idx}: got {} ref {}",
                out_fast[idx],
                out_ref[idx]
            );
        }
    }
}
