use crate::scheme::{OutlierMap, QuantConfig, QuantizedTensor, ScaleMode};
use bitllm_tensor::Tensor;
use wide::f32x8;

/// Quantize to packed ternary, keeping the top `outlier_frac` fraction of
/// weights (ranked by |w|) exact. Outlier positions stay in the packed data
/// and are corrected at matmul time; see [`OutlierMap`].
///
/// The ternary scale is computed over the **non-outlier** weights: if the
/// outliers defined the scale, a single huge weight would collapse the entire
/// bulk to `±scale` and outlier channels would buy nothing.
pub fn quantize_with_outliers(tensor: &Tensor, outlier_frac: f64) -> QuantizedTensor {
    quantize_grouped_with_outliers(tensor, outlier_frac, 0)
}

/// Quantize to packed ternary with a custom zero-state threshold.
///
/// Weights with `|w| < threshold × scale` are quantized to the ternary zero
/// state.  Use `0.5` for BitNet b1.58-style ternary.
pub fn quantize_with_outliers_and_threshold(
    tensor: &Tensor,
    outlier_frac: f64,
    zero_threshold: f32,
) -> QuantizedTensor {
    quantize_grouped_with_outliers_and_threshold(tensor, outlier_frac, 0, zero_threshold)
}

/// Quantize with the full [`QuantConfig`]: outliers, group size, zero
/// threshold, and scale mode (absmax or BitNet mean-abs).
pub fn quantize_ternary_with_config(tensor: &Tensor, config: &QuantConfig) -> QuantizedTensor {
    quantize_ternary_impl(
        tensor,
        config.outlier_frac,
        config.group_size,
        config.zero_threshold,
        config.scale_mode,
    )
}

/// Group-wise ternary with optional outlier channels.
///
/// With `group_size = 0` this is identical to [`quantize_with_outliers`] (one
/// global scale). With `group_size > 0`, every block of `group_size`
/// consecutive columns along the reduction dim `k` is scaled by its own absmax
/// (outliers excluded), **per output row**, so channel blocks and rows with
/// very different magnitudes no longer collapse to a single `±scale`.
pub fn quantize_grouped_with_outliers(
    tensor: &Tensor,
    outlier_frac: f64,
    group_size: usize,
) -> QuantizedTensor {
    quantize_ternary_impl(tensor, outlier_frac, group_size, 0.0, ScaleMode::AbsMax)
}

/// Group-wise ternary with optional outlier channels and a zero-state threshold.
///
/// With `group_size = 0` this uses a single global scale.
/// With `group_size > 0`, every block of `group_size` consecutive columns
/// along the reduction dim `k` is scaled by its own absmax (outliers excluded).
///
/// Weights with `|w| < zero_threshold × scale` are quantized to 0.
pub fn quantize_grouped_with_outliers_and_threshold(
    tensor: &Tensor,
    outlier_frac: f64,
    group_size: usize,
    zero_threshold: f32,
) -> QuantizedTensor {
    quantize_ternary_impl(
        tensor,
        outlier_frac,
        group_size,
        zero_threshold,
        ScaleMode::AbsMax,
    )
}

/// Group-wise ternary honoring zero threshold **and** scale mode.
pub fn quantize_grouped_with_outliers_threshold_and_scale(
    tensor: &Tensor,
    outlier_frac: f64,
    group_size: usize,
    zero_threshold: f32,
    scale_mode: ScaleMode,
) -> QuantizedTensor {
    quantize_ternary_impl(tensor, outlier_frac, group_size, zero_threshold, scale_mode)
}

fn quantize_ternary_impl(
    tensor: &Tensor,
    outlier_frac: f64,
    group_size: usize,
    zero_threshold: f32,
    scale_mode: ScaleMode,
) -> QuantizedTensor {
    assert!(
        group_size == 0 || group_size.is_multiple_of(4),
        "group_size must be 0 or a multiple of 4 (got {group_size})"
    );

    let src = tensor.to_f32();
    let n = src.num_elements();
    let k = if tensor.shape().len() >= 2 {
        tensor.shape()[1]
    } else {
        1
    };
    let num_groups = if group_size == 0 {
        1
    } else {
        k.div_ceil(group_size)
    };
    let use_chunk_major = tensor.shape().len() >= 2;
    let num_neurons = n / k;
    let src_slice = src.as_f32_slice();

    let outliers = select_outliers(&src, n, outlier_frac);

    // Grouped 2-D tensors use one scale per (output row, group), indexed
    // `row * num_groups + g`. Sharing one scale across all output rows (the
    // old layout) is too coarse: rows with smaller weights get crushed by the
    // largest row's absmax. A `group_size` of 0 keeps the legacy single global
    // scale, and 1-D tensors keep the shared-per-group layout.
    let per_row = group_size > 0 && use_chunk_major;
    let mut scales = if per_row {
        vec![0.0f32; num_neurons * num_groups]
    } else {
        Vec::with_capacity(num_groups)
    };

    if per_row {
        if let Some(ref o) = outliers {
            let mut excluded = vec![false; n];
            for &idx in &o.indices {
                excluded[idx as usize] = true;
            }
            for row in 0..num_neurons {
                for g in 0..num_groups {
                    let lo = g * group_size;
                    let hi = (lo + group_size).min(k);
                    scales[row * num_groups + g] = reduce_scale_excluding(
                        src_slice,
                        row * k,
                        lo,
                        hi,
                        Some(&excluded),
                        scale_mode,
                    );
                }
            }
        } else {
            for row in 0..num_neurons {
                for g in 0..num_groups {
                    let lo = g * group_size;
                    let hi = (lo + group_size).min(k);
                    scales[row * num_groups + g] =
                        reduce_scale(&src_slice[row * k + lo..row * k + hi], scale_mode);
                }
            }
        }
    } else {
        for g in 0..num_groups {
            let (lo, hi) = if group_size == 0 {
                (0, k)
            } else {
                let lo = g * group_size;
                let hi = (lo + group_size).min(k);
                (lo, hi)
            };
            let scale =
                find_scale_excluding_range(&src, n, k, lo, hi, outliers.as_ref(), scale_mode);
            scales.push(scale);
        }
    }

    // True ternary: 2 bits per weight, 4 weights per byte.
    // Bit layout per weight: bit 0 = sign (1=positive, 0=negative),
    //                        bit 1 = zero  (1=zero, 0=non-zero).
    let k_quads = k.div_ceil(4);
    let data_len = if use_chunk_major {
        num_neurons * k_quads
    } else {
        n.div_ceil(4)
    };
    let mut data = vec![0u8; data_len];
    if use_chunk_major {
        if group_size == 0 {
            let scale = scales[0];
            let inv_scale = if scale == 0.0 { 1.0 } else { 1.0 / scale };
            let thresh = zero_threshold;
            for (i, &v) in src_slice.iter().enumerate() {
                let j = i / k;
                let t = i % k;
                let q = t / 4;
                let pos = t % 4;
                let byte_idx = q * num_neurons + j;
                let normalized = v * inv_scale;
                if normalized.abs() < thresh {
                    data[byte_idx] |= 1 << (2 * pos + 1);
                } else if normalized > 0.0 {
                    data[byte_idx] |= 1 << (2 * pos);
                }
            }
        } else {
            for (i, &v) in src_slice.iter().enumerate().take(n) {
                let col = i % k;
                let g = col.checked_div(group_size).unwrap_or(0);
                let j = i / k;
                let scale = scales[j * num_groups + g];
                let inv_scale = if scale == 0.0 { 1.0 } else { 1.0 / scale };
                let q = col / 4;
                let pos = col % 4;
                let byte_idx = q * num_neurons + j;
                let normalized = v * inv_scale;
                if normalized.abs() < zero_threshold {
                    data[byte_idx] |= 1 << (2 * pos + 1);
                } else if normalized > 0.0 {
                    data[byte_idx] |= 1 << (2 * pos);
                }
            }
        }
    } else {
        if group_size == 0 {
            let scale = scales[0];
            let inv_scale = if scale == 0.0 { 1.0 } else { 1.0 / scale };
            for (i, &v) in src_slice.iter().enumerate() {
                let q = i / 4;
                let pos = i % 4;
                let normalized = v * inv_scale;
                if normalized.abs() < zero_threshold {
                    data[q] |= 1 << (2 * pos + 1);
                } else if normalized > 0.0 {
                    data[q] |= 1 << (2 * pos);
                }
            }
        } else {
            for (i, &v) in src_slice.iter().enumerate().take(n) {
                let col = i % k;
                let g = col.checked_div(group_size).unwrap_or(0);
                let scale = scales[g];
                let inv_scale = if scale == 0.0 { 1.0 } else { 1.0 / scale };
                let q = i / 4;
                let pos = i % 4;
                let normalized = v * inv_scale;
                if normalized.abs() < zero_threshold {
                    data[q] |= 1 << (2 * pos + 1);
                } else if normalized > 0.0 {
                    data[q] |= 1 << (2 * pos);
                }
            }
        }
    }

    let config = if group_size == 0 {
        let mut c = QuantConfig::ternary_with_outliers(outlier_frac);
        c.zero_threshold = zero_threshold;
        c.scale_mode = scale_mode;
        c
    } else {
        let mut c = QuantConfig::ternary_grouped_with_outliers(outlier_frac, group_size);
        c.zero_threshold = zero_threshold;
        c.scale_mode = scale_mode;
        c
    };

    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales,
        config,
        outliers,
        lut_packed: None,
    }
}

/// Look up the ternary scale for output row `row`, group `g`.
///
/// Current grouped tensors store one scale per output row per group
/// (`len == num_neurons * num_groups`). Tensors produced by the older layout
/// stored a single scale per group (`len == num_groups`); support both so
/// pre-existing packed weights still dequantize and matmul correctly. A
/// `num_groups` of 1 also covers the legacy global (single-scale) and
/// per-neuron layouts.
#[inline]
pub(crate) fn ternary_group_scale(scales: &[f32], num_groups: usize, row: usize, g: usize) -> f32 {
    if scales.len() == num_groups {
        scales[g]
    } else {
        scales[row * num_groups + g]
    }
}

/// Ternary quantization with one scale per output neuron (row), instead of a
/// single global scale or per-input-group scales.
///
/// For a `[n, k]` weight, each output row `j` gets its own scale
/// `scales[j] = max_k |w[j][k]|` (excluding outliers). This is ideal for
/// wide output matrices (e.g. the `lm_head` `[vocab, k]` readout) where the
/// magnitude varies strongly per output logit and a shared scale across all
/// `n` outputs is far too coarse. Kernel cost is identical to the single-scale
/// path: the un-scaled ternary dot is accumulated first, then multiplied by
/// `scales[j]` per neuron.
#[allow(clippy::too_many_arguments)]
pub fn quantize_per_neuron_with_threshold(
    tensor: &Tensor,
    outlier_frac: f64,
    zero_threshold: f32,
) -> QuantizedTensor {
    quantize_per_neuron_with_threshold_and_scale(
        tensor,
        outlier_frac,
        zero_threshold,
        ScaleMode::AbsMax,
    )
}

/// Per-neuron ternary with a configurable zero threshold and scale mode.
pub fn quantize_per_neuron_with_threshold_and_scale(
    tensor: &Tensor,
    outlier_frac: f64,
    zero_threshold: f32,
    scale_mode: ScaleMode,
) -> QuantizedTensor {
    let src = tensor.to_f32();
    let n = src.num_elements();
    let k = if tensor.shape().len() >= 2 {
        tensor.shape()[1]
    } else {
        1
    };
    let num_neurons = n / k;
    let src_slice = src.as_f32_slice();

    // One scale per output row over that row excluding outliers.
    let outliers = select_outliers(&src, n, outlier_frac);
    let excluded = outliers.as_ref().map(|o| {
        let mut mask = vec![false; n];
        for &idx in &o.indices {
            mask[idx as usize] = true;
        }
        mask
    });
    let mut scales = Vec::with_capacity(num_neurons);
    for j in 0..num_neurons {
        scales.push(reduce_scale_excluding(
            src_slice,
            j * k,
            0,
            k,
            excluded.as_deref(),
            scale_mode,
        ));
    }

    // Pack 2-bit ternary per neuron using each neuron's own scale.
    let k_quads = k.div_ceil(4);
    let data_len = num_neurons * k_quads;
    let mut data = vec![0u8; data_len];
    for j in 0..num_neurons {
        let s = scales[j];
        let inv_scale = if s == 0.0 { 1.0 } else { 1.0 / s };
        for t in 0..k {
            let q = t / 4;
            let pos = t % 4;
            let byte_idx = q * num_neurons + j;
            let v = src_slice[j * k + t];
            let normalized = v * inv_scale;
            if normalized.abs() < zero_threshold {
                data[byte_idx] |= 1 << (2 * pos + 1);
            } else if normalized > 0.0 {
                data[byte_idx] |= 1 << (2 * pos);
            }
        }
    }

    let mut c = QuantConfig::ternary_with_outliers(outlier_frac);
    c.zero_threshold = zero_threshold;
    c.scale_mode = scale_mode;
    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales,
        config: c,
        outliers,
        lut_packed: None,
    }
}

/// Top-`frac` flat indices by |w| (ties broken by index, deterministic).
fn select_outliers(src: &Tensor, n: usize, frac: f64) -> Option<OutlierMap> {
    if frac <= 0.0 {
        return None;
    }
    let count = ((frac * n as f64).ceil() as usize).min(n);
    if count == 0 {
        return None;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let ab = src.get_flat_f32(a).abs();
        let bb = src.get_flat_f32(b).abs();
        bb.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut indices = Vec::with_capacity(count);
    let mut values = Vec::with_capacity(count);
    for &i in order.iter().take(count) {
        indices.push(i as u32);
        values.push(src.get_flat_f32(i));
    }

    Some(OutlierMap { indices, values })
}

pub fn ternary_quantize(tensor: &Tensor) -> QuantizedTensor {
    quantize_with_outliers(tensor, 0.0)
}

/// Quantize a float tensor directly to 1-bit binary.
pub fn binary_quantize(tensor: &Tensor) -> QuantizedTensor {
    let src = tensor.to_f32();
    let n = src.num_elements();
    let k = if tensor.shape().len() >= 2 {
        tensor.shape()[1]
    } else {
        1
    };
    let num_neurons = n / k;
    let k_bytes = k.div_ceil(8);
    let scale = find_absmax_excluding_range(&src, n, k, 0, k, None);
    let src_slice = src.as_f32_slice();

    let mut data = vec![0u8; num_neurons * k_bytes];
    for (i, &v) in src_slice.iter().enumerate().take(n) {
        let j = i / k;
        let t = i % k;
        let byte_idx = t / 8;
        let bit_pos = t % 8;
        if v > 0.0 {
            data[j * k_bytes + byte_idx] |= 1 << bit_pos;
        }
    }

    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales: vec![scale],
        config: QuantConfig::binary(),
        outliers: None,
        lut_packed: None,
    }
}

/// 1-bit binary quantization with one scale per output neuron (row).
///
/// The sign of each weight is unchanged from [`binary_quantize`]; only the
/// per-neuron scale is stored so each output row is rescaled independently at
/// matmul time. Useful for wide readouts like the `lm_head`.
pub fn binary_quantize_per_neuron(tensor: &Tensor) -> QuantizedTensor {
    let src = tensor.to_f32();
    let n = src.num_elements();
    let k = if tensor.shape().len() >= 2 {
        tensor.shape()[1]
    } else {
        1
    };
    let num_neurons = n / k;
    let k_bytes = k.div_ceil(8);
    let src_slice = src.as_f32_slice();

    let mut data = vec![0u8; num_neurons * k_bytes];
    for (i, &v) in src_slice.iter().enumerate().take(n) {
        let j = i / k;
        let t = i % k;
        let byte_idx = t / 8;
        let bit_pos = t % 8;
        if v > 0.0 {
            data[j * k_bytes + byte_idx] |= 1 << bit_pos;
        }
    }

    let mut scales = Vec::with_capacity(num_neurons);
    for j in 0..num_neurons {
        let row = &src_slice[j * k..(j + 1) * k];
        let mut m = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > m {
                m = a;
            }
        }
        scales.push(m);
    }

    QuantizedTensor {
        data: data.into(),
        shape: tensor.shape().to_vec(),
        scales,
        config: QuantConfig::binary(),
        outliers: None,
        lut_packed: None,
    }
}

pub fn ternary_dequantize(qtensor: &QuantizedTensor) -> Tensor {
    if qtensor.config.scheme == crate::scheme::QuantScheme::Binary {
        return binary_dequantize(qtensor);
    }
    if qtensor.config.scheme == crate::scheme::QuantScheme::Q4 {
        return crate::q4::q4_dequantize(qtensor);
    }
    let data_cow = qtensor.canonical_data();
    let raw_bytes: &[u8] = data_cow.as_ref();
    let n = qtensor.num_elements();
    let k = if qtensor.shape.len() >= 2 {
        qtensor.shape[1]
    } else {
        1
    };
    let use_chunk_major = qtensor.shape.len() >= 2;
    let num_neurons = n / k;
    let mut result = Tensor::new(&qtensor.shape, bitllm_tensor::DType::F32);
    let out_slice = result.as_f32_slice_mut();

    if qtensor.config.group_size == 0 {
        // Per-neuron tensors store one scale per output row (`len == n`) with
        // `group_size == 0`. Legacy tensors store a single global scale.
        let per_neuron =
            use_chunk_major && qtensor.scales.len() == num_neurons && qtensor.scales.len() != 1;
        if use_chunk_major {
            for (i, slot) in out_slice.iter_mut().enumerate().take(n) {
                let j = i / k;
                let t = i % k;
                let q = t / 4;
                let pos = t % 4;
                let scale = if per_neuron {
                    qtensor.scales[j]
                } else {
                    qtensor.scales[0]
                };
                let byte = raw_bytes[q * num_neurons + j];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                *slot = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
            }
        } else {
            let scale = qtensor.scales[0];
            for (i, slot) in out_slice.iter_mut().enumerate().take(n) {
                let q = i / 4;
                let pos = i % 4;
                let byte = raw_bytes[q];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                *slot = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
            }
        }
    } else {
        let group_size = qtensor.config.group_size;
        let num_groups = k.div_ceil(group_size);
        if use_chunk_major {
            for (i, slot) in out_slice.iter_mut().enumerate().take(n) {
                let j = i / k;
                let col = i % k;
                let g = col / group_size;
                let scale = ternary_group_scale(&qtensor.scales, num_groups, j, g);
                let q = col / 4;
                let pos = col % 4;
                let byte = raw_bytes[q * num_neurons + j];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                *slot = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
            }
        } else {
            for (i, slot) in out_slice.iter_mut().enumerate().take(n) {
                let col = i % k;
                let g = col / group_size;
                let scale = ternary_group_scale(&qtensor.scales, num_groups, 0, g);
                let q = i / 4;
                let pos = i % 4;
                let byte = raw_bytes[q];
                let sign_bit = (byte >> (2 * pos)) & 1;
                let zero_bit = (byte >> (2 * pos + 1)) & 1;
                *slot = if zero_bit == 1 {
                    0.0
                } else if sign_bit == 1 {
                    scale
                } else {
                    -scale
                };
            }
        }
    }

    if let Some(ref outliers) = qtensor.outliers {
        for (&idx, &value) in outliers.indices.iter().zip(outliers.values.iter()) {
            out_slice[idx as usize] = value;
        }
    }

    result
}

/// Dequantize 1-bit binary tensor back to f32.
pub fn binary_dequantize(qtensor: &QuantizedTensor) -> Tensor {
    let n = qtensor.num_elements();
    let k = if qtensor.shape.len() >= 2 {
        qtensor.shape[1]
    } else {
        1
    };
    let num_neurons = n / k.max(1);
    let per_neuron = qtensor.scales.len() == num_neurons && qtensor.scales.len() != 1;
    let k_bytes = k.div_ceil(8);
    let mut result = Tensor::new(&qtensor.shape, bitllm_tensor::DType::F32);
    let out_slice = result.as_f32_slice_mut();

    for (i, out) in out_slice.iter_mut().enumerate().take(n) {
        let j = i / k;
        let t = i % k;
        let byte_idx = t / 8;
        let bit_pos = t % 8;
        let byte = qtensor.data[j * k_bytes + byte_idx];
        let bit = (byte >> bit_pos) & 1;
        let scale = if per_neuron {
            qtensor.scales[j]
        } else {
            qtensor.scales[0]
        };
        *out = if bit == 1 { scale } else { -scale };
    }

    result
}

/// Absmax over flat positions in column range `[lo, hi)` of a row-major
/// `[n/k, k]` tensor, **except** the outlier indices.
fn find_absmax_excluding_range(
    tensor: &Tensor,
    n: usize,
    k: usize,
    lo: usize,
    hi: usize,
    outliers: Option<&OutlierMap>,
) -> f32 {
    let data = tensor.as_f32_slice();
    let num_rows = n / k.max(1);

    match outliers {
        None => {
            // Fast path: no exclusions, use SIMD per row
            let mut max_val = 0.0f32;
            for row in 0..num_rows {
                let start = row * k + lo;
                let end = row * k + hi;
                let row_max = simd_absmax(&data[start..end]);
                if row_max > max_val {
                    max_val = row_max;
                }
            }
            max_val
        }
        Some(o) => {
            // Slow path: need to check exclusions
            let mut excluded = vec![false; n];
            for &idx in &o.indices {
                excluded[idx as usize] = true;
            }

            let mut max_val = 0.0f32;
            for row in 0..num_rows {
                for col in lo..hi {
                    let i = row * k + col;
                    if excluded[i] {
                        continue;
                    }
                    let v = data[i].abs();
                    if v > max_val {
                        max_val = v;
                    }
                }
            }
            max_val
        }
    }
}

/// SIMD-accelerated absmax over a contiguous slice of f32 values.
/// Uses AVX2/NEON when available via the `wide` crate.
#[inline]
fn simd_absmax(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    let mut max_vec = f32x8::splat(0.0);
    let (chunks, remainder) = data.as_chunks::<8>();

    for chunk in chunks {
        let vec = f32x8::from(*chunk);
        max_vec = max_vec.max(vec.abs());
    }

    // Extract and find max from the SIMD vector
    let arr: [f32; 8] = max_vec.into();
    let mut max_val = arr[0];
    for &v in &arr[1..] {
        if v > max_val {
            max_val = v;
        }
    }

    // Handle remainder
    for &v in remainder {
        let abs_v = v.abs();
        if abs_v > max_val {
            max_val = abs_v;
        }
    }

    max_val
}

/// Reduce `|w|` over a contiguous slice according to [`ScaleMode`].
#[inline]
fn reduce_scale(data: &[f32], mode: ScaleMode) -> f32 {
    match mode {
        ScaleMode::AbsMax => simd_absmax(data),
        ScaleMode::MeanAbs => {
            if data.is_empty() {
                0.0
            } else {
                data.iter().map(|v| v.abs()).sum::<f32>() / data.len() as f32
            }
        }
    }
}

/// Reduce `|w|` over columns `[lo, hi)` of one row, optionally skipping outliers.
fn reduce_scale_excluding(
    data: &[f32],
    row_start: usize,
    lo: usize,
    hi: usize,
    excluded: Option<&[bool]>,
    mode: ScaleMode,
) -> f32 {
    match excluded {
        None => reduce_scale(&data[row_start + lo..row_start + hi], mode),
        Some(mask) => {
            let mut max_val = 0.0f32;
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for col in lo..hi {
                let i = row_start + col;
                if mask[i] {
                    continue;
                }
                let a = data[i].abs();
                match mode {
                    ScaleMode::AbsMax => {
                        if a > max_val {
                            max_val = a;
                        }
                    }
                    ScaleMode::MeanAbs => {
                        sum += a;
                        count += 1;
                    }
                }
            }
            match mode {
                ScaleMode::AbsMax => max_val,
                ScaleMode::MeanAbs => {
                    if count == 0 {
                        0.0
                    } else {
                        sum / count as f32
                    }
                }
            }
        }
    }
}

/// Scale over flat positions in column range `[lo, hi)` of a row-major
/// `[n/k, k]` tensor, **except** the outlier indices.
fn find_scale_excluding_range(
    tensor: &Tensor,
    n: usize,
    k: usize,
    lo: usize,
    hi: usize,
    outliers: Option<&OutlierMap>,
    mode: ScaleMode,
) -> f32 {
    let data = tensor.as_f32_slice();
    let num_rows = n / k.max(1);

    match (outliers, mode) {
        (None, ScaleMode::AbsMax) => {
            let mut max_val = 0.0f32;
            for row in 0..num_rows {
                let start = row * k + lo;
                let end = row * k + hi;
                let row_max = simd_absmax(&data[start..end]);
                if row_max > max_val {
                    max_val = row_max;
                }
            }
            max_val
        }
        (None, ScaleMode::MeanAbs) => {
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for row in 0..num_rows {
                for col in lo..hi {
                    sum += data[row * k + col].abs();
                    count += 1;
                }
            }
            if count == 0 {
                0.0
            } else {
                sum / count as f32
            }
        }
        (Some(o), _) => {
            let mut excluded = vec![false; n];
            for &idx in &o.indices {
                excluded[idx as usize] = true;
            }
            let mut max_val = 0.0f32;
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for row in 0..num_rows {
                for col in lo..hi {
                    let i = row * k + col;
                    if excluded[i] {
                        continue;
                    }
                    let v = data[i].abs();
                    match mode {
                        ScaleMode::AbsMax => {
                            if v > max_val {
                                max_val = v;
                            }
                        }
                        ScaleMode::MeanAbs => {
                            sum += v;
                            count += 1;
                        }
                    }
                }
            }
            match mode {
                ScaleMode::AbsMax => max_val,
                ScaleMode::MeanAbs => {
                    if count == 0 {
                        0.0
                    } else {
                        sum / count as f32
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_roundtrip() {
        let data = [0.8f32, -0.9, 0.1, -0.6, 0.3, -0.2, 0.7, -0.5];
        let t = Tensor::from_slice(&data, &[8]);
        let qt = ternary_quantize(&t);
        let reconstructed = ternary_dequantize(&qt);

        let scale = qt.scales[0];

        for (i, &orig) in data.iter().enumerate() {
            let recon = reconstructed.get_flat_f32(i);
            if orig > 0.0 {
                assert!(recon > 0.0, "expected positive at {}: got {}", i, recon);
                assert!(
                    (recon - scale).abs() < 0.01,
                    "expected +scale at {}: got {}",
                    i,
                    recon
                );
            } else {
                assert!(recon < 0.0, "expected negative at {}: got {}", i, recon);
                assert!(
                    (recon + scale).abs() < 0.01,
                    "expected -scale at {}: got {}",
                    i,
                    recon
                );
            }
        }
    }

    #[test]
    fn test_ternary_compression() {
        let data: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 512.0).collect();
        let t = Tensor::from_slice(&data, &[1024]);
        let qt = ternary_quantize(&t);
        assert!(
            qt.compression_ratio() > 4.0,
            "ternary should compress > 4x, got {}",
            qt.compression_ratio()
        );
    }

    #[test]
    fn test_ternary_all_positive() {
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = ternary_quantize(&t);
        let reconstructed = ternary_dequantize(&qt);
        for i in 0..4 {
            assert!(reconstructed.get_flat_f32(i) > 0.0);
        }
    }

    #[test]
    fn test_ternary_all_negative() {
        let data = [-1.0f32, -2.0, -3.0, -4.0];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = ternary_quantize(&t);
        let reconstructed = ternary_dequantize(&qt);
        for i in 0..4 {
            assert!(reconstructed.get_flat_f32(i) < 0.0);
        }
    }

    #[test]
    fn test_ternary_zero_state_with_threshold() {
        // With threshold=0.5, small weights become zero.
        let data = [1.0f32, 0.1, -0.1, -1.0];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = quantize_with_outliers_and_threshold(&t, 0.0, 0.5);
        let reconstructed = ternary_dequantize(&qt);

        // scale = max(|w|) = 1.0
        // |0.1| < 0.5 * 1.0 → 0
        // |-0.1| < 0.5 * 1.0 → 0
        assert_eq!(reconstructed.get_flat_f32(0), 1.0);
        assert_eq!(reconstructed.get_flat_f32(1), 0.0);
        assert_eq!(reconstructed.get_flat_f32(2), 0.0);
        assert_eq!(reconstructed.get_flat_f32(3), -1.0);
    }

    #[test]
    fn test_ternary_zero_state_sparse() {
        // Verify that threshold=0.5 produces genuine zeros.
        let data = [0.5f32, 0.3, 0.1, -0.1, -0.3, -0.5];
        let t = Tensor::from_slice(&data, &[6]);
        let qt = quantize_with_outliers_and_threshold(&t, 0.0, 0.5);
        let reconstructed = ternary_dequantize(&qt);

        let zeros: Vec<bool> = (0..6)
            .map(|i| reconstructed.get_flat_f32(i).abs() < 1e-6)
            .collect();
        // |0.3| < 0.5 * 0.5 = 0.25? No (0.3 > 0.25).
        // |0.1| < 0.25? Yes.
        assert_eq!(zeros, vec![false, false, true, true, false, false]);
    }

    #[test]
    fn test_ternary_2bit_packing_layout() {
        // Verify the 2-bit packing layout directly.
        let data = [1.0f32, -1.0, 0.0, 0.5];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = quantize_with_outliers_and_threshold(&t, 0.0, 0.5);

        // scale = max(|w|) = 1.0
        // 0.0 → zero state (zero_bit=1)
        // 0.5 → positive (sign_bit=1, zero_bit=0)
        // Expected byte: [sign0=1, zero0=0, sign1=0, zero1=0, sign2=0, zero2=1, sign3=1, zero3=0]
        //              = bit pattern: 0b01_00_00_01 = 0x41
        let byte = qt.data[0];
        // bit 0 (sign0) = 1, bit 1 (zero0) = 0 → positive
        assert_eq!(byte & 1, 1);
        assert_eq!((byte >> 1) & 1, 0);
        // bit 2 (sign1) = 0, bit 3 (zero1) = 0 → negative
        assert_eq!((byte >> 2) & 1, 0);
        assert_eq!((byte >> 3) & 1, 0);
        // bit 4 (sign2) = 0, bit 5 (zero2) = 1 → zero
        assert_eq!((byte >> 4) & 1, 0);
        assert_eq!((byte >> 5) & 1, 1);
        // bit 6 (sign3) = 1, bit 7 (zero3) = 0 → positive
        assert_eq!((byte >> 6) & 1, 1);
        assert_eq!((byte >> 7) & 1, 0);

        let reconstructed = ternary_dequantize(&qt);
        assert_eq!(reconstructed.get_flat_f32(0), 1.0);
        assert_eq!(reconstructed.get_flat_f32(1), -1.0);
        assert_eq!(reconstructed.get_flat_f32(2), 0.0);
        assert_eq!(reconstructed.get_flat_f32(3), 1.0);
    }

    #[test]
    fn test_outlier_roundtrip_reconstructs_exact_values() {
        // 8 weights: the top 25% (2 largest |w|) must round-trip exactly.
        let data = [0.5f32, -0.6, 0.1, -0.2, 0.3, -0.1, 7.0, -9.0];
        let t = Tensor::from_slice(&data, &[8]);
        let qt = quantize_with_outliers(&t, 0.25);
        let reconstructed = ternary_dequantize(&qt);

        // Outlier indices (by |w|): 7 (-9.0), 6 (7.0).
        let outliers = qt.outliers.as_ref().expect("expected outliers");
        assert_eq!(outliers.indices, vec![7, 6]);
        assert_eq!(outliers.values, vec![-9.0, 7.0]);
        assert_eq!(reconstructed.get_flat_f32(7), -9.0);
        assert_eq!(reconstructed.get_flat_f32(6), 7.0);

        // Non-outliers reconstruct to ±scale, where scale is the bulk absmax
        // (outliers excluded): max(0.5, 0.6, 0.1, 0.2, 0.3, 0.1) = 0.6.
        assert_eq!(qt.scales[0], 0.6);
        for (i, &d) in data.iter().enumerate().take(6) {
            let expected = if d > 0.0 { 0.6 } else { -0.6 };
            assert_eq!(reconstructed.get_flat_f32(i), expected);
        }
    }

    #[test]
    fn test_outlier_count_matches_frac() {
        let data: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) * 0.1).collect();
        let t = Tensor::from_slice(&data, &[100]);

        let none = quantize_with_outliers(&t, 0.0);
        assert!(none.outliers.is_none());

        let one_percent = quantize_with_outliers(&t, 0.01);
        assert_eq!(one_percent.outliers.as_ref().unwrap().indices.len(), 1);

        let ten_percent = quantize_with_outliers(&t, 0.1);
        assert_eq!(ten_percent.outliers.as_ref().unwrap().indices.len(), 10);
    }

    #[test]
    fn test_outlier_compression_ratio_stays_high() {
        // Asymptotically, 1% outliers add 8 bytes each: packed data n/4 bytes
        // plus 0.08n bytes of outliers → ~7.7x. A large matrix avoids the
        // per-tensor scale dominating the ratio.
        let data: Vec<f32> = (0..8192).map(|i| (i as f32 - 4096.0) / 4096.0).collect();
        let t = Tensor::from_slice(&data, &[8192]);
        let qt = quantize_with_outliers(&t, 0.01);
        assert!(
            qt.compression_ratio() > 5.0,
            "1% outliers should keep >5x compression, got {}",
            qt.compression_ratio()
        );
    }

    #[test]
    fn test_grouped_quantize_roundtrip() {
        // 2-D tensor [2, 64] with two magnitude bands: first 32 cols ~10x
        // larger than last 32 cols. Grouped quantize with gs=32 should give
        // two scales reflecting each band, and dequantize should reconstruct
        // to ±scale per group.
        let mut data = Vec::with_capacity(128);
        for _row in 0..2 {
            for col in 0..32 {
                data.push((col as f32 - 16.0) * 0.5);
            }
            for col in 0..32 {
                data.push((col as f32 - 16.0) * 0.05);
            }
        }
        let t = Tensor::from_slice(&data, &[2, 64]);
        let qt = quantize_grouped_with_outliers(&t, 0.0, 32);
        // One scale per output row per group: 2 rows × 2 groups.
        assert_eq!(qt.scales.len(), 4);
        for row in 0..2 {
            assert!(
                qt.scales[row * 2] > 5.0 * qt.scales[row * 2 + 1],
                "row {row}: group 0 should be much larger"
            );
        }

        let reconstructed = ternary_dequantize(&qt);
        for (i, &orig) in data.iter().enumerate() {
            let row = i / 64;
            let col = i % 64;
            let g = col / 32;
            let scale = qt.scales[row * 2 + g];
            let recon = reconstructed.get_flat_f32(i);
            if orig > 0.0 {
                assert!(recon > 0.0, "expected positive at {}: got {}", i, recon);
                assert!(
                    (recon - scale).abs() < 0.01,
                    "expected +scale at {}: got {}",
                    i,
                    recon
                );
            } else {
                assert!(recon < 0.0, "expected negative at {}: got {}", i, recon);
                assert!(
                    (recon + scale).abs() < 0.01,
                    "expected -scale at {}: got {}",
                    i,
                    recon
                );
            }
        }
    }

    #[test]
    fn test_grouped_scales_are_per_output_row() {
        // Row 0 is ~10x larger than row 1 within every group. Per-row scales
        // must track each row independently; a shared scale would crush row 1.
        let k = 8;
        let gs = 4;
        let mut data = Vec::with_capacity(16);
        data.extend([8.0f32, -8.0, 4.0, -4.0, 0.8, -0.8, 0.4, -0.4]);
        data.extend([0.8f32, -0.8, 0.4, -0.4, 0.08, -0.08, 0.04, -0.04]);
        let t = Tensor::from_slice(&data, &[2, k]);
        let qt = quantize_grouped_with_outliers(&t, 0.0, gs);

        assert_eq!(qt.scales.len(), 2 * k.div_ceil(gs));
        // Row 0 group 0 = 8, row 0 group 1 = 0.8; row 1 group 0 = 0.8,
        // row 1 group 1 = 0.08.
        assert!((qt.scales[0] - 8.0).abs() < 1e-6);
        assert!((qt.scales[1] - 0.8).abs() < 1e-6);
        assert!((qt.scales[2] - 0.8).abs() < 1e-6);
        assert!((qt.scales[3] - 0.08).abs() < 1e-6);

        let reconstructed = ternary_dequantize(&qt);
        // Each row's first group reconstructs to its own ±scale.
        assert!((reconstructed.get_flat_f32(0) - 8.0).abs() < 1e-6);
        assert!((reconstructed.get_flat_f32(4) - 0.8).abs() < 1e-6);
        assert!((reconstructed.get_flat_f32(8) - 0.8).abs() < 1e-6);
        assert!((reconstructed.get_flat_f32(12) - 0.08).abs() < 1e-6);
    }

    #[test]
    fn test_zero_threshold_zero_produces_no_zeros() {
        // With zero_threshold=0.0 (default), no weight should be quantized to zero.
        let data = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6];
        let t = Tensor::from_slice(&data, &[6]);
        let qt = quantize_with_outliers_and_threshold(&t, 0.0, 0.0);
        let reconstructed = ternary_dequantize(&qt);
        for i in 0..6 {
            let v = reconstructed.get_flat_f32(i);
            assert!(
                v.abs() > 0.5,
                "threshold=0: index {} should be ±scale, got {}",
                i,
                v
            );
        }
    }

    #[test]
    fn test_zero_threshold_boundary_values() {
        // Weights exactly at threshold×scale should NOT be zero (strict <).
        // Weights just below should be zero.
        let data = [1.0f32, 0.5, 0.49, 0.0]; // scale = 1.0
        let t = Tensor::from_slice(&data, &[4]);
        let qt = quantize_with_outliers_and_threshold(&t, 0.0, 0.5);
        let reconstructed = ternary_dequantize(&qt);

        // 1.0: |1.0/1.0| = 1.0 >= 0.5 → positive
        assert!(reconstructed.get_flat_f32(0) > 0.0);
        // 0.5: |0.5/1.0| = 0.5 >= 0.5 → positive (strict < test)
        assert!(reconstructed.get_flat_f32(1) > 0.0);
        // 0.49: |0.49/1.0| = 0.49 < 0.5 → zero
        assert!(reconstructed.get_flat_f32(2).abs() < 1e-6);
        // 0.0: always zero
        assert!(reconstructed.get_flat_f32(3).abs() < 1e-6);
    }

    #[test]
    fn test_zero_threshold_sparsity_increases_with_threshold() {
        // Higher threshold should produce more zeros.
        let data = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let t = Tensor::from_slice(&data, &[8]);

        let count_zeros = |thresh: f32| -> usize {
            let qt = quantize_with_outliers_and_threshold(&t, 0.0, thresh);
            let r = ternary_dequantize(&qt);
            (0..8).filter(|&i| r.get_flat_f32(i).abs() < 1e-6).count()
        };

        let zeros_0 = count_zeros(0.0);
        let zeros_25 = count_zeros(0.25);
        let zeros_50 = count_zeros(0.5);
        let zeros_75 = count_zeros(0.75);

        assert_eq!(zeros_0, 0, "threshold=0: no zeros");
        assert!(
            zeros_25 < zeros_50,
            "threshold=0.25 ({}) should have fewer zeros than 0.5 ({})",
            zeros_25,
            zeros_50
        );
        assert!(
            zeros_50 < zeros_75,
            "threshold=0.5 ({}) should have fewer zeros than 0.75 ({})",
            zeros_50,
            zeros_75
        );
    }

    #[test]
    fn test_zero_threshold_config_stores_value() {
        let cfg = QuantConfig::ternary_with_threshold(0.5);
        assert_eq!(cfg.zero_threshold, 0.5);

        let cfg2 = QuantConfig::ternary();
        assert_eq!(cfg2.zero_threshold, 0.0);
    }

    #[test]
    fn test_zero_threshold_grouped_respects_groups() {
        // Two groups with different scales. Threshold should apply per-group
        // relative to each group's own scale.
        let mut data = Vec::with_capacity(16);
        // Group 0: values around 10.0 (scale ~10)
        for i in 0..4 {
            data.push(i as f32 + 1.0); // 1, 2, 3, 4
        }
        // Group 1: values around 0.1 (scale ~0.1)
        for i in 0..4 {
            data.push((i as f32 + 1.0) * 0.01); // 0.01, 0.02, 0.03, 0.04
        }
        // Second row same pattern
        for i in 0..4 {
            data.push(i as f32 + 1.0);
        }
        for i in 0..4 {
            data.push((i as f32 + 1.0) * 0.01);
        }

        let t = Tensor::from_slice(&data, &[2, 8]);
        let qt = quantize_grouped_with_outliers_and_threshold(&t, 0.0, 4, 0.5);
        let reconstructed = ternary_dequantize(&qt);

        // Group 0 scale ≈ 4.0 (max of [1,2,3,4]).
        // 1.0/4.0 = 0.25 < 0.5 → zero
        // 2.0/4.0 = 0.50 ≥ 0.5 → positive
        // 3.0/4.0 = 0.75 ≥ 0.5 → positive
        // 4.0/4.0 = 1.00 ≥ 0.5 → positive
        assert!(
            reconstructed.get_flat_f32(0).abs() < 1e-6,
            "1.0 should be zero in group 0"
        );
        assert!(
            reconstructed.get_flat_f32(1) > 0.0,
            "2.0 should be positive in group 0"
        );
        assert!(
            reconstructed.get_flat_f32(2) > 0.0,
            "3.0 should be positive in group 0"
        );
        assert!(
            reconstructed.get_flat_f32(3) > 0.0,
            "4.0 should be positive in group 0"
        );

        // Group 1 scale ≈ 0.04. All values: 0.01/0.04=0.25, 0.02/0.04=0.5, etc.
        // 0.01/0.04 = 0.25 < 0.5 → zero
        // 0.02/0.04 = 0.50 ≥ 0.5 → positive
        // 0.03/0.04 = 0.75 ≥ 0.5 → positive
        // 0.04/0.04 = 1.00 ≥ 0.5 → positive
        assert!(
            reconstructed.get_flat_f32(4).abs() < 1e-6,
            "0.01 should be zero in group 1"
        );
        assert!(
            reconstructed.get_flat_f32(5) > 0.0,
            "0.02 should be positive in group 1"
        );
        assert!(
            reconstructed.get_flat_f32(6) > 0.0,
            "0.03 should be positive in group 1"
        );
        assert!(
            reconstructed.get_flat_f32(7) > 0.0,
            "0.04 should be positive in group 1"
        );
    }

    #[test]
    fn test_mean_abs_scale_and_bitnet_zeros() {
        // BitNet b1.58: scale = mean(|W|), zero if |w| < 0.5 * scale.
        // data abs: 1, 0.1, 0.1, 1 → mean = 0.55; 0.5 * 0.55 = 0.275
        // 0.1 < 0.275 → zero; 1.0 ≥ 0.275 → ±scale
        let data = [1.0f32, 0.1, -0.1, -1.0];
        let t = Tensor::from_slice(&data, &[4]);
        let qt = quantize_ternary_with_config(&t, &QuantConfig::ternary_bitnet());
        assert!(
            (qt.scales[0] - 0.55).abs() < 1e-6,
            "mean-abs scale, got {}",
            qt.scales[0]
        );
        let reconstructed = ternary_dequantize(&qt);
        assert!((reconstructed.get_flat_f32(0) - 0.55).abs() < 1e-5);
        assert_eq!(reconstructed.get_flat_f32(1), 0.0);
        assert_eq!(reconstructed.get_flat_f32(2), 0.0);
        assert!((reconstructed.get_flat_f32(3) + 0.55).abs() < 1e-5);
        assert_eq!(qt.config.scale_mode, ScaleMode::MeanAbs);
        assert_eq!(qt.config.zero_threshold, 0.5);
    }

    #[test]
    fn test_mean_abs_grouped_per_row_and_threshold() {
        // Two rows, two groups. Mean-abs + threshold 0.5 must use each
        // (row, group)'s own mean and produce genuine zeros.
        let data = [
            1.0f32, 0.1, 0.1, 1.0, 4.0, 0.2, 0.2, 4.0, // row 0
            2.0, 0.2, 0.2, 2.0, 8.0, 0.4, 0.4, 8.0, // row 1
        ];
        let t = Tensor::from_slice(&data, &[2, 8]);
        let cfg = QuantConfig::ternary_bitnet_grouped(4);
        let qt = quantize_ternary_with_config(&t, &cfg);
        assert_eq!(qt.scales.len(), 4);
        // row0 g0 mean(|1,0.1,0.1,1|) = 0.55
        assert!((qt.scales[0] - 0.55).abs() < 1e-5);
        // row0 g1 mean(|4,0.2,0.2,4|) = 2.1
        assert!((qt.scales[1] - 2.1).abs() < 1e-5);
        // row1 g0 mean = 1.1; row1 g1 mean = 4.2
        assert!((qt.scales[2] - 1.1).abs() < 1e-5);
        assert!((qt.scales[3] - 4.2).abs() < 1e-5);

        let r = ternary_dequantize(&qt);
        // Small entries fall below 0.5 * group mean → zero.
        assert_eq!(r.get_flat_f32(1), 0.0);
        assert_eq!(r.get_flat_f32(2), 0.0);
        assert_eq!(r.get_flat_f32(5), 0.0);
        assert_eq!(r.get_flat_f32(6), 0.0);
        assert!((r.get_flat_f32(0) - 0.55).abs() < 1e-5);
        assert!((r.get_flat_f32(4) - 2.1).abs() < 1e-5);
    }

    #[test]
    fn test_per_neuron_dequantize_uses_row_scales() {
        // Row 0 absmax 2, row 1 absmax 0.5. Dequant must reconstruct each
        // row with its own scale, including zeros from the threshold.
        let data = [2.0f32, 0.1, -2.0, 0.0, 0.5, 0.05, -0.5, 0.0];
        let t = Tensor::from_slice(&data, &[2, 4]);
        let qt = quantize_per_neuron_with_threshold(&t, 0.0, 0.5);
        assert_eq!(qt.scales, vec![2.0, 0.5]);
        let r = ternary_dequantize(&qt);
        assert_eq!(r.get_flat_f32(0), 2.0);
        assert_eq!(r.get_flat_f32(1), 0.0); // 0.1 < 0.5*2
        assert_eq!(r.get_flat_f32(2), -2.0);
        assert_eq!(r.get_flat_f32(4), 0.5);
        assert_eq!(r.get_flat_f32(5), 0.0); // 0.05 < 0.5*0.5
        assert_eq!(r.get_flat_f32(6), -0.5);
    }

    #[test]
    fn test_mean_abs_excludes_outliers_from_scale() {
        let data = [0.4f32, -0.4, 0.2, 9.0];
        let t = Tensor::from_slice(&data, &[4]);
        let mut cfg = QuantConfig::ternary_bitnet();
        cfg.outlier_frac = 0.25; // top 1 weight (9.0) kept exact
        let qt = quantize_ternary_with_config(&t, &cfg);
        // mean(|0.4|, |-0.4|, |0.2|) = 1.0/3
        let expected = 1.0 / 3.0;
        assert!(
            (qt.scales[0] - expected).abs() < 1e-5,
            "outlier must not inflate mean-abs scale: got {}",
            qt.scales[0]
        );
        let r = ternary_dequantize(&qt);
        assert_eq!(r.get_flat_f32(3), 9.0);
    }
}
