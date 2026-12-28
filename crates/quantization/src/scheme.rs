use crate::storage::ByteStorage;
use bitllm_tensor::DType;
use serde::{Deserialize, Serialize};
use std::mem::size_of;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantScheme {
    Ternary,
    Binary,
    /// 4-bit symmetric quantization: per-group scale, 16 weight levels
    /// (-7..=-1 exclusive of zero, -7..7), 2 weights per byte.
    Q4,
}

impl QuantScheme {
    pub fn dtype(&self) -> DType {
        match self {
            QuantScheme::Ternary => DType::Ternary,
            QuantScheme::Binary => DType::Binary,
            QuantScheme::Q4 => DType::F32,
        }
    }
}

/// How the ternary (or binary) reconstruction scale is reduced from a group
/// of weights.
///
/// [`ScaleMode::AbsMax`] is the historical default: `scale = max |w|`.
/// [`ScaleMode::MeanAbs`] is the BitNet b1.58 rule: `scale = mean |w|`.
/// Combined with `zero_threshold = 0.5`, mean-abs scaling is equivalent to
/// `RoundClip(w / mean(|W|), -1, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ScaleMode {
    /// `scale = max |w|` over the group (outliers excluded).
    #[default]
    AbsMax,
    /// `scale = mean |w|` over the group (outliers excluded). BitNet b1.58.
    MeanAbs,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    /// Fraction of the largest-magnitude weight elements kept exact (f32),
    /// stored separately in [`QuantizedTensor::outliers`] and added back as a
    /// dense correction at matmul time. `0.0` disables outlier channels.
    #[serde(default)]
    pub outlier_frac: f64,
    /// Number of consecutive weight columns (along the reduction dim `k`)
    /// that share a single ternary scale. `0` selects a single global scale
    /// (legacy behavior). Must be a multiple of 4 so groups never split a
    /// packed byte. Each output row has its own scale per group, so a 2-D
    /// matrix with `n` rows and `k` columns has `n * ceil(k / group_size)`
    /// scales.
    #[serde(default)]
    pub group_size: usize,
    /// Per-token int8 activation quantization (W1A8) on the matmul path.
    /// This is the BitNet b1.58-style default: activations are quantized to
    /// int8 per row so the inner loop is integer-only (i32 accumulation).
    /// Set to `false` to keep the exact f32-activation kernel.
    #[serde(default = "default_a8")]
    pub a8: bool,
    /// Absolute threshold for zero-state quantization, expressed as a fraction
    /// of the per-group scale.  Weights with |w| < zero_threshold × scale
    /// are quantized to 0 (the ternary zero state).  `0.0` means only exact
    /// zero weights become 0; `0.5` is the BitNet b1.58-style default
    /// (round-to-nearest on `w / scale`).
    #[serde(default)]
    pub zero_threshold: f32,
    /// Reduction used to compute each ternary scale. Defaults to absmax so
    /// existing packed checkpoints keep their historical reconstruction.
    #[serde(default)]
    pub scale_mode: ScaleMode,
}

fn default_a8() -> bool {
    true
}

impl QuantConfig {
    pub fn ternary() -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac: 0.0,
            group_size: 0,
            a8: true,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// Ternary quantization that keeps the top `outlier_frac` fraction of
    /// weights (ranked by |w|) in exact f32.
    pub fn ternary_with_outliers(outlier_frac: f64) -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac,
            group_size: 0,
            a8: true,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// Group-wise ternary: every `group_size` consecutive columns along `k`
    /// get their own scale instead of a single global one. See
    /// [`QuantConfig::group_size`].
    pub fn ternary_grouped(group_size: usize) -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac: 0.0,
            group_size,
            a8: true,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// Group-wise ternary with the top `outlier_frac` fraction of weights kept
    /// exact.
    pub fn ternary_grouped_with_outliers(outlier_frac: f64, group_size: usize) -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac,
            group_size,
            a8: true,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// Ternary with a custom zero-state threshold.
    /// Weights with |w| < threshold × scale are quantized to 0.
    /// Use `0.5` for BitNet b1.58-style ternary.
    pub fn ternary_with_threshold(zero_threshold: f32) -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac: 0.0,
            group_size: 0,
            a8: true,
            zero_threshold,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// BitNet b1.58 ternary: mean-absolute scale and a 0.5 zero threshold
    /// (`RoundClip(w / mean(|W|), -1, 1)`). Combine with
    /// [`Self::ternary_grouped`] via [`Self::with_scale_mode`] /
    /// [`Self::with_zero_threshold`] when grouped scales are required.
    pub fn ternary_bitnet() -> Self {
        Self {
            scheme: QuantScheme::Ternary,
            outlier_frac: 0.0,
            group_size: 0,
            a8: true,
            zero_threshold: 0.5,
            scale_mode: ScaleMode::MeanAbs,
        }
    }

    /// Group-wise BitNet b1.58 ternary (mean-abs scale, zero threshold 0.5).
    pub fn ternary_bitnet_grouped(group_size: usize) -> Self {
        Self::ternary_grouped(group_size)
            .with_scale_mode(ScaleMode::MeanAbs)
            .with_zero_threshold(0.5)
    }

    /// Return a copy with per-token int8 activations toggled to `enabled`.
    pub fn with_a8(mut self, enabled: bool) -> Self {
        self.a8 = enabled;
        self
    }

    /// Return a copy with a custom zero-state threshold.
    pub fn with_zero_threshold(mut self, zero_threshold: f32) -> Self {
        self.zero_threshold = zero_threshold;
        self
    }

    /// Return a copy with a custom scale reduction.
    pub fn with_scale_mode(mut self, scale_mode: ScaleMode) -> Self {
        self.scale_mode = scale_mode;
        self
    }

    /// Convenience: disable per-token int8 activations (exact f32 path).
    pub fn without_a8(self) -> Self {
        self.with_a8(false)
    }

    /// 4-bit symmetric quantization with group-wise scales.
    /// Weights are clipped to [-7, 7] (symmetric int4, no zero: zero_threshold
    /// controls which weights get snapped to zero) and packed 2 per byte.
    /// Gives 8:1 raw compression vs FP32 — halfway between ternary and full
    /// precision.
    pub fn q4_grouped(group_size: usize) -> Self {
        Self {
            scheme: QuantScheme::Q4,
            outlier_frac: 0.0,
            group_size,
            a8: true,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// 4-bit with a custom zero-state threshold.
    /// Weights with |w| < zero_threshold × (absmax / 7) are snapped to zero.
    /// `zero_threshold` must be finite and >= 0.
    pub fn q4_grouped_with_threshold(group_size: usize, zero_threshold: f32) -> Self {
        assert!(
            zero_threshold.is_finite() && zero_threshold >= 0.0,
            "q4 zero_threshold must be finite and >= 0 (got {zero_threshold})"
        );
        Self {
            scheme: QuantScheme::Q4,
            outlier_frac: 0.0,
            group_size,
            a8: true,
            zero_threshold,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    /// 1-bit binary quantization (sign only, BitNet b1-style).
    /// Gives 32:1 raw compression vs FP32 and maximum XNOR+popcount throughput.
    pub fn binary() -> Self {
        Self {
            scheme: QuantScheme::Binary,
            outlier_frac: 0.0,
            group_size: 0,
            a8: false,
            zero_threshold: 0.0,
            scale_mode: ScaleMode::AbsMax,
        }
    }

    pub fn target_dtype(&self) -> DType {
        self.scheme.dtype()
    }

    /// 16:1 for ternary (2-bit), 32:1 for binary (1-bit) vs FP32.
    pub fn compression_ratio(&self) -> f64 {
        match self.scheme {
            QuantScheme::Ternary => 16.0,
            QuantScheme::Binary => 32.0,
            QuantScheme::Q4 => 8.0,
        }
    }
}

/// Exact f32 values kept out of the packed ternary representation.
///
/// `indices` are flat offsets into the [n, k] weight tensor. The packed ternary
/// still stores a 2-bit entry for each outlier position; the matmul subtracts
/// the ternary contribution (±scale or 0) and adds the exact value back.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlierMap {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedTensor {
    /// Packed ternary / Q4 / binary weights. Heap-owned after quantize, or a
    /// zero-copy mmap slice after [`ByteStorage::mapped`] checkpoint load.
    pub data: ByteStorage,
    pub shape: Vec<usize>,
    pub scales: Vec<f32>,
    pub config: QuantConfig,
    #[serde(default)]
    pub outliers: Option<OutlierMap>,
    /// Optional load-time prepacked 2-weight LUT buffer for SIMD decode/GEMM.
    #[serde(skip)]
    pub lut_packed: Option<crate::lut::LutPrepacked>,
}

impl QuantizedTensor {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> usize {
        let outlier_bytes = self
            .outliers
            .as_ref()
            .map(|o| o.indices.len() * (size_of::<u32>() + size_of::<f32>()))
            .unwrap_or(0);
        let weight_bytes = if !self.data.is_empty() {
            self.data.len()
        } else {
            self.lut_packed.as_ref().map_or(0, |p| p.nbytes())
        };
        weight_bytes + outlier_bytes
    }

    /// Prepack ternary weights into the cache-friendly LUT layout and release
    /// the raw packed buffer so peak RSS does not double.
    pub fn prepack_lut(&mut self) {
        crate::lut::prepack_ternary_tensor(self);
    }

    /// Borrow canonical `[k/4, n]` packed bytes, reconstructing them from
    /// [`Self::lut_packed`] if the raw buffer was released.
    pub fn canonical_data(&self) -> std::borrow::Cow<'_, [u8]> {
        if !self.data.is_empty() {
            std::borrow::Cow::Borrowed(self.data.as_slice())
        } else if let Some(ref p) = self.lut_packed {
            std::borrow::Cow::Owned(p.unpack_to_canonical())
        } else {
            std::borrow::Cow::Borrowed(&[])
        }
    }

    pub fn compression_ratio(&self) -> f64 {
        let original_bytes = self.num_elements() * 4;
        let quantized_bytes = self.nbytes() + self.scales.len() * 4;
        original_bytes as f64 / quantized_bytes.max(1) as f64
    }
}
