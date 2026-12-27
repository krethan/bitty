//! Deploy-time quantization helpers shared by loaders, CLI, and the server.
//!
//! A loaded FP32 [`crate::model::Model`] is quantized into packed
//! [`crate::bittransformer::BitTransformerLayer`]s (`bit_layers`) after optional
//! QAT latent-weight restore. Embeddings, norms, and (by default) `lm_head`
//! stay FP32.

use crate::model::Model;
use bitllm_quantization::{QuantConfig, QuantScheme, ScaleMode};
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Magic header of the `QAT_SAVE_LATENT` / `QAT_LOAD_LATENT` checkpoint format.
pub const LATENT_MAGIC: &[u8] = b"BITTYQAT1\n";

/// CLI / server quantization request. Built from `--quantize` plus the
/// `--quant-*` knobs, then converted to a [`QuantConfig`].
#[derive(Debug, Clone)]
pub struct QuantLoadSpec {
    /// `"ternary"`, `"q4"`, or `"binary"`.
    pub scheme: String,
    /// Per-group scale block along the reduction dim. `None` uses
    /// [`Model::DEFAULT_GROUP_SIZE`].
    pub group_size: Option<usize>,
    /// Per-token int8 activations. `None` keeps the scheme default (`true`
    /// for ternary and Q4).
    pub a8: Option<bool>,
    /// BitNet b1.58 ternary: mean-abs scale and zero threshold 0.5.
    pub bitnet: bool,
    /// Override the ternary/Q4 zero-state threshold.
    pub zero_threshold: Option<f32>,
    /// Fraction of largest-magnitude weights kept exact FP32.
    pub outlier_frac: Option<f64>,
}

impl QuantLoadSpec {
    pub fn ternary() -> Self {
        Self {
            scheme: "ternary".to_string(),
            group_size: None,
            a8: None,
            bitnet: false,
            zero_threshold: None,
            outlier_frac: None,
        }
    }

    pub fn q4() -> Self {
        Self {
            scheme: "q4".to_string(),
            ..Self::ternary()
        }
    }

    /// Parse a scheme name. Accepts `ternary`, `q4`/`int4`, and `binary`.
    pub fn parse_scheme(name: &str) -> Result<QuantScheme, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ternary" | "bitnet" | "w1.58" => Ok(QuantScheme::Ternary),
            "q4" | "int4" | "q4_0" => Ok(QuantScheme::Q4),
            "binary" | "w1" => Ok(QuantScheme::Binary),
            other => Err(format!(
                "unknown quantization scheme '{other}' (expected ternary, q4, or binary)"
            )),
        }
    }

    /// Convert this request into a kernel [`QuantConfig`].
    pub fn to_quant_config(&self) -> Result<QuantConfig, String> {
        let scheme = Self::parse_scheme(&self.scheme)?;
        let group_size = self.group_size.unwrap_or(Model::DEFAULT_GROUP_SIZE);
        let outlier = self.outlier_frac.unwrap_or(0.0);
        if !(0.0..1.0).contains(&outlier) {
            return Err(format!(
                "quant outlier fraction must be in [0, 1), got {outlier}"
            ));
        }

        let mut cfg = match scheme {
            QuantScheme::Ternary => {
                if group_size != 0 && !group_size.is_multiple_of(4) {
                    return Err(format!(
                        "ternary group size must be a multiple of 4, got {group_size}"
                    ));
                }
                let mut c = if self.bitnet {
                    if group_size == 0 {
                        QuantConfig::ternary_bitnet()
                    } else {
                        QuantConfig::ternary_bitnet_grouped(group_size)
                    }
                } else if group_size == 0 {
                    QuantConfig::ternary()
                } else {
                    QuantConfig::ternary_grouped(group_size)
                };
                if outlier > 0.0 {
                    c.outlier_frac = outlier;
                }
                c
            }
            QuantScheme::Q4 => {
                if self.bitnet {
                    return Err(
                        "BitNet mean-abs / zero-threshold 0.5 applies to ternary, not Q4"
                            .to_string(),
                    );
                }
                if group_size == 0 || !group_size.is_multiple_of(2) {
                    return Err(format!(
                        "Q4 group size must be > 0 and even, got {group_size}"
                    ));
                }
                if let Some(t) = self.zero_threshold {
                    if !t.is_finite() || t < 0.0 {
                        return Err(format!(
                            "Q4 zero-threshold must be finite and >= 0, got {t}"
                        ));
                    }
                }
                let mut c = QuantConfig::q4_grouped(group_size);
                if outlier > 0.0 {
                    c.outlier_frac = outlier;
                }
                c
            }
            QuantScheme::Binary => {
                if self.bitnet {
                    return Err("BitNet flags apply to ternary, not binary".to_string());
                }
                QuantConfig::binary()
            }
        };

        if let Some(t) = self.zero_threshold {
            cfg = cfg.with_zero_threshold(t);
        }
        if let Some(a8) = self.a8 {
            cfg = cfg.with_a8(a8);
        }
        // Binary kernels ignore A8; keep the scheme default.
        if scheme == QuantScheme::Binary {
            cfg.a8 = false;
            cfg.scale_mode = ScaleMode::AbsMax;
        }
        Ok(cfg)
    }
}

/// Quantize `model` with `spec` after optionally restoring a QAT latent
/// checkpoint. No-ops when both are absent.
pub fn apply_deploy_quantization(
    model: &mut Model,
    spec: Option<&QuantLoadSpec>,
    latent: Option<&Path>,
) -> Result<(), String> {
    if let Some(path) = latent {
        model
            .load_latent(path)
            .map_err(|e| format!("failed to load latent checkpoint {}: {e}", path.display()))?;
    }
    if let Some(spec) = spec {
        let cfg = spec.to_quant_config()?;
        model.quantize_with_config(&cfg);
        if model.bit_layers.as_ref().map(|l| l.len()) != Some(model.config.num_layers) {
            return Err(format!(
                "quantization produced {} packed layers, expected {}",
                model.bit_layers.as_ref().map(|l| l.len()).unwrap_or(0),
                model.config.num_layers
            ));
        }
        if !model.layers.is_empty() {
            return Err("FP32 layers were not consumed after quantization".to_string());
        }
    }
    Ok(())
}

fn write_latent_tensor<W: Write>(w: &mut W, t: &bitllm_tensor::Tensor) -> io::Result<()> {
    let data = t.as_f32_slice();
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    let mut buf = [0u8; 4096 * 4];
    for chunk in data.chunks(4096) {
        for (i, v) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf[..chunk.len() * 4])?;
    }
    Ok(())
}

fn read_latent_tensor<R: Read>(r: &mut R, t: &mut bitllm_tensor::Tensor) -> io::Result<()> {
    let mut len_bytes = [0u8; 8];
    r.read_exact(&mut len_bytes)?;
    let len = u64::from_le_bytes(len_bytes) as usize;
    let dst = t.as_f32_slice_mut();
    if len != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "latent tensor size mismatch: file {len}, model {}",
                dst.len()
            ),
        ));
    }
    let mut buf = [0u8; 4096 * 4];
    let mut done = 0usize;
    while done < len {
        let n = (len - done).min(4096);
        r.read_exact(&mut buf[..n * 4])?;
        for i in 0..n {
            let b = [buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]];
            dst[done + i] = f32::from_le_bytes(b);
        }
        done += n;
    }
    Ok(())
}

impl Model {
    /// Convert every transformer projection to packed [`QuantConfig`] weights
    /// (`BitTransformerLayer`). Works for ternary, Q4, and binary. Embeddings,
    /// norms, and `lm_head` stay FP32.
    pub fn quantize_with_config(&mut self, config: &QuantConfig) {
        self.quantize_ternary_with_config(config);
    }

    /// Grouped Q4 (per-row scales) with the default group size.
    pub fn quantize_q4(&mut self) {
        self.quantize_with_config(&QuantConfig::q4_grouped(Self::DEFAULT_GROUP_SIZE));
    }

    /// True when inference runs through packed `bit_layers`.
    pub fn is_quantized(&self) -> bool {
        self.bit_layers.is_some()
    }

    /// Save the seven QAT-trained latent projection weights per layer.
    /// Embeddings, norms, and the head stay frozen during QAT, so this is a
    /// complete training checkpoint that can be re-deployed at a different
    /// group size / A8 / scheme without retraining.
    pub fn save_latent(&self, path: &Path) -> io::Result<()> {
        if self.layers.len() != self.config.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "save_latent requires unquantized FP32 layers",
            ));
        }
        let mut w = BufWriter::new(fs::File::create(path)?);
        w.write_all(LATENT_MAGIC)?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for l in &self.layers {
            for t in [
                &l.attention.q_proj.weight,
                &l.attention.k_proj.weight,
                &l.attention.v_proj.weight,
                &l.attention.o_proj.weight,
                &l.ffn_up.weight,
                &l.ffn_gate.weight,
                &l.ffn_down.weight,
            ] {
                write_latent_tensor(&mut w, t)?;
            }
        }
        w.flush()
    }

    /// Restore QAT latent projection weights written by [`Self::save_latent`]
    /// (`QAT_SAVE_LATENT` / `BITTYQAT1` format). The model must still hold
    /// FP32 layers; call this before [`Self::quantize_with_config`].
    pub fn load_latent(&mut self, path: &Path) -> io::Result<()> {
        if self.layers.len() != self.config.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "load_latent requires unquantized FP32 layers",
            ));
        }
        let mut r = BufReader::new(fs::File::open(path)?);
        let mut magic = [0u8; LATENT_MAGIC.len()];
        r.read_exact(&mut magic)?;
        if magic != LATENT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a bitty latent checkpoint",
            ));
        }
        let mut n_bytes = [0u8; 4];
        r.read_exact(&mut n_bytes)?;
        let n = u32::from_le_bytes(n_bytes) as usize;
        if n != self.layers.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latent layer count {n} != model {}", self.layers.len()),
            ));
        }
        for l in &mut self.layers {
            for t in [
                &mut l.attention.q_proj.weight,
                &mut l.attention.k_proj.weight,
                &mut l.attention.v_proj.weight,
                &mut l.attention.o_proj.weight,
                &mut l.ffn_up.weight,
                &mut l.ffn_gate.weight,
                &mut l.ffn_down.weight,
            ] {
                read_latent_tensor(&mut r, t)?;
            }
        }
        Ok(())
    }

    /// Bytes occupied by embeddings, norms, projections, and the readout.
    /// Packed `bit_layers` count compressed weight storage plus scales.
    pub fn weight_nbytes(&self) -> usize {
        fn tensor_bytes(t: &bitllm_tensor::Tensor) -> usize {
            t.nbytes()
        }
        fn opt_bytes(t: &Option<bitllm_tensor::Tensor>) -> usize {
            t.as_ref().map(tensor_bytes).unwrap_or(0)
        }
        fn linear_bytes(l: &crate::layers::Linear) -> usize {
            tensor_bytes(&l.weight) + opt_bytes(&l.bias)
        }
        fn norm_bytes(n: &crate::layers::RmsNorm) -> usize {
            tensor_bytes(&n.weight) + opt_bytes(&n.bias)
        }
        fn bitlinear_bytes(l: &crate::bitlinear::BitLinear) -> usize {
            l.weight_q.nbytes()
                + l.weight_q.scales.len() * 4
                + tensor_bytes(&l.scale)
                + opt_bytes(&l.bias)
        }

        let mut n = self.embedding.nbytes();
        if let Some(ref pe) = self.pos_embedding {
            n += tensor_bytes(pe);
        }
        n += norm_bytes(&self.norm);
        if let Some(ref table) = self.lm_head_c {
            let tied = self
                .embedding
                .compressed
                .as_ref()
                .is_some_and(|e| std::sync::Arc::ptr_eq(e, table));
            if !tied {
                n += table.nbytes();
            }
            n += opt_bytes(&self.lm_head.bias);
        } else {
            n += linear_bytes(&self.lm_head);
        }
        if let Some(ref head) = self.lm_head_q {
            n += bitlinear_bytes(head);
        }
        if let Some(ref bit_layers) = self.bit_layers {
            for layer in bit_layers {
                n += bitlinear_bytes(&layer.attention.q_proj);
                n += bitlinear_bytes(&layer.attention.k_proj);
                n += bitlinear_bytes(&layer.attention.v_proj);
                n += bitlinear_bytes(&layer.attention.o_proj);
                n += bitlinear_bytes(&layer.ffn_up);
                n += bitlinear_bytes(&layer.ffn_gate);
                n += bitlinear_bytes(&layer.ffn_down);
                n += norm_bytes(&layer.attn_norm);
                n += norm_bytes(&layer.ffn_norm);
                if let Some(ref p) = layer.post_attn_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.post_ffn_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.ffn_sub_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.q_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.k_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.attn_sub_norm {
                    n += norm_bytes(p);
                }
            }
        } else {
            for layer in &self.layers {
                n += linear_bytes(&layer.attention.q_proj);
                n += linear_bytes(&layer.attention.k_proj);
                n += linear_bytes(&layer.attention.v_proj);
                n += linear_bytes(&layer.attention.o_proj);
                n += linear_bytes(&layer.ffn_up);
                n += linear_bytes(&layer.ffn_gate);
                n += linear_bytes(&layer.ffn_down);
                n += norm_bytes(&layer.attn_norm);
                n += norm_bytes(&layer.ffn_norm);
                if let Some(ref p) = layer.post_attn_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.post_ffn_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.q_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.k_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.ffn_sub_norm {
                    n += norm_bytes(p);
                }
                if let Some(ref p) = layer.attention.attn_sub_norm {
                    n += norm_bytes(p);
                }
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use bitllm_quantization::ScaleMode;

    #[test]
    fn ternary_default_matches_grouped_deploy() {
        let cfg = QuantLoadSpec::ternary().to_quant_config().unwrap();
        assert_eq!(cfg.scheme, QuantScheme::Ternary);
        assert_eq!(cfg.group_size, Model::DEFAULT_GROUP_SIZE);
        assert!(cfg.a8);
        assert_eq!(cfg.scale_mode, ScaleMode::AbsMax);
        assert_eq!(cfg.zero_threshold, 0.0);
    }

    #[test]
    fn bitnet_ternary_sets_mean_abs_and_threshold() {
        let spec = QuantLoadSpec {
            bitnet: true,
            group_size: Some(32),
            a8: Some(false),
            ..QuantLoadSpec::ternary()
        };
        let cfg = spec.to_quant_config().unwrap();
        assert_eq!(cfg.scale_mode, ScaleMode::MeanAbs);
        assert_eq!(cfg.zero_threshold, 0.5);
        assert_eq!(cfg.group_size, 32);
        assert!(!cfg.a8);
    }

    #[test]
    fn q4_grouped_honors_a8_toggle() {
        let spec = QuantLoadSpec {
            a8: Some(false),
            group_size: Some(16),
            ..QuantLoadSpec::q4()
        };
        let cfg = spec.to_quant_config().unwrap();
        assert_eq!(cfg.scheme, QuantScheme::Q4);
        assert_eq!(cfg.group_size, 16);
        assert!(!cfg.a8);
    }

    #[test]
    fn q4_spec_rejects_invalid_zero_threshold() {
        for t in [-0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let spec = QuantLoadSpec {
                zero_threshold: Some(t),
                ..QuantLoadSpec::q4()
            };
            assert!(
                spec.to_quant_config().is_err(),
                "expected error for invalid Q4 zero_threshold {t}"
            );
        }
    }

    #[test]
    fn q4_deploy_quantization_honors_zero_threshold() {
        let pattern = [7.0f32, 1.49, 1.5, 0.0];
        let data: Vec<f32> = (0..64 * 64).map(|i| pattern[i % 4]).collect();
        let weight = bitllm_tensor::Tensor::from_slice(&data, &[64, 64]);

        let quantize = |threshold: Option<f32>| {
            let mut model = Model::new(ModelConfig::tiny_test());
            model.layers[0].attention.q_proj.weight = weight.clone();
            let spec = QuantLoadSpec {
                zero_threshold: threshold,
                ..QuantLoadSpec::q4()
            };
            apply_deploy_quantization(&mut model, Some(&spec), None).unwrap();
            let q_proj = &model.bit_layers.unwrap()[0].attention.q_proj;
            assert_eq!(
                q_proj.weight_q.config.zero_threshold,
                threshold.unwrap_or(0.0)
            );
            bitllm_quantization::q4_dequantize(&q_proj.weight_q).get_flat_f32(1)
        };

        assert_eq!(quantize(None), 1.0);
        assert_eq!(quantize(Some(1.5)), 0.0);
    }

    #[test]
    fn latent_round_trip_then_quantize() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config.clone());
        // Distinct from the zero dummy init so a failed load is obvious.
        model.layers[0].attention.q_proj.weight =
            bitllm_tensor::Tensor::from_slice(&vec![0.25f32; 64 * 64], &[64, 64]);
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "bitty_latent_{:?}.bin",
            std::thread::current().id()
        ));
        model.save_latent(&path).unwrap();

        let mut restored = Model::new(config);
        restored.load_latent(&path).unwrap();
        assert_eq!(
            restored.layers[0].attention.q_proj.weight.as_f32_slice()[0],
            0.25
        );
        apply_deploy_quantization(&mut restored, Some(&QuantLoadSpec::q4()), None).unwrap();
        assert!(restored.is_quantized());
        assert_eq!(restored.bit_layers.as_ref().unwrap().len(), 2);
        std::fs::remove_file(&path).ok();
    }
}
