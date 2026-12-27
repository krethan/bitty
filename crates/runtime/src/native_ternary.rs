//! Native load of already-ternary BitNet / GGUF checkpoints into packed
//! [`BitTransformerLayer`]s without an FP32 dequant/requant round-trip.

use crate::bitlinear::BitLinear;
use crate::bittransformer::{BitAttention, BitTransformerLayer};
use crate::config::ModelConfig;
use crate::embed_quant::CompressedMatrix;
use crate::gguf::{to_torch_layout, GgufLoader, GgufWeightMapper};
use crate::gguf_ternary::{i2s_to_quantized, tq_to_quantized, GgmlTernaryKind};
use crate::hf_bitnet::{hf_packed_to_f32, hf_packed_to_quantized, is_hf_packed_dtype};
use crate::layers::{Embedding, Linear, RmsNorm};
use crate::loader::{
    apply_weight_target, map_weight_for_architecture, SafeTensorsArchive, WeightTarget,
};
use crate::model::Model;
use bitllm_quantization::{ternary_dequantize, QuantizedTensor};
use bitllm_tensor::{DType, Tensor};

/// Detect a HuggingFace BitNet checkpoint whose linear weights are packed `U8`.
pub fn archive_has_hf_packed_bitnet(archive: &SafeTensorsArchive<'_>) -> bool {
    archive.tensor_names().iter().any(|name| {
        archive
            .tensor_info(name)
            .is_some_and(|(dtype, _, _)| is_hf_packed_dtype(dtype))
            && name.ends_with(".weight")
    })
}

/// Detect a GGUF whose projection tensors use TQ1_0 / TQ2_0 / I2_S.
pub fn gguf_has_native_ternary(loader: &GgufLoader) -> bool {
    loader
        .tensor_infos()
        .iter()
        .any(|t| t.ggml_type.is_native_ternary())
}

fn scale_from_tensor(t: &Tensor) -> f32 {
    if t.num_elements() == 0 {
        1.0
    } else {
        t.get_flat_f32(0)
    }
}

fn bitlinear_from_quantized(weight_q: QuantizedTensor) -> BitLinear {
    let n = weight_q.shape[0];
    let scale_vec = if weight_q.scales.len() == 1 {
        Tensor::from_slice(&vec![weight_q.scales[0]; n], &[n])
    } else {
        Tensor::from_slice(&weight_q.scales, &[weight_q.scales.len()])
    };
    BitLinear::from_quantized(weight_q, scale_vec, None)
}

fn identity_or_norm(weight: Option<Tensor>, dim: usize, eps: f32) -> RmsNorm {
    match weight {
        Some(w) => RmsNorm::new(w, eps),
        None => RmsNorm::new(Tensor::ones(&[dim], DType::F32), eps),
    }
}

struct LayerAccum {
    q: Option<BitLinear>,
    k: Option<BitLinear>,
    v: Option<BitLinear>,
    o: Option<BitLinear>,
    gate: Option<BitLinear>,
    up: Option<BitLinear>,
    down: Option<BitLinear>,
    attn_norm: Option<RmsNorm>,
    ffn_norm: Option<RmsNorm>,
    attn_sub_norm: Option<RmsNorm>,
    ffn_sub_norm: Option<RmsNorm>,
}

impl LayerAccum {
    fn new() -> Self {
        Self {
            q: None,
            k: None,
            v: None,
            o: None,
            gate: None,
            up: None,
            down: None,
            attn_norm: None,
            ffn_norm: None,
            attn_sub_norm: None,
            ffn_sub_norm: None,
        }
    }
}

fn take_linear(slot: Option<BitLinear>, name: &str) -> Result<BitLinear, String> {
    slot.ok_or_else(|| format!("native ternary load missing {name}"))
}

fn finish_layer(acc: LayerAccum, config: &ModelConfig) -> Result<BitTransformerLayer, String> {
    let mut attention = BitAttention::new(
        take_linear(acc.q, "q_proj")?,
        take_linear(acc.k, "k_proj")?,
        take_linear(acc.v, "v_proj")?,
        take_linear(acc.o, "o_proj")?,
        None,
        None,
        config.clone(),
    );
    attention.attn_sub_norm = Some(identity_or_norm(
        acc.attn_sub_norm.map(|n| n.weight),
        config.hidden_size,
        config.norm_eps,
    ));
    Ok(BitTransformerLayer {
        attention,
        attn_norm: acc.attn_norm.unwrap_or_else(|| {
            RmsNorm::new(
                Tensor::ones(&[config.hidden_size], DType::F32),
                config.norm_eps,
            )
        }),
        ffn_up: take_linear(acc.up, "up_proj")?,
        ffn_gate: take_linear(acc.gate, "gate_proj")?,
        ffn_down: take_linear(acc.down, "down_proj")?,
        ffn_norm: acc.ffn_norm.unwrap_or_else(|| {
            RmsNorm::new(
                Tensor::ones(&[config.hidden_size], DType::F32),
                config.norm_eps,
            )
        }),
        post_attn_norm: None,
        post_ffn_norm: None,
        ffn_sub_norm: Some(identity_or_norm(
            acc.ffn_sub_norm.map(|n| n.weight),
            config.ff_dim(),
            config.norm_eps,
        )),
        config: config.clone(),
    })
}

/// Load a packed HuggingFace BitNet SafeTensors archive directly into native
/// ternary `BitLinear` layers. BF16/F32 checkpoints of the same architecture
/// should go through the ordinary FP32 loader instead.
pub fn load_hf_bitnet_native(
    archive: &SafeTensorsArchive<'_>,
    config: &ModelConfig,
) -> Result<Model, String> {
    let mut model = Model::quantized_shell(config.clone());
    let mut layers: Vec<LayerAccum> = (0..config.num_layers).map(|_| LayerAccum::new()).collect();
    let mut lm_head_loaded = false;

    let names: Vec<String> = archive
        .tensor_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    for name in &names {
        if name.ends_with(".weight_scale") {
            continue;
        }
        let target = map_weight_for_architecture(name, config);
        if matches!(target, WeightTarget::LmHead) {
            lm_head_loaded = true;
        }

        let (dtype, shape, _) = archive
            .tensor_info(name)
            .ok_or_else(|| format!("missing tensor info for {name}"))?;

        if is_hf_packed_dtype(dtype) {
            let raw = archive.load_raw(name).map_err(|e| e.to_string())?;
            let scale_name = name.replace(".weight", ".weight_scale");
            let scale = if archive.has_tensor(&scale_name) {
                scale_from_tensor(
                    &archive
                        .load_tensor(&scale_name)
                        .map_err(|e| e.to_string())?,
                )
            } else {
                1.0
            };
            let qt = hf_packed_to_quantized(&raw, shape, scale)?;
            assign_bitlinear(&mut layers, &target, bitlinear_from_quantized(qt))?;
            continue;
        }

        if matches!(target, WeightTarget::Embedding)
            && try_load_compact_embedding_hf(archive, name, dtype, shape, config, &mut model)?
        {
            continue;
        }

        let tensor = archive.load_tensor(name).map_err(|e| e.to_string())?;
        assign_unquantized(&mut model, &mut layers, &target, tensor, config)?;
    }

    let bit_layers = layers
        .into_iter()
        .enumerate()
        .map(|(i, acc)| finish_layer(acc, config).map_err(|e| format!("layer {i}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    model.bit_layers = Some(bit_layers);
    model.layers.clear();
    if config.tie_word_embeddings || !lm_head_loaded {
        model.tie_embeddings();
    }
    Ok(model)
}

/// FP32 dequant of a packed HF BitNet archive (parity / inspect). Expands
/// every packed projection to `ternary * weight_scale`.
pub fn load_hf_bitnet_fp32(
    model: &mut Model,
    archive: &SafeTensorsArchive<'_>,
    config: &ModelConfig,
) -> Result<(), String> {
    let names: Vec<String> = archive
        .tensor_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    let mut lm_head_loaded = false;
    for name in &names {
        if name.ends_with(".weight_scale") {
            continue;
        }
        let target = map_weight_for_architecture(name, config);
        if matches!(target, WeightTarget::LmHead) {
            lm_head_loaded = true;
        }
        let (dtype, shape, _) = archive
            .tensor_info(name)
            .ok_or_else(|| format!("missing tensor info for {name}"))?;
        let tensor = if is_hf_packed_dtype(dtype) {
            let raw = archive.load_raw(name).map_err(|e| e.to_string())?;
            let scale_name = name.replace(".weight", ".weight_scale");
            let scale = if archive.has_tensor(&scale_name) {
                scale_from_tensor(
                    &archive
                        .load_tensor(&scale_name)
                        .map_err(|e| e.to_string())?,
                )
            } else {
                1.0
            };
            hf_packed_to_f32(&raw, shape, scale)?
        } else {
            archive.load_tensor(name).map_err(|e| e.to_string())?
        };
        if !apply_weight_target(model, &target, tensor) {
            log::debug!("Skipping tensor '{name}'");
        }
    }
    if config.tie_word_embeddings || !lm_head_loaded {
        model.tie_embeddings();
    }
    Ok(())
}

/// Load a GGUF whose projections are TQ1_0 / TQ2_0 / I2_S directly into
/// native packed ternary layers.
pub fn load_gguf_native_ternary(
    loader: &GgufLoader,
    config: &ModelConfig,
) -> Result<Model, String> {
    let mut model = Model::quantized_shell(config.clone());
    let mut layers: Vec<LayerAccum> = (0..config.num_layers).map(|_| LayerAccum::new()).collect();
    let mut lm_head_loaded = false;

    for info in loader.tensor_infos() {
        let name = info.name.as_str();
        let target = GgufWeightMapper::map_weight(name);
        if matches!(target, WeightTarget::LmHead) {
            lm_head_loaded = true;
        }
        if info.ggml_type.is_native_ternary() {
            let raw = loader.tensor_raw(name).map_err(|e| e.to_string())?;
            // ggml dims are reversed torch shape: [in, out]
            let dims: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
            if dims.len() != 2 {
                return Err(format!("ternary GGUF tensor {name} is not 2-D"));
            }
            let k = dims[0];
            let n = dims[1];
            let qt = match info.ggml_type.ternary_kind() {
                Some(GgmlTernaryKind::Tq1) => tq_to_quantized(raw, n, k, false)?,
                Some(GgmlTernaryKind::Tq2) => tq_to_quantized(raw, n, k, true)?,
                Some(GgmlTernaryKind::I2s) => i2s_to_quantized(raw, n, k)?,
                None => unreachable!(),
            };
            assign_bitlinear(&mut layers, &target, bitlinear_from_quantized(qt))?;
            continue;
        }
        let tensor = loader.load_tensor(name).map_err(|e| e.to_string())?;
        let tensor = to_torch_layout(tensor);
        if matches!(target, WeightTarget::Embedding)
            && tensor.num_elements().saturating_mul(4) >= 32 * 1024 * 1024
        {
            let table = CompressedMatrix::from_f32(
                tensor.as_f32_slice(),
                config.vocab_size,
                config.hidden_size,
                crate::embed_quant::EmbedDType::F16,
            );
            model.embedding = Embedding::from_compressed(std::sync::Arc::new(table));
            continue;
        }
        assign_unquantized(&mut model, &mut layers, &target, tensor, config)?;
    }

    let bit_layers = layers
        .into_iter()
        .enumerate()
        .map(|(i, acc)| finish_layer(acc, config).map_err(|e| format!("layer {i}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    model.bit_layers = Some(bit_layers);
    model.layers.clear();
    if config.tie_word_embeddings || !lm_head_loaded {
        model.tie_embeddings();
    }
    Ok(model)
}

fn try_load_compact_embedding_hf(
    archive: &SafeTensorsArchive<'_>,
    name: &str,
    dtype: &str,
    shape: &[usize],
    config: &ModelConfig,
    model: &mut Model,
) -> Result<bool, String> {
    if shape != [config.vocab_size, config.hidden_size] {
        return Ok(false);
    }
    let elems = config.vocab_size.saturating_mul(config.hidden_size);
    if elems.saturating_mul(4) < 32 * 1024 * 1024 {
        return Ok(false);
    }
    let raw = archive.load_raw(name).map_err(|e| e.to_string())?;
    let table = match dtype {
        "BF16" | "bfloat16" | "BFloat16" => {
            CompressedMatrix::from_bf16_bytes(&raw, config.vocab_size, config.hidden_size)
        }
        "F16" | "float16" | "Float16" | "half" => {
            CompressedMatrix::from_f16_bytes(&raw, config.vocab_size, config.hidden_size)
        }
        _ => return Ok(false),
    };
    model.embedding = Embedding::from_compressed(std::sync::Arc::new(table));
    Ok(true)
}

fn assign_bitlinear(
    layers: &mut [LayerAccum],
    target: &WeightTarget,
    linear: BitLinear,
) -> Result<(), String> {
    let (idx, slot) = match target {
        WeightTarget::AttentionQ { layer_idx } => (*layer_idx, "q"),
        WeightTarget::AttentionK { layer_idx } => (*layer_idx, "k"),
        WeightTarget::AttentionV { layer_idx } => (*layer_idx, "v"),
        WeightTarget::AttentionO { layer_idx } => (*layer_idx, "o"),
        WeightTarget::FfnGate { layer_idx } => (*layer_idx, "gate"),
        WeightTarget::FfnUp { layer_idx } => (*layer_idx, "up"),
        WeightTarget::FfnDown { layer_idx } => (*layer_idx, "down"),
        WeightTarget::Unknown(_) => return Ok(()),
        other => {
            return Err(format!(
                "packed ternary tensor mapped to non-projection target {other:?}"
            ))
        }
    };
    let layer = layers
        .get_mut(idx)
        .ok_or_else(|| format!("layer index {idx} out of range"))?;
    match slot {
        "q" => layer.q = Some(linear),
        "k" => layer.k = Some(linear),
        "v" => layer.v = Some(linear),
        "o" => layer.o = Some(linear),
        "gate" => layer.gate = Some(linear),
        "up" => layer.up = Some(linear),
        "down" => layer.down = Some(linear),
        _ => {}
    }
    Ok(())
}

fn assign_unquantized(
    model: &mut Model,
    layers: &mut [LayerAccum],
    target: &WeightTarget,
    tensor: Tensor,
    config: &ModelConfig,
) -> Result<(), String> {
    match target {
        WeightTarget::AttnNorm { layer_idx } => {
            layers[*layer_idx].attn_norm = Some(RmsNorm::new(tensor, config.norm_eps));
        }
        WeightTarget::FfnNorm { layer_idx } => {
            layers[*layer_idx].ffn_norm = Some(RmsNorm::new(tensor, config.norm_eps));
        }
        WeightTarget::AttnSubNorm { layer_idx } => {
            layers[*layer_idx].attn_sub_norm = Some(RmsNorm::new(tensor, config.norm_eps));
        }
        WeightTarget::FfnSubNorm { layer_idx } => {
            layers[*layer_idx].ffn_sub_norm = Some(RmsNorm::new(tensor, config.norm_eps));
        }
        WeightTarget::Unknown(_) => {}
        _ => {
            if !apply_weight_target(model, target, tensor) {
                log::debug!("native ternary load skipped a non-layer tensor");
            }
        }
    }
    Ok(())
}

/// Reconstruct an FP32 [`Linear`] from a native packed BitLinear (parity).
pub fn dequant_bitlinear(bit: &BitLinear) -> Linear {
    Linear::new(ternary_dequantize(&bit.weight_q), bit.bias.clone())
}
