//! Model loading shared by the `serve` CLI path and the hot-swap endpoint.

use anyhow::Context;
use bitllm_runtime::model::Model;
use bitllm_runtime::{
    apply_deploy_quantization, archive_has_hf_packed_bitnet, gguf_has_native_ternary, is_gguf_file,
    is_packed_quantized_checkpoint, load_gguf_native_ternary, load_hf_bitnet_native,
    load_safetensors_archive_weights, EmbedDType, LmHeadQuant, ModelConfig, QuantLoadSpec,
    SafeTensorsArchive,
};
use std::path::Path;

/// Sources and options for building a model.
#[derive(Clone)]
pub struct ModelLoadOptions {
    /// Unified model path. Packed `BITTYQNT1` checkpoints, GGUF, and
    /// SafeTensors are auto-detected from magic bytes / extension.
    pub model: Option<String>,
    pub gguf: Option<String>,
    pub safetensors: Option<String>,
    pub config_json: Option<String>,
    pub config: String,
    /// Scheme name: `"ternary"`, `"q4"`, or `"binary"`.
    pub quantize: Option<String>,
    pub quant_group_size: Option<usize>,
    /// `None` keeps the scheme default (A8 on for ternary/Q4).
    pub quant_a8: Option<bool>,
    pub quant_bitnet: bool,
    pub quant_zero_threshold: Option<f32>,
    pub quant_outlier_frac: Option<f64>,
    /// Optional QAT latent checkpoint (`BITTYQAT1` / `QAT_SAVE_LATENT` format)
    /// applied to FP32 projections before quantization.
    pub latent: Option<String>,
    /// KV-cache storage: `"fp32"` (default) or `"q8"`.
    pub kv_cache: Option<String>,
    /// Token embedding dtype after quantization: `"fp32"` (default), `"f16"`,
    /// or `"q8"`. Packed checkpoint loads use the dtype stored in the file.
    pub embed_dtype: Option<String>,
    /// Untied `lm_head` dtype. `None` defaults to [`Self::embed_dtype`].
    pub lm_head_dtype: Option<String>,
    /// Runtime `lm_head` path: `auto`, `int8`, `f16`, or `fp32`. `None` reads
    /// `BITTY_LM_HEAD_QUANT`. `"keep"` leaves the loaded storage untouched.
    pub lm_head_quant: Option<String>,
    /// Memory-map packed `.bittyq` files (default). Set false for an eager heap read.
    pub mmap: bool,
    pub device: bitllm_tensor::Device,
}

impl Default for ModelLoadOptions {
    fn default() -> Self {
        Self {
            model: None,
            gguf: None,
            safetensors: None,
            config_json: None,
            config: "tiny".to_string(),
            quantize: None,
            quant_group_size: None,
            quant_a8: None,
            quant_bitnet: false,
            quant_zero_threshold: None,
            quant_outlier_frac: None,
            latent: None,
            kv_cache: None,
            embed_dtype: None,
            lm_head_dtype: None,
            lm_head_quant: None,
            mmap: true,
            device: bitllm_tensor::Device::Cpu,
        }
    }
}

impl ModelLoadOptions {
    pub fn quant_spec(&self) -> anyhow::Result<Option<QuantLoadSpec>> {
        match &self.quantize {
            None => {
                if self.quant_bitnet
                    || self.quant_group_size.is_some()
                    || self.quant_a8.is_some()
                    || self.quant_zero_threshold.is_some()
                    || self.quant_outlier_frac.is_some()
                {
                    anyhow::bail!(
                        "quantization knobs (--quant-*) require --quantize ternary|q4|binary"
                    );
                }
                Ok(None)
            }
            Some(scheme) => Ok(Some(QuantLoadSpec {
                scheme: scheme.clone(),
                group_size: self.quant_group_size,
                a8: self.quant_a8,
                bitnet: self.quant_bitnet,
                zero_threshold: self.quant_zero_threshold,
                outlier_frac: self.quant_outlier_frac,
            })),
        }
    }
}

/// A loaded model plus the id/name resolved from its metadata.
pub struct LoadedModel {
    pub model: Model,
    pub name: String,
    pub source: String,
}

fn finish_load(mut model: Model, opts: &ModelLoadOptions) -> anyhow::Result<Model> {
    let spec = opts.quant_spec()?;
    if model.is_quantized() {
        if spec.is_some() {
            log::info!(
                "Checkpoint already contains native ternary weights; skipping --quantize requantization"
            );
        }
        apply_embed_compression(&mut model, opts)?;
        return Ok(model);
    }
    apply_deploy_quantization(
        &mut model,
        spec.as_ref(),
        opts.latent.as_deref().map(Path::new),
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(spec) = spec.as_ref() {
        log::info!(
            "Quantized serving mode: scheme={} layers={} bitnet={} a8={:?} group_size={:?}",
            spec.scheme,
            model.bit_layers.as_ref().map(|l| l.len()).unwrap_or(0),
            spec.bitnet,
            spec.a8,
            spec.group_size
        );
        anyhow::ensure!(
            model.is_quantized(),
            "quantized serving requested but bit_layers is empty"
        );
        anyhow::ensure!(
            model.layers.is_empty(),
            "FP32 layers still present after quantization"
        );
        anyhow::ensure!(
            model.bit_layers.as_ref().unwrap().len() == model.config.num_layers,
            "quantized layer count {} != config {}",
            model.bit_layers.as_ref().unwrap().len(),
            model.config.num_layers
        );
        apply_embed_compression(&mut model, opts)?;
    } else {
        let (embed, head) = parse_embed_dtypes(opts)?;
        if embed != EmbedDType::Fp32 || head != EmbedDType::Fp32 {
            anyhow::bail!("--embed-dtype/--lm-head-dtype require --quantize ternary|q4|binary");
        }
    }
    Ok(model)
}

/// FP32 embedding tables at least this large are stored as F16 by default.
pub const AUTO_COMPACT_EMBED_BYTES: usize = 32 * 1024 * 1024;

fn embed_dtype_is_auto(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("") | Some("auto"))
}

fn parse_embed_dtypes(opts: &ModelLoadOptions) -> anyhow::Result<(EmbedDType, EmbedDType)> {
    let embed = match opts.embed_dtype.as_deref() {
        None | Some("") | Some("auto") => EmbedDType::Fp32,
        Some(s) => EmbedDType::parse(s).map_err(|e| anyhow::anyhow!(e))?,
    };
    let head = match opts.lm_head_dtype.as_deref() {
        None | Some("") | Some("auto") => embed,
        Some(s) => EmbedDType::parse(s).map_err(|e| anyhow::anyhow!(e))?,
    };
    Ok((embed, head))
}

/// Compress FP32 embeddings / `lm_head` after quantization or when rewriting a
/// packed checkpoint. `auto` (the default) stores tables of at least 32 MiB as
/// F16 and leaves smaller tables in FP32. Explicit `fp32` keeps the exact path.
pub fn apply_embed_compression(model: &mut Model, opts: &ModelLoadOptions) -> anyhow::Result<()> {
    if embed_dtype_is_auto(opts.embed_dtype.as_deref())
        && embed_dtype_is_auto(opts.lm_head_dtype.as_deref())
    {
        if model.is_quantized() {
            model
                .compact_large_embeddings(AUTO_COMPACT_EMBED_BYTES)
                .map_err(|e| anyhow::anyhow!(e))?;
            if model.embed_dtype() != EmbedDType::Fp32 {
                log::info!(
                    "Compacted token embeddings as {} and lm_head as {}",
                    model.embed_dtype().as_str(),
                    model.lm_head_dtype().as_str()
                );
            }
        }
        return Ok(());
    }
    let (embed, head) = parse_embed_dtypes(opts)?;
    if embed == EmbedDType::Fp32 && head == EmbedDType::Fp32 {
        return Ok(());
    }
    anyhow::ensure!(
        model.is_quantized(),
        "--embed-dtype/--lm-head-dtype require a quantized model"
    );
    if model.embedding.compressed.is_some() && model.embed_dtype() != embed {
        anyhow::bail!(
            "checkpoint embeddings are already {}, cannot recompress to {}",
            model.embed_dtype().as_str(),
            embed.as_str()
        );
    }
    model
        .compress_embed_lm_head(embed, head)
        .map_err(|e| anyhow::anyhow!(e))?;
    log::info!(
        "Compressed token embeddings as {} and lm_head as {}",
        model.embed_dtype().as_str(),
        if model.lm_head_q.is_some() {
            "packed"
        } else {
            model.lm_head_dtype().as_str()
        }
    );
    Ok(())
}

enum WeightSource {
    Packed(String),
    Gguf(String),
    SafeTensors(String),
    Builtin,
}

fn classify_weight_file(path: &str) -> anyhow::Result<WeightSource> {
    let p = Path::new(path);
    if p.is_dir() {
        return classify_model_dir(p);
    }
    if is_packed_quantized_checkpoint(p)
        .with_context(|| format!("Failed to read model file {path}"))?
    {
        return Ok(WeightSource::Packed(path.to_string()));
    }
    if is_gguf_file(p).with_context(|| format!("Failed to read model file {path}"))?
        || path.ends_with(".gguf")
    {
        return Ok(WeightSource::Gguf(path.to_string()));
    }
    Ok(WeightSource::SafeTensors(path.to_string()))
}

fn classify_model_dir(dir: &Path) -> anyhow::Result<WeightSource> {
    let packed = dir.join("model.bittyq");
    if packed.exists() {
        return Ok(WeightSource::Packed(packed.display().to_string()));
    }
    if let Some(gguf) = first_with_ext(dir, "gguf")? {
        return Ok(WeightSource::Gguf(gguf));
    }
    if dir.join("model.safetensors.index.json").exists()
        || dir.join("model.safetensors").exists()
        || first_with_ext(dir, "safetensors")?.is_some()
    {
        return Ok(WeightSource::SafeTensors(dir.display().to_string()));
    }
    if let Some(bittyq) = first_with_ext(dir, "bittyq")? {
        return Ok(WeightSource::Packed(bittyq));
    }
    anyhow::bail!(
        "directory {} has no SafeTensors, GGUF, or .bittyq weights",
        dir.display()
    )
}

fn first_with_ext(dir: &Path, ext: &str) -> anyhow::Result<Option<String>> {
    let mut matches = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            matches.push(path);
        }
    }
    matches.sort();
    Ok(matches.first().map(|p| p.display().to_string()))
}

fn resolve_weight_source(opts: &ModelLoadOptions) -> anyhow::Result<WeightSource> {
    let n = usize::from(opts.model.is_some())
        + usize::from(opts.gguf.is_some())
        + usize::from(opts.safetensors.is_some());
    anyhow::ensure!(n <= 1, "pass only one of --model, --gguf, or --safetensors");
    if let Some(path) = &opts.model {
        classify_weight_file(path)
    } else if let Some(path) = &opts.gguf {
        // Honor packed magic even if the caller used --gguf/--safetensors.
        match classify_weight_file(path)? {
            WeightSource::Packed(p) => Ok(WeightSource::Packed(p)),
            _ => Ok(WeightSource::Gguf(path.clone())),
        }
    } else if let Some(path) = &opts.safetensors {
        match classify_weight_file(path)? {
            WeightSource::Packed(p) => Ok(WeightSource::Packed(p)),
            WeightSource::Gguf(p) => Ok(WeightSource::Gguf(p)),
            other => Ok(other),
        }
    } else {
        Ok(WeightSource::Builtin)
    }
}

fn reject_packed_requant(opts: &ModelLoadOptions) -> anyhow::Result<()> {
    if opts.quantize.is_some()
        || opts.latent.is_some()
        || opts.quant_bitnet
        || opts.quant_group_size.is_some()
        || opts.quant_a8.is_some()
        || opts.quant_zero_threshold.is_some()
        || opts.quant_outlier_frac.is_some()
    {
        anyhow::bail!(
            "packed quantized checkpoints already contain packed weights; omit --quantize/--quant-*/--latent"
        );
    }
    Ok(())
}

fn load_packed_model(path: &str, opts: &ModelLoadOptions) -> anyhow::Result<LoadedModel> {
    reject_packed_requant(opts)?;
    log::info!(
        "Loading packed quantized checkpoint from {} ({})",
        path,
        if opts.mmap { "mmap" } else { "eager" }
    );
    let defer = lm_head_quant_mode(opts)?.is_some_and(|m| m != LmHeadQuant::F16);
    let model = if opts.mmap {
        Model::load_quantized_mmap_opts(Path::new(path), !defer)
    } else {
        Model::load_quantized_eager(Path::new(path))
    }
    .with_context(|| format!("Failed to load packed quantized checkpoint {path}"))?;
    anyhow::ensure!(
        model.is_quantized(),
        "packed checkpoint did not reconstruct quantized layers"
    );
    anyhow::ensure!(
        model.layers.is_empty(),
        "FP32 layers present after packed checkpoint load"
    );
    log::info!(
        "Packed checkpoint: scheme={:?} layers={} hidden={} a8={}",
        model.bit_layers.as_ref().and_then(|l| l.first()).map(|l| l
            .attention
            .q_proj
            .weight_q
            .config
            .scheme),
        model.bit_layers.as_ref().map(|l| l.len()).unwrap_or(0),
        model.config.hidden_size,
        model
            .bit_layers
            .as_ref()
            .and_then(|l| l.first())
            .map(|l| l.attention.q_proj.a8)
            .unwrap_or(false)
    );
    let mut model = model;
    apply_embed_compression(&mut model, opts)?;
    Ok(LoadedModel {
        model,
        name: "bitllm-model".to_string(),
        source: format!("packed:{}", path),
    })
}

fn apply_kv_cache(
    model: &mut bitllm_runtime::Model,
    opts: &ModelLoadOptions,
) -> anyhow::Result<()> {
    let dtype = match opts.kv_cache.as_deref() {
        None | Some("") => bitllm_runtime::KvCacheDType::Fp32,
        Some(s) => bitllm_runtime::KvCacheDType::parse(s).map_err(|e| anyhow::anyhow!(e))?,
    };
    if dtype != bitllm_runtime::KvCacheDType::Fp32 {
        model.set_kv_cache_dtype(dtype);
        log::info!("KV cache dtype: {}", dtype.as_str());
    }
    Ok(())
}

/// Load a model from a packed quantized checkpoint, GGUF file, SafeTensors
/// file, a cached HuggingFace `org/repo` id, or a built-in config.
pub fn load_model(opts: &ModelLoadOptions) -> anyhow::Result<LoadedModel> {
    let mut resolved = opts.clone();
    if let Some(model) = resolved.model.as_ref() {
        resolved.model = Some(crate::hub::resolve_model_arg(model));
    }
    if let Some(gguf) = resolved.gguf.as_ref() {
        resolved.gguf = Some(crate::hub::resolve_model_arg(gguf));
    }
    if let Some(st) = resolved.safetensors.as_ref() {
        resolved.safetensors = Some(crate::hub::resolve_model_arg(st));
    }
    let opts = &resolved;
    let mut loaded = match resolve_weight_source(opts)? {
        WeightSource::Packed(path) => load_packed_model(&path, opts)?,
        WeightSource::Gguf(gguf_path) => load_gguf_model(&gguf_path, opts)?,
        WeightSource::SafeTensors(st_path) => load_safetensors_model(&st_path, opts)?,
        WeightSource::Builtin => load_builtin_model(opts)?,
    };
    apply_kv_cache(&mut loaded.model, opts)?;
    if let Some(mode) = lm_head_quant_mode(opts)? {
        loaded
            .model
            .apply_lm_head_quant(mode)
            .map_err(|e| anyhow::anyhow!(e))?;
        if mode != LmHeadQuant::F16 {
            loaded.model.prefault_lm_head();
        }
        log::info!(
            "lm_head path: {} (embed={}, lm_head={}, int8_acts={})",
            mode.as_str(),
            loaded.model.embed_dtype().as_str(),
            loaded.model.lm_head_dtype().as_str(),
            loaded.model.lm_head_int8_acts()
        );
    }
    Ok(loaded)
}

static LM_HEAD_DEFAULT: std::sync::Mutex<Option<LmHeadQuant>> = std::sync::Mutex::new(None);

/// Process-wide default used when [`ModelLoadOptions::lm_head_quant`] is
/// unset, so `serve` hot-swaps keep the CLI `--lm-head-quant` choice.
pub fn set_default_lm_head_quant(mode: LmHeadQuant) {
    *LM_HEAD_DEFAULT.lock().unwrap_or_else(|e| e.into_inner()) = Some(mode);
}

/// Resolve the runtime `lm_head` mode. `None` keeps the loaded storage.
/// An explicit `--embed-dtype` / `--lm-head-dtype` wins over `auto`.
fn lm_head_quant_mode(opts: &ModelLoadOptions) -> anyhow::Result<Option<LmHeadQuant>> {
    let raw = opts.lm_head_quant.as_deref();
    if raw == Some("keep") {
        return Ok(None);
    }
    let mode = match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => LmHeadQuant::parse(v),
        None => match *LM_HEAD_DEFAULT.lock().unwrap_or_else(|e| e.into_inner()) {
            Some(m) => Ok(m),
            None => LmHeadQuant::resolve(None),
        },
    }
    .map_err(|e| anyhow::anyhow!(e))?;
    if mode == LmHeadQuant::Auto
        && !(embed_dtype_is_auto(opts.embed_dtype.as_deref())
            && embed_dtype_is_auto(opts.lm_head_dtype.as_deref()))
    {
        return Ok(None);
    }
    Ok(Some(mode))
}

fn load_gguf_model(gguf_path: &str, opts: &ModelLoadOptions) -> anyhow::Result<LoadedModel> {
    log::info!("Loading GGUF model from {}", gguf_path);
    let loader = bitllm_runtime::gguf::GgufLoader::load(gguf_path)
        .with_context(|| format!("Failed to load GGUF {}", gguf_path))?;
    let model_config = loader
        .config_from_metadata()
        .ok_or_else(|| anyhow::anyhow!("Could not extract config from GGUF metadata"))?;
    let name = loader
        .metadata_str("general.name")
        .map(|s| s.to_string())
        .unwrap_or_else(|| "bitllm-model".to_string());
    log::info!(
        "GGUF config: {} layers, {} hidden, {} heads",
        model_config.num_layers,
        model_config.hidden_size,
        model_config.num_heads
    );
    let model = if gguf_has_native_ternary(&loader) {
        log::info!("Loading GGUF native ternary tensors (TQ1_0/TQ2_0/I2_S) without requantization");
        load_gguf_native_ternary(&loader, &model_config).map_err(|e| anyhow::anyhow!(e))?
    } else {
        let mut model = Model::new(model_config.clone());
        load_gguf_weights(&mut model, &loader, opts.device, &model_config);
        model
    };
    let model = finish_load(model, opts)?;
    Ok(LoadedModel {
        model,
        name,
        source: format!("gguf:{}", gguf_path),
    })
}

fn resolve_config_json(st_path: &str, opts: &ModelLoadOptions) -> anyhow::Result<ModelConfig> {
    if let Some(cj_path) = &opts.config_json {
        let json = std::fs::read_to_string(cj_path)
            .with_context(|| format!("Failed to read {}", cj_path))?;
        return ModelConfig::from_huggingface_json(&json)
            .map_err(|e| anyhow::anyhow!("Failed to parse config {}: {}", cj_path, e));
    }
    let path = Path::new(st_path);
    let config_path = if path.is_dir() {
        path.join("config.json")
    } else {
        path.parent().unwrap_or(Path::new(".")).join("config.json")
    };
    if config_path.exists() {
        let json = std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        ModelConfig::from_huggingface_json(&json)
            .map_err(|e| anyhow::anyhow!("Failed to parse config {}: {}", config_path.display(), e))
    } else {
        log::warn!("No config.json found, using tiny_test defaults");
        Ok(ModelConfig::tiny_test())
    }
}

fn load_safetensors_model(st_path: &str, opts: &ModelLoadOptions) -> anyhow::Result<LoadedModel> {
    log::info!("Loading SafeTensors model from {}", st_path);
    let archive = SafeTensorsArchive::open(st_path)
        .with_context(|| format!("Failed to load SafeTensors {}", st_path))?;
    let model_config = resolve_config_json(st_path, opts)?;

    let name = archive
        .metadata()
        .get("model_name")
        .cloned()
        .unwrap_or_else(|| "bitllm-model".to_string());

    log::info!(
        "SafeTensors config: {} layers, {} hidden, {} heads ({})",
        model_config.num_layers,
        model_config.hidden_size,
        model_config.num_heads,
        if archive.is_sharded() {
            "sharded"
        } else {
            "single-file"
        }
    );

    let model = if archive_has_hf_packed_bitnet(&archive) {
        log::info!("Loading HuggingFace BitNet packed U8 ternary weights without requantization");
        load_hf_bitnet_native(&archive, &model_config).map_err(|e| anyhow::anyhow!(e))?
    } else {
        let mut model = Model::new(model_config.clone());
        // Load FP32 first so latent restore and scheme-specific QuantConfig
        // both see the original projections. Quantization happens in finish_load.
        let stats = load_safetensors_archive_weights(&mut model, &archive, &model_config, None);
        log::info!(
            "Loaded {} tensors, skipped {}",
            stats.loaded,
            stats.skipped.len()
        );
        if !stats.skipped.is_empty() {
            log::debug!("Skipped tensors: {:?}", stats.skipped);
        }
        model
    };
    let model = finish_load(model, opts)?;
    let kind = if archive.is_sharded() {
        "safetensors-sharded"
    } else {
        "safetensors"
    };
    Ok(LoadedModel {
        model,
        name,
        source: format!("{kind}:{st_path}"),
    })
}

fn load_builtin_model(opts: &ModelLoadOptions) -> anyhow::Result<LoadedModel> {
    let model_config = match opts.config.as_str() {
        "small" => ModelConfig::llama_small(),
        _ => ModelConfig::tiny_test(),
    };
    let model = finish_load(Model::new(model_config), opts)?;
    Ok(LoadedModel {
        model,
        name: "bitllm-model".to_string(),
        source: format!("config:{}", opts.config),
    })
}

pub fn load_gguf_weights(
    model: &mut Model,
    loader: &bitllm_runtime::gguf::GgufLoader,
    device: bitllm_tensor::Device,
    config: &ModelConfig,
) {
    use bitllm_runtime::gguf::{to_torch_layout, GgufWeightMapper};

    let mut lm_head_loaded = false;
    for name in loader.tensor_names() {
        let target = GgufWeightMapper::map_weight(name);
        if matches!(target, bitllm_runtime::WeightTarget::LmHead) {
            lm_head_loaded = true;
        }
        let tensor = match loader.load_tensor(name) {
            Ok(t) => t,
            Err(e) => {
                log::warn!("Failed to load tensor '{}': {}", name, e);
                continue;
            }
        };

        let tensor = to_torch_layout(tensor);
        let tensor = if device != bitllm_tensor::Device::Cpu {
            tag_tensor_device(tensor, device)
        } else {
            tensor
        };

        if !bitllm_runtime::apply_weight_target(model, &target, tensor) {
            log::debug!("Skipping tensor '{}'", name);
        }
    }

    // Handle tied word embeddings: if the config says to tie embeddings and
    // the model doesn't have a separate output weight, copy embedding to lm_head.
    if config.tie_word_embeddings || !lm_head_loaded {
        model.tie_embeddings();
    }
}

fn tag_tensor_device(
    tensor: bitllm_tensor::Tensor,
    device: bitllm_tensor::Device,
) -> bitllm_tensor::Tensor {
    use bitllm_tensor::Tensor;
    let mut t = Tensor::on_device(tensor.shape(), tensor.dtype(), device);
    t.data_mut().copy_from_slice(tensor.data());
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitllm_runtime::config::Architecture;
    use bitllm_runtime::gguf::GgufLoader;

    // Regression guard for the GGUF q/k layout bug: official Qwen2.5 (and
    // other non-interleaved-RoPE) GGUFs store `attn_q`/`attn_k` in plain torch
    // order. A mistaken RoPE-half "de-interleave" of these rows scrambled the
    // projections (ppl 5.77 -> 31K-63K). This test loads a synthetic Qwen-style
    // GGUF through the real server loader path and asserts q/k/v keep the exact
    // plain torch layout that llama.cpp converters emit.

    // --- minimal GGUF v3 writer (self-contained; mirrors runtime test helpers) ---
    fn w_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn w_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn w_str(buf: &mut Vec<u8>, s: &str) {
        w_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    fn w_kv_string(buf: &mut Vec<u8>, key: &str, val: &str) {
        w_str(buf, key);
        w_u32(buf, 8);
        w_str(buf, val);
    }

    fn w_kv_u64(buf: &mut Vec<u8>, key: &str, val: u64) {
        w_str(buf, key);
        w_u32(buf, 10);
        w_u64(buf, val);
    }

    fn w_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        w_str(buf, key);
        w_u32(buf, 6);
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn w_kv_string_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
        w_str(buf, key);
        w_u32(buf, 9); // array
        w_u32(buf, 8); // element type: string
        w_u64(buf, items.len() as u64);
        for s in items {
            w_str(buf, s);
        }
    }

    /// Build a Qwen-shaped GGUF v3, F32. `tensors` are
    /// `(name, ggml_dims, torch_row_major_data)` where `ggml_dims` is the
    /// declared GGUF dims (reverse of the logical torch shape).
    fn build_qwen_gguf(tensors: &[(&str, &[u64], &[f32])]) -> Vec<u8> {
        let mut buf = Vec::new();
        w_u32(&mut buf, 0x4655_4747); // GGUF magic
        w_u32(&mut buf, 3); // version

        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, 11); // metadata kv count

        w_kv_string(&mut buf, "general.architecture", "qwen2");
        w_kv_u64(&mut buf, "general.alignment", 32);
        w_kv_u64(&mut buf, "qwen2.block_count", 1);
        w_kv_u64(&mut buf, "qwen2.embedding_length", 8);
        w_kv_u64(&mut buf, "qwen2.attention.head_count", 2);
        w_kv_u64(&mut buf, "qwen2.attention.head_count_kv", 1);
        w_kv_u64(&mut buf, "qwen2.attention.key_length", 4);
        w_kv_u64(&mut buf, "qwen2.context_length", 32);
        w_kv_f32(&mut buf, "qwen2.layer_norm_rms_epsilon", 1e-5);
        w_kv_f32(&mut buf, "qwen2.rope.freq_base", 1e6);
        w_kv_string_array(
            &mut buf,
            "tokenizer.ggml.tokens",
            &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"],
        );

        let mut data_offset = 0u64;
        for (name, dims, data) in tensors.iter().copied() {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &d in dims {
                w_u64(&mut buf, d);
            }
            w_u32(&mut buf, 0); // GgmlType::F32
            w_u64(&mut buf, data_offset);
            data_offset += (data.len() * 4) as u64;
        }
        let header_end = buf.len() as u64;
        let data_start = (header_end + 31) & !31;
        buf.extend(std::iter::repeat_n(0u8, (data_start - header_end) as usize));

        for (_name, _dims, data) in tensors.iter().copied() {
            for &val in data {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        buf
    }

    /// Deterministic row-distinct data so any row reorder is caught.
    fn seq(n: usize, base: f32) -> Vec<f32> {
        (0..n).map(|i| base + (i as f32) * 0.5).collect()
    }

    fn load_test_model(gguf_bytes: Vec<u8>) -> (Model, ModelConfig) {
        let dir = std::env::temp_dir().join("bitllm_server_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!(
            "qwen_regress_{:?}.gguf",
            std::thread::current().id()
        ));
        std::fs::write(&path, &gguf_bytes).unwrap();
        let loader = GgufLoader::load(&path).unwrap();
        let config = loader
            .config_from_metadata()
            .expect("config from test GGUF metadata");
        assert_eq!(config.architecture, Architecture::Qwen2);
        assert_eq!(config.head_dim(), 4);
        let mut model = Model::new(config.clone());
        load_gguf_weights(&mut model, &loader, bitllm_tensor::Device::Cpu, &config);
        std::fs::remove_file(&path).ok();
        (model, config)
    }

    #[test]
    fn qwen_gguf_attn_projections_keep_plain_torch_layout() {
        // torch [out, in]: q/o = [8, 8] (2 heads x head_dim 4), k/v = [4, 8].
        // GGUF declares dims reversed (ggml ne order); data is torch row-major.
        let q = seq(8 * 8, 100.0);
        let k = seq(4 * 8, 300.0);
        let v = seq(4 * 8, 500.0);
        let o = seq(8 * 8, 700.0);
        let q_bias = seq(8, 900.0);
        let k_bias = seq(4, 950.0);
        let v_bias = seq(4, 980.0);
        let ffn_gate = seq(8 * 8, 2000.0);
        let ffn_down = seq(8 * 8, 3000.0);
        let ffn_up = seq(8 * 8, 4000.0);
        let attn_norm = seq(8, 5000.0);
        let ffn_norm = seq(8, 6000.0);
        let output_norm = seq(8, 7000.0);

        let gguf = build_qwen_gguf(&[
            ("blk.0.attn_q.weight", &[8, 8], &q),
            ("blk.0.attn_k.weight", &[8, 4], &k),
            ("blk.0.attn_v.weight", &[8, 4], &v),
            ("blk.0.attn_output.weight", &[8, 8], &o),
            ("blk.0.attn_q.bias", &[8], &q_bias),
            ("blk.0.attn_k.bias", &[4], &k_bias),
            ("blk.0.attn_v.bias", &[4], &v_bias),
            ("blk.0.ffn_gate.weight", &[8, 8], &ffn_gate),
            ("blk.0.ffn_down.weight", &[8, 8], &ffn_down),
            ("blk.0.ffn_up.weight", &[8, 8], &ffn_up),
            ("blk.0.attn_norm.weight", &[8], &attn_norm),
            ("blk.0.ffn_norm.weight", &[8], &ffn_norm),
            ("output_norm.weight", &[8], &output_norm),
        ]);

        let (model, _config) = load_test_model(gguf);
        let att = &model.layers[0].attention;

        assert_eq!(att.q_proj.weight.shape(), &[8, 8]);
        assert_eq!(att.q_proj.weight.as_f32_slice(), &q[..]);
        assert_eq!(att.k_proj.weight.shape(), &[4, 8]);
        assert_eq!(att.k_proj.weight.as_f32_slice(), &k[..]);
        assert_eq!(att.v_proj.weight.shape(), &[4, 8]);
        assert_eq!(att.v_proj.weight.as_f32_slice(), &v[..]);
        assert_eq!(att.o_proj.weight.shape(), &[8, 8]);
        assert_eq!(att.o_proj.weight.as_f32_slice(), &o[..]);

        assert_eq!(
            att.q_proj.bias.as_ref().unwrap().as_f32_slice(),
            &q_bias[..]
        );
        assert_eq!(
            att.k_proj.bias.as_ref().unwrap().as_f32_slice(),
            &k_bias[..]
        );
        assert_eq!(
            att.v_proj.bias.as_ref().unwrap().as_f32_slice(),
            &v_bias[..]
        );
    }

    #[test]
    fn qwen_gguf_round_trip_rejects_unneeded_qk_repack() {
        // Reproduce the interleaved q/k layout the old de-interleave expected
        // and assert the loader does NOT try to un-do it (real GGUFs are plain).
        let mut q_interleaved = seq(8 * 8, 100.0);
        let hd = 4usize;
        let n_heads = 2usize;
        let inner = 8usize;
        // torch row r -> interleaved row r_g, then restore torch order manually.
        let perm: Vec<usize> = (0..n_heads * hd)
            .map(|r| {
                let d_lo = r % (hd / 2);
                let d_hi = (r / (hd / 2)) % 2;
                hd * (r / hd) + 2 * d_lo + d_hi
            })
            .collect();
        let src = q_interleaved.clone();
        for r in 0..n_heads * hd {
            for c in 0..inner {
                q_interleaved[perm[r] * inner + c] = src[r * inner + c];
            }
        }

        let gguf = build_qwen_gguf(&[
            ("blk.0.attn_q.weight", &[8, 8], &q_interleaved),
            ("blk.0.attn_k.weight", &[8, 4], &seq(4 * 8, 300.0)),
            ("blk.0.attn_v.weight", &[8, 4], &seq(4 * 8, 500.0)),
            ("blk.0.attn_output.weight", &[8, 8], &seq(8 * 8, 700.0)),
        ]);

        let (model, _config) = load_test_model(gguf);
        // Whatever the file contains, it is stored verbatim (plain pass-through).
        assert_eq!(
            model.layers[0].attention.q_proj.weight.as_f32_slice(),
            &q_interleaved[..]
        );
    }

    #[test]
    fn real_gemma2_checkpoint_loads_zero_skips() {
        let dir = "/tmp/opencode/models/gemma2";
        if !std::path::Path::new(dir).join("model.safetensors").exists() {
            eprintln!("skipping: {} not present", dir);
            return;
        }
        let json = std::fs::read_to_string(format!("{}/config.json", dir)).unwrap();
        let config = bitllm_runtime::ModelConfig::from_huggingface_json(&json).unwrap();
        let loader =
            bitllm_runtime::SafeTensorsLoader::load(format!("{}/model.safetensors", dir)).unwrap();
        let mut model = Model::new(config.clone());
        let stats = bitllm_runtime::load_safetensors_weights(&mut model, &loader, &config, None);

        assert!(stats.skipped.is_empty(), "skipped: {:?}", stats.skipped);
        assert_eq!(stats.loaded, loader.tensor_names().len());

        assert!(config.post_ffn_norm, "gemma2 must use post-FFN norm");
        assert!(
            config.one_centered_norm,
            "gemma2 must use one-centered RMSNorm"
        );
        assert_eq!(config.attn_logit_softcap, Some(50.0));
        assert_eq!(config.final_logit_softcap, Some(30.0));

        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }

    #[test]
    fn real_phi_checkpoint_loads_zero_skips() {
        let dir = "/tmp/opencode/models/phi";
        if !std::path::Path::new(dir).join("model.safetensors").exists() {
            eprintln!("skipping: {} not present", dir);
            return;
        }
        let json = std::fs::read_to_string(format!("{}/config.json", dir)).unwrap();
        let config = bitllm_runtime::ModelConfig::from_huggingface_json(&json).unwrap();
        let loader =
            bitllm_runtime::SafeTensorsLoader::load(format!("{}/model.safetensors", dir)).unwrap();
        let mut model = Model::new(config.clone());
        let stats = bitllm_runtime::load_safetensors_weights(&mut model, &loader, &config, None);

        assert!(stats.skipped.is_empty(), "skipped: {:?}", stats.skipped);

        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }

    #[test]
    fn real_llama_checkpoint_loads_zero_skips() {
        let dir = "/tmp/opencode/models/llama";
        if !std::path::Path::new(dir).join("model.safetensors").exists() {
            eprintln!("skipping: {} not present", dir);
            return;
        }
        let json = std::fs::read_to_string(format!("{}/config.json", dir)).unwrap();
        let config = bitllm_runtime::ModelConfig::from_huggingface_json(&json).unwrap();
        let loader =
            bitllm_runtime::SafeTensorsLoader::load(format!("{}/model.safetensors", dir)).unwrap();
        let mut model = Model::new(config.clone());
        let stats = bitllm_runtime::load_safetensors_weights(&mut model, &loader, &config, None);

        assert!(stats.skipped.is_empty(), "skipped: {:?}", stats.skipped);

        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }

    #[test]
    fn real_smollm2_checkpoint_loads_zero_skips() {
        let dir = "/tmp/opencode/models/smollm2";
        if !std::path::Path::new(dir).join("model.safetensors").exists() {
            eprintln!("skipping: {} not present", dir);
            return;
        }
        let json = std::fs::read_to_string(format!("{}/config.json", dir)).unwrap();
        let config = bitllm_runtime::ModelConfig::from_huggingface_json(&json).unwrap();
        let loader =
            bitllm_runtime::SafeTensorsLoader::load(format!("{}/model.safetensors", dir)).unwrap();
        let mut model = Model::new(config.clone());
        let stats = bitllm_runtime::load_safetensors_weights(&mut model, &loader, &config, None);

        assert!(stats.skipped.is_empty(), "skipped: {:?}", stats.skipped);

        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }

    fn load_real_gguf(path: &str) -> Option<(Model, ModelConfig, usize)> {
        let loader = GgufLoader::load(path).ok()?;
        let config = loader.config_from_metadata()?;
        let mut model = Model::new(config.clone());
        load_gguf_weights(&mut model, &loader, bitllm_tensor::Device::Cpu, &config);
        let n = loader.tensor_names().len();
        Some((model, config, n))
    }

    #[test]
    fn real_smollm2_gguf_loads_finite_logits() {
        let path = "/tmp/opencode/models/smollm2/SmolLM2-135M-Instruct-F16.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: {} not present", path);
            return;
        }
        let (mut model, config, _n) = load_real_gguf(path).unwrap();
        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }

    #[test]
    fn real_qwen_gguf_loads_finite_logits() {
        let path = "/tmp/opencode/models/qwen25/qwen2.5-0.5b-instruct-fp16.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: {} not present", path);
            return;
        }
        let (mut model, config, _n) = load_real_gguf(path).unwrap();
        let logits = model.forward_slot(&[3, 4, 5], 0, None);
        assert_eq!(logits.shape(), &[3, config.vocab_size]);
        for &l in logits.as_f32_slice().iter().take(1000) {
            assert!(l.is_finite(), "non-finite logit {l}");
        }
    }
}
