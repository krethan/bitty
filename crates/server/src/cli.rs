use clap::{Args, Parser, Subcommand};
use std::sync::Arc;

use crate::bench::{parse_batch_sizes, run_bench, BenchOptions};
use crate::chat_template::ChatTemplateKind;
use crate::hub::{
    find_tokenizer, list_cached_models, pull_model, resolve_endpoint, resolve_model_arg,
    resolve_token, PullOptions,
};
use crate::loader::{apply_embed_compression, load_model, ModelLoadOptions};
use crate::metrics::Metrics;
use crate::server::{create_router, AppState};
use crate::worker::{InferenceWorker, DEFAULT_MAX_BATCH_SIZE, DEFAULT_QUEUE_CAPACITY};
use bitllm_runtime::{
    DrafterKind, Model, Sampler, SpeculativeConfig, SpeculativeDecoder, DEFAULT_NGRAM_SIZE,
    DEFAULT_SPECULATIVE_TOKENS,
};

#[derive(Parser)]
#[command(
    name = "bitllm",
    version,
    about = "BitLLM - Optimized packed-ternary LLM inference engine"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// Shared weight-source and quantization flags for serve / generate / quantize.
#[derive(Args, Clone)]
pub struct ModelSourceArgs {
    /// Packed quantized checkpoint, GGUF, or SafeTensors path. Format is
    /// auto-detected from magic bytes so `--model model.bittyq` loads packed
    /// weights without `--quantize`.
    #[arg(long)]
    pub model: Option<String>,

    #[arg(long, default_value = "tiny")]
    pub config: String,

    #[arg(long)]
    pub gguf: Option<String>,

    #[arg(long)]
    pub safetensors: Option<String>,

    #[arg(long)]
    pub config_json: Option<String>,

    /// Optional on-load weight quantization: "ternary", "q4", or "binary"
    #[arg(long)]
    pub quantize: Option<String>,

    /// Per-group scale block along the reduction dim (default 64).
    #[arg(long)]
    pub quant_group_size: Option<usize>,

    /// Disable per-token int8 activations (keep the exact f32 path).
    #[arg(long)]
    pub no_quant_a8: bool,

    /// BitNet b1.58 ternary: mean-abs scale and zero threshold 0.5.
    #[arg(long)]
    pub quant_bitnet: bool,

    /// Override the ternary/Q4 zero-state threshold.
    #[arg(long)]
    pub quant_zero_threshold: Option<f32>,

    /// Fraction of largest-magnitude weights kept exact FP32.
    #[arg(long)]
    pub quant_outlier_frac: Option<f64>,

    /// QAT latent checkpoint (`BITTYQAT1` / `QAT_SAVE_LATENT`) restored
    /// onto FP32 projections before quantization.
    #[arg(long)]
    pub latent: Option<String>,

    /// KV-cache quantization: `auto` (default, symmetric int8), `int8`/`q8`,
    /// or `fp32`. Overrides `BITTY_KV_CACHE_QUANT`.
    #[arg(long = "kv-cache-quant", alias = "kv-cache")]
    pub kv_cache: Option<String>,

    /// Shorthand for `--kv-cache q8`.
    #[arg(long)]
    pub kv_q8: bool,

    /// Token embedding storage: `auto` (default: F16 when the FP32 table is
    /// at least 32 MiB), `fp32`, `f16`, or `q8`. Applied after `--quantize`,
    /// native BitNet/GGUF load, or when rewriting a packed `--model`.
    #[arg(long, default_value = "auto")]
    pub embed_dtype: String,

    /// Untied `lm_head` storage: `fp32`, `f16`, or `q8`. Defaults to
    /// `--embed-dtype` when omitted. Tied models always match embeddings.
    #[arg(long)]
    pub lm_head_dtype: Option<String>,

    /// Eagerly read packed `.bittyq` checkpoints onto the heap instead of
    /// memory-mapping them. Packed `serve`/`generate` loads mmap by default.
    #[arg(long)]
    pub no_mmap: bool,

    /// Activation kernel path: `auto` (hybrid INT8 decode / FP32 prefill),
    /// `int8`, or `fp32`. Overrides `BITTY_ACT_QUANT`.
    #[arg(long)]
    pub act_quant: Option<String>,

    /// Runtime `lm_head` path: `auto` (INT8 when the FP32 table would be at least 512 MiB), `int8`, `f16`,
    /// or `fp32`. Overrides `BITTY_LM_HEAD_QUANT`. `convert` only applies an
    /// explicit non-`auto` value.
    #[arg(long)]
    pub lm_head_quant: Option<String>,
}

impl ModelSourceArgs {
    fn to_load_options(&self, device: bitllm_tensor::Device) -> ModelLoadOptions {
        ModelLoadOptions {
            model: self.model.clone(),
            gguf: self.gguf.clone(),
            safetensors: self.safetensors.clone(),
            config_json: self.config_json.clone(),
            config: self.config.clone(),
            quantize: self.quantize.clone(),
            quant_group_size: self.quant_group_size,
            quant_a8: if self.no_quant_a8 { Some(false) } else { None },
            quant_bitnet: self.quant_bitnet,
            quant_zero_threshold: self.quant_zero_threshold,
            quant_outlier_frac: self.quant_outlier_frac,
            latent: self.latent.clone(),
            kv_cache: if self.kv_q8 {
                Some("q8".to_string())
            } else {
                self.kv_cache.clone()
            },
            embed_dtype: Some(self.embed_dtype.clone()),
            lm_head_dtype: self.lm_head_dtype.clone(),
            lm_head_quant: self.lm_head_quant.clone(),
            mmap: !self.no_mmap,
            device,
        }
    }
}

/// Apply `--act-quant` / `BITTY_ACT_QUANT` before the first kernel dispatch.
pub fn apply_act_quant(mode: Option<&str>) -> anyhow::Result<()> {
    let raw = mode
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .or_else(|| std::env::var("BITTY_ACT_QUANT").ok());
    if let Some(raw) = raw {
        let parsed = bitllm_runtime::ActQuantMode::parse(&raw).map_err(|e| anyhow::anyhow!(e))?;
        bitllm_runtime::set_act_quant_mode(parsed);
    }
    Ok(())
}

/// Speculative decoding flags shared by `generate` and `serve`.
#[derive(Args, Clone, Default)]
pub struct SpeculativeArgs {
    /// Smaller/faster target-vocab-compatible draft checkpoint (`.bittyq`,
    /// GGUF, or SafeTensors). Mutually exclusive with `--speculative-ngram`.
    #[arg(long)]
    pub draft_model: Option<String>,

    /// Enable the zero-extra-model prompt-lookup / n-gram drafter.
    #[arg(long)]
    pub speculative_ngram: bool,

    /// N-gram size for `--speculative-ngram` (default 3).
    #[arg(long)]
    pub speculative_ngram_size: Option<usize>,

    /// Draft tokens proposed per verification step (default 4 when a drafter
    /// is enabled).
    #[arg(long)]
    pub speculative_tokens: Option<usize>,
}

impl SpeculativeArgs {
    fn resolve(&self) -> anyhow::Result<Option<ResolvedSpeculative>> {
        if self.draft_model.is_some() && self.speculative_ngram {
            anyhow::bail!("pass only one of --draft-model or --speculative-ngram");
        }
        if self.speculative_ngram_size.is_some() && !self.speculative_ngram {
            anyhow::bail!("--speculative-ngram-size requires --speculative-ngram");
        }
        let enabled = self.draft_model.is_some() || self.speculative_ngram;
        if !enabled {
            if self.speculative_tokens.is_some() {
                anyhow::bail!("--speculative-tokens requires --draft-model or --speculative-ngram");
            }
            return Ok(None);
        }
        let k = self
            .speculative_tokens
            .unwrap_or(DEFAULT_SPECULATIVE_TOKENS)
            .max(1);
        if self.speculative_ngram {
            let n = self
                .speculative_ngram_size
                .unwrap_or(DEFAULT_NGRAM_SIZE)
                .max(1);
            Ok(Some(ResolvedSpeculative {
                draft_path: None,
                config: SpeculativeConfig::ngram(k, n),
            }))
        } else {
            Ok(Some(ResolvedSpeculative {
                draft_path: self.draft_model.clone(),
                config: SpeculativeConfig::draft_model(k),
            }))
        }
    }
}

struct ResolvedSpeculative {
    draft_path: Option<String>,
    config: SpeculativeConfig,
}

fn load_draft_model(
    path: &str,
    source: &ModelSourceArgs,
    target_vocab: usize,
) -> anyhow::Result<Model> {
    let mut opts = source.to_load_options(bitllm_tensor::Device::Cpu);
    opts.model = Some(path.to_string());
    opts.gguf = None;
    opts.safetensors = None;
    let loaded = load_model(&opts)?;
    anyhow::ensure!(
        loaded.model.config.vocab_size == target_vocab,
        "draft model vocab_size {} != target vocab_size {target_vocab}",
        loaded.model.config.vocab_size
    );
    Ok(loaded.model)
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Commands {
    Serve {
        #[arg(short, long, default_value = "127.0.0.1")]
        host: String,

        #[arg(short, long, default_value = "8080")]
        port: u16,

        #[arg(short = 'm', long)]
        model_name: Option<String>,

        #[arg(short, long)]
        tokenizer: Option<String>,

        #[command(flatten)]
        source: ModelSourceArgs,

        #[arg(long, default_value_t = 0)]
        gpu: i32,

        /// Bounded inference queue depth; requests beyond this get a 503.
        #[arg(long, default_value_t = DEFAULT_QUEUE_CAPACITY)]
        queue_depth: usize,

        /// Disable KV-cache prefix reuse across requests.
        #[arg(long)]
        no_prefix_cache: bool,

        /// Prefix-cache memory budget in MiB (default 256). Ignored with
        /// `--no-prefix-cache`.
        #[arg(long, default_value_t = 256)]
        prefix_cache_mb: usize,

        /// Maximum concurrent decode sequences in the continuous batch.
        #[arg(long, default_value_t = DEFAULT_MAX_BATCH_SIZE)]
        max_batch_size: usize,

        /// Chat prompt template: `auto`, `chatml`, `llama3`, `gemma`, or `plain`.
        #[arg(long, default_value = "auto")]
        chat_template: String,

        #[command(flatten)]
        speculative: SpeculativeArgs,
    },
    /// Quantize an FP32/BF16 checkpoint and write a packed `BITTYQNT1` file.
    Quantize {
        #[command(flatten)]
        source: ModelSourceArgs,

        /// Output packed checkpoint path (default extension `.bittyq`).
        #[arg(short, long)]
        output: String,
    },
    /// Convert a checkpoint to packed `.bittyq`. Already-ternary HuggingFace
    /// BitNet and GGUF `TQ1_0`/`TQ2_0`/`I2_S` weights are preserved exactly.
    Convert {
        #[command(flatten)]
        source: ModelSourceArgs,

        /// Output packed checkpoint path (default extension `.bittyq`).
        #[arg(short, long)]
        output: String,
    },
    /// Generate tokens from a packed checkpoint or a freshly quantized model.
    Generate {
        #[command(flatten)]
        source: ModelSourceArgs,

        #[arg(short, long)]
        tokenizer: Option<String>,

        #[arg(short, long, default_value = "Hello", action = clap::ArgAction::Append)]
        prompt: Vec<String>,

        #[arg(long, default_value_t = 32)]
        max_tokens: usize,

        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// Chat template: `auto` (default), `llama3`, `chatml`, `gemma`, or `plain`.
        #[arg(long, default_value = "auto")]
        chat_template: String,

        /// Encode `--prompt` verbatim without wrapping it in a chat template.
        #[arg(long)]
        raw_prompt: bool,

        /// Disable KV-cache prefix reuse.
        #[arg(long)]
        no_prefix_cache: bool,

        /// Prefix-cache memory budget in MiB (default 256).
        #[arg(long, default_value_t = 256)]
        prefix_cache_mb: usize,

        #[command(flatten)]
        speculative: SpeculativeArgs,
    },
    /// Print detected format, architecture, and memory footprint.
    Inspect {
        /// Packed checkpoint, GGUF, SafeTensors file, sharded index, or HF directory.
        model: String,

        #[arg(long)]
        config_json: Option<String>,
    },
    /// Alias for [`Commands::Inspect`].
    Info {
        model: String,

        #[arg(long)]
        config_json: Option<String>,
    },
    /// Download a HuggingFace Hub repo into the local cache.
    Pull {
        /// Hub repo id, e.g. `HuggingFaceTB/SmolLM2-135M-Instruct`.
        repo_id: String,

        /// Branch, tag, or commit SHA.
        #[arg(long, default_value = "main")]
        revision: String,

        /// HuggingFace access token (or `HF_TOKEN`).
        #[arg(long)]
        token: Option<String>,

        /// Hub endpoint (or `HF_ENDPOINT`). Default `https://huggingface.co`.
        #[arg(long)]
        endpoint: Option<String>,

        /// Destination directory (default: cache dir for this repo).
        #[arg(long)]
        output: Option<String>,

        /// Specific weight file, typically a `.gguf` name.
        #[arg(long)]
        file: Option<String>,

        /// Re-download even when a local file already matches remote size.
        #[arg(long)]
        force: bool,

        /// After download, quantize to a packed `.bittyq` checkpoint.
        #[arg(long)]
        quantize: Option<String>,

        /// Per-group scale block along the reduction dim (default 64).
        #[arg(long)]
        quant_group_size: Option<usize>,

        /// Token embedding dtype written into the packed checkpoint.
        #[arg(long, default_value = "auto")]
        embed_dtype: String,

        /// Untied `lm_head` dtype. Defaults to `--embed-dtype`.
        #[arg(long)]
        lm_head_dtype: Option<String>,

        /// Packed checkpoint output path (default: `<cache>/model.bittyq`).
        #[arg(long)]
        bittyq_output: Option<String>,
    },
    /// List locally cached Hub models.
    List,
    /// Alias for [`Commands::List`].
    Models,
    /// Standardized prefill / decode / batched / prefix-cache benchmark.
    Bench {
        /// Path, cached `org/repo` id, or builtin `tiny` / `small`.
        #[arg(short, long, default_value = "tiny")]
        model: String,

        /// Prompt / prefill length in tokens.
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,

        /// Autoregressive decode length in tokens.
        #[arg(long, default_value_t = 64)]
        decode_len: usize,

        /// Comma-separated decode batch sizes.
        #[arg(long, default_value = "1,4")]
        batch_sizes: String,

        /// KV-cache quantization: `auto` (default, symmetric int8), `int8`/`q8`,
        /// or `fp32`. Overrides `BITTY_KV_CACHE_QUANT`.
        #[arg(long = "kv-cache-quant", alias = "kv-cache")]
        kv_cache: Option<String>,

        /// Shorthand for `--kv-cache q8`.
        #[arg(long)]
        kv_q8: bool,

        /// Eagerly read packed `.bittyq` files instead of mmap.
        #[arg(long)]
        no_mmap: bool,

        /// Quantize SafeTensors / GGUF / builtin models on load.
        #[arg(long)]
        quantize: Option<String>,

        /// Per-group scale block when `--quantize` is set.
        #[arg(long)]
        quant_group_size: Option<usize>,

        /// Shared prefix length for a warm TTFT / speedup measurement.
        #[arg(long)]
        prefix_len: Option<usize>,

        /// Untimed warmup iterations.
        #[arg(long, default_value_t = 1)]
        warmup: usize,

        /// Timed iterations (mean).
        #[arg(long, default_value_t = 3)]
        iters: usize,

        /// Alias for `--iters` (kept for `bench --iterations N`).
        #[arg(short, long)]
        iterations: Option<usize>,

        /// Rayon worker threads.
        #[arg(long)]
        threads: Option<usize>,

        /// Machine-readable JSON report.
        #[arg(long)]
        json: bool,

        /// Markdown table report.
        #[arg(long)]
        markdown: bool,

        /// Activation kernel path: `auto` (hybrid), `int8`, or `fp32`.
        #[arg(long)]
        act_quant: Option<String>,

        /// Runtime `lm_head` path: `auto`, `q4`, `int8`, `f16`, or `fp32`.
        #[arg(long)]
        lm_head_quant: Option<String>,
    },
}

pub async fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve {
            host,
            port,
            model_name,
            tokenizer,
            source,
            gpu,
            queue_depth,
            no_prefix_cache,
            prefix_cache_mb,
            max_batch_size,
            chat_template,
            speculative,
        } => {
            let device = resolve_device(gpu);
            apply_act_quant(source.act_quant.as_deref())?;
            if let Some(mode) = source.lm_head_quant.as_deref() {
                let parsed =
                    bitllm_runtime::LmHeadQuant::parse(mode).map_err(|e| anyhow::anyhow!(e))?;
                crate::loader::set_default_lm_head_quant(parsed);
            }
            let opts = source.to_load_options(device);
            let loaded = load_model(&opts)?;
            let architecture = loaded.model.config.architecture.clone();
            let model_name_resolved = model_name.unwrap_or(loaded.name);
            let source_label = loaded.source;
            let spec = speculative.resolve()?;
            let spec_worker = if let Some(resolved) = spec {
                let draft = if let Some(path) = resolved.draft_path.as_deref() {
                    Some(load_draft_model(
                        path,
                        &source,
                        loaded.model.config.vocab_size,
                    )?)
                } else {
                    None
                };
                Some(crate::worker::SpeculativeWorkerConfig {
                    draft,
                    config: resolved.config,
                })
            } else {
                None
            };

            let tok = load_tokenizer(tokenizer.as_deref(), source.model.as_deref())?;
            let template = ChatTemplateKind::parse(&chat_template)
                .map_err(|e| anyhow::anyhow!(e))?
                .resolve(&tok, &architecture);
            log::info!("Chat template: {}", template.as_str());

            let metrics = Arc::new(Metrics::new());
            let prefix = if no_prefix_cache {
                None
            } else {
                Some(bitllm_runtime::PrefixCacheConfig::with_mb(
                    prefix_cache_mb.max(1),
                ))
            };
            let tokenizer = Arc::new(tok);
            let eos = tokenizer.config().eos_token;
            let state = Arc::new(AppState {
                worker: InferenceWorker::with_options(
                    loaded.model,
                    Arc::clone(&metrics),
                    queue_depth,
                    max_batch_size,
                    prefix,
                    spec_worker,
                    Arc::clone(&tokenizer),
                ),
                tokenizer,
                metrics,
                model_name: Arc::new(tokio::sync::RwLock::new(model_name_resolved)),
                model_source: Arc::new(tokio::sync::RwLock::new(source_label)),
                chat_template: template,
                eos_token: eos,
            });

            let router = create_router(state);
            let addr = format!("{}:{}", host, port);
            log::info!("BitLLM server starting on {}", addr);

            let listener = tokio::net::TcpListener::bind(&addr).await?;
            axum::serve(listener, router)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
            log::info!("BitLLM server stopped");
        }
        Commands::Quantize { source, output } | Commands::Convert { source, output } => {
            let already_packed = source.model.as_deref().is_some_and(|p| {
                bitllm_runtime::is_packed_quantized_checkpoint(std::path::Path::new(p))
                    .unwrap_or(false)
            });
            anyhow::ensure!(
                source.quantize.is_some() || already_packed || source.model.is_some() || source.gguf.is_some() || source.safetensors.is_some(),
                "quantize/convert requires --quantize ternary|q4|binary, an already packed --model, or a BitNet/GGUF ternary checkpoint"
            );
            apply_act_quant(source.act_quant.as_deref())?;
            let mut opts = source.to_load_options(bitllm_tensor::Device::Cpu);
            // Keep checkpoints in their stored dtype unless explicitly asked.
            let mode = match source.lm_head_quant.as_deref() {
                Some(v) => bitllm_runtime::LmHeadQuant::parse(v).map_err(|e| anyhow::anyhow!(e))?,
                None => bitllm_runtime::LmHeadQuant::Auto,
            };
            if mode == bitllm_runtime::LmHeadQuant::Auto {
                opts.lm_head_quant = Some("keep".into());
            }
            let mut loaded = load_model(&opts)?;
            anyhow::ensure!(
                loaded.model.is_quantized(),
                "quantize/convert did not produce packed layers (pass --quantize ternary|q4|binary for FP32 checkpoints)"
            );
            apply_embed_compression(&mut loaded.model, &opts)?;
            loaded
                .model
                .save_quantized(std::path::Path::new(&output))
                .map_err(|e| anyhow::anyhow!("failed to write {output}: {e}"))?;
            let nbytes = std::fs::metadata(&output)?.len();
            let fp32_bytes = estimate_fp32_weight_bytes(&loaded.model);
            let ratio = if nbytes > 0 {
                fp32_bytes as f64 / nbytes as f64
            } else {
                0.0
            };
            println!(
                "Wrote packed quantized checkpoint {} ({:.2} MiB, source {})",
                output,
                nbytes as f64 / (1024.0 * 1024.0),
                loaded.source
            );
            println!(
                "architecture={} scheme={} embed={} lm_head={} compression={:.2}x vs FP32 weights ({:.2} MiB -> {:.2} MiB)",
                loaded.model.config.architecture_label(),
                loaded
                    .model
                    .bit_layers
                    .as_ref()
                    .and_then(|l| l.first())
                    .map(|l| format!("{:?}", l.attention.q_proj.weight_q.config.scheme))
                    .unwrap_or_else(|| "unknown".into()),
                loaded.model.embed_dtype().as_str(),
                loaded.model.lm_head_dtype().as_str(),
                ratio,
                fp32_bytes as f64 / (1024.0 * 1024.0),
                nbytes as f64 / (1024.0 * 1024.0)
            );
        }
        Commands::Inspect { model, config_json } | Commands::Info { model, config_json } => {
            print_inspect(&resolve_model_arg(&model), config_json.as_deref())?;
        }
        Commands::Pull {
            repo_id,
            revision,
            token,
            endpoint,
            output,
            file,
            force,
            quantize,
            quant_group_size,
            embed_dtype,
            lm_head_dtype,
            bittyq_output,
        } => {
            let result = pull_model(&PullOptions {
                repo_id: repo_id.clone(),
                revision,
                token: resolve_token(token.as_deref()),
                endpoint: resolve_endpoint(endpoint.as_deref()),
                output: output.map(std::path::PathBuf::from),
                file,
                force,
            })?;
            println!(
                "Pulled {}@{} -> {}",
                result.repo_id,
                result.revision,
                result.cache_dir.display()
            );
            println!("weights: {}", result.weights.display());
            if let Some(scheme) = quantize {
                let out = bittyq_output
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| result.cache_dir.join("model.bittyq"));
                let source = ModelSourceArgs {
                    model: Some(result.weights.display().to_string()),
                    config: "tiny".into(),
                    gguf: None,
                    safetensors: None,
                    config_json: None,
                    quantize: Some(scheme),
                    quant_group_size,
                    no_quant_a8: false,
                    quant_bitnet: false,
                    quant_zero_threshold: None,
                    quant_outlier_frac: None,
                    latent: None,
                    kv_cache: None,
                    kv_q8: false,
                    embed_dtype,
                    lm_head_dtype,
                    no_mmap: false,
                    act_quant: None,
                    lm_head_quant: Some("keep".into()),
                };
                let opts = source.to_load_options(bitllm_tensor::Device::Cpu);
                let mut loaded = load_model(&opts)?;
                anyhow::ensure!(
                    loaded.model.is_quantized(),
                    "quantize did not produce packed layers"
                );
                apply_embed_compression(&mut loaded.model, &opts)?;
                loaded
                    .model
                    .save_quantized(&out)
                    .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", out.display()))?;
                let nbytes = std::fs::metadata(&out)?.len();
                println!(
                    "Wrote packed quantized checkpoint {} ({:.2} MiB)",
                    out.display(),
                    nbytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        Commands::List | Commands::Models => {
            let models = list_cached_models()?;
            if models.is_empty() {
                println!(
                    "No cached models in {}",
                    crate::hub::default_cache_root().display()
                );
            } else {
                println!("{:<40} {:<22} {:>10}  path", "id", "format", "size");
                for m in models {
                    println!(
                        "{:<40} {:<22} {:>8.2} MiB  {}",
                        m.id,
                        m.format,
                        m.bytes as f64 / (1024.0 * 1024.0),
                        m.path.display()
                    );
                }
            }
        }
        Commands::Generate {
            source,
            tokenizer,
            prompt,
            max_tokens,
            temperature,
            chat_template,
            raw_prompt,
            no_prefix_cache,
            prefix_cache_mb,
            speculative,
        } => {
            apply_act_quant(source.act_quant.as_deref())?;
            let opts = source.to_load_options(bitllm_tensor::Device::Cpu);
            let loaded = load_model(&opts)?;
            let mut model = loaded.model;
            if !no_prefix_cache {
                model.enable_prefix_cache(bitllm_runtime::PrefixCacheConfig::with_mb(
                    prefix_cache_mb.max(1),
                ));
            }
            let spec = speculative.resolve()?;
            let mut draft = if let Some(path) = spec.as_ref().and_then(|s| s.draft_path.as_deref())
            {
                Some(load_draft_model(path, &source, model.config.vocab_size)?)
            } else {
                None
            };
            let tok = load_tokenizer(tokenizer.as_deref(), source.model.as_deref())?;
            let sampler = if temperature > 0.0 {
                Sampler::temperature(temperature)
            } else {
                Sampler::greedy()
            };
            let kind = if raw_prompt {
                ChatTemplateKind::Plain
            } else {
                ChatTemplateKind::parse(&chat_template)
                    .map_err(|e| anyhow::anyhow!(e))?
                    .resolve(&tok, &model.config.architecture)
            };
            let prompt: Vec<String> = if raw_prompt || kind == ChatTemplateKind::Plain {
                prompt
            } else {
                prompt
                    .iter()
                    .map(|p| {
                        crate::chat_template::format_chat(
                            &[crate::api::ChatMessage {
                                role: "user".to_string(),
                                content: p.clone(),
                            }],
                            kind,
                        )
                    })
                    .collect()
            };
            let encoded: Vec<Vec<u32>> = prompt.iter().map(|p| tok.encode(p)).collect();
            anyhow::ensure!(
                encoded.iter().all(|t| !t.is_empty()),
                "prompt encoded to an empty token sequence"
            );
            if encoded.len() == 1 {
                let generated = if let Some(resolved) = spec.as_ref() {
                    let draft_ref = match resolved.config.drafter {
                        DrafterKind::DraftModel => draft.as_mut(),
                        DrafterKind::Ngram { .. } => None,
                    };
                    let mut decoder = SpeculativeDecoder::with_sampler(
                        &mut model,
                        draft_ref,
                        resolved.config.clone(),
                        sampler.clone(),
                    );
                    let tokens = decoder.generate(&encoded[0], max_tokens, None);
                    let stats = decoder.stats();
                    eprintln!(
                        "speculative: proposed={} accepted={} acceptance_rate={:.3} mean_accepted_per_step={:.2} steps={}",
                        stats.proposed,
                        stats.accepted,
                        stats.acceptance_rate(),
                        stats.mean_accepted_per_step(),
                        stats.verification_steps
                    );
                    tokens
                } else {
                    model.generate(&encoded[0], max_tokens, &sampler)
                };
                let text = tok.decode(&generated).unwrap_or_else(|_| {
                    generated
                        .iter()
                        .map(|t| t.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                });
                println!("{text}");
            } else if spec.is_some() {
                anyhow::bail!("speculative decoding currently supports a single --prompt");
            } else {
                let refs: Vec<&[u32]> = encoded.iter().map(|t| t.as_slice()).collect();
                let outputs = model.generate_batch(&refs, max_tokens, &sampler, None);
                for (i, generated) in outputs.iter().enumerate() {
                    let text = tok.decode(generated).unwrap_or_else(|_| {
                        generated
                            .iter()
                            .map(|t| t.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    });
                    println!("[{i}] {text}");
                }
            }
        }
        Commands::Bench {
            model,
            prompt_len,
            decode_len,
            batch_sizes,
            kv_cache,
            kv_q8,
            no_mmap,
            quantize,
            quant_group_size,
            prefix_len,
            warmup,
            iters,
            iterations,
            threads,
            json,
            markdown,
            act_quant,
            lm_head_quant,
        } => {
            run_bench(&BenchOptions {
                model,
                prompt_len,
                decode_len,
                batch_sizes: parse_batch_sizes(&batch_sizes)?,
                kv_cache: if kv_q8 { Some("q8".into()) } else { kv_cache },
                mmap: !no_mmap,
                quantize,
                quant_group_size,
                prefix_len,
                warmup,
                iters: iterations.unwrap_or(iters),
                threads,
                json,
                markdown,
                act_quant,
                lm_head_quant,
            })?;
        }
    }

    Ok(())
}

fn resolve_device(gpu: i32) -> bitllm_tensor::Device {
    if gpu >= 0 {
        if bitllm_rocm::is_available() {
            log::info!("Using ROCm GPU device {}", gpu);
            bitllm_tensor::Device::Gpu { device_id: gpu }
        } else {
            log::warn!(
                "GPU {} requested but ROCm not available, falling back to CPU",
                gpu
            );
            bitllm_tensor::Device::Cpu
        }
    } else {
        bitllm_tensor::Device::Cpu
    }
}

fn load_tokenizer(
    path: Option<&str>,
    model: Option<&str>,
) -> anyhow::Result<bitllm_tokenizer::BpeTokenizer> {
    if let Some(path) = path {
        log::info!("Loading tokenizer from {}", path);
        return Ok(bitllm_tokenizer::BpeTokenizer::load(path)?);
    }
    if let Some(model) = model {
        if let Some(tok) = find_tokenizer(model) {
            log::info!("Loading tokenizer from {}", tok.display());
            return Ok(bitllm_tokenizer::BpeTokenizer::load(&tok)?);
        }
    }
    log::info!("No tokenizer specified, using byte-level fallback");
    Ok(create_byte_tokenizer())
}

/// Wait for SIGINT or SIGTERM, then let in-flight requests drain.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => log::info!("SIGINT received, draining in-flight requests"),
        _ = terminate => log::info!("SIGTERM received, draining in-flight requests"),
    }
}

fn estimate_fp32_weight_bytes(model: &Model) -> u64 {
    let cfg = &model.config;
    let hidden = cfg.hidden_size as u64;
    let vocab = cfg.vocab_size as u64;
    let kv = (cfg.num_kv_heads() * cfg.head_dim()) as u64;
    let q = (cfg.num_heads * cfg.head_dim()) as u64;
    let ff = cfg.intermediate_size as u64;
    let layers = cfg.num_layers as u64;
    let mut elems = vocab * hidden; // embeddings
    if !cfg.tie_word_embeddings {
        elems += vocab * hidden;
    }
    elems += hidden; // final norm
    elems += layers
        * (q * hidden
            + kv * hidden
            + kv * hidden
            + hidden * q
            + ff * hidden
            + ff * hidden
            + hidden * ff);
    elems += layers * hidden * 2; // attn + ffn norms
    if cfg.post_attn_norm {
        elems += layers * hidden;
    }
    if cfg.post_ffn_norm {
        elems += layers * hidden;
    }
    elems * 4
}

fn kv_footprint_bytes(cfg: &bitllm_runtime::ModelConfig, q8: bool) -> u64 {
    let elems = (cfg.num_layers * 2 * cfg.num_kv_heads() * cfg.max_seq_len * cfg.head_dim()) as u64;
    if q8 {
        // Q8_0-style: 1 byte payload + 4-byte scale per 32-dim block.
        let blocks = elems.div_ceil(32);
        elems + blocks * 4
    } else {
        elems * 4
    }
}

fn detect_format_label(path: &str) -> String {
    let p = std::path::Path::new(path);
    if p.is_dir() {
        if p.join("model.bittyq").exists() {
            return packed_format_label(&p.join("model.bittyq"));
        }
        if p.join("model.safetensors.index.json").exists() {
            return "sharded SafeTensors".into();
        }
        if p.join("model.safetensors").exists() {
            return "SafeTensors".into();
        }
        return "directory".into();
    }
    if bitllm_runtime::is_packed_quantized_checkpoint(p).unwrap_or(false) {
        return packed_format_label(p);
    }
    if bitllm_runtime::is_gguf_file(p).unwrap_or(false) || path.ends_with(".gguf") {
        return "GGUF".into();
    }
    if path.ends_with("index.json") {
        return "sharded SafeTensors".into();
    }
    "SafeTensors".into()
}

fn packed_format_label(path: &std::path::Path) -> String {
    match bitllm_runtime::peek_packed_header(path) {
        Ok((version, _)) => format!(".bittyq v{version}"),
        Err(_) => ".bittyq".into(),
    }
}

fn print_inspect(path: &str, config_json: Option<&str>) -> anyhow::Result<()> {
    let format = detect_format_label(path);
    let opts = ModelLoadOptions {
        model: Some(path.to_string()),
        config_json: config_json.map(|s| s.to_string()),
        mmap: true,
        lm_head_quant: Some("keep".into()),
        ..Default::default()
    };
    let loaded = load_model(&opts)?;
    let cfg = &loaded.model.config;
    let scheme = loaded
        .model
        .bit_layers
        .as_ref()
        .and_then(|l| l.first())
        .map(|l| format!("{:?}", l.attention.q_proj.weight_q.config.scheme))
        .unwrap_or_else(|| "fp32".into());
    let file_bytes = {
        let p = std::path::Path::new(path);
        if p.is_dir() {
            dir_size(p).unwrap_or(0)
        } else {
            std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
        }
    };

    println!("path: {path}");
    println!("format: {format}");
    println!("architecture: {}", cfg.architecture_label());
    println!(
        "dims: layers={} hidden={} heads={} kv_heads={} head_dim={} vocab={} context={} ff={}",
        cfg.num_layers,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.num_kv_heads(),
        cfg.head_dim(),
        cfg.vocab_size,
        cfg.max_seq_len,
        cfg.intermediate_size
    );
    println!(
        "rope: theta={} scaling={}",
        cfg.rope_theta,
        cfg.rope_scaling
            .as_ref()
            .map(|rs| format!("{} factor={}", rs.r#type, rs.factor))
            .unwrap_or_else(|| "none".into())
    );
    if let Some(rs) = cfg.rope_scaling.as_ref() {
        if rs.is_llama3() {
            println!(
                "rope.llama3: low_freq_factor={} high_freq_factor={} original_max_position_embeddings={}",
                rs.llama3_low_freq_factor(),
                rs.llama3_high_freq_factor(),
                rs.llama3_original_max_position_embeddings()
            );
        }
    }
    println!(
        "features: gqa={} tied_embeddings={} qkv_bias={} qk_norm={} sliding_window={:?} alternating_swa={} softcap_attn={} softcap_final={} query_pre_attn_scalar={:?} embed_scale={:?} post_attn_norm={} post_ffn_norm={} one_centered_norm={}",
        cfg.num_kv_heads() != cfg.num_heads,
        cfg.tie_word_embeddings,
        loaded
            .model
            .layers
            .first()
            .map(|l| l.attention.q_proj.bias.is_some())
            .or_else(|| {
                loaded
                    .model
                    .bit_layers
                    .as_ref()
                    .and_then(|l| l.first())
                    .map(|l| l.attention.q_proj.bias.is_some())
            })
            .unwrap_or(false),
        cfg.qk_norm,
        cfg.sliding_window,
        cfg.sliding_window_alternating,
        cfg.attn_logit_softcap(),
        cfg.final_logit_softcap(),
        cfg.query_pre_attn_scalar,
        cfg.embed_scale,
        cfg.post_attn_norm,
        cfg.post_ffn_norm,
        cfg.one_centered_norm
    );
    println!(
        "bitnet: sub_ln={} activation={:?} native_ternary={}",
        cfg.sub_ln,
        cfg.activation,
        loaded.model.is_quantized()
    );
    println!(
        "quantization: scheme={} embed_dtype={} lm_head_dtype={}",
        scheme,
        loaded.model.embed_dtype().as_str(),
        loaded.model.lm_head_dtype().as_str()
    );
    println!(
        "kernels: simd={} act_quant={}",
        bitllm_runtime::simd_backend_name(),
        bitllm_runtime::act_quant_name(true)
    );
    println!(
        "chat_template: {}",
        ChatTemplateKind::Auto
            .resolve(
                &bitllm_tokenizer::BpeTokenizer::from_vocab_and_merges(
                    std::collections::HashMap::new(),
                    vec![],
                ),
                &cfg.architecture,
            )
            .as_str()
    );
    println!(
        "memory: file={:.2} MiB fp32_weights≈{:.2} MiB kv_fp32≈{:.2} MiB kv_q8≈{:.2} MiB",
        file_bytes as f64 / (1024.0 * 1024.0),
        estimate_fp32_weight_bytes(&loaded.model) as f64 / (1024.0 * 1024.0),
        kv_footprint_bytes(cfg, false) as f64 / (1024.0 * 1024.0),
        kv_footprint_bytes(cfg, true) as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn dir_size(dir: &std::path::Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total += meta.len();
        }
    }
    Ok(total)
}

fn create_byte_tokenizer() -> bitllm_tokenizer::BpeTokenizer {
    let mut vocab = std::collections::HashMap::new();
    for i in 0u32..256 {
        let ch = (i as u8) as char;
        vocab.insert(ch.to_string(), i);
    }
    bitllm_tokenizer::BpeTokenizer::from_vocab_and_merges(vocab, vec![])
}
