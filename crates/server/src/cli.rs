use clap::{Args, Parser, Subcommand};
use std::sync::Arc;

use crate::chat_template::ChatTemplateKind;
use crate::loader::{apply_embed_compression, load_model, ModelLoadOptions};
use crate::metrics::Metrics;
use crate::server::{create_router, AppState};
use crate::worker::{InferenceWorker, DEFAULT_MAX_BATCH_SIZE, DEFAULT_QUEUE_CAPACITY};
use bitllm_runtime::{
    DrafterKind, Model, ModelConfig, Sampler, SpeculativeConfig, SpeculativeDecoder,
    DEFAULT_NGRAM_SIZE, DEFAULT_SPECULATIVE_TOKENS,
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

    /// KV-cache storage: `fp32` (default) or `q8` (symmetric int8).
    #[arg(long, default_value = "fp32")]
    pub kv_cache: String,

    /// Shorthand for `--kv-cache q8`.
    #[arg(long)]
    pub kv_q8: bool,

    /// Token embedding storage in a packed checkpoint: `fp32` (default),
    /// `f16`, or `q8`. Applied after `--quantize` or when rewriting a packed
    /// `--model`. Packed `serve`/`generate` loads use the dtype stored in the
    /// file and ignore this flag.
    #[arg(long, default_value = "fp32")]
    pub embed_dtype: String,

    /// Untied `lm_head` storage: `fp32`, `f16`, or `q8`. Defaults to
    /// `--embed-dtype` when omitted. Tied models always match embeddings.
    #[arg(long)]
    pub lm_head_dtype: Option<String>,

    /// Eagerly read packed `.bittyq` checkpoints onto the heap instead of
    /// memory-mapping them. Packed `serve`/`generate` loads mmap by default.
    #[arg(long)]
    pub no_mmap: bool,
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
            kv_cache: Some(if self.kv_q8 {
                "q8".to_string()
            } else {
                self.kv_cache.clone()
            }),
            embed_dtype: Some(self.embed_dtype.clone()),
            lm_head_dtype: self.lm_head_dtype.clone(),
            mmap: !self.no_mmap,
            device,
        }
    }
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
    Bench {
        #[arg(short, long, default_value = "tiny")]
        model: String,

        #[arg(short, long, default_value = "10")]
        iterations: usize,

        /// KV-cache storage: `fp32` (default) or `q8`.
        #[arg(long, default_value = "fp32")]
        kv_cache: String,

        /// Shorthand for `--kv-cache q8`.
        #[arg(long)]
        kv_q8: bool,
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

            let tok = load_tokenizer(tokenizer.as_deref())?;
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
        Commands::Quantize { source, output } => {
            anyhow::ensure!(
                source.quantize.is_some()
                    || source
                        .model
                        .as_deref()
                        .map(|p| {
                            bitllm_runtime::is_packed_quantized_checkpoint(std::path::Path::new(p))
                                .unwrap_or(false)
                        })
                        .unwrap_or(false),
                "quantize requires --quantize ternary|q4|binary (or an already packed --model)"
            );
            let opts = source.to_load_options(bitllm_tensor::Device::Cpu);
            let mut loaded = load_model(&opts)?;
            anyhow::ensure!(
                loaded.model.is_quantized(),
                "quantize did not produce packed layers"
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
            print_inspect(&model, config_json.as_deref())?;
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
            let tok = load_tokenizer(tokenizer.as_deref())?;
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
            iterations,
            kv_cache,
            kv_q8,
        } => {
            println!(
                "Running benchmark: model={}, iterations={}",
                model, iterations
            );
            let config = match model.as_str() {
                "small" => ModelConfig::llama_small(),
                _ => ModelConfig::tiny_test(),
            };

            let mut m = Model::new(config);
            let dtype = bitllm_runtime::KvCacheDType::parse(if kv_q8 { "q8" } else { &kv_cache })
                .map_err(|e| anyhow::anyhow!(e))?;
            m.set_kv_cache_dtype(dtype);
            let sampler = bitllm_runtime::Sampler::greedy();
            let tokens = vec![0u32; 8];

            let start = std::time::Instant::now();
            for _ in 0..iterations {
                let _ = m.generate(&tokens, 32, &sampler);
            }
            let elapsed = start.elapsed();

            println!("Completed {} iterations in {:.2?}", iterations, elapsed);
            println!("Average: {:.2?} per iteration", elapsed / iterations as u32);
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

fn load_tokenizer(path: Option<&str>) -> anyhow::Result<bitllm_tokenizer::BpeTokenizer> {
    match path {
        Some(path) => {
            log::info!("Loading tokenizer from {}", path);
            Ok(bitllm_tokenizer::BpeTokenizer::load(path)?)
        }
        None => {
            log::info!("No tokenizer specified, using byte-level fallback");
            Ok(create_byte_tokenizer())
        }
    }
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
        if p.join("model.safetensors.index.json").exists() {
            return "sharded SafeTensors".into();
        }
        if p.join("model.safetensors").exists() {
            return "SafeTensors".into();
        }
        if p.join("model.bittyq").exists() {
            return packed_format_label(&p.join("model.bittyq"));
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
    let file_bytes = std::fs::metadata(path)
        .map(|m| m.len())
        .or_else(|_| {
            let p = std::path::Path::new(path);
            if p.is_dir() {
                dir_size(p)
            } else {
                Ok(0)
            }
        })
        .unwrap_or(0);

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
        "quantization: scheme={} embed_dtype={} lm_head_dtype={}",
        scheme,
        loaded.model.embed_dtype().as_str(),
        loaded.model.lm_head_dtype().as_str()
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
