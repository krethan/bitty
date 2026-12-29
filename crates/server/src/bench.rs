//! Standardized end-to-end `bitllm bench` measurements.

use crate::hub::resolve_model_arg;
use crate::loader::{load_model, ModelLoadOptions};
use bitllm_runtime::{act_quant_name, simd_backend_name, Model, ModelConfig, PrefixCacheConfig};
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

/// CLI / test inputs for [`run_bench`].
#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub model: String,
    pub prompt_len: usize,
    pub decode_len: usize,
    pub batch_sizes: Vec<usize>,
    pub kv_cache: Option<String>,
    pub mmap: bool,
    pub quantize: Option<String>,
    pub quant_group_size: Option<usize>,
    pub prefix_len: Option<usize>,
    pub warmup: usize,
    pub iters: usize,
    pub threads: Option<usize>,
    pub json: bool,
    pub markdown: bool,
    pub act_quant: Option<String>,
    pub lm_head_quant: Option<String>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            model: "tiny".into(),
            prompt_len: 128,
            decode_len: 64,
            batch_sizes: vec![1, 4],
            kv_cache: None,
            mmap: true,
            quantize: None,
            quant_group_size: None,
            prefix_len: None,
            warmup: 1,
            iters: 3,
            threads: None,
            json: false,
            markdown: false,
            act_quant: None,
            lm_head_quant: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub model: ModelSummary,
    pub load_ms: f64,
    pub prompt_len: usize,
    pub decode_len: usize,
    pub prefill_tok_s: f64,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub itl_ms: f64,
    pub batched: Vec<BatchResult>,
    pub prefix: Option<PrefixResult>,
    pub peak_rss_bytes: Option<u64>,
    pub warmup: usize,
    pub iters: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub id: String,
    pub architecture: String,
    pub format: String,
    pub quantization: String,
    pub embed_dtype: String,
    pub lm_head_dtype: String,
    pub file_size_bytes: u64,
    pub mmap: bool,
    pub simd_backend: String,
    pub act_quant: String,
    pub threads: usize,
    pub kv_cache: String,
    pub layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchResult {
    pub batch: usize,
    pub tok_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrefixResult {
    pub prefix_len: usize,
    pub cold_ttft_ms: f64,
    pub warm_ttft_ms: f64,
    pub speedup: f64,
}

/// Run the standardized benchmark and print table / markdown / JSON.
pub fn run_bench(opts: &BenchOptions) -> anyhow::Result<BenchReport> {
    if let Some(n) = opts.threads {
        anyhow::ensure!(n > 0, "--threads must be >= 1");
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global();
    }
    crate::cli::apply_act_quant(opts.act_quant.as_deref())?;

    let report = measure(opts)?;
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if opts.markdown {
        print!("{}", format_markdown(&report));
    } else {
        print!("{}", format_table(&report));
    }
    Ok(report)
}

fn measure(opts: &BenchOptions) -> anyhow::Result<BenchReport> {
    let load_start = Instant::now();
    let (mut model, summary_base) = load_for_bench(opts)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1e3;

    let dtype = bitllm_runtime::KvCacheQuant::resolve(opts.kv_cache.as_deref())
        .map_err(|e| anyhow::anyhow!(e))?
        .to_dtype_for_config(&model.config);
    model.set_kv_cache_dtype(dtype);

    let max_seq = model.config.max_seq_len.max(2);
    let decode_len = opts.decode_len.max(1).min(max_seq.saturating_sub(1));
    let prompt_len = opts
        .prompt_len
        .max(1)
        .min(max_seq.saturating_sub(decode_len).max(1));
    let vocab = model.config.vocab_size.max(1) as u32;
    let prompt = synth_tokens(prompt_len, vocab, 7);

    for _ in 0..opts.warmup {
        let _ = time_prefill(&mut model, &prompt);
        let _ = time_decode(&mut model, &prompt, decode_len);
    }

    let mut prefill_s = 0.0;
    let mut decode_s = 0.0;
    let iters = opts.iters.max(1);
    for _ in 0..iters {
        prefill_s += time_prefill(&mut model, &prompt);
        decode_s += time_decode(&mut model, &prompt, decode_len);
    }
    prefill_s /= iters as f64;
    decode_s /= iters as f64;

    let mut batched = Vec::new();
    for &batch in &opts.batch_sizes {
        let batch = batch.max(1);
        for _ in 0..opts.warmup {
            let _ = time_batched_decode(&mut model, batch, prompt_len, decode_len, vocab);
        }
        let mut secs = 0.0;
        for _ in 0..iters {
            secs += time_batched_decode(&mut model, batch, prompt_len, decode_len, vocab);
        }
        secs /= iters as f64;
        batched.push(BatchResult {
            batch,
            tok_s: (batch * decode_len) as f64 / secs.max(1e-9),
        });
    }

    let prefix = if let Some(prefix_len) = opts.prefix_len {
        Some(time_prefix(&mut model, prefix_len, prompt_len, vocab)?)
    } else {
        None
    };

    let threads = opts.threads.unwrap_or_else(rayon::current_num_threads);
    let summary = ModelSummary {
        threads,
        kv_cache: dtype.as_str().to_string(),
        simd_backend: simd_backend_name().to_string(),
        ..summary_base
    };

    Ok(BenchReport {
        model: summary,
        load_ms,
        prompt_len,
        decode_len,
        prefill_tok_s: prompt_len as f64 / prefill_s.max(1e-9),
        ttft_ms: prefill_s * 1e3,
        decode_tok_s: decode_len as f64 / decode_s.max(1e-9),
        itl_ms: decode_s * 1e3 / decode_len as f64,
        batched,
        prefix,
        peak_rss_bytes: peak_rss_bytes(),
        warmup: opts.warmup,
        iters,
    })
}

fn load_for_bench(opts: &BenchOptions) -> anyhow::Result<(Model, ModelSummary)> {
    match opts.model.as_str() {
        "tiny" | "small" => {
            let config = if opts.model == "small" {
                ModelConfig::llama_small()
            } else {
                ModelConfig::tiny_test()
            };
            let mut model = Model::new(config);
            if let Some(scheme) = &opts.quantize {
                let spec = bitllm_runtime::QuantLoadSpec {
                    scheme: scheme.clone(),
                    group_size: opts.quant_group_size,
                    a8: None,
                    bitnet: false,
                    zero_threshold: None,
                    outlier_frac: None,
                };
                bitllm_runtime::apply_deploy_quantization(&mut model, Some(&spec), None)
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
            let mode = bitllm_runtime::LmHeadQuant::resolve(opts.lm_head_quant.as_deref())
                .map_err(|e| anyhow::anyhow!(e))?;
            model
                .apply_lm_head_quant(mode)
                .map_err(|e| anyhow::anyhow!(e))?;
            let summary = summarize_loaded(&opts.model, "builtin", &model, 0, false);
            Ok((model, summary))
        }
        other => {
            let resolved = resolve_model_arg(other);
            let load_opts = ModelLoadOptions {
                model: Some(resolved.clone()),
                quantize: opts.quantize.clone(),
                quant_group_size: opts.quant_group_size,
                kv_cache: opts.kv_cache.clone(),
                mmap: opts.mmap,
                lm_head_quant: opts.lm_head_quant.clone(),
                ..Default::default()
            };
            let loaded = load_model(&load_opts)?;
            let format = detect_format(&resolved);
            let bytes = path_size(&resolved);
            let mmap = opts.mmap
                && bitllm_runtime::is_packed_quantized_checkpoint(Path::new(&resolved))
                    .unwrap_or(false);
            let summary = summarize_loaded(&resolved, &format, &loaded.model, bytes, mmap);
            Ok((loaded.model, summary))
        }
    }
}

fn summarize_loaded(
    id: &str,
    format: &str,
    model: &Model,
    file_size_bytes: u64,
    mmap: bool,
) -> ModelSummary {
    let quantization = model
        .bit_layers
        .as_ref()
        .and_then(|l| l.first())
        .map(|l| format!("{:?}", l.attention.q_proj.weight_q.config.scheme))
        .unwrap_or_else(|| "fp32".into());
    ModelSummary {
        id: id.to_string(),
        architecture: model.config.architecture_label(),
        format: format.to_string(),
        quantization,
        embed_dtype: model.embed_dtype().as_str().to_string(),
        lm_head_dtype: if model.lm_head_dtype() == bitllm_runtime::EmbedDType::Q4 {
            "q4".to_string()
        } else if model.lm_head_int8_acts() {
            "int8".to_string()
        } else {
            model.lm_head_dtype().as_str().to_string()
        },
        file_size_bytes,
        mmap,
        simd_backend: simd_backend_name().to_string(),
        act_quant: act_quant_name(true).to_string(),
        threads: rayon::current_num_threads(),
        kv_cache: "fp32".into(),
        layers: model.config.num_layers,
        hidden_size: model.config.hidden_size,
        vocab_size: model.config.vocab_size,
    }
}

fn detect_format(path: &str) -> String {
    let p = Path::new(path);
    if p.is_dir() {
        if p.join("model.bittyq").exists() {
            return packed_label(&p.join("model.bittyq"));
        }
        if p.join("model.safetensors.index.json").exists() {
            return "sharded SafeTensors".into();
        }
        if p.join("model.safetensors").exists() {
            return "SafeTensors".into();
        }
        if p.read_dir()
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("gguf"))
        {
            return "GGUF".into();
        }
        return "directory".into();
    }
    if bitllm_runtime::is_packed_quantized_checkpoint(p).unwrap_or(false) {
        return packed_label(p);
    }
    if bitllm_runtime::is_gguf_file(p).unwrap_or(false) || path.ends_with(".gguf") {
        return "GGUF".into();
    }
    if path.ends_with("index.json") {
        return "sharded SafeTensors".into();
    }
    "SafeTensors".into()
}

fn packed_label(path: &Path) -> String {
    match bitllm_runtime::peek_packed_header(path) {
        Ok((version, _)) => format!(".bittyq v{version}"),
        Err(_) => ".bittyq".into(),
    }
}

fn path_size(path: &str) -> u64 {
    let p = Path::new(path);
    if p.is_file() {
        return p.metadata().map(|m| m.len()).unwrap_or(0);
    }
    if p.is_dir() {
        return dir_bytes(p);
    }
    0
}

fn dir_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total += meta.len();
                }
            }
        }
    }
    total
}

fn synth_tokens(len: usize, vocab: u32, seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| (seed.wrapping_add(i as u32 * 7 + 3)) % vocab.max(1))
        .collect()
}

fn time_prefill(model: &mut Model, prompt: &[u32]) -> f64 {
    model.clear_cache();
    let t0 = Instant::now();
    std::hint::black_box(model.forward_greedy(prompt));
    t0.elapsed().as_secs_f64()
}

fn time_decode(model: &mut Model, prompt: &[u32], decode_len: usize) -> f64 {
    model.clear_cache();
    let mut next = model.forward_greedy(prompt);
    let t0 = Instant::now();
    for _ in 0..decode_len {
        next = model.forward_greedy(&[next]);
    }
    std::hint::black_box(next);
    t0.elapsed().as_secs_f64()
}

fn time_batched_decode(
    model: &mut Model,
    batch: usize,
    prompt_len: usize,
    decode_len: usize,
    vocab: u32,
) -> f64 {
    let prompts: Vec<Vec<u32>> = (0..batch)
        .map(|b| synth_tokens(prompt_len, vocab, 11 + b as u32))
        .collect();
    let refs: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();
    model.reserve_cache_batch(batch);
    let logits = model.prefill_batch(&refs, None);
    let vocab_n = model.config.vocab_size;
    let mut cur: Vec<u32> = logits
        .as_f32_slice()
        .chunks_exact(vocab_n)
        .map(bitllm_runtime::sampler::argmax)
        .collect();
    let mut next = vec![0u32; batch];
    let t0 = Instant::now();
    for _ in 0..decode_len {
        model.decode_batch_greedy(&cur, &mut next);
        std::mem::swap(&mut cur, &mut next);
    }
    std::hint::black_box(&cur);
    t0.elapsed().as_secs_f64()
}

fn time_prefix(
    model: &mut Model,
    prefix_len: usize,
    prompt_len: usize,
    vocab: u32,
) -> anyhow::Result<PrefixResult> {
    let max_seq = model.config.max_seq_len.max(2);
    let prefix_len = prefix_len.max(1).min(max_seq.saturating_sub(2));
    let suffix = prompt_len
        .max(1)
        .min(max_seq.saturating_sub(prefix_len).max(1));
    let shared = synth_tokens(prefix_len, vocab, 11);
    let mut prompt = shared.clone();
    prompt.extend(synth_tokens(suffix, vocab, 99));

    model.enable_prefix_cache(PrefixCacheConfig::with_mb(256));

    model.invalidate_prefix_cache();
    let t0 = Instant::now();
    let _ = model.prefill_with_prefix_cache(&prompt);
    let cold_ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

    model.invalidate_prefix_cache();
    let _ = model.prefill_with_prefix_cache(&shared);
    let t1 = Instant::now();
    let _ = model.prefill_with_prefix_cache(&prompt);
    let warm_ttft_ms = t1.elapsed().as_secs_f64() * 1e3;
    let speedup = if warm_ttft_ms > 0.0 {
        cold_ttft_ms / warm_ttft_ms
    } else {
        0.0
    };
    model.disable_prefix_cache();
    Ok(PrefixResult {
        prefix_len,
        cold_ttft_ms,
        warm_ttft_ms,
        speedup,
    })
}

/// Peak resident set from `/proc/self/status` `VmHWM` (Linux).
pub fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

pub fn format_table(report: &BenchReport) -> String {
    let mut out = String::new();
    let m = &report.model;
    out.push_str("bitllm bench\n");
    out.push_str(&format!("  model:          {}\n", m.id));
    out.push_str(&format!("  architecture:   {}\n", m.architecture));
    out.push_str(&format!("  format:         {}\n", m.format));
    out.push_str(&format!("  quantization:   {}\n", m.quantization));
    out.push_str(&format!(
        "  embed/lm_head:  {} / {}\n",
        m.embed_dtype, m.lm_head_dtype
    ));
    out.push_str(&format!(
        "  file size:      {:.2} MiB\n",
        m.file_size_bytes as f64 / (1024.0 * 1024.0)
    ));
    out.push_str(&format!(
        "  mmap:           {}\n",
        if m.mmap { "yes" } else { "no" }
    ));
    out.push_str(&format!("  simd:           {}\n", m.simd_backend));
    out.push_str(&format!("  act-quant:      {}\n", m.act_quant));
    out.push_str(&format!("  threads:        {}\n", m.threads));
    out.push_str(&format!("  kv-cache:       {}\n", m.kv_cache));
    out.push_str(&format!(
        "  dims:           layers={} hidden={} vocab={}\n",
        m.layers, m.hidden_size, m.vocab_size
    ));
    out.push('\n');
    out.push_str(&format!("load:             {:.2} ms\n", report.load_ms));
    out.push_str(&format!(
        "prefill:          {:.2} tok/s   TTFT {:.2} ms   ({} tokens)\n",
        report.prefill_tok_s, report.ttft_ms, report.prompt_len
    ));
    out.push_str(&format!(
        "decode:           {:.2} tok/s   ITL {:.2} ms    ({} tokens)\n",
        report.decode_tok_s, report.itl_ms, report.decode_len
    ));
    out.push_str("batched decode:\n");
    for b in &report.batched {
        out.push_str(&format!(
            "  batch {:<3}      {:.2} tok/s aggregate\n",
            b.batch, b.tok_s
        ));
    }
    if let Some(p) = &report.prefix {
        out.push_str(&format!(
            "prefix-cache:     cold {:.2} ms  warm {:.2} ms  speedup {:.2}x  (prefix {})\n",
            p.cold_ttft_ms, p.warm_ttft_ms, p.speedup, p.prefix_len
        ));
    }
    match report.peak_rss_bytes {
        Some(b) => out.push_str(&format!(
            "peak RSS:         {:.2} MiB\n",
            b as f64 / (1024.0 * 1024.0)
        )),
        None => out.push_str("peak RSS:         n/a\n"),
    }
    out
}

pub fn format_markdown(report: &BenchReport) -> String {
    let m = &report.model;
    let mut out = String::new();
    out.push_str("| metric | value |\n|---|---|\n");
    out.push_str(&format!("| model | {} |\n", m.id));
    out.push_str(&format!("| architecture | {} |\n", m.architecture));
    out.push_str(&format!("| format | {} |\n", m.format));
    out.push_str(&format!("| quantization | {} |\n", m.quantization));
    out.push_str(&format!(
        "| embed / lm_head | {} / {} |\n",
        m.embed_dtype, m.lm_head_dtype
    ));
    out.push_str(&format!(
        "| file size | {:.2} MiB |\n",
        m.file_size_bytes as f64 / (1024.0 * 1024.0)
    ));
    out.push_str(&format!("| mmap | {} |\n", m.mmap));
    out.push_str(&format!("| simd | {} |\n", m.simd_backend));
    out.push_str(&format!("| act-quant | {} |\n", m.act_quant));
    out.push_str(&format!("| threads | {} |\n", m.threads));
    out.push_str(&format!("| load | {:.2} ms |\n", report.load_ms));
    out.push_str(&format!(
        "| prefill | {:.2} tok/s (TTFT {:.2} ms) |\n",
        report.prefill_tok_s, report.ttft_ms
    ));
    out.push_str(&format!(
        "| decode | {:.2} tok/s (ITL {:.2} ms) |\n",
        report.decode_tok_s, report.itl_ms
    ));
    for b in &report.batched {
        out.push_str(&format!(
            "| batched decode B={} | {:.2} tok/s |\n",
            b.batch, b.tok_s
        ));
    }
    if let Some(p) = &report.prefix {
        out.push_str(&format!(
            "| prefix warm TTFT | {:.2} ms ({:.2}x) |\n",
            p.warm_ttft_ms, p.speedup
        ));
    }
    if let Some(b) = report.peak_rss_bytes {
        out.push_str(&format!(
            "| peak RSS | {:.2} MiB |\n",
            b as f64 / (1024.0 * 1024.0)
        ));
    }
    out
}

/// Parse `--batch-sizes 1,4` into a list of positive batch sizes.
pub fn parse_batch_sizes(s: &str) -> anyhow::Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let n: usize = part
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid --batch-sizes entry '{part}'"))?;
        anyhow::ensure!(n > 0, "--batch-sizes entries must be >= 1");
        out.push(n);
    }
    anyhow::ensure!(!out.is_empty(), "--batch-sizes must list at least one size");
    Ok(out)
}
