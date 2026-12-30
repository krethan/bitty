//! Held-out sliding-window perplexity of a packed `.bittyq` (or any model the
//! `bitllm` loader accepts) on a text corpus, using the same non-overlapping
//! windows as the `run_benchmarks real-qat` harness: windows of `ctx + 1`
//! tokens starting every `ctx` tokens, scoring every next-token prediction.
//!
//! Usage:
//!   bittyq_ppl <model.bittyq> <tokenizer.json> <corpus.txt> <ctx> <max_tokens> [start_token]
//!
//! `max_tokens` caps the evaluated slice (0 = to the end of the corpus);
//! `start_token` (default 0) skips that many tokens first, so one corpus file
//! can hold several held-out slices.
//!
//! Activations follow the runtime default (INT8 for quantized decode paths);
//! set `BITTY_ACT_QUANT=fp32` to match the FP32-activation harness numbers.

use bitllm_server::loader::{load_model, ModelLoadOptions};
use bitllm_tokenizer::BpeTokenizer;

fn ln_softmax(row: &[f32], target: usize) -> f64 {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    row[target] as f64 - lse
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "usage: bittyq_ppl <model.bittyq> <tokenizer.json> <corpus.txt> <ctx> <max_tokens> [start_token]"
        );
        std::process::exit(2);
    }
    let model_path = &args[1];
    let tok_path = &args[2];
    let corpus_path = &args[3];
    let ctx: usize = args[4].parse::<usize>().expect("ctx").max(1);
    let max_tokens: usize = args[5].parse().expect("max_tokens");
    let start: usize = args
        .get(6)
        .map(|s| s.parse().expect("start_token"))
        .unwrap_or(0);

    let loaded = load_model(&ModelLoadOptions {
        model: Some(model_path.clone()),
        ..Default::default()
    })?;
    let mut model = loaded.model;
    let vocab = model.config.vocab_size;
    let tokenizer = BpeTokenizer::load(tok_path).expect("load tokenizer");
    let corpus = std::fs::read_to_string(corpus_path).expect("read corpus");
    let all = tokenizer.encode(&corpus);
    let start = start.min(all.len());
    let end = if max_tokens > 0 {
        (start + max_tokens).min(all.len())
    } else {
        all.len()
    };
    let tokens = &all[start..end];

    let mut sum_nll = 0.0f64;
    let mut n = 0usize;
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        let wend = (i + ctx + 1).min(tokens.len());
        let window = &tokens[i..wend];
        model.clear_cache();
        let logits = model.forward(window);
        let slice = logits.as_f32_slice();
        for t in 0..window.len() - 1 {
            let target = window[t + 1] as usize;
            sum_nll += -ln_softmax(&slice[t * vocab..(t + 1) * vocab], target);
            n += 1;
        }
        i += ctx;
    }
    let nll = sum_nll / n.max(1) as f64;
    println!(
        "{model_path} tokens={} start={start} ctx={ctx} nll/tok={nll:.4} ppl={:.2}",
        tokens.len(),
        nll.exp()
    );
    Ok(())
}
