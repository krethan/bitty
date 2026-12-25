use bitllm_cognition::{ContextMemory, ContextMemoryConfig};
use bitllm_cognitive_model::tasks::{LongContextRecallTask, SyntheticTask};
use bitllm_cognitive_model::{CognitiveCell, TokenDecoder, TokenEncoder};
use rand::{Rng, SeedableRng};
use std::time::Instant;

const DIMS: usize = 4096;
const SEED: u64 = 42;
const KEY_TOKEN: u32 = 1;
const VALUE_TOKEN: u32 = 2;

fn dense_baseline(context_len: usize, n_trials: usize) -> (f32, f64, usize) {
    let encoder = TokenEncoder::new(1024, DIMS, SEED);
    let decoder = TokenDecoder::new(encoder.clone());
    let task = LongContextRecallTask::new(1024, context_len);
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);

    let mut correct = 0;
    let start = Instant::now();
    for _ in 0..n_trials {
        let mut cell = CognitiveCell::new(DIMS, SEED);
        let (input, expected) = task.sample(&mut rng);
        let predicted = task.evaluate(&mut cell, &encoder, &decoder, &input);
        if predicted == expected {
            correct += 1;
        }
    }
    let elapsed = start.elapsed();
    // Dense memory stores one key->value pair per adjacent token pair.
    let memory_bytes = context_len * DIMS / 8;
    (
        correct as f32 / n_trials as f32,
        elapsed.as_secs_f64(),
        memory_bytes,
    )
}

fn chunked_recall(context_len: usize, n_trials: usize, chunk_items: usize) -> (f32, f64, usize) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);
    let config = ContextMemoryConfig {
        dims: DIMS,
        vocab_size: 1024,
        chunk_items,
        window: 16,
        min_similarity: 0.5,
        seed: SEED,
        use_hnsw: false,
    };

    let mut correct = 0;
    let start = Instant::now();
    for _ in 0..n_trials {
        let mut mem = ContextMemory::new(config.clone());

        // Build noisy sequence with one KEY->VALUE pair.
        let mut tokens: Vec<u32> = (0..context_len).map(|_| rng.gen_range(3..1024)).collect();
        let key_pos = rng.gen_range(0..context_len.saturating_sub(1));
        tokens[key_pos] = KEY_TOKEN;
        tokens[key_pos + 1] = VALUE_TOKEN;

        for &t in &tokens {
            mem.push(t);
        }

        // Query with the key token.
        let query = mem.key(KEY_TOKEN);
        let mut found = false;
        if let Some((_, rec)) = mem.probe(query) {
            for w in rec.tokens.windows(2) {
                if w[0] == KEY_TOKEN && w[1] == VALUE_TOKEN {
                    found = true;
                    break;
                }
            }
        }
        if !found {
            for w in mem.window_tokens().windows(2) {
                if w[0] == KEY_TOKEN && w[1] == VALUE_TOKEN {
                    found = true;
                    break;
                }
            }
        }
        if found {
            correct += 1;
        }
    }
    let elapsed = start.elapsed();

    // Measure footprint of a memory after one representative fill.
    let mut mem = ContextMemory::new(config);
    let representative: Vec<u32> = (0..context_len).map(|_| rng.gen_range(3..1024)).collect();
    for &t in &representative {
        mem.push(t);
    }
    let memory_bytes = mem.memory_bytes();

    (
        correct as f32 / n_trials as f32,
        elapsed.as_secs_f64(),
        memory_bytes,
    )
}

fn main() {
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);

    let context_lengths = vec![256, 1024, 4096, 16384, 32768, 65536];

    println!("Chunked vs. dense long-context recall");
    println!("dims={DIMS} n_trials={n_trials}");
    println!();
    println!(
        "{:>8} {:>12} {:>10} {:>14}  {:>12} {:>10} {:>14} {:>12}",
        "context",
        "dense_acc",
        "dense_s",
        "dense_bytes",
        "chunk_acc",
        "chunk_s",
        "chunk_bytes",
        "compression"
    );
    println!("{}", "-".repeat(98));

    for context_len in &context_lengths {
        let (dense_acc, dense_s, dense_bytes) = dense_baseline(*context_len, n_trials);
        // Use chunk size ~sqrt(context_len) for a memory/scan trade-off.
        let chunk_items = (*context_len as f64).sqrt().ceil() as usize;
        let (chunk_acc, chunk_s, chunk_bytes) = chunked_recall(*context_len, n_trials, chunk_items);
        let compression = dense_bytes as f64 / chunk_bytes as f64;

        println!(
            "{:>8} {:>11.1}% {:>10.3} {:>14}  {:>11.1}% {:>10.3} {:>14} {:>11.1}x",
            context_len,
            dense_acc * 100.0,
            dense_s,
            dense_bytes,
            chunk_acc * 100.0,
            chunk_s,
            chunk_bytes,
            compression
        );
    }
}
