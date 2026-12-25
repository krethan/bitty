use bitllm_cognition::{ContextMemory, ContextMemoryConfig};
use rand::{Rng, SeedableRng};
use std::time::Instant;

const DIMS: usize = 4096;
const SEED: u64 = 42;
const KEY_TOKEN: u32 = 1;
const VALUE_TOKEN: u32 = 2;

fn run_trial(context_len: usize, chunk_items: usize, n_trials: usize) -> (f32, f64, usize, usize) {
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
    let mut last_records = 0;
    let mut last_window = 0;
    for _ in 0..n_trials {
        let mut mem = ContextMemory::new(config.clone());

        let mut tokens: Vec<u32> = (0..context_len).map(|_| rng.gen_range(3..1024)).collect();
        let key_pos = rng.gen_range(0..context_len.saturating_sub(1));
        tokens[key_pos] = KEY_TOKEN;
        tokens[key_pos + 1] = VALUE_TOKEN;

        for &t in &tokens {
            mem.push(t);
        }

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
        last_records = mem.n_records();
        last_window = mem.window_len();
    }
    let elapsed = start.elapsed();
    let memory_bytes = (last_records + last_window) * (DIMS / 8);
    (
        correct as f32 / n_trials as f32,
        elapsed.as_secs_f64(),
        memory_bytes,
        last_records,
    )
}

fn main() {
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);

    let context_lengths = vec![1024, 4096, 16384, 65536];
    let chunk_sizes = vec![8, 16, 32, 64, 128, 256];

    println!("ContextMemory chunk-size tuning");
    println!("dims={DIMS} n_trials={n_trials}");
    println!();
    println!(
        "{:>8} {:>10} {:>10} {:>12} {:>14} {:>10}",
        "context", "chunk", "accuracy", "records", "memory_bytes", "time_s"
    );
    println!("{}", "-".repeat(70));

    for context_len in &context_lengths {
        for chunk_items in &chunk_sizes {
            if *chunk_items >= *context_len {
                continue;
            }
            let (acc, time, mem_bytes, records) = run_trial(*context_len, *chunk_items, n_trials);
            println!(
                "{:>8} {:>10} {:>9.1}% {:>12} {:>14} {:>10.3}",
                context_len,
                chunk_items,
                acc * 100.0,
                records,
                mem_bytes,
                time
            );
        }
        println!();
    }
}
