use bitllm_cognition::{ContextMemory, ContextMemoryConfig};
use rand::{Rng, SeedableRng};
use std::time::Instant;

const DIMS: usize = 4096;
const SEED: u64 = 42;
const KEY_TOKEN: u32 = 1;
const VALUE_TOKEN: u32 = 2;

fn run_trial(
    context_len: usize,
    chunk_items: usize,
    use_hnsw: bool,
    n_trials: usize,
) -> (f32, f64, usize) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);
    let config = ContextMemoryConfig {
        dims: DIMS,
        vocab_size: 1024,
        chunk_items,
        window: 16,
        min_similarity: 0.5,
        seed: SEED,
        use_hnsw,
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

        let query = mem.key(KEY_TOKEN).clone();
        let mut found = false;

        let probe_result = if use_hnsw {
            mem.probe_hnsw(&query).map(|(_, r)| r)
        } else {
            mem.probe(&query).map(|(_, r)| r)
        };

        if let Some(rec) = probe_result {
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
    )
}

fn main() {
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);

    let context_len: usize = std::env::var("CONTEXT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);

    let chunk_sizes = vec![8, 16, 32, 64];

    println!("Flat vs. HNSW ContextMemory probe");
    println!("dims={DIMS} context_len={context_len} n_trials={n_trials}");
    println!();
    println!(
        "{:>8} {:>10} {:>12} {:>12} {:>14}",
        "chunk", "probe", "accuracy", "time_s", "memory_bytes"
    );
    println!("{}", "-".repeat(60));

    for chunk_items in &chunk_sizes {
        let (flat_acc, flat_time, flat_mem) = run_trial(context_len, *chunk_items, false, n_trials);
        let (hnsw_acc, hnsw_time, hnsw_mem) = run_trial(context_len, *chunk_items, true, n_trials);
        println!(
            "{:>8} {:>10} {:>11.1}% {:>12.3} {:>14}",
            chunk_items,
            "flat",
            flat_acc * 100.0,
            flat_time,
            flat_mem
        );
        println!(
            "{:>8} {:>10} {:>11.1}% {:>12.3} {:>14}",
            chunk_items,
            "hnsw",
            hnsw_acc * 100.0,
            hnsw_time,
            hnsw_mem
        );
        println!();
    }
}
