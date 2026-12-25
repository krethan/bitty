use bitllm_cognitive_model::tasks::LongContextRecallTask;
use bitllm_cognitive_model::{CognitiveCell, SyntheticTask, TokenDecoder, TokenEncoder};
use rand::SeedableRng;
use std::time::Instant;

fn main() {
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let dims_list = vec![1024, 2048, 4096, 8192];
    let context_lengths = vec![64, 256, 1024, 4096, 16384, 32768, 65536];

    println!("Long-context recall scaling");
    println!("n_trials={n_trials} seed={seed}");
    println!();
    println!(
        "{:>6} {:>8} {:>10} {:>14} {:>16}",
        "dims", "context", "accuracy", "total_ms", "tokens_per_sec"
    );
    println!("{}", "-".repeat(62));

    for dims in &dims_list {
        for context_len in &context_lengths {
            let encoder = TokenEncoder::new(1024, *dims, seed);
            let decoder = TokenDecoder::new(encoder.clone());
            let task = LongContextRecallTask::new(1024, *context_len);
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

            let start = Instant::now();
            let mut correct = 0;
            for _ in 0..n_trials {
                let mut cell = CognitiveCell::new(*dims, seed);
                let (input, expected) = task.sample(&mut rng);
                let predicted = task.evaluate(&mut cell, &encoder, &decoder, &input);
                if predicted == expected {
                    correct += 1;
                }
            }
            let elapsed = start.elapsed();
            let total_tokens = n_trials * context_len;
            let tokens_per_sec = total_tokens as f64 / elapsed.as_secs_f64();
            let accuracy = correct as f32 / n_trials as f32;

            println!(
                "{:>6} {:>8} {:>9.1}% {:>14.1} {:>16.0}",
                dims,
                context_len,
                accuracy * 100.0,
                elapsed.as_secs_f64() * 1000.0,
                tokens_per_sec
            );
        }
        println!();
    }
}
