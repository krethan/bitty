use bitllm_cognition::ContextMemoryConfig;
use bitllm_cognitive_model::tasks::{ContextMemoryRecallTask, SyntheticTask};
use bitllm_cognitive_model::{CognitiveCell, TokenDecoder, TokenEncoder};
use rand::SeedableRng;
use std::time::Instant;

fn main() {
    let dims: usize = std::env::var("DIMS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let context_len: usize = std::env::var("CONTEXT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let chunk_items: usize = std::env::var("CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let encoder = TokenEncoder::new(1024, dims, seed);
    let decoder = TokenDecoder::new(encoder.clone());
    let ctx_config = ContextMemoryConfig {
        dims,
        vocab_size: 1024,
        chunk_items,
        window: 16,
        min_similarity: 0.5,
        seed: encoder.seed(),
        use_hnsw: false,
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let task = ContextMemoryRecallTask::new(1024, context_len);

    let start = Instant::now();
    let mut correct = 0;
    let mut last_cell = None;
    for _ in 0..n_trials {
        let mut cell = CognitiveCell::with_context_memory(dims, seed, ctx_config.clone());
        let (input, expected) = task.sample(&mut rng);
        let predicted = task.evaluate(&mut cell, &encoder, &decoder, &input);
        if predicted == expected {
            correct += 1;
        }
        last_cell = Some(cell);
    }
    let elapsed = start.elapsed();
    let cell = last_cell.unwrap();

    println!("CognitiveCell with ContextMemory");
    println!("dims={dims} context_len={context_len} chunk_items={chunk_items} n_trials={n_trials}");
    println!(
        "records={} window={}",
        cell.context_memory.as_ref().unwrap().n_records(),
        cell.context_memory.as_ref().unwrap().window_len()
    );
    println!(
        "accuracy={:.1}% time={:.3}s throughput={:.0} tokens/s memory_bytes={}",
        correct as f32 / n_trials as f32 * 100.0,
        elapsed.as_secs_f64(),
        (n_trials * context_len) as f64 / elapsed.as_secs_f64(),
        cell.context_memory_bytes()
    );
}
