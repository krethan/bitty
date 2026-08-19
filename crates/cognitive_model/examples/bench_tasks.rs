use bitllm_cognitive_model::measure_default_tasks;

fn main() {
    let dims: usize = std::env::var("DIMS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let n_trials: usize = std::env::var("TRIALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    println!("Bitty Cognitive Core — synthetic task benchmark");
    println!("dims={dims}  n_trials={n_trials}  seed={seed}");
    println!();
    println!("{:<24} {:>10} {:>14}", "task", "accuracy", "state_bytes");
    println!("{}", "-".repeat(52));

    for m in measure_default_tasks(dims, n_trials, seed) {
        println!(
            "{:<24} {:>10.2}% {:>14}",
            m.name,
            m.accuracy * 100.0,
            m.state_bytes
        );
    }
}
