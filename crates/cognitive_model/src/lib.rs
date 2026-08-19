//! Bitty Cognitive Core v0.1 — a non-Transformer sequence model built from
//! packed hyperdimensional state.
//!
//! The central idea is that **state**, not attention, carries context.  A
//! `CognitiveCell` folds inputs into a packed bipolar state vector, routes
//! operations, and uses sparse associative memory for explicit storage and
//! retrieval.

pub mod cell;
pub mod encode;
pub mod state;
pub mod tasks;

pub use cell::{CognitiveCell, Operation, Transform};
pub use encode::{special_vector, TokenDecoder, TokenEncoder};
pub use state::CognitiveState;
pub use tasks::{evaluate_task, SyntheticTask};

/// Measurement summary for one synthetic task.
#[derive(Debug, Clone)]
pub struct TaskMeasurement {
    pub name: &'static str,
    pub accuracy: f32,
    pub state_bytes: usize,
    pub trials: usize,
}

/// Measure the cognitive model on a set of synthetic tasks.
///
/// Returns one `TaskMeasurement` per task.  This is intentionally lightweight
/// so it can be run from a unit test or a small binary.
pub fn measure_default_tasks(
    dims: usize,
    n_trials: usize,
    seed: u64,
) -> Vec<TaskMeasurement> {
    use rand::SeedableRng;

    let encoder = TokenEncoder::new(1024, dims, seed);
    let decoder = TokenDecoder::new(encoder.clone());
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    let tasks: Vec<Box<dyn SyntheticTask>> = vec![
        Box::new(tasks::CopyTask::new(1024, 4)),
        Box::new(tasks::ReverseTask::new(1024, 4)),
        Box::new(tasks::AssociativeRecallTask::new(1024, 4)),
        Box::new(tasks::LongContextRecallTask::new(1024, 64)),
        Box::new(tasks::ChainReasoningTask::new(6)),
    ];

    tasks
        .into_iter()
        .map(|task| {
            let mut cell = CognitiveCell::new(dims, seed);
            let name = task.name();
            let accuracy = evaluate_task(&*task, &mut cell, &encoder, &decoder, n_trials, &mut rng);
            TaskMeasurement {
                name,
                accuracy,
                state_bytes: dims / 8,
                trials: n_trials,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitllm_cognition::ContextMemoryConfig;
    use rand::SeedableRng;

    fn setup(dims: usize, seed: u64) -> (CognitiveCell, TokenEncoder, TokenDecoder, rand::rngs::StdRng) {
        let encoder = TokenEncoder::new(1024, dims, seed);
        let decoder = TokenDecoder::new(encoder.clone());
        let cell = CognitiveCell::new(dims, seed);
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        (cell, encoder, decoder, rng)
    }

    #[test]
    fn copy_task_works() {
        let (mut cell, encoder, decoder, mut rng) = setup(4096, 42);
        let task = tasks::CopyTask::new(1024, 4);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 50, &mut rng);
        assert!(
            acc >= 0.9,
            "copy task accuracy too low: {acc}"
        );
    }

    #[test]
    fn reverse_task_works() {
        let (mut cell, encoder, decoder, mut rng) = setup(4096, 42);
        let task = tasks::ReverseTask::new(1024, 4);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 50, &mut rng);
        assert!(
            acc >= 0.9,
            "reverse task accuracy too low: {acc}"
        );
    }

    #[test]
    fn associative_recall_works() {
        let (mut cell, encoder, decoder, mut rng) = setup(4096, 42);
        let task = tasks::AssociativeRecallTask::new(1024, 4);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 50, &mut rng);
        assert!(
            acc >= 0.9,
            "associative recall accuracy too low: {acc}"
        );
    }

    #[test]
    fn long_context_recall_works() {
        let (mut cell, encoder, decoder, mut rng) = setup(4096, 42);
        let task = tasks::LongContextRecallTask::new(1024, 64);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 50, &mut rng);
        assert!(
            acc >= 0.75,
            "long-context recall accuracy too low: {acc}"
        );
    }

    #[test]
    fn chain_reasoning_works() {
        let (mut cell, encoder, decoder, mut rng) = setup(4096, 42);
        let task = tasks::ChainReasoningTask::new(6);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 20, &mut rng);
        assert!(
            acc >= 0.9,
            "chain reasoning accuracy too low: {acc}"
        );
    }

    #[test]
    fn context_memory_recall_works() {
        let dims = 4096;
        let seed = 42;
        let encoder = TokenEncoder::new(1024, dims, seed);
        let decoder = TokenDecoder::new(encoder.clone());
        let ctx_config = ContextMemoryConfig {
            dims,
            vocab_size: 1024,
            chunk_items: 64,
            window: 16,
            min_similarity: 0.5,
            seed: encoder.seed(),
            use_hnsw: false,
        };
        let mut cell = CognitiveCell::with_context_memory(dims, seed, ctx_config);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let task = tasks::ContextMemoryRecallTask::new(1024, 256);
        let acc = evaluate_task(&task, &mut cell, &encoder, &decoder, 50, &mut rng);
        assert!(
            acc >= 0.85,
            "context memory recall accuracy too low: {acc}"
        );
    }
}
