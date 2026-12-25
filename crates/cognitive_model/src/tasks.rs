use rand::Rng;

use crate::cell::{CognitiveCell, Operation};
use crate::encode::{TokenDecoder, TokenEncoder};
use crate::state::CognitiveState;

/// Task evaluator trait.
pub trait SyntheticTask {
    fn name(&self) -> &'static str;

    /// Generate one (input_tokens, expected_output_token) example.
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize);

    /// Run the model on the input tokens and return the predicted token ID.
    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize;
}

/// Copy task: A B C D -> A.
pub struct CopyTask {
    vocab_size: usize,
    seq_len: usize,
}

impl CopyTask {
    pub fn new(vocab_size: usize, seq_len: usize) -> Self {
        Self {
            vocab_size,
            seq_len,
        }
    }
}

impl SyntheticTask for CopyTask {
    fn name(&self) -> &'static str {
        "copy"
    }

    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let tokens: Vec<usize> = (0..self.seq_len)
            .map(|_| rng.gen_range(1..self.vocab_size))
            .collect();
        let expected = tokens[0];
        (tokens, expected)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        let mut state = CognitiveState::new(cell.dims());
        for (pos, &tok) in input_tokens.iter().enumerate() {
            let hv = encoder.encode(tok).clone();
            cell.apply(Operation::Encode, &hv, &mut state, pos);
        }
        decoder.predict_at_position(&state.data, 0)
    }
}

/// Reverse task: A B C D -> D.
pub struct ReverseTask {
    vocab_size: usize,
    seq_len: usize,
}

impl ReverseTask {
    pub fn new(vocab_size: usize, seq_len: usize) -> Self {
        Self {
            vocab_size,
            seq_len,
        }
    }
}

impl SyntheticTask for ReverseTask {
    fn name(&self) -> &'static str {
        "reverse"
    }

    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let tokens: Vec<usize> = (0..self.seq_len)
            .map(|_| rng.gen_range(1..self.vocab_size))
            .collect();
        let expected = *tokens.last().unwrap();
        (tokens, expected)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        let mut state = CognitiveState::new(cell.dims());
        // Encode with reversed positions so the last input ends up at position 0.
        for (pos, &tok) in input_tokens.iter().enumerate() {
            let hv = encoder.encode(tok).clone();
            let rev_pos = input_tokens.len() - 1 - pos;
            cell.apply(Operation::Encode, &hv, &mut state, rev_pos);
        }
        decoder.predict_at_position(&state.data, 0)
    }
}

/// Associative recall task.
///
/// Sequence: key1 value1 key2 value2 ... query
/// Expected: value matching query.
pub struct AssociativeRecallTask {
    vocab_size: usize,
    pairs: usize,
}

impl AssociativeRecallTask {
    pub fn new(vocab_size: usize, pairs: usize) -> Self {
        Self { vocab_size, pairs }
    }
}

impl SyntheticTask for AssociativeRecallTask {
    fn name(&self) -> &'static str {
        "associative_recall"
    }

    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let mut tokens = Vec::with_capacity(self.pairs * 2 + 1);
        let mut query = 0;
        let mut expected = 0;
        for i in 0..self.pairs {
            let key = rng.gen_range(1..self.vocab_size / 2);
            let value = rng.gen_range(self.vocab_size / 2..self.vocab_size);
            tokens.push(key);
            tokens.push(value);
            if i == self.pairs - 1 {
                query = key;
                expected = value;
            }
        }
        tokens.push(query);
        (tokens, expected)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        // Store raw key -> value associations.
        for chunk in input_tokens[..input_tokens.len() - 1].chunks(2) {
            if chunk.len() == 2 {
                let key_hv = encoder.encode(chunk[0]).clone();
                let val_hv = encoder.encode(chunk[1]).clone();
                cell.memory.store(key_hv, val_hv);
            }
        }
        // Query with the last token.
        let query = *input_tokens.last().unwrap();
        let query_hv = encoder.encode(query).clone();
        let mut state = CognitiveState::new(cell.dims());
        cell.apply(Operation::Recall, &query_hv, &mut state, 0);
        decoder.predict(&state.data)
    }
}

/// Long-context recall: one key=value pair embedded in noise.
pub struct LongContextRecallTask {
    vocab_size: usize,
    context_len: usize,
    key_token: usize,
    value_token: usize,
}

impl LongContextRecallTask {
    pub fn new(vocab_size: usize, context_len: usize) -> Self {
        Self {
            vocab_size,
            context_len,
            key_token: 1,
            value_token: 2,
        }
    }
}

impl SyntheticTask for LongContextRecallTask {
    fn name(&self) -> &'static str {
        "long_context_recall"
    }

    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let mut tokens: Vec<usize> = (0..self.context_len)
            .map(|_| rng.gen_range(3..self.vocab_size))
            .collect();
        let key_pos = rng.gen_range(0..self.context_len.saturating_sub(1));
        tokens[key_pos] = self.key_token;
        tokens[key_pos + 1] = self.value_token;
        tokens.push(self.key_token);
        (tokens, self.value_token)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        // Store every adjacent pair as a key->value association.
        for window in input_tokens[..input_tokens.len() - 1].windows(2) {
            let key_hv = encoder.encode(window[0]).clone();
            let val_hv = encoder.encode(window[1]).clone();
            cell.memory.store(key_hv, val_hv);
        }
        let query = *input_tokens.last().unwrap();
        let query_hv = encoder.encode(query).clone();
        let mut state = CognitiveState::new(cell.dims());
        cell.apply(Operation::Recall, &query_hv, &mut state, 0);
        decoder.predict(&state.data)
    }
}

/// State-dependent chain reasoning: A->B, B->C, C->D, query A answer D.
pub struct ChainReasoningTask {
    chain_len: usize,
}

impl ChainReasoningTask {
    pub fn new(chain_len: usize) -> Self {
        Self { chain_len }
    }
}

impl SyntheticTask for ChainReasoningTask {
    fn name(&self) -> &'static str {
        "chain_reasoning"
    }

    fn sample(&self, _rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let tokens: Vec<usize> = (0..self.chain_len).collect();
        let expected = self.chain_len - 1;
        (tokens, expected)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        // Store transitions: current -> next.
        for window in input_tokens.windows(2) {
            let from_hv = encoder.encode(window[0]).clone();
            let to_hv = encoder.encode(window[1]).clone();
            cell.memory.store(from_hv, to_hv);
        }
        // Follow the chain from the first token.
        let mut current = encoder.encode(input_tokens[0]).clone();
        for _ in 0..input_tokens.len() - 1 {
            if let Some((_, next)) = cell.memory.recall(&current) {
                current = next.clone();
            } else {
                break;
            }
        }
        decoder.predict(&current)
    }
}

/// Streaming long-context recall using the cell's chunked `ContextMemory`.
pub struct ContextMemoryRecallTask {
    vocab_size: usize,
    context_len: usize,
    key_token: u32,
    value_token: u32,
}

impl ContextMemoryRecallTask {
    pub fn new(vocab_size: usize, context_len: usize) -> Self {
        Self {
            vocab_size,
            context_len,
            key_token: 1,
            value_token: 2,
        }
    }
}

impl SyntheticTask for ContextMemoryRecallTask {
    fn name(&self) -> &'static str {
        "context_memory_recall"
    }

    fn sample(&self, rng: &mut rand::rngs::StdRng) -> (Vec<usize>, usize) {
        let mut tokens: Vec<usize> = (0..self.context_len)
            .map(|_| rng.gen_range(3..self.vocab_size))
            .collect();
        let key_pos = rng.gen_range(0..self.context_len.saturating_sub(1));
        tokens[key_pos] = self.key_token as usize;
        tokens[key_pos + 1] = self.value_token as usize;
        tokens.push(self.key_token as usize);
        (tokens, self.value_token as usize)
    }

    fn evaluate(
        &self,
        cell: &mut CognitiveCell,
        _encoder: &TokenEncoder,
        decoder: &TokenDecoder,
        input_tokens: &[usize],
    ) -> usize {
        for &tok in &input_tokens[..input_tokens.len() - 1] {
            cell.push_token(tok as u32);
        }
        let query = *input_tokens.last().unwrap() as u32;
        if let Some(value_hv) = cell.probe_token(query) {
            decoder.predict(&value_hv)
        } else {
            0
        }
    }
}

/// Run a task and report accuracy over `n_trials`.
pub fn evaluate_task(
    task: &dyn SyntheticTask,
    cell: &mut CognitiveCell,
    encoder: &TokenEncoder,
    decoder: &TokenDecoder,
    n_trials: usize,
    rng: &mut rand::rngs::StdRng,
) -> f32 {
    let mut correct = 0;
    for _ in 0..n_trials {
        let (input, expected) = task.sample(rng);
        let predicted = task.evaluate(cell, encoder, decoder, &input);
        if predicted == expected {
            correct += 1;
        }
    }
    correct as f32 / n_trials as f32
}
