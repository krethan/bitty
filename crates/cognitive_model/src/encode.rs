use bitllm_cognition::{permute, HyperVector};
use rand::rngs::StdRng;
use rand::SeedableRng;

/// Maps discrete token IDs to fixed random hypervectors.
///
/// Each token gets a dense, balanced random bipolar vector.  This is the
/// simplest possible token embedding for hyperdimensional computing: no
/// learned parameters, but the high-dimensional geometry gives near-orthogonal
/// codes for unrelated tokens.
#[derive(Debug, Clone)]
pub struct TokenEncoder {
    codes: Vec<HyperVector>,
    dims: usize,
    seed: u64,
}

impl TokenEncoder {
    pub fn new(vocab_size: usize, dims: usize, seed: u64) -> Self {
        assert!(vocab_size > 0, "vocab_size must be > 0");
        assert!(dims > 0, "dims must be > 0");
        let mut rng = StdRng::seed_from_u64(seed);
        let codes = (0..vocab_size)
            .map(|_| HyperVector::random_with(dims, &mut rng))
            .collect();
        Self { codes, dims, seed }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn encode(&self, token_id: usize) -> &HyperVector {
        &self.codes[token_id]
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn vocab_size(&self) -> usize {
        self.codes.len()
    }
}

/// Decodes a state vector back into token logits by correlation.
///
/// For each token, the logit is the cosine similarity between the state's
/// bipolar form and the token's bipolar code.  This is a one-shot decoder:
/// no matrix multiply, just Hamming-distance comparisons.
#[derive(Debug, Clone)]
pub struct TokenDecoder {
    encoder: TokenEncoder,
}

impl TokenDecoder {
    pub fn new(encoder: TokenEncoder) -> Self {
        Self { encoder }
    }

    pub fn logits(&self, state: &HyperVector) -> Vec<f32> {
        let n = self.encoder.vocab_size();
        let mut logits = Vec::with_capacity(n);
        for token_id in 0..n {
            logits.push(state.similarity(self.encoder.encode(token_id)));
        }
        logits
    }

    pub fn predict(&self, state: &HyperVector) -> usize {
        let logits = self.logits(state);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Predict the token whose code, shifted to `position`, best matches the
    /// state.
    ///
    /// This is the inverse of the sequence encoder used by `Transform::step`:
    /// the state is a bundle of `permute(code_i, position_i + 1)`, so to
    /// retrieve the token at a given position we compare against each token
    /// code shifted by that same amount.
    pub fn predict_at_position(&self, state: &HyperVector, position: usize) -> usize {
        let n = self.encoder.vocab_size();
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for token_id in 0..n {
            let positioned = permute(self.encoder.encode(token_id), position + 1);
            let score = state.similarity(&positioned);
            if score > best_score {
                best_score = score;
                best = token_id;
            }
        }
        best
    }
}

/// Returns a fresh random hypervector, useful for special control tokens.
pub fn special_vector(dims: usize, seed: u64) -> HyperVector {
    let mut rng = StdRng::seed_from_u64(seed);
    HyperVector::random_with(dims, &mut rng)
}
