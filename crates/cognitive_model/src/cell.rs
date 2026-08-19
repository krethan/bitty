use bitllm_cognition::{
    bind, bundle, permute, ContextMemory, ContextMemoryConfig, HyperVector, Router,
    SparseAssociativeMemory,
};

use crate::state::CognitiveState;

/// Discrete operations the cell can perform.
///
/// These are normally selected by the router, but for v0.1 experiments the
/// caller can also drive them explicitly to test whether the mechanism works.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Fold the input into the state (sequence encoding).
    Encode,
    /// Store the current state as a key paired with the input as value.
    Store,
    /// Replace the state with the best-matching value from memory.
    Recall,
}

/// Transform applied when the cell encodes input into state.
///
/// For the first prototype this is the standard hyperdimensional sequence
/// encoder: bind the input to a position vector and bundle it into the
/// running state.  The position is incremented on every encode step.
#[derive(Debug, Clone)]
pub struct Transform {
    dims: usize,
}

impl Transform {
    pub fn new(dims: usize) -> Self {
        Self { dims }
    }

    /// Fold one input hypervector into the state.
    ///
    /// Uses `state = bundle(state, permute(input, position + 1))` so that
    /// order is preserved.
    pub fn step(
        &self,
        input: &HyperVector,
        state: &mut CognitiveState,
        position: usize,
    ) {
        let positioned = permute(input, position + 1);
        state.data = bundle(&[&state.data, &positioned]);
    }
}

/// A single recurrent cognitive cell.
///
/// It owns:
/// - a `Transform` for folding inputs into state,
/// - a `Router` for choosing which operation to apply,
/// - an associative `memory` for explicit key-value storage,
/// - an optional chunked `context_memory` for streaming long contexts.
#[derive(Debug, Clone)]
pub struct CognitiveCell {
    pub transform: Transform,
    pub router: Router,
    pub memory: SparseAssociativeMemory<HyperVector>,
    pub context_memory: Option<ContextMemory>,
    #[allow(dead_code)]
    encode_key: HyperVector,
    #[allow(dead_code)]
    store_key: HyperVector,
    #[allow(dead_code)]
    recall_key: HyperVector,
}

impl CognitiveCell {
    pub fn new(dims: usize, seed: u64) -> Self {
        use crate::encode::special_vector;
        let mut router = Router::new();
        let encode_key = special_vector(dims, seed);
        let store_key = special_vector(dims, seed.wrapping_add(1));
        let recall_key = special_vector(dims, seed.wrapping_add(2));
        router.add_pathway("encode", encode_key.clone(), 1.0);
        router.add_pathway("store", store_key.clone(), 1.0);
        router.add_pathway("recall", recall_key.clone(), 1.0);

        Self {
            transform: Transform::new(dims),
            router,
            memory: SparseAssociativeMemory::new(),
            context_memory: None,
            encode_key,
            store_key,
            recall_key,
        }
    }

    /// Create a cell with a chunked streaming context memory.
    ///
    /// The `ContextMemoryConfig::dims` must match the cell's `dims`.
    pub fn with_context_memory(dims: usize, seed: u64, ctx_config: ContextMemoryConfig) -> Self {
        assert_eq!(
            ctx_config.dims, dims,
            "context memory dims must match cell dims"
        );
        let mut cell = Self::new(dims, seed);
        cell.context_memory = Some(ContextMemory::new(ctx_config));
        cell
    }

    /// Run one autonomous step.
    ///
    /// The router inspects the combined `input + state` query and selects
    /// which operation(s) to perform.  Returns the resulting state.
    pub fn step(
        &mut self,
        input: &HyperVector,
        state: &mut CognitiveState,
        position: usize,
    ) {
        let query = bind(input, &state.data);
        let routes = self.router.route(&query);
        for (op_idx, _strength) in routes {
            match op_idx {
                0 => self.transform.step(input, state, position),
                1 => self.memory.store(state.data.clone(), input.clone()),
                2 => {
                    if let Some((_, recalled)) = self.memory.recall(&query) {
                        state.data = recalled.clone();
                    }
                }
                _ => {}
            }
        }
    }

    /// Explicitly perform a single operation.
    ///
    /// This is useful for the v0.1 synthetic-task experiments where we want
    /// to test each mechanism in isolation.
    pub fn apply(
        &mut self,
        op: Operation,
        input: &HyperVector,
        state: &mut CognitiveState,
        position: usize,
    ) {
        match op {
            Operation::Encode => self.transform.step(input, state, position),
            Operation::Store => self.memory.store(state.data.clone(), input.clone()),
            Operation::Recall => {
                // For explicit recall the caller passes the query as `input`.
                if let Some((_, recalled)) = self.memory.recall(input) {
                    state.data = recalled.clone();
                }
            }
        }
    }

    pub fn dims(&self) -> usize {
        self.transform.dims
    }

    /// Append a token ID to the optional chunked context memory.
    pub fn push_token(&mut self, token_id: u32) {
        if let Some(mem) = self.context_memory.as_mut() {
            mem.push(token_id);
        }
    }

    /// Probe the chunked context memory for a token ID and return the
    /// hypervector of the token that followed it.
    ///
    /// Searches both evicted records and the dense window.  Returns `None` if
    /// the cell has no context memory or the pair is not found.
    pub fn probe_token(&self, token_id: u32) -> Option<HyperVector> {
        let mem = self.context_memory.as_ref()?;
        let query = mem.key(token_id);

        if let Some((_, rec)) = mem.probe(query) {
            for window in rec.tokens.windows(2) {
                if window[0] == token_id {
                    return Some(mem.key(window[1]).clone());
                }
            }
        }

        for window in mem.window_tokens().windows(2) {
            if window[0] == token_id {
                return Some(mem.key(window[1]).clone());
            }
        }

        None
    }

    /// Bytes used by the optional context memory.
    pub fn context_memory_bytes(&self) -> usize {
        self.context_memory
            .as_ref()
            .map(|m| m.memory_bytes())
            .unwrap_or(0)
    }
}
