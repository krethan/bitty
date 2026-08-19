use bitllm_cognition::HyperVector;

/// Packed bipolar state.
///
/// A `0` bit represents `-1.0` and a `1` bit represents `+1.0`.  The state is
/// the central object of the cognitive core: every step reads and writes this
/// vector, and all long-term context is carried inside it (either directly or
/// through the cell's associative memory).
#[derive(Debug, Clone)]
pub struct CognitiveState {
    pub data: HyperVector,
}

impl CognitiveState {
    pub fn new(dims: usize) -> Self {
        Self {
            data: HyperVector::new(dims),
        }
    }

    pub fn dims(&self) -> usize {
        self.data.dims()
    }

    /// Treat the packed bits as a bipolar f32 vector.
    pub fn to_bipolar_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.dims());
        for i in 0..self.dims() {
            out.push(if self.data.get_bit(i) { 1.0 } else { -1.0 });
        }
        out
    }
}
