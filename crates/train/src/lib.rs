//! Bitty ternary training primitives.
//!
//! [`TernaryLoRA`] trains low-rank adapters whose weights stay in the repo's
//! packed ternary format via straight-through gradients and
//! stochastic trit flips — with no F32 shadow weights in the training loop.

pub mod lora;
pub mod qat;
pub mod training;

pub use lora::{TernaryLoRA, TernaryLoRAConfig};
pub use qat::{mean_sq_error, ste_grad, Optimizer, QATConfig, QATLoss, QATModel, SelectMetric};
pub use training::{StochasticFlip, TrainingConfig};
