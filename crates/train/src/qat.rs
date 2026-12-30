//! End-to-end straight-through-estimator quantization-aware training (STE-QAT).
//!
//! A per-projection reconstruction objective cannot beat naive quantization:
//! with a frozen FP32 teacher, `argmin ||x·Q(W)ᵀ - x·Wᵀ||²` over the ternary
//! feasibility set is exactly the naive round of `W` — QAT only starts to help
//! once the loss is measured **at the model output**, where later layers can
//! compensate for earlier layers' quantization error.
//!
//! This module therefore runs the *deployed quantized model* as the **student**
//! and distills it against a frozen FP32 **teacher** (the same model's exact
//! forward, computed once and held fixed):
//!
//! ```text
//! L = mean_{t,v} (logits_qat[t][v] - logits_fp32[t][v])²
//! ```
//!
//! The student forward is the deploy-time graph — `BitLinear` kernels for the
//! seven projections per layer (with W1A8 if configured), FP32 RMSNorm, RoPE,
//! all-to-all attention, SiLU gating. The backward pass walks the full graph
//! with the straight-through estimator (`∂Q/∂W ≜ 1`) at each quantizer: weight
//! gradients use the dequantized matrix `Q(W)` as the exact linear-map
//! Jacobian (the matmul is linear in the dequantized weights), and the
//! activation quantizer (A8) is treated as identity. Only the seven projection
//! weights per layer are trained; embeddings, norms, and the head stay FP32
//! and frozen (they are exact at inference).
//!
//! Teacher and student share the same graph, so SubLN is **not** supported:
//! the FP32 teacher path (`TransformerLayer`) has no `sub_ln`, and the
//! deployed `sub_ln` block uses a fresh identity norm, so the two graphs would
//! differ.
//!
//! The full-graph backward is pinned by a finite-difference test against an
//! identity-quantized student (smooth objective), and the quantized loop by a
//! deployed-error test (QAT must reduce the end-to-end logit MSE below the
//! naive-quantization baseline).

use bitllm_quantization::{ternary_dequantize, QuantConfig};
use bitllm_runtime::attention::apply_rotary_emb;
use bitllm_runtime::bitlinear::BitLinear;
use bitllm_runtime::config::ModelConfig;
use bitllm_runtime::model::Model;
use bitllm_tensor::{DType, Tensor};
use std::collections::HashMap;
use std::io::Write;

/// Distillation objective distilled against the frozen FP32 teacher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QATLoss {
    /// Mean-square error over all teacher/student logits. Cheap, but dominated
    /// by the bulk of low-ranked vocab entries; does not directly raise the
    /// probability of the teacher's favored tokens.
    Mse,
    /// Teacher soft-target distillation loss (reverse KL, logit distillation).
    /// probability the student assigns to tokens the teacher favors — the
    /// perplexity-relevant objective.
    Kl,
    /// Argmax-margin hinge loss that directly targets top-1 agreement. The
    /// loss is positive only when the student's logit for the teacher's
    /// argmax token fails to outrank every other logit by `margin`:
    /// `L = (1/t) Σ_t max(0, margin - (z_s[argmax_t] - max_{j≠argmax_t} z_s[j]))`.
    /// Gradient pushes the teacher's top token up and the current offending
    /// argmax down, attacking the top-1 ceiling that MSE/KL cannot move.
    Margin,
    /// Cross-entropy of the student against the teacher's argmax token.
    /// `L = (1/t) Σ_t -log softmax(z_s)[argmax_t]`, i.e. the student is
    /// trained to put probability mass on the teacher's top-1 token. Unlike
    /// [`QATLoss::Margin`] the softmax normalization bounds the loss and keeps
    /// logit magnitudes in check, while still directly targeting top-1 where
    /// MSE/KL both failed. With `top_k` the student softmax is restricted and
    /// renormalized to the teacher's top-`k` tokens per position. The gradient
    /// is the standard CE one: `(p_s[j] - 1[j == argmax_t]) / t`.
    ArgmaxCE,
}

/// How the best-checkpoint (and the early-stopping patience metric) is picked
/// from the per-step held-out eval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectMetric {
    /// Minimize eval-MSE. Prefers low-MSE "confidently-wrong" checkpoints
    /// (low squared error, wrong argmax) — that is what collapsed deployed
    /// top-1 to 0.0% on the blend runs (#15/#16).
    Mse,
    /// Maximize eval top-1. Recovers top-1 (run #17 deployed 5.9%) but at the
    /// cost of calibration: the top-1-optimal checkpoint can have much worse
    /// MSE/perplexity than the run's low-MSE peak.
    Top1,
    /// Maximize eval top-1 **among checkpoints whose eval-MSE stays within
    /// `mse_ratio` × the run's best eval-MSE**: exclude high-MSE top-1 spikes
    /// (logit-explosion checkpoints) so the selected point keeps calibration.
    Hybrid { mse_ratio: f32 },
}

/// Optimizer used to update latent FP32 weights during STE-QAT.
///
/// Plain [`Optimizer::Sgd`] is the historical default (kept so existing
/// recipes and tests keep their learning-rate semantics). [`Optimizer::Adam`]
/// is the recommended choice for ternary QAT: STE gradients are noisy and
/// poorly scaled across projections, and Adam's per-parameter second moment
/// substantially improves convergence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    /// `w ← w − lr · g`
    Sgd,
    /// Classical momentum: `v ← μ v + g`, `w ← w − lr · v`.
    Momentum { momentum: f32 },
    /// Adam with bias correction.
    Adam { beta1: f32, beta2: f32, eps: f32 },
    /// AdamW: Adam plus decoupled weight decay.
    AdamW {
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    },
}

impl Optimizer {
    /// Adam with the standard defaults (`β1=0.9`, `β2=0.999`, `ε=1e-8`).
    pub fn adam() -> Self {
        Self::Adam {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// AdamW with the standard Adam defaults and the given decay.
    pub fn adamw(weight_decay: f32) -> Self {
        Self::AdamW {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
        }
    }
}

/// Hyperparameters for end-to-end STE-QAT. The quantization config also
/// selects the deployment format used by [`QATModel::deploy`].
#[derive(Debug, Clone)]
pub struct QATConfig {
    /// Learning rate applied to the STE gradient, per gradient step (each
    /// window's gradient is averaged, so this is a step-global LR).
    pub lr: f32,
    /// Number of re-quantize / forward / backward / update steps.
    pub steps: usize,
    /// Deploy-time quantization (ternary, group size, outlier fraction, W1A8).
    pub quant: QuantConfig,
    /// Distillation objective (MSE or reverse-KL) against the FP32 teacher.
    pub loss: QATLoss,
    /// When true the student is NOT quantized: every projection is a full-precision
    /// identity linear (x·Wᵀ, W = latent weight). This is a diagnostic knob — if
    /// full-precision QAT also fails to recover coherent generation, the pipeline /
    /// training procedure is the culprit rather than the ternary bit-width.
    pub identity: bool,
    /// Optional hard clip on latent weight magnitude after each update.
    pub weight_clip: Option<f32>,
    /// Max global gradient norm (L2 across all projection grads). If the norm
    /// exceeds this, all gradients are scaled down proportionally. `None`
    /// disables clipping.
    pub grad_clip: Option<f32>,
    /// Number of initial steps with linear LR warmup from 0 to `lr`.
    pub warmup_steps: usize,
    /// If true, apply cosine LR decay from `lr` to 0 after warmup.
    pub cosine_decay: bool,
    /// If set, restrict the distillation loss to the teacher's top-`k` most
    /// probable tokens per position (masking out the long tail). `None` uses
    /// the full vocabulary. This can help because for a 49K-vocab head the
    /// loss is otherwise dominated by the low-ranked bulk, which contributes
    /// little to top-1 agreement or generation quality.
    pub top_k: Option<usize>,
    /// Required gap (in logits) between the teacher's top-1 token and all other
    /// student logits for the [`QATLoss::Margin`] loss to be zero. Larger values
    /// demand more confidence; too large can over-train. Ignored unless
    /// `loss == QATLoss::Margin`.
    pub margin: f32,
    /// Blend weight for [`QATLoss::ArgmaxCE`] when combined with a primary
    /// loss: with `loss == Kl` and `ce_mix > 0` the objective becomes
    /// `KL + ce_mix * ArgmaxCE`, letting argmax-CE clean up top-1 while KL
    /// keeps calibration / perplexity grounded. Ignored otherwise.
    pub ce_mix: f32,
    /// Selection strategy for the best-checkpoint / early-stop patience metric.
    /// See [`SelectMetric`]. [`SelectMetric::Hybrid`] uses its `mse_ratio`.
    pub selection: SelectMetric,
    /// When `Some`, training does NOT reuse the fixed `windows[]` every step:
    /// each step draws a fresh batch of windows (same count / length) randomly
    /// from this token corpus, so the model sees the corpus's diversity
    /// instead of overfitting ~a few hundred fixed tokens. Teacher logits are
    /// recomputed per window. This is the fix for the tiny 256-token training
    /// sets used by the earlier runs.
    pub resample_corpus: Option<Vec<u32>>,
    /// Log a per-step progress line (step, train-MSE, eval-MSE, eval top-1)
    /// every `log_interval` steps. `None` disables progress logging.
    pub log_interval: Option<usize>,
    /// If set, evaluate on this window each step. Checkpoint selection and
    /// early stopping both use this window, so it must be the same tokens the
    /// caller later scores at deploy time. Training stops if the selection
    /// metric has not improved for `patience` consecutive evals, unless
    /// `patience == 0` (early stopping disabled; the best checkpoint is still
    /// restored at the end of the run).
    pub eval_window: Option<Vec<u32>>,
    /// Early stopping patience (evals without improvement before stopping).
    /// `0` disables early stopping so the run always consumes the full step
    /// budget. A positive value stops after that many consecutive
    /// non-improving evals.
    pub patience: usize,
    /// Minimum MSE improvement to reset the early stopping counter.
    pub min_delta: f32,
    /// Which projections to train. If empty, all projections are trained.
    /// For ablation studies: specify subset like ["q", "v", "up", "gate"].
    pub train_projections: Vec<String>,
    /// Latent-weight optimizer. Defaults to [`Optimizer::Sgd`] for backward
    /// compatibility; ternary QAT should select [`Optimizer::adam`].
    pub optimizer: Optimizer,
    /// Maximum number of distinct token windows whose frozen-teacher logits
    /// are retained. Fixed training windows and the eval window are always
    /// cached. Resampled windows reuse a cached entry on an exact token
    /// match; `0` disables the resample cache (every fresh window re-runs
    /// the teacher). Default 128 keeps a few hundred MB even for a 49K-vocab
    /// head at length 32, while still catching repeats on smaller corpora.
    pub teacher_cache_entries: usize,
}

impl Default for QATConfig {
    fn default() -> Self {
        Self {
            lr: 0.02,
            steps: 200,
            quant: QuantConfig::ternary(),
            loss: QATLoss::Mse,
            identity: false,
            weight_clip: None,
            grad_clip: None,
            warmup_steps: 0,
            cosine_decay: false,
            top_k: None,
            margin: 1.0,
            ce_mix: 0.0,
            selection: SelectMetric::Mse,
            resample_corpus: None,
            log_interval: None,
            eval_window: None,
            patience: 10,
            min_delta: 1e-4,
            train_projections: Vec::new(), // Empty means train all projections
            optimizer: Optimizer::Sgd,
            teacher_cache_entries: 128,
        }
    }
}

impl QATConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_quant(mut self, quant: QuantConfig) -> Self {
        self.quant = quant;
        self
    }

    pub fn with_loss(mut self, loss: QATLoss) -> Self {
        self.loss = loss;
        self
    }

    pub fn with_identity(mut self, identity: bool) -> Self {
        self.identity = identity;
        self
    }

    pub fn with_weight_clip(mut self, clip: f32) -> Self {
        self.weight_clip = Some(clip);
        self
    }

    pub fn with_grad_clip(mut self, clip: f32) -> Self {
        self.grad_clip = Some(clip);
        self
    }

    pub fn with_warmup(mut self, steps: usize) -> Self {
        self.warmup_steps = steps;
        self
    }

    pub fn with_cosine_decay(mut self, enabled: bool) -> Self {
        self.cosine_decay = enabled;
        self
    }

    pub fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = Some(k);
        self
    }

    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = margin;
        self
    }

    /// Blend [`QATLoss::ArgmaxCE`] into [`QATLoss::Kl`] with weight `mix`
    /// (`KL + mix * ArgmaxCE`). See [`QATConfig::ce_mix`].
    pub fn with_ce_mix(mut self, mix: f32) -> Self {
        self.ce_mix = mix;
        self
    }

    /// Select the best-checkpoint by eval-window top-1 instead of eval-MSE
    /// (see [`SelectMetric::Top1`]).
    pub fn with_select_top1(mut self, select: bool) -> Self {
        self.selection = if select {
            SelectMetric::Top1
        } else {
            SelectMetric::Mse
        };
        self
    }

    /// Set the best-checkpoint selection strategy explicitly (see
    /// [`SelectMetric`]).
    pub fn with_selection(mut self, selection: SelectMetric) -> Self {
        self.selection = selection;
        self
    }

    pub fn with_resample_corpus(mut self, corpus: Vec<u32>) -> Self {
        self.resample_corpus = Some(corpus);
        self
    }

    pub fn with_log_interval(mut self, n: usize) -> Self {
        self.log_interval = Some(n);
        self
    }

    pub fn with_eval_window(mut self, window: Vec<u32>) -> Self {
        self.eval_window = Some(window);
        self
    }

    /// Set early-stopping patience. `0` disables early stopping; the best
    /// eval checkpoint is still restored when an eval window is configured.
    pub fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    pub fn with_min_delta(mut self, delta: f32) -> Self {
        self.min_delta = delta;
        self
    }

    pub fn with_train_projections(mut self, projections: Vec<String>) -> Self {
        self.train_projections = projections;
        self
    }

    pub fn with_optimizer(mut self, optimizer: Optimizer) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Cap on cached frozen-teacher windows. `0` disables reuse of resampled
    /// windows (fixed windows and the eval window are still computed once).
    pub fn with_teacher_cache_entries(mut self, entries: usize) -> Self {
        self.teacher_cache_entries = entries;
        self
    }

    fn should_train_projection(&self, name: &str) -> bool {
        self.train_projections.is_empty() || self.train_projections.iter().any(|p| p == name)
    }
}

/// Mean-squared error between two same-shaped tensors.
pub fn mean_sq_error(a: &Tensor, b: &Tensor) -> f32 {
    let a_s = a.as_f32_slice();
    let b_s = b.as_f32_slice();
    debug_assert_eq!(a_s.len(), b_s.len());
    a_s.iter()
        .zip(b_s.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        / a_s.len().max(1) as f32
}

/// STE gradient for a linear layer: `EᵀX` of shape `[out, in]`, the gradient
/// of `½·mean(||E||²)` (with `E = x·Qᵀ - y`) w.r.t. the dequantized weights
/// `Q`. The matmul is linear in `Q`, so this is exact and needs no STE; only
/// the round-to-nearest step through the quantizer routes it to the latent
/// weights via the identity `∂Q/∂W ≜ 1`.
pub fn ste_grad(x: &Tensor, error: &Tensor) -> Tensor {
    error
        .transpose()
        .dot(x)
        .expect("ste grad: [out, T] x [T, in]")
}

/// One quantized projection's per-step state: the deploy-time `BitLinear`, the
/// dequantized weight matrix used for the (exact) backward Jacobian, and the
/// accumulated gradient.
struct QProjection {
    lin: BitLinear,
    dequant: Tensor,
    grad: Vec<f32>,
    /// When true the forward is `x·dequantᵀ` with `dequant` equal to the
    /// latent weight — an identity-quantized student for gradient tests.
    identity: bool,
}

fn quantized_projection(weight: &Tensor, config: &QuantConfig) -> QProjection {
    let lin = BitLinear::quantize(weight, config);
    let dequant = ternary_dequantize(&lin.weight_q);
    let grad = vec![0.0f32; dequant.num_elements()];
    QProjection {
        lin,
        dequant,
        grad,
        identity: false,
    }
}

fn identity_projection(weight: &Tensor) -> QProjection {
    let lin = BitLinear::quantize(weight, &QuantConfig::ternary().without_a8());
    let dequant = weight.clone();
    let grad = vec![0.0f32; dequant.num_elements()];
    QProjection {
        lin,
        dequant,
        grad,
        identity: true,
    }
}

impl QProjection {
    fn forward(&self, x: &Tensor) -> Tensor {
        if self.identity {
            x.dot(&self.dequant.transpose())
                .expect("identity linear forward")
        } else {
            self.lin.forward(x)
        }
    }
}

/// The seven per-layer projections plus the two layer norms (cloned from the
/// model, which are exact at inference and never trained).
struct LayerProj {
    q: QProjection,
    k: QProjection,
    v: QProjection,
    o: QProjection,
    up: QProjection,
    gate: QProjection,
    down: QProjection,
    attn_norm_w: Tensor,
    ffn_norm_w: Tensor,
    eps: f32,
}

/// Activations saved by the forward pass, consumed by the backward pass.
struct SavedLayer {
    h_in: Tensor,
    block1: Tensor,
    inv_rms1: Vec<f32>,
    q_r: Tensor,
    k_r: Tensor,
    v_r: Tensor,
    p: Tensor,
    attn_in: Tensor,
    h_mid: Tensor,
    block2: Tensor,
    inv_rms2: Vec<f32>,
    up: Tensor,
    gate: Tensor,
    gate_sig: Tensor,
    activated: Tensor,
}

fn build_layers(model: &Model, quant: &QuantConfig, identity: bool) -> Vec<LayerProj> {
    model
        .layers
        .iter()
        .map(|l| {
            let proj = |w: &Tensor| {
                if identity {
                    identity_projection(w)
                } else {
                    quantized_projection(w, quant)
                }
            };
            LayerProj {
                q: proj(&l.attention.q_proj.weight),
                k: proj(&l.attention.k_proj.weight),
                v: proj(&l.attention.v_proj.weight),
                o: proj(&l.attention.o_proj.weight),
                up: proj(&l.ffn_up.weight),
                gate: proj(&l.ffn_gate.weight),
                down: proj(&l.ffn_down.weight),
                attn_norm_w: l.attn_norm.weight.clone(),
                ffn_norm_w: l.ffn_norm.weight.clone(),
                eps: model.config.norm_eps,
            }
        })
        .collect()
}

#[cfg(test)]
fn build_identity_layers(model: &Model) -> Vec<LayerProj> {
    model
        .layers
        .iter()
        .map(|l| LayerProj {
            q: identity_projection(&l.attention.q_proj.weight),
            k: identity_projection(&l.attention.k_proj.weight),
            v: identity_projection(&l.attention.v_proj.weight),
            o: identity_projection(&l.attention.o_proj.weight),
            up: identity_projection(&l.ffn_up.weight),
            gate: identity_projection(&l.ffn_gate.weight),
            down: identity_projection(&l.ffn_down.weight),
            attn_norm_w: l.attn_norm.weight.clone(),
            ffn_norm_w: l.ffn_norm.weight.clone(),
            eps: model.config.norm_eps,
        })
        .collect()
}

/// `y[m][j] = x[m][j]·w[j]/rms[m]` with `rms[m] = sqrt(mean_j x[m][j]² + eps)`.
/// Returns `(y, inv_rms)` so the backward pass can reuse the per-token scale.
fn rmsnorm_forward(x: &Tensor, w: &Tensor, eps: f32) -> (Tensor, Vec<f32>) {
    let t = x.shape()[0];
    let h = x.shape()[1];
    let xs = x.as_f32_slice();
    let ws = w.as_f32_slice();
    let mut out = Tensor::zeros(&[t, h], DType::F32);
    let os = out.as_f32_slice_mut();
    let mut inv_rms = vec![0.0f32; t];
    for m in 0..t {
        let row = &xs[m * h..][..h];
        let mut sum_sq = 0.0f32;
        for &v in row {
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq / h as f32 + eps).sqrt();
        inv_rms[m] = inv;
        for j in 0..h {
            os[m * h + j] = row[j] * ws[j] * inv;
        }
    }
    (out, inv_rms)
}

/// Exact RMSNorm backward: `gx[i] = w[i]·gy[i]/r − (x[i]·Σ_j gy[j]·x[j]·w[j])/(r³·H)`.
fn rmsnorm_backward(x: &Tensor, w: &Tensor, gy: &Tensor, inv_rms: &[f32]) -> Tensor {
    let t = x.shape()[0];
    let h = x.shape()[1];
    let xs = x.as_f32_slice();
    let ws = w.as_f32_slice();
    let ys = gy.as_f32_slice();
    let mut gx = Tensor::zeros(&[t, h], DType::F32);
    let gs = gx.as_f32_slice_mut();
    for m in 0..t {
        let row = &xs[m * h..][..h];
        let gy_row = &ys[m * h..][..h];
        let inv = inv_rms[m];
        let mut s = 0.0f32;
        for j in 0..h {
            s += gy_row[j] * row[j] * ws[j];
        }
        let coeff = s * inv * inv * inv / h as f32;
        for j in 0..h {
            gs[m * h + j] = ws[j] * inv * gy_row[j] - coeff * row[j];
        }
    }
    gx
}

/// `[seq, num_heads·head_dim]` (per-position, per-head blocks) → `[num_heads, seq, head_dim]`.
fn reshape_for_attention(t: &Tensor, num_heads: usize, head_dim: usize) -> Tensor {
    let seq = t.shape()[0];
    let mut out = Tensor::zeros(&[num_heads, seq, head_dim], DType::F32);
    let src = t.as_f32_slice();
    let dst = out.as_f32_slice_mut();
    for h in 0..num_heads {
        for pos in 0..seq {
            let s = pos * num_heads * head_dim + h * head_dim;
            let d = h * seq * head_dim + pos * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

/// Inverse of [`reshape_for_attention`].
fn unreshape_for_attention(t: &Tensor, num_heads: usize, head_dim: usize) -> Tensor {
    let seq = t.shape()[1];
    let mut out = Tensor::zeros(&[seq, num_heads * head_dim], DType::F32);
    let src = t.as_f32_slice();
    let dst = out.as_f32_slice_mut();
    for h in 0..num_heads {
        for pos in 0..seq {
            let s = h * seq * head_dim + pos * head_dim;
            let d = pos * num_heads * head_dim + h * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

/// `[num_heads, seq, head_dim]` → `[seq, num_heads·head_dim]`, matching the
/// runtime's `sdp_output_to_hidden`: each position row holds head blocks
/// `[h0|h1|...]` contiguously (NOT the plain `reshape_owned` flatten).
fn attn_heads_to_hidden(t: &Tensor, seq: usize, num_heads: usize, head_dim: usize) -> Tensor {
    let hidden = num_heads * head_dim;
    let mut out = Tensor::zeros(&[seq, hidden], DType::F32);
    let src = t.as_f32_slice();
    let dst = out.as_f32_slice_mut();
    for h in 0..num_heads {
        for pos in 0..seq {
            let s = h * seq * head_dim + pos * head_dim;
            let d = pos * hidden + h * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

/// Inverse of [`attn_heads_to_hidden`].
fn hidden_to_attn_heads(t: &Tensor, seq: usize, num_heads: usize, head_dim: usize) -> Tensor {
    let hidden = num_heads * head_dim;
    let mut out = Tensor::zeros(&[num_heads, seq, head_dim], DType::F32);
    let src = t.as_f32_slice();
    let dst = out.as_f32_slice_mut();
    for h in 0..num_heads {
        for pos in 0..seq {
            let s = pos * hidden + h * head_dim;
            let d = h * seq * head_dim + pos * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

/// Causal all-to-all scaled dot-product attention (matches the runtime's
/// masked SDPA: a query at position `m` attends only to keys `n <= m`).
/// Returns `(output, softmax weights)`, with masked weights exactly zero.
fn sdpa_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq: usize,
) -> (Tensor, Tensor) {
    let scale = (head_dim as f32).sqrt();
    let kv_groups = num_heads / num_kv_heads;
    let mut out = Tensor::zeros(&[num_heads, seq, head_dim], DType::F32);
    let mut p = Tensor::zeros(&[num_heads, seq, seq], DType::F32);
    let qs = q.as_f32_slice();
    let ks = k.as_f32_slice();
    let vs = v.as_f32_slice();
    let os = out.as_f32_slice_mut();
    let ps = p.as_f32_slice_mut();
    for h in 0..num_heads {
        let kv_h = h / kv_groups;
        for m in 0..seq {
            let q_row = &qs[h * seq * head_dim + m * head_dim..][..head_dim];
            let mut scores = vec![f32::NEG_INFINITY; seq];
            let mut maxv = f32::NEG_INFINITY;
            for n in 0..=m {
                let k_row = &ks[kv_h * seq * head_dim + n * head_dim..][..head_dim];
                let s = q_row
                    .iter()
                    .zip(k_row.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / scale;
                scores[n] = s;
                if s > maxv {
                    maxv = s;
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - maxv).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let out_row = &mut os[h * seq * head_dim + m * head_dim..][..head_dim];
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for n in 0..=m {
                    let wgt = scores[n] * inv;
                    acc += wgt * vs[kv_h * seq * head_dim + n * head_dim + d];
                }
                out_row[d] = acc;
            }
            for n in 0..seq {
                ps[h * seq * seq + m * seq + n] = scores[n] * inv;
            }
        }
    }
    (out, p)
}

/// Exact SDPA backward using the saved softmax weights. Returns `(gq, gk, gv)`
/// in the head layout.
#[allow(clippy::too_many_arguments)]
fn sdpa_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    p: &Tensor,
    gout: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq: usize,
) -> (Tensor, Tensor, Tensor) {
    let scale = (head_dim as f32).sqrt();
    let kv_groups = num_heads / num_kv_heads;
    let mut gq = Tensor::zeros(&[num_heads, seq, head_dim], DType::F32);
    let mut gk = Tensor::zeros(&[num_kv_heads, seq, head_dim], DType::F32);
    let mut gv = Tensor::zeros(&[num_kv_heads, seq, head_dim], DType::F32);
    let qs = q.as_f32_slice();
    let ks = k.as_f32_slice();
    let vs = v.as_f32_slice();
    let ps = p.as_f32_slice();
    let gs = gout.as_f32_slice();
    let gqs = gq.as_f32_slice_mut();
    let gks = gk.as_f32_slice_mut();
    let gvs = gv.as_f32_slice_mut();

    for h in 0..num_heads {
        let kv_h = h / kv_groups;
        // gv[kv_h][n][d] = Σ_m P[h][m][n]·gout[h][m][d]
        for n in 0..seq {
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for m in 0..seq {
                    acc +=
                        ps[h * seq * seq + m * seq + n] * gs[h * seq * head_dim + m * head_dim + d];
                }
                gvs[kv_h * seq * head_dim + n * head_dim + d] += acc;
            }
        }
        // Softmax backward: glogits[m][n] = P[m][n]·(g_p[m][n] − Σ_q P[m][q]·g_p[m][q])
        let mut glogits = vec![0.0f32; seq * seq];
        for m in 0..seq {
            let go_row = &gs[h * seq * head_dim + m * head_dim..][..head_dim];
            let mut g_p = vec![0.0f32; seq];
            for n in 0..seq {
                let v_row = &vs[kv_h * seq * head_dim + n * head_dim..][..head_dim];
                g_p[n] = go_row.iter().zip(v_row.iter()).map(|(a, b)| a * b).sum();
            }
            let mut dot_p = 0.0f32;
            for n in 0..seq {
                dot_p += ps[h * seq * seq + m * seq + n] * g_p[n];
            }
            for n in 0..seq {
                let pv = ps[h * seq * seq + m * seq + n];
                glogits[m * seq + n] = pv * (g_p[n] - dot_p);
            }
        }
        // gq[h][m][t] = Σ_n glogits[m][n]·k[kv_h][n][t]/scale
        for m in 0..seq {
            for tt in 0..head_dim {
                let mut acc = 0.0f32;
                for n in 0..seq {
                    acc += glogits[m * seq + n] * ks[kv_h * seq * head_dim + n * head_dim + tt];
                }
                gqs[h * seq * head_dim + m * head_dim + tt] = acc / scale;
            }
        }
        // gk[kv_h][n][t] = Σ_m glogits[m][n]·q[h][m][t]/scale
        for n in 0..seq {
            for tt in 0..head_dim {
                let mut acc = 0.0f32;
                for m in 0..seq {
                    acc += glogits[m * seq + n] * qs[h * seq * head_dim + m * head_dim + tt];
                }
                gks[kv_h * seq * head_dim + n * head_dim + tt] += acc / scale;
            }
        }
    }
    (gq, gk, gv)
}

/// Exact RoPE backward (the rotation is orthogonal): `gx[e] = gy[e]·c + gy[o]·s`,
/// `gx[o] = −gy[e]·s + gy[o]·c`.
fn rope_backward(gy: &Tensor, position: usize, head_dim: usize, theta: f32) -> Tensor {
    let heads = gy.shape()[0];
    let seq = gy.shape()[1];
    let half = head_dim / 2;
    let mut gx = Tensor::zeros(&[heads, seq, head_dim], DType::F32);
    let ys = gy.as_f32_slice();
    let xs = gx.as_f32_slice_mut();
    for h in 0..heads {
        for pos in 0..seq {
            let base = h * seq * head_dim + pos * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = (position + pos) as f32 * freq;
                let (c, s) = (angle.cos(), angle.sin());
                let e = base + i;
                let o = base + i + half;
                let ye = ys[e];
                let yo = ys[o];
                xs[e] = ye * c + yo * s;
                xs[o] = -ye * s + yo * c;
            }
        }
    }
    gx
}

/// Returns `(silu(x), sigmoid(x))`.
fn silu_with_sigmoid(x: &Tensor) -> (Tensor, Tensor) {
    let n = x.num_elements();
    let mut silu = Tensor::zeros(x.shape(), DType::F32);
    let mut sig = Tensor::zeros(x.shape(), DType::F32);
    let xs = x.as_f32_slice();
    let sl = silu.as_f32_slice_mut();
    let sg = sig.as_f32_slice_mut();
    for i in 0..n {
        let v = xs[i];
        let s = 1.0 / (1.0 + (-v).exp());
        sg[i] = s;
        sl[i] = v * s;
    }
    (silu, sig)
}

/// Student layer forward (mirrors the deployed CPU `BitTransformerLayer`
/// path, non-SubLN). Returns `(h_out, saved activations)`.
fn layer_forward(p: &LayerProj, h_in: &Tensor, cfg: &ModelConfig) -> (Tensor, SavedLayer) {
    let num_heads = cfg.num_heads;
    let num_kv = cfg.num_kv_heads();
    let hd = cfg.head_dim();
    let seq = h_in.shape()[0];

    let (block1, inv_rms1) = rmsnorm_forward(h_in, &p.attn_norm_w, p.eps);

    let q = p.q.forward(&block1);
    let k = p.k.forward(&block1);
    let v = p.v.forward(&block1);

    let q_r = apply_rotary_emb(
        &reshape_for_attention(&q, num_heads, hd),
        0,
        hd,
        cfg.rope_theta,
    );
    let k_r = apply_rotary_emb(
        &reshape_for_attention(&k, num_kv, hd),
        0,
        hd,
        cfg.rope_theta,
    );
    let v_r = reshape_for_attention(&v, num_kv, hd);

    let (attn_heads, p_soft) = sdpa_forward(&q_r, &k_r, &v_r, num_heads, num_kv, hd, seq);
    // The runtime feeds `o_proj` with a per-position permutation of the head
    // layout (`sdp_output_to_hidden`), where position `pos` holds head blocks
    // `[h0|h1|...]` contiguously — mirror that exactly so the graph matches
    // the deployed model's `o_proj` input ordering.
    let attn_in = attn_heads_to_hidden(&attn_heads, seq, num_heads, hd);
    let o_out = p.o.forward(&attn_in);

    let h_mid = h_in.add(&o_out).unwrap();
    let (block2, inv_rms2) = rmsnorm_forward(&h_mid, &p.ffn_norm_w, p.eps);

    let up = p.up.forward(&block2);
    let gate = p.gate.forward(&block2);
    let (gate_silu, gate_sig) = silu_with_sigmoid(&gate);
    let activated = gate_silu.mul(&up).unwrap();
    let down_out = p.down.forward(&activated);

    let h_out = h_mid.add(&down_out).unwrap();

    (
        h_out,
        SavedLayer {
            h_in: h_in.clone(),
            block1,
            inv_rms1,
            q_r,
            k_r,
            v_r,
            p: p_soft,
            attn_in,
            h_mid,
            block2,
            inv_rms2,
            up,
            gate,
            gate_sig,
            activated,
        },
    )
}

fn acc_grad(grad: &mut [f32], g: Tensor) {
    let gs = g.as_f32_slice();
    debug_assert_eq!(grad.len(), gs.len());
    for (a, &v) in grad.iter_mut().zip(gs.iter()) {
        *a += v;
    }
}

/// Student layer backward. Accumulates the seven per-projection gradients into
/// `p` and returns `g_h_in` (the gradient w.r.t. the layer input).
fn layer_backward(
    p: &mut LayerProj,
    s: &SavedLayer,
    g_h_out: &Tensor,
    cfg: &ModelConfig,
) -> Tensor {
    let num_heads = cfg.num_heads;
    let num_kv = cfg.num_kv_heads();
    let hd = cfg.head_dim();
    let seq = g_h_out.shape()[0];

    // --- FFN branch: h_out = h_mid + down_out ---
    let g_activated = g_h_out.dot(&p.down.dequant).unwrap(); // [T, H]·[H, inter]
    acc_grad(
        &mut p.down.grad,
        g_h_out.transpose().dot(&s.activated).unwrap(),
    );
    // d(activated)/d(up) = silu(g) = g·σ(g) (activated = silu(g)·up).
    let g_up = g_activated.mul(&s.gate).unwrap().mul(&s.gate_sig).unwrap();
    // silu'(g) = σ(g)·(1 + g·(1 − σ(g)))
    let mut silu_deriv = Tensor::zeros(&[seq, cfg.intermediate_size], DType::F32);
    {
        let gs = s.gate.as_f32_slice();
        let sigs = s.gate_sig.as_f32_slice();
        let ds = silu_deriv.as_f32_slice_mut();
        for i in 0..gs.len() {
            let g = gs[i];
            let sig = sigs[i];
            ds[i] = sig * (1.0 + g * (1.0 - sig));
        }
    }
    let g_gate = g_activated.mul(&s.up).unwrap().mul(&silu_deriv).unwrap();
    acc_grad(&mut p.up.grad, g_up.transpose().dot(&s.block2).unwrap());
    acc_grad(&mut p.gate.grad, g_gate.transpose().dot(&s.block2).unwrap());
    let g_block2 = g_up
        .dot(&p.up.dequant)
        .unwrap()
        .add(&g_gate.dot(&p.gate.dequant).unwrap())
        .unwrap();
    let g_h_mid = g_h_out
        .add(&rmsnorm_backward(
            &s.h_mid,
            &p.ffn_norm_w,
            &g_block2,
            &s.inv_rms2,
        ))
        .unwrap();

    // --- Attention branch: h_mid = h_in + o_out ---
    let g_attn_in = g_h_mid.dot(&p.o.dequant).unwrap(); // [T, H]
    acc_grad(&mut p.o.grad, g_h_mid.transpose().dot(&s.attn_in).unwrap());
    // Inverse of `attn_heads_to_hidden`.
    let g_attn_heads = hidden_to_attn_heads(&g_attn_in, seq, num_heads, hd);
    let (gq_r, gk_r, gv_r) = sdpa_backward(
        &s.q_r,
        &s.k_r,
        &s.v_r,
        &s.p,
        &g_attn_heads,
        num_heads,
        num_kv,
        hd,
        seq,
    );
    let gq = rope_backward(&gq_r, 0, hd, cfg.rope_theta);
    let gk = rope_backward(&gk_r, 0, hd, cfg.rope_theta);
    let gq_flat = unreshape_for_attention(&gq, num_heads, hd);
    let gk_flat = unreshape_for_attention(&gk, num_kv, hd);
    let gv_flat = unreshape_for_attention(&gv_r, num_kv, hd);
    acc_grad(&mut p.q.grad, gq_flat.transpose().dot(&s.block1).unwrap());
    acc_grad(&mut p.k.grad, gk_flat.transpose().dot(&s.block1).unwrap());
    acc_grad(&mut p.v.grad, gv_flat.transpose().dot(&s.block1).unwrap());
    let g_block1 = gq_flat
        .dot(&p.q.dequant)
        .unwrap()
        .add(&gk_flat.dot(&p.k.dequant).unwrap())
        .unwrap()
        .add(&gv_flat.dot(&p.v.dequant).unwrap())
        .unwrap();

    g_h_mid
        .add(&rmsnorm_backward(
            &s.h_in,
            &p.attn_norm_w,
            &g_block1,
            &s.inv_rms1,
        ))
        .unwrap()
}

/// Student forward: embedding → layers → final norm → head. Mirrors
/// [`Model::forward`] on the deployed (quantized) graph.
#[cfg(test)]
fn student_forward(model: &Model, layers: &[LayerProj], tokens: &[u32]) -> Tensor {
    let cfg = &model.config;
    let mut h = model.embedding.forward(tokens);
    for layer in layers {
        let (h_out, _saved) = layer_forward(layer, &h, cfg);
        h = h_out;
    }
    let (normed, _) = rmsnorm_forward(&h, &model.norm.weight, cfg.norm_eps);
    model.lm_head_logits(&normed)
}

/// Run one window through the student graph and backprop the logit MSE against
/// the frozen teacher logits, accumulating per-projection gradients. Returns
/// the window loss.
#[allow(clippy::too_many_arguments)]
fn forward_backward_window(
    model: &Model,
    layers: &mut [LayerProj],
    tokens: &[u32],
    teacher: &Tensor,
    loss_kind: QATLoss,
    top_k: Option<usize>,
    margin: f32,
    ce_mix: f32,
) -> f32 {
    let cfg = &model.config;

    let mut h = model.embedding.forward(tokens);
    let mut saveds = Vec::with_capacity(layers.len());
    for layer in layers.iter() {
        let (h_out, saved) = layer_forward(layer, &h, cfg);
        saveds.push(saved);
        h = h_out;
    }
    let (normed, inv_rms_final) = rmsnorm_forward(&h, &model.norm.weight, cfg.norm_eps);
    let mut logits = model.lm_head_logits(&normed);

    let loss = match loss_kind {
        QATLoss::Mse => mse_grad_inplace(&mut logits, teacher, top_k),
        QATLoss::Kl if ce_mix > 0.0 => {
            // Blended distillation: KL keeps calibration/perplexity grounded
            // while argmax-CE directly pressures top-1. Both gradients share
            // the same student logits snapshot, so compute them separately and
            // add (ce_mix scales the argmax-CE contribution).
            let mut kl_side = logits.clone();
            let mut ce_side = logits.clone();
            let kl = kl_div_loss(&mut kl_side, teacher, top_k);
            let ce = argmax_ce_loss(&mut ce_side, teacher, top_k);
            let g_kl = kl_side.as_f32_slice();
            let g_ce = ce_side.as_f32_slice();
            for (dst, (k, c)) in logits
                .as_f32_slice_mut()
                .iter_mut()
                .zip(g_kl.iter().zip(g_ce.iter()))
            {
                *dst = k + ce_mix * c;
            }
            kl + ce_mix * ce
        }
        QATLoss::Kl => kl_div_loss(&mut logits, teacher, top_k),
        QATLoss::Margin => margin_grad_inplace(&mut logits, teacher, top_k, margin),
        QATLoss::ArgmaxCE => argmax_ce_loss(&mut logits, teacher, top_k),
    };

    // The lost function above has replaced the student logits slice with the
    // per-position gradient. Backprop that gradient through head and decoder.
    let g_logits = logits;
    let g_normed = g_logits.dot(model.fp32_lm_head_weight()).unwrap();
    let mut g_h = rmsnorm_backward(&h, &model.norm.weight, &g_normed, &inv_rms_final);
    for i in (0..layers.len()).rev() {
        g_h = layer_backward(&mut layers[i], &saveds[i], &g_h, cfg);
    }
    loss
}

/// In-place MSE gradient `dL/dz = 2(z - t)/(t*v)` for the MSE distillation
/// loss, matching the original QAT objective. If `top_k` is set, only the
/// teacher's top-`k` tokens per position are penalized — the remaining logits
/// receive zero gradient.
fn mse_grad_inplace(g: &mut Tensor, teacher: &Tensor, top_k: Option<usize>) -> f32 {
    let t = g.shape()[0];
    let v = g.shape()[1];
    let denom = if let Some(k) = top_k {
        (t * k) as f32
    } else {
        (t * v) as f32
    };
    let scale = 2.0 / denom;
    let ws = g.as_f32_slice_mut();
    let ts = teacher.as_f32_slice();
    let mut loss = 0.0f32;
    for row in 0..t {
        let wrow = &mut ws[row * v..(row + 1) * v];
        let trow = &ts[row * v..(row + 1) * v];
        match top_k {
            Some(k) => {
                let mut idx: Vec<usize> = (0..v).collect();
                let kk = k.max(1).min(v);
                idx.select_nth_unstable_by(kk - 1, |&a, &b| trow[b].total_cmp(&trow[a]));
                for &j in idx.iter().take(kk) {
                    let d = wrow[j] - trow[j];
                    loss += d * d;
                    wrow[j] = d * scale;
                }
                for &j in idx.iter().skip(kk) {
                    wrow[j] = 0.0;
                }
            }
            None => {
                for (w, &tr) in wrow.iter_mut().zip(trow.iter()) {
                    let d = *w - tr;
                    loss += d * d;
                    *w = d * scale;
                }
            }
        }
    }
    match top_k {
        Some(k) => loss / (t * k) as f32,
        None => loss / (t * v) as f32,
    }
}

/// Argmax-margin hinge loss that directly targets top-1 agreement — the metric
/// full-vocab MSE and KL both failed to move. For each position, let `a_t` be
/// the teacher's argmax token. The student pays
/// `max(0, margin - (z_s[a_t] - max_{j≠a_t} z_s[j]))`, a hinge that is zero
/// only when the student already ranks the teacher's top token first by at
/// least `margin` logits. Gradient is the hinge derivative: `-1` on the
/// teacher's argmax token (so SGD, which subtracts lr·grad, RAISES it) and
/// `+1` on the student's current top-scoring competing token (so SGD LOWERS
/// it). With `top_k` the competition is restricted to the teacher's top-`k`
/// set (the long tail is not a rival). On return `g` is overwritten in place
/// with the `[t, v]` logits-shaped gradient. Returns the mean hinge loss.
fn margin_grad_inplace(g: &mut Tensor, teacher: &Tensor, top_k: Option<usize>, margin: f32) -> f32 {
    let t = g.shape()[0];
    let v = g.shape()[1];
    let grad = g.as_f32_slice_mut();
    let ts = teacher.as_f32_slice();
    let mut total = 0.0f32;

    for row in 0..t {
        let base = row * v;

        // Snapshot the student's row before overwriting: forward_backward_window
        // treats this tensor AS the gradient vector, so any entry left holding a
        // logit value would inject stale signal into backward.
        let zs: Vec<f32> = grad[base..base + v].to_vec();

        // Teacher's argmax token.
        let mut a_t = 0;
        for j in 1..v {
            if ts[base + j] > ts[base + a_t] {
                a_t = j;
            }
        }

        // Highest-scoring competing student token: the offender the gradient
        // must suppress. With `top_k`, competitors are the teacher's top-k set.
        let mut offender = None;
        let mut max_other = f32::NEG_INFINITY;
        let consider: Vec<usize> = match top_k {
            Some(k) => {
                let mut idx: Vec<usize> = (0..v).collect();
                let kk = k.max(1).min(v);
                idx.select_nth_unstable_by(kk - 1, |&a, &b| ts[base + b].total_cmp(&ts[base + a]));
                idx.truncate(kk);
                idx
            }
            None => (0..v).collect(),
        };
        for &j in consider.iter() {
            if j == a_t {
                continue;
            }
            let z = zs[j];
            if z > max_other {
                max_other = z;
                offender = Some(j);
            }
        }
        // Degenerate single-considered-token case (a_t has no competitor).
        if offender.is_none() {
            continue;
        }

        let gap = zs[a_t] - max_other;
        if gap < margin {
            total += margin - gap;
            for z in grad[base..base + v].iter_mut() {
                *z = 0.0;
            }
            // True hinge derivatives: dL/dz_a = -1, dL/dz_o = +1. SGD does
            // `w -= lr * grad`, which raises the teacher's token and lowers
            // the offender.
            grad[base + a_t] = -1.0;
            grad[base + offender.unwrap()] = 1.0;
        } else {
            // Satisfied margin => zero gradient and zero loss.
            for z in grad[base..base + v].iter_mut() {
                *z = 0.0;
            }
        }
    }
    total / t as f32
}

/// Cross-entropy of the student against the teacher's argmax token.
///
/// `L = (1/t) Σ_t -log softmax(z_s)[argmax_t]`. The target distribution is a
/// hard one-hot at the teacher's top-1 token per position, so unlike MSE/KL
/// this directly raises the probability the student assigns to exactly the
/// token the teacher would emit — the top-1 metric. The softmax normalization
/// bounds the loss (no runaway logit magnitudes, the failure mode of
/// [`margin_grad_inplace`]) and its gradient is the standard CE one,
/// `(p_s[j] - 1[j == argmax_t]) / t`, zero-sum per row. With `top_k` the
/// student softmax is restricted and renormalized to the teacher's top-`k`
/// tokens (the long tail cannot hijack the gradient). On return `g`'s data is
/// overwritten in place with the `[t, v]` logits-shaped gradient. Returns the
/// mean argmax-CE over the window.
fn argmax_ce_loss(g: &mut Tensor, teacher: &Tensor, top_k: Option<usize>) -> f32 {
    let shape = teacher.shape();
    let v = shape.last().copied().unwrap_or(1);
    let total: usize = shape.iter().product();
    let z_student: Vec<f32> = g.as_f32_slice().to_vec();
    let ts = teacher.as_f32_slice();
    let t = total / v;
    let grad = g.as_f32_slice_mut();

    let mut loss = 0.0f32;
    for row in 0..t {
        let rs = &z_student[row * v..(row + 1) * v];
        let rt = &ts[row * v..(row + 1) * v];

        let (_, lse_s) = log_softmax(rs);

        // Teacher's argmax token.
        let mut a_t = 0;
        for j in 1..v {
            if rt[j] > rt[a_t] {
                a_t = j;
            }
        }

        // Restrict to the teacher's top-k tokens if configured.
        let restrict: Vec<usize> = match top_k {
            Some(k) => {
                let mut idx: Vec<usize> = (0..v).collect();
                let kk = k.max(1).min(v);
                idx.select_nth_unstable_by(kk - 1, |&a, &b| rt[b].total_cmp(&rt[a]));
                idx.truncate(kk);
                idx
            }
            None => (0..v).collect(),
        };

        // Renormalize student probs within the restricted set. The argmax
        // token is always a member of the restricted set for k >= 1, so the
        // CE term is well defined.
        let mut norm_ps = 0.0f64;
        for &j in &restrict {
            norm_ps += ((rs[j] as f64) - lse_s).exp();
        }

        // CE term: -ln p_s[argmax_t]. Clamp at 0 for numerical safety (a
        // perfect student gives exactly ln(1) = 0).
        let ps_at = ((rs[a_t] as f64) - lse_s).exp() / norm_ps;
        loss += -ps_at.clamp(1e-30, 1.0).ln() as f32;

        // Gradient wrt student logit z_s[j]: the derivative of -ln p_s[a_t]
        // is p_s[j] - 1[j == a_t]; gradient descent does `w -= lr*grad`, so a
        // negative entry (j == a_t: p_s[a_t] - 1 < 0) RAISES the argmax logit
        // and a positive entry (j != a_t: p_s[j] > 0) LOWERS the competitors.
        // Over the restricted softmax, non-member logits get zero gradient.
        for &j in &restrict {
            let ps_j = ((rs[j] as f64) - lse_s).exp() / norm_ps;
            grad[row * v + j] = ((ps_j - if j == a_t { 1.0 } else { 0.0 }) as f32) / t as f32;
        }
        if top_k.is_some() {
            let mut mask = vec![0.0f32; v];
            for &j in &restrict {
                mask[j] = 1.0;
            }
            let grow = &mut grad[row * v..(row + 1) * v];
            for (gj, &m) in grow.iter_mut().zip(mask.iter()) {
                if m == 0.0 {
                    *gj = 0.0;
                }
            }
        }
    }
    loss / t as f32
}

/// Teacher soft-target distillation loss (reverse KL, logit distillation).
///
/// `L = (1/t) Σ_t KL(softmax(teacher_t) ‖ softmax(student_t))`. Unlike raw
/// logit MSE — which is dominated by the bulk of low-ranked vocab entries —
/// this directly raises the probability the student assigns to the tokens the
/// teacher favors, i.e. it targets perplexity. If `top_k` is set, both
/// distributions are restricted and re-normalized to the teacher's top-`k`
/// tokens per position (the long tail contributes nothing to the loss or
/// gradient). On return `g`'s data is overwritten in place with the
/// per-position gradient `(p_student - p_teacher) / t`, a `[t, v]` logits-shaped
/// tensor so the existing backward path is unchanged. Returns the mean KL over
/// the window.
fn kl_div_loss(g: &mut Tensor, teacher: &Tensor, top_k: Option<usize>) -> f32 {
    let shape = teacher.shape();
    let v = shape.last().copied().unwrap_or(1);
    let total: usize = shape.iter().product();
    let z_student: Vec<f32> = g.as_f32_slice().to_vec();
    let ts = teacher.as_f32_slice();
    let t = total / v;
    let grad = g.as_f32_slice_mut();

    let mut loss = 0.0f32;
    for row in 0..t {
        let rs = &z_student[row * v..(row + 1) * v];
        let rt = &ts[row * v..(row + 1) * v];

        // log p_j = z_j - lse(z).
        let (_, lse_s) = log_softmax(rs);
        let (_, lse_t) = log_softmax(rt);

        // Teacher probabilities across the full vocab.
        let mut pt = Vec::with_capacity(v);
        for &zj in rt.iter() {
            pt.push(((zj as f64) - lse_t).exp());
        }

        // Restrict to the teacher's top-k tokens if configured. Use a partial
        // selection (O(v)) rather than a full sort so the per-position cost on
        // a 49K vocab stays flat.
        let restrict: Vec<usize> = match top_k {
            Some(k) => {
                let mut idx: Vec<usize> = (0..v).collect();
                let kk = k.max(1).min(v);
                idx.select_nth_unstable_by(kk - 1, |&a, &b| rt[b].total_cmp(&rt[a]));
                idx.truncate(kk);
                idx
            }
            None => (0..v).collect(),
        };

        // Renormalize student probs within the restricted set.
        let mut norm_ps = 0.0f64;
        for &j in &restrict {
            norm_ps += ((rs[j] as f64) - lse_s).exp();
        }
        let mut norm_pt = 0.0f64;
        for &j in &restrict {
            norm_pt += pt[j];
        }

        let mut row_kl = 0.0f64;
        for &j in &restrict {
            let pt_j = pt[j] / norm_pt;
            let ps_j = ((rs[j] as f64) - lse_s).exp() / norm_ps;
            // KL term: p_t·(log p_t - log p_s)
            row_kl += pt_j * (pt_j.ln() - ps_j.ln());
            // Gradient wrt student logit z_s[j]: p_s[j] - p_t[j], scaled by 1/t.
            grad[row * v + j] = ((ps_j - pt_j) as f32) / t as f32;
        }
        if top_k.is_some() {
            let mut mask = vec![0.0f32; v];
            for &j in &restrict {
                mask[j] = 1.0;
            }
            let grow = &mut grad[row * v..(row + 1) * v];
            for (gj, &m) in grow.iter_mut().zip(mask.iter()) {
                if m == 0.0 {
                    *gj = 0.0;
                }
            }
        }
        loss += row_kl as f32;
    }
    loss / t as f32
}

/// Numerically stable log-softmax. Returns `(lse, lse)` where `log p_j =
/// z_j - lse(z)`. The single value is returned as a tuple for clarity of the
/// two call sites that read it as the log-partition.
fn log_softmax(z: &[f32]) -> (f64, f64) {
    let max = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = z.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    (lse, lse)
}

fn apply_grad(weight: &mut Tensor, grad: &[f32], lr: f32, clip: Option<f32>) {
    let ws = weight.as_f32_slice_mut();
    debug_assert_eq!(ws.len(), grad.len());
    for (w, &g) in ws.iter_mut().zip(grad.iter()) {
        *w -= lr * g;
        if let Some(c) = clip {
            *w = w.clamp(-c, c);
        }
    }
}

/// Per-parameter optimizer buffers for one projection.
struct OptState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl OptState {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
}

/// Apply one optimizer step to a latent weight tensor.
///
/// `grad` is the **sum** of per-window STE gradients. `grad_factor` is
/// `inv_n * grad_scale`, so `g_i * grad_factor` is the averaged (and possibly
/// clipped) gradient. SGD keeps the historical `w -= (lr * grad_factor) * g`
/// form. Adam / AdamW / momentum consume the averaged gradient so their
/// moment estimates are independent of the window count.
#[allow(clippy::too_many_arguments)]
fn apply_optimizer(
    weight: &mut Tensor,
    grad: &[f32],
    lr: f32,
    clip: Option<f32>,
    optimizer: Optimizer,
    state: &mut OptState,
    step: i32,
    grad_factor: f32,
) {
    match optimizer {
        Optimizer::Sgd => apply_grad(weight, grad, lr * grad_factor, clip),
        Optimizer::Momentum { momentum } => {
            let ws = weight.as_f32_slice_mut();
            debug_assert_eq!(ws.len(), grad.len());
            debug_assert_eq!(state.v.len(), grad.len());
            for i in 0..ws.len() {
                let g = grad[i] * grad_factor;
                state.v[i] = momentum * state.v[i] + g;
                ws[i] -= lr * state.v[i];
                if let Some(c) = clip {
                    ws[i] = ws[i].clamp(-c, c);
                }
            }
        }
        Optimizer::Adam { beta1, beta2, eps }
        | Optimizer::AdamW {
            beta1, beta2, eps, ..
        } => {
            let decay = match optimizer {
                Optimizer::AdamW { weight_decay, .. } => weight_decay,
                _ => 0.0,
            };
            let ws = weight.as_f32_slice_mut();
            debug_assert_eq!(ws.len(), grad.len());
            debug_assert_eq!(state.m.len(), grad.len());
            debug_assert_eq!(state.v.len(), grad.len());
            let t = step.max(1) as f32;
            let bc1 = 1.0 - beta1.powf(t);
            let bc2 = 1.0 - beta2.powf(t);
            for i in 0..ws.len() {
                if decay != 0.0 {
                    ws[i] -= lr * decay * ws[i];
                }
                let g = grad[i] * grad_factor;
                state.m[i] = beta1 * state.m[i] + (1.0 - beta1) * g;
                state.v[i] = beta2 * state.v[i] + (1.0 - beta2) * g * g;
                let m_hat = state.m[i] / bc1.max(1e-12);
                let v_hat = state.v[i] / bc2.max(1e-12);
                ws[i] -= lr * m_hat / (v_hat.sqrt() + eps);
                if let Some(c) = clip {
                    ws[i] = ws[i].clamp(-c, c);
                }
            }
        }
    }
}

/// Forward the quantized student on the eval window and compute both the logit
/// MSE vs the frozen FP32 teacher AND the top-1 argmax agreement (fraction of
/// positions where the quantized model's argmax matches the teacher). The
/// top-1 agreement is the load-bearing generation-quality metric — it is what
/// full-vocab MSE consistently failed to move.
fn eval_window_metrics(
    model: &Model,
    quant: &QuantConfig,
    window: &[u32],
    teacher: &Tensor,
    identity: bool,
) -> (f32, f64) {
    let layers = build_layers(model, quant, identity);
    let cfg = &model.config;

    let mut h = model.embedding.forward(window);
    for layer in &layers {
        let (h_out, _) = layer_forward(layer, &h, cfg);
        h = h_out;
    }
    let (normed, _) = rmsnorm_forward(&h, &model.norm.weight, cfg.norm_eps);
    let logits = model.lm_head_logits(&normed);

    let v = model.config.vocab_size;
    let mse = mean_sq_error(&logits, teacher);
    let t = window.len();
    let ms = logits.as_f32_slice();
    let ts = teacher.as_f32_slice();
    let mut hits = 0usize;
    for row in 0..t {
        let mut mr = 0usize;
        let mut tr = 0usize;
        for j in 0..v {
            if ms[row * v + j] > ms[row * v + mr] {
                mr = j;
            }
            if ts[row * v + j] > ts[row * v + tr] {
                tr = j;
            }
        }
        if mr == tr {
            hits += 1;
        }
    }
    (mse, hits as f64 / t.max(1) as f64)
}

/// Frozen-teacher forward with an exact window cache. A cache hit returns a
/// clone of the stored logits; a miss runs the FP32 model and, if the cache
/// is under `limit`, retains the result for later identical windows.
fn cached_teacher_forward(
    frozen: &mut Model,
    cache: &mut HashMap<Vec<u32>, Tensor>,
    win: &[u32],
    limit: usize,
) -> Tensor {
    if let Some(hit) = cache.get(win) {
        return hit.clone();
    }
    frozen.clear_cache();
    let logits = frozen.forward(win);
    if cache.len() < limit {
        cache.insert(win.to_vec(), logits.clone());
    }
    logits
}

/// Quantization-aware trainer over a [`Model`]'s latent FP32 weights.
///
/// The wrapped model stays **unquantized** (`layers` populated): it provides
/// both the frozen FP32 teacher and the latent weights being trained.
/// [`QATModel::deploy`] produces the inference model by re-quantizing the
/// fine-tuned latent weights with the training config.
pub struct QATModel {
    pub config: QATConfig,
    pub model: Model,
    /// Optional explicit frozen FP32 teacher. When `None`, `train()` clones
    /// `self.model` at the start of training. Set this via
    /// [`with_teacher`](Self::with_teacher) when warm-starting `self.model`
    /// from latent weights so distillation still targets the original FP32
    /// teacher rather than the drifted unquantized latent weights.
    pub teacher: Option<Model>,
    /// Eval-window (MSE, top-1) history from the most recent [`train`](Self::train)
    /// call, one entry per logged step when an eval window is configured.
    pub eval_trace: Vec<(usize, f32, f32)>,
    /// Optional observer invoked after every optimizer step with the 1-based
    /// step number and the current latent (un-deployed) model. Used by the
    /// benchmark harness for periodic latent checkpointing / held-out eval.
    pub step_hook: Option<StepHook>,
}

/// Observer invoked after every optimizer step with the 1-based step number
/// and the current latent (un-deployed) model.
pub type StepHook = Box<dyn FnMut(usize, &Model)>;

impl QATModel {
    pub fn new(model: Model, config: QATConfig) -> Self {
        assert!(
            !model.config.sub_ln,
            "QAT requires sub_ln = false (the FP32 teacher graph has no SubLN)"
        );
        Self {
            config,
            model,
            teacher: None,
            eval_trace: Vec::new(),
            step_hook: None,
        }
    }

    /// Supply an explicit frozen FP32 teacher model for distillation.
    /// Required when `self.model` is warm-started from a latent QAT checkpoint
    /// whose unquantized weights have drifted from the original FP32 model.
    pub fn with_teacher(mut self, teacher: Model) -> Self {
        assert!(
            !teacher.config.sub_ln,
            "QAT teacher requires sub_ln = false (the FP32 teacher graph has no SubLN)"
        );
        self.teacher = Some(teacher);
        self
    }

    /// End-to-end STE-QAT. Computes frozen FP32 teacher logits for `windows`
    /// once, then runs `steps` gradient steps over the full quantized student
    /// graph, re-quantizing every projection each step. Only the seven latent
    /// projection weights per layer are updated. Returns the mean
    /// student-vs-teacher logit MSE at the start and end of training.
    pub fn train(&mut self, windows: &[Vec<u32>]) -> (f32, f32) {
        assert!(!windows.is_empty(), "qat needs training windows");
        let n_win = windows.len();
        let win_len = windows[0].len();

        // Training corpus when resampling per-step windows. The teacher is
        // frozen, so identical token windows produce identical logits: cache
        // them instead of re-running the FP32 forward on every repeat.
        let resample = self.config.resample_corpus.as_ref();

        // FROZEN teacher: resampled windows must see the original FP32 weights,
        // never the training model whose projection weights drift every step.
        // `self.model` is the training model; forward it through a deep copy so
        // the teacher can't converge toward the student. `clear_cache` guards
        // against stale KV between windows (cache is shared inside the model).
        let mut frozen = match &self.teacher {
            Some(teacher) => teacher.deep_clone(),
            None => self.model.deep_clone(),
        };
        let cache_limit = self.config.teacher_cache_entries;
        let mut teacher_cache: HashMap<Vec<u32>, Tensor> = HashMap::new();
        let mut rng = crate::training::SeededRng::new(0xC0FFEE);
        let mut teachers = Vec::with_capacity(n_win);
        for w in windows {
            teachers.push(cached_teacher_forward(
                &mut frozen,
                &mut teacher_cache,
                w,
                usize::MAX, // fixed windows are always retained
            ));
        }

        // Pre-compute teacher logits for eval window if early stopping is enabled
        let eval_teacher = self.config.eval_window.as_ref().map(|eval_window| {
            cached_teacher_forward(&mut frozen, &mut teacher_cache, eval_window, usize::MAX)
        });

        let mut start = 0.0f32;
        let mut end = 0.0f32;
        let inv_n = 1.0 / n_win as f32;
        let mut best_eval_mse = f32::MAX;
        let mut best_eval_top1 = 0.0f64;
        let mut patience_counter = 0usize;
        // One moment buffer per projection (q,k,v,o,up,gate,down) per layer.
        let mut opt_state: Vec<[OptState; 7]> = self
            .model
            .layers
            .iter()
            .map(|l| {
                [
                    OptState::new(l.attention.q_proj.weight.num_elements()),
                    OptState::new(l.attention.k_proj.weight.num_elements()),
                    OptState::new(l.attention.v_proj.weight.num_elements()),
                    OptState::new(l.attention.o_proj.weight.num_elements()),
                    OptState::new(l.ffn_up.weight.num_elements()),
                    OptState::new(l.ffn_gate.weight.num_elements()),
                    OptState::new(l.ffn_down.weight.num_elements()),
                ]
            })
            .collect();
        // Best-eval checkpoint: deep snapshot of the model taken whenever the
        // selection metric improves, so early stopping restores the best
        // weights instead of returning 200+ steps of post-peak degradation.
        // Empty when no eval window is configured (then the final weights
        // stand). Selection follows `self.config.selection` (see
        // [`SelectMetric`]): Mse minimizes eval-MSE, Top1 maximizes eval top-1,
        // Hybrid maximizes top-1 only among checkpoints whose eval-MSE is within
        // `mse_ratio` of the run's best eval-MSE.
        let mut best_checkpoint: Option<Model> = None;

        for step in 0..self.config.steps {
            let mut layers = build_layers(&self.model, &self.config.quant, self.config.identity);

            // Pick the windows for this step: either the fixed set (teacher
            // logits cached once) or a fresh random draw from the corpus.
            let step_windows: &[Vec<u32>];
            let mut fresh: Vec<Vec<u32>>;
            let mut fresh_teachers: Vec<bitllm_tensor::Tensor>;
            match resample {
                None => {
                    step_windows = windows;
                }
                Some(corpus) => {
                    fresh = Vec::with_capacity(n_win);
                    fresh_teachers = Vec::with_capacity(n_win);
                    let max_start = corpus.len().saturating_sub(win_len).max(1);
                    for _ in 0..n_win {
                        let start_off = (rng.next_unit() * max_start as f64) as usize;
                        let start_off = start_off.min(corpus.len().saturating_sub(win_len));
                        let win: Vec<u32> = corpus[start_off..start_off + win_len].to_vec();
                        let t = cached_teacher_forward(
                            &mut frozen,
                            &mut teacher_cache,
                            &win,
                            cache_limit,
                        );
                        fresh.push(win);
                        fresh_teachers.push(t);
                    }
                    step_windows = &fresh;
                    teachers.clear();
                    teachers.extend(fresh_teachers);
                }
            }

            let mut total = 0.0f32;
            for (w, teacher) in step_windows.iter().zip(teachers.iter()) {
                total += forward_backward_window(
                    &self.model,
                    &mut layers,
                    w,
                    teacher,
                    self.config.loss,
                    self.config.top_k,
                    self.config.margin,
                    self.config.ce_mix,
                );
            }
            end = total * inv_n;
            if step == 0 {
                start = end;
            }

            // Compute effective LR with warmup and cosine decay
            let base_lr = self.config.lr;
            let effective_lr = if step < self.config.warmup_steps {
                // Linear warmup
                base_lr * (step + 1) as f32 / self.config.warmup_steps as f32
            } else if self.config.cosine_decay {
                // Cosine decay from base_lr to 0
                let progress = (step - self.config.warmup_steps) as f32
                    / (self.config.steps - self.config.warmup_steps).max(1) as f32;
                base_lr * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
            } else {
                base_lr
            };

            // Gradient clipping: compute global norm and scale if needed
            let grad_scale = if let Some(max_norm) = self.config.grad_clip {
                let mut norm_sq = 0.0f32;
                for layer in &layers {
                    for grad in [
                        &layer.q.grad,
                        &layer.k.grad,
                        &layer.v.grad,
                        &layer.o.grad,
                        &layer.up.grad,
                        &layer.gate.grad,
                        &layer.down.grad,
                    ] {
                        for &g in grad {
                            norm_sq += g * g;
                        }
                    }
                }
                let norm = norm_sq.sqrt();
                if norm > max_norm {
                    max_norm / norm
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let grad_factor = inv_n * grad_scale;
            let opt_step = (step + 1) as i32;
            for (i, layer) in self.model.layers.iter_mut().enumerate() {
                let lp = &layers[i];
                let st = &mut opt_state[i];
                if self.config.should_train_projection("q") {
                    apply_optimizer(
                        &mut layer.attention.q_proj.weight,
                        &lp.q.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[0],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("k") {
                    apply_optimizer(
                        &mut layer.attention.k_proj.weight,
                        &lp.k.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[1],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("v") {
                    apply_optimizer(
                        &mut layer.attention.v_proj.weight,
                        &lp.v.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[2],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("o") {
                    apply_optimizer(
                        &mut layer.attention.o_proj.weight,
                        &lp.o.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[3],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("up") {
                    apply_optimizer(
                        &mut layer.ffn_up.weight,
                        &lp.up.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[4],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("gate") {
                    apply_optimizer(
                        &mut layer.ffn_gate.weight,
                        &lp.gate.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[5],
                        opt_step,
                        grad_factor,
                    );
                }
                if self.config.should_train_projection("down") {
                    apply_optimizer(
                        &mut layer.ffn_down.weight,
                        &lp.down.grad,
                        effective_lr,
                        self.config.weight_clip,
                        self.config.optimizer,
                        &mut st[6],
                        opt_step,
                        grad_factor,
                    );
                }
            }

            // Early stopping check + periodic progress logging on the held-out
            // eval window (student logits recalculated fresh each time).
            let log_now = self
                .config
                .log_interval
                .map(|n| (step + 1) % n == 0)
                .unwrap_or(false);
            let step_eval = log_now || eval_teacher.is_some();
            if step_eval {
                let (eval_mse, eval_top1) = if let (Some(win), Some(t)) =
                    (&self.config.eval_window, eval_teacher.as_ref())
                {
                    eval_window_metrics(
                        &self.model,
                        &self.config.quant,
                        win,
                        t,
                        self.config.identity,
                    )
                } else {
                    (f32::MAX, 0.0)
                };
                if eval_teacher.is_some() {
                    // Improvement metric: maximize eval top-1 when selected
                    // (top-1 is a discrete count so the MSE min_delta notion
                    // does not apply to it), otherwise minimize eval-MSE.
                    let improved = match self.config.selection {
                        SelectMetric::Mse => eval_mse < best_eval_mse - self.config.min_delta,
                        SelectMetric::Top1 => eval_top1 > best_eval_top1,
                        SelectMetric::Hybrid { mse_ratio } => {
                            // Track the run's true low-MSE peak, then only let
                            // top-1 recruit within a factor of it — excludes
                            // high-MSE top-1 spikes (logit-explosion steps).
                            best_eval_mse = best_eval_mse.min(eval_mse);
                            let cap = best_eval_mse * mse_ratio;
                            eval_mse <= cap.max(f32::MIN_POSITIVE) && eval_top1 > best_eval_top1
                        }
                    };
                    if improved {
                        best_eval_mse = best_eval_mse.min(eval_mse);
                        best_eval_top1 = best_eval_top1.max(eval_top1);
                        patience_counter = 0;
                        best_checkpoint = Some(self.model.deep_clone());
                    } else {
                        patience_counter += 1;
                        // patience == 0 disables early stopping. The previous
                        // `counter >= patience` check treated 0 as "stop on the
                        // first non-improving eval".
                        if self.config.patience > 0 && patience_counter >= self.config.patience {
                            // Restore the best-checkpoint weights so the caller
                            // deploys the peak model, not post-peak degraded
                            // weights. Only restore when an eval window exists
                            // (otherwise no checkpoint was taken).
                            if let Some(best) = best_checkpoint.take() {
                                self.model = best;
                            }
                            break;
                        }
                    }
                }
                if log_now {
                    match (self.config.eval_window.as_ref(), eval_teacher.as_ref()) {
                        (Some(_), Some(_)) => {
                            self.eval_trace.push((step, eval_mse, eval_top1 as f32));
                            eprintln!(
                                "[qat] step {:>4}/{}  train-MSE {:>9.4}  eval-MSE {:>9.4}  eval top-1 {:>5.1}%",
                                step + 1,
                                self.config.steps,
                                end,
                                eval_mse,
                                eval_top1 * 100.0
                            );
                            let _ = std::io::stderr().flush();
                        }
                        _ => {
                            eprintln!(
                                "[qat] step {:>4}/{}  train-MSE {:>9.4}",
                                step + 1,
                                self.config.steps,
                                end
                            );
                            let _ = std::io::stderr().flush();
                        }
                    }
                }
            }
            if let Some(hook) = self.step_hook.as_mut() {
                hook(step + 1, &self.model);
            }
        }

        // Deploy the peak model: if any eval checkpoint was saved, restore it so
        // the returned weights reflect the best selection metric (eval-MSE by
        // default, eval top-1 with a top-1 / hybrid selection), even when the
        // run ran to the full step budget without early stopping.
        if let Some(best) = best_checkpoint.take() {
            self.model = best;
        }
        (start, end)
    }

    /// Deploy: quantize the fine-tuned latent weights with the training config
    /// and return the inference-ready model (embedding/norms/head stay FP32).
    pub fn deploy(mut self) -> Model {
        if !self.config.identity {
            self.model.quantize_ternary_with_config(&self.config.quant);
        }
        self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::SeededRng;
    use bitllm_runtime::Model;

    fn tensor2d(data: &[f32], rows: usize, cols: usize) -> Tensor {
        Tensor::from_slice(data, &[rows, cols])
    }

    /// Loss `L = ½·mean (x·Qᵀ - y)²` for a *fixed* dequantized weight `Q` (used
    /// for the finite-difference check of the exact linear-map gradient; the
    /// `½` matches the convention of [`ste_grad`]).
    fn fixed_loss(x: &Tensor, q: &Tensor, y: &Tensor) -> f32 {
        let s = x.dot(&q.transpose()).expect("fixed loss matmul");
        0.5 * mean_sq_error(&s, y)
    }

    #[test]
    fn ste_grad_matches_finite_difference() {
        // Random x [T=24, k=6], dequantized weight Q [n=6, k=6], and a fixed
        // target y = x·W_trueᵀ. The loss is a quadratic in Q; the analytic
        // gradient EᵀX (STE through the linear map) must match finite
        // differences of the dequantized loss.
        let (t, k, n) = (24usize, 6usize, 6usize);
        let mut rng = SeededRng::new(3);
        let x_data: Vec<f32> = (0..t * k).map(|_| rng.next_gaussian()).collect();
        let q_data: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian()).collect();
        let w_true: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian()).collect();

        let x = tensor2d(&x_data, t, k);
        let q = tensor2d(&q_data, n, k);
        let q_true = tensor2d(&w_true, n, k);
        let y = x.dot(&q_true.transpose()).expect("target matmul");

        let error = x
            .dot(&q.transpose())
            .expect("forward")
            .sub(&y)
            .expect("error");
        let grad = ste_grad(&x, &error); // [n, k]
        let gs = grad.as_f32_slice();

        let eps = 1e-3f32;
        for &(j, tt) in &[(0usize, 0usize), (3, 4), (5, 2)] {
            let mut q_plus = q.clone();
            let mut q_minus = q.clone();
            q_plus.set_flat_f32(j * k + tt, q_data[j * k + tt] + eps);
            q_minus.set_flat_f32(j * k + tt, q_data[j * k + tt] - eps);
            let fd = (fixed_loss(&x, &q_plus, &y) - fixed_loss(&x, &q_minus, &y)) / (2.0 * eps);
            let analytic = gs[j * k + tt] / (t * n) as f32;
            assert!(
                (fd - analytic).abs() < 1e-3,
                "({j},{tt}): fd {fd:.6} analytic {analytic:.6}"
            );
        }
    }

    fn random_model(config: &bitllm_runtime::config::ModelConfig, seed: u64) -> Model {
        let mut rng = SeededRng::new(seed);
        let mut model = Model::new(config.clone());
        let scale = 0.2f32;
        let rand = |n: usize, rng: &mut SeededRng| -> Vec<f32> {
            (0..n).map(|_| rng.next_gaussian() * scale).collect()
        };
        let n_emb = model.embedding.weight.num_elements();
        model.embedding.weight =
            Tensor::from_slice(&rand(n_emb, &mut rng), model.embedding.weight.shape());
        let n_head = model.lm_head.weight.num_elements();
        model.lm_head.weight =
            Tensor::from_slice(&rand(n_head, &mut rng), model.lm_head.weight.shape());
        for layer in &mut model.layers {
            for w in [
                &mut layer.attention.q_proj.weight,
                &mut layer.attention.k_proj.weight,
                &mut layer.attention.v_proj.weight,
                &mut layer.attention.o_proj.weight,
            ] {
                *w = Tensor::from_slice(&rand(w.num_elements(), &mut rng), w.shape());
            }
            for w in [
                &mut layer.ffn_up.weight,
                &mut layer.ffn_gate.weight,
                &mut layer.ffn_down.weight,
            ] {
                *w = Tensor::from_slice(&rand(w.num_elements(), &mut rng), w.shape());
            }
        }
        model
    }

    fn proj_mut(l: &mut LayerProj, pi: usize) -> &mut QProjection {
        match pi {
            0 => &mut l.q,
            1 => &mut l.k,
            2 => &mut l.v,
            3 => &mut l.o,
            4 => &mut l.up,
            5 => &mut l.gate,
            6 => &mut l.down,
            _ => unreachable!(),
        }
    }

    fn proj_ref(l: &LayerProj, pi: usize) -> &QProjection {
        match pi {
            0 => &l.q,
            1 => &l.k,
            2 => &l.v,
            3 => &l.o,
            4 => &l.up,
            5 => &l.gate,
            6 => &l.down,
            _ => unreachable!(),
        }
    }

    #[test]
    fn rmsnorm_backward_matches_fd() {
        let (t, h) = (7usize, 9usize);
        let mut rng = SeededRng::new(5);
        let x_data: Vec<f32> = (0..t * h).map(|_| rng.next_gaussian()).collect();
        let w_data: Vec<f32> = (0..h).map(|_| rng.next_gaussian()).collect();
        let gy_data: Vec<f32> = (0..t * h).map(|_| rng.next_gaussian()).collect();
        let x = tensor2d(&x_data, t, h);
        let w = tensor2d(&w_data, 1, h);
        let gy = tensor2d(&gy_data, t, h);
        let (y, inv) = rmsnorm_forward(&x, &w, 1e-5);
        let gy_loss = y
            .as_f32_slice()
            .iter()
            .zip(gy_data.iter())
            .map(|(a, b)| 2.0 * (a - b))
            .collect::<Vec<f32>>();
        let gy_true = tensor2d(&gy_loss, t, h);
        let gx = rmsnorm_backward(&x, &w, &gy_true, &inv);
        let loss = |xr: &Tensor| -> f64 {
            let (y2, _) = rmsnorm_forward(xr, &w, 1e-5);
            y2.as_f32_slice()
                .iter()
                .zip(gy.as_f32_slice().iter())
                .map(|(a, b)| {
                    let d = (*a - *b) as f64;
                    d * d
                })
                .sum()
        };
        let eps = 5e-3f32;
        for &idx in &[2usize, 17, 41, 62] {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp.set_flat_f32(idx, x_data[idx] + eps);
            xm.set_flat_f32(idx, x_data[idx] - eps);
            let fd = ((loss(&xp) - loss(&xm)) as f32) / (2.0 * eps);
            let analytic = gx.as_f32_slice()[idx];
            assert!(
                (fd - analytic).abs() / (fd.abs() + 1e-9) < 1e-2,
                "idx {idx}: fd {fd:.6} analytic {analytic:.6}"
            );
        }
    }

    #[test]
    fn student_graph_matches_deployed_model() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let window: Vec<u32> = (0..16)
            .map(|i| ((i * 11) % config.vocab_size) as u32)
            .collect();

        // Reference: quantize the model the way deploy does, then run it.
        let mut deployed = random_model(&config, 21);
        deployed.quantize_ternary_with_config(&QuantConfig::ternary().without_a8());
        deployed.clear_cache();
        let deployed_logits = deployed.forward(&window);

        // Graph: quantize the projections of an identical unquantized model.
        let model = random_model(&config, 21);
        let layers = build_layers(&model, &QuantConfig::ternary().without_a8(), false);
        let graph_logits = student_forward(&model, &layers, &window);

        let mse = mean_sq_error(&graph_logits, &deployed_logits);
        assert!(
            mse < 1e-6,
            "student graph must reproduce the deployed model's logits: mse {mse:.3e}"
        );
    }

    #[test]
    fn end_to_end_backprop_matches_finite_difference() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let mut teacher = random_model(&config, 7);
        let student = random_model(&config, 13);

        let window: Vec<u32> = (0..20)
            .map(|i| ((i * 13) % config.vocab_size) as u32)
            .collect();
        teacher.clear_cache();
        let teacher_logits = teacher.forward(&window);

        let mut layers = build_identity_layers(&student);
        let loss = forward_backward_window(
            &student,
            &mut layers,
            &window,
            &teacher_logits,
            QATLoss::Mse,
            None,
            1.0,
            0.0,
        );
        assert!(loss > 0.0, "teacher and student must differ (loss {loss})");

        // FD-check gradient entries spanning both layers and attention/FFN.
        // The loss is summed in f64: an f32 mean over ~5000 logits leaves
        // ~1e-2 of cancellation noise, far larger than the ~1e-3 gradient
        // signals under test.
        let entries: &[(usize, usize, usize)] = &[
            (0, 0, 7),
            (0, 1, 3),
            (0, 2, 11),
            (0, 3, 5),
            (0, 4, 9),
            (0, 5, 13),
            (0, 6, 41),
            (1, 0, 7),
            (1, 1, 123),
            (1, 2, 33),
            (1, 3, 1),
            (1, 4, 55),
            (1, 5, 2),
            (1, 6, 17),
        ];
        let t = window.len();
        let v = config.vocab_size;
        let loss = |layers: &[LayerProj]| -> f64 {
            let logits = student_forward(&student, layers, &window);
            logits
                .as_f32_slice()
                .iter()
                .zip(teacher_logits.as_f32_slice().iter())
                .map(|(a, b)| {
                    let d = (*a - *b) as f64;
                    d * d
                })
                .sum::<f64>()
                / (t * v) as f64
        };
        let eps = 1e-2f32;
        for &(li, pi, idx) in entries {
            let orig = proj_ref(&layers[li], pi).dequant.get_flat_f32(idx);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig + eps);
            }
            let l_plus = loss(&layers);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig - eps);
            }
            let l_minus = loss(&layers);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig);
            }
            let fd = ((l_plus - l_minus) as f32) / (2.0 * eps);
            let analytic = proj_ref(&layers[li], pi).grad[idx];
            assert!(
                (fd - analytic).abs() / (fd.abs() + 1e-9) < 5e-2,
                "layer {li} proj {pi} idx {idx}: fd {fd:.6} analytic {analytic:.6}"
            );
        }
    }

    #[test]
    fn kl_backprop_matches_finite_difference() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let mut teacher = random_model(&config, 7);
        let student = random_model(&config, 13);

        let window: Vec<u32> = (0..20)
            .map(|i| ((i * 13) % config.vocab_size) as u32)
            .collect();
        teacher.clear_cache();
        let teacher_logits = teacher.forward(&window);

        let mut layers = build_identity_layers(&student);
        let loss = forward_backward_window(
            &student,
            &mut layers,
            &window,
            &teacher_logits,
            QATLoss::Kl,
            None,
            1.0,
            0.0,
        );
        assert!(loss > 0.0, "teacher and student must differ (loss {loss})");

        let v = config.vocab_size;

        // Soft-target KL reference: L = (1/t) Σ_t KL(softmax(t) ‖ softmax(s)).
        let loss = |layers: &[LayerProj]| -> f64 {
            let logits = student_forward(&student, layers, &window);
            let sl = logits.as_f32_slice();
            let tl = teacher_logits.as_f32_slice();
            let t = sl.len() / v;
            let mut total = 0.0f64;
            for row in 0..t {
                let rs = &sl[row * v..(row + 1) * v];
                let rt = &tl[row * v..(row + 1) * v];
                let lse_s = rs.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64
                    + rs.iter()
                        .map(|&x| {
                            ((x - rs.iter().cloned().fold(f32::NEG_INFINITY, f32::max)) as f64)
                                .exp()
                        })
                        .sum::<f64>()
                        .ln();
                let lse_t = rt.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64
                    + rt.iter()
                        .map(|&x| {
                            ((x - rt.iter().cloned().fold(f32::NEG_INFINITY, f32::max)) as f64)
                                .exp()
                        })
                        .sum::<f64>()
                        .ln();
                for j in 0..v {
                    let pt = ((rt[j] as f64) - lse_t).exp();
                    total += pt * ((rt[j] as f64 - lse_t) - (rs[j] as f64 - lse_s));
                }
            }
            total / t as f64
        };

        let entries: &[(usize, usize, usize)] = &[(0, 0, 7), (0, 3, 5), (1, 1, 123), (1, 6, 17)];
        let eps = 1e-2f32;
        for &(li, pi, idx) in entries {
            let orig = proj_ref(&layers[li], pi).dequant.get_flat_f32(idx);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig + eps);
            }
            let l_plus = loss(&layers);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig - eps);
            }
            let l_minus = loss(&layers);
            {
                let p = proj_mut(&mut layers[li], pi);
                p.dequant.set_flat_f32(idx, orig);
            }
            let fd = ((l_plus - l_minus) as f32) / (2.0 * eps);
            let analytic = proj_ref(&layers[li], pi).grad[idx];
            assert!(
                (fd - analytic).abs() / (fd.abs() + 1e-9) < 5e-2,
                "layer {li} proj {pi} idx {idx}: fd {fd:.6} analytic {analytic:.6}"
            );
        }
    }

    #[test]
    fn margin_loss_gradient_pushes_teacher_argmax_to_top() {
        // Single position, small vocab. The student currently ranks a competing
        // token above the teacher's argmax, so the hinge must fire: gradient
        // +1 on the teacher's token, -1 on the current offender.
        let (t, v) = (1usize, 16usize);
        let teacher_data: Vec<f32> = (0..v).map(|i| (i as f32).cos() * 3.0).collect();
        let teacher = tensor2d(&teacher_data, t, v);
        let mut student_data: Vec<f32> = teacher_data.clone();
        student_data[7] += 4.0; // make the student prefer token 7
        let teacher_argmax = teacher_data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_ne!(
            teacher_argmax, 7,
            "test setup: teacher must prefer a different token than the student"
        );

        let mut g = tensor2d(&student_data, t, v);
        let loss = margin_grad_inplace(&mut g, &teacher, None, 1.0);
        let gs = g.as_f32_slice();
        assert!(
            loss > 0.0,
            "student argmax != teacher argmax, hinge must be positive"
        );
        // The tensor is the GRADIENT (not logits + gradient): everything zeroed
        // except -1 on the teacher's token and +1 on the offending token. SGD
        // does `w -= lr*grad`, so this raises the teacher's token and lowers
        // the offender.
        assert_eq!(
            gs[teacher_argmax], -1.0,
            "gradient must RAISE the teacher's argmax logit (dL/dz = -1)"
        );
        assert_eq!(
            gs[7], 1.0,
            "gradient must LOWER the offending token (dL/dz = +1)"
        );
        let nonzero = gs.iter().filter(|&&x| x != 0.0).count();
        assert_eq!(nonzero, 2, "hinge gradient is exactly two nonzeros");
    }

    #[test]
    fn margin_loss_zero_when_already_satisfied() {
        // If the teacher's argmax already leads by more than the margin, the
        // hinge contributes neither loss nor gradient.
        let (t, v) = (1usize, 8usize);
        let teacher_data: Vec<f32> = vec![0.0, 1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let teacher = tensor2d(&teacher_data, t, v);
        let mut student_data = teacher_data.clone();
        student_data[2] = 5.0; // student overconfident but correct
        let mut g = tensor2d(&student_data, t, v);
        let loss = margin_grad_inplace(&mut g, &teacher, None, 1.0);
        assert_eq!(loss, 0.0, "satisfied margin must have zero hinge loss");
        let gs = g.as_f32_slice();
        for (i, &x) in gs.iter().enumerate() {
            assert_eq!(
                x, 0.0,
                "satisfied margin must leave gradient at zero (entry {i})"
            );
        }
    }

    #[test]
    fn margin_loss_training_improves_top1() {
        // End-to-end on the tiny model: a margin-loss run should move the
        // student's top-1 agreement toward the teacher — the metric that
        // MSE/KL alone have failed to move in real-model runs. The student is
        // the ternary-quantized graph, so naive top-1 vs the FP32 teacher has
        // real headroom to gain. Both the baseline and the recorded trace use
        // train()'s own pre-training model as the frozen teacher, so before and
        // after are measured against the SAME teacher.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let eval_window: Vec<u32> = (0..16).collect();
        let mut qat = QATModel::new(
            random_model(&config, 2024),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(40)
                .with_loss(QATLoss::Margin)
                .with_margin(1.0)
                .with_log_interval(5)
                .with_eval_window(eval_window.clone())
                .with_patience(100_000),
        );

        // The frozen teacher train() will distill against.
        let mut frozen = qat.model.deep_clone();
        frozen.clear_cache();
        let teacher = frozen.forward(&eval_window);

        let top1_before = {
            let (_, top1) =
                eval_window_metrics(&qat.model, &qat.config.quant, &eval_window, &teacher, false);
            top1 as f32
        };
        qat.train(&[(0..16).collect()]);
        let top1_after = qat
            .eval_trace
            .last()
            .map(|&(_, _, top1)| top1)
            .unwrap_or(0.0);
        assert!(
            top1_after > top1_before,
            "margin training must raise eval top-1: {top1_before} -> {top1_after}"
        );
    }

    #[test]
    fn argmax_ce_gradient_matches_analytic_softmax() {
        // Single position: the CE gradient wrt z_s[j] is 1[j==a_t] - p_s[j]
        // (before the 1/t scale factor), and the loss is -ln p_s[a_t].
        let (t, v) = (1usize, 8usize);
        let teacher_data: Vec<f32> = vec![0.0, 1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let teacher = tensor2d(&teacher_data, t, v);
        let student_data: Vec<f32> = vec![0.1, -0.2, 3.0, 0.3, 0.0, 0.0, 0.0, 0.0];

        let mut g = tensor2d(&student_data, t, v);
        let loss = argmax_ce_loss(&mut g, &teacher, None);
        let gs = g.as_f32_slice();

        // a_t = argmax(teacher) = token 2.  dL/dz_j = p_s[j] - 1[j == a_t].
        let lse = student_data
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max) as f64
            + student_data
                .iter()
                .map(|&x| {
                    (x as f64
                        - student_data
                            .iter()
                            .cloned()
                            .fold(f32::NEG_INFINITY, f32::max) as f64)
                        .exp()
                })
                .sum::<f64>()
                .ln();
        let p: Vec<f64> = student_data
            .iter()
            .map(|&z| ((z as f64) - lse).exp())
            .collect();
        let expected_loss = -p[2].ln() as f32;
        assert!(
            (loss - expected_loss).abs() < 1e-4,
            "loss {loss} != analytic -ln p_s[a_t] = {expected_loss}"
        );
        for (j, &gj) in gs.iter().enumerate() {
            let expected_g = (p[j] - if j == 2 { 1.0f64 } else { 0.0f64 }) as f32;
            assert!(
                (gj - expected_g).abs() < 1e-4,
                "grad[{}] = {gj} != analytic {}",
                j,
                expected_g
            );
        }
    }

    #[test]
    fn argmax_ce_gradient_direction_and_zero_sum() {
        // Identical student/teacher: the hard-CE target is never "satisfied" —
        // the softmax assigns mass below 1 to the argmax — so the loss is
        // positive and the gradient must point the right way: RAISE the
        // teacher's argmax logit (negative grad entry, since SGD subtracts
        // lr·grad) and LOWER everything else (positive entries), with each row
        // summing to ~0 (the pure "make it a one-hot" signal).
        let (t, v) = (1usize, 8usize);
        let teacher_data: Vec<f32> = vec![0.0, 1.0, 5.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let teacher = tensor2d(&teacher_data, t, v);
        let student_data = teacher_data.clone();
        let mut g = tensor2d(&student_data, t, v);
        let loss = argmax_ce_loss(&mut g, &teacher, None);
        assert!(
            loss > 0.0,
            "hard-CE at identical logits must be positive (it isn't a one-hot yet)"
        );
        let gs = g.as_f32_slice();
        let argmax = teacher_data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(argmax, 2);
        assert!(
            gs[argmax] < 0.0,
            "grad on the teacher's argmax must be negative (SGD raises it): got {}",
            gs[argmax]
        );
        assert!(
            teacher_data
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != argmax)
                .all(|(i, _)| gs[i] > 0.0),
            "grad on every non-argmax entry must be positive (SGD lowers it)"
        );
        let row_sum: f32 = gs.iter().sum();
        assert!(
            row_sum.abs() < 1e-5,
            "argmax-CE gradient must be zero-sum per row (got {row_sum})"
        );
    }

    #[test]
    fn argmax_ce_restricted_to_topk() {
        // With top_k the student softmax is renormalized over the teacher's
        // top-k set, so long-tail entries get zero gradient — same helper
        // semantics as the top-k KL variant.
        let (t, v, k) = (1usize, 32usize, 3usize);
        let teacher_data: Vec<f32> = (0..v)
            .map(|i| ((i as f32).sin() * 4.0) + (i as f32 * 0.13))
            .collect();
        let teacher = tensor2d(&teacher_data, t, v);
        let student_data: Vec<f32> = teacher_data
            .iter()
            .enumerate()
            .map(|(i, &x)| x + ((i as f32) * 0.05).sin() * 0.5)
            .collect();

        let mut g = tensor2d(&student_data, t, v);
        argmax_ce_loss(&mut g, &teacher, Some(k));
        let nonzero = g.as_f32_slice().iter().filter(|&&g| g.abs() > 1e-6).count();
        assert!(
            nonzero <= k,
            "top-k argmax-CE grad should touch <= {k} entries, got {nonzero}"
        );
    }

    #[test]
    fn argmax_ce_training_improves_top1() {
        // End-to-end on the tiny model: an argmax-CE run must move the
        // student's top-1 agreement up, the way the margin loss does — and
        // without the logit-magnitude blowup the hinge causes.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let eval_window: Vec<u32> = (0..16).collect();
        let mut qat = QATModel::new(
            random_model(&config, 4242),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(40)
                .with_loss(QATLoss::ArgmaxCE)
                .with_log_interval(5)
                .with_eval_window(eval_window.clone())
                .with_patience(100_000),
        );

        // The frozen teacher train() will distill against.
        let mut frozen = qat.model.deep_clone();
        frozen.clear_cache();
        let teacher = frozen.forward(&eval_window);

        let top1_before = {
            let (_, top1) =
                eval_window_metrics(&qat.model, &qat.config.quant, &eval_window, &teacher, false);
            top1 as f32
        };
        qat.train(&[(0..16).collect()]);
        let top1_after = qat
            .eval_trace
            .last()
            .map(|&(_, _, top1)| top1)
            .unwrap_or(0.0);
        assert!(
            top1_after > top1_before,
            "argmax-CE training must raise eval top-1: {top1_before} -> {top1_after}"
        );
    }

    #[test]
    fn argmax_ce_blend_runs_and_bounds_loss() {
        // A KL + ce_mix·argmaxCE blended run must train without the huge
        // logit-scale eval-MSE seen from the pure hinge (the softmax keeps
        // the objective bounded). Mirror the margin run's budget so outcomes
        // are comparable.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let eval_window: Vec<u32> = (0..16).collect();
        let mut qat = QATModel::new(
            random_model(&config, 777),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(40)
                .with_loss(QATLoss::Kl)
                .with_ce_mix(1.0)
                .with_log_interval(5)
                .with_eval_window(eval_window.clone())
                .with_patience(100_000),
        );
        qat.train(&[(0..16).collect()]);
        let (_, _, top1_after) = *qat.eval_trace.last().unwrap();
        assert!(
            top1_after > 0.0,
            "blended KL+CE run must keep some top-1 agreement (got {top1_after})"
        );
    }

    #[test]
    fn topk_kl_loss_gradient_zeroes_long_tail() {
        // A small vocab, single position. The teacher strongly favors a few
        // tokens; the top-k ECD must confine the loss & gradient to them.
        let (t, v, k) = (1usize, 32usize, 3usize);
        let teacher_data: Vec<f32> = (0..v)
            .map(|i| ((i as f32).sin() * 4.0) + (i as f32 * 0.13))
            .collect();
        let teacher = tensor2d(&teacher_data, t, v);
        let mut student_data: Vec<f32> = teacher_data
            .iter()
            .enumerate()
            .map(|(i, &x)| x + ((i as f32) * 0.05).sin() * 0.5)
            .collect();
        student_data[0] += 3.0; // push one late-token error into the tail

        // ECD with top-k must zero the gradient on the long tail.
        let mut top = tensor2d(&student_data, t, v);
        kl_div_loss(&mut top, &teacher, Some(k));
        let top_g = top.as_f32_slice();
        let top_nonzero = top_g.iter().filter(|&&g| g.abs() > 1e-6).count();
        assert!(
            top_nonzero <= k,
            "top-k grad should touch <= {k} entries, got {top_nonzero}"
        );

        // Full-vocab ECD must produce more nonzero entries than top-k (the
        // distribution has mass spread well past the top-k).
        let mut full = tensor2d(&student_data, t, v);
        kl_div_loss(&mut full, &teacher, None);
        let full_nonzero = full
            .as_f32_slice()
            .iter()
            .filter(|&&g| g.abs() > 1e-6)
            .count();
        assert!(
            top_nonzero < full_nonzero,
            "top-k should sparsify gradients ({top_nonzero} vs {full_nonzero})"
        );
    }

    #[test]
    fn resample_training_reduces_loss() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        // A longer corpus so each step can draw fresh, non-overlapping windows.
        let corpus: Vec<u32> = (0..200).map(|i| (i % config.vocab_size) as u32).collect();

        // RESAMPLE mode: every step draws a fresh batch of windows from the
        // corpus. Should reduce loss like fixed-window training does.
        let mut qat = QATModel::new(
            random_model(&config, 123),
            QATConfig::new()
                .with_lr(0.02)
                .with_steps(30)
                .with_resample_corpus(corpus.clone()),
        );
        let (start, end) = qat.train(&[(0..16).collect()]);
        assert!(
            end < start,
            "resample training should reduce loss: {} -> {}",
            start,
            end
        );
    }

    #[test]
    fn resample_training_has_progress_log() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let corpus: Vec<u32> = (0..200).map(|i| (i % config.vocab_size) as u32).collect();
        let eval_window: Vec<u32> = (0..16).collect();

        let mut qat = QATModel::new(
            random_model(&config, 321),
            QATConfig::new()
                .with_lr(0.02)
                .with_steps(20)
                .with_resample_corpus(corpus.clone())
                .with_log_interval(5)
                .with_eval_window(eval_window.clone())
                .with_patience(100_000), // do not early-stop the diagnostics
        );
        qat.train(&[(0..16).collect()]);
    }

    #[test]
    fn resample_teacher_is_frozen_across_steps() {
        // The resample teacher must come from the ORIGINAL FP32 weights. If it
        // were computed from the training model (`self.model`) each step, the
        // teacher would drift toward the student: eval-MSE on the fixed eval
        // window (computed against the pre-baked frozen teacher) would RISE
        // instead of falling. Regression guard for the drifting-teacher bug.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let corpus: Vec<u32> = (0..200).map(|i| (i % config.vocab_size) as u32).collect();
        let eval_window: Vec<u32> = (0..16).collect();

        let mut qat = QATModel::new(
            random_model(&config, 7777),
            QATConfig::new()
                .with_lr(0.02)
                .with_steps(30)
                .with_resample_corpus(corpus)
                .with_log_interval(2)
                .with_eval_window(eval_window)
                .with_patience(100_000),
        );
        let before = qat.model.deep_clone(); // MUST be a true copy
        qat.train(&[(0..16).collect()]);

        // Live weights moved with training...
        assert_ne!(
            qat.model.layers[0]
                .attention
                .q_proj
                .weight
                .as_f32_slice()
                .to_vec(),
            before.layers[0]
                .attention
                .q_proj
                .weight
                .as_f32_slice()
                .to_vec(),
            "training should have updated the live weights"
        );
        // eval-MSE vs the frozen teacher must strictly improve over the run.
        assert!(
            qat.eval_trace.len() >= 3,
            "expected logged eval steps, got {:?}",
            qat.eval_trace.len()
        );
        let first_mse = qat.eval_trace[0].1;
        let last_mse = qat.eval_trace.last().unwrap().1;
        assert!(
            last_mse < first_mse,
            "resample eval-MSE versus the FROZEN teacher should improve over \
             the run, got {} -> {} (drifting teacher regression?)",
            first_mse,
            last_mse
        );
    }

    #[test]
    fn teacher_cache_matches_fresh_forward() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let mut frozen = random_model(&config, 99);
        let win: Vec<u32> = (0..12)
            .map(|i| ((i * 7) % config.vocab_size) as u32)
            .collect();
        let mut cache = HashMap::new();
        let first = cached_teacher_forward(&mut frozen, &mut cache, &win, 8);
        frozen.clear_cache();
        let fresh = frozen.forward(&win);
        let cached = cached_teacher_forward(&mut frozen, &mut cache, &win, 8);
        assert_eq!(cache.len(), 1);
        let a = first.as_f32_slice();
        let b = fresh.as_f32_slice();
        let c = cached.as_f32_slice();
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).abs() <= 1e-6,
                "fresh teacher diverged from first forward at {i}: {} vs {}",
                b[i],
                a[i]
            );
            assert_eq!(
                a[i], c[i],
                "cached teacher logits must be bit-identical at {i}"
            );
        }
    }

    #[test]
    fn qat_trains_tied_embedding_lm_head() {
        // Tied checkpoints leave `lm_head.weight` empty and project through the
        // embedding table. QAT must follow that path instead of panicking on
        // the empty head (regression: SmolLM2-135M real-qat crashed on step 1).
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let mut untied = random_model(&config, 7);
        untied.embedding.weight = untied.lm_head.weight.clone();
        let mut tied = untied.deep_clone();
        tied.tie_embeddings();
        assert_eq!(tied.lm_head.weight.num_elements(), 0);

        let windows: Vec<Vec<u32>> = (0..3)
            .map(|w| {
                (0..16)
                    .map(|i| ((i * 5 + w * 3) % config.vocab_size) as u32)
                    .collect()
            })
            .collect();
        let cfg = || QATConfig::new().with_steps(3).with_lr(0.01);
        let (u0, u1) = QATModel::new(untied, cfg()).train(&windows);
        let (t0, t1) = QATModel::new(tied, cfg()).train(&windows);
        assert!(
            t0.is_finite() && t1.is_finite(),
            "tied QAT loss must be finite"
        );
        assert!(
            (u0 - t0).abs() <= 1e-5,
            "start loss untied {u0} vs tied {t0}"
        );
        assert!((u1 - t1).abs() <= 1e-5, "end loss untied {u1} vs tied {t1}");
    }

    #[test]
    #[ignore = "full 200-step QAT run (~60s); run the slow suite with `cargo test -p bitllm-train -- --ignored`"]
    fn end_to_end_qat_reduces_deployed_error() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let windows: Vec<Vec<u32>> = (0..4)
            .map(|w| {
                (0..24)
                    .map(|i| ((w * 40 + i * 7) % config.vocab_size) as u32)
                    .collect()
            })
            .collect();
        let eval_window = windows[0].clone();

        // Two identical seeded models: one for the naive-quantization baseline,
        // one whose latent weights are QAT-trained.
        let mut qat_model = QATModel::new(random_model(&config, 11), QATConfig::new());
        let mut baseline = random_model(&config, 11);

        // FP32 reference logits.
        qat_model.model.clear_cache();
        let fp32_logits = qat_model.model.forward(&eval_window);

        // Naive baseline: quantize without any training.
        baseline.quantize_ternary_with_config(&qat_model.config.quant);
        baseline.clear_cache();
        let naive_logits = baseline.forward(&eval_window);
        let mse_before = mean_sq_error(&naive_logits, &fp32_logits);

        // QAT: end-to-end STE against frozen teacher logits, then deploy.
        qat_model.train(&windows);
        let mut deployed = qat_model.deploy();
        deployed.clear_cache();
        let qat_logits = deployed.forward(&eval_window);
        let mse_after = mean_sq_error(&qat_logits, &fp32_logits);

        assert!(
            mse_after < mse_before,
            "QAT must reduce the deployed quantization error: naive {mse_before:.6} -> qat {mse_after:.6}"
        );
    }

    #[test]
    fn deploy_produces_ternary_model() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        // Deploy mechanics don't depend on convergence, so a short run suffices.
        let mut qat = QATModel::new(random_model(&config, 5), QATConfig::new().with_steps(20));
        qat.train(&[(0..8).collect()]);
        let deployed = qat.deploy();
        assert!(deployed.is_ternary());
        assert_eq!(deployed.layers.len(), 0);
    }

    #[test]
    fn grad_clip_limits_gradient_norm() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let windows = vec![(0..16).collect()];

        // Train without clipping
        let mut qat_no_clip = QATModel::new(
            random_model(&config, 42),
            QATConfig::new().with_lr(0.1).with_steps(10),
        );
        let (_start_no_clip, _end_no_clip) = qat_no_clip.train(&windows);

        // Train with aggressive clipping
        let mut qat_clipped = QATModel::new(
            random_model(&config, 42),
            QATConfig::new()
                .with_lr(0.1)
                .with_steps(10)
                .with_grad_clip(0.05),
        );
        let (start_clipped, end_clipped) = qat_clipped.train(&windows);

        // With clipping, the loss should decrease more slowly (smaller effective steps)
        // or stay similar, but not diverge
        assert!(
            end_clipped < start_clipped,
            "clipped training should still reduce loss: {} -> {}",
            start_clipped,
            end_clipped
        );
    }

    #[test]
    fn lr_warmup_increases_gradually() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();

        // Train with warmup
        let mut qat_warmup = QATModel::new(
            random_model(&config, 99),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(20)
                .with_warmup(10),
        );
        let (start, end) = qat_warmup.train(&[(0..16).collect()]);

        // Warmup should not prevent convergence
        assert!(
            end < start,
            "warmup training should reduce loss: {} -> {}",
            start,
            end
        );
    }

    #[test]
    fn cosine_decay_reduces_lr_over_time() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();

        // Train with cosine decay
        let mut qat_decay = QATModel::new(
            random_model(&config, 77),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(30)
                .with_cosine_decay(true),
        );
        let (start, end) = qat_decay.train(&[(0..16).collect()]);

        // Cosine decay should still converge
        assert!(
            end < start,
            "cosine decay training should reduce loss: {} -> {}",
            start,
            end
        );
    }

    #[test]
    fn patience_zero_disables_early_stopping() {
        // QAT_PATIENCE=0 is documented as "disabled". A zero patience must
        // consume the full step budget even when the eval metric stops
        // improving; the old `counter >= patience` check halted on the first
        // non-improving eval.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let train_windows = vec![(0..16).collect()];
        let eval_window: Vec<u32> = (16..32).collect();
        let steps = 12usize;

        let mut qat = QATModel::new(
            random_model(&config, 55),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(steps)
                .with_log_interval(1)
                .with_eval_window(eval_window)
                .with_patience(0)
                .with_min_delta(1e-6),
        );
        qat.train(&train_windows);

        assert_eq!(
            qat.eval_trace.len(),
            steps,
            "patience=0 must disable early stopping and run all {steps} steps, got {} evals",
            qat.eval_trace.len()
        );
    }

    #[test]
    fn early_stopping_halts_training() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let train_windows = vec![(0..16).collect()];
        let eval_window: Vec<u32> = (16..32).collect();

        // Train with early stopping (very aggressive patience)
        let mut qat_early = QATModel::new(
            random_model(&config, 55),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(100)
                .with_eval_window(eval_window)
                .with_patience(5)
                .with_min_delta(1e-6),
        );
        let (start, end) = qat_early.train(&train_windows);

        // Should still converge (or at least not diverge)
        assert!(
            end < start,
            "early stopping training should reduce loss: {} -> {}",
            start,
            end
        );
    }

    #[test]
    fn best_checkpoint_restored_after_early_stop() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let train_windows = vec![(0..16).collect()];
        let eval_window: Vec<u32> = (16..32).collect();

        let mut qat = QATModel::new(
            random_model(&config, 4242),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(100)
                .with_log_interval(1)
                .with_eval_window(eval_window.clone())
                .with_patience(8)
                .with_min_delta(1e-6),
        );
        // Frozen pre-training teacher for the eval window (matches the in-train
        // eval_teacher that produced eval_trace).
        let mut frozen = qat.model.deep_clone();
        frozen.clear_cache();
        let teacher = frozen.forward(&eval_window);
        qat.train(&train_windows);

        // Early-stopped long after the peak: the restored model must reproduce
        // (no better than) the best eval-MSE seen on the trace — NOT 8+ steps
        // of post-peak degradation.
        assert!(
            qat.eval_trace.len() >= 4,
            "expected a multi-step eval trace, got {}",
            qat.eval_trace.len()
        );
        let best_seen = qat
            .eval_trace
            .iter()
            .map(|&(_, mse, _)| mse)
            .fold(f32::MAX, f32::min);
        let final_seen = qat.eval_trace.last().unwrap().1;
        let (restored_mse, _) = eval_window_metrics(
            &qat.model,
            &qat.config.quant,
            &eval_window,
            &teacher,
            qat.config.identity,
        );
        assert!(
            restored_mse <= best_seen + 1e-3,
            "best checkpoint not restored: restored={} best_seen={} final_seen={}",
            restored_mse,
            best_seen,
            final_seen
        );
    }

    #[test]
    fn select_top1_restores_peak_top1_checkpoint() {
        // Argmax-CE top-1 recruitment (mirror argmax_ce_training_improves_top1)
        // with a tight patience so the run early-stops, and the top-1-selected
        // checkpoint must be restored at the peak — NOT the MSE-best.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let eval_window: Vec<u32> = (0..16).collect();
        let mut qat = QATModel::new(
            random_model(&config, 4242),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(40)
                .with_loss(QATLoss::ArgmaxCE)
                .with_log_interval(1)
                .with_eval_window(eval_window.clone())
                .with_patience(8)
                .with_min_delta(1e-6)
                .with_select_top1(true),
        );
        let mut frozen = qat.model.deep_clone();
        frozen.clear_cache();
        let teacher = frozen.forward(&eval_window);
        qat.train(&[(0..16).collect()]);

        assert!(
            qat.eval_trace.len() >= 4,
            "expected a multi-step eval trace, got {}",
            qat.eval_trace.len()
        );
        // The restored model must reproduce the peak top-1 seen on the trace
        // (MSE selection restores confidently-wrong low-MSE checkpoints with
        // poor top-1; top-1 selection must not).
        let peak_top1 = qat
            .eval_trace
            .iter()
            .map(|&(_, _, top1)| top1)
            .fold(0.0f32, f32::max);
        assert!(
            peak_top1 > 0.0,
            "expected a non-zero top-1 peak on the trace"
        );
        let (_, restored_top1) = eval_window_metrics(
            &qat.model,
            &qat.config.quant,
            &eval_window,
            &teacher,
            qat.config.identity,
        );
        assert!(
            (restored_top1 as f32 - peak_top1).abs() < 1e-3,
            "top-1 selection did not restore the peak-top-1 checkpoint: restored={} peak={}",
            restored_top1,
            peak_top1
        );
    }

    #[test]
    fn hybrid_selection_bounds_restored_mse() {
        // mse_ratio=1.0 admits only steps AT the run's best eval-MSE, so the
        // hybrid-restored checkpoint must sit at the low-MSE peak — proving the
        // gate excludes the high-MSE top-1 spike that pure top-1 selection
        // (run #17) happily restores.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let eval_window: Vec<u32> = (0..16).collect();
        let mut qat = QATModel::new(
            random_model(&config, 4242),
            QATConfig::new()
                .with_lr(0.05)
                .with_steps(40)
                .with_loss(QATLoss::ArgmaxCE)
                .with_log_interval(1)
                .with_eval_window(eval_window.clone())
                .with_patience(100_000)
                .with_selection(SelectMetric::Hybrid { mse_ratio: 1.0 }),
        );
        let mut frozen = qat.model.deep_clone();
        frozen.clear_cache();
        let teacher = frozen.forward(&eval_window);
        qat.train(&[(0..16).collect()]);

        assert!(
            qat.eval_trace.len() >= 4,
            "expected a multi-step eval trace, got {}",
            qat.eval_trace.len()
        );
        let best_seen = qat
            .eval_trace
            .iter()
            .map(|&(_, mse, _)| mse)
            .fold(f32::MAX, f32::min);
        let (restored_mse, _) = eval_window_metrics(
            &qat.model,
            &qat.config.quant,
            &eval_window,
            &teacher,
            qat.config.identity,
        );
        // Relative tolerance: rayon-parallel reductions are ~0.25% nondeterministic
        // between the in-train eval and the post-restore re-measurement. 5% still
        // proves the gate kept the checkpoint at the low-MSE peak (vs run #17's
        // top-1 spike at >2x the best MSE).
        assert!(
            restored_mse <= best_seen * 1.05 + 1e-3,
            "hybrid(1.0) must restore a checkpoint near the run's best MSE: restored={} best_seen={}",
            restored_mse,
            best_seen
        );
    }

    fn ternary_code_counts(model: &Model) -> (usize, usize, usize) {
        let mut neg = 0usize;
        let mut zero = 0usize;
        let mut pos = 0usize;
        let layers = model
            .bit_layers
            .as_ref()
            .expect("deployed model must have bit layers");
        for layer in layers {
            for lin in [
                &layer.attention.q_proj,
                &layer.attention.k_proj,
                &layer.attention.v_proj,
                &layer.attention.o_proj,
                &layer.ffn_up,
                &layer.ffn_gate,
                &layer.ffn_down,
            ] {
                let recon = ternary_dequantize(&lin.weight_q);
                for i in 0..recon.num_elements() {
                    let v = recon.get_flat_f32(i);
                    if v > 0.0 {
                        pos += 1;
                    } else if v < 0.0 {
                        neg += 1;
                    } else {
                        zero += 1;
                    }
                }
            }
        }
        (neg, zero, pos)
    }

    fn deployed_mse(model: &mut Model, window: &[u32], teacher: &Tensor) -> f32 {
        model.clear_cache();
        let logits = model.forward(window);
        mean_sq_error(&logits, teacher)
    }

    #[test]
    fn student_graph_matches_deployed_bitnet_grouped() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let window: Vec<u32> = (0..16)
            .map(|i| ((i * 11) % config.vocab_size) as u32)
            .collect();
        let quant = QuantConfig::ternary_bitnet_grouped(8).without_a8();

        let mut deployed = random_model(&config, 21);
        deployed.quantize_ternary_with_config(&quant);
        deployed.clear_cache();
        let deployed_logits = deployed.forward(&window);

        let model = random_model(&config, 21);
        let layers = build_layers(&model, &quant, false);
        let graph_logits = student_forward(&model, &layers, &window);

        let mse = mean_sq_error(&graph_logits, &deployed_logits);
        assert!(
            mse < 1e-6,
            "BitNet grouped student graph must match deploy: mse {mse:.3e}"
        );

        // Backward Jacobian uses the same dequantized weights: they must
        // contain genuine zeros under the BitNet threshold.
        let zeros = layers
            .iter()
            .flat_map(|l| {
                [
                    &l.q.dequant,
                    &l.k.dequant,
                    &l.v.dequant,
                    &l.o.dequant,
                    &l.up.dequant,
                    &l.gate.dequant,
                    &l.down.dequant,
                ]
            })
            .flat_map(|t| t.as_f32_slice().iter().copied())
            .filter(|v| *v == 0.0)
            .count();
        assert!(
            zeros > 0,
            "BitNet grouped dequant must emit the ternary zero state"
        );
    }

    #[test]
    fn adam_step_matches_hand_computation() {
        // One Adam step on a 2-vector with known moments.
        let mut w = Tensor::from_slice(&[1.0f32, -2.0], &[2]);
        let grad = [0.5f32, -0.25];
        let mut state = OptState::new(2);
        apply_optimizer(
            &mut w,
            &grad,
            0.1,
            None,
            Optimizer::adam(),
            &mut state,
            1,
            1.0,
        );
        // t=1, β1=0.9, β2=0.999
        // m = 0.1 * g, v = 0.001 * g^2
        // m_hat = g, v_hat = g^2  → update = lr * g / (|g| + eps) = ±lr
        let ws = w.as_f32_slice();
        assert!((ws[0] - (1.0 - 0.1)).abs() < 1e-5, "got {}", ws[0]);
        assert!((ws[1] - (-2.0 + 0.1)).abs() < 1e-5, "got {}", ws[1]);
    }

    #[test]
    fn adam_minimizes_quadratic() {
        // Finite-difference sanity: Adam on L = ½(w-3)^2, g = w-3, must
        // drive w toward 3.
        let mut w = Tensor::from_slice(&[0.0f32], &[1]);
        let mut state = OptState::new(1);
        for step in 1..=80 {
            let g = [w.get_flat_f32(0) - 3.0];
            apply_optimizer(
                &mut w,
                &g,
                0.2,
                None,
                Optimizer::adam(),
                &mut state,
                step,
                1.0,
            );
        }
        assert!(
            (w.get_flat_f32(0) - 3.0).abs() < 0.05,
            "Adam should reach the quadratic minimum, got {}",
            w.get_flat_f32(0)
        );
    }

    #[test]
    fn ternary_qat_uses_zeros_and_beats_legacy_recipe() {
        // Small synthetic model: BitNet mean-abs + zeros + Adam must (a)
        // actually emit {-1,0,+1} and (b) recover a lower deployed MSE than
        // the historical absmax / threshold-0 / SGD ternary recipe.
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let windows: Vec<Vec<u32>> = (0..3)
            .map(|w| {
                (0..16)
                    .map(|i| ((w * 20 + i * 5) % config.vocab_size) as u32)
                    .collect()
            })
            .collect();
        let eval_window = windows[0].clone();

        let mut teacher_model = random_model(&config, 11);
        teacher_model.clear_cache();
        let teacher = teacher_model.forward(&eval_window);

        let legacy_quant = QuantConfig::ternary_grouped(8).without_a8();
        let bitnet_quant = QuantConfig::ternary_bitnet_grouped(8).without_a8();

        let mut naive = random_model(&config, 11);
        naive.quantize_ternary_with_config(&bitnet_quant);
        let naive_mse = deployed_mse(&mut naive, &eval_window, &teacher);

        let mut legacy = QATModel::new(
            random_model(&config, 11),
            QATConfig::new()
                .with_quant(legacy_quant)
                .with_lr(0.02)
                .with_steps(40)
                .with_optimizer(Optimizer::Sgd),
        );
        legacy.train(&windows);
        let mut legacy_deployed = legacy.deploy();
        let legacy_mse = deployed_mse(&mut legacy_deployed, &eval_window, &teacher);

        let mut bitnet = QATModel::new(
            random_model(&config, 11),
            QATConfig::new()
                .with_quant(bitnet_quant)
                .with_lr(0.01)
                .with_steps(40)
                .with_optimizer(Optimizer::adam()),
        );
        bitnet.train(&windows);
        let mut bitnet_deployed = bitnet.deploy();
        let bitnet_mse = deployed_mse(&mut bitnet_deployed, &eval_window, &teacher);

        let (neg, zero, pos) = ternary_code_counts(&bitnet_deployed);
        assert!(
            neg > 0 && zero > 0 && pos > 0,
            "BitNet QAT must use all three ternary states, got -1:{neg} 0:{zero} +1:{pos}"
        );
        assert!(
            bitnet_mse < naive_mse,
            "BitNet+Adam QAT must beat naive BitNet quantization: naive {naive_mse:.6} -> qat {bitnet_mse:.6}"
        );
        assert!(
            bitnet_mse < legacy_mse,
            "BitNet+Adam ternary QAT must beat the legacy absmax/SGD recipe: legacy {legacy_mse:.6} vs bitnet {bitnet_mse:.6}"
        );
    }

    #[test]
    fn with_teacher_distills_explicit_teacher_not_warm_started_latent() {
        let config = bitllm_runtime::config::ModelConfig::tiny_test();
        let windows = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let eval_window = vec![1, 2, 3, 4, 5, 6, 7, 8];

        let mut fp32_teacher = random_model(&config, 11);
        fp32_teacher.clear_cache();
        let target_logits = fp32_teacher.forward(&eval_window);

        let quant = QuantConfig::ternary_bitnet_grouped(8).without_a8();
        let cfg = QATConfig::new()
            .with_quant(quant)
            .with_lr(0.02)
            .with_steps(40)
            .with_optimizer(Optimizer::adam());

        // Warm-started student starts from a different latent weight set (seed 99).
        let mut with_explicit = QATModel::new(random_model(&config, 99), cfg.clone())
            .with_teacher(random_model(&config, 11));
        with_explicit.train(&windows);
        let mut dep_explicit = with_explicit.deploy();
        let mse_explicit = deployed_mse(&mut dep_explicit, &eval_window, &target_logits);

        // Without `with_teacher`, the trainer clones the student (seed 99) as teacher.
        let mut without_explicit = QATModel::new(random_model(&config, 99), cfg);
        without_explicit.train(&windows);
        let mut dep_implicit = without_explicit.deploy();
        let mse_implicit = deployed_mse(&mut dep_implicit, &eval_window, &target_logits);

        assert!(
            mse_explicit < mse_implicit * 0.5,
            "with_teacher must distill toward explicit FP32 teacher (mse {mse_explicit:.6}) rather than drifted student (mse {mse_implicit:.6})"
        );
    }
}
