#!/usr/bin/env bash
#
# Long-horizon real-model KL-QAT training on SmolLM2-135M.
#
# Distills the deployed weight-only-ternary graph against the frozen FP32
# teacher using the soft-target KL loss (the perplexity-relevant objective),
# on a real plain-text corpus. Designed to be LEFT RUNNING for hours to push
# the quantized model toward coherent generation — this is not an interactive
# benchmark.
#
# Every knob is overridable via environment variables; the defaults below are
# a reasonable long-run starting point (grad clip + scheduled eval for
# stability, early stopping so an oversubscribed run halts once converged).
#
# Usage:
#   ./scripts/qat_long.sh                       # uses defaults
#   QAT_STEPS=4000 QAT_WINDOWS=32 ./scripts/qat_long.sh
#
# The harness writes metrics + a greedy generation sample to stdout. Pipe to a
# log file and background it (nohup / a terminal multiplexer) for a long run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Default corpus: clean public-domain prose (see docs/qat-corpus.md). Override
# with QAT_CORPUS to use your own plain-text file.
CORPUS_FILE="${QAT_CORPUS:-/tmp/opencode/corpus/corpus_clean.txt}"

# Training budget / hyperparameters (env-overridable).
STEPS="${QAT_STEPS:-1200}"
WINDOWS="${QAT_WINDOWS:-8}"
WIN_LEN="${QAT_WIN:-32}"
LR="${QAT_LR:-0.02}"
GS="${QAT_GS:-64}"
# Weight precision in bits: 2 = ternary (default), 4 = Q4 (4-bit grouped).
# Q4 gives 8x compression and ~5x lower naive ppl than ternary at the same
# group size, trading compression for fidelity.
BITS="${QAT_BITS:-2}"
LOSS="${QAT_LOSS:-kl}"
EVAL_LEN="${QAT_EVAL_LEN:-512}"

# Joint ternary + INT8 activation training: enables A8 in the QAT forward
# pass so the student learns to compensate for activation quantization error.
A8="${QAT_A8:-1}"

# Full-precision diagnostic: QAT_IDENTITY=1 trains the student with NO
# quantization (identity linear), isolating pipeline health from bit-width.
# If full-precision QAT recovers language but ternary does not, the ternary
# bit-width is the ceiling (not the training procedure).
IDENTITY="${QAT_IDENTITY:-0}"

# Grad clip: DISABLED by default. The success runs used no clip; with large
# batches (summed gradient norm ~ several thousand), a global clip of 1.0
# shrinks every update to ~zero and starves training. Set QAT_GRAD_CLIP to a
# HIGH value (e.g. 100) only if you see divergence.
GRAD_CLIP="${QAT_GRAD_CLIP:-}"

# Early stopping on the deploy-prompt eval (patience = steps with no
# improvement). QAT_PATIENCE=0 disables early stopping and runs the full
# step budget; the best checkpoint is still restored.
PATIENCE="${QAT_PATIENCE:-200}"
MIN_DELTA="${QAT_MIN_DELTA:-1e-4}"
EARLY="${QAT_EARLY:-1}"

# LR schedule: warmup steps (linear 0 -> lr) + optional cosine decay to 0.
# A warmup + cosine anneal can push training past the constant-LR plateau.
WARMUP="${QAT_WARMUP:-0}"
COSINE="${QAT_COSINE:-0}"

# Top-k distillation: restrict the loss/gradient to the teacher's top-K tokens
# per position, masking the low-ranked long tail. 0 = full vocab (default).
TOP_K="${QAT_TOP_K:-0}"

# Hinge margin for the argmax-margin loss (QAT_LOSS=margin): required logit gap
# for the teacher's top-1 token to outrank every competitor before loss is zero.
MARGIN="${QAT_MARGIN:-1.0}"

# Blend weight for argmax-CE into KL (QAT_LOSS=kl + QAT_CE_MIX>0): KL + mix*CE.
CE_MIX="${QAT_CE_MIX:-0.0}"

# Best-checkpoint selection: QAT_SELECT_TOP1=1 maximizes eval top-1;
# QAT_SELECT_HYBRID=1 selects max top-1 among checkpoints within QAT_MSE_RATIO
# x the run's best eval-MSE (defaults to pure eval-MSE selection).
SELECT_TOP1="${QAT_SELECT_TOP1:-0}"
SELECT_HYBRID="${QAT_SELECT_HYBRID:-0}"
MSE_RATIO="${QAT_MSE_RATIO:-1.25}"

# Resample a fresh batch of windows from the corpus every step instead of
# reusing one fixed small set (the fix for under-training on ~256 tokens).
RESAMPLE="${QAT_RESAMPLE:-0}"

# Log a progress line every N steps (step, train-MSE, eval-MSE, eval top-1).
LOG_INTERVAL="${QAT_LOG_INTERVAL:-0}"

if [[ ! -f "$CORPUS_FILE" ]]; then
    echo "error: corpus not found at $CORPUS_FILE (set QAT_CORPUS)" >&2
    exit 1
fi

echo "=== Building release benchmarks binary ==="
cargo build --release -p bitllm-benchmarks --bin run_benchmarks

echo "=== Real-model KL-QAT long run ==="
echo "  corpus : $CORPUS_FILE"
echo "  budget : steps=$STEPS windows=$WINDOWS win=$WIN_LEN lr=$LR gs=$GS loss=$LOSS a8=$A8 identity=$IDENTITY bits=$BITS top_k=$TOP_K resample=$RESAMPLE margin=$MARGIN ce_mix=$CE_MIX select_top1=$SELECT_TOP1 select_hybrid=$SELECT_HYBRID mse_ratio=$MSE_RATIO"
echo "  stab   : grad_clip=$GRAD_CLIP early_stop=$EARLY patience=$PATIENCE min_delta=$MIN_DELTA warmup=$WARMUP cosine=$COSINE log=$LOG_INTERVAL"
echo "  start  : $(date)"

QAT_CORPUS="$CORPUS_FILE" \
QAT_STEPS="$STEPS" \
QAT_WINDOWS="$WINDOWS" \
QAT_WIN="$WIN_LEN" \
QAT_LR="$LR" \
QAT_GS="$GS" \
QAT_BITS="$BITS" \
QAT_LOSS="$LOSS" \
QAT_EVAL_LEN="$EVAL_LEN" \
QAT_A8="$A8" \
QAT_IDENTITY="$IDENTITY" \
QAT_GRAD_CLIP="$GRAD_CLIP" \
QAT_PATIENCE="$PATIENCE" \
QAT_MIN_DELTA="$MIN_DELTA" \
QAT_EARLY="$EARLY" \
QAT_WARMUP="$WARMUP" \
QAT_COSINE="$COSINE" \
QAT_TOP_K="$TOP_K" \
QAT_RESAMPLE="$RESAMPLE" \
QAT_LOG_INTERVAL="$LOG_INTERVAL" \
QAT_MARGIN="$MARGIN" \
QAT_CE_MIX="$CE_MIX" \
QAT_SELECT_TOP1="$SELECT_TOP1" \
QAT_SELECT_HYBRID="$SELECT_HYBRID" \
QAT_MSE_RATIO="$MSE_RATIO" \
./target/release/run_benchmarks real-qat

echo "  done   : $(date)"
