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
STEPS="${QAT_STEPS:-3000}"
WINDOWS="${QAT_WINDOWS:-16}"
WIN_LEN="${QAT_WIN:-64}"
LR="${QAT_LR:-0.02}"
GS="${QAT_GS:-64}"
LOSS="${QAT_LOSS:-kl}"
EVAL_LEN="${QAT_EVAL_LEN:-512}"

# Stability knobs for long runs.
GRAD_CLIP="${QAT_GRAD_CLIP:-1.0}"
PATIENCE="${QAT_PATIENCE:-200}"
MIN_DELTA="${QAT_MIN_DELTA:-1e-4}"
EARLY="${QAT_EARLY:-1}"

if [[ ! -f "$CORPUS_FILE" ]]; then
    echo "error: corpus not found at $CORPUS_FILE (set QAT_CORPUS)" >&2
    exit 1
fi

echo "=== Building release benchmarks binary ==="
cargo build --release -p bitllm-benchmarks --bin run_benchmarks

echo "=== Real-model KL-QAT long run ==="
echo "  corpus : $CORPUS_FILE"
echo "  budget : steps=$STEPS windows=$WINDOWS win=$WIN_LEN lr=$LR gs=$GS loss=$LOSS"
echo "  stab   : grad_clip=$GRAD_CLIP early_stop=$EARLY patience=$PATIENCE min_delta=$MIN_DELTA"
echo "  start  : $(date)"

QAT_CORPUS="$CORPUS_FILE" \
QAT_STEPS="$STEPS" \
QAT_WINDOWS="$WINDOWS" \
QAT_WIN="$WIN_LEN" \
QAT_LR="$LR" \
QAT_GS="$GS" \
QAT_LOSS="$LOSS" \
QAT_EVAL_LEN="$EVAL_LEN" \
QAT_GRAD_CLIP="$GRAD_CLIP" \
QAT_PATIENCE="$PATIENCE" \
QAT_MIN_DELTA="$MIN_DELTA" \
QAT_EARLY="$EARLY" \
./target/release/run_benchmarks real-qat

echo "  done   : $(date)"
