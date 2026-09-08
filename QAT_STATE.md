# QAT State (updated 2026-09-07 ~19:55 MDT)

Resume context for the SmolLM2-135M Q4 quantization-recovery project.

## RUN #18 (active) — HYBRID CHECKPOINT SELECTION
- Same deterministic trajectory as #16/#17 (ce_mix=1.0, seed fixed), but
  selection = [`SelectMetric::Hybrid { mse_ratio: 1.25 }`]: max eval top-1
  among checkpoints whose eval-MSE ≤ 1.25 × the run's best eval-MSE.
- Goal: keep #17's top-1 gains (~5%) while restoring #16-class calibration
  (ppl ~91k → hopefully much lower). Code: committed `0a5499f`.
- Env: `QAT_SELECT_HYBRID=1`, `QAT_MSE_RATIO=<n>`. Bin has both. Log
  `/tmp/opencode/qat_hybrid.log`, PID 8492, launch 19:54 MDT. ~6h or early-stop.
- New config enum `SelectMetric { Mse, Top1, Hybrid{mse_ratio} }` replaces the
  `select_top1` bool (builder `with_select_top1(bool)` kept for compat; new
  `with_selection(SelectMetric)`). New test
  `hybrid_selection_bounds_restored_mse` (mse_ratio=1.0 → restored checkpoint
  sits at low-MSE peak). 36 train tests green, clippy clean, committed `0a5499f`.

## RUN #17 RESULT (TOP-1 CHECKPOINT SELECTION — WORKED)
- ce_mix=1.0 + QAT_SELECT_TOP1=1, early-stopped step 350/1500 (13:20→19:19, ~6h).
  Token top-1 trace: 0 → 2.9 (s100) → 2.5 → 2.0 → 2.9 → **3.3** (s300 peak) → 2.9.
- **Deployed top-1 = 5.9%, above naive 3.9%** — first time without collapse (run
  #16's identical trajectory deployed 0.0%). Confirms selection, not the loss,
  was collapsing top-1.
- Cost: eval MSE 97.66 (1.182x), ppl 216,668, gen `"\n\n\n"` spam. Trade-off law holds.

## What happened earlier
- Restart-wipe recovery: ArgmaxCE committed `22251f4`; model + corpus restored.
  Run #16 (MSE ckpt): eval MSE 52.29 (0.633x best), top-1 collapsed 0.0%, ppl 91,703.

## Code state (ALL COMMITTED — clean tree)
- `crates/train/src/qat.rs` — ArgmaxCE + ce_mix blend (`22251f4`); top-1 ckpt
  select (`27c24aa`); `SelectMetric` enum + hybrid (`0a5499f`).
- `benchmarks/src/real_qat.rs`, `scripts/qat_long.sh` — `QAT_LOSS=argmaxce|ce`,
  `QAT_CE_MIX`, `QAT_SELECT_TOP1`, `QAT_SELECT_HYBRID`, `QAT_MSE_RATIO`.
- 36 train tests green, clippy clean (2 pre-existing real_qat.rs warnings).

## Environment
- Repo: `/home/swilliams/bitty`; release binary `./target/release/run_benchmarks`.
- SmolLM2-135M at `/tmp/opencode/models/smollm2/`; corpus
  `/tmp/opencode/corpus/corpus_clean.txt` (~1.85M chars / 460,507 tokens).
- Proven-good config: Q4 (bits=4, gs=64), LR 0.005, A8=1, 8 windows × 32 = 256
  tokens, eval window 512, patience 200, min_delta 1e-4, resample=1, log 50.
  16 CPU cores, no GPU, AVX2. Runs via `nohup ... &`; ~55-58s/step (512-token
  eval every step when QAT_EARLY=1); ~6h per ~350-step run. All runs share the
  fixed seed → identical training traces across selection strategies (controlled).

## Run history (real model, 512-token eval / LONG_PROMPT deploy metric)
| Run | Loss | eval MSEx (vs naive 82.63) | top-1% | ppl | Notes |
|-----|------|------|--------|-----|-------|
| #11 | KL, frozen tchr, no ckpt | 1.41x (116.7) | 3.9% | 15,975 | post-peak tail deployed |
| #12 | KL, frozen tchr + ckpt | 0.87x (71.9) | 3.9% | **9,328** | best ppl/calibration; top-1 pinned |
| #13 | Margin hinge | 0.788x (65.1) | 0.0% | 2.1e11 | logit blowup; degenerate "((" |
| #14 | ArgmaxCE (pure) | 1.09x (89.8) | **7.8%** | 31,505 | first top-1 break (peak 10.4%) |
| #15 | KL + 2·ArgmaxCE | 0.653x (54.0) | 0.0% | 136,185 | best MSE; top-1 collapsed |
| #16 | KL + 1·ArgmaxCE | **0.633x (52.3)** | 0.0% | 91,703 | best MSE ever; top-1 collapsed at deploy |
| #17 | KL + 1·ArgmaxCE + top-1 ckpt | 1.182x (97.7) | **5.9%** | 216,668 | top-1 beat naive; MSE/ppl worse than #16 |
| #18 | KL + 1·ArgmaxCE + hybrid(1.25) | (running) | (running) | (running) | aiming for #17 top-1 + #16 ppl |

Surviving logs: `/tmp/opencode/qat_ceblend_cool.log` (#16), `/tmp/opencode/qat_tops1.log` (#17),
`/tmp/opencode/qat_hybrid.log` (#18).

## Key findings / laws
1. **naive Q4 baseline**: eval MSE 82.63, top-1 3.9%, ppl 30,165,323. FP32: top-1 100%, ppl 116.04.
2. **MSE/KL never move top-1**. ArgmaxCE (or blend) is the only lever; pure CE best top-1 #14 7.8%.
3. Margin hinge: unnormalized ±1 grad → blowup → collapse.
4. **Every dimension is a dial**: #12 ppl / #13&16 MSE / #14&17 top-1 all trade each other off.
5. **Top-1 checkpoint selection fixes the "confidently-wrong restore"** (#17 deployed 5.9% vs
   #16's 0.0% on an identical trajectory). Its cost is worse calibration (1.18x, ppl 216k).
6. Selection strategies are evaluated on a fully deterministic trajectory — differences between
   runs #16/#17/#18 are PURELY which checkpoint got restored/deployed.
7. Train-time eval window (corpus head) != deploy metric (LONG_PROMPT).

## Next moves (after #18 lands)
- If hybrid gets top-1 ~≥4% AND ppl/MSE beat #17 clearly: dial mse_ratio (1.1/1.5) to map the
  frontier; consider ce_mix scan; then attack coherent generation (ppl→) with pure-KL fine-tune
  seeded from the hybrid checkpoint.
- QAT_STATE.md is a scratch doc, not necessarily committed.

## Active process
- run #18, log `/tmp/opencode/qat_hybrid.log`, PID 8492. First `[qat] step` line ~45-50 min in.