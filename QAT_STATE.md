# QAT State (updated 2026-11-16 ~02:10 CST)

Resume context for the SmolLM2-135M Q4 quantization-recovery project.

## HARNESS FIXES (checkpoint selection + patience)
- `QAT_PATIENCE=0` now disables early stopping. The trainer previously treated
  `patience == 0` as "stop on the first non-improving eval" because it checked
  `counter >= patience`. A zero patience now runs the full step budget and
  still restores the best eval checkpoint.
- Checkpoint selection / early stopping now scores the same `LONG_PROMPT`
  tokens used for the deploy MSE and top-1 report. The previous default
  (`QAT_EARLY_EVAL_LEN` = min(held-out, 512) corpus prefix) is what produced
  the documented mismatch: e.g. run #28 early-eval top-1 72.1% deployed as
  60.8% on `LONG_PROMPT`. Set `QAT_EARLY_EVAL_LEN` to opt back into a cheap
  corpus-prefix window.

## CRITICAL FIX (2026-11-06): Q4 QUANTIZER WAS BROKEN — prior conclusions invalid
- `quantize_q4_grouped` normalized by the group absmax (`inv_scale = 1/max_val`)
  then rounded to int4, so every value landed in [-1, 1] and only {-1, 0, +1}
  were ever used. The "4-bit" path was effectively 3-level. Fixed: per-group
  step is now `absmax / 7`, so absmax maps to the ±7 int4 level.
- Scales were also a single absmax per column block **shared across all output
  rows** (the ternary design). Q4 now uses **per-output-row, per-group** scales,
  indexed `row * num_groups + g` (legacy single-scale tensors still dequantize
  via a fallback in `q4_scale`). Updated packing, dequant, `fused_q4_matmul`,
  and `fused_q4_int8_matmul`.
- Tests: new `test_q4_uses_full_int4_range` (would fail on the old 3-level
  behavior) + updated 2D per-row-scale test. 43 quantization tests green.
  Uncommitted in the working tree.
- New naive Q4 baselines (eval 512, FP32 ppl 61.66), with fixed quantizer:
  | config | top-1 | ppl | eff. compression |
  |---|---|---|---|
  | gs=64 A8=1 | 64.7% | 123.2 | ~7.1x |
  | gs=64 A8=0 | 68.6% | 108.7 | ~7.1x |
  | gs=8 A8=0 | 78.4% | 104.5 | ~4.0x (scale overhead) |
  Generation at gs=64 is now **coherent** ("...very interesting animal. It is a
  small fox..."), not `"\n\n\n"` spam.
- Consequence: runs #18–#22 were recovering from a crippled quantizer, so the
  "quantization is walled / coherence unsolved" conclusions do NOT apply to the
  fixed Q4 path. Q4 is now in the normal category (naive ~1.7–1.8x FP32 ppl).

## TERNARY PER-ROW SCALE FIX (2026-11-12) — UNCOMMITTED
- Applied the same class of fix as the Q4 quantizer to ternary: grouped 2-D
  tensors now store one scale per **(output row, group)**, indexed
  `row * num_groups + g`, instead of one scale per group shared across rows.
  Legacy single-scale / shared-group tensors still dequantize via
  `ternary_group_scale`; `group_size == 0` keeps the global-scale behavior.
- Updated packing, dequant, `apply_outlier_correction`, and all grouped ternary
  kernels (f32 + A8, aligned + fallback). Per-row scales are applied at each
  group boundary, so the inner loop is unchanged.
- Tests: 45 quantization + 36 train green. New
  `test_grouped_scales_are_per_output_row`; grouped matmul reference tests now
  exercise per-row scales. Release binary rebuilt.
- Naive ternary sanity at gs=64/A8=0 (steps=0, held-out 4096, ctx=256,
  FP32 ppl 18.00), old shared-scale code vs per-row:
  | ternary gs64 A8=0 | eval MSE | top-1 | ppl |
  |---|---|---|---|
  | shared scales (old) | 84.39 | 0.0% | 290,213,837 |
  | per-row scales (new) | 115.16 | 2.0% | 117,161,553 |
  Weight-level error is strictly lower per row (scale = row absmax ≤ shared
  absmax; every weight is closer to ±scale); model-level naive metrics are
  dominated by untrained-ternary collapse and logit MSE shifts. Both are
  unusable without QAT, which is the next step.
- Logs: `/tmp/opencode/qat_ternary_old_naive.log` (old),
  `/tmp/opencode/qat_ternary_perrow_naive.log` (new).

## RUN #31 (TERNARY gs16 + 1% FP32 OUTLIERS) — FIRST ATTEMPT INVALID, RERUNNING
- First attempt aborted at step 150 (eval MSE 112 vs #29's 67 at step 150).
  Root cause found while adding nonzero-outlier coverage: the three f32 ternary
  kernels called `apply_outlier_correction(..., m=1, ...)` after the full
  matmul, so only output row 0 received outlier corrections during training
  (`m=32`). Q4 and int8-activation paths already passed the true row count.
- Fixed single-scale, per-neuron, and grouped-aligned ternary paths to pass `m`;
  added `test_grouped_ternary_with_outliers_matches_reference` covering f32 and
  A8 with 1% fat-tailed outliers. Quantization tests: 45 green.
- Rerunning the same config with the fixed binary: log
  `/tmp/opencode/qat_ternary_gs16_a8_0_out01_fixed.log`, latent
  `/tmp/opencode/ckpt/qat_ternary_gs16_a8_0_out01_fixed.bin`.

## RUN #30 ABORTED (TERNARY gs16/A8=0, lr 0.001, FULL 1500)
- Goal: separate "patience 200 cut #29 short" from "gs16 ternary is at its
  ceiling" by running the full 1500-step budget at a lower LR.
- **Aborted at step 50.** Training costs ~48 s/step (teacher KL forward +
  resampling 8×32 windows dominates), so 1500 steps projects to ~20 h. At step
  50 the run was already behind #29: train-MSE 7.37, eval-MSE 222.35, top-1
  1.8% (vs #29 at step 50: 5.75, 90.24, 6.4%). Lower LR learns too slowly to be
  worth ~20 h; residual log
  `/tmp/opencode/qat_ternary_gs16_a8_0_lr001_full_opt.log`.
- **Harness trap:** `QAT_PATIENCE=0` does *not* disable early stopping despite
  the default's "0 = disabled" intent. With `QAT_EARLY=1`, the trainer checks
  `counter >= patience` (`qat.rs:1655`), so the first non-improving eval stops
  the run (effectively step 1). Use `QAT_PATIENCE=100000` to run to completion.
- **Kernel fix:** the per-row f32 grouped aligned kernel allocated a fresh
  `gacc[n]` per group per row (up to 96 groups × rows × projections × layers ×
  steps). It now allocates one buffer per row and reuses it, accumulating
  directly into the output row. Quantization tests (45) green; release rebuilt.
  Perf after the fix: teacher KL forward now dominates (~58% `Tensor::dot` +
  21% avx2 matmul), student ternary forward ~15%.
- Aborted run log
  `/tmp/opencode/qat_ternary_gs16_a8_0_lr001_full_opt.log`, latent
  `/tmp/opencode/ckpt/qat_ternary_gs16_a8_0_lr001_full.bin`. Expected runtime is
  multiple hours (teacher forward per step).

## RUN #29 RESULT (FIRST TERNARY QAT — PER-ROW gs16/A8=0 — RECOVERED BUT UNUSABLE)
- Full recipe (1500-step budget, KL, 8×32 windows, lr 0.005, hybrid selection,
  patience 200, robust eval 4096/ctx256); **early-stopped at step 350** (best
  eval around steps 150–200, then eval MSE rose). Ran 2026-11-14; finished
  01:29 CST. Log `/tmp/opencode/qat_ternary_gs16_a8_0_hybrid.log`, latent
  `/tmp/opencode/ckpt/qat_ternary_gs16_a8_0_hybrid.bin`.
- Robust eval: FP32 ppl **18.00**, naive **115.73 MSE / 0.0% top-1 / ppl
  67,951,856**, QAT **67.86 MSE / 9.8% top-1 / ppl 4,755.49** (0.586x naive).
  Train-MSE 13.97 → 4.64.
- This is the first non-zero ternary top-1 (9.8% vs naive 0%), but ppl is still
  ~264x FP32 and generation degrades to newline spam:
  `"The quick brown fox.,,\n\n\n\n..."`.
- Verdict: per-row scales + QAT pull ternary off the collapse floor, but gs16
  ternary at this budget/recipe is far from usable. Early stop (patience 200)
  may be premature; next levers are more steps / lower LR, A8=1, outlier
  fraction, or per-neuron readout.

## RUN #23 RESULT (FIXED Q4 — BEST RESULT BY FAR)
- Pure KL, gs=64, W4A8, MSE checkpoint selection, ce_mix=0. Ran 2026-11-06
  23:20 → 2026-11-07 09:16 CST, early-stopped ~step 700/1500 (best eval-MSE
  5.81 at step 500, then patience 200). Log `/tmp/opencode/qat_q4fix_kl.log`.
- **Deployed: eval MSE 9.65 (0.794x naive), top-1 64.7%, ppl 78.86.**
  Compare: naive W4A8 ppl 123.19 / top-1 64.7%; FP32 ppl 61.66 / top-1 100%.
  QAT closed naive→FP32 ppl from 2.0x to **1.28x**.
- Generation is coherent (grammatical, mildly repetitive):
  "The quick brown fox is a fox that is very fast and can run at a speed of
  100 miles an hour..." vs the old `"\n\n\n"` spam.
- Eval-MSE was noisy across steps (5.8–20.6) for a nearly flat train-MSE; the
  best checkpoint happened to land at step 500. Top-1 stayed ~65–72% throughout.

## RUN #24 RESULT (FIXED Q4, ROBUST EVAL — SOBERING)
- Same recipe as #23 but held-out 4096 tokens and final ppl at ctx=256. The
  training corpus therefore starts at 4096 (not 512), so the trajectory differs
  from #23. Ran 2026-11-07 15:43 → 2026-11-08 01:37 CST, early-stopped ~step
  550/1500. Log `/tmp/opencode/qat_q4_gs64_a8_1.log`; checkpoint
  `/tmp/opencode/ckpt/qat_q4_gs64_a8_1.bin` (424 MB, 7 projections/layer).
- **Robust eval: FP32 ppl 18.00, naive 26.08, QAT 23.26** (0.892x naive,
  1.29x FP32). Eval MSE 9.73 (0.80x naive). **top-1 52.9% (down from naive
  64.7%)**; generation repetitive ("very common fox in the country...").
- Verdict: QAT improves calibration/perplexity modestly, but the ctx=16 numbers
  (#23: 0.64x naive) overstated the gain. Robustly it is ~11% ppl improvement
  plus a top-1 regression: MSE-selection trades top-1 for calibration.
- Caveat: eval is logged every 50 steps, so the true best checkpoint can sit
  between logged points (patience may count from an unlogged low-MSE step).

## CHECKPOINT SWEEP RESULT (post-hoc from #24 latent, robust eval)
- Re-deployed the gs=64/A8=1-trained latent at other configs (no retraining).
  Log `/tmp/opencode/qat_q4_sweep.log`. FP32 ppl 18.00 throughout.

  | config | naive ppl | naive top-1 | QAT ppl | QAT top-1 |
  |---|---|---|---|---|
  | gs16 A8=1 | 23.03 | 74.5% | 24.17 | 58.8% |
  | gs16 A8=0 | **22.34** | **74.5%** | 23.58 | 56.9% |
  | gs32 A8=1 | 23.51 | 66.7% | 24.24 | 52.9% |
  | gs32 A8=0 | 22.82 | 68.6% | 23.51 | 51.0% |
  | gs64 A8=1 | 26.08 | 64.7% | 23.26 | 52.9% |
  | gs64 A8=0 | 25.10 | 68.6% | **22.73** | 58.8% |
  | gs128 A8=1 | 28.53 | 66.7% | 26.04 | 60.8% |
  | gs128 A8=0 | 27.48 | 70.6% | 25.30 | 54.9% |
  | ternary gs64 | ~2.8e8 | 0% | ~3.4e8 | 0% |

- Findings:
  1. **A8=0 helps everywhere** (better ppl and top-1 at gs16/32/64/128).
  2. **Finer groups help naive a lot**: gs16 A8=0 naive = ppl 22.34, top-1 74.5%
     (1.24x FP32) — better than the #24 QAT result on both metrics, at lower
     compression (~5x vs ~7.1x).
  3. **QAT trades top-1 for calibration**: at gs64 it improves ppl (26.08→23.26)
     but drops top-1 (64.7→52.9). Same pattern at gs64 A8=0 (25.10→22.73,
     68.6→58.8).
  4. Cross-gs deploy is out-of-distribution (latent trained at gs64/A8=1), so
     "QAT hurts at gs16/32" is not a fair test — but gs64 rows are fair and
     already show the top-1 regression.
  5. Ternary deploy from a Q4 latent is catastrophic (ppl ~1e8, 0% top-1) —
     expected; ternary needs its own QAT.
- Consequence: naive Q4 gs32 A8=0 (~6.4x, ppl 22.82, top-1 68.6%) or gs16 A8=0
  (~5x, ppl 22.34, top-1 74.5%) are strong, and beat #24 QAT on top-1. QAT as
  configured is not clearly worth it yet.

## RUN #25 RESULT (FAIR Q4 RETEST AT gs32/A8=0 — BEST BALANCED RESULT)
- Restarted after the 2026-11-08 power outage (see Active processes); the
  original attempt was lost. Log `/tmp/opencode/qat_q4_gs32_a8_0_hybrid.log`,
  latent ckpt `/tmp/opencode/ckpt/qat_q4_gs32_a8_0_hybrid.bin`. Started
  2026-11-09 01:08 CST, finished ~05:35 CST (~4.5h), early-stopped ~step 300/1500
  (best eval-MSE 5.51 at step 100, patience 200).
- Robust eval (held-out 4096, ctx=256): FP32 ppl **18.00**, naive **22.82 /
  top-1 68.6%**, QAT **21.33 / top-1 72.5%** (eval MSE 6.14, 0.868x naive).
- **Unlike gs64 (#24), QAT improves BOTH ppl (22.82→21.33) and top-1
  (68.6→72.5%).** Finer groups + A8=0 + hybrid(1.25) selection avoids the
  top-1 regression. QAT is 1.185x FP32 ppl (naive 1.268x), ~6.4x compression.
- Generation coherent but repetitive ("It is a fox with a long, bushy tail...").
- Early eval trace (steps 50–250): top-1 73.4 → 73.0 → 72.1 → 72.9 → 70.3;
  eval-MSE min 5.51 at step 100. Final deployed eval-MSE 6.14 on the full slice.

## LATENT CROSS-GS SWEEP RESULT (no training; robust eval)
- Driver `/home/swilliams/qat-env/sweep_q4_latent.sh`, log
  `/tmp/opencode/qat_q4_latent_sweep.log`. 16 configs: each latent trained at
  gs16/32/64/128 (all A8=0) redeployed at gs16/32/64/128 (A8=0), robust eval
  (4096/ctx256). ~5.2 min each, ~78 min total. The native diagonal reproduces
  the full runs exactly, validating latent save/load.
- Grid (QAT ppl / top-1):

  | train ↓ deploy → | gs16 | gs32 | gs64 | gs128 |
  |---|---|---|---|---|
  | gs16 | 20.77 / 74.5% | 21.99 / **76.5%** | 23.84 / 62.7% | 25.78 / 60.8% |
  | gs32 | 21.27 / **76.5%** | 21.33 / 72.5% | 23.25 / 68.6% | 25.77 / 66.7% |
  | gs64 | 22.43 / 70.6% | 22.51 / 66.7% | 22.37 / 74.5% | 24.18 / 68.6% |
  | gs128 | 27.79 / 58.8% | 26.52 / 66.7% | 23.60 / 56.9% | 23.29 / 60.8% |

- Findings:
  1. **Best top-1: gs32→gs16 = 76.5% @ ppl 21.27**; gs16→gs32 also 76.5% but
     worse ppl (21.99). Deploying one step finer than training helps these two
     latents.
  2. Best ppl: gs16→gs16, 20.77 @ 74.5%.
  3. Best compression/calibration: gs64→gs64, 22.37 @ 74.5%, MSE 0.748x naive.
  4. Deploying coarser than trained is OOD and usually hurts (gs16→gs64 62.7%,
     gs16→gs128 60.8%). The finer-deploy boost is not universal: the gs64 latent
     is best at its native gs64 (finer deploy drops it to 70.6/66.7%).
  5. The gs128-trained latent is bad at every deploy gs (top-1 57–67%, ppl
     23.3–27.8): training at gs128 degrades the latent. Do not train at gs128.
- Operating points to keep:
  - top-1: deploy the gs32 latent at gs16 (76.5%, ppl 21.27, ~5.3x).
  - ppl: gs16→gs16 (20.77, 74.5%, ~5.3x).
  - compression: gs64→gs64 (22.37, 74.5%, 7.1x).

## RUN #28 RESULT (FAIR Q4 RETEST AT gs128/A8=0 — DOMINATED; FRONTIER KNEE IS gs64)
- Same winning recipe, gs=128. Log
  `/tmp/opencode/qat_q4_gs128_a8_0_hybrid.log`, latent ckpt
  `/tmp/opencode/ckpt/qat_q4_gs128_a8_0_hybrid.bin`. Started 2026-11-11 16:27
  CST, finished 2026-11-12 02:05 CST (~9.6h), early-stopped ~step 800/1500 (new
  eval-MSE low 9.41 at step 700 reset patience).
- Robust eval (held-out 4096, ctx=256): FP32 ppl **18.00**, naive **27.48 /
  top-1 70.6%** (eval MSE 7.94), QAT **23.29 / top-1 60.8%** (eval MSE 7.93,
  1.000x naive).
- QAT improves ppl (27.48→23.29, 1.294x FP32) but **top-1 collapses 70.6→60.8
  (−9.8 pts)** even though early-eval top-1 peaked at 72.1%. Hybrid selected on
  the early corpus-prefix top-1; it did not transfer to the LONG_PROMPT deploy
  metric.
- Generation: naive is degenerate ("is a dog is a dog...") while QAT is coherent
  — but that is cold comfort given the top-1 loss.
- **Verdict: gs128 is dominated by gs64** (22.37 / 74.5% at 7.1x vs 23.29 /
  60.8% at 7.5x). Only ~5% more compression for ~10 pts top-1 and worse ppl.
- **Final Q4 frontier (A8=0, hybrid):** gs16 5x / 20.77 / 74.5%; gs32 6.4x /
  21.33 / 72.5%; **gs64 7.1x / 22.37 / 74.5% (knee)**; gs128 7.5x / 23.29 /
  60.8%.

## RUN #27 RESULT (FAIR Q4 RETEST AT gs64/A8=0 — BEST COMPRESSION/QUALITY POINT)
- Same winning recipe, gs=64. Log `/tmp/opencode/qat_q4_gs64_a8_0_hybrid.log`,
  latent ckpt `/tmp/opencode/ckpt/qat_q4_gs64_a8_0_hybrid.bin`. Started
  2026-11-10 21:54 CST, finished 2026-11-11 02:46 CST (~4.9h), early-stopped
  ~step 350/1500 (best early eval-MSE 9.13 at step 100; hybrid selected it).
- Robust eval (held-out 4096, ctx=256): FP32 ppl **18.00**, naive **25.10 /
  top-1 68.6%** (eval MSE 12.02), QAT **22.37 / top-1 74.5%** (eval MSE 8.99,
  0.748x naive).
- **Best compression/quality point so far:** 1.243x FP32 ppl at ~7.1x. QAT adds
  +5.9 pts top-1 over naive and ties #26's best 74.5%, while gs32 (#25) managed
  only 72.5% at 6.4x. This beat the pre-run estimate (ppl ~23, top-1 ~70%).
- Early eval trace: s50 68.9%/12.19; s100 **68.8%/9.13 (selected)**; s150
  70.1%/9.48; s200 68.4%/14.50; s250 70.5%/13.70; s300 70.5%/16.27. Deployed
  LONG_PROMPT top-1 (74.5%) again exceeds the early corpus-prefix top-1 — the
  selection/deploy metric mismatch persists.
- Generation coherent but repetitive ("It is a fox that is very fast...").
- **Revised frontier:** gs64 (7.1x, ppl 22.37, top-1 74.5%) now dominates gs32
  (6.4x, 21.33, 72.5%); gs16 (5x, 20.77, 74.5%) only wins on ppl.

## RUN #26 RESULT (FAIR Q4 RETEST AT gs16/A8=0 — BEST PPL & TOP-1)
- Same winning recipe as #25 but gs=16. Log
  `/tmp/opencode/qat_q4_gs16_a8_0_hybrid.log`, latent ckpt
  `/tmp/opencode/ckpt/qat_q4_gs16_a8_0_hybrid.bin`. Started 2026-11-09 20:26 CST,
  finished 2026-11-10 01:26 CST (~5h), early-stopped ~step 350/1500 (best
  eval-MSE 3.97 at step 50; hybrid selected the step-100 checkpoint).
- Robust eval (held-out 4096, ctx=256): FP32 ppl **18.00**, naive **22.34 /
  top-1 74.5%** (eval MSE 5.21), QAT **20.77 / top-1 74.5%** (eval MSE 6.16,
  1.182x naive).
- **Best ppl of any run (20.77, 1.154x FP32) and best QAT top-1 (74.5%), but
  top-1 only ties naive gs16 — it does not exceed it.** MSE is worse than naive
  (1.18x): hybrid selection traded calibration-MSE for top-1.
- Early-eval trace (512 prefix): s50 75.6%/3.97; s100 **77.0%/4.28 (selected)**;
  s150 76.2%/4.54; s200 76.4%/6.12; s250 75.2%/9.06; s300 77.0%/6.49. The 77%
  early-eval peak does not translate to the deploy metric (LONG_PROMPT) — known
  train-eval vs deploy-metric mismatch.
- Generation coherent but repetitive ("It is a small fox with a long, bushy
  tail...").
- **Comparison vs #25:** gs32 = ppl 21.33 / top-1 72.5% / ~6.4x; gs16 = ppl
  20.77 / top-1 74.5% / ~5x. gs16 wins both quality metrics at lower compression.
  QAT is now clearly worth it: use #26 for a ~5x target, #25 for ~6.4x.

## RUN #18 RESULT (HYBRID CHECKPOINT SELECTION — BEST CALIBRATION SO FAR)
- ce_mix=1.0 + `SelectMetric::Hybrid { mse_ratio: 1.25 }`, early-stopped
  step 350/1500 (~2h, 2026-11-02). Log `/tmp/opencode/qat_hybrid.log`.
- Eval trace (train window): MSE 80.3 → 81.7 → 84.0 → 81.7 → 79.0 → 96.2 → 70.5;
  top-1 0 → 2.5 → **10.2** → 10.0 → 10.2 → 3.9 → 9.8.
- **Deployed: eval MSE 112.28 (1.815x this run's naive 61.87), top-1 5.9%,
  ppl 17,543.80.** Matches #17's deployed top-1 (5.9%) but ~12x lower ppl
  (216,668 → 17,544) → hybrid selection achieved its goal.
- Caveat: this session's baselines differ from 09-07 (naive MSE 61.87 vs 82.63,
  naive top-1 0.0% vs 3.9%, FP32 ppl 61.66 vs 116.04) because the regenerated
  corpus's held-out slice differs; cross-session absolutes are only approximate.
- Generation still degenerate (`"\n\n\n"` spam). Coherence remains unsolved.
- Code: `SelectMetric { Mse, Top1, Hybrid{mse_ratio} }` committed `0a5499f`.
  Env `QAT_SELECT_HYBRID=1`, `QAT_MSE_RATIO=<n>`. 36 train tests green.

## RUN #21 RESULT (ce_mix=0.10 — WORSE THAN #19)
- Hybrid(1.25), early-stopped ~step 350 (2026-11-05). Log `/tmp/opencode/qat_ce010.log`.
- Eval top-1 mostly collapsed (6.6 → 2.9 → 0.0 ... 0.0), best eval-MSE 71.47.
- Deployed: eval MSE 107.43 (1.736x), top-1 5.9%, ppl 124,990. Worse than #19 on MSE/ppl.
- Generation changed qualitatively: `"with with with the the ... up up up"` (word repetition
  instead of newline spam) — still degenerate.
- Takeaway: 0.25 is a sweet spot; going lower does not keep improving calibration.

## RUN #19 RESULT (ce_mix=0.25 — NEW BEST CALIBRATION)
- Hybrid(1.25), early-stopped step ~450/1500 (2026-11-04 ~04:03 CST). Log
  `/tmp/opencode/qat_ce025.log`. Trace top-1: 5.9 → 4.7 → 3.5 → 7.4 → 8.6 → 2.7 →
  **9.8** (s350) → 6.6 → 2.9; eval-MSE best 66.4 (s350).
- **Deployed: eval MSE 76.17 (1.231x), top-1 5.9%, ppl 12,605.95.** Beats #18 on
  both MSE ratio (1.23x vs 1.82x) and ppl (12.6k vs 17.5k) at the same deployed top-1.
- Generation still `"\n\n\n"` spam. Best ppl/calibration of the current (new-corpus) regime;
  #12's 9,328 was a different session/baseline, not directly comparable.

## RUN #20 RESULT (ce_mix=0.5 — DIVERGED)
- Early-stopped ~step 200. Train-MSE rose 15.19 → 19.04; eval-MSE 392 → 101 → 831 → 834.
- Deployed: eval MSE 996.5 (16.1x), top-1 5.9%, ppl 869,417,480, gen `"\n\n\n"`.
- Takeaway: ce_mix is NOT a smooth dial — 0.5 is unstable while 0.25 and 1.0 are stable.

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

## Code state
- `crates/quantization/src/q4.rs` — int4 step `absmax/7` + per-output-row group
  scales, legacy fallback (`bc1fa54`).
- `benchmarks/src/real_qat.rs`, `scripts/qat_long.sh` — `QAT_LOSS=argmaxce|ce`,
  `QAT_CE_MIX`, `QAT_SELECT_TOP1`, `QAT_SELECT_HYBRID`, `QAT_MSE_RATIO`.
- `crates/train/src/qat.rs` — stderr flush (`29e78fb`).
- Uncommitted: eval hardening (`QAT_PPL_CTX`, `QAT_EARLY_EVAL_LEN`) in
  `real_qat.rs`, Q4 entries in `real_inference.rs` `quant-quality`.
- 36 train tests, 43 quantization tests, 102 runtime tests green.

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
| #18 | KL + 1·ArgmaxCE + hybrid(1.25) | 1.815x (112.3)* | **5.9%** | **17,544** | top-1 tied #17, ppl 12x better; *new-corpus baseline 61.87 |
| #19 | KL + 0.25·ArgmaxCE + hybrid(1.25) | **1.231x (76.2)** | **5.9%** | **12,606** | new best in this regime: best MSE+ppl at same top-1 |
| #20 | KL + 0.5·ArgmaxCE + hybrid(1.25) | 16.1x (996.5) | 5.9% | 8.7e8 | diverged; ce_mix non-monotonic |
| #21 | KL + 0.10·ArgmaxCE + hybrid(1.25) | 1.736x (107.4) | 5.9% | 124,990 | worse than #19; gen = word repetition |
| #22 | KL + 0·ArgmaxCE + hybrid(1.25) | (running) | (running) | (running) | pure KL; best eval-MSE 74.3, top-1 still improving |
| #23 | FIXED Q4, KL, gs=64, W4A8, MSE sel | **0.794x naive (9.65)** | **64.7%** | **78.86** | best ever; naive=123.2, FP32=61.66; coherent gen |

Surviving logs: `/tmp/opencode/qat_ceblend_cool.log` (#16), `/tmp/opencode/qat_tops1.log` (#17),
`/tmp/opencode/qat_hybrid.log` (#18), `/tmp/opencode/qat_ce025.log` (#19),
`/tmp/opencode/qat_ce050.log` (#20).

## Key findings / laws
1. **naive Q4 baseline**: eval MSE 82.63, top-1 3.9%, ppl 30,165,323. FP32: top-1 100%, ppl 116.04.
2. **MSE/KL never move top-1**. ArgmaxCE (or blend) is the only lever; pure CE best top-1 #14 7.8%.
3. Margin hinge: unnormalized ±1 grad → blowup → collapse.
4. **Every dimension is a dial**: #12 ppl / #13&16 MSE / #14&17 top-1 all trade each other off.
5. **Top-1 checkpoint selection fixes the "confidently-wrong restore"** (#17 deployed 5.9% vs
   #16's 0.0% on an identical trajectory). Its cost is worse calibration (1.18x, ppl 216k).
6. Selection is post-hoc on a deterministic trajectory: with a fixed loss/config, differences are
   PURELY which checkpoint got restored/deployed. Changing ce_mix changes the trajectory itself.
7. Train-time eval window (corpus head) != deploy metric (LONG_PROMPT).
8. **ce_mix is non-monotonic**: 0.25 is stable and best-calibrated, 1.0 stable, 0.5 diverges.
   Lower ce_mix → better ppl/MSE at the same deployed top-1 (5.9%).

## Next moves
- Q4 is mapped and validated. Keep three operating points: top-1 =
  **gs32-trained → gs16-deployed** (76.5%, ppl 21.27, ~5.3x); ppl = gs16→gs16
  (20.77, 74.5%); compression = gs64→gs64 (22.37, 74.5%, 7.1x). Avoid training
  at gs128 (it degrades the latent) and avoid coarse-than-trained deploys.
- The selection→deploy mismatch is the main remaining Q4 defect: gs128 early-eval
  top-1 72.1% deployed as 60.8%. Fix checkpoint selection to use the deploy
  metric (LONG_PROMPT top-1) or robust ppl before trusting further runs.
- Next milestone: **ternary/1-bit QAT** from an FP32 (not Q4) latent, plus
  per-row ternary scales (same class of bug as the Q4 fix). That is the actual
  project goal; Q4 is now the validated methodology.
- Optionally confirm the best points with a second seed / second corpus slice
  before treating the 76.5% top-1 as robust.
- Latent checkpointing is committed (`12f1532`); Q4 frontier doc is `502b2ac`.
- Ternary/binary (the 1-bit goal) needs its own QAT; deploying Q4 latent as
  ternary is catastrophic. Also consider per-row scales for ternary (same class
  of bug fixed for Q4).
- Commit the latent-checkpoint feature (`QAT_SAVE_LATENT`/`QAT_LOAD_LATENT`).
- Re-baseline caveat: always record naive/FP32 alongside each run; cross-session
  absolutes are not directly comparable.
- QAT_STATE.md is a scratch doc, not necessarily committed.

## Eval hardening (2026-11-07)
- `real_qat.rs`: ppl context is now `QAT_PPL_CTX` (default 128, was fixed 16);
  `QAT_EVAL_LEN` controls the full held-out report slice, and a new
  `QAT_EARLY_EVAL_LEN` (default min(len,512)) keeps the every-step early-stop
  eval cheap. Final FP32/naive/QAT ppl is reported on the full held-out slice.
- `real_inference.rs` `quant-quality` now includes Q4 body schemes
  (g128/g64/g32, FP32 head). Q4 g64: logit MSE 29, top-1 75% on the short
  prompt; ternary is still 0%.
- Robust baselines (held-out 4096, ctx=256), W4A8 gs=64:
  FP32 ppl **18.00**, naive **26.08** (1.45x), 1-step QAT 24.71.
- Latent checkpointing (`QAT_SAVE_LATENT` / `QAT_LOAD_LATENT`): saves the seven
  QAT-trained projection weights per layer (~424 MB f32) so a trained model can
  be re-deployed at a different gs / A8 / scheme without retraining. Roundtrip
  verified against the naive baseline (identical metrics and generation).

## Active processes
- LATENT CROSS-GS SWEEP (no training) FINISHED 2026-11-12 23:24 CST, PID
  422901. Result above; log `/tmp/opencode/qat_q4_latent_sweep.log`, driver
  `/home/swilliams/qat-env/sweep_q4_latent.sh`. No runs active.
- 2026-11-08 ~23:40 CST POWER OUTAGE: `/tmp` is tmpfs, so it was wiped. The
  original RUN #25 (PID 169758) died after ~3.5h with no checkpoint written (it
  saves the latent only at completion), and the model, corpus, log, and ckpt
  were all lost. Recovered 2026-11-09 ~01:10 CST.
- RUN #28 (fair Q4 retest at **gs128/A8=0**) FINISHED 2026-11-12 02:05 CST, PID
  319203. Result above; latent saved to
  `/tmp/opencode/ckpt/qat_q4_gs128_a8_0_hybrid.bin`. No runs active.
- RUN #27 (fair Q4 retest at **gs64/A8=0**) FINISHED 2026-11-11 02:46 CST, PID
  255159. Result above; latent saved to
  `/tmp/opencode/ckpt/qat_q4_gs64_a8_0_hybrid.bin`.
- RUN #26 (fair Q4 retest at gs16/A8=0) FINISHED 2026-11-10 01:26 CST, PID
  125369. Result above; latent saved to
  `/tmp/opencode/ckpt/qat_q4_gs16_a8_0_hybrid.bin`.
- RUN #25 (fair Q4 retest, restarted after the outage) FINISHED ~2026-11-09
  05:35 CST, PID 7346. Result above; latent saved to
  `/tmp/opencode/ckpt/qat_q4_gs32_a8_0_hybrid.bin`.
- CHECKPOINT SWEEP finished 2026-11-08 ~20:05 CST (result above).
- RUN #24 finished 2026-11-08 01:37 CST (result above).
- RUN #23 finished 2026-11-07 09:16 CST (result above; ctx=16 numbers).
- RUN #22 (broken-quantizer pure KL) was stopped at step 50; its log
  `/tmp/opencode/qat_ce000.log` is from before the fix and is not comparable.
- Environment restored 2026-11-09: corpus at
  `/tmp/opencode/corpus/corpus_clean.txt` (1,878,897 chars → 460,507 tokens,
  identical to before) and SmolLM2-135M at `/tmp/opencode/models/smollm2/`
  (re-downloaded HuggingFaceTB/SmolLM2-135M). Sanity run reproduced the known
  naive gs32/A8=0 baseline (top-1 68.6%) and coherent generation.
- Durability fix: `/tmp/opencode` is now a symlink to
  `/home/swilliams/qat-env` (models, corpus, ckpt), so run artifacts survive a
  reboot/power loss. After a reboot, recreate the symlink:
  `ln -s /home/swilliams/qat-env /tmp/opencode`.
- Committed: Q4 fix `bc1fa54`, stderr-flush `29e78fb`, eval hardening
  `5e09643`. Uncommitted: latent checkpointing in `benchmarks/src/real_qat.rs`
  and this doc.