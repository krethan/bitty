# QAT State (updated 2026-11-06 ~23:20 CST)

Resume context for the SmolLM2-135M Q4 quantization-recovery project.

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
- Watch RUN #23 (fixed Q4). Baseline to beat: FP32 ppl 61.66, naive W4A8 ppl 123.2,
  top-1 64.7%. Target: QAT ppl close to FP32 with coherent deploy generation.
- If #23 plateaus: try A8=0 (naive ppl 108.7), gs=32 for finer scales, or LR
  warmup+cosine. Do NOT re-tune ce_mix/hybrid on the old broken-quantizer results.
- Consider committing the Q4 quantizer fix (q4.rs, qmatmul.rs) once validated.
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

## Active processes
- RUN #24 (FIXED Q4, robust-eval re-validation of #23), log
  `/tmp/opencode/qat_q4fix_kl_v2.log`, PID 68508, started 2026-11-07 15:28 CST.
  Same training config as #23 (pure KL, gs=64, W4A8, lr 0.005, MSE selection,
  early-stop on 512-token prefix, patience 200) but final ppl is measured on
  4096 held-out tokens at ctx=256 instead of 512 tokens/ctx=16.
- RUN #23 finished 2026-11-07 09:16 CST (result above; ctx=16 numbers).
- RUN #22 (broken-quantizer pure KL) was stopped at step 50; its log
  `/tmp/opencode/qat_ce000.log` is from before the fix and is not comparable.
- Environment restored: corpus at `/tmp/opencode/corpus/corpus_clean.txt`
  (460,507 tokens) and SmolLM2-135M at `/tmp/opencode/models/smollm2/`.
- Committed: Q4 fix `bc1fa54`, stderr-flush `29e78fb`. Eval-hardening changes
  are uncommitted in `benchmarks/src/real_qat.rs` + `real_inference.rs`.