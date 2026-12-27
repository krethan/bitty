# BitLLM Benchmarks

Numbers below are taken from committed harness output in this repository
(`ROADMAP.md`, `QAT_STATE.md`) or from a local run of an existing
microbenchmark. They are not estimates.

## How to reproduce

```bash
# Workspace tests
cargo test --workspace

# Decode / prefill quantized matmul microbenchmark
# Compare backends with BITTY_SIMD_BACKEND=scalar|avx2|avx512|neon
# BITTY_FORCE_SCALAR=1 still forces the scalar path.
cargo run --release -p bitllm-quantization --example decode_matmul_bench
cargo run --release -p bitllm-quantization --example prefill_matmul_bench

# End-to-end prefill + KV-cache decode (FP32 vs Q4 vs ternary)
cargo run --release -p bitllm-runtime --example quantized_decode_bench
cargo run --release -p bitllm-runtime --example quantized_decode_bench -- --all-shapes

# Q8 KV-cache memory, attention microbench, long-context decode
cargo run --release -p bitllm-runtime --example attention_kv_bench

# Packed .bittyq size, eager vs mmap load time, RSS, and decode tok/s
cargo run --release -p bitllm-runtime --example packed_checkpoint_bench -- --all-shapes

# Batched quantized decode throughput and prefix-cache TTFT
cargo run --release -p bitllm-runtime --example batched_prefix_bench -- --all-shapes

# Speculative decode vs standard autoregressive decode
cargo run --release -p bitllm-runtime --example speculative_decode_bench

# Continuous batching vs sequential serving (tok/s, TTFT, ITL)
cargo run --release -p bitllm-runtime --example continuous_batching_bench

# Built-in CLI bench (tiny randomly-initialized model, or a real checkpoint)
cargo run --release --bin bitllm -- bench --model tiny --iters 3
cargo run --release --bin bitllm -- bench --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --quantize ternary --prompt-len 128 --decode-len 64 --batch-sizes 1,4

# Full synthetic harness
cargo run --release -p bitllm-benchmarks

# Real-model QAT (needs SmolLM2 at /tmp/opencode/models/smollm2)
cargo run --release -p bitllm-benchmarks -- real-qat
```

## Compression

Raw packing ratios versus FP32 weights (scale metadata is extra):

| Scheme | Bits/weight | Values per byte | Raw compression vs FP32 |
|---|---|---|---|
| Ternary `{-1, 0, +1}` | 2 | 4 | 16× |
| Binary `{-1, +1}` | 1 | 8 | 32× |
| Q4 symmetric int4 | 4 | 2 | 8× |

QAT_STATE.md records effective Q4 compression of about **7.1×** at group size
64 (gs=64), **6.4×** at gs=32, and **5×** at gs=16, after per-row group scales.
Ternary weights use the same 2-bit packing; BitNet b1.58 reconstruction uses a
mean-absolute scale and a 0.5 zero threshold.

### Packed `.bittyq` embeddings (`packed_checkpoint_bench`, this VM)

Tied SmolLM2-135M shape (`vocab=49152`, `hidden=576`, 30 layers, GQA 9/3).
FP32 weights are 621.13 MiB. Embeddings/`lm_head` default to FP32.

| Scheme | Embed | File MiB | Ratio vs FP32 | Load ms | `lm_head` µs/step |
|---|---|---:|---:|---:|---:|
| ternary | fp32 | 139.79 | 4.44× | 169.2 | 14919 |
| ternary | f16 | 85.79 | 7.24× | 85.3 | 3455 |
| ternary | q8 | 62.17 | 9.99× | 45.4 | 1676 |
| Q4 | fp32 | 165.10 | 3.76× | 378.7 | 12904 |
| Q4 | f16 | 111.10 | 5.59× | 101.5 | 3017 |
| Q4 | q8 | 87.48 | 7.10× | 61.7 | 1822 |

h1024 (`vocab=4096`, 8 layers): ternary files are 72.07 / 56.07 / 49.07 MiB
for fp32 / f16 / q8 embeddings; Q4 files are 104.07 / 88.07 / 81.07 MiB.

### Memory-mapped `.bittyq` load (`packed_checkpoint_bench`, this VM)

v3 files keep packed weights and compressed embeddings as mmap slices
(`copied 0 B`). Warm mmap load stays near 8–14 ms once the file is in page
cache. Decode tok/s is in the same band as eager load; run-to-run variance on
this 4-core VM is large, so compare mapped vs copied bytes and warm load time
first.

SmolLM2-135M shape, ternary:

| Embed | Eager cold/warm ms | mmap cold/warm ms | mmap mapped B | Eager decode tok/s | mmap decode tok/s |
|---|---:|---:|---:|---:|---:|
| fp32 | 220.5 / 536.1 | 155.8 / 253.9 | 26542080 | 51.3 | 38.0 |
| f16 | 74.3 / 75.2 | 76.0 / 7.5 | 83165184 | 56.3 | 56.0 |
| q8 | 52.8 / 42.4 | 77.0 / 10.3 | 58392576 | 72.8 | 67.2 |

h1024, ternary:

| Embed | Eager cold/warm ms | mmap cold/warm ms | mmap mapped B | Eager decode tok/s | mmap decode tok/s |
|---|---:|---:|---:|---:|---:|
| fp32 | 93.6 / 69.8 | 85.6 / 37.3 | 33554432 | 70.8 | 75.9 |
| f16 | 69.3 / 44.1 | 54.1 / 9.3 | 41943040 | 81.0 | 98.5 |
| q8 | 52.4 / 32.0 | 45.0 / 9.8 | 38273024 | 126.1 | 138.0 |

## FP32 model quality

From `ROADMAP.md`. Paragraph PPL is the cross-entropy of a fixed
natural-language paragraph (`crates/server/examples/real_ppl.rs`). WikiText-2
scores every token once (context 512, stride 512, no BOS/EOS) via
`crates/server/examples/corpus_ppl.rs`.

### Paragraph PPL

| Model | Format | PPL |
|---|---|---|
| SmolLM2-135M-Instruct | safetensors (BF16) | 12.35 |
| SmolLM2-135M-Instruct | GGUF F16 | 12.35 |
| SmolLM2-135M-Instruct | GGUF Q8_0 | 12.43 |
| Qwen2.5-0.5B-Instruct | safetensors (BF16) | 5.81 |
| Qwen2.5-0.5B-Instruct | GGUF F16 | 5.77 |
| Qwen2.5-0.5B-Instruct | GGUF Q8_0 | 5.77 |

Tiny untrained Gemma2 / Phi / Llama checkpoints score at the uniform floor
(finite logits, 0 skipped tensors); those figures only confirm loading.

### WikiText-2 (SmolLM2-135M-Instruct)

| Split | Tokens | PPL | bits/tok |
|---|---|---|---|
| valid | 273,867 | 21.545 | 4.429 |
| test | 312,143 | 20.368 | 4.348 |

`ROADMAP.md` notes this eval ran on CPU (8 workers, ~27 min per split on a
Ryzen 7 3700X).

## Real-model QAT (SmolLM2-135M)

From `QAT_STATE.md`. Robust eval uses a 4096-token held-out slice and
perplexity context 256. FP32 PPL on that slice is **18.00**. Deploy top-1 is
agreement with the FP32 teacher on `LONG_PROMPT`.

These Q4 runs used the post-fix int4 quantizer (`absmax / 7`, per-row group
scales), A8=0, and hybrid checkpoint selection. They were recorded **before**
checkpoint selection was switched to the `LONG_PROMPT` deploy window, so the
early-eval top-1 that picked the checkpoint is not the same metric as the
deployed top-1 column.

### Q4 frontier (A8=0, hybrid)

| Group size | Eff. compression | Naive PPL | Naive top-1 | QAT PPL | QAT top-1 |
|---|---|---|---|---|---|
| 16 | ~5× | 22.34 | 74.5% | 20.77 | 74.5% |
| 32 | ~6.4× | 22.82 | 68.6% | 21.33 | 72.5% |
| 64 | ~7.1× | 25.10 | 68.6% | **22.37** | **74.5%** |
| 128 | ~7.5× | 27.48 | 70.6% | 23.29 | 60.8% |

gs=64 is the recorded compression/quality knee: 1.243× FP32 PPL at ~7.1×.
Training at gs=128 degraded the latent (QAT top-1 60.8%).

Naive Q4 baselines on the shorter 512-token eval (FP32 PPL 61.66 on that
older slice) after the quantizer fix:

| Config | top-1 | PPL | eff. compression |
|---|---|---|---|
| gs=64 A8=1 | 64.7% | 123.2 | ~7.1× |
| gs=64 A8=0 | 68.6% | 108.7 | ~7.1× |
| gs=8 A8=0 | 78.4% | 104.5 | ~4.0× |

### Ternary (run #29, per-row gs=16, A8=0)

This is the first recorded ternary QAT after per-row scales. It predates the
BitNet mean-abs / Adam recipe. A full SmolLM2 rerun of that newer recipe is
not recorded in this repository.

| Scheme | eval MSE | top-1 | PPL |
|---|---|---|---|
| FP32 | — | — | 18.00 |
| naive ternary | 115.73 | 0.0% | 67,951,856 |
| QAT ternary | 67.86 | 9.8% | 4,755.49 |

Naive ternary at gs=64 / A8=0 on the same robust slice: per-row scales
115.16 MSE / 2.0% top-1 / PPL 117,161,553. Both naive and run-#29 QAT remain
far from usable generation.

## Decode matmul microbenchmark

Local run of `decode_matmul_bench` (release, 4 Rayon threads, Intel Xeon with
AVX2+FMA, `m = 1` decode). Times are milliseconds per iteration on this
machine; rerun the example for current hardware. `BITTY_FORCE_SCALAR=1`
measures the scalar LUT fallback on the same binary.

| Kernel | Shape | FP32 | Scalar | AVX2 |
|---|---|---|---|---|
| ternary f32 grouped | 1×256×256 | 0.004 | 0.038 | 0.018 |
| Q4 f32 grouped | 1×256×256 | 0.004 | 0.066 | 0.021 |
| ternary f32 grouped | 1×576×1536 | 0.109 | 0.103 | 0.059 |
| Q4 f32 grouped | 1×576×1536 | 0.109 | 0.212 | 0.061 |
| ternary f32 grouped | 1×1024×1024 | 0.133 | 0.158 | 0.064 |
| Q4 f32 grouped | 1×1024×1024 | 0.133 | 0.315 | 0.079 |
| ternary f32 grouped | 1×2048×2048 | 0.567 | 0.402 | 0.203 |
| Q4 f32 grouped | 1×2048×2048 | 0.567 | 0.852 | 0.251 |
| ternary f32 grouped | 1×4096×4096 | 2.291 | 1.292 | 0.752 |
| Q4 f32 grouped | 1×4096×4096 | 2.291 | 2.660 | 0.885 |

On 576×1536 and larger decode GEMVs the AVX2 packed kernels beat both the
scalar LUT path and FP32. The 256-wide case is still FP32-bound: the working
set fits in cache and the already-vectorized FP32 GEMV wins.

Decode (`m = 1`) keeps the column kernels from the AVX2 decode work.
Prefill (`m > 1`) uses the GEMM kernels below.

## Prefill matmul microbenchmark

Local run of `prefill_matmul_bench` (release, 4 Rayon threads, Intel Xeon
AVX2+FMA). Times are milliseconds per iteration. Scalar is the same binary
with `BITTY_FORCE_SCALAR=1`.

| Kernel | Shape | FP32 | Scalar | AVX2 GEMM | vs scalar |
|---|---|---|---|---|---|
| ternary f32 grouped | 32×576×1536 | 0.635 | 1.741 | 0.693 | 2.51× |
| Q4 f32 grouped | 32×576×1536 | 0.635 | 3.437 | 0.740 | 4.64× |
| ternary f32 grouped | 32×1024×1024 | 0.672 | 2.333 | 0.876 | 2.66× |
| Q4 f32 grouped | 32×1024×1024 | 0.672 | 4.491 | 1.092 | 4.11× |
| ternary f32 grouped | 32×2048×2048 | 2.562 | 7.177 | 2.943 | 2.44× |
| Q4 f32 grouped | 32×2048×2048 | 2.562 | 14.352 | 3.259 | 4.40× |
| ternary f32 grouped | 64×2048×2048 | 4.241 | 16.169 | 7.369 | 2.19× |
| Q4 f32 grouped | 64×2048×2048 | 4.241 | 29.172 | 7.602 | 3.84× |

On these prefill tiles the AVX2 GEMM is well ahead of the scalar LUT path.
FP32 GEMM is still faster on the cache-resident widths; packed Q4/ternary
close the gap as `k` and `n` grow.

## End-to-end quantized decode

`quantized_decode_bench` measures prefill + autoregressive KV-cache decode.
The default synthetic transformer is `hidden=256` (`--shape small`). Pass
`--shape smollm2` (hidden=576, 30 layers, GQA), `--shape h1024`,
`--shape h2048`, or `--all-shapes` for bandwidth-bound LLM widths.
Embeddings, norms, and `lm_head` stay FP32, so total weight compression is
below the raw packing ratios.

Release run on a 4-thread CPU. Small shape uses `prefill=32`, `decode=64`;
larger shapes use `prefill=16`, `decode=32`.

### Prefill before vs after GEMM (this VM)

`quantized_decode_bench` on the same shapes as the decode tables. **Before**
is `main` after the AVX2 decode kernels (prefill still ran those kernels once
per row). **After** is the `m > 1` GEMM. Decode tok/s stays on the `m = 1`
path.

| Shape | Mode | Prefill before | Prefill after | Decode before | Decode after | Prefill vs FP32 after |
|---|---|---|---|---|---|---|
| small, prefill=32 | FP32 | 11463.3 | 11764.6 | 1992.8 | 2414.9 | 1.00× |
| small | Q4 | 6194.8 | 5986.7 | 1253.4 | 1211.6 | 0.51× |
| small | Ternary | 7107.9 | 5777.0 | 1217.5 | 1250.3 | 0.49× |
| smollm2, prefill=16 | FP32 | 108.8 | 120.1 | 16.6 | 16.2 | 1.00× |
| smollm2 | Q4 | 135.3 | 124.8 | 37.0 | 28.8 | 1.04× |
| smollm2 | Ternary | 197.8 | 152.9 | 39.5 | 40.2 | 1.27× |
| h1024, prefill=16 | FP32 | 191.0 | 157.6 | 18.2 | 16.9 | 1.00× |
| h1024 | Q4 | 194.8 | 166.4 | 91.1 | 78.7 | 1.06× |
| h1024 | Ternary | 197.7 | 219.2 | 112.5 | 96.8 | 1.39× |
| h2048, prefill=16 | FP32 | 152.4 | 88.5 | 11.5 | 10.7 | 1.00× |
| h2048 | Q4 | 76.0 | 77.7 | 35.3 | 41.0 | 0.88× |
| h2048 | Ternary | 129.8 | 107.5 | 84.2 | 56.6 | 1.21× |

Scalar prefill on the same binary (`BITTY_FORCE_SCALAR=1`) was 2228.5 / 4298.9
tok/s (Q4 / ternary) on the small shape, 52.7 / 128.6 on SmolLM2, 64.9 / 147.9
on h1024, and 41.9 / 58.4 on h2048. End-to-end tok/s on this 4-thread VM moves
around between runs; the microbenchmark above is the stabler kernel comparison.

### Small (`hidden=256`)

| Mode | Decode tok/s before (scalar `main`) | Decode tok/s after (AVX2) |
|---|---|---|
| FP32 | 2229.7 | 2442.7 |
| Q4 (gs=64, A8) | 370.6 | 1122.4 |
| Ternary BitNet (gs=64, A8) | 614.0 | 1311.6 |

AVX2 is **3.03×** scalar Q4 and **2.14×** scalar ternary on this shape. FP32
decode is still faster here because the model is cache-resident.

### SmolLM2-135M shape (`hidden=576`, 30 layers, GQA 9/3)

| Mode | Prefill tok/s | Decode tok/s | Weights MiB |
|---|---|---|---|
| FP32 | 147.3 | 17.0 | 621.13 |
| Q4 AVX2 | 151.7 | 43.0 | 279.42 |
| Ternary AVX2 | 161.8 | 35.5 | 254.10 |
| Q4 scalar | 52.9 | 14.6 | 279.42 |
| Ternary scalar | 136.8 | 25.1 | 254.10 |

Q4 AVX2 decode is **2.53× FP32** and **2.95×** scalar Q4. Ternary AVX2 is
**2.09× FP32** and **1.41×** scalar ternary.

### `hidden=1024` (8 layers) and `hidden=2048` (4 layers)

| Shape | FP32 decode | Q4 AVX2 | Ternary AVX2 | Q4 vs FP32 | Ternary vs FP32 |
|---|---|---|---|---|---|
| h1024 | 22.8 | 72.1 | 86.5 | 3.16× | 3.79× |
| h2048 | 11.3 | 40.5 | 57.3 | 3.58× | 5.07× |

Pass `--safetensors` / `--gguf` to score a real model.

## Batched decode and prefix-cache TTFT (`batched_prefix_bench`, this VM)

Synthetic ternary + Q8 embeddings, decode=16 after heterogeneous prefills.
Aggregate tok/s is `B * decode_steps / wall_time`. Numbers move between runs
on this 4-thread VM.

### SmolLM2-135M shape (`hidden=576`, 30 layers, GQA 9/3)

| B | Aggregate tok/s | Per-sequence tok/s |
|---|---:|---:|
| 1 | 49.85 | 49.85 |
| 2 | 61.32 | 30.66 |
| 4 | 71.20 | 17.80 |
| 8 | 86.78 | 10.85 |

| KV | Shared + suffix | Cold TTFT ms | Warm prefix-hit TTFT ms |
|---|---|---:|---:|
| fp32 | 256 + 32 | 2963.09 | 359.60 |
| fp32 | 512 + 32 | 5143.55 | 339.87 |
| q8 | 256 + 32 | 2850.18 | 422.48 |
| q8 | 512 + 32 | 5910.79 | 272.73 |

### `hidden=1024` (8 layers)

| B | Aggregate tok/s | Per-sequence tok/s |
|---|---:|---:|
| 1 | 75.77 | 75.77 |
| 2 | 60.03 | 30.01 |
| 4 | 63.83 | 15.96 |
| 8 | 135.02 | 16.88 |

| KV | Shared + suffix | Cold TTFT ms | Warm prefix-hit TTFT ms |
|---|---|---:|---:|
| fp32 | 256 + 32 | 1403.04 | 272.92 |
| fp32 | 512 + 32 | 3600.08 | 253.27 |
| q8 | 256 + 32 | 2036.05 | 275.88 |
| q8 | 512 + 32 | 3899.88 | 282.79 |

Warm TTFT restores the shared prefix and prefills only the 32-token suffix.
Parity tests in `crates/runtime/tests/batched_prefix.rs` check batched decode
against independent single-sequence decode (`<= 1e-4`) and prefix-cache
prefill against uncached full prefill (`0.0` FP32 KV, `<= 1e-5` Q8 KV).

## Speculative decode (`speculative_decode_bench`, this VM)

Synthetic ternary GQA target (`hidden=128`, 4 layers, vocab 512), prefill 16,
decode 48, `K=4`, AVX-512 kernels. Greedy speculative output matched standard
decode in every mode.

| Mode | tok/s | acceptance | tokens/step | speedup vs AR |
|---|---:|---:|---:|---:|
| autoregressive | 1368.4 | — | 1.00 | 1.00× |
| draft-model (2-layer, uncorrelated) | 365.8 | 0.000 | 0.00 | 0.27× |
| identical same-size draft | 845.9 | 1.000 | 3.90 | 0.62× |
| n-gram (`n=3`) | 1267.7 | 0.543 | 1.67 | 1.03× |

A cheaper drafter is required for draft-model speedup: the uncorrelated 2-layer
draft rejects immediately, and an identical same-size draft pays a full extra
forward per proposed token. N-gram lookup has no extra model and sped up this
repeating prompt. Parity tests in `crates/runtime/tests/speculative_decode.rs`
check greedy identity, KV rollback, Leviathan residual sampling, prefix-cache
composition, and mmap `.bittyq` draft/target loads.

## Continuous batching vs sequential serving (`continuous_batching_bench`, this VM)

Synthetic ternary + Q8 embeddings, `hidden=256`, 4 layers, 8 prompts of
heterogeneous length, decode=16. Active SIMD backend: **avx512**. Aggregate
tok/s is total generated tokens / wall time. Sequential TTFT/ITL are
elapsed/`max_tokens` per request; continuous TTFT is time to the first
completed scheduler step that has admitted work, and ITL is wall time /
scheduler iterations. Numbers move between runs on this 4-thread VM.

| Mode | Aggregate tok/s | TTFT ms | ITL ms |
|---|---:|---:|---:|
| sequential | 1465.88 | 0.68 | 0.68 |
| continuous B=1 | 1434.05 | 2.78 | 0.70 |
| continuous B=2 | 1854.79 | 6.01 | 1.08 |
| continuous B=4 | 2214.65 | 13.92 | 1.81 |
| continuous B=8 | 2313.45 | 26.18 | 3.46 |

B=8 raises aggregate throughput by about 1.58× versus sequential serving on
this shape. Reproduce with:

```bash
cargo run --release -p bitllm-runtime --example continuous_batching_bench
```

## AVX-512 vs AVX2 vs scalar (this VM)

This VM is an Intel Xeon with AVX-512 (`avx512f`/`bw`/`vl`/`dq`). Release
runs of the existing microbenchmarks, selected with
`BITTY_SIMD_BACKEND=scalar|avx2|avx512`. Times are milliseconds per
iteration unless noted. Numbers move between runs on this 4-thread host.

### Decode matmul (`m = 1`)

| Kernel | Shape | Scalar | AVX2 | AVX-512 |
|---|---|---:|---:|---:|
| ternary f32 grouped | 1×2048×2048 | 0.516 | 0.256 | 0.235 |
| Q4 f32 grouped | 1×2048×2048 | 1.128 | 0.355 | 0.328 |
| ternary f32 grouped | 1×4096×4096 | 1.498 | 1.039 | 1.183 |
| Q4 f32 grouped | 1×4096×4096 | 3.443 | 1.466 | 1.106 |

### Prefill matmul (`m > 1`)

| Kernel | Shape | Scalar | AVX2 | AVX-512 |
|---|---|---:|---:|---:|
| ternary f32 grouped | 32×2048×2048 | 8.704 | 4.440 | 2.739 |
| Q4 f32 grouped | 32×2048×2048 | 18.129 | 4.457 | 3.430 |
| ternary f32 grouped | 64×2048×2048 | 15.554 | 9.570 | 6.804 |
| Q4 f32 grouped | 64×2048×2048 | 42.323 | 10.888 | 5.214 |

### Batched decode (`batched_prefix_bench`, SmolLM2 shape, decode=8)

| Backend | B=1 agg tok/s | B=8 agg tok/s |
|---|---:|---:|
| scalar | 17.85 | 25.65 |
| AVX2 | 42.31 | 91.61 |
| AVX-512 | 42.58 | 92.62 |

Attention decode microbench (`attention_kv_bench`) is noisy on this 4-core
VM at long context; the matmul and batched-decode tables above are the
stable comparison. aarch64 NEON was compile-checked and the quantization /
runtime parity tests were run under `qemu-aarch64-static`.

## Weight memory (raw packing, activations remain FP32)

Theoretical packed-weight size, excluding scale tensors:

| Precision | Bytes/param | 7B weights |
|---|---|---|
| FP32 | 4.0 | 28.0 GB |
| Q4 | 0.5 | 3.5 GB |
| Ternary (2-bit packed) | 0.25 | 1.75 GB |
| Binary | 0.125 | 0.875 GB |
