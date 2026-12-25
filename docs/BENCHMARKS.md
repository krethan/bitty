# BitLLM Benchmarks

Numbers below are taken from committed harness output in this repository
(`ROADMAP.md`, `QAT_STATE.md`) or from a local run of an existing
microbenchmark. They are not estimates.

## How to reproduce

```bash
# Workspace tests
cargo test --workspace

# Decode / prefill quantized matmul microbenchmark
cargo run --release -p bitllm-quantization --example decode_matmul_bench

# End-to-end prefill + KV-cache decode (FP32 vs Q4 vs ternary)
cargo run --release -p bitllm-runtime --example quantized_decode_bench

# Built-in CLI bench (tiny randomly-initialized model)
cargo run --release --bin bitllm -- bench --model tiny --iterations 100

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

Local run of `decode_matmul_bench` (release, 4 Rayon threads, Intel Xeon,
`m = 1` decode and `m = 32` prefill). Times are milliseconds per iteration
on this machine; rerun the example for current hardware.

| Kernel | Shape | ms/iter |
|---|---|---|
| ternary f32 grouped | 1×2048×2048 | 1.723 |
| ternary int8 grouped | 1×2048×2048 | 1.800 |
| Q4 f32 grouped | 1×2048×2048 | 1.926 |
| Q4 int8 grouped | 1×2048×2048 | 3.634 |
| ternary f32 prefill | 32×2048×2048 | 23.138 |
| Q4 f32 prefill | 32×2048×2048 | 28.541 |
| ternary f32 grouped | 1×4096×4096 | 3.800 |
| ternary int8 grouped | 1×4096×4096 | 3.953 |
| Q4 f32 grouped | 1×4096×4096 | 6.069 |
| Q4 int8 grouped | 1×4096×4096 | 7.485 |
| ternary f32 prefill | 32×4096×4096 | 73.665 |
| Q4 f32 prefill | 32×4096×4096 | 103.791 |

Decode parallelizes across output columns when `m` is smaller than the thread
pool; prefill parallelizes across input rows.

## End-to-end quantized decode

`quantized_decode_bench` measures prefill + autoregressive KV-cache decode on a
synthetic 4-layer transformer (`hidden=256`, `heads=8`, `ff=512`, `vocab=1024`)
so it runs without external weights. Embeddings, norms, and `lm_head` stay
FP32, so total weight compression is below the raw packing ratios. Release
run on a 4-thread CPU (`prefill=32`, `decode=64`):

| Mode | Prefill tok/s | Decode tok/s | E2E tok/s | PPL | Weights MiB |
|---|---|---|---|---|---|
| FP32 | 11906.9 | 2337.0 | 3192.2 | 969.23 | 12.01 |
| Q4 (gs=64, A8) | 2193.9 | 539.6 | 720.8 | 948.65 | 3.57 |
| Ternary BitNet (gs=64, A8) | 3937.7 | 775.5 | 1059.0 | 911.29 | 2.95 |

On this small shape the recently optimized FP32 GEMM is still faster than the
packed kernels; the packed path's win is memory (Q4 3.36×, ternary 4.08× vs
FP32 weights) and it remains the deploy format for larger checkpoints. Pass
`--safetensors` / `--gguf` to score a real model.

## Weight memory (raw packing, activations remain FP32)

Theoretical packed-weight size, excluding scale tensors:

| Precision | Bytes/param | 7B weights |
|---|---|---|
| FP32 | 4.0 | 28.0 GB |
| Q4 | 0.5 | 3.5 GB |
| Ternary (2-bit packed) | 0.25 | 1.75 GB |
| Binary | 0.125 | 0.875 GB |
