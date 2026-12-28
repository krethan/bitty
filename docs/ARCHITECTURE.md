# BitLLM Architecture

BitLLM is a Rust workspace for packed low-bit LLM inference and
quantization-aware training. Activations stay FP32. Attention and FFN
projection weights are stored packed (2-bit ternary, 1-bit binary, or 4-bit
Q4) and multiplied with fused kernels that never fully dequantize the matrix.

## System Overview

```
┌─────────────────────────────────────────────┐
│                Server Layer                  │
│   (REST API, OpenAI compat, CLI)            │
├─────────────────────────────────────────────┤
│              Runtime Layer                   │
│   (Transformer, BitLinear, KV-cache)         │
├─────────────────────────────────────────────┤
│            Quantization Layer                │
│   (ternary / binary / Q4, fused LUT GEMM)   │
├─────────────────────────────────────────────┤
│             Tensor Layer                     │
│   (F32 + Ternary + Binary dtypes)           │
├─────────────────────────────────────────────┤
│           Tokenizer Layer                    │
│   (BPE, encoding, decoding)                 │
├─────────────────────────────────────────────┤
│     Train / Distributed / GPU / Cognition    │
└─────────────────────────────────────────────┘
```

## Workspace crates

| Crate | Role |
|---|---|
| `bitllm-tensor` | Tensor storage, F32 SIMD math, packed ternary/binary dtypes |
| `bitllm-quantization` | Quantizers, packed layouts, fused ternary/binary/Q4 matmul |
| `bitllm-tokenizer` | BPE tokenizer, HuggingFace `tokenizer.json`, SentencePiece |
| `bitllm-runtime` | Model graph, loaders (safetensors/GGUF), sampling, KV-cache |
| `bitllm-server` | OpenAI-compatible HTTP server and `bitllm` CLI |
| `bitllm-distributed` | Tensor-parallel partition / all-gather / reduce-sum |
| `bitllm-train` | STE-QAT and ternary LoRA |
| `bitllm-rocm` | ROCm GPU abstractions (`gpu` feature of `bitllm-runtime`) |
| `bitllm-cognition` | Experimental hyperdimensional / far-context primitives |
| `bitllm-cognitive-model` | Experimental non-transformer cognitive core |
| `bitllm-benchmarks` | `run_benchmarks` harness, including real-model QAT |

`crates/hip_tern` (AMD RDNA3 HIP ternary attention) stays in the tree but is
excluded from the default workspace until a HIP toolchain is present.

## Tensor crate (`bitllm-tensor`)

`Tensor` is backed by raw byte storage with dtype-aware packing.

| Type | Bits | Storage | Use |
|---|---|---|---|
| F32 | 32 | 4 bytes/elem | Activations, norms, embeddings, lm_head |
| Ternary | 2 | 4 elem/byte | Packed `{-1, 0, +1}` weights |
| Binary | 1 | 8 elem/byte | Packed sign weights |

Safetensors / GGUF checkpoints stored as F16, BF16, INT8, or INT4 are converted
to F32 at load time. Packed ternary/binary tensors are produced by the
quantization crate, not by the checkpoint loader.

Key operations: `get_flat_f32` / `set_flat_f32`, reshape/transpose, `add` /
`sub` / `mul` / `dot`, and SIMD (`AVX2` / NEON / scalar) matmul and exp.

## Quantization crate (`bitllm-quantization`)

### Schemes

| Scheme | Values | Packing | Raw compression vs FP32 |
|---|---|---|---|
| Ternary | `{-1, 0, +1} × scale` | 2 bits, 4 weights/byte | 16× |
| Binary | `{-1, +1} × scale` | 1 bit, 8 weights/byte | 32× |
| Q4 | symmetric int4 in `[-7, 7]` | 4 bits, 2 weights/byte | 8× |

Ternary 2-bit fields decode as `01 → +1`, `00 → −1`, and `10`/`11 → 0`.
Q4 packs two nibbles per byte (low nibble first). Both layouts are
**chunk-major**: packed byte `q` of output row `j` lives at `data[q * n + j]`,
so a decode kernel can scan one input chunk across consecutive output columns.

Scales are **per output row, per group**, indexed `row * num_groups + g`.
Legacy tensors that stored one scale per group (shared across rows) still
dequantize through the same helpers. `group_size == 0` keeps a single scale
per row (or a global scale on older tensors).

Ternary scale reduction is selected by `QuantConfig.scale_mode`:

- `AbsMax` (library default): `scale = max |w|` over the group, outliers excluded.
- `MeanAbs` (BitNet b1.58): `scale = mean |w|` over the group, outliers excluded.

`zero_threshold` snaps weights with `|w| < threshold × scale` to the ternary
zero state. BitNet b1.58 is `MeanAbs` plus `zero_threshold = 0.5`, equivalent
to `RoundClip(w / mean(|W|), -1, 1)`. `QuantConfig::ternary_bitnet()` and
`ternary_bitnet_grouped(gs)` build that config.

Q4 uses a per-row, per-group step of `absmax / 7`, so the largest weight in
the group maps to the ±7 int4 level.

Optional outlier channels keep the top `outlier_frac` of weights (by `|w|`)
in exact FP32 and add a dense correction at matmul time. The ternary/Q4 scale
is computed **excluding** those outliers.

### Fused matmul

Kernels operate on the packed bytes directly:

- **Ternary / Q4 f32 SIMD**: AVX-512, AVX2+FMA, and NEON decode SIMD-scan
  consecutive output columns. `vpshufb` / `vqtbl1q` unpack packed bytes into
  `{-1,0,+1}` / `[-7,7]` lanes, then FMA accumulates against a broadcast
  activation. Prefill (`m > 1`) unpacks each weight panel once and reuses it
  across up to 8 activation rows.
- **Ternary / Q4 INT8 SIMD**: activations are absmax-quantized once per token
  to `i8 ∈ [-127,127]` (zero-safe scale) and reused across every output row.
  x86 INT8 dots use unsigned-shifted weights (`ternary w+1 ∈ {0,1,2}`,
  `Q4 w+8 ∈ [1,15]`) with signed activations:
  `Σ w·a = Σ w_u8·a − zp·Σ a`. AVX-512 VNNI emits `vpdpbusd`; AVX-512BW and
  AVX2 emit `vpmaddubsw`+`vpmaddwd`. Pair sums are bounded by `508` (ternary)
  and `3810` (Q4), so `i16` saturation cannot occur. NEON uses signed `sdot`
  when `dotprod` is present and `vmull_s8`+`vpaddlq_s16` otherwise.
  Dispatch: `AVX-512 VNNI → AVX-512BW → AVX2 → scalar` on x86_64 and
  `NEON dotprod → NEON → scalar` on aarch64. `BITTY_ACT_QUANT=fp32` keeps the
  exact f32-activation kernels. Default `auto` is hybrid: INT8 integer SIMD
  for single-token decode (`m = 1`) and FP32 panel kernels for prefill and
  multi-token batches. `--act-quant auto|int8|fp32` overrides the env var.
- **Ternary / binary scalar**: for each group of 4 ternary weights (one packed
  byte) a 256-entry LUT maps the raw byte to the partial dot product with the
  matching input quad. The int8-activation path uses the same LUT with i32
  accumulation and a per-token absmax activation scale.
- **Q4 scalar**: a 256-entry stack LUT per input pair, scanning each packed
  weight row sequentially.
- **Binary**: XNOR+popcount over 1-bit packed signs.

Decode (`m = 1`) keeps the PR #8 column kernels and parallelizes **across
output columns**. Prefill (`m > 1`) uses the AVX2 GEMM kernels and splits
32-column tiles across the Rayon pool. Reproduce the microbenchmarks with:

```bash
cargo run --release -p bitllm-quantization --example decode_matmul_bench
cargo run --release -p bitllm-quantization --example prefill_matmul_bench
```

## Runtime crate (`bitllm-runtime`)

Decoder-only transformer with architecture-specific knobs loaded from
HuggingFace JSON or GGUF:

- Architectures: Llama, Mistral, GPT-2, Phi, Gemma/Gemma2, Qwen2, Qwen3, BitNet, Custom
- Norms: RMSNorm (Llama-family) or LayerNorm (GPT-2, Phi); Gemma2 one-centered
  RMSNorm (`1 + w`) and optional post-FFN RMSNorm
- Positions: RoPE (half-split pairing) except GPT-2 / Phi learned positions
- Attention: multi-head with GQA; Gemma QK-norm; Gemma2 logit scale and
  attention / final logit softcaps; sliding-window attention when configured.
  Decode (`m = 1`) and causal prefill SDPA dispatch to AVX2+FMA Q·K dots and
  weighted V accumulation (FP32 and Q8 KV). Runtime detection falls back to
  scalar kernels; `BITTY_FORCE_SCALAR=1` keeps the scalar path. Softmax stays
  max-subtracted and reuses `fast_exp256` (including the overflow clamp).
- FFN: SiLU-gated SwiGLU, GELU-gated, squared-ReLU gated (`relu2(gate) * up`, BitNet), or plain GELU
- BitNet SubLN: extra RMSNorm immediately before `o_proj` (`attn_sub_norm`) and `down_proj` (`ffn_sub_norm`)
- KV-cache for autoregressive decode. Default storage is FP32
  `[batch, kv_heads, max_seq, head_dim]`. Optional Q8 (`Q8_0`-style) keeps
  the same token-major layout with `i8` payloads and one `f32` scale per
  32-dim block. Enable with `--kv-cache q8` or `--kv-q8` on `generate`,
  `serve`, and `bench`. Batched decode writes each sequence into its own
  cache slot at that sequence's `pos_i` and runs every linear projection as
  one `[B, k] × [k, n]` matmul.
- KV-cache prefix cache: an LRU of compact FP32/Q8 prefix snapshots keyed
  by token prefix. Prefill restores the longest match of length `L < n`
  and computes only the suffix. Enabled by default on `serve`/`generate`;
  disable with `--no-prefix-cache` or size with `--prefix-cache-mb`.
- Speculative decoding: `--draft-model` loads a vocab-compatible drafter
  (packed `.bittyq` mmap, GGUF, or SafeTensors); `--speculative-ngram`
  proposes continuations from trailing n-gram matches. The target verifies
  `K` draft tokens in one multi-token forward over the live KV cache.
  Greedy acceptance matches standard target decode; stochastic decoding
  uses Leviathan rejection sampling. Rejected tokens are discarded with
  O(1) KV `truncate` on both FP32 and Q8 caches. Prefix restore runs
  before the speculative loop.

`Model::quantize_with_config` (alias of `quantize_ternary_with_config`) replaces
each FP32 `TransformerLayer` with a `BitTransformerLayer` whose seven
projections (`q,k,v,o,up,gate,down`) are `BitLinear` packed weights. The same
path accepts ternary, Q4, and binary `QuantConfig`s. Embeddings, norms, and
(by default) `lm_head` stay FP32. `quantize_lm_head` optionally packs the
readout with per-neuron scales. Packed `.bittyq` files may instead store
embeddings and an untied `lm_head` as F16 or Q8 (`Q8_0`-style 32-dim block
scales). Those tables stay compressed in memory: lookup dequantizes one row,
and `lm_head` uses AVX-512, AVX2+F16C, or NEON dots (`BITTY_FORCE_SCALAR=1`
keeps the scalar path).

`--lm-head-quant auto|int8|f16|fp32` (or `BITTY_LM_HEAD_QUANT`) picks the
runtime readout. `int8` transcodes the head to Q8 and dots it against
block-quantized INT8 activations with `vpdpbusd`, `vpmaddubsw`, or `sdot`.
Tied models share that one table with token lookup, and the source mmap
pages are released during transcoding. `auto` uses `int8` when the FP32
table would be at least 512 MiB. Generation projects only the last prompt
row, and greedy decode fuses the projection with argmax.

Packed `.bittyq` files are written as `BITTYQNT1` version 3: the v2 tensor
kinds plus 64-byte alignment padding before every payload. `Model::load_quantized`
memory-maps the file and keeps packed `u8` weights and Q8 `i8` payloads as
zero-copy slices. Aligned little-endian F16/`f32` arrays are also mapped;
unaligned v1/v2 payloads fall back to an owned copy. Versions 1 and 2 still
load. Pass `--no-mmap` (or `"mmap": false` on `POST /v1/model`) for an eager
heap read. Do not mutate a checkpoint while a mapped model is alive.

The `bitllm serve` / `load_model` path loads FP32 weights from SafeTensors,
GGUF, or a built-in config, optionally restores a `BITTYQAT1` latent
checkpoint (`--latent`), then packs every layer. CLI knobs: `--quantize
ternary|q4|binary`, `--quant-group-size`, `--quant-bitnet`,
`--quant-zero-threshold`, `--quant-outlier-frac`, `--no-quant-a8`,
`--kv-cache fp32|q8`, `--kv-q8`, `--embed-dtype fp32|f16|q8`,
`--lm-head-dtype fp32|f16|q8`, `--lm-head-quant auto|int8|f16|fp32`, `--no-mmap`, `--prefix-cache-mb`,
`--no-prefix-cache`, `--max-batch-size`, `--chat-template auto|chatml|llama3|gemma|plain`,
`--draft-model`, `--speculative-ngram`, `--speculative-tokens`.

Continuous batching: `serve` admits queued requests into free KV slots up to
`--max-batch-size` (default 8), prefills with the prefix cache, and steps
every active sequence in one batched decode iteration. Finished, cancelled,
or disconnected requests free their slots immediately. Speculative decoding
runs when a drafter is configured and a single request is active; concurrent
batches fall back to regular batched decode.

Sampling: greedy, temperature, top-k, top-p.

Loaders: safetensors and GGUF, including Qwen bias tensors and tied embeddings.
HuggingFace BitNet (`model_type: "bitnet"`) packed `U8` weights use the
`transformers` layout `[out/4, in]`, 4 codes/byte, `{0,1,2}→{-1,0,+1}` along
the output axis, plus a scalar `weight_scale`. GGUF `TQ1_0` (type 34) and
`TQ2_0` (type 35) decode with the `ggml-quants.c` block math and load
directly into native packed ternary. `I2_S` (type 36) is accepted for
Microsoft `bitnet.cpp` GGUFs using the official x86 128/32 layout.
`bitllm convert` / `pull --quantize` preserve those ternary codes and scales
into `.bittyq` without an FP32 requant round-trip.

## Train crate (`bitllm-train`)

End-to-end STE-QAT (`crates/train/src/qat.rs`) trains the deployed quantized
graph as the student against a frozen FP32 teacher of the same model. Only
the seven latent projection weights per layer are updated; embeddings, norms,
and the head stay frozen.

- Losses: logit MSE, reverse KL, argmax-margin hinge, argmax-CE, and
  `KL + ce_mix · ArgmaxCE`
- Straight-through estimator through each quantizer (`∂Q/∂W ≜ 1`)
- Optimizers: SGD (library default), momentum, Adam, AdamW
- Ternary real-model harness defaults: BitNet mean-abs + zero threshold 0.5,
  Adam (`lr = 1e-3`). Q4 keeps the historical SGD recipe unless overridden.
- Checkpoint selection: eval-MSE, eval top-1, or hybrid (max top-1 among
  checkpoints whose eval-MSE stays within `mse_ratio` of the run best)
- `patience = 0` disables early stopping; a positive patience stops after
  that many non-improving evals. The best selected checkpoint is restored
  either way.
- The real-model harness (`benchmarks/src/real_qat.rs`) selects checkpoints
  on the same `LONG_PROMPT` tokens used for the deploy MSE / top-1 report.
  Set `QAT_EARLY_EVAL_LEN` to score a cheap held-out corpus prefix instead.

Ternary LoRA (`lora.rs`) trains packed low-rank adapters without FP32 shadow
weights.

QAT requires `sub_ln = false`: the FP32 teacher graph has no SubLN block.

## Distributed crate (`bitllm-distributed`)

Tensor parallelism primitives: partition a tensor along a dimension,
all-gather the shards, and reduce-sum partial results. `DeviceMesh` is the
logical multi-device topology. Execution is CPU-side today; ROCm GPU support
is behind the runtime `gpu` feature.

## Server crate (`bitllm-server`)

Axum HTTP server and `bitllm` CLI:

- `POST /v1/chat/completions` (JSON or SSE `stream: true`)
- `POST /v1/completions` (JSON or SSE `stream: true`)
- `GET /v1/models`
- `GET /health` (prefix-cache, continuous-batching, and speculative stats)

## Data Flow

```
Input Tokens
    ↓
Tokenizer (encode)
    ↓
Embedding Lookup
    ↓
Transformer Layers × N
  ├── Attention (with KV-cache)
  │     ├── Q/K/V projections  (FP32 Linear or packed BitLinear)
  │     ├── Scaled dot-product attention
  │     └── Output projection
  └── FFN
        ├── Gate / Up projections
        └── Down projection
    ↓
Final Norm
    ↓
LM Head (logits; FP32 unless quantize_lm_head)
    ↓
Sampler → Output Token
```
