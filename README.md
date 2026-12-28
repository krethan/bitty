# BitLLM

A highly optimized, open-source packed-ternary LLM inference engine written in Rust.

BitLLM dramatically reduces memory requirements for running large language models by supporting 2-bit packed ternary quantization ({-1, 0, +1} at 4 weights per byte), while maintaining inference quality through grouped scaling, outlier correction, and fused matmul kernels.

## Features

- **2-bit packed ternary quantization**: Weights encoded as sign + zero bits (2 bits/weight, 16× raw compression vs FP32), approaching the theoretical 1.58-bit ternary representation
- **Fused packed-ternary matrix multiplication**: AVX-512, AVX2/FMA, and ARM NEON SIMD kernels (scalar LUT fallback) operating directly on 2-bit packed data
- **INT8 activation quantization (W1A8)**: Per-token absmax activation scaling for integer accumulation
- **Grouped quantization**: Per-group scales to handle tensors with heterogeneous magnitude bands
- **Outlier channel correction**: Top-fraction weights kept exact in FP32 and corrected at matmul time
- **Transformer inference**: Full LLaMA/GPT-2 architecture support with KV-cache
  (FP32 default, optional Q8 via `--kv-cache q8`), batched multi-sequence
  decode, prefix-cache reuse (`--prefix-cache-mb` / `--no-prefix-cache`),
  speculative decoding (`--draft-model` / `--speculative-ngram`),
  and AVX-512 / AVX2 / NEON attention kernels
- **OpenAI-compatible API server**: `/v1/chat/completions` and `/v1/completions`
  with SSE streaming, chat templates, and iteration-level continuous batching
- **Tensor parallelism**: Multi-device model partitioning
- **BPE tokenizer**: Built-in tokenization with special token support
- **Multiple sampling strategies**: Greedy, temperature, top-k, top-p
- **Broad model format support**: Loads safetensors (including sharded indexes), GGUF, and packed `.bittyq` v1–v3 (F32/F16/BF16/INT8/INT4 weights are converted to F32 at load time). Native HuggingFace BitNet b1.58 packed `U8` checkpoints and GGUF `TQ1_0`/`TQ2_0`/`I2_S` tensors load directly into packed ternary weights with the checkpoint scales preserved.
- **Hub pull + cache**: `bitllm pull <org/repo>` downloads HuggingFace models into `$BITTY_CACHE_DIR` (or `~/.cache/bitty/models`) with resume, token auth, and optional one-shot `--quantize`

## Quick Start

```bash
# Build the project
cargo build --release

# Run the inference server
cargo run --release --bin bitllm -- serve --host 0.0.0.0 --port 8080

# Pull a Hub model, optionally quantize, then bench / generate
cargo run --release --bin bitllm -- pull HuggingFaceTB/SmolLM2-135M-Instruct \
  --quantize ternary --embed-dtype q8
cargo run --release --bin bitllm -- bench --model HuggingFaceTB/SmolLM2-135M-Instruct
cargo run --release --bin bitllm -- generate \
  --model HuggingFaceTB/SmolLM2-135M-Instruct --prompt "Hello" --max-tokens 32

# Built-in synthetic bench
cargo run --release --bin bitllm -- bench --model tiny --iters 3

# Run tests
cargo test --workspace

# SIMD backend selection (default `auto`):
#   BITTY_SIMD_BACKEND=auto|scalar|avx2|avx512|avx512vnni|avx512bw|neon|neon-dotprod
#   BITTY_FORCE_SCALAR=1   # forces scalar; takes precedence
#   BITTY_ACT_QUANT=fp32|int8|auto   # default auto: INT8 decode, FP32 prefill/batch
#   bitllm bench --act-quant auto|int8|fp32   # CLI override
#   BITTY_LM_HEAD_QUANT=auto|int8|f16|fp32   # default auto: INT8 lm_head for large vocab tables
#   bitllm bench --lm-head-quant auto|int8|f16|fp32
# Unsupported overrides fall back to auto.

# Run the slow QAT suite (full 200-step end-to-end training, ~60s)
cargo test -p bitllm-train -- --ignored
```

## Architecture

BitLLM is organized as a Rust workspace with 9 crates:

| Crate | Purpose | Status |
|---|---|---|
| `bitllm-tensor` | Core tensor operations (F32 activations, ternary packed weights) | active |
| `bitllm-quantization` | Ternary quantization and fused matmul kernels | active |
| `bitllm-tokenizer` | BPE tokenizer and encoding/decoding | active |
| `bitllm-runtime` | Transformer model, attention, KV-cache, sampling | active |
| `bitllm-server` | OpenAI-compatible REST API server | active |
| `bitllm-distributed` | Tensor parallelism and multi-device support | active |
| `bitllm-train` | Ternary LoRA training (block-coordinate descent, 2-bit packed) | active |
| `bitllm-rocm` | ROCm GPU abstractions | experimental, `gpu` feature of `bitllm-runtime` |
| `bitllm-cognition` | Hyperdimensional computing primitives (far-context memory) | experimental, used by the benchmark harness |

The AMD RDNA3 ternary-attention kernel (`kernels/hip_tern/`, `crates/hip_tern/`) is
kept in the repo but decoupled from the workspace build until a HIP toolchain is
available.

## Quantization

| Scheme | Bits/weight | Compression vs FP32 | Notes |
|---|---|---|---|
| Ternary (absmax) | 2 | 16× | Sign + zero bits, 4 weights per byte |
| Ternary + outlier | 2 + outliers | ~15× | Top-fraction weights kept exact FP32 |
| Ternary grouped | 2 | 16× | Per-group absmax scales |

Export a packed quantized checkpoint once, then load it directly:

```bash
# Quantize SafeTensors / GGUF and write a BITTYQNT1 packed file
# Embeddings / lm_head default to FP32; pass --embed-dtype f16|q8 to compress them.
cargo run --release --bin bitllm -- quantize \
  --safetensors model.safetensors \
  --config-json config.json \
  --quantize ternary --quant-group-size 64 \
  --embed-dtype q8 \
  --output model.bittyq

# Load the packed file without --quantize or FP32 re-quantization.
# Packed loads memory-map the file by default; pass --no-mmap for an eager read.
cargo run --release --bin bitllm -- serve --model model.bittyq
cargo run --release --bin bitllm -- generate --model model.bittyq --prompt "Hello" --max-tokens 32

# Speculative decoding: draft-model or prompt-lookup n-gram.
# `--speculative-tokens` is the draft length K (default 4).
cargo run --release --bin bitllm -- generate --model model.bittyq \
  --draft-model draft.bittyq --speculative-tokens 4 --prompt "Hello" --max-tokens 32
cargo run --release --bin bitllm -- generate --model model.bittyq \
  --speculative-ngram --speculative-ngram-size 3 --speculative-tokens 4 \
  --prompt "Hello" --max-tokens 32
```

`--model` auto-detects packed `BITTYQNT1` checkpoints, GGUF, SafeTensors
files/directories, and cached Hub ids (`org/repo`). Existing `--safetensors` /
`--gguf` + `--quantize` flows are unchanged.

```bash
# Download into the local cache (override with --output / BITTY_CACHE_DIR)
bitllm pull HuggingFaceTB/SmolLM2-135M-Instruct
bitllm pull TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF --file tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
bitllm list

# Pull and write a ready-to-serve .bittyq in one step
bitllm pull HuggingFaceTB/SmolLM2-135M-Instruct \
  --quantize ternary --quant-group-size 64 --embed-dtype q8

# Standardized prefill / decode / batched / prefix-cache numbers
bitllm bench --model HuggingFaceTB/SmolLM2-135M-Instruct --quantize ternary \
  --prompt-len 128 --decode-len 64 --batch-sizes 1,4 --prefix-len 64
bitllm bench --model model.bittyq --json
```

Load with packed weights (fused kernels at inference). `--quantize` accepts
`ternary`, `q4`, or `binary` on SafeTensors, GGUF, and built-in configs:

```bash
# Grouped ternary (default group size 64, W1A8)
cargo run --release --bin bitllm -- serve \
  --safetensors model.safetensors \
  --config-json config.json \
  --quantize ternary

# BitNet b1.58 ternary (mean-abs scale, zero threshold 0.5)
cargo run --release --bin bitllm -- serve \
  --gguf model.gguf \
  --quantize ternary --quant-bitnet --quant-group-size 64

# Per-row grouped Q4
cargo run --release --bin bitllm -- serve \
  --safetensors model.safetensors \
  --config-json config.json \
  --quantize q4 --quant-group-size 64

# Restore a QAT latent checkpoint, then quantize for deploy
cargo run --release --bin bitllm -- serve \
  --safetensors model.safetensors \
  --config-json config.json \
  --latent qat.latent \
  --quantize q4 --no-quant-a8
```

Embeddings, norms, and lm_head stay F32; attention/FFN projections are packed.
`--quant-a8` is on by default; `--no-quant-a8` keeps the exact f32-activation kernels.

End-to-end prefill + KV-cache decode tokens/sec (synthetic shape, or a real checkpoint):

```bash
cargo run --release -p bitllm-runtime --example quantized_decode_bench
cargo run --release -p bitllm-runtime --example quantized_decode_bench -- --all-shapes
```

## API

BitLLM exposes an OpenAI-compatible API:

```bash
# Chat completions
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "temperature": 0.7
  }'

# Streaming chat completions (SSE)
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'

# Serve with continuous batching and an explicit chat template
cargo run --release --bin bitllm -- serve \
  --model model.bittyq \
  --max-batch-size 8 \
  --chat-template auto

# Text completions
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The capital of France is",
    "max_tokens": 64
  }'

# Health check
curl http://localhost:8080/health
```

## License

MIT
