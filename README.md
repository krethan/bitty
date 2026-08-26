# BitLLM

A highly optimized, open-source packed-ternary LLM inference engine written in Rust.

BitLLM dramatically reduces memory requirements for running large language models by supporting 2-bit packed ternary quantization ({-1, 0, +1} at 4 weights per byte), while maintaining inference quality through grouped scaling, outlier correction, and fused matmul kernels.

## Features

- **2-bit packed ternary quantization**: Weights encoded as sign + zero bits (2 bits/weight, 16× raw compression vs FP32), approaching the theoretical 1.58-bit ternary representation
- **Fused packed-ternary matrix multiplication**: Sign/zero mask + subset-sum LUT kernels operating directly on 2-bit packed data
- **INT8 activation quantization (W1A8)**: Per-token absmax activation scaling for integer accumulation
- **Grouped quantization**: Per-group scales to handle tensors with heterogeneous magnitude bands
- **Outlier channel correction**: Top-fraction weights kept exact in FP32 and corrected at matmul time
- **Transformer inference**: Full LLaMA/GPT-2 architecture support with KV-cache
- **OpenAI-compatible API server**: Drop-in replacement for `/v1/chat/completions`
- **Tensor parallelism**: Multi-device model partitioning
- **BPE tokenizer**: Built-in tokenization with special token support
- **Multiple sampling strategies**: Greedy, temperature, top-k, top-p
- **Broad model format support**: Loads safetensors and GGUF (F32/F16/BF16/INT8/INT4 weights are converted to F32 at load time)

## Quick Start

```bash
# Build the project
cargo build --release

# Run the inference server
cargo run --release --bin bitllm -- serve --host 0.0.0.0 --port 8080

# Run benchmarks
cargo run --release --bin bitllm -- bench --model tiny --iterations 100

# Run tests
cargo test --workspace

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

Load with packed ternary weights (fused sign/zero mask + LUT matmul at inference):

```bash
cargo run --release --bin bitllm -- serve \
  --safetensors model.safetensors \
  --config-json config.json \
  --quantize ternary
```

Embeddings, norms, and lm_head stay F32; attention/FFN projections are packed ternary.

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
