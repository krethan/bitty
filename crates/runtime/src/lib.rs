pub mod attention;
pub mod bitlinear;
pub mod bittransformer;
pub mod checkpoint;
pub mod config;
pub mod continuous;
pub mod embed_quant;
pub mod gguf;
pub mod gguf_ternary;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hf_bitnet;
pub mod kv_cache;
pub mod layers;
pub mod lm_head;
pub mod loader;
pub mod model;
pub mod native_ternary;
pub mod prefix_cache;
pub mod quant;
pub mod record;
pub mod sampler;
pub mod scheduler;
pub mod sdpa;
pub mod speculative;

#[cfg(feature = "gpu")]
pub use gpu::GpuContext;

#[cfg(not(feature = "gpu"))]
#[derive(Debug, Clone)]
pub struct GpuContext {
    device_id: i32,
}

#[cfg(not(feature = "gpu"))]
impl GpuContext {
    pub fn new(device_id: i32) -> Result<Self, String> {
        let _ = device_id;
        Err("GPU support not compiled (enable `gpu` feature)".into())
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }
}

pub use attention::{attention_avx2_enabled, KvCacheDType};
pub use bitlinear::BitLinear;
pub use bitllm_quantization::{
    act_quant_mode, act_quant_name, set_act_quant_mode, simd_backend, simd_backend_name,
    use_int8_activations_for, with_act_quant_mode, ActQuantMode, QuantConfig, QuantScheme,
    ScaleMode, SimdBackend,
};
pub use bittransformer::{BitAttention, BitTransformerLayer};
pub use checkpoint::{
    is_gguf_file, is_packed_quantized_checkpoint, load_packed_mmap, peek_packed_header,
    PackedCheckpointHeader, PACKED_EXTENSION, PACKED_MAGIC, PACKED_PAYLOAD_ALIGN, PACKED_VERSION,
    PACKED_VERSION_V2, PACKED_VERSION_V3,
};
pub use config::{Activation, Architecture, ModelConfig, NormType};
pub use continuous::{
    CompletedSequence, ContinuousBatch, FinishReason, Request as ContinuousRequest, StreamEvent,
};
pub use embed_quant::{
    compressed_lm_head, embed_avx2_enabled, with_scalar_embed, CompressedMatrix, EmbedDType,
};
pub use kv_cache::{KvCache, KvCacheQuant, KvPrefixSnapshot};
pub use lm_head::{compressed_lm_head_argmax, compressed_lm_head_argmax_batch, LmHeadQuant};
pub use loader::{
    apply_weight_target, load_safetensors_archive_weights, load_safetensors_weights,
    map_weight_for_architecture, CustomWeightMapper, GemmaWeightMapper, Gpt2WeightMapper,
    LlamaWeightMapper, LoadingStats, MistralWeightMapper, PhiWeightMapper, QwenWeightMapper,
    SafeTensorsArchive, SafeTensorsLoader, ShardedSafeTensorsLoader, WeightMapper, WeightTarget,
};
pub use model::Model;
pub use native_ternary::{
    archive_has_hf_packed_bitnet, gguf_has_native_ternary, load_gguf_native_ternary,
    load_hf_bitnet_fp32, load_hf_bitnet_native,
};
pub use prefix_cache::{PrefixCache, PrefixCacheConfig, PrefixCacheStats};
pub use quant::{apply_deploy_quantization, QuantLoadSpec, LATENT_MAGIC};
pub use sampler::{Sampler, SamplingStrategy};
pub use speculative::{
    ngram_propose, residual_distribution, speculative_generate_greedy, stochastic_accept,
    DrafterKind, SpeculativeConfig, SpeculativeDecoder, SpeculativeStats, DEFAULT_NGRAM_SIZE,
    DEFAULT_SPECULATIVE_TOKENS,
};
