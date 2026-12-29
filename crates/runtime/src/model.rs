use crate::attention::{Attention, KvCache, KvCacheDType, RoPECache};
use crate::bitlinear::BitLinear;
use crate::bittransformer::BitTransformerLayer;
use crate::config::{Activation, ModelConfig};
use crate::embed_quant::{
    compressed_lm_head_tensor, empty_fp32_weight, CompressedMatrix, EmbedDType, SharedCompressed,
};
use crate::layers::{Embedding, Linear, RmsNorm};
use crate::lm_head::{
    compressed_lm_head_argmax, compressed_lm_head_argmax_batch, LmHeadQuant,
    AUTO_INT8_LM_HEAD_BYTES,
};
use crate::prefix_cache::{restore_prefix, PrefixCache, PrefixCacheConfig, PrefixCacheStats};
use crate::sampler::Sampler;
use crate::GpuContext;
use bitllm_quantization::QuantConfig;
use bitllm_tensor::{DType, Tensor};

pub struct TransformerLayer {
    pub attention: Attention,
    pub attn_norm: RmsNorm,
    pub ffn_up: Linear,
    pub ffn_gate: Linear,
    pub ffn_down: Linear,
    pub ffn_norm: RmsNorm,
    /// Gemma-2 post-attention RMSNorm, applied to the attention output before
    /// the residual add.
    pub post_attn_norm: Option<RmsNorm>,
    /// Gemma-2 post-feedforward RMSNorm, applied to the MLP output before the
    /// residual add.
    pub post_ffn_norm: Option<RmsNorm>,
    /// BitNet FFN SubLN, applied immediately before `down_proj`.
    pub ffn_sub_norm: Option<RmsNorm>,
    pub config: ModelConfig,
}

impl TransformerLayer {
    pub fn forward(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
    ) -> Tensor {
        self.forward_gpu(input, cache, layer_idx, 0, position, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slot: usize,
        position: usize,
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self.attention.forward_gpu_with_rope_cache(
            &normed, cache, layer_idx, slot, position, gpu, rope_cache,
        );
        let attn_out = self.post_attn(attn_out, gpu);

        #[cfg(feature = "gpu")]
        if let Some(ctx) = gpu {
            let h = ctx.add(input, &attn_out).unwrap_or_else(|e| {
                log::warn!("GPU add failed, falling back to CPU: {}", e);
                let mut h = input.clone();
                h.add_assign(&attn_out).unwrap();
                h
            });
            let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
            let ffn_out = ffn_forward(
                &self.config,
                &normed2,
                &self.ffn_up,
                &self.ffn_gate,
                &self.ffn_down,
                self.ffn_sub_norm.as_ref(),
                gpu,
            );
            let ffn_out = self.post_ffn(ffn_out, gpu);
            return ctx.add(&h, &ffn_out).unwrap_or_else(|e| {
                log::warn!("GPU add failed, falling back to CPU: {}", e);
                let mut h2 = h;
                h2.add_assign(&ffn_out).unwrap();
                h2
            });
        }
        let _ = gpu;

        let mut h = input.clone();
        h.add_assign(&attn_out).unwrap();
        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = ffn_forward(
            &self.config,
            &normed2,
            &self.ffn_up,
            &self.ffn_gate,
            &self.ffn_down,
            self.ffn_sub_norm.as_ref(),
            gpu,
        );
        let ffn_out = self.post_ffn(ffn_out, gpu);
        h.add_assign(&ffn_out).unwrap();
        h
    }

    /// Apply the Gemma-2 post-attention norm (if present) to the attention output.
    fn post_attn(&self, attn_out: Tensor, gpu: Option<&GpuContext>) -> Tensor {
        match &self.post_attn_norm {
            Some(n) => n.forward_gpu(&attn_out, gpu),
            None => attn_out,
        }
    }

    /// Apply the Gemma-2 post-feedforward norm (if present) to the MLP output.
    fn post_ffn(&self, ffn_out: Tensor, gpu: Option<&GpuContext>) -> Tensor {
        match &self.post_ffn_norm {
            Some(n) => n.forward_gpu(&ffn_out, gpu),
            None => ffn_out,
        }
    }

    /// Batched decode layer forward: `input` is `[batch, hidden_size]` with one
    /// current token per batch slot, RoPE'd and cached at `positions[b]`.
    pub fn forward_batch_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        positions: &[usize],
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self
            .attention
            .forward_batch_gpu(&normed, cache, layer_idx, positions, gpu, rope_cache);
        let attn_out = self.post_attn(attn_out, gpu);

        let mut h = input.clone();
        h.add_assign(&attn_out).unwrap();
        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = ffn_forward(
            &self.config,
            &normed2,
            &self.ffn_up,
            &self.ffn_gate,
            &self.ffn_down,
            self.ffn_sub_norm.as_ref(),
            gpu,
        );
        let ffn_out = self.post_ffn(ffn_out, gpu);
        h.add_assign(&ffn_out).unwrap();
        h
    }

    /// Batched decode into explicit cache slots with heterogeneous positions.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_slots_gpu(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        slots: &[usize],
        positions: &[usize],
        gpu: Option<&GpuContext>,
        rope_cache: Option<&RoPECache>,
    ) -> Tensor {
        let normed = self.attn_norm.forward_gpu(input, gpu);
        let attn_out = self
            .attention
            .forward_batch_slots_gpu(&normed, cache, layer_idx, slots, positions, gpu, rope_cache);
        let attn_out = self.post_attn(attn_out, gpu);

        let mut h = input.clone();
        h.add_assign(&attn_out).unwrap();
        let normed2 = self.ffn_norm.forward_gpu(&h, gpu);
        let ffn_out = ffn_forward(
            &self.config,
            &normed2,
            &self.ffn_up,
            &self.ffn_gate,
            &self.ffn_down,
            self.ffn_sub_norm.as_ref(),
            gpu,
        );
        let ffn_out = self.post_ffn(ffn_out, gpu);
        h.add_assign(&ffn_out).unwrap();
        h
    }

    /// FP32 forward that records each quantized projection's `(input, output)`
    /// pair into `recorder` for quantization-aware training. Mirrors the CPU
    /// path of [`TransformerLayer::forward_gpu`].
    pub fn forward_record(
        &self,
        input: &Tensor,
        cache: Option<&mut KvCache>,
        layer_idx: usize,
        position: usize,
        rope_cache: Option<&RoPECache>,
        recorder: &mut crate::record::ProjectionRecorder,
    ) -> Tensor {
        use crate::record::ProjectionKind;

        let normed = self.attn_norm.forward(input);
        let attn_out = self
            .attention
            .forward_record(&normed, cache, layer_idx, position, rope_cache, recorder);
        let attn_out = self.post_attn(attn_out, None);

        let mut h = input.clone();
        h.add_assign(&attn_out).unwrap();
        let normed2 = self.ffn_norm.forward(&h);
        let (activated, up, gate) =
            ffn_record_activations(&self.config, &normed2, &self.ffn_up, &self.ffn_gate);
        let activated = match &self.ffn_sub_norm {
            Some(n) => n.forward(&activated),
            None => activated,
        };
        let mut ffn_out = self.ffn_down.forward(&activated);

        let mut samples = vec![
            (ProjectionKind::Up, &normed2, &up),
            (ProjectionKind::Down, &activated, &ffn_out),
        ];
        if let Some(gate) = &gate {
            samples.insert(1, (ProjectionKind::Gate, &normed2, gate));
        }
        for (kind, input, target) in samples {
            recorder.push(crate::record::ProjectionSample {
                layer: layer_idx,
                kind,
                input: input.clone(),
                target: target.clone(),
            });
        }

        if let Some(post) = &self.post_ffn_norm {
            ffn_out = post.forward(&ffn_out);
        }
        h.add_assign(&ffn_out).unwrap();
        h
    }

    /// Helper to create a dummy transformer layer for testing.
    pub fn new_dummy(config: &ModelConfig) -> Self {
        create_dummy_layer(config)
    }
}

pub struct Model {
    pub config: ModelConfig,
    pub embedding: Embedding,
    /// Learned positional embeddings (GPT-2 `wpe`, Phi `wpe`), indexed by
    /// absolute position. `None` for RoPE-based models.
    pub pos_embedding: Option<Tensor>,
    /// FP32 transformer layers (used when `bit_layers` is None).
    pub layers: Vec<TransformerLayer>,
    /// When set, inference runs through fused packed-ternary BitLinear layers.
    pub bit_layers: Option<Vec<BitTransformerLayer>>,
    /// When set, the lm_head readout runs through a fused packed BitLinear
    /// (ternary or binary) instead of FP32. Quantized alongside `bit_layers`.
    pub lm_head_q: Option<BitLinear>,
    /// F16 or Q8 `lm_head` kept compressed at runtime. Tied models share the
    /// embedding table (`Arc`). `None` means the FP32 [`Self::lm_head`] path.
    pub lm_head_c: Option<SharedCompressed>,
    pub norm: RmsNorm,
    pub lm_head: Linear,
    pub cache: Option<KvCache>,
    /// FP32 (default) or Q8 KV-cache storage. Applied whenever the cache is
    /// rebuilt (`ensure_cache_batch`, `set_kv_cache_dtype`).
    pub kv_cache_dtype: KvCacheDType,
    /// Optional KV-cache prefix cache. `None` disables prefix reuse.
    pub prefix_cache: Option<PrefixCache>,
    pub rope_cache: Option<RoPECache>,
    #[cfg(feature = "gpu")]
    pub gpu: Option<GpuContext>,
}

impl Model {
    pub fn new(config: ModelConfig) -> Self {
        let embedding = Embedding::new(
            Tensor::zeros(&[config.vocab_size, config.hidden_size], DType::F32),
            config.vocab_size,
            config.hidden_size,
        );

        let pos_embedding = config
            .position_embeddings
            .map(|max_pos| Tensor::zeros(&[max_pos, config.hidden_size], DType::F32));

        let norm = make_norm(&config);

        let lm_head = Linear::new(
            Tensor::zeros(&[config.vocab_size, config.hidden_size], DType::F32),
            None,
        );

        let layers = (0..config.num_layers)
            .map(|_| create_dummy_layer(&config))
            .collect();

        Self::from_parts(
            config,
            embedding,
            pos_embedding,
            layers,
            None,
            norm,
            lm_head,
        )
    }

    /// Allocate embeddings, norms, cache, and an empty packed-layer slot
    /// without constructing dummy FP32 transformer layers. Used when loading a
    /// packed quantized checkpoint so startup does not pay for weights that
    /// would immediately be discarded.
    pub fn quantized_shell(config: ModelConfig) -> Self {
        let embedding = Embedding::new(empty_fp32_weight(), config.vocab_size, config.hidden_size);
        let pos_embedding = config
            .position_embeddings
            .map(|max_pos| Tensor::zeros(&[max_pos, config.hidden_size], DType::F32));
        let norm = make_norm(&config);
        let lm_head = Linear::new(empty_fp32_weight(), None);
        Self::from_parts(
            config,
            embedding,
            pos_embedding,
            Vec::new(),
            Some(Vec::new()),
            norm,
            lm_head,
        )
    }

    fn from_parts(
        config: ModelConfig,
        embedding: Embedding,
        pos_embedding: Option<Tensor>,
        layers: Vec<TransformerLayer>,
        bit_layers: Option<Vec<BitTransformerLayer>>,
        norm: RmsNorm,
        lm_head: Linear,
    ) -> Self {
        let cache = Some(KvCache::with_dtype(
            config.num_layers,
            1,
            config.max_seq_len,
            config.num_kv_heads(),
            config.head_dim(),
            KvCacheDType::Fp32,
        ));

        let rope_cache = if config.use_rope {
            Some(RoPECache::from_config(&config))
        } else {
            None
        };

        Self {
            config,
            embedding,
            pos_embedding,
            layers,
            bit_layers,
            lm_head_q: None,
            lm_head_c: None,
            norm,
            lm_head,
            cache,
            kv_cache_dtype: KvCacheDType::Fp32,
            prefix_cache: None,
            rope_cache,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Deep-copy all weights into a fresh model sharing no tensor storage with
    /// `self`. Used to hold a FROZEN teacher during distillation checks (the
    /// training model's projection weights must not drift the teacher).
    pub fn deep_clone(&self) -> Model {
        let clone_linear = |l: &Linear| Linear::new(l.weight.clone(), l.bias.clone());
        let clone_norm = |n: &RmsNorm| RmsNorm {
            weight: n.weight.clone(),
            bias: n.bias.clone(),
            eps: n.eps,
            kind: n.kind,
            one_centered: n.one_centered,
        };
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let attn = l.attention.clone_frozen();
                let cfg = l.config.clone();
                TransformerLayer {
                    attention: attn,
                    attn_norm: clone_norm(&l.attn_norm),
                    ffn_up: clone_linear(&l.ffn_up),
                    ffn_gate: clone_linear(&l.ffn_gate),
                    ffn_down: clone_linear(&l.ffn_down),
                    ffn_norm: clone_norm(&l.ffn_norm),
                    post_attn_norm: l.post_attn_norm.as_ref().map(clone_norm),
                    post_ffn_norm: l.post_ffn_norm.as_ref().map(clone_norm),
                    ffn_sub_norm: l.ffn_sub_norm.as_ref().map(clone_norm),
                    config: cfg,
                }
            })
            .collect();
        let embedding = if let Some(ref table) = self.embedding.compressed {
            Embedding::from_compressed(table.clone())
        } else {
            Embedding::new(
                self.embedding.weight.clone(),
                self.embedding.vocab_size,
                self.embedding.embed_dim,
            )
        };
        let norm = clone_norm(&self.norm);
        let lm_head = clone_linear(&self.lm_head);
        let cache = self.cache.clone();
        let rope_cache = self.rope_cache.clone();
        Model {
            config: self.config.clone(),
            embedding,
            pos_embedding: self.pos_embedding.clone(),
            layers,
            bit_layers: None,
            lm_head_q: None,
            lm_head_c: self.lm_head_c.clone(),
            norm,
            lm_head,
            cache,
            kv_cache_dtype: self.kv_cache_dtype,
            prefix_cache: None,
            rope_cache,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Convert all transformer layers to packed ternary BitLinear weights.
    /// Embeddings, norms, and lm_head stay F32 (call
    /// [`quantize_lm_head`](Self::quantize_lm_head) to also quantize the head).
    /// FP32 linear weights are dropped.
    ///
    /// Uses per-group ternary scales ([`Self::DEFAULT_GROUP_SIZE`]) along the
    /// reduction dim rather than a single global scale: channel blocks with
    /// very different magnitudes keep their own scale, which materially
    /// reduces quantization error for negligible kernel cost.
    pub fn quantize_ternary(&mut self) {
        self.quantize_ternary_with_config(&QuantConfig::ternary_grouped(Self::DEFAULT_GROUP_SIZE));
    }

    /// Default per-group scale block size used by [`quantize_ternary`]. Must be
    /// a multiple of 4 so packed weight bytes are never split. A block of 64
    /// rows balances quantization fidelity (per-block scales) against scale
    /// metadata size; it is the sweet spot for hidden/FFN dims divisible by 64.
    pub const DEFAULT_GROUP_SIZE: usize = 64;

    /// Like [`quantize_ternary`], with an explicit quantization config (e.g.
    /// outlier channels via [`QuantConfig::ternary_with_outliers`], Q4 via
    /// [`QuantConfig::q4_grouped`], or BitNet via [`QuantConfig::ternary_bitnet`]).
    /// Prefer [`Self::quantize_with_config`] at deploy time; this name is kept
    /// for existing QAT / benchmark callers.
    pub fn quantize_ternary_with_config(&mut self, config: &QuantConfig) {
        self.bit_layers = Some(
            self.layers
                .iter()
                .map(|layer| BitTransformerLayer::from_fp32_layer_q(layer, config))
                .collect(),
        );
        self.layers.clear();
        self.invalidate_prefix_cache();
    }

    /// Quantize the lm_head readout into a packed BitLinear using `config`,
    /// in addition to the transformer layers. Off by default so the FP32 head
    /// (kept exact for QAT teacher compatibility) is preserved; call this after
    /// [`quantize_ternary`]/[`quantize_ternary_with_config`]/[`quantize_binary`]
    /// to also accelerate the final readout for pure inference.
    ///
    /// The head uses **per-neuron** scales (one per output logit) rather than a
    /// global/grouped scale, since the `[vocab, hidden]` readout has large
    /// per-logit magnitude variation that a shared scale cannot represent.
    pub fn quantize_lm_head(&mut self, config: &QuantConfig) {
        self.lm_head_q = Some(BitLinear::from_linear_per_neuron(&self.lm_head, config));
        self.invalidate_prefix_cache();
    }

    /// Like [`quantize_ternary`], keeping the top `outlier_frac` fraction of
    /// weights per layer exact.
    pub fn quantize_ternary_outliers(&mut self, outlier_frac: f64) {
        self.quantize_ternary_with_config(&QuantConfig::ternary_with_outliers(outlier_frac));
    }

    /// Like [`quantize_ternary_a8`], also enabling per-token int8 activation
    /// quantization on every packed projection.
    pub fn quantize_ternary_outliers_a8(&mut self, outlier_frac: f64) {
        self.quantize_ternary_outliers(outlier_frac);
        self.enable_a8();
    }

    /// Like [`quantize_ternary`], using per-group ternary scales along the
    /// reduction dim. `group_size` must be a multiple of 8.
    pub fn quantize_ternary_grouped(&mut self, group_size: usize) {
        self.quantize_ternary_with_config(&QuantConfig::ternary_grouped(group_size));
    }

    /// Like [`quantize_ternary_grouped`], also enabling per-token int8
    /// activation quantization on every packed projection.
    pub fn quantize_ternary_grouped_a8(&mut self, group_size: usize) {
        self.quantize_ternary_grouped(group_size);
        self.enable_a8();
    }

    /// Convert all transformer layers to 1-bit binary (W1A1) BitLinear weights.
    /// Weights are packed 1 bit/weight (sign only), 32× compression vs FP32.
    /// Activations are also binarized via sign at inference time.
    pub fn quantize_binary(&mut self) {
        self.quantize_ternary_with_config(&QuantConfig::binary());
    }

    /// Like [`quantize_ternary`], but also enables per-token int8 activation
    /// quantization (W1A8) on every packed projection.
    ///
    /// W1A8 is now the default quantized path, so this is a no-op kept for
    /// backwards compatibility and explicitness.
    pub fn quantize_ternary_a8(&mut self) {
        self.quantize_ternary();
        self.enable_a8();
    }

    pub fn enable_a8(&mut self) {
        if let Some(ref mut bit_layers) = self.bit_layers {
            for layer in bit_layers.iter_mut() {
                layer.attention.q_proj.a8 = true;
                layer.attention.k_proj.a8 = true;
                layer.attention.v_proj.a8 = true;
                layer.attention.o_proj.a8 = true;
                layer.ffn_up.a8 = true;
                layer.ffn_gate.a8 = true;
                layer.ffn_down.a8 = true;
            }
        }
        if let Some(ref mut head) = self.lm_head_q {
            head.a8 = true;
        }
    }

    pub fn is_ternary(&self) -> bool {
        self.is_quantized()
    }

    /// Tie word embeddings: share the embedding table with `lm_head`.
    /// Used by models like LLaMA-2 (7B), Gemma, BitNet, and T5 where the
    /// embedding and output projection share weights.
    ///
    /// Compressed F16/Q8 tables are shared (`Arc`). FP32 tables are also
    /// shared: `lm_head.weight` is left empty and [`Self::head_logits`] reads
    /// the embedding matrix, avoiding a second `[vocab, hidden]` copy.
    pub fn tie_embeddings(&mut self) {
        if let Some(ref table) = self.embedding.compressed {
            self.lm_head_c = Some(table.clone());
            self.lm_head.weight = empty_fp32_weight();
        } else {
            self.lm_head_c = None;
            self.lm_head.weight = empty_fp32_weight();
        }
    }

    /// FP32 `lm_head` table, falling back to tied embeddings when the head
    /// weight was left empty by [`Self::tie_embeddings`].
    pub fn fp32_lm_head_weight(&self) -> &Tensor {
        if self.lm_head.weight.num_elements() == 0
            && self.embedding.compressed.is_none()
            && self.embedding.weight.num_elements() > 0
        {
            &self.embedding.weight
        } else {
            &self.lm_head.weight
        }
    }

    /// FP32 bytes of the embedding / tied `lm_head` tables currently resident.
    pub fn embed_lm_head_nbytes(&self) -> usize {
        let embed = self.embedding.nbytes();
        let head = if let Some(ref table) = self.lm_head_c {
            let tied = self
                .embedding
                .compressed
                .as_ref()
                .is_some_and(|e| std::sync::Arc::ptr_eq(e, table));
            if tied {
                0
            } else {
                table.nbytes()
            }
        } else if self.lm_head.weight.num_elements() == 0 {
            0
        } else {
            self.lm_head.weight.nbytes()
        };
        embed + head
    }

    /// Compress large FP32 embedding / `lm_head` tables to F16. Tables smaller
    /// than `min_fp32_bytes` stay FP32 so tiny checkpoints keep exact weights.
    pub fn compact_large_embeddings(&mut self, min_fp32_bytes: usize) -> Result<(), String> {
        if self.embedding.compressed.is_some() {
            return Ok(());
        }
        if self.embedding.nbytes() < min_fp32_bytes {
            return Ok(());
        }
        self.compress_embed_lm_head(EmbedDType::F16, EmbedDType::F16)
    }

    /// Compress token embeddings and `lm_head` to F16 or Q8, dropping the
    /// FP32 tables. Tied models store one shared compressed table.
    ///
    /// A ternary/Q4 `lm_head_q` is left unchanged; only embeddings compress.
    pub fn compress_embed_lm_head(
        &mut self,
        embed_dtype: EmbedDType,
        lm_head_dtype: EmbedDType,
    ) -> Result<(), String> {
        if self.lm_head_q.is_some() && lm_head_dtype != EmbedDType::Fp32 {
            return Err(
                "cannot compress lm_head to f16/q8 when a packed ternary/Q4 lm_head is present"
                    .to_string(),
            );
        }
        let tied = self.config.tie_word_embeddings;
        let head_dtype = if tied { embed_dtype } else { lm_head_dtype };
        self.invalidate_prefix_cache();

        if embed_dtype != EmbedDType::Fp32 {
            self.embedding.compress(embed_dtype);
        }

        if self.lm_head_q.is_some() {
            return Ok(());
        }

        if tied {
            self.tie_embeddings();
            return Ok(());
        }

        if head_dtype != EmbedDType::Fp32 {
            if self.lm_head_c.is_some() {
                return Ok(());
            }
            let w = &self.lm_head.weight;
            if w.shape() != [self.config.vocab_size, self.config.hidden_size] {
                return Err(format!(
                    "lm_head weight shape {:?} != [{}, {}]",
                    w.shape(),
                    self.config.vocab_size,
                    self.config.hidden_size
                ));
            }
            let table = CompressedMatrix::from_f32(
                w.as_f32_slice(),
                self.config.vocab_size,
                self.config.hidden_size,
                head_dtype,
            );
            self.lm_head_c = Some(std::sync::Arc::new(table));
            self.lm_head.weight = empty_fp32_weight();
        }
        Ok(())
    }

    /// Dtype of the token embedding table.
    pub fn embed_dtype(&self) -> EmbedDType {
        self.embedding.dtype()
    }

    /// Dtype of the `lm_head` readout (FP32, F16, Q8, or packed BitLinear).
    pub fn lm_head_dtype(&self) -> EmbedDType {
        if let Some(ref table) = self.lm_head_c {
            table.dtype
        } else {
            EmbedDType::Fp32
        }
    }

    /// Gemma / Gemma-2 multiply token embeddings by `sqrt(hidden_size)`.
    fn scale_embeddings_inplace(&self, hidden: &mut Tensor) {
        let scale = self.config.embed_scale_value();
        if (scale - 1.0).abs() < 1e-12 {
            return;
        }
        for x in hidden.as_f32_slice_mut() {
            *x *= scale;
        }
    }

    /// Add learned position embeddings (GPT-2/Phi `wpe`) in place, for a
    /// contiguous sequence of rows starting at absolute `pos`. No-op for
    /// RoPE-based models (`pos_embedding` is `None`).
    fn add_position_embedding_inplace(&self, hidden: &mut Tensor, pos: usize) {
        if let Some(ref pe) = self.pos_embedding {
            let hidden_size = self.config.hidden_size;
            let max_pos = self.config.position_embeddings.unwrap_or(0);
            let rows = hidden.shape()[0];
            let h = hidden.as_f32_slice_mut();
            let p = pe.as_f32_slice();
            for r in 0..rows {
                let src = (pos + r).min(max_pos.saturating_sub(1));
                let base = r * hidden_size;
                let pbase = src * hidden_size;
                for j in 0..hidden_size {
                    h[base + j] += p[pbase + j];
                }
            }
        }
    }

    /// Add learned position embeddings in place for a batch of tokens, where
    /// `positions[b]` is the absolute position of token `b`. No-op for
    /// RoPE-based models.
    fn add_position_embedding_batch_inplace(&self, hidden: &mut Tensor, positions: &[usize]) {
        if let Some(ref pe) = self.pos_embedding {
            let hidden_size = self.config.hidden_size;
            let max_pos = self.config.position_embeddings.unwrap_or(0);
            let h = hidden.as_f32_slice_mut();
            let p = pe.as_f32_slice();
            for (r, &pos) in positions.iter().enumerate() {
                let src = pos.min(max_pos.saturating_sub(1));
                let base = r * hidden_size;
                let pbase = src * hidden_size;
                for j in 0..hidden_size {
                    h[base + j] += p[pbase + j];
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub fn set_gpu(&mut self, ctx: GpuContext) {
        self.gpu = Some(ctx);
    }

    pub fn forward(&mut self, token_ids: &[u32]) -> Tensor {
        self.forward_gpu(token_ids, None)
    }

    pub fn forward_gpu(&mut self, token_ids: &[u32], gpu: Option<&GpuContext>) -> Tensor {
        self.forward_slot(token_ids, 0, gpu)
    }

    /// Forward a sequence of tokens into a specific cache slot. The model's
    /// cache must have been sized for at least `slot + 1` batch entries.
    pub fn forward_slot(
        &mut self,
        token_ids: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        let normed = self.forward_normed(token_ids, slot, gpu);
        let mut logits = self.head_logits(&normed, gpu);
        self.apply_final_softcap(&mut logits);
        logits
    }

    /// Project normalized hidden states through `lm_head` (packed, F16/Q8, or
    /// FP32). Exposed for microbenchmarks of the readout.
    pub fn lm_head_logits(&self, normed: &Tensor) -> Tensor {
        self.head_logits(normed, None)
    }

    /// Run the language-model head on the (already normalized) hidden states.
    /// Uses the quantified `lm_head_q` readout when present, else a compressed
    /// F16/Q8 head, else the FP32 head.
    fn head_logits(&self, normed: &Tensor, gpu: Option<&GpuContext>) -> Tensor {
        if let Some(ref head) = self.lm_head_q {
            head.forward(normed)
        } else if let Some(ref table) = self.lm_head_c {
            compressed_lm_head_tensor(normed, table, self.lm_head.bias.as_ref())
        } else if self.lm_head.weight.num_elements() == 0 {
            self.lm_head
                .forward_with_weight(normed, self.fp32_lm_head_weight())
        } else {
            self.lm_head.forward_gpu(normed, gpu)
        }
    }

    /// Select the runtime `lm_head` storage and kernel path.
    ///
    /// `int8` stores the head as Q8 and dots it against INT8 activations.
    /// Tied models transcode the single shared table, so token lookup reads
    /// the same storage and no second copy is kept. Untied models only change
    /// the head. `auto` picks `int8` for large tables on quantized models and
    /// otherwise leaves the head as loaded. A packed ternary/Q4 `lm_head_q`
    /// is never replaced.
    /// Prepack all ternary `BitLinear` weights into the host CPU's cache-friendly
    /// LUT format and release their raw packed buffers so peak RSS does not double.
    /// Skipped when `BITTY_TERNARY_KERNEL=int8`.
    pub fn prepare_lut_weights(&mut self) {
        if !bitllm_quantization::lut_kernel_enabled() {
            return;
        }
        if let Some(ref mut layers) = self.bit_layers {
            for layer in layers.iter_mut() {
                layer.attention.q_proj.weight_q.prepack_lut();
                layer.attention.k_proj.weight_q.prepack_lut();
                layer.attention.v_proj.weight_q.prepack_lut();
                layer.attention.o_proj.weight_q.prepack_lut();
                layer.ffn_up.weight_q.prepack_lut();
                layer.ffn_gate.weight_q.prepack_lut();
                layer.ffn_down.weight_q.prepack_lut();
            }
        }
        if let Some(ref mut head) = self.lm_head_q {
            head.weight_q.prepack_lut();
        }
    }

    pub fn apply_lm_head_quant(&mut self, mode: LmHeadQuant) -> Result<(), String> {
        self.prepare_lut_weights();
        if self.lm_head_q.is_some() {
            return Ok(());
        }
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        let target = match mode {
            LmHeadQuant::Auto => {
                let fp32_bytes = vocab.saturating_mul(hidden).saturating_mul(4);
                if !self.is_quantized() || fp32_bytes < AUTO_INT8_LM_HEAD_BYTES {
                    return Ok(());
                }
                EmbedDType::Q4
            }
            LmHeadQuant::Q4 => EmbedDType::Q4,
            LmHeadQuant::Int8 => EmbedDType::Q8,
            LmHeadQuant::F16 => EmbedDType::F16,
            LmHeadQuant::Fp32 => EmbedDType::Fp32,
        };
        let tied = match (&self.lm_head_c, &self.embedding.compressed) {
            (Some(h), Some(e)) => std::sync::Arc::ptr_eq(h, e),
            (None, None) => self.lm_head.weight.num_elements() == 0,
            _ => false,
        };
        let current = self.lm_head_dtype();
        self.invalidate_prefix_cache();

        if target == EmbedDType::Fp32 {
            if let Some(table) = self.lm_head_c.take() {
                let data = table.to_f32_vec();
                let weight = Tensor::from_slice(&data, &[vocab, hidden]);
                drop(data);
                if tied {
                    self.embedding = Embedding::new(weight, vocab, hidden);
                } else {
                    self.lm_head.weight = weight;
                }
            }
            return Ok(());
        }

        let int8 = matches!(target, EmbedDType::Q8 | EmbedDType::Q4);
        if current == target {
            if let Some(table) = self.lm_head_c.as_ref() {
                table.set_int8_acts(int8);
            }
            return Ok(());
        }
        let keep_mapped_embed = tied
            && target == EmbedDType::Q4
            && self
                .lm_head_c
                .as_ref()
                .is_some_and(|t| t.payload_is_mapped());
        let table = if let Some(old) = self.lm_head_c.take() {
            if tied && !keep_mapped_embed {
                self.embedding.compressed = None;
            }
            old.transcode(target).with_int8_acts(int8)
        } else {
            let w = self.fp32_lm_head_weight();
            if w.shape() != [vocab, hidden] {
                return Err(format!(
                    "lm_head weight shape {:?} != [{vocab}, {hidden}]",
                    w.shape()
                ));
            }
            let t = CompressedMatrix::from_f32_parallel(w.as_f32_slice(), vocab, hidden, target);
            self.lm_head.weight = empty_fp32_weight();
            t.with_int8_acts(int8)
        };
        let table = std::sync::Arc::new(table);
        if tied && !keep_mapped_embed {
            self.embedding = Embedding::from_compressed(table.clone());
        }
        self.lm_head_c = Some(table);
        Ok(())
    }

    /// True when the `lm_head` uses the INT8-activation integer dot path.
    pub fn lm_head_int8_acts(&self) -> bool {
        self.lm_head_c.as_ref().is_some_and(|t| t.int8_acts())
    }

    /// Greedy next token for one normalized hidden row, fusing the
    /// `lm_head` projection with argmax when the head is compressed.
    pub fn lm_head_argmax(&self, normed: &[f32]) -> u32 {
        if self.lm_head_q.is_none() {
            if let Some(ref table) = self.lm_head_c {
                let bias = self.lm_head.bias.as_ref().map(|b| b.as_f32_slice());
                return compressed_lm_head_argmax(
                    normed,
                    table,
                    bias,
                    self.config.final_logit_softcap(),
                );
            }
        }
        let h = Tensor::from_slice(normed, &[1, normed.len()]);
        let mut logits = self.head_logits(&h, None);
        self.apply_final_softcap(&mut logits);
        crate::sampler::argmax(logits.as_f32_slice())
    }

    /// Forward `token_ids` and return the greedy next token after the last
    /// one, projecting only that row through `lm_head`.
    pub fn forward_greedy(&mut self, token_ids: &[u32]) -> u32 {
        let normed = self.forward_normed(token_ids, 0, None);
        let k = self.config.hidden_size;
        let rows = normed.shape()[0];
        self.lm_head_argmax(&normed.as_f32_slice()[(rows - 1) * k..rows * k])
    }

    /// Forward `token_ids` into `slot` and return `[1, vocab]` logits for the
    /// last token only.
    pub fn forward_last_logits(
        &mut self,
        token_ids: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        let normed = self.forward_normed(token_ids, slot, gpu);
        let mut logits = self.last_head_logits(&normed, gpu);
        self.apply_final_softcap(&mut logits);
        logits
    }

    fn last_head_logits(&self, normed: &Tensor, gpu: Option<&GpuContext>) -> Tensor {
        let rows = normed.shape()[0];
        if rows <= 1 || normed.is_gpu() {
            return self.head_logits(normed, gpu);
        }
        let k = self.config.hidden_size;
        let last = Tensor::from_slice(&normed.as_f32_slice()[(rows - 1) * k..rows * k], &[1, k]);
        self.head_logits(&last, gpu)
    }

    /// Sample the token following the last row of `normed`.
    fn sample_last(&self, normed: &Tensor, sampler: &Sampler, gpu: Option<&GpuContext>) -> u32 {
        if sampler.is_greedy() && self.fused_greedy_ok(normed) {
            let k = self.config.hidden_size;
            let rows = normed.shape()[0];
            return self.lm_head_argmax(&normed.as_f32_slice()[(rows - 1) * k..rows * k]);
        }
        let mut logits = self.last_head_logits(normed, gpu);
        self.apply_final_softcap(&mut logits);
        let last = logits.shape()[0] - 1;
        self.logits_to_token(&logits, last, sampler)
    }

    fn fused_greedy_ok(&self, normed: &Tensor) -> bool {
        self.lm_head_q.is_none() && self.lm_head_c.is_some() && !normed.is_gpu()
    }

    /// Gemma-2 final logit soft-capping: `cap * tanh(logit / cap)`.
    fn apply_final_softcap(&self, logits: &mut Tensor) {
        let cap = self.config.final_logit_softcap();
        if cap <= 0.0 {
            return;
        }
        for s in logits.as_f32_slice_mut().iter_mut() {
            *s = cap * (*s / cap).tanh();
        }
    }

    /// Like `forward_slot`, but returns the post-RMSNorm hidden states (the
    /// `lm_head` input) instead of the logits. Exposes the readout input so
    /// probes/trainers can evaluate the head on the actual hidden states.
    pub fn forward_hidden(
        &mut self,
        token_ids: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        self.forward_normed(token_ids, slot, gpu)
    }

    /// Like `forward_hidden`, but records each quantized projection's
    /// `(input, fp32 output)` pair into `recorder` (QAT teacher pass). Runs the
    /// FP32 transformer layers; only meaningful before quantization.
    pub fn forward_record(
        &mut self,
        token_ids: &[u32],
        recorder: &mut crate::record::ProjectionRecorder,
    ) -> Tensor {
        let seq_len = token_ids.len();
        let pos = self.cache.as_ref().map_or(0, |c| c.seq_len(0));
        if let Some(ref mut cache) = self.cache {
            cache.reserve(0, pos, seq_len);
        }

        let mut hidden = self.embedding.forward(token_ids);
        self.scale_embeddings_inplace(&mut hidden);
        self.add_position_embedding_inplace(&mut hidden, pos);
        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_record(
                &hidden,
                self.cache.as_mut(),
                i,
                pos,
                self.rope_cache.as_ref(),
                recorder,
            );
        }
        self.norm.forward(&hidden)
    }

    fn forward_normed(
        &mut self,
        token_ids: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        let seq_len = token_ids.len();
        let pos = self.cache.as_ref().map_or(0, |c| c.seq_len(slot));

        // Mark the positions being written as populated before the layer loop
        // so attention sees the full range.
        if let Some(ref mut cache) = self.cache {
            cache.reserve(slot, pos, seq_len);
        }

        let mut hidden = self.embedding.forward(token_ids);
        self.scale_embeddings_inplace(&mut hidden);
        self.add_position_embedding_inplace(&mut hidden, pos);

        if seq_len == 1 && gpu.is_none() {
            if let Some(ref bit_layers) = self.bit_layers {
                let h_dim = hidden.shape()[1];
                let mut cur = hidden.as_f32_slice().to_vec();
                let mut next = vec![0.0f32; h_dim];
                if let Some(ref mut cache) = self.cache {
                    for (i, layer) in bit_layers.iter().enumerate() {
                        layer.forward_single_token_slices(
                            &cur,
                            &mut next,
                            Some(cache),
                            i,
                            slot,
                            pos,
                            self.rope_cache.as_ref(),
                        );
                        std::mem::swap(&mut cur, &mut next);
                    }
                } else {
                    for (i, layer) in bit_layers.iter().enumerate() {
                        layer.forward_single_token_slices(
                            &cur,
                            &mut next,
                            None,
                            i,
                            slot,
                            pos,
                            self.rope_cache.as_ref(),
                        );
                        std::mem::swap(&mut cur, &mut next);
                    }
                }
                self.norm.forward_slice(&cur, &mut next, 1, h_dim);
                return Tensor::from_slice(&next, &[1, h_dim]);
            }
        }

        if let Some(ref mut cache) = self.cache {
            if let Some(ref bit_layers) = self.bit_layers {
                for (i, layer) in bit_layers.iter().enumerate() {
                    hidden = layer.forward_gpu(
                        &hidden,
                        Some(cache),
                        i,
                        slot,
                        pos,
                        gpu,
                        self.rope_cache.as_ref(),
                    );
                }
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    hidden = layer.forward_gpu(
                        &hidden,
                        Some(cache),
                        i,
                        slot,
                        pos,
                        gpu,
                        self.rope_cache.as_ref(),
                    );
                }
            }
        } else if let Some(ref bit_layers) = self.bit_layers {
            for (i, layer) in bit_layers.iter().enumerate() {
                hidden =
                    layer.forward_gpu(&hidden, None, i, slot, pos, gpu, self.rope_cache.as_ref());
            }
        } else {
            for (i, layer) in self.layers.iter().enumerate() {
                hidden =
                    layer.forward_gpu(&hidden, None, i, slot, pos, gpu, self.rope_cache.as_ref());
            }
        }

        self.norm.forward_gpu(&hidden, gpu)
    }

    /// Batched decode step. `next_tokens[b]` is the current token for batch
    /// slot `b`, to be written into the cache at absolute `positions[b]`.
    /// Returns `[batch, vocab_size]` logits, one row per slot.
    ///
    /// Every linear projection (`Q/K/V/O`, FFN, `lm_head`) runs as one
    /// `[batch, k] × [k, n]` matmul so AVX2 `MR=8` quantized GEMM unpacks
    /// each weight panel once across the batch.
    pub fn forward_batch_decode(
        &mut self,
        next_tokens: &[u32],
        positions: &[usize],
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        let slots: Vec<usize> = (0..next_tokens.len()).collect();
        self.forward_batch_decode_slots(next_tokens, &slots, positions, gpu)
    }

    /// Batched decode into explicit KV-cache slots. `slots[i]`, `positions[i]`,
    /// and `next_tokens[i]` describe sequence `i`. Sequence lengths may differ
    /// across the batch, and slots need not be packed as `0..batch`.
    pub fn forward_batch_decode_slots(
        &mut self,
        next_tokens: &[u32],
        slots: &[usize],
        positions: &[usize],
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        let normed = self.forward_batch_normed(next_tokens, slots, positions, gpu);
        let mut logits = self.head_logits(&normed, gpu);
        self.apply_final_softcap(&mut logits);
        logits
    }

    /// Batched decode step returning the greedy next token of every slot.
    pub fn decode_batch_greedy(&mut self, tokens: &[u32], out: &mut [u32]) {
        let batch = tokens.len();
        let positions: Vec<usize> = (0..batch)
            .map(|b| self.cache.as_ref().map_or(0, |c| c.seq_len(b)))
            .collect();
        let slots: Vec<usize> = (0..batch).collect();
        let normed = self.forward_batch_normed(tokens, &slots, &positions, None);
        self.greedy_rows(&normed, out);
    }

    fn greedy_rows(&self, normed: &Tensor, out: &mut [u32]) {
        let m = normed.shape()[0];
        if self.fused_greedy_ok(normed) {
            let table = self.lm_head_c.as_ref().unwrap();
            let bias = self.lm_head.bias.as_ref().map(|b| b.as_f32_slice());
            compressed_lm_head_argmax_batch(
                normed.as_f32_slice(),
                m,
                table,
                bias,
                self.config.final_logit_softcap(),
                out,
            );
            return;
        }
        let mut logits = self.head_logits(normed, None);
        self.apply_final_softcap(&mut logits);
        let vocab = self.config.vocab_size;
        for (o, row) in out
            .iter_mut()
            .zip(logits.as_f32_slice().chunks_exact(vocab))
        {
            *o = crate::sampler::argmax(row);
        }
    }

    fn forward_batch_normed(
        &mut self,
        next_tokens: &[u32],
        slots: &[usize],
        positions: &[usize],
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        assert_eq!(next_tokens.len(), slots.len());
        assert_eq!(next_tokens.len(), positions.len());
        let mut hidden = self.embedding.forward(next_tokens);
        self.scale_embeddings_inplace(&mut hidden);
        self.add_position_embedding_batch_inplace(&mut hidden, positions);

        if let Some(ref mut cache) = self.cache {
            for (&slot, &pos) in slots.iter().zip(positions.iter()) {
                cache.reserve(slot, pos, 1);
            }

            if let Some(ref bit_layers) = self.bit_layers {
                for (i, layer) in bit_layers.iter().enumerate() {
                    hidden = layer.forward_batch_slots_gpu(
                        &hidden,
                        Some(cache),
                        i,
                        slots,
                        positions,
                        gpu,
                        self.rope_cache.as_ref(),
                    );
                }
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    hidden = layer.forward_batch_slots_gpu(
                        &hidden,
                        Some(cache),
                        i,
                        slots,
                        positions,
                        gpu,
                        self.rope_cache.as_ref(),
                    );
                }
            }

            return self.norm.forward_gpu(&hidden, gpu);
        }

        if let Some(ref bit_layers) = self.bit_layers {
            for (i, layer) in bit_layers.iter().enumerate() {
                hidden = layer.forward_batch_slots_gpu(
                    &hidden,
                    None,
                    i,
                    slots,
                    positions,
                    gpu,
                    self.rope_cache.as_ref(),
                );
            }
        } else {
            for (i, layer) in self.layers.iter().enumerate() {
                hidden = layer.forward_batch_slots_gpu(
                    &hidden,
                    None,
                    i,
                    slots,
                    positions,
                    gpu,
                    self.rope_cache.as_ref(),
                );
            }
        }

        self.norm.forward_gpu(&hidden, gpu)
    }

    /// Prefill a batch of prompts into their respective cache slots.
    /// Each prompt is processed in parallel, populating the KV cache.
    /// Returns the logits for the last token of each prompt (for sampling).
    ///
    /// This is the compute-bound phase: each prompt can be long, and we
    /// process all tokens in parallel. Benefits from large batch sizes.
    pub fn prefill_batch(&mut self, prompts: &[&[u32]], gpu: Option<&GpuContext>) -> Tensor {
        let batch = prompts.len();
        self.ensure_cache_batch(batch);

        // Process each prompt into its cache slot
        let mut last_logits = Vec::with_capacity(batch);
        for (b, prompt) in prompts.iter().enumerate() {
            if prompt.is_empty() {
                // Empty prompt: just get embedding for token 0
                let dummy = [0u32];
                let logits = self.forward_last_logits(&dummy, b, gpu);
                last_logits.push(logits);
            } else {
                let logits = self.forward_last_logits(prompt, b, gpu);
                last_logits.push(logits);
            }
        }

        // Stack logits from all slots into a single [batch, vocab] tensor
        let vocab = self.config.vocab_size;
        let mut stacked = Tensor::zeros(&[batch, vocab], DType::F32);
        let out = stacked.as_f32_slice_mut();
        for (b, logits) in last_logits.iter().enumerate() {
            let src = logits.as_f32_slice();
            let last_row = logits.shape()[0] - 1;
            let src_start = last_row * vocab;
            let dst_start = b * vocab;
            out[dst_start..dst_start + vocab].copy_from_slice(&src[src_start..src_start + vocab]);
        }
        stacked
    }

    /// Decode step for a batch of sequences. Each sequence contributes one
    /// token. Returns `[batch, vocab_size]` logits.
    ///
    /// This is the memory-bound phase: we read the entire KV cache for each
    /// token. Benefits from batching multiple sequences to amortize cache reads.
    pub fn decode_batch(&mut self, tokens: &[u32], gpu: Option<&GpuContext>) -> Tensor {
        let batch = tokens.len();
        let positions: Vec<usize> = (0..batch)
            .map(|b| self.cache.as_ref().map_or(0, |c| c.seq_len(b)))
            .collect();

        self.forward_batch_decode(tokens, &positions, gpu)
    }

    fn logits_to_token(&self, logits: &Tensor, row: usize, sampler: &Sampler) -> u32 {
        let vocab_size = self.config.vocab_size;
        let slice = logits.as_f32_slice();
        let start = row * vocab_size;
        sampler.sample(&slice[start..start + vocab_size])
    }

    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &Sampler,
    ) -> Vec<u32> {
        let mut generated = Vec::new();
        self.generate_loop(prompt_tokens, max_new_tokens, sampler, |t| {
            generated.push(t);
            true
        });
        generated
    }

    pub fn clear_cache(&mut self) {
        if let Some(ref mut cache) = self.cache {
            cache.clear();
        }
    }

    /// Populated KV length of slot 0 (0 when the cache is absent).
    pub fn cache_len(&self) -> usize {
        self.cache.as_ref().map(|c| c.seq_len(0)).unwrap_or(0)
    }

    /// (Re)size the KV cache to hold `batch` sequences. Reuses the existing
    /// cache when possible, otherwise rebuilds it with the requested batch.
    fn ensure_cache_batch(&mut self, batch: usize) {
        let reusable = self.cache.as_ref().is_some_and(|c| c.batch == batch);
        if reusable {
            self.clear_cache();
            return;
        }
        self.cache = Some(KvCache::with_dtype(
            self.config.num_layers,
            batch,
            self.config.max_seq_len,
            self.config.num_kv_heads(),
            self.config.head_dim(),
            self.kv_cache_dtype,
        ));
    }

    /// Switch KV-cache storage between FP32 (default) and Q8. Rebuilds the
    /// cache at the current batch size and clears any populated tokens.
    pub fn set_kv_cache_dtype(&mut self, dtype: KvCacheDType) {
        self.kv_cache_dtype = dtype;
        let batch = self.cache.as_ref().map(|c| c.batch).unwrap_or(1);
        self.cache = Some(KvCache::with_dtype(
            self.config.num_layers,
            batch,
            self.config.max_seq_len,
            self.config.num_kv_heads(),
            self.config.head_dim(),
            dtype,
        ));
        if let Some(ref mut pc) = self.prefix_cache {
            pc.set_dtype(dtype);
        }
    }

    /// Enable KV-cache prefix reuse with the given capacity / memory budget.
    pub fn enable_prefix_cache(&mut self, config: PrefixCacheConfig) {
        self.prefix_cache = Some(PrefixCache::new(config, self.kv_cache_dtype));
    }

    /// Disable prefix reuse and drop any cached prefixes.
    pub fn disable_prefix_cache(&mut self) {
        self.prefix_cache = None;
    }

    /// Drop cached prefixes after a model reload or weight change.
    pub fn invalidate_prefix_cache(&mut self) {
        if let Some(ref mut pc) = self.prefix_cache {
            pc.invalidate();
        }
    }

    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.prefix_cache.as_ref().map(|pc| pc.stats())
    }

    /// Prefill `tokens` into slot 0, restoring the longest cached prefix when
    /// prefix caching is enabled. Returns logits for every computed suffix
    /// token (the last row is the prompt's next-token distribution).
    pub fn prefill_with_prefix_cache(&mut self, tokens: &[u32]) -> Tensor {
        #[cfg(feature = "gpu")]
        let gpu_ctx = self.gpu.clone();
        #[cfg(not(feature = "gpu"))]
        let gpu_ctx: Option<GpuContext> = None;
        self.prefill_slot_with_prefix_cache(tokens, 0, gpu_ctx.as_ref())
    }

    pub(crate) fn prefill_slot_with_prefix_cache(
        &mut self,
        tokens: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        if tokens.is_empty() {
            return self.forward_slot(&[0], slot, gpu);
        }
        let normed = self.prefill_slot_normed(tokens, slot, gpu);
        let mut logits = self.head_logits(&normed, gpu);
        self.apply_final_softcap(&mut logits);
        logits
    }

    /// Like [`Self::prefill_slot_with_prefix_cache`] but returns only the
    /// last token's `[1, vocab]` logits.
    pub(crate) fn prefill_slot_last_logits(
        &mut self,
        tokens: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        if tokens.is_empty() {
            return self.forward_last_logits(&[0], slot, gpu);
        }
        let normed = self.prefill_slot_normed(tokens, slot, gpu);
        let mut logits = self.last_head_logits(&normed, gpu);
        self.apply_final_softcap(&mut logits);
        logits
    }

    fn prefill_slot_normed(
        &mut self,
        tokens: &[u32],
        slot: usize,
        gpu: Option<&GpuContext>,
    ) -> Tensor {
        if self.cache.as_ref().is_none_or(|c| c.batch <= slot) {
            self.ensure_cache_batch(slot + 1);
        }
        if let Some(ref mut cache) = self.cache {
            cache.clear_slot(slot);
        }

        let mut start = 0usize;
        if let Some(ref mut pc) = self.prefix_cache {
            if let Some((len, snap)) = pc.lookup(tokens) {
                if let Some(ref mut cache) = self.cache {
                    restore_prefix(cache, slot, &snap, len);
                    start = len;
                }
            }
        }

        let normed = self.forward_normed(&tokens[start..], slot, gpu);

        if self.prefix_cache.is_some() {
            if let Some(ref cache) = self.cache {
                let snap = cache.export_slot_prefix(slot, tokens.len());
                if let Some(ref mut pc) = self.prefix_cache {
                    pc.insert(tokens.to_vec(), snap);
                }
            }
        }
        normed
    }

    /// Public wrapper around [`Model::ensure_cache_batch`]: size the KV cache
    /// for `capacity` concurrent sequences (used by continuous batching).
    pub fn reserve_cache_batch(&mut self, capacity: usize) {
        self.ensure_cache_batch(capacity.max(1));
    }

    /// Roll slot `slot`'s populated KV length back to `len` (speculative
    /// decoding discards rejected draft tokens this way).
    pub fn truncate_cache(&mut self, slot: usize, len: usize) {
        if let Some(cache) = self.cache.as_mut() {
            cache.truncate(slot, len);
        }
    }

    /// O(1) rollback of slot 0 to `len` populated positions.
    pub fn truncate_cache_len(&mut self, len: usize) {
        self.truncate_cache(0, len);
    }

    /// Greedy/temperature generation for a batch of independent sequences.
    /// Each prompt is prefilled into its own cache slot, then all sequences
    /// decode in lockstep. Returns the generated tokens for each sequence
    /// (prompts are not included). A sequence stops early when it produces
    /// `eos`, if provided.
    ///
    /// Uses the prefill/decode separation: `prefill_batch` for the prompt
    /// phase, `decode_batch` for the generation phase.
    pub fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_new_tokens: usize,
        sampler: &Sampler,
        eos: Option<u32>,
    ) -> Vec<Vec<u32>> {
        let n = prompts.len();
        let mut outputs: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
        if n == 0 || max_new_tokens == 0 {
            return outputs;
        }

        #[cfg(feature = "gpu")]
        let gpu_ctx = self.gpu.clone();
        #[cfg(not(feature = "gpu"))]
        let gpu_ctx: Option<GpuContext> = None;

        if sampler.is_greedy() && gpu_ctx.is_none() && self.lm_head_c.is_some() {
            self.ensure_cache_batch(n);
            let mut next = vec![0u32; n];
            for (b, prompt) in prompts.iter().enumerate() {
                let p: &[u32] = if prompt.is_empty() { &[0] } else { prompt };
                let normed = self.forward_normed(p, b, None);
                next[b] = self.sample_last(&normed, sampler, None);
            }
            let slots: Vec<usize> = (0..n).collect();
            let mut positions = vec![0usize; n];
            let mut cur = vec![0u32; n];
            let mut done = vec![false; n];
            let mut finished = 0usize;
            for _ in 0..max_new_tokens {
                for b in 0..n {
                    if done[b] {
                        continue;
                    }
                    let token = next[b];
                    cur[b] = token;
                    outputs[b].push(token);
                    if Some(token) == eos {
                        done[b] = true;
                        finished += 1;
                    }
                }
                if finished == n {
                    break;
                }
                for (b, pos) in positions.iter_mut().enumerate() {
                    *pos = self.cache.as_ref().map_or(0, |c| c.seq_len(b));
                }
                let normed = self.forward_batch_normed(&cur, &slots, &positions, None);
                self.greedy_rows(&normed, &mut next);
            }
            return outputs;
        }

        // Prefill phase: process all prompts in parallel
        let mut logits = self.prefill_batch(prompts, gpu_ctx.as_ref());
        let vocab = self.config.vocab_size;

        let mut next: Vec<u32> = vec![0; n];
        let mut done = vec![false; n];
        let mut finished = 0usize;

        // Decode phase: generate tokens one at a time for all sequences
        for _ in 0..max_new_tokens {
            // Sample from current logits
            let slice = logits.as_f32_slice();
            for b in 0..n {
                if done[b] {
                    continue;
                }
                let start = b * vocab;
                let token = sampler.sample(&slice[start..start + vocab]);
                next[b] = token;
                outputs[b].push(token);
                if Some(token) == eos {
                    done[b] = true;
                    finished += 1;
                }
            }

            if finished == n {
                break;
            }

            // Process sampled tokens through model to get next logits
            logits = self.decode_batch(&next, gpu_ctx.as_ref());
        }

        outputs
    }

    pub fn generate_streaming(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &Sampler,
        tx: tokio::sync::mpsc::Sender<u32>,
        token_count: &mut u64,
    ) {
        self.generate_loop(prompt_tokens, max_new_tokens, sampler, |t| {
            *token_count += 1;
            tx.blocking_send(t).is_ok()
        });
    }

    fn generate_loop(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &Sampler,
        mut emit: impl FnMut(u32) -> bool,
    ) {
        let tokens = prompt_tokens;
        if tokens.is_empty() {
            return;
        }

        // Each generate call is an independent request. Prefix caching may
        // restore a matching KV prefix; otherwise the cache starts empty so
        // autoregressive decode does not continue from a prior prompt.
        #[cfg(feature = "gpu")]
        let gpu_ctx = self.gpu.clone();
        #[cfg(not(feature = "gpu"))]
        let gpu_ctx: Option<GpuContext> = None;

        let normed = if self.prefix_cache.is_some() {
            self.prefill_slot_normed(tokens, 0, gpu_ctx.as_ref())
        } else {
            self.clear_cache();
            self.forward_normed(tokens, 0, gpu_ctx.as_ref())
        };
        let mut next_token = self.sample_last(&normed, sampler, gpu_ctx.as_ref());
        if !emit(next_token) {
            return;
        }

        for _ in 1..max_new_tokens {
            let normed = self.forward_normed(&[next_token], 0, gpu_ctx.as_ref());
            next_token = self.sample_last(&normed, sampler, gpu_ctx.as_ref());
            if !emit(next_token) {
                break;
            }
        }
    }
}

fn create_dummy_layer(config: &ModelConfig) -> TransformerLayer {
    let hidden = config.hidden_size;
    let head_dim = config.head_dim();

    let qk_norm = if config.qk_norm {
        Some(make_norm_shape(&[config.num_heads, head_dim], config))
    } else {
        None
    };

    TransformerLayer {
        attention: Attention::new_with_qk_norm(
            Linear::new(Tensor::zeros(&[hidden, hidden], DType::F32), None),
            Linear::new(
                Tensor::zeros(&[config.num_kv_heads() * head_dim, hidden], DType::F32),
                None,
            ),
            Linear::new(
                Tensor::zeros(&[config.num_kv_heads() * head_dim, hidden], DType::F32),
                None,
            ),
            Linear::new(Tensor::zeros(&[hidden, hidden], DType::F32), None),
            qk_norm.clone(),
            qk_norm,
            config.clone(),
        ),
        attn_norm: make_norm(config),
        ffn_up: Linear::new(Tensor::zeros(&[config.ff_dim(), hidden], DType::F32), None),
        ffn_gate: Linear::new(Tensor::zeros(&[config.ff_dim(), hidden], DType::F32), None),
        ffn_down: Linear::new(Tensor::zeros(&[hidden, config.ff_dim()], DType::F32), None),
        ffn_norm: make_norm(config),
        post_attn_norm: if config.post_attn_norm {
            Some(make_norm(config))
        } else {
            None
        },
        post_ffn_norm: if config.post_ffn_norm {
            Some(make_norm(config))
        } else {
            None
        },
        ffn_sub_norm: if config.sub_ln {
            Some(RmsNorm::new(
                Tensor::ones(&[config.ff_dim()], DType::F32),
                config.norm_eps,
            ))
        } else {
            None
        },
        config: config.clone(),
    }
}

/// Build the pre-attention / pre-FFN norm for a config: RMSNorm or LayerNorm.
fn make_norm(config: &ModelConfig) -> RmsNorm {
    make_norm_shape(&[config.hidden_size], config)
}

fn make_norm_shape(shape: &[usize], config: &ModelConfig) -> RmsNorm {
    if config.uses_layer_norm() {
        RmsNorm::new_layer(
            Tensor::ones(shape, DType::F32),
            Some(Tensor::zeros(shape, DType::F32)),
            config.norm_eps,
        )
    } else if config.one_centered_norm {
        RmsNorm::new_one_centered(Tensor::ones(shape, DType::F32), config.norm_eps)
    } else {
        RmsNorm::new(Tensor::ones(shape, DType::F32), config.norm_eps)
    }
}

fn ffn_forward(
    config: &ModelConfig,
    normed2: &Tensor,
    up: &Linear,
    gate: &Linear,
    down: &Linear,
    ffn_sub_norm: Option<&RmsNorm>,
    gpu: Option<&GpuContext>,
) -> Tensor {
    let activated = match config.default_activation() {
        Activation::SiluGated | Activation::GeluGated | Activation::Relu2Gated => {
            let up_out = up.forward_gpu(normed2, gpu);
            let gate_out = gate.forward_gpu(normed2, gpu);
            activate_ffn(config, &up_out, Some(&gate_out))
        }
        Activation::Gelu => {
            let up_out = up.forward_gpu(normed2, gpu);
            activate_ffn(config, &up_out, None)
        }
    };
    let activated = match ffn_sub_norm {
        Some(n) => n.forward_gpu(&activated, gpu),
        None => activated,
    };
    down.forward_gpu(&activated, gpu)
}

/// Apply the configured FFN activation to already-projected tensors.
///
/// `gate_out` is required for gated activations (`SiluGated`, `GeluGated`)
/// and ignored for plain `Gelu`. Shared by the FP32 and quantized layer
/// forwards so both graphs dispatch the same nonlinearity.
pub(crate) fn activate_ffn(
    config: &ModelConfig,
    up_out: &Tensor,
    gate_out: Option<&Tensor>,
) -> Tensor {
    match config.default_activation() {
        Activation::SiluGated => {
            let gate_out = gate_out.expect("SiluGated FFN requires a gate projection");
            silu_mul(gate_out, up_out)
        }
        Activation::GeluGated => {
            let gate_out = gate_out.expect("GeluGated FFN requires a gate projection");
            let mut gate_gelu = Tensor::zeros(gate_out.shape(), DType::F32);
            bitllm_tensor::simd::f32_gelu_tanh(
                gate_out.as_f32_slice(),
                gate_gelu.as_f32_slice_mut(),
            );
            let mut activated = Tensor::zeros(gate_out.shape(), DType::F32);
            bitllm_tensor::simd::f32_mul(
                gate_gelu.as_f32_slice(),
                up_out.as_f32_slice(),
                activated.as_f32_slice_mut(),
            );
            activated
        }
        Activation::Gelu => {
            let mut activated = Tensor::zeros(up_out.shape(), DType::F32);
            bitllm_tensor::simd::f32_gelu(up_out.as_f32_slice(), activated.as_f32_slice_mut());
            activated
        }
        Activation::Relu2Gated => {
            let gate_out = gate_out.expect("Relu2Gated FFN requires a gate projection");
            let mut activated = Tensor::zeros(gate_out.shape(), DType::F32);
            let g = gate_out.as_f32_slice();
            let u = up_out.as_f32_slice();
            let out = activated.as_f32_slice_mut();
            for i in 0..out.len() {
                let r = g[i].max(0.0);
                out[i] = r * r * u[i];
            }
            activated
        }
    }
}

/// CPU record-path FFN: returns `(activated, up_out, gate_out)`. `gate_out` is
/// `None` for non-gated GELU models (GPT-2).
fn ffn_record_activations(
    config: &ModelConfig,
    normed2: &Tensor,
    up: &Linear,
    gate: &Linear,
) -> (Tensor, Tensor, Option<Tensor>) {
    match config.default_activation() {
        Activation::SiluGated | Activation::GeluGated | Activation::Relu2Gated => {
            let up_out = up.forward(normed2);
            let gate_out = gate.forward(normed2);
            let activated = activate_ffn(config, &up_out, Some(&gate_out));
            (activated, up_out, Some(gate_out))
        }
        Activation::Gelu => {
            let up_out = up.forward(normed2);
            let activated = activate_ffn(config, &up_out, None);
            (activated, up_out, None)
        }
    }
}

fn silu_mul(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(a.shape(), DType::F32);
    let a_slice = a.as_f32_slice();
    let b_slice = b.as_f32_slice();
    let out_slice = result.as_f32_slice_mut();
    bitllm_tensor::simd::f32_silu_mul(a_slice, b_slice, out_slice);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_creation() {
        let config = ModelConfig::tiny_test();
        let model = Model::new(config.clone());
        assert_eq!(model.config.vocab_size, config.vocab_size);
        assert_eq!(model.layers.len(), config.num_layers);
    }

    #[test]
    fn test_model_forward() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let tokens = vec![0u32, 1, 2];
        let logits = model.forward(&tokens);
        assert_eq!(logits.shape(), &[3, 256]);
    }

    #[test]
    fn test_silu() {
        let a = Tensor::from_slice(&[0.0, 1.0, -1.0], &[3]);
        let ones = Tensor::ones(&[3], DType::F32);
        let result = silu_mul(&a, &ones);
        assert!((result.get_flat_f32(0) - 0.0).abs() < 1e-6);
        assert!((result.get_flat_f32(1) - (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-6);
    }

    #[test]
    fn test_generation() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();
        let generated = model.generate(&[0, 1], 5, &sampler);
        assert_eq!(generated.len(), 5);
    }

    #[test]
    fn test_generation_empty_prompt() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();
        let generated = model.generate(&[], 5, &sampler);
        assert!(generated.is_empty());
    }

    #[test]
    fn test_generation_deterministic() {
        let config = ModelConfig::tiny_test();
        let mut model1 = Model::new(config.clone());
        let mut model2 = Model::new(config);
        let sampler = Sampler::greedy();
        let gen1 = model1.generate(&[0, 1, 2], 10, &sampler);
        let gen2 = model2.generate(&[0, 1, 2], 10, &sampler);
        assert_eq!(gen1, gen2);
    }

    #[test]
    fn test_generate_batch_matches_single_sequence() {
        // A batch of one must reproduce the single-sequence path exactly.
        let config = ModelConfig::tiny_test();
        let sampler = Sampler::greedy();

        let mut single = Model::new(config.clone());
        let expected = single.generate(&[0, 1, 2, 5], 6, &sampler);

        let mut batched = Model::new(config);
        let prompts = [vec![0u32, 1, 2, 5]];
        let refs: Vec<&[u32]> = prompts.iter().map(|v| v.as_slice()).collect();
        let got = batched.generate_batch(&refs, 6, &sampler, None);

        assert_eq!(got.len(), 1);
        assert_eq!(got[0], expected);
    }

    #[test]
    fn test_generate_batch_multiple_sequences() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();

        let p0 = [0u32, 1];
        let p1 = [2u32, 3, 4];
        let prompts = [p0.as_slice(), p1.as_slice()];
        let outputs = model.generate_batch(&prompts, 5, &sampler, None);

        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].len(), 5);
        assert_eq!(outputs[1].len(), 5);

        // Each slot must have independently advanced its cache.
        let cache = model.cache.as_ref().unwrap();
        assert_eq!(cache.seq_len(0), 2 + 5);
        assert_eq!(cache.seq_len(1), 3 + 5);
    }

    #[test]
    fn test_generate_batch_eos_stops_sequence() {
        // The zero-initialized tiny model has all-equal logits, so greedy
        // always samples token 0. With eos = Some(0) each sequence must stop
        // after its very first generated token.
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config.clone());
        let sampler = Sampler::greedy();

        let p0 = [0u32, 1];
        let p1 = [2u32, 3];
        let prompts = [p0.as_slice(), p1.as_slice()];
        let outputs = model.generate_batch(&prompts, 8, &sampler, Some(0));

        assert_eq!(outputs.len(), 2);
        for seq in &outputs {
            assert_eq!(seq.len(), 1, "EOS should stop after the first token");
            assert_eq!(seq[0], 0);
        }

        // A different EOS never fires, so sequences run to max_new_tokens.
        let mut model = Model::new(config.clone());
        let outputs = model.generate_batch(&prompts, 8, &sampler, Some(2));
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].len(), 8);
        assert_eq!(outputs[1].len(), 8);
    }

    #[test]
    fn test_generate_batch_ternary() {
        let config = ModelConfig::tiny_test();
        let data = create_test_model_safetensors(&config);
        let loader = crate::loader::SafeTensorsLoader::from_bytes(&data).unwrap();
        let mut model = Model::new(config.clone());
        let stats =
            crate::loader::load_safetensors_weights(&mut model, &loader, &config, Some("ternary"));
        assert_eq!(stats.loaded, 20);
        assert!(model.is_ternary());

        let p0 = [0u32, 1];
        let p1 = [2u32, 3];
        let prompts = [p0.as_slice(), p1.as_slice()];
        let sampler = Sampler::greedy();
        let outputs = model.generate_batch(&prompts, 4, &sampler, None);
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].len(), 4);
        assert_eq!(outputs[1].len(), 4);
    }

    #[test]
    fn test_forward_single_token() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let logits = model.forward(&[42]);
        assert_eq!(logits.shape(), &[1, 256]);
    }

    #[test]
    fn test_forward_caches_position() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        model.forward(&[0, 1, 2]);
        let cache_len = model.cache.as_ref().unwrap().seq_len(0);
        assert_eq!(cache_len, 3);
    }

    #[test]
    fn test_clear_cache() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        model.forward(&[0, 1, 2, 3]);
        assert!(model.cache.as_ref().unwrap().seq_len(0) > 0);
        model.clear_cache();
        assert_eq!(model.cache.as_ref().unwrap().seq_len(0), 0);
    }

    #[test]
    fn test_load_weights_and_generate() {
        let config = ModelConfig::tiny_test();
        let data = create_test_model_safetensors(&config);
        let loader = crate::loader::SafeTensorsLoader::from_bytes(&data).unwrap();

        let mut model = Model::new(config.clone());
        let stats = crate::loader::load_safetensors_weights(&mut model, &loader, &config, None);
        assert_eq!(stats.loaded, 20);
        assert!(!model.is_ternary());

        let sampler = Sampler::greedy();
        let generated = model.generate(&[0, 1], 3, &sampler);
        assert_eq!(generated.len(), 3);
    }

    #[test]
    fn test_load_weights_ternary_and_generate() {
        let config = ModelConfig::tiny_test();
        let data = create_test_model_safetensors(&config);
        let loader = crate::loader::SafeTensorsLoader::from_bytes(&data).unwrap();

        let mut model = Model::new(config.clone());
        let stats =
            crate::loader::load_safetensors_weights(&mut model, &loader, &config, Some("ternary"));
        assert_eq!(stats.loaded, 20);
        assert!(model.is_ternary());

        let logits = model.forward(&[0, 1, 2]);
        assert_eq!(logits.shape(), &[3, 256]);

        model.clear_cache();
        let sampler = Sampler::greedy();
        let generated = model.generate(&[0, 1], 3, &sampler);
        assert_eq!(generated.len(), 3);
    }

    #[test]
    fn test_model_forward_shape_varies_with_seq_len() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let logits1 = model.forward(&[0]);
        assert_eq!(logits1.shape(), &[1, 256]);
        model.clear_cache();
        let logits3 = model.forward(&[0, 1, 2]);
        assert_eq!(logits3.shape(), &[3, 256]);
    }

    fn create_test_model_safetensors(config: &ModelConfig) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<f32>, Vec<usize>)> = Vec::new();

        tensors.push((
            "model.embed_tokens.weight".into(),
            vec![0.1; config.vocab_size * config.hidden_size],
            vec![config.vocab_size, config.hidden_size],
        ));

        tensors.push((
            "model.norm.weight".into(),
            vec![1.0; config.hidden_size],
            vec![config.hidden_size],
        ));

        for i in 0..config.num_layers {
            let h = config.hidden_size;
            let kv = config.num_kv_heads() * config.head_dim();
            let inter = config.intermediate_size;

            let layer_tensors = vec![
                (
                    format!("model.layers.{}.self_attn.q_proj.weight", i),
                    vec![0.01; h * kv],
                    vec![kv, h],
                ),
                (
                    format!("model.layers.{}.self_attn.k_proj.weight", i),
                    vec![0.01; h * kv],
                    vec![kv, h],
                ),
                (
                    format!("model.layers.{}.self_attn.v_proj.weight", i),
                    vec![0.01; h * kv],
                    vec![kv, h],
                ),
                (
                    format!("model.layers.{}.self_attn.o_proj.weight", i),
                    vec![0.01; h * kv],
                    vec![h, kv],
                ),
                (
                    format!("model.layers.{}.mlp.gate_proj.weight", i),
                    vec![0.01; inter * h],
                    vec![inter, h],
                ),
                (
                    format!("model.layers.{}.mlp.up_proj.weight", i),
                    vec![0.01; inter * h],
                    vec![inter, h],
                ),
                (
                    format!("model.layers.{}.mlp.down_proj.weight", i),
                    vec![0.01; h * inter],
                    vec![h, inter],
                ),
                (
                    format!("model.layers.{}.input_layernorm.weight", i),
                    vec![1.0; h],
                    vec![h],
                ),
                (
                    format!("model.layers.{}.post_attention_layernorm.weight", i),
                    vec![1.0; h],
                    vec![h],
                ),
            ];
            tensors.extend(layer_tensors);
        }

        let mut header_map = serde_json::Map::new();
        let mut data_blob = Vec::new();
        let mut offset = 0usize;

        for (name, data, shape) in &tensors {
            let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            let len = bytes.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + len]
                }),
            );
            data_blob.extend_from_slice(&bytes);
            offset += len;
        }

        let header = serde_json::Value::Object(header_map);
        let header_str = serde_json::to_string(&header).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut file = Vec::new();
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(header_bytes);
        file.extend_from_slice(&data_blob);
        file
    }

    #[test]
    fn test_tie_word_embeddings() {
        let mut config = ModelConfig::tiny_test();
        config.tie_word_embeddings = true;
        let mut model = Model::new(config);

        // Set embedding to a known pattern
        let emb_data: Vec<f32> = (0..model.embedding.weight.num_elements())
            .map(|i| i as f32 * 0.001)
            .collect();
        model.embedding.weight = Tensor::from_slice(&emb_data, model.embedding.weight.shape());

        // Tie embeddings
        model.tie_embeddings();

        // Tied FP32 heads share the embedding table instead of cloning it.
        assert_eq!(model.lm_head.weight.num_elements(), 0);
        let lm_data = model.fp32_lm_head_weight().as_f32_slice();
        let emb_data = model.embedding.weight.as_f32_slice();
        assert_eq!(lm_data, emb_data);

        // Verify forward pass uses tied weights (logits should be based on embedding)
        let logits = model.forward(&[0, 1]);
        assert_eq!(logits.shape(), &[2, 256]); // vocab_size = 256 for tiny_test
    }
}
