//! Single-inference-thread worker with a bounded request queue.
//!
//! The worker owns the [`Model`] and processes requests serially (generation is
//! a synchronous, memory-bound loop). Requests are enqueued on a bounded
//! channel; when the queue is full the sender uses `try_send` and the caller
//! surfaces a 503 — explicit backpressure instead of unbounded queuing.
//! A [`InferenceRequest::Swap`] hot-swaps the model between requests.

use crate::metrics::Metrics;
use bitllm_runtime::Model;
use bitllm_runtime::PrefixCacheConfig;
use bitllm_runtime::Sampler;
use bitllm_runtime::{SpeculativeConfig, SpeculativeDecoder, SpeculativeStats};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

/// Default bound on the request queue.
pub const DEFAULT_QUEUE_CAPACITY: usize = 64;

#[derive(Debug, thiserror::Error, Clone, Copy)]
pub enum WorkerError {
    #[error("inference queue is full (max {0} pending)")]
    QueueFull(usize),
}

pub enum InferenceRequest {
    Generate {
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sampler: Sampler,
        response_tx: oneshot::Sender<Vec<u32>>,
    },
    GenerateStreaming {
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sampler: Sampler,
        token_tx: mpsc::Sender<u32>,
    },
    Swap {
        model: Box<Model>,
        ack: oneshot::Sender<()>,
    },
}

/// Optional speculative decoding setup owned by the worker.
pub struct SpeculativeWorkerConfig {
    pub draft: Option<Model>,
    pub config: SpeculativeConfig,
}

#[derive(Clone)]
pub struct InferenceWorker {
    request_tx: mpsc::Sender<InferenceRequest>,
    metrics: Arc<Metrics>,
    queue_capacity: usize,
}

impl InferenceWorker {
    pub fn new(model: Model, metrics: Arc<Metrics>) -> Self {
        Self::with_capacity(model, metrics, DEFAULT_QUEUE_CAPACITY)
    }

    /// Create a worker with a custom queue bound. Prefix caching is enabled
    /// with the default 256 MiB budget.
    pub fn with_capacity(model: Model, metrics: Arc<Metrics>, capacity: usize) -> Self {
        Self::with_capacity_and_prefix_cache(
            model,
            metrics,
            capacity,
            Some(PrefixCacheConfig::default()),
        )
    }

    /// Create a worker with a custom queue bound and optional prefix cache.
    pub fn with_capacity_and_prefix_cache(
        model: Model,
        metrics: Arc<Metrics>,
        capacity: usize,
        prefix_cache: Option<PrefixCacheConfig>,
    ) -> Self {
        Self::with_capacity_prefix_and_speculative(model, metrics, capacity, prefix_cache, None)
    }

    /// Create a worker with prefix caching and optional speculative decoding.
    pub fn with_capacity_prefix_and_speculative(
        model: Model,
        metrics: Arc<Metrics>,
        capacity: usize,
        prefix_cache: Option<PrefixCacheConfig>,
        mut speculative: Option<SpeculativeWorkerConfig>,
    ) -> Self {
        let capacity = capacity.max(1);
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(capacity);
        metrics.set_queue_capacity(capacity);
        let task_metrics = Arc::clone(&metrics);

        tokio::spawn(async move {
            let mut model = model;
            let mut draft = speculative.as_mut().and_then(|s| s.draft.take());
            let spec_cfg = speculative.as_ref().map(|s| s.config.clone());
            apply_prefix_cache(&mut model, prefix_cache.as_ref());
            publish_prefix_stats(&model, &task_metrics);
            publish_speculative_config(&task_metrics, spec_cfg.as_ref());

            while let Some(req) = rx.recv().await {
                task_metrics.set_queue_depth(rx.capacity());
                match req {
                    InferenceRequest::Generate {
                        prompt_tokens,
                        max_tokens,
                        sampler,
                        response_tx,
                    } => {
                        let (generated, stats) = generate_tokens(
                            &mut model,
                            draft.as_mut(),
                            spec_cfg.as_ref(),
                            &prompt_tokens,
                            max_tokens,
                            &sampler,
                        );
                        task_metrics.inc_tokens(generated.len() as u64);
                        if let Some(s) = stats {
                            task_metrics.add_speculative_stats(s);
                        }
                        publish_prefix_stats(&model, &task_metrics);
                        let _ = response_tx.send(generated);
                    }
                    InferenceRequest::GenerateStreaming {
                        prompt_tokens,
                        max_tokens,
                        sampler,
                        token_tx,
                    } => {
                        let mut count = 0u64;
                        if let Some(cfg) = spec_cfg.as_ref() {
                            let stats = generate_speculative_streaming(
                                &mut model,
                                draft.as_mut(),
                                cfg,
                                &prompt_tokens,
                                max_tokens,
                                &sampler,
                                |t| {
                                    count += 1;
                                    token_tx.blocking_send(t).is_ok()
                                },
                            );
                            task_metrics.add_speculative_stats(stats);
                        } else {
                            model.generate_streaming(
                                &prompt_tokens,
                                max_tokens,
                                &sampler,
                                token_tx,
                                &mut count,
                            );
                        }
                        task_metrics.inc_tokens(count);
                        publish_prefix_stats(&model, &task_metrics);
                    }
                    InferenceRequest::Swap {
                        model: new_model,
                        ack,
                    } => {
                        model = *new_model;
                        apply_prefix_cache(&mut model, prefix_cache.as_ref());
                        publish_prefix_stats(&model, &task_metrics);
                        task_metrics.inc_swaps();
                        log::info!("Inference worker: model hot-swapped");
                        let _ = ack.send(());
                    }
                }
            }

            task_metrics.set_queue_depth(0);
            log::info!("Inference worker shutting down (all senders dropped)");
        });

        Self {
            request_tx: tx,
            metrics,
            queue_capacity: capacity,
        }
    }

    fn enqueue(&self, req: InferenceRequest) -> Result<(), WorkerError> {
        match self.request_tx.try_send(req) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.metrics.inc_rejected();
                Err(WorkerError::QueueFull(self.queue_capacity))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(WorkerError::QueueFull(self.queue_capacity))
            }
        }
    }

    pub async fn generate(
        &self,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sampler: Sampler,
    ) -> Result<Vec<u32>, WorkerError> {
        let (response_tx, response_rx) = oneshot::channel();
        self.enqueue(InferenceRequest::Generate {
            prompt_tokens,
            max_tokens,
            sampler,
            response_tx,
        })?;
        Ok(response_rx.await.unwrap_or_default())
    }

    pub async fn generate_streaming(
        &self,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sampler: Sampler,
    ) -> Result<mpsc::Receiver<u32>, WorkerError> {
        let (token_tx, token_rx) = mpsc::channel(64);
        self.enqueue(InferenceRequest::GenerateStreaming {
            prompt_tokens,
            max_tokens,
            sampler,
            token_tx,
        })?;
        Ok(token_rx)
    }

    pub fn queue_depth(&self) -> usize {
        self.request_tx.max_capacity() - self.request_tx.capacity()
    }

    /// Hot-swap the inference model. Blocks until the worker has swapped it
    /// (i.e. after any in-flight request finishes) or the queue is full.
    pub async fn swap(&self, model: Model) -> Result<(), WorkerError> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.enqueue(InferenceRequest::Swap {
            model: Box::new(model),
            ack: ack_tx,
        })?;
        let _ = ack_rx.await;
        Ok(())
    }
}

fn generate_tokens(
    model: &mut Model,
    draft: Option<&mut Model>,
    spec: Option<&SpeculativeConfig>,
    prompt: &[u32],
    max_tokens: usize,
    sampler: &Sampler,
) -> (Vec<u32>, Option<SpeculativeStats>) {
    if let Some(cfg) = spec {
        let mut decoder =
            SpeculativeDecoder::with_sampler(model, draft, cfg.clone(), sampler.clone());
        let tokens = decoder.generate(prompt, max_tokens, None);
        (tokens, Some(decoder.stats()))
    } else {
        (model.generate(prompt, max_tokens, sampler), None)
    }
}

fn generate_speculative_streaming(
    model: &mut Model,
    draft: Option<&mut Model>,
    cfg: &SpeculativeConfig,
    prompt: &[u32],
    max_tokens: usize,
    sampler: &Sampler,
    emit: impl FnMut(u32) -> bool,
) -> SpeculativeStats {
    let mut decoder = SpeculativeDecoder::with_sampler(model, draft, cfg.clone(), sampler.clone());
    decoder.generate_with(prompt, max_tokens, None, emit);
    decoder.stats()
}

fn apply_prefix_cache(model: &mut Model, config: Option<&PrefixCacheConfig>) {
    match config {
        Some(cfg) => model.enable_prefix_cache(cfg.clone()),
        None => model.disable_prefix_cache(),
    }
}

fn publish_prefix_stats(model: &Model, metrics: &Metrics) {
    metrics.set_prefix_cache_stats(model.prefix_cache_stats());
}

fn publish_speculative_config(metrics: &Metrics, spec: Option<&SpeculativeConfig>) {
    match spec {
        Some(cfg) => {
            let drafter = match cfg.drafter {
                bitllm_runtime::DrafterKind::DraftModel => "draft-model",
                bitllm_runtime::DrafterKind::Ngram { .. } => "ngram",
            };
            metrics.set_speculative_config(true, drafter, cfg.k);
        }
        None => metrics.set_speculative_config(false, "none", 0),
    }
}
