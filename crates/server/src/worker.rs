//! Continuous-batching inference worker.
//!
//! Incoming generation requests enter a bounded queue. Each scheduler
//! iteration admits queued work into free KV-cache slots (up to
//! `--max-batch-size`), prefills with the prefix cache, then steps every
//! active sequence together through the batched decode kernels. Newly
//! sampled tokens are streamed immediately; finished, cancelled, or
//! disconnected requests free their slots on the same iteration.
//!
//! Speculative decoding runs only when a draft model is loaded, the sole
//! active request is greedy, and no other requests are queued. As soon as a
//! second request arrives the worker falls back to batched decode.

use crate::chat_template::find_stop;
use crate::metrics::Metrics;
use bitllm_runtime::{
    ContinuousBatch, ContinuousRequest, DrafterKind, FinishReason, Model, PrefixCacheConfig,
    Sampler, SpeculativeConfig, SpeculativeDecoder, StreamEvent,
};
use bitllm_tokenizer::BpeTokenizer;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

/// Default bound on the request queue.
pub const DEFAULT_QUEUE_CAPACITY: usize = 64;
/// Default concurrent decode batch size (`MR=8` quantized GEMM).
pub const DEFAULT_MAX_BATCH_SIZE: usize = 8;

#[derive(Debug, thiserror::Error, Clone, Copy)]
pub enum WorkerError {
    #[error("inference queue is full (max {0} pending)")]
    QueueFull(usize),
}

/// Events delivered to HTTP / WebSocket handlers.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Token(u32),
    Finished {
        tokens: Vec<u32>,
        finish_reason: FinishReason,
        prompt_tokens: usize,
    },
}

pub struct GenerateParams {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampler: Sampler,
    pub stop: Vec<String>,
    pub eos: Option<u32>,
}

enum InferenceRequest {
    Generate {
        params: Box<GenerateParams>,
        event_tx: mpsc::Sender<WorkerEvent>,
        cancel: Arc<AtomicBool>,
    },
    Swap {
        model: Box<Model>,
        ack: oneshot::Sender<()>,
    },
}

/// Live scheduler counters published on `/health`.
pub struct SchedulerMetrics {
    pub active_batch_size: AtomicUsize,
    pub queue_depth: AtomicUsize,
    pub max_batch_size: AtomicUsize,
    pub requests_served: AtomicU64,
    pub tokens_generated: AtomicU64,
    started: std::sync::Mutex<Option<Instant>>,
}

impl Default for SchedulerMetrics {
    fn default() -> Self {
        Self {
            active_batch_size: AtomicUsize::new(0),
            queue_depth: AtomicUsize::new(0),
            max_batch_size: AtomicUsize::new(0),
            requests_served: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            started: std::sync::Mutex::new(None),
        }
    }
}

impl SchedulerMetrics {
    pub fn new(max_batch_size: usize) -> Self {
        let m = Self::default();
        m.max_batch_size.store(max_batch_size, Ordering::Relaxed);
        *m.started.lock().unwrap() = Some(Instant::now());
        m
    }

    pub fn tokens_per_sec(&self) -> f64 {
        let started = self.started.lock().unwrap().unwrap_or_else(Instant::now);
        let secs = started.elapsed().as_secs_f64().max(1e-9);
        self.tokens_generated.load(Ordering::Relaxed) as f64 / secs
    }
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
    scheduler: Arc<SchedulerMetrics>,
}

struct JobMeta {
    stop: Vec<String>,
    tokens: Vec<u32>,
    prompt_tokens: usize,
    stream_rx: mpsc::Receiver<StreamEvent>,
    event_tx: mpsc::Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
}

impl InferenceWorker {
    pub fn new(model: Model, metrics: Arc<Metrics>) -> Self {
        Self::with_capacity(model, metrics, DEFAULT_QUEUE_CAPACITY)
    }

    pub fn with_capacity(model: Model, metrics: Arc<Metrics>, capacity: usize) -> Self {
        Self::with_capacity_and_prefix_cache(
            model,
            metrics,
            capacity,
            Some(PrefixCacheConfig::default()),
        )
    }

    pub fn with_capacity_and_prefix_cache(
        model: Model,
        metrics: Arc<Metrics>,
        capacity: usize,
        prefix_cache: Option<PrefixCacheConfig>,
    ) -> Self {
        Self::with_options(
            model,
            metrics,
            capacity,
            DEFAULT_MAX_BATCH_SIZE,
            prefix_cache,
            None,
            Arc::new(byte_tokenizer()),
        )
    }

    pub fn with_capacity_prefix_and_speculative(
        model: Model,
        metrics: Arc<Metrics>,
        capacity: usize,
        prefix_cache: Option<PrefixCacheConfig>,
        speculative: Option<SpeculativeWorkerConfig>,
    ) -> Self {
        Self::with_options(
            model,
            metrics,
            capacity,
            DEFAULT_MAX_BATCH_SIZE,
            prefix_cache,
            speculative,
            Arc::new(byte_tokenizer()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        model: Model,
        metrics: Arc<Metrics>,
        queue_capacity: usize,
        max_batch_size: usize,
        prefix_cache: Option<PrefixCacheConfig>,
        mut speculative: Option<SpeculativeWorkerConfig>,
        tokenizer: Arc<BpeTokenizer>,
    ) -> Self {
        let queue_capacity = queue_capacity.max(1);
        let max_batch_size = max_batch_size.max(1);
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(queue_capacity);
        metrics.set_queue_capacity(queue_capacity);
        let task_metrics = Arc::clone(&metrics);
        let scheduler = Arc::new(SchedulerMetrics::new(max_batch_size));
        let task_scheduler = Arc::clone(&scheduler);
        tokio::spawn(async move {
            let mut model = model;
            let mut draft = speculative.as_mut().and_then(|s| s.draft.take());
            let spec_cfg = speculative.as_ref().map(|s| s.config.clone());
            apply_prefix_cache(&mut model, prefix_cache.as_ref());
            publish_prefix_stats(&model, &task_metrics);
            publish_speculative_config(&task_metrics, spec_cfg.as_ref());

            let mut batch = ContinuousBatch::new(max_batch_size);
            let mut jobs: HashMap<u64, JobMeta> = HashMap::new();
            let mut pending_swap: Option<(Box<Model>, oneshot::Sender<()>)> = None;
            let fallback = Sampler::greedy();

            loop {
                if !batch.is_running() && pending_swap.is_none() && jobs.is_empty() {
                    publish_scheduler(&task_scheduler, &batch);
                    match rx.recv().await {
                        Some(req) => {
                            if !accept_request(req, &mut batch, &mut jobs, &mut pending_swap) {
                                break;
                            }
                        }
                        None => break,
                    }
                }

                loop {
                    match rx.try_recv() {
                        Ok(req) => {
                            if !accept_request(req, &mut batch, &mut jobs, &mut pending_swap) {
                                return;
                            }
                        }
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            if !batch.is_running() && jobs.is_empty() {
                                task_metrics.set_queue_depth(0);
                                return;
                            }
                            break;
                        }
                    }
                }

                if let Some((new_model, ack)) = pending_swap.take() {
                    if batch.is_running() || !jobs.is_empty() {
                        pending_swap = Some((new_model, ack));
                    } else {
                        model = *new_model;
                        apply_prefix_cache(&mut model, prefix_cache.as_ref());
                        publish_prefix_stats(&model, &task_metrics);
                        task_metrics.inc_swaps();
                        log::info!("Inference worker: model hot-swapped");
                        let _ = ack.send(());
                        continue;
                    }
                }

                if !batch.is_running() {
                    drain_jobs(
                        &mut jobs,
                        &mut model,
                        &mut batch,
                        &tokenizer,
                        &task_metrics,
                        &task_scheduler,
                    );
                    continue;
                }

                model.continuous_admit(&mut batch, None);

                let use_spec =
                    spec_cfg.is_some() && batch.active_count() == 1 && batch.pending() == 0;

                if use_spec {
                    speculative_iteration(
                        &mut model,
                        draft.as_mut(),
                        spec_cfg.as_ref().unwrap(),
                        &mut batch,
                        &jobs,
                        &task_metrics,
                    );
                } else {
                    model.continuous_decode(&mut batch, &fallback, None);
                }

                drain_jobs(
                    &mut jobs,
                    &mut model,
                    &mut batch,
                    &tokenizer,
                    &task_metrics,
                    &task_scheduler,
                );
                apply_stop_sequences(&mut model, &mut batch, &jobs, &tokenizer);
                drain_jobs(
                    &mut jobs,
                    &mut model,
                    &mut batch,
                    &tokenizer,
                    &task_metrics,
                    &task_scheduler,
                );

                publish_scheduler(&task_scheduler, &batch);
                task_metrics.set_queue_depth(batch.pending());
                publish_prefix_stats(&model, &task_metrics);
                tokio::task::yield_now().await;
            }

            task_metrics.set_queue_depth(0);
            log::info!("Inference worker shutting down (all senders dropped)");
        });

        Self {
            request_tx: tx,
            metrics,
            queue_capacity,
            scheduler,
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
        self.generate_with(GenerateParams {
            prompt_tokens,
            max_tokens,
            sampler,
            stop: Vec::new(),
            eos: None,
        })
        .await
        .map(|r| r.0)
    }

    pub async fn generate_with(
        &self,
        params: GenerateParams,
    ) -> Result<(Vec<u32>, FinishReason), WorkerError> {
        let mut rx = self.generate_streaming_with(params).await?;
        let mut tokens = Vec::new();
        let mut reason = FinishReason::Length;
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Token(t) => tokens.push(t),
                WorkerEvent::Finished {
                    tokens: done,
                    finish_reason,
                    ..
                } => {
                    tokens = done;
                    reason = finish_reason;
                    break;
                }
            }
        }
        Ok((tokens, reason))
    }

    pub async fn generate_streaming(
        &self,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        sampler: Sampler,
    ) -> Result<mpsc::Receiver<u32>, WorkerError> {
        let mut rx = self
            .generate_streaming_with(GenerateParams {
                prompt_tokens,
                max_tokens,
                sampler,
                stop: Vec::new(),
                eos: None,
            })
            .await?;
        let (tx, out) = mpsc::channel(64);
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let WorkerEvent::Token(t) = ev {
                    if tx.send(t).await.is_err() {
                        break;
                    }
                }
            }
        });
        Ok(out)
    }

    pub async fn generate_streaming_with(
        &self,
        params: GenerateParams,
    ) -> Result<mpsc::Receiver<WorkerEvent>, WorkerError> {
        let (event_tx, event_rx) = mpsc::channel(256);
        let cancel = Arc::new(AtomicBool::new(false));
        self.enqueue(InferenceRequest::Generate {
            params: Box::new(params),
            event_tx,
            cancel,
        })?;
        Ok(event_rx)
    }

    pub fn queue_depth(&self) -> usize {
        self.scheduler.queue_depth.load(Ordering::Relaxed)
    }

    pub fn scheduler_metrics(&self) -> Arc<SchedulerMetrics> {
        Arc::clone(&self.scheduler)
    }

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

fn accept_request(
    req: InferenceRequest,
    batch: &mut ContinuousBatch,
    jobs: &mut HashMap<u64, JobMeta>,
    pending_swap: &mut Option<(Box<Model>, oneshot::Sender<()>)>,
) -> bool {
    match req {
        InferenceRequest::Generate {
            params,
            event_tx,
            cancel,
        } => {
            let id = batch.alloc_id();
            let (stream_tx, stream_rx) = mpsc::channel::<StreamEvent>(256);
            let prompt_tokens = params.prompt_tokens.len();
            jobs.insert(
                id,
                JobMeta {
                    stop: params.stop.clone(),
                    tokens: Vec::new(),
                    prompt_tokens,
                    stream_rx,
                    event_tx,
                    cancel: Arc::clone(&cancel),
                },
            );
            batch.submit_request(ContinuousRequest {
                id,
                prompt: params.prompt_tokens.clone(),
                max_new_tokens: params.max_tokens,
                eos: params.eos,
                sampler: Some(params.sampler.clone()),
                events: Some(stream_tx),
                cancel: Some(cancel),
            });
            true
        }
        InferenceRequest::Swap { model, ack } => {
            *pending_swap = Some((model, ack));
            true
        }
    }
}

fn drain_jobs(
    jobs: &mut HashMap<u64, JobMeta>,
    model: &mut Model,
    batch: &mut ContinuousBatch,
    tokenizer: &BpeTokenizer,
    metrics: &Metrics,
    scheduler: &SchedulerMetrics,
) {
    let ids: Vec<u64> = jobs.keys().copied().collect();
    let mut finished = Vec::new();
    for id in ids {
        let Some(job) = jobs.get_mut(&id) else {
            continue;
        };
        if job.event_tx.is_closed() {
            job.cancel.store(true, Ordering::Relaxed);
        }
        while let Ok(ev) = job.stream_rx.try_recv() {
            match ev {
                StreamEvent::Token(t) => {
                    job.tokens.push(t);
                    if job.event_tx.try_send(WorkerEvent::Token(t)).is_err() {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                }
                StreamEvent::Finished { reason, tokens } => {
                    let trimmed = trim_stop_tokens(tokenizer, &tokens, &job.stop);
                    metrics.inc_tokens(trimmed.len() as u64);
                    scheduler
                        .tokens_generated
                        .fetch_add(trimmed.len() as u64, Ordering::Relaxed);
                    scheduler.requests_served.fetch_add(1, Ordering::Relaxed);
                    let _ = job.event_tx.try_send(WorkerEvent::Finished {
                        tokens: trimmed,
                        finish_reason: if find_stop(
                            &tokenizer.decode(&tokens).unwrap_or_default(),
                            &job.stop,
                        )
                        .is_some()
                        {
                            FinishReason::Stop
                        } else {
                            reason
                        },
                        prompt_tokens: job.prompt_tokens,
                    });
                    finished.push(id);
                    break;
                }
            }
        }
    }
    for id in finished {
        jobs.remove(&id);
    }
    let _ = (model, batch);
}

fn apply_stop_sequences(
    model: &mut Model,
    batch: &mut ContinuousBatch,
    jobs: &HashMap<u64, JobMeta>,
    tokenizer: &BpeTokenizer,
) {
    let mut to_finish = Vec::new();
    for (id, job) in jobs {
        if job.stop.is_empty() {
            continue;
        }
        let Some(slot) = batch.slot_of(*id) else {
            continue;
        };
        let Some(output) = batch.active_output(slot) else {
            continue;
        };
        let text = tokenizer.decode(output).unwrap_or_default();
        if find_stop(&text, &job.stop).is_some() {
            to_finish.push(slot);
        }
    }
    for slot in to_finish {
        model.continuous_finish_slot(batch, slot, FinishReason::Stop);
    }
}

fn trim_stop_tokens(tokenizer: &BpeTokenizer, tokens: &[u32], stops: &[String]) -> Vec<u32> {
    if stops.is_empty() {
        return tokens.to_vec();
    }
    let mut trimmed = tokens.to_vec();
    while !trimmed.is_empty() {
        let text = tokenizer.decode(&trimmed).unwrap_or_default();
        if find_stop(&text, stops).is_none() {
            break;
        }
        trimmed.pop();
    }
    trimmed
}

fn speculative_iteration(
    model: &mut Model,
    draft: Option<&mut Model>,
    cfg: &SpeculativeConfig,
    batch: &mut ContinuousBatch,
    jobs: &HashMap<u64, JobMeta>,
    metrics: &Metrics,
) {
    let Some(slot) = batch.sole_active_slot() else {
        return;
    };
    let Some((id, generated, max_new, eos)) = batch.active_progress(slot) else {
        return;
    };
    let Some(prompt) = batch.active_prompt(slot).map(|p| p.to_vec()) else {
        return;
    };
    let sampler = Sampler::greedy();
    let remaining = max_new.saturating_sub(generated);
    let cancel = jobs.get(&id).map(|j| Arc::clone(&j.cancel));
    let mut decoder = SpeculativeDecoder::with_sampler(model, draft, cfg.clone(), sampler);
    let mut produced = Vec::new();
    decoder.generate_with(&prompt, remaining, eos, |t| {
        produced.push(t);
        cancel.as_ref().is_none_or(|c| !c.load(Ordering::Relaxed))
    });
    metrics.add_speculative_stats(decoder.stats());
    let _ = model.ingest_external_tokens(batch, slot, &produced);
}

fn publish_speculative_config(metrics: &Metrics, spec: Option<&SpeculativeConfig>) {
    match spec {
        Some(cfg) => {
            let drafter = match cfg.drafter {
                DrafterKind::DraftModel => "draft-model",
                DrafterKind::Ngram { .. } => "ngram",
            };
            metrics.set_speculative_config(true, drafter, cfg.k);
        }
        None => metrics.set_speculative_config(false, "none", 0),
    }
}

fn publish_scheduler(scheduler: &SchedulerMetrics, batch: &ContinuousBatch) {
    scheduler
        .active_batch_size
        .store(batch.active_count(), Ordering::Relaxed);
    scheduler
        .queue_depth
        .store(batch.pending(), Ordering::Relaxed);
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

fn byte_tokenizer() -> BpeTokenizer {
    let mut vocab = std::collections::HashMap::new();
    for i in 0u32..256 {
        vocab.insert(((i as u8) as char).to_string(), i);
    }
    BpeTokenizer::from_vocab_and_merges(vocab, vec![])
}
