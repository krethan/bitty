use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::sampler::Sampler;
use crate::GpuContext;
use crate::Model;

/// Why a sequence stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

/// Token or terminal event streamed to a request as soon as it is produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Token(u32),
    Finished {
        reason: FinishReason,
        tokens: Vec<u32>,
    },
}

/// A submitted generation request waiting for a free cache slot.
pub struct Request {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub eos: Option<u32>,
    /// Per-request sampler. `None` uses the sampler passed to [`Model::continuous_step`].
    pub sampler: Option<Sampler>,
    /// Optional live token sink. Closed receivers cancel the request.
    pub events: Option<tokio::sync::mpsc::Sender<StreamEvent>>,
    /// Set by the HTTP layer when the client disconnects.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Request {
    pub fn new(id: u64, prompt: Vec<u32>, max_new_tokens: usize, eos: Option<u32>) -> Self {
        Self {
            id,
            prompt,
            max_new_tokens,
            eos,
            sampler: None,
            events: None,
            cancel: None,
        }
    }
}

/// A finished generation result, drained by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedSequence {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub finish_reason: FinishReason,
}

/// Per-slot state for a sequence currently being generated.
#[derive(Clone)]
struct ActiveSeq {
    id: u64,
    prompt: Vec<u32>,
    max_new_tokens: usize,
    eos: Option<u32>,
    generated: usize,
    output: Vec<u32>,
    logits: Vec<f32>,
    sampler: Option<Sampler>,
    events: Option<tokio::sync::mpsc::Sender<StreamEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    pending_event: Option<StreamEvent>,
}

impl ActiveSeq {
    fn cancelled(&self) -> bool {
        if self
            .cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed))
        {
            return true;
        }
        self.events.as_ref().is_some_and(|tx| tx.is_closed())
    }

    fn try_emit(&mut self, event: StreamEvent) -> bool {
        if let Some(pending) = self.pending_event.take() {
            if !self.flush_event(pending) {
                self.pending_event = Some(event);
                return false;
            }
        }
        self.flush_event(event)
    }

    fn flush_event(&mut self, event: StreamEvent) -> bool {
        let Some(tx) = self.events.as_ref() else {
            return true;
        };
        match tx.try_send(event) {
            Ok(()) => true,
            Err(tokio::sync::mpsc::error::TrySendError::Full(ev)) => {
                self.pending_event = Some(ev);
                false
            }
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => true,
        }
    }

    fn flush_pending(&mut self) -> bool {
        if let Some(pending) = self.pending_event.take() {
            self.flush_event(pending)
        } else {
            true
        }
    }
}

/// Continuous batching scheduler.
///
/// Tracks a fixed pool of KV-cache slots. Requests are queued and scheduled
/// into the first free slot; a finished sequence (EOS, `max_new_tokens`,
/// cancellation) frees its slot so a waiting request starts in the next step.
/// New requests therefore begin while others are still decoding — the defining
/// property of continuous batching (vs. lockstep `generate_batch`).
///
/// Each [`Model::continuous_step`] performs one scheduler iteration:
///   1. prefill queued requests into free slots (prefix-cache restore when enabled),
///   2. sample one token per active slot,
///   3. decode the sampled tokens for still-running slots as one batched GEMM,
///   4. free finished slots and record their outputs.
pub struct ContinuousBatch {
    pub capacity: usize,
    active: Vec<Option<ActiveSeq>>,
    queue: VecDeque<Request>,
    next_id: u64,
    iterations: usize,
    completed: Vec<CompletedSequence>,
}

impl ContinuousBatch {
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            active: vec![None; capacity],
            queue: VecDeque::new(),
            next_id: 0,
            iterations: 0,
            completed: Vec::new(),
        }
    }

    /// Queue a new generation request. Returns its request id.
    pub fn submit(&mut self, prompt: &[u32], max_new_tokens: usize, eos: Option<u32>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.queue
            .push_back(Request::new(id, prompt.to_vec(), max_new_tokens, eos));
        id
    }

    /// Queue a fully specified request. The caller should assign `req.id`
    /// via [`Self::alloc_id`].
    pub fn submit_request(&mut self, req: Request) -> u64 {
        let id = req.id;
        if id >= self.next_id {
            self.next_id = id + 1;
        }
        self.queue.push_back(req);
        id
    }

    /// Allocate the next request id without queuing.
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Number of queued requests not yet scheduled into a slot.
    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    /// Number of slots currently generating.
    pub fn active_count(&self) -> usize {
        self.active.iter().filter(|a| a.is_some()).count()
    }

    /// True while requests remain queued or slots are active.
    pub fn is_running(&self) -> bool {
        self.pending() > 0 || self.active_count() > 0
    }

    /// Scheduler iterations executed so far.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Drain completed sequences (in completion order).
    pub fn pop_completed(&mut self) -> Vec<CompletedSequence> {
        std::mem::take(&mut self.completed)
    }

    /// Slot of the single active sequence, if exactly one is running.
    pub fn sole_active_slot(&self) -> Option<usize> {
        if self.active_count() != 1 {
            return None;
        }
        self.active.iter().position(|a| a.is_some())
    }

    /// Prompt + generated tokens and remaining budget for `slot`.
    pub fn active_progress(&self, slot: usize) -> Option<(u64, usize, usize, Option<u32>)> {
        self.active.get(slot).and_then(|a| {
            a.as_ref()
                .map(|s| (s.id, s.generated, s.max_new_tokens, s.eos))
        })
    }

    pub fn active_is_greedy(&self, slot: usize, fallback: &Sampler) -> bool {
        self.active
            .get(slot)
            .and_then(|a| a.as_ref())
            .map(|s| s.sampler.as_ref().unwrap_or(fallback).is_greedy())
            .unwrap_or(false)
    }

    pub fn active_prompt(&self, slot: usize) -> Option<&[u32]> {
        self.active
            .get(slot)
            .and_then(|a| a.as_ref())
            .map(|s| s.prompt.as_slice())
    }

    pub fn active_cancelled(&self, slot: usize) -> bool {
        self.active
            .get(slot)
            .and_then(|a| a.as_ref())
            .is_some_and(|s| s.cancelled())
    }

    pub fn active_output(&self, slot: usize) -> Option<&[u32]> {
        self.active
            .get(slot)
            .and_then(|a| a.as_ref())
            .map(|s| s.output.as_slice())
    }

    pub fn slot_of(&self, id: u64) -> Option<usize> {
        self.active
            .iter()
            .position(|a| a.as_ref().is_some_and(|s| s.id == id))
    }

    fn first_free_slot(&self) -> Option<usize> {
        self.active.iter().position(|a| a.is_none())
    }
}

impl Model {
    /// Run one continuous-batching iteration (see [`ContinuousBatch`]).
    /// Returns the number of requests newly scheduled into slots this step.
    pub fn continuous_step(
        &mut self,
        batch: &mut ContinuousBatch,
        sampler: &Sampler,
        gpu: Option<&GpuContext>,
    ) -> usize {
        let scheduled = self.continuous_admit(batch, gpu);
        self.continuous_decode(batch, sampler, gpu);
        scheduled
    }

    /// Prefill queued requests into free slots. Does not sample or decode.
    pub fn continuous_admit(
        &mut self,
        batch: &mut ContinuousBatch,
        gpu: Option<&GpuContext>,
    ) -> usize {
        if self.cache.as_ref().is_none_or(|c| c.batch < batch.capacity) {
            self.reserve_cache_batch(batch.capacity);
        }
        self.evict_cancelled(batch);
        self.schedule_pending(batch, gpu)
    }

    /// Sample one token per active slot and run a single batched decode.
    pub fn continuous_decode(
        &mut self,
        batch: &mut ContinuousBatch,
        sampler: &Sampler,
        gpu: Option<&GpuContext>,
    ) {
        let vocab = self.config.vocab_size;

        // Sample one token per active slot.
        let mut slots: Vec<usize> = Vec::new();
        let mut tokens: Vec<u32> = Vec::new();
        let mut finish: Vec<Option<FinishReason>> = Vec::new();
        for (b, active) in batch.active.iter_mut().enumerate() {
            let Some(seq) = active else { continue };
            if !seq.flush_pending() {
                continue;
            }
            if seq.cancelled() {
                slots.push(b);
                tokens.push(0);
                finish.push(Some(FinishReason::Cancelled));
                continue;
            }
            let seq_sampler = seq.sampler.as_ref().unwrap_or(sampler);
            let token = seq_sampler.sample(&seq.logits);
            seq.output.push(token);
            seq.generated += 1;
            let _ = seq.try_emit(StreamEvent::Token(token));
            slots.push(b);
            tokens.push(token);
            let reason = if Some(token) == seq.eos {
                Some(FinishReason::Stop)
            } else if seq.generated >= seq.max_new_tokens {
                Some(FinishReason::Length)
            } else {
                None
            };
            finish.push(reason);
        }

        if !slots.is_empty() {
            // Decode only the slots that are still running.
            let mut decode_slots: Vec<usize> = Vec::new();
            let mut decode_tokens: Vec<u32> = Vec::new();
            for (i, &b) in slots.iter().enumerate() {
                if finish[i].is_none() {
                    decode_slots.push(b);
                    decode_tokens.push(tokens[i]);
                }
            }

            if !decode_slots.is_empty() {
                let positions: Vec<usize> = decode_slots
                    .iter()
                    .map(|&b| self.cache.as_ref().map_or(0, |c| c.seq_len(b)))
                    .collect();
                let logits =
                    self.forward_batch_decode_slots(&decode_tokens, &decode_slots, &positions, gpu);
                let slice = logits.as_f32_slice();
                for (i, &b) in decode_slots.iter().enumerate() {
                    let start = i * vocab;
                    batch.active[b]
                        .as_mut()
                        .unwrap()
                        .logits
                        .copy_from_slice(&slice[start..start + vocab]);
                }
            }

            // Free finished slots and record outputs.
            for (i, reason) in finish.into_iter().enumerate() {
                let Some(reason) = reason else { continue };
                let b = slots[i];
                self.finish_slot(batch, b, reason);
            }
        }

        batch.iterations += 1;
    }

    /// Run the batch to completion (all queued requests scheduled, all active
    /// sequences finished), returning completed sequences in order. Guards
    /// against infinite loops via `max_iterations`.
    pub fn continuous_run(
        &mut self,
        batch: &mut ContinuousBatch,
        sampler: &Sampler,
        gpu: Option<&GpuContext>,
        max_iterations: usize,
    ) -> Vec<CompletedSequence> {
        self.reserve_cache_batch(batch.capacity);
        let mut out = Vec::new();
        let mut iters = 0;
        while batch.is_running() && iters < max_iterations {
            self.continuous_step(batch, sampler, gpu);
            out.extend(batch.pop_completed());
            iters += 1;
        }
        out
    }

    /// Schedule queued requests into free slots, prefilling each prompt and
    /// storing the last-token logits for the first sample.
    fn schedule_pending(&mut self, batch: &mut ContinuousBatch, gpu: Option<&GpuContext>) -> usize {
        let mut scheduled = 0;
        loop {
            let slot = batch.first_free_slot();
            let Some(b) = slot else { break };
            let Some(req) = batch.queue.pop_front() else {
                break;
            };

            if req.max_new_tokens == 0 {
                if let Some(tx) = req.events.as_ref() {
                    let _ = tx.try_send(StreamEvent::Finished {
                        reason: FinishReason::Length,
                        tokens: Vec::new(),
                    });
                }
                batch.completed.push(CompletedSequence {
                    id: req.id,
                    tokens: Vec::new(),
                    finish_reason: FinishReason::Length,
                });
                continue;
            }

            if req
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
                || req.events.as_ref().is_some_and(|tx| tx.is_closed())
            {
                if let Some(tx) = req.events.as_ref() {
                    let _ = tx.try_send(StreamEvent::Finished {
                        reason: FinishReason::Cancelled,
                        tokens: Vec::new(),
                    });
                }
                batch.completed.push(CompletedSequence {
                    id: req.id,
                    tokens: Vec::new(),
                    finish_reason: FinishReason::Cancelled,
                });
                continue;
            }

            let prompt: &[u32] = if req.prompt.is_empty() {
                &[0]
            } else {
                &req.prompt
            };
            let logits = if self.prefix_cache.is_some() {
                self.prefill_slot_last_logits(prompt, b, gpu)
            } else {
                if let Some(cache) = self.cache.as_mut() {
                    cache.clear_slot(b);
                }
                self.forward_last_logits(prompt, b, gpu)
            };
            let vocab = self.config.vocab_size;
            let last_row = logits.shape()[0] - 1;
            let slice = logits.as_f32_slice();
            batch.active[b] = Some(ActiveSeq {
                id: req.id,
                prompt: prompt.to_vec(),
                max_new_tokens: req.max_new_tokens,
                eos: req.eos,
                generated: 0,
                output: Vec::new(),
                logits: slice[last_row * vocab..(last_row + 1) * vocab].to_vec(),
                sampler: req.sampler,
                events: req.events,
                cancel: req.cancel,
                pending_event: None,
            });
            scheduled += 1;
        }
        scheduled
    }

    fn evict_cancelled(&mut self, batch: &mut ContinuousBatch) {
        let mut cancelled = Vec::new();
        for (b, active) in batch.active.iter().enumerate() {
            if active.as_ref().is_some_and(|s| s.cancelled()) {
                cancelled.push(b);
            }
        }
        for b in cancelled {
            self.finish_slot(batch, b, FinishReason::Cancelled);
        }
    }

    pub fn continuous_finish_slot(
        &mut self,
        batch: &mut ContinuousBatch,
        slot: usize,
        reason: FinishReason,
    ) {
        self.finish_slot(batch, slot, reason);
    }

    fn finish_slot(&mut self, batch: &mut ContinuousBatch, slot: usize, reason: FinishReason) {
        let Some(mut seq) = batch.active[slot].take() else {
            return;
        };
        let _ = seq.try_emit(StreamEvent::Finished {
            reason,
            tokens: seq.output.clone(),
        });
        batch.completed.push(CompletedSequence {
            id: seq.id,
            tokens: seq.output,
            finish_reason: reason,
        });
        if let Some(cache) = self.cache.as_mut() {
            cache.clear_slot(slot);
        }
    }

    /// Record tokens produced outside the normal sample/decode step (used by
    /// speculative decoding) and finish the slot when a stop condition hits.
    pub fn ingest_external_tokens(
        &mut self,
        batch: &mut ContinuousBatch,
        slot: usize,
        tokens: &[u32],
    ) -> Option<FinishReason> {
        let seq = batch.active[slot].as_mut()?;
        let mut reason = None;
        for &token in tokens {
            seq.output.push(token);
            seq.generated += 1;
            let _ = seq.try_emit(StreamEvent::Token(token));
            if Some(token) == seq.eos {
                reason = Some(FinishReason::Stop);
                break;
            }
            if seq.generated >= seq.max_new_tokens {
                reason = Some(FinishReason::Length);
                break;
            }
        }
        if let Some(reason) = reason {
            self.finish_slot(batch, slot, reason);
        }
        reason
    }

    /// Copy the last-token logits of `slot` into the active sequence so a
    /// later batched decode step can resume after speculative generation.
    pub fn refresh_slot_logits(
        &mut self,
        batch: &mut ContinuousBatch,
        slot: usize,
        logits: &[f32],
    ) {
        if let Some(seq) = batch.active.get_mut(slot).and_then(|s| s.as_mut()) {
            if seq.logits.len() == logits.len() {
                seq.logits.copy_from_slice(logits);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelConfig;

    #[test]
    fn test_continuous_matches_generate_batch() {
        // Same prompts, same greedy sampling: continuous batching must
        // reproduce the lockstep batch output token-for-token.
        let config = ModelConfig::tiny_test();
        let sampler = Sampler::greedy();

        let mut batched = Model::new(config.clone());
        let prompts: Vec<Vec<u32>> = vec![vec![0, 1], vec![2, 3, 4], vec![5, 0, 1, 2]];
        let refs: Vec<&[u32]> = prompts.iter().map(|v| v.as_slice()).collect();
        let expected = batched.generate_batch(&refs, 6, &sampler, None);

        let mut model = Model::new(config);
        let mut batch = ContinuousBatch::new(3);
        for p in &prompts {
            batch.submit(p, 6, None);
        }
        let got = model.continuous_run(&mut batch, &sampler, None, 1000);

        assert_eq!(got.len(), 3);
        for (i, seq) in got.iter().enumerate() {
            assert_eq!(seq.tokens, expected[i], "sequence {} diverged", i);
        }
    }

    #[test]
    fn test_continuous_staggered_finish_reuses_slots() {
        // capacity 1: requests must run back-to-back, each finishing frees the
        // slot for the next. Final cache seq_len proves slot reuse.
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config.clone());
        let sampler = Sampler::greedy();

        let mut batch = ContinuousBatch::new(1);
        batch.submit(&[0u32, 1], 2, None);
        batch.submit(&[2u32, 3], 3, None);
        batch.submit(&[4u32], 1, None);

        let got = model.continuous_run(&mut batch, &sampler, None, 1000);

        assert_eq!(got.len(), 3);
        assert_eq!(got[0].tokens.len(), 2);
        assert_eq!(got[1].tokens.len(), 3);
        assert_eq!(got[2].tokens.len(), 1);
        assert_eq!(batch.active_count(), 0);

        // With capacity 1 each sequence needs exactly its max_new_tokens
        // iterations, back to back (slot reuse, no idle steps).
        assert_eq!(batch.iterations(), 2 + 3 + 1);

        // The final slot was freed on completion.
        let cache = model.cache.as_ref().unwrap();
        assert_eq!(cache.seq_len(0), 0);
    }

    #[test]
    fn test_continuous_eos_stops_sequence() {
        // Zero-init model: greedy always samples token 0, so eos = Some(0)
        // stops every sequence after its first generated token and frees the
        // slot immediately.
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();

        let mut batch = ContinuousBatch::new(2);
        batch.submit(&[0u32, 1], 8, Some(0));
        batch.submit(&[2u32, 3], 8, Some(0));

        let got = model.continuous_run(&mut batch, &sampler, None, 1000);

        assert_eq!(got.len(), 2);
        for seq in &got {
            assert_eq!(seq.tokens.len(), 1);
            assert_eq!(seq.tokens[0], 0);
            assert_eq!(seq.finish_reason, FinishReason::Stop);
        }
    }

    #[test]
    fn test_continuous_capacity_limits_active() {
        // 7 requests through capacity 2: active slots must never exceed 2 and
        // all requests must complete.
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();

        let mut batch = ContinuousBatch::new(2);
        for i in 0..7u32 {
            batch.submit(&[i, i + 1], 3, None);
        }

        let mut max_active = 0;
        let mut iters = 0;
        while batch.is_running() && iters < 1000 {
            model.continuous_step(&mut batch, &sampler, None);
            max_active = max_active.max(batch.active_count());
            iters += 1;
        }

        assert!(max_active <= 2, "capacity exceeded: {}", max_active);
        assert_eq!(batch.pop_completed().len(), 7);
        assert_eq!(batch.pending(), 0);
    }

    #[test]
    fn test_continuous_zero_new_tokens() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();

        let mut batch = ContinuousBatch::new(1);
        batch.submit(&[0u32, 1], 0, None);
        let got = model.continuous_run(&mut batch, &sampler, None, 100);
        assert_eq!(got.len(), 1);
        assert!(got[0].tokens.is_empty());
    }

    #[test]
    fn test_continuous_prefix_cache_hit_on_shared_prompt() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        model.enable_prefix_cache(crate::PrefixCacheConfig::default());
        let sampler = Sampler::greedy();

        let shared = vec![1u32, 2, 3, 4, 5, 6];
        let mut first = ContinuousBatch::new(1);
        first.submit(&shared, 2, None);
        let _ = model.continuous_run(&mut first, &sampler, None, 100);
        let misses = model.prefix_cache_stats().unwrap().misses;

        let mut second = ContinuousBatch::new(1);
        let mut prompt = shared.clone();
        prompt.push(7);
        second.submit(&prompt, 2, None);
        let _ = model.continuous_run(&mut second, &sampler, None, 100);
        let stats = model.prefix_cache_stats().unwrap();
        assert!(stats.hits >= 1, "expected prefix hit, stats={stats:?}");
        assert_eq!(stats.misses, misses);
    }

    #[test]
    fn test_continuous_cancel_frees_slot() {
        let config = ModelConfig::tiny_test();
        let mut model = Model::new(config);
        let sampler = Sampler::greedy();
        let cancel = Arc::new(AtomicBool::new(false));

        let mut batch = ContinuousBatch::new(1);
        let id = batch.alloc_id();
        batch.submit_request(Request {
            id,
            prompt: vec![1, 2, 3],
            max_new_tokens: 16,
            eos: None,
            sampler: None,
            events: None,
            cancel: Some(Arc::clone(&cancel)),
        });
        model.continuous_step(&mut batch, &sampler, None);
        cancel.store(true, Ordering::Relaxed);
        model.continuous_step(&mut batch, &sampler, None);
        let done = batch.pop_completed();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].finish_reason, FinishReason::Cancelled);
        assert_eq!(batch.active_count(), 0);
    }
}
