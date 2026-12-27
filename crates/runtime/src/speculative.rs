//! Speculative decoding with batched target verification.
//!
//! A drafter proposes up to `K` tokens. The target verifies all of them in one
//! multi-token forward over the existing KV cache (`m > 1` quantized GEMM
//! unpacks each weight panel once). Acceptance is lossless:
//!
//! - Greedy (`temperature == 0`): exact argmax match. The first mismatch is
//!   replaced by the target token; if all `K` match, the target emits a bonus
//!   token. Output is identical to standard greedy target decode.
//! - Stochastic (Leviathan et al.): accept draft token `d_i` with probability
//!   `min(1, p_target(d_i) / p_draft(d_i))`. On rejection, sample from
//!   `norm(max(0, p_target - p_draft))`. If all `K` are accepted, sample the
//!   bonus token from the target distribution at position `K`.
//!
//! Rejected tokens are discarded with O(1) [`crate::kv_cache::KvCache::truncate`].

use crate::sampler::{sample_from_probs_with_rng, Sampler};
use crate::GpuContext;
use crate::Model;
use bitllm_tensor::Tensor;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Default draft length when speculative decoding is enabled.
pub const DEFAULT_SPECULATIVE_TOKENS: usize = 4;
/// Default n-gram size for the prompt-lookup drafter.
pub const DEFAULT_NGRAM_SIZE: usize = 3;

/// Counters collected across speculative verification steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    pub proposed: u64,
    pub accepted: u64,
    pub verification_steps: u64,
    pub emitted: u64,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Mean draft tokens accepted per verification step (bonus tokens excluded).
    pub fn mean_accepted_per_step(&self) -> f64 {
        if self.verification_steps == 0 {
            0.0
        } else {
            self.accepted as f64 / self.verification_steps as f64
        }
    }

    pub fn accumulate(&mut self, other: &Self) {
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.verification_steps += other.verification_steps;
        self.emitted += other.emitted;
    }
}

/// How draft tokens are produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    DraftModel,
    Ngram { n: usize },
}

/// Runtime knobs for speculative decoding.
#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    pub k: usize,
    pub drafter: DrafterKind,
    pub seed: Option<u64>,
}

impl SpeculativeConfig {
    pub fn draft_model(k: usize) -> Self {
        Self {
            k: k.max(1),
            drafter: DrafterKind::DraftModel,
            seed: None,
        }
    }

    pub fn ngram(k: usize, n: usize) -> Self {
        Self {
            k: k.max(1),
            drafter: DrafterKind::Ngram { n: n.max(1) },
            seed: None,
        }
    }
}

/// Prompt-lookup / n-gram drafter. Matches the trailing `n` tokens of
/// `context` against earlier positions and proposes the following tokens.
pub fn ngram_propose(context: &[u32], n: usize, k: usize) -> Vec<u32> {
    if n == 0 || k == 0 || context.len() <= n {
        return Vec::new();
    }
    let needle = &context[context.len() - n..];
    let last_start = context.len() - n;
    for start in (0..last_start).rev() {
        if context[start..start + n] == *needle {
            let cont = start + n;
            let end = (cont + k).min(context.len());
            if cont < end {
                return context[cont..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// Leviathan acceptance: keep `draft_token` with probability
/// `min(1, p_target / p_draft)`.
pub fn stochastic_accept<R: Rng>(p_target: f32, p_draft: f32, rng: &mut R) -> bool {
    if p_draft <= 0.0 {
        return p_target > 0.0;
    }
    let accept_p = (p_target / p_draft).min(1.0);
    rng.gen::<f32>() < accept_p
}

/// Residual distribution `norm(max(0, p_target - p_draft))`. Falls back to
/// `p_target` when the residual mass is ~0.
pub fn residual_distribution(p_target: &[f32], p_draft: &[f32]) -> Vec<f32> {
    let n = p_target.len();
    let mut residual = vec![0.0f32; n];
    let mut mass = 0.0f32;
    for i in 0..n {
        let d = if i < p_draft.len() { p_draft[i] } else { 0.0 };
        let r = (p_target[i] - d).max(0.0);
        residual[i] = r;
        mass += r;
    }
    if mass <= 1e-12 {
        return p_target.to_vec();
    }
    let inv = 1.0 / mass;
    for r in residual.iter_mut() {
        *r *= inv;
    }
    residual
}

struct DraftProposal {
    tokens: Vec<u32>,
    dists: Vec<Vec<f32>>,
}

/// Speculative decoder over a target model plus either a draft model or the
/// prompt-lookup n-gram drafter.
pub struct SpeculativeDecoder<'a> {
    target: &'a mut Model,
    draft: Option<&'a mut Model>,
    k: usize,
    ngram_n: Option<usize>,
    sampler: Sampler,
    rng: StdRng,
    stats: SpeculativeStats,
}

impl<'a> SpeculativeDecoder<'a> {
    /// Draft-model speculative decoder. `k` is the number of tokens proposed
    /// per verification step.
    pub fn new(target: &'a mut Model, draft: &'a mut Model, k: usize) -> Self {
        Self::with_sampler(
            target,
            Some(draft),
            SpeculativeConfig::draft_model(k),
            Sampler::greedy(),
        )
    }

    pub fn ngram(target: &'a mut Model, k: usize, n: usize) -> Self {
        Self::with_sampler(
            target,
            None,
            SpeculativeConfig::ngram(k, n),
            Sampler::greedy(),
        )
    }

    pub fn with_sampler(
        target: &'a mut Model,
        draft: Option<&'a mut Model>,
        config: SpeculativeConfig,
        sampler: Sampler,
    ) -> Self {
        let rng = match config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };
        let ngram_n = match config.drafter {
            DrafterKind::Ngram { n } => Some(n),
            DrafterKind::DraftModel => None,
        };
        Self {
            target,
            draft,
            k: config.k.max(1),
            ngram_n,
            sampler,
            rng,
            stats: SpeculativeStats::default(),
        }
    }

    pub fn stats(&self) -> SpeculativeStats {
        self.stats
    }

    pub fn acceptance_rate(&self) -> f64 {
        self.stats.acceptance_rate()
    }

    pub fn accepted(&self) -> u64 {
        self.stats.accepted
    }

    pub fn proposed(&self) -> u64 {
        self.stats.proposed
    }

    pub fn target_tokens(&self) -> u64 {
        self.stats.proposed
    }

    /// Generate `max_new_tokens` tokens. Greedy sampling matches
    /// [`Model::generate`] token-for-token.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: Option<u32>,
    ) -> Vec<u32> {
        let mut output = Vec::new();
        self.generate_with(prompt, max_new_tokens, eos, |t| {
            output.push(t);
            true
        });
        output
    }

    /// Streaming generate: `emit` is invoked for every produced token and may
    /// return `false` to stop.
    pub fn generate_with(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: Option<u32>,
        mut emit: impl FnMut(u32) -> bool,
    ) {
        if prompt.is_empty() || max_new_tokens == 0 {
            return;
        }
        if let Some(draft) = self.draft.as_ref() {
            assert_eq!(
                draft.config.vocab_size, self.target.config.vocab_size,
                "draft model vocab_size {} != target vocab_size {}",
                draft.config.vocab_size, self.target.config.vocab_size
            );
        }

        let gpu: Option<&GpuContext> = None;
        let vocab = self.target.config.vocab_size;

        // Prefix-cache restore happens inside prefill when enabled.
        let target_prefill = if self.target.prefix_cache.is_some() {
            self.target.prefill_with_prefix_cache(prompt)
        } else {
            self.target.clear_cache();
            self.target.forward_slot(prompt, 0, gpu)
        };
        let mut target_logits = last_row(&target_prefill, vocab);

        let mut draft_logits = if let Some(draft) = self.draft.as_mut() {
            draft.clear_cache();
            let logits = draft.forward_slot(prompt, 0, gpu);
            last_row(&logits, vocab)
        } else {
            Vec::new()
        };

        let mut context = prompt.to_vec();
        let mut emitted = 0usize;

        while emitted < max_new_tokens {
            let remaining = max_new_tokens - emitted;
            let k = self.k.min(remaining);
            let proposal = if let Some(n) = self.ngram_n {
                DraftProposal {
                    tokens: ngram_propose(&context, n, k),
                    dists: Vec::new(),
                }
            } else {
                self.propose_draft(k, gpu, vocab, &mut draft_logits)
            };

            if proposal.tokens.is_empty() {
                let token = self.sample_from_target(&target_logits);
                if !self.push_token(
                    token,
                    eos,
                    max_new_tokens,
                    &mut emitted,
                    &mut context,
                    &mut emit,
                ) {
                    return;
                }
                if emitted >= max_new_tokens {
                    return;
                }
                target_logits = self.sync_forward(token, gpu, vocab, &mut draft_logits);
                continue;
            }

            let drafted = proposal.tokens.len();
            self.stats.proposed += drafted as u64;
            self.stats.verification_steps += 1;

            // Batched verification: one multi-token target forward. Row i is
            // the distribution *after* consuming draft token i.
            let verify = self.target.forward_slot(&proposal.tokens, 0, gpu);
            let verify_rows = split_rows(&verify, vocab);

            let mut accepted = 0usize;
            let mut rejected_at: Option<usize> = None;
            let mut replacement: Option<u32> = None;
            let greedy_verify = self.sampler.is_greedy() || self.ngram_n.is_some();

            for i in 0..drafted {
                let dist_logits = if i == 0 {
                    target_logits.as_slice()
                } else {
                    verify_rows[i - 1].as_slice()
                };
                let d = proposal.tokens[i];
                if greedy_verify {
                    let t = greedy_argmax(dist_logits);
                    if t == d {
                        accepted += 1;
                    } else {
                        rejected_at = Some(i);
                        replacement = Some(t);
                        break;
                    }
                } else {
                    let p_t = self.sampler.distribution(dist_logits);
                    let p_d = &proposal.dists[i];
                    let p_draft_tok = p_d.get(d as usize).copied().unwrap_or(0.0);
                    let p_target_tok = p_t.get(d as usize).copied().unwrap_or(0.0);
                    if stochastic_accept(p_target_tok, p_draft_tok, &mut self.rng) {
                        accepted += 1;
                    } else {
                        let residual = residual_distribution(&p_t, p_d);
                        rejected_at = Some(i);
                        replacement = Some(sample_from_probs_with_rng(&residual, &mut self.rng));
                        break;
                    }
                }
            }

            self.stats.accepted += accepted as u64;
            let committed = context.len();

            if let Some(reject_i) = rejected_at {
                let keep = committed + reject_i;
                self.target.truncate_cache_len(keep);
                if let Some(draft) = self.draft.as_mut() {
                    draft.truncate_cache_len(keep);
                }
                let repl = replacement.expect("replacement token");
                target_logits = self.sync_forward(repl, gpu, vocab, &mut draft_logits);

                for &t in &proposal.tokens[..reject_i] {
                    if !self.push_token(
                        t,
                        eos,
                        max_new_tokens,
                        &mut emitted,
                        &mut context,
                        &mut emit,
                    ) {
                        return;
                    }
                }
                if !self.push_token(
                    repl,
                    eos,
                    max_new_tokens,
                    &mut emitted,
                    &mut context,
                    &mut emit,
                ) {
                    return;
                }
            } else {
                for &t in &proposal.tokens {
                    if !self.push_token(
                        t,
                        eos,
                        max_new_tokens,
                        &mut emitted,
                        &mut context,
                        &mut emit,
                    ) {
                        return;
                    }
                }
                if emitted >= max_new_tokens {
                    return;
                }
                let bonus_logits = &verify_rows[drafted - 1];
                let bonus = if greedy_verify {
                    greedy_argmax(bonus_logits)
                } else {
                    self.sample_from_target(bonus_logits)
                };
                if !self.push_token(
                    bonus,
                    eos,
                    max_new_tokens,
                    &mut emitted,
                    &mut context,
                    &mut emit,
                ) {
                    return;
                }
                if emitted >= max_new_tokens {
                    return;
                }
                target_logits = self.sync_forward(bonus, gpu, vocab, &mut draft_logits);
            }
        }
    }

    fn propose_draft(
        &mut self,
        k: usize,
        gpu: Option<&GpuContext>,
        vocab: usize,
        draft_logits: &mut Vec<f32>,
    ) -> DraftProposal {
        let mut tokens = Vec::with_capacity(k);
        let mut dists = Vec::with_capacity(k);
        for _ in 0..k {
            let dist = if self.sampler.is_greedy() {
                let mut one = vec![0.0f32; vocab];
                let t = greedy_argmax(draft_logits);
                if (t as usize) < vocab {
                    one[t as usize] = 1.0;
                }
                one
            } else {
                self.sampler.distribution(draft_logits)
            };
            let token = if self.sampler.is_greedy() {
                greedy_argmax(draft_logits)
            } else {
                sample_from_probs_with_rng(&dist, &mut self.rng)
            };
            tokens.push(token);
            dists.push(dist);
            let draft = self.draft.as_mut().expect("draft model");
            let logits = draft.forward_slot(&[token], 0, gpu);
            *draft_logits = last_row(&logits, vocab);
        }
        DraftProposal { tokens, dists }
    }

    fn sample_from_target(&mut self, logits: &[f32]) -> u32 {
        if self.sampler.is_greedy() {
            greedy_argmax(logits)
        } else {
            let probs = self.sampler.distribution(logits);
            sample_from_probs_with_rng(&probs, &mut self.rng)
        }
    }

    fn sync_forward(
        &mut self,
        token: u32,
        gpu: Option<&GpuContext>,
        vocab: usize,
        draft_logits: &mut Vec<f32>,
    ) -> Vec<f32> {
        let logits = self.target.forward_slot(&[token], 0, gpu);
        if let Some(draft) = self.draft.as_mut() {
            let d = draft.forward_slot(&[token], 0, gpu);
            *draft_logits = last_row(&d, vocab);
        }
        last_row(&logits, vocab)
    }

    fn push_token(
        &mut self,
        token: u32,
        eos: Option<u32>,
        max_new_tokens: usize,
        emitted: &mut usize,
        context: &mut Vec<u32>,
        emit: &mut impl FnMut(u32) -> bool,
    ) -> bool {
        if *emitted >= max_new_tokens {
            return false;
        }
        if !emit(token) {
            return false;
        }
        *emitted += 1;
        self.stats.emitted += 1;
        context.push(token);
        Some(token) != eos
    }
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    Sampler::greedy().sample(logits)
}

fn last_row(logits: &Tensor, vocab: usize) -> Vec<f32> {
    let slice = logits.as_f32_slice();
    let n = logits.shape()[0] - 1;
    slice[n * vocab..(n + 1) * vocab].to_vec()
}

fn split_rows(logits: &Tensor, vocab: usize) -> Vec<Vec<f32>> {
    let rows = logits.shape()[0];
    let slice = logits.as_f32_slice();
    (0..rows)
        .map(|i| slice[i * vocab..(i + 1) * vocab].to_vec())
        .collect()
}

/// Greedy speculative decoding over a draft model.
///
/// Compatibility wrapper around [`SpeculativeDecoder`].
pub fn speculative_generate_greedy(
    target: &mut Model,
    draft: &mut Model,
    prompt: &[u32],
    max_new_tokens: usize,
    k: usize,
) -> (Vec<u32>, SpeculativeStats) {
    let mut decoder = SpeculativeDecoder::new(target, draft, k);
    let tokens = decoder.generate(prompt, max_new_tokens, None);
    (tokens, decoder.stats())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Linear;
    use crate::ModelConfig;
    use bitllm_tensor::Tensor;

    fn fill_linear(linear: &mut Linear, seed: u32) {
        let n = linear.weight.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(1103515245).wrapping_add(seed) % 1000) as f32;
                (x / 1000.0 - 0.5) * 0.2
            })
            .collect();
        linear.weight = Tensor::from_slice(&data, linear.weight.shape());
    }

    fn randomize_model(model: &mut Model, salt: u32) {
        let n = model.embedding.weight.num_elements();
        let data: Vec<f32> = (0..n)
            .map(|i| ((((i as u32).wrapping_add(salt) * 17) % 97) as f32 / 97.0 - 0.5) * 0.3)
            .collect();
        model.embedding.weight = Tensor::from_slice(&data, model.embedding.weight.shape());
        fill_linear(&mut model.lm_head, 99 + salt);
        for (li, layer) in model.layers.iter_mut().enumerate() {
            let s = (li as u32 + 1) * 17 + salt;
            fill_linear(&mut layer.attention.q_proj, s);
            fill_linear(&mut layer.attention.k_proj, s + 1);
            fill_linear(&mut layer.attention.v_proj, s + 2);
            fill_linear(&mut layer.attention.o_proj, s + 3);
            fill_linear(&mut layer.ffn_up, s + 4);
            fill_linear(&mut layer.ffn_gate, s + 5);
            fill_linear(&mut layer.ffn_down, s + 6);
        }
    }

    fn divergent_draft(config: &ModelConfig) -> Model {
        let mut draft = Model::new(config.clone());
        randomize_model(&mut draft, 123);
        draft
    }

    #[test]
    fn test_speculative_matches_greedy() {
        let config = ModelConfig::tiny_test();

        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 1);
        let expected = target.generate(&[0, 1, 2], 20, &Sampler::greedy());

        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 1);
        let mut draft = divergent_draft(&config);
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, 4);
        let got = decoder.generate(&[0, 1, 2], 20, None);

        assert_eq!(got, expected, "speculative output diverged from greedy");
        assert!(
            decoder.acceptance_rate() < 1.0,
            "draft should not agree with the target: {}",
            decoder.acceptance_rate()
        );
    }

    #[test]
    fn test_speculative_all_accept_bonus_path() {
        let config = ModelConfig::tiny_test();

        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 7);
        let expected = target.generate(&[0, 1, 2], 15, &Sampler::greedy());

        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 7);
        let mut draft = Model::new(config.clone());
        randomize_model(&mut draft, 7);
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, 3);

        let got = decoder.generate(&[0, 1, 2], 15, None);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 15);
        assert_eq!(decoder.acceptance_rate(), 1.0);
    }

    #[test]
    fn test_speculative_eos_stops() {
        let config = ModelConfig::tiny_test();
        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 1);
        let first = target.generate(&[0, 1], 1, &Sampler::greedy())[0];

        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 1);
        let mut draft = divergent_draft(&config);
        let mut decoder = SpeculativeDecoder::new(&mut target, &mut draft, 4);
        let got = decoder.generate(&[0, 1], 12, Some(first));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], first);
    }

    #[test]
    fn test_speculative_deterministic() {
        let config = ModelConfig::tiny_test();
        let mut t1 = Model::new(config.clone());
        randomize_model(&mut t1, 3);
        let mut d1 = divergent_draft(&config);
        let mut s1 = SpeculativeDecoder::new(&mut t1, &mut d1, 2);
        let got1 = s1.generate(&[1, 2, 3], 10, None);

        let mut t2 = Model::new(config.clone());
        randomize_model(&mut t2, 3);
        let mut d2 = divergent_draft(&config);
        let mut s2 = SpeculativeDecoder::new(&mut t2, &mut d2, 2);
        let got2 = s2.generate(&[1, 2, 3], 10, None);

        assert_eq!(got1, got2);
    }

    #[test]
    fn ngram_greedy_matches_target() {
        let config = ModelConfig::tiny_test();
        let prompt = [1u32, 2, 3, 1, 2, 3];
        let mut target = Model::new(config.clone());
        randomize_model(&mut target, 5);
        let expected = target.generate(&prompt, 16, &Sampler::greedy());

        let mut target = Model::new(config);
        randomize_model(&mut target, 5);
        let mut decoder = SpeculativeDecoder::ngram(&mut target, 4, 3);
        let got = decoder.generate(&prompt, 16, None);
        assert_eq!(got, expected);
    }

    #[test]
    fn ngram_finds_recent_continuation() {
        let ctx = [1, 2, 3, 9, 1, 2, 3];
        assert_eq!(ngram_propose(&ctx, 3, 2), vec![9, 1]);
        let ctx2 = [1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(ngram_propose(&ctx2, 3, 4), vec![4, 5, 1, 2]);
        assert!(ngram_propose(&[1, 2], 3, 4).is_empty());
    }

    #[test]
    fn residual_distribution_is_normalized() {
        let p_t = vec![0.5, 0.3, 0.2];
        let p_d = vec![0.1, 0.6, 0.3];
        let r = residual_distribution(&p_t, &p_d);
        let sum: f32 = r.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(r[0] > 0.0);
        assert_eq!(r[1], 0.0);
        assert_eq!(r[2], 0.0);
    }
}
