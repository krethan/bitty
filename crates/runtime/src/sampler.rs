use bitllm_tensor::simd;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cell::RefCell;

#[derive(Debug, Clone)]
pub enum SamplingStrategy {
    Greedy,
    Temperature { temperature: f32 },
    TopK { k: usize, temperature: f32 },
    TopP { p: f32, temperature: f32 },
}

#[derive(Debug, Clone)]
pub struct Sampler {
    strategy: SamplingStrategy,
    seed: Option<u64>,
    rng: RefCell<Option<StdRng>>,
}

impl Sampler {
    pub fn new(strategy: SamplingStrategy) -> Self {
        Self {
            strategy,
            seed: None,
            rng: RefCell::new(None),
        }
    }

    pub fn greedy() -> Self {
        Self::new(SamplingStrategy::Greedy)
    }

    pub fn temperature(temp: f32) -> Self {
        Self::new(SamplingStrategy::Temperature { temperature: temp })
    }

    pub fn top_k(k: usize, temp: f32) -> Self {
        Self::new(SamplingStrategy::TopK {
            k,
            temperature: temp,
        })
    }

    pub fn top_p(p: f32, temp: f32) -> Self {
        Self::new(SamplingStrategy::TopP {
            p,
            temperature: temp,
        })
    }

    /// Seed the sampler so subsequent draws are deterministic.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self.rng = RefCell::new(Some(StdRng::seed_from_u64(seed)));
        self
    }

    pub fn seed(&self) -> Option<u64> {
        self.seed
    }

    pub fn sample(&self, logits: &[f32]) -> u32 {
        if self.is_greedy() {
            return greedy_sample(logits);
        }
        if self.rng.borrow().is_some() {
            let mut rng = self.rng.borrow_mut();
            self.sample_with_rng(logits, rng.as_mut().unwrap())
        } else {
            self.sample_with_rng(logits, &mut rand::thread_rng())
        }
    }

    /// Sample using an explicit RNG (speculative decoding / tests).
    pub fn sample_with_rng<R: Rng>(&self, logits: &[f32], rng: &mut R) -> u32 {
        match &self.strategy {
            SamplingStrategy::Greedy => greedy_sample(logits),
            SamplingStrategy::Temperature { temperature } if *temperature <= 0.0 => {
                greedy_sample(logits)
            }
            SamplingStrategy::TopK { k, temperature } if *temperature > 0.0 => {
                sample_top_k(logits, *k, *temperature, rng)
            }
            _ => {
                let probs = self.distribution(logits);
                sample_from_probs_with_rng(&probs, rng)
            }
        }
    }

    pub fn strategy(&self) -> &SamplingStrategy {
        &self.strategy
    }

    /// True when this sampler always returns the logit argmax.
    pub fn is_greedy(&self) -> bool {
        match &self.strategy {
            SamplingStrategy::Greedy => true,
            SamplingStrategy::Temperature { temperature }
            | SamplingStrategy::TopK { temperature, .. }
            | SamplingStrategy::TopP { temperature, .. } => *temperature <= 0.0,
        }
    }

    /// Next-token distribution used by [`Self::sample`]. Greedy is one-hot at
    /// the argmax; temperature / top-k / top-p match the truncated softmax
    /// those samplers draw from.
    pub fn distribution(&self, logits: &[f32]) -> Vec<f32> {
        match &self.strategy {
            SamplingStrategy::Greedy => one_hot(logits),
            SamplingStrategy::Temperature { temperature } => {
                if *temperature <= 0.0 {
                    one_hot(logits)
                } else {
                    softmax(logits, *temperature)
                }
            }
            SamplingStrategy::TopK { k, temperature } => {
                if *temperature <= 0.0 {
                    one_hot(logits)
                } else {
                    top_k_distribution(logits, *k, *temperature)
                }
            }
            SamplingStrategy::TopP { p, temperature } => {
                if *temperature <= 0.0 {
                    one_hot(logits)
                } else {
                    top_p_distribution(logits, *p, *temperature)
                }
            }
        }
    }
}

fn one_hot(logits: &[f32]) -> Vec<f32> {
    let mut probs = vec![0.0f32; logits.len()];
    if !probs.is_empty() {
        probs[greedy_sample(logits) as usize] = 1.0;
    }
    probs
}

/// Index of the largest logit; ties resolve to the lowest index.
pub fn argmax(logits: &[f32]) -> u32 {
    greedy_sample(logits)
}

/// Sparse top-k draw. Produces the same token as sampling the dense
/// [`top_k_distribution`] whenever the selected set is unambiguous, without
/// allocating vocab-sized scratch buffers.
fn sample_top_k<R: Rng>(logits: &[f32], k: usize, temperature: f32, rng: &mut R) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let k = k.min(n);
    let mut top = top_k_indices(logits, k);
    let max_val = top
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let inv_temp = 1.0 / temperature;
    for e in top.iter_mut() {
        e.1 = ((e.1 - max_val) * inv_temp).exp();
    }
    let sum: f32 = top.iter().map(|e| e.1).sum();
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    top.sort_unstable_by_key(|e| e.0);
    let r: f32 = rng.gen();
    if r <= 0.0 && top.first().is_none_or(|e| e.0 != 0) {
        return 0;
    }
    let mut cumsum = 0.0f32;
    for &(i, p) in &top {
        cumsum += p * inv_sum;
        if r <= cumsum {
            return i as u32;
        }
    }
    n as u32 - 1
}

/// The `k` largest `(index, logit)` pairs, kept in a bounded min-heap.
pub fn top_k_indices(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let mut heap: Vec<(usize, f32)> = logits[..k].iter().copied().enumerate().collect();
    let sift = |h: &mut [(usize, f32)], mut i: usize| loop {
        let l = 2 * i + 1;
        if l >= h.len() {
            break;
        }
        let r = l + 1;
        let c = if r < h.len() && h[r].1 < h[l].1 { r } else { l };
        if h[c].1 < h[i].1 {
            h.swap(c, i);
            i = c;
        } else {
            break;
        }
    };
    for i in (0..k / 2).rev() {
        sift(&mut heap, i);
    }
    for (i, &v) in logits.iter().enumerate().skip(k) {
        if v > heap[0].1 {
            heap[0] = (i, v);
            sift(&mut heap, 0);
        }
    }
    heap
}

fn greedy_sample(logits: &[f32]) -> u32 {
    let max_val = simd::f32_max(logits);
    logits.iter().position(|&v| v == max_val).unwrap_or(0) as u32
}

fn top_k_distribution(logits: &[f32], k: usize, temperature: f32) -> Vec<f32> {
    let mut probs = vec![0.0f32; logits.len()];
    let k = k.min(logits.len());
    if k == 0 || logits.is_empty() {
        return probs;
    }
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.select_nth_unstable_by(k - 1, |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    indexed.truncate(k);

    let max_val = indexed
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let inv_temp = 1.0 / temperature;
    let mass: Vec<f32> = indexed
        .iter()
        .map(|&(_, v)| ((v - max_val) * inv_temp).exp())
        .collect();
    let sum: f32 = mass.iter().sum();
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for (i, p) in mass.iter().enumerate() {
        probs[indexed[i].0] = *p * inv_sum;
    }
    probs
}

fn top_p_distribution(logits: &[f32], p: f32, temperature: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; logits.len()];
    if logits.is_empty() {
        return out;
    }
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let n = indexed.len();
    let inv_temp = 1.0 / temperature;
    let max_val = indexed[0].1;
    let mut probs = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for (i, &(_, v)) in indexed.iter().enumerate() {
        let prob = ((v - max_val) * inv_temp).exp();
        probs[i] = prob;
        sum += prob;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p_i in probs.iter_mut() {
        *p_i *= inv_sum;
    }

    let mut cumsum = 0.0;
    let mut cutoff = n;
    for (i, &prob) in probs.iter().enumerate() {
        cumsum += prob;
        if cumsum >= p {
            cutoff = i + 1;
            break;
        }
    }

    let sum2: f32 = probs[..cutoff].iter().sum();
    let inv_sum2 = if sum2 > 0.0 { 1.0 / sum2 } else { 0.0 };
    for i in 0..cutoff {
        out[indexed[i].0] = probs[i] * inv_sum2;
    }
    out
}

pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let n = logits.len();
    let max_logit = simd::f32_max(logits);
    let inv_temp = 1.0 / temperature;
    let mut probs = vec![0.0f32; n];
    for i in 0..n {
        probs[i] = (logits[i] - max_logit) * inv_temp;
    }
    simd::f32_exp_inplace(&mut probs);
    let sum = simd::f32_sum(&probs);
    simd::f32_scale_inplace(&mut probs, 1.0 / sum);
    probs
}

pub fn sample_from_probs_with_rng<R: Rng>(probs: &[f32], rng: &mut R) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let r: f32 = rng.gen();
    let mut cumsum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r <= cumsum {
            return i as u32;
        }
    }
    probs.len() as u32 - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy() {
        let logits = vec![1.0, 3.0, 2.0, 0.5];
        assert_eq!(greedy_sample(&logits), 1);
    }

    #[test]
    fn test_greedy_all_equal() {
        let logits = vec![1.0, 1.0, 1.0];
        assert_eq!(greedy_sample(&logits), 0);
    }

    #[test]
    fn test_softmax_sums_to_one() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs = softmax(&logits, 1.0);
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "softmax should sum to 1, got {}",
            sum
        );
    }

    #[test]
    fn test_temperature_affects_distribution() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs_hot = softmax(&logits, 2.0);
        let probs_cold = softmax(&logits, 0.5);
        assert!(
            probs_cold[2] > probs_hot[2],
            "colder temperature should concentrate more on argmax"
        );
    }

    #[test]
    fn greedy_distribution_is_one_hot() {
        let logits = vec![0.1, 2.0, 0.5];
        let probs = Sampler::greedy().distribution(&logits);
        assert_eq!(probs, vec![0.0, 1.0, 0.0]);
        assert!(Sampler::greedy().is_greedy());
        assert!(Sampler::temperature(0.0).is_greedy());
        assert!(!Sampler::temperature(0.8).is_greedy());
    }

    #[test]
    fn top_k_distribution_zeros_tail() {
        let logits = vec![0.1, 3.0, 2.0, 0.0];
        let probs = Sampler::top_k(2, 1.0).distribution(&logits);
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[3], 0.0);
        assert!(probs[1] > 0.0 && probs[2] > 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn seeded_temperature_is_deterministic() {
        let logits = vec![0.1, 0.2, 0.3, 1.5, 0.4];
        let a = Sampler::temperature(0.8).with_seed(42);
        let b = Sampler::temperature(0.8).with_seed(42);
        let seq_a: Vec<u32> = (0..16).map(|_| a.sample(&logits)).collect();
        let seq_b: Vec<u32> = (0..16).map(|_| b.sample(&logits)).collect();
        assert_eq!(seq_a, seq_b);
    }
}
