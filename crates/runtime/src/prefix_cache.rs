//! Bounded LRU cache of KV-cache prefixes.
//!
//! Repeated system prompts and multi-turn chats share a token prefix. After a
//! full prefill the runtime snapshots K/V for that prefix; a later request
//! whose prompt starts with the same tokens restores the snapshot and only
//! prefills the unmatched suffix. Both FP32 and Q8 KV caches are supported.
//! Entries are invalidated when the KV-cache dtype or model weights change.

use crate::kv_cache::{KvCache, KvCacheDType, KvPrefixSnapshot};
use std::collections::VecDeque;

/// Configuration for [`PrefixCache`].
#[derive(Clone, Debug)]
pub struct PrefixCacheConfig {
    /// Maximum number of stored prefixes.
    pub max_entries: usize,
    /// Soft memory budget in bytes. Oldest entries are evicted first.
    pub max_bytes: usize,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 32,
            max_bytes: 256 * 1024 * 1024,
        }
    }
}

impl PrefixCacheConfig {
    /// Build a config from a megabyte budget, keeping the default entry cap.
    pub fn with_mb(mb: usize) -> Self {
        Self {
            max_bytes: mb.saturating_mul(1024 * 1024).max(1),
            ..Self::default()
        }
    }
}

/// Hit/miss counters for prefix reuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_prefix_tokens: u64,
    pub computed_tokens: u64,
    pub entries: usize,
    pub bytes: usize,
    pub evictions: u64,
}

#[derive(Clone)]
struct PrefixEntry {
    tokens: Vec<u32>,
    snapshot: KvPrefixSnapshot,
    nbytes: usize,
}

/// Longest-matching-prefix KV cache with LRU eviction.
pub struct PrefixCache {
    config: PrefixCacheConfig,
    dtype: KvCacheDType,
    entries: Vec<PrefixEntry>,
    /// Indices into `entries`, least-recent at the front.
    lru: VecDeque<usize>,
    bytes: usize,
    hits: u64,
    misses: u64,
    cached_prefix_tokens: u64,
    computed_tokens: u64,
    evictions: u64,
}

impl PrefixCache {
    pub fn new(config: PrefixCacheConfig, dtype: KvCacheDType) -> Self {
        Self {
            config,
            dtype,
            entries: Vec::new(),
            lru: VecDeque::new(),
            bytes: 0,
            hits: 0,
            misses: 0,
            cached_prefix_tokens: 0,
            computed_tokens: 0,
            evictions: 0,
        }
    }

    pub fn dtype(&self) -> KvCacheDType {
        self.dtype
    }

    pub fn config(&self) -> &PrefixCacheConfig {
        &self.config
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            cached_prefix_tokens: self.cached_prefix_tokens,
            computed_tokens: self.computed_tokens,
            entries: self.entries.len(),
            bytes: self.bytes,
            evictions: self.evictions,
        }
    }

    /// Drop every entry. Called on model reload or KV-cache mode change.
    pub fn invalidate(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.bytes = 0;
    }

    /// Switch the cache to a new KV dtype and drop incompatible entries.
    pub fn set_dtype(&mut self, dtype: KvCacheDType) {
        if self.dtype != dtype {
            self.dtype = dtype;
            self.invalidate();
        }
    }

    /// Longest cached prefix of `tokens` with length `L < tokens.len()`.
    /// Returns `(L, snapshot)` on a hit. Records hit/miss stats for the lookup
    /// together with the subsequent suffix length.
    pub fn lookup(&mut self, tokens: &[u32]) -> Option<(usize, KvPrefixSnapshot)> {
        if tokens.len() < 2 {
            self.misses += 1;
            self.computed_tokens += tokens.len() as u64;
            return None;
        }
        let mut best_len = 0usize;
        let mut best_idx = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.snapshot.dtype != self.dtype {
                continue;
            }
            let matched = common_prefix_len(&entry.tokens, tokens);
            let usable = matched.min(entry.snapshot.len).min(tokens.len() - 1);
            if usable > best_len {
                best_len = usable;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(idx) if best_len > 0 => {
                self.touch(idx);
                self.hits += 1;
                self.cached_prefix_tokens += best_len as u64;
                self.computed_tokens += (tokens.len() - best_len) as u64;
                Some((best_len, self.entries[idx].snapshot.clone()))
            }
            _ => {
                self.misses += 1;
                self.computed_tokens += tokens.len() as u64;
                None
            }
        }
    }

    /// Store (or refresh) the KV snapshot for `tokens`.
    pub fn insert(&mut self, tokens: Vec<u32>, snapshot: KvPrefixSnapshot) {
        if tokens.is_empty() || snapshot.len == 0 {
            return;
        }
        if snapshot.dtype != self.dtype {
            return;
        }
        let nbytes = snapshot.nbytes();
        if nbytes > self.config.max_bytes {
            return;
        }
        if let Some(idx) = self.entries.iter().position(|e| e.tokens == tokens) {
            self.bytes = self.bytes.saturating_sub(self.entries[idx].nbytes);
            self.entries[idx] = PrefixEntry {
                tokens,
                snapshot,
                nbytes,
            };
            self.bytes += nbytes;
            self.touch(idx);
            self.evict_until_fit();
            return;
        }
        self.evict_until_fit_for(nbytes);
        let idx = self.entries.len();
        self.entries.push(PrefixEntry {
            tokens,
            snapshot,
            nbytes,
        });
        self.lru.push_back(idx);
        self.bytes += nbytes;
        self.evict_until_fit();
    }

    fn touch(&mut self, idx: usize) {
        if let Some(pos) = self.lru.iter().position(|&i| i == idx) {
            self.lru.remove(pos);
        }
        self.lru.push_back(idx);
    }

    fn evict_until_fit(&mut self) {
        while (self.entries.len() > self.config.max_entries || self.bytes > self.config.max_bytes)
            && !self.lru.is_empty()
        {
            self.evict_one();
        }
    }

    fn evict_until_fit_for(&mut self, incoming: usize) {
        while (self.entries.len() >= self.config.max_entries
            || self.bytes + incoming > self.config.max_bytes)
            && !self.lru.is_empty()
        {
            self.evict_one();
        }
    }

    fn evict_one(&mut self) {
        let Some(idx) = self.lru.pop_front() else {
            return;
        };
        if idx >= self.entries.len() {
            return;
        }
        self.bytes = self.bytes.saturating_sub(self.entries[idx].nbytes);
        self.entries.swap_remove(idx);
        self.evictions += 1;
        // swap_remove moved the last entry into `idx`; rewrite LRU indices.
        let last = self.entries.len();
        if idx != last {
            for slot in self.lru.iter_mut() {
                if *slot == last {
                    *slot = idx;
                }
            }
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Restore a prefix snapshot into `cache` slot `slot`.
pub fn restore_prefix(cache: &mut KvCache, slot: usize, snapshot: &KvPrefixSnapshot, len: usize) {
    cache.import_slot_prefix(slot, snapshot, len);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::KvCacheDType;
    use bitllm_tensor::Tensor;

    fn filled_cache(dtype: KvCacheDType, len: usize) -> KvCache {
        let mut cache = KvCache::with_dtype(1, 1, 16, 1, 4, dtype);
        for pos in 0..len {
            let k = Tensor::from_slice(&[pos as f32 + 0.1, 0.2, 0.3, 0.4], &[1, 1, 4]);
            let v = Tensor::from_slice(&[0.5, pos as f32 + 0.6, 0.7, 0.8], &[1, 1, 4]);
            cache.update(0, 0, &k, &v, pos);
        }
        cache.reserve(0, 0, len);
        cache
    }

    #[test]
    fn longest_prefix_and_lru_eviction() {
        let mut pc = PrefixCache::new(
            PrefixCacheConfig {
                max_entries: 2,
                max_bytes: 1 << 20,
            },
            KvCacheDType::Fp32,
        );
        let c1 = filled_cache(KvCacheDType::Fp32, 4);
        pc.insert(vec![1, 2, 3, 4], c1.export_slot_prefix(0, 4));
        let c2 = filled_cache(KvCacheDType::Fp32, 3);
        pc.insert(vec![9, 8, 7], c2.export_slot_prefix(0, 3));

        let hit = pc.lookup(&[1, 2, 3, 4, 5]).expect("shared prefix");
        assert_eq!(hit.0, 4);

        let miss = pc.lookup(&[0, 0, 0]);
        assert!(miss.is_none());

        // Third insert evicts the least-recently used entry ([9,8,7] was
        // touched only on insert; [1,2,3,4] was hit afterwards).
        let c3 = filled_cache(KvCacheDType::Fp32, 2);
        pc.insert(vec![5, 6], c3.export_slot_prefix(0, 2));
        assert_eq!(pc.stats().entries, 2);
        assert!(pc.lookup(&[9, 8, 7, 1]).is_none());
        assert_eq!(pc.lookup(&[1, 2, 3, 9]).unwrap().0, 3);
    }

    #[test]
    fn dtype_switch_invalidates() {
        let mut pc = PrefixCache::new(PrefixCacheConfig::default(), KvCacheDType::Fp32);
        let c = filled_cache(KvCacheDType::Fp32, 3);
        pc.insert(vec![1, 2, 3], c.export_slot_prefix(0, 3));
        pc.set_dtype(KvCacheDType::Q8);
        assert!(pc.lookup(&[1, 2, 3, 4]).is_none());
        assert_eq!(pc.stats().entries, 0);
    }
}
