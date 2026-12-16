//! Dynamic multi-tier expert placement.
//!
//! Tracks which routed experts are being selected, keeps the hottest set resident in
//! the fastest tier, and produces the prefetch plan for the next layer while the
//! current one is still computing.
//!
//! Determinism: every ordering is over `BTreeMap` keys or explicit `(hits, last_used,
//! key)` tuples, never over a hash map's iteration order or a float comparison. Two
//! runs over the same token stream produce the same resident set.

use std::collections::{BTreeMap, VecDeque};

/// Identifies one routed expert in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

impl ExpertKey {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self {
            layer: layer as u16,
            expert: expert as u16,
        }
    }
}

/// Where an expert currently lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertTier {
    /// Fastest tier: resident, never re-fetched during normal operation.
    Hot,
    /// Master store: marshalled from here on a miss.
    Warm,
    /// Backing store on disk: a miss here costs a page-in.
    Cold,
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertStat {
    pub tier: ExpertTier,
    pub size_bytes: usize,
    /// Selections inside the sliding window.
    pub hits_in_window: u64,
    /// Lifetime selections (diagnostic only, not part of the ranking).
    pub hits_total: u64,
    /// Token index of the most recent selection.
    pub last_used: u64,
}

/// Residency policy. `Lru` is the previous pure frequency/recency ranking; `Slru`
/// adds probationary/protected segments, a saturating frequency sketch and
/// co-activation transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Lru,
    Slru,
}

/// Which SLRU segment an expert sits in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Segment {
    /// Admission window: every newly resident expert starts here.
    Probationary,
    /// Promoted by a second hit inside the window; never evicted for a first-touch.
    Protected,
}

/// Sliding-window budget and hot-set capacity.
#[derive(Debug, Clone, Copy)]
pub struct PlacementConfig {
    /// Bytes available for resident routed experts.
    pub hot_budget_bytes: usize,
    /// Number of token observations kept for the frequency window.
    pub window_tokens: usize,
    /// A cold expert must be selected at least this many times inside the window
    /// before it is promoted over an incumbent.
    pub promote_min_hits: u64,
    pub policy: Policy,
}

impl Default for PlacementConfig {
    fn default() -> Self {
        Self {
            hot_budget_bytes: 5_400_000_000,
            window_tokens: 256,
            promote_min_hits: 2,
            policy: Policy::Slru,
        }
    }
}

/// What the scheduler should do before the next layer runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefetchPlan {
    /// Experts to fetch into the hot tier, in priority order (highest first).
    pub fetch: Vec<ExpertKey>,
    pub fetch_bytes: usize,
    /// Experts already resident: no transfer needed.
    pub hits: Vec<ExpertKey>,
    /// Experts that must be evicted to make room, coldest first.
    pub evict: Vec<ExpertKey>,
}

/// Placement arbiter for all routed experts of a model.
#[derive(Debug, Clone)]
pub struct PlacementEngine {
    cfg: PlacementConfig,
    stats: BTreeMap<ExpertKey, ExpertStat>,
    /// Sliding window of selections: (token, key). Old entries are popped and their
    /// window counters decremented, so no decay arithmetic is needed.
    window: VecDeque<(u64, ExpertKey)>,
    resident_bytes: usize,
    tokens_seen: u64,
    hits_total: u64,
    misses_total: u64,
    /// 4-bit saturating frequency sketch, one byte per (layer, expert); halved every
    /// `AGING_TOKENS` tokens so old bursts fade instead of pinning a slot forever.
    freq: Vec<u8>,
    strata: BTreeMap<ExpertKey, Segment>,
    /// (layer, from_top1, to_top1) co-activation counts between adjacent layers.
    transitions: BTreeMap<(u16, u16, u16), u32>,
    last_top1: Option<ExpertKey>,
}

impl PlacementEngine {
    pub fn new(cfg: PlacementConfig) -> Self {
        Self {
            cfg,
            stats: BTreeMap::new(),
            window: VecDeque::with_capacity(cfg.window_tokens.max(1)),
            resident_bytes: 0,
            tokens_seen: 0,
            hits_total: 0,
            misses_total: 0,
            freq: Vec::new(),
            strata: BTreeMap::new(),
            transitions: BTreeMap::new(),
            last_top1: None,
        }
    }

    pub fn config(&self) -> PlacementConfig {
        self.cfg
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits_total + self.misses_total;
        if total == 0 {
            0.0
        } else {
            self.hits_total as f64 / total as f64
        }
    }

    /// Registers an expert's existence and footprint (called once during model load).
    pub fn register(&mut self, key: ExpertKey, size_bytes: usize) {
        let idx = key.layer as usize * 128 + key.expert as usize;
        if self.freq.len() <= idx {
            self.freq.resize(idx + 1, 0);
        }
        self.stats.entry(key).or_insert(ExpertStat {
            tier: ExpertTier::Cold,
            size_bytes,
            hits_in_window: 0,
            hits_total: 0,
            last_used: 0,
        });
    }

    pub fn tier(&self, key: ExpertKey) -> Option<ExpertTier> {
        self.stats.get(&key).map(|s| s.tier)
    }

    fn push_window(&mut self, token: u64, key: ExpertKey) {
        self.window.push_back((token, key));
        if let Some(s) = self.stats.get_mut(&key) {
            s.hits_in_window += 1;
        }
        while self.window.len() > self.cfg.window_tokens.max(1) {
            if let Some((_, old)) = self.window.pop_front() {
                if let Some(s) = self.stats.get_mut(&old) {
                    s.hits_in_window = s.hits_in_window.saturating_sub(1);
                }
            }
        }
    }

    /// Advances the token counter (call once per generated token, before its layers).
    pub fn begin_token(&mut self) -> u64 {
        self.tokens_seen += 1;
        const AGING_TOKENS: u64 = 64;
        if self.tokens_seen.is_multiple_of(AGING_TOKENS) {
            for v in self.freq.iter_mut() {
                *v >>= 1;
            }
        }
        self.tokens_seen
    }

    /// Saturating frequency for one expert (0..15).
    pub fn frequency(&self, key: ExpertKey) -> u8 {
        let idx = key.layer as usize * 128 + key.expert as usize;
        self.freq.get(idx).copied().unwrap_or(0)
    }

    fn bump_frequency(&mut self, key: ExpertKey) {
        let idx = key.layer as usize * 128 + key.expert as usize;
        if self.freq.len() <= idx {
            self.freq.resize(idx + 1, 0);
        }
        let v = self.freq[idx];
        self.freq[idx] = (v + 1).min(15);
    }

    /// Experts most often co-activated with `active` at `layer + 1`, best first.
    pub fn predict_coactivated(&self, layer: usize, active: &[u32]) -> Vec<u32> {
        let mut score: BTreeMap<u16, u32> = BTreeMap::new();
        for (l, from, to) in self.transitions.keys() {
            if *l as usize != layer {
                continue;
            }
            if active.contains(&(*from as u32)) {
                let c = self.transitions[&(*l, *from, *to)];
                *score.entry(*to).or_insert(0) += c;
            }
        }
        let mut v: Vec<(u32, u16)> = score.into_iter().map(|(e, c)| (c, e)).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        v.into_iter().map(|(_, e)| e as u32).collect()
    }

    /// Records one layer's routing decision and returns the plan for *the next* layer:
    /// which experts are missing, what to evict to fit them, and the transfer size.
    ///
    /// `selected` is the router output for this layer, in descending weight order.
    pub fn plan_and_record(&mut self, token: u64, selected: &[(ExpertKey, f32)]) -> PrefetchPlan {
        let mut plan = PrefetchPlan::default();

        for &(key, _) in selected {
            self.push_window(token, key);
            self.bump_frequency(key);
            if let Some(s) = self.stats.get_mut(&key) {
                s.last_used = token;
                s.hits_total += 1;
            }
            // A resident expert that is hit again is promoted out of probation:
            // promotion cannot happen only at admission, or nothing ever leaves it.
            if self.cfg.policy == Policy::Slru {
                let promoted = self
                    .stats
                    .get(&key)
                    .map(|s| {
                        s.tier == ExpertTier::Hot && s.hits_in_window >= self.cfg.promote_min_hits
                    })
                    .unwrap_or(false);
                if promoted && self.strata.get(&key) != Some(&Segment::Protected) {
                    self.strata.insert(key, Segment::Protected);
                }
            }
        }

        // Co-activation: which expert follows which between adjacent layers.
        if let Some(&(top1, _)) = selected.first() {
            if let Some(prev) = self.last_top1 {
                if prev.layer as usize + 1 == top1.layer as usize {
                    *self
                        .transitions
                        .entry((prev.layer, prev.expert, top1.expert))
                        .or_insert(0) += 1;
                }
            }
            self.last_top1 = Some(top1);
        }

        // Count this layer's accesses against residency *before* promotion, so the hit
        // rate reflects what actually had to be fetched.
        for &(key, _) in selected {
            match self.stats.get(&key).map(|s| s.tier) {
                Some(ExpertTier::Hot) => {
                    self.hits_total += 1;
                    plan.hits.push(key);
                }
                _ => {
                    self.misses_total += 1;
                    plan.fetch.push(key);
                }
            }
        }

        // Fill-then-replace. While there is room, a miss is promoted immediately: an
        // empty cache should never serve from the slow tier. Once the budget binds,
        // a newcomer only displaces an incumbent it out-ranks in the window, so a
        // one-off selection cannot thrash out a working set.
        let mut ordered: Vec<(usize, ExpertKey)> = selected
            .iter()
            .enumerate()
            .filter(|(_, (k, _))| {
                self.stats
                    .get(k)
                    .map(|s| s.tier != ExpertTier::Hot)
                    .unwrap_or(false)
            })
            .map(|(i, (k, _))| (i, *k))
            .collect();
        ordered.sort_by_key(|(i, _)| *i); // router order: strongest expert first

        for (_, key) in ordered {
            let Some(size) = self.stats.get(&key).map(|s| s.size_bytes) else {
                continue;
            };
            let newcomer_hits = self.stats.get(&key).map(|s| s.hits_in_window).unwrap_or(0);

            while self.resident_bytes + size > self.cfg.hot_budget_bytes {
                // Candidate ordering. LRU policy reproduces the previous ranking exactly.
                // SLRU ranks by segment first: probationary experts are evicted before
                // protected ones, so a first-touch outlier can never displace a
                // power-law expert.
                let mut candidates: Vec<(u8, u8, u64, u64, ExpertKey)> = self
                    .stats
                    .iter()
                    .filter(|(k, s)| {
                        s.tier == ExpertTier::Hot && !selected.iter().any(|(sel, _)| sel == *k)
                    })
                    .map(|(k, s)| {
                        let seg = match self.cfg.policy {
                            Policy::Lru => 0,
                            Policy::Slru => match self.strata.get(k) {
                                Some(Segment::Protected) => 1,
                                _ => 0,
                            },
                        };
                        let f = match self.cfg.policy {
                            Policy::Lru => 0,
                            Policy::Slru => self.frequency(*k),
                        };
                        (seg, f, s.hits_in_window, s.last_used, *k)
                    })
                    .collect();
                candidates.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then(a.1.cmp(&b.1))
                        .then(a.2.cmp(&b.2))
                        .then(a.3.cmp(&b.3))
                        .then(a.4.cmp(&b.4))
                });
                let Some(&(seg, _f, victim_hits, _, victim)) = candidates.first() else {
                    break;
                };
                // Anti-thrash: only displace a colder incumbent if the newcomer is
                // actually hotter, or has cleared the promotion bar. Under SLRU a
                // protected expert additionally requires the newcomer to clear the bar.
                let bar = newcomer_hits.max(self.cfg.promote_min_hits);
                if victim_hits >= bar || (seg == 1 && newcomer_hits < self.cfg.promote_min_hits) {
                    break;
                }
                if let Some(s) = self.stats.get_mut(&victim) {
                    s.tier = ExpertTier::Cold;
                    self.resident_bytes = self.resident_bytes.saturating_sub(s.size_bytes);
                    plan.evict.push(victim);
                }
            }

            if self.resident_bytes + size <= self.cfg.hot_budget_bytes {
                let hits = self.stats.get(&key).map(|s| s.hits_in_window).unwrap_or(0);
                let seg = if hits >= self.cfg.promote_min_hits {
                    Segment::Protected
                } else {
                    Segment::Probationary
                };
                if let Some(s) = self.stats.get_mut(&key) {
                    self.resident_bytes += s.size_bytes;
                    s.tier = ExpertTier::Hot;
                }
                self.strata.insert(key, seg);
            }
        }

        plan.fetch_bytes = plan
            .fetch
            .iter()
            .filter_map(|k| self.stats.get(k).map(|s| s.size_bytes))
            .sum::<usize>();

        plan
    }

    pub fn segment(&self, key: ExpertKey) -> Option<Segment> {
        self.strata.get(&key).copied()
    }

    /// Current resident set, hottest first (diagnostics / warm-start).
    pub fn hot_set(&self) -> Vec<ExpertKey> {
        let mut v: Vec<(u64, u64, ExpertKey)> = self
            .stats
            .iter()
            .filter(|(_, s)| s.tier == ExpertTier::Hot)
            .map(|(k, s)| (s.hits_in_window, s.last_used, *k))
            .collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        v.into_iter().map(|(_, _, k)| k).collect()
    }
}

#[cfg(test)]
mod slru_tests {
    use super::*;

    fn engine(policy: Policy, budget: usize) -> PlacementEngine {
        let mut e = PlacementEngine::new(PlacementConfig {
            hot_budget_bytes: budget,
            window_tokens: 64,
            promote_min_hits: 2,
            policy,
        });
        for l in 0..2usize {
            for x in 0..64usize {
                e.register(ExpertKey::new(l, x), 1000);
            }
        }
        e
    }

    /// A burst of one-off outliers must not evict a protected power-law expert.
    #[test]
    fn burst_cannot_evict_protected() {
        let mut e = engine(Policy::Slru, 20_000); // 20 slots
        let core = ExpertKey::new(0, 7);
        for t in 0..24u64 {
            let token = e.begin_token();
            e.plan_and_record(token, &[(core, 0.5)]);
            let _ = t;
        }
        assert_eq!(
            e.segment(core),
            Some(Segment::Protected),
            "core expert not promoted"
        );
        // 200 first-touch outliers, all distinct
        for x in 0..2usize {
            for i in 0..64usize {
                let token = e.begin_token();
                e.plan_and_record(token, &[(ExpertKey::new(x, i), 0.1)]);
            }
        }
        assert_eq!(
            e.segment(core),
            Some(Segment::Protected),
            "burst evicted a protected expert"
        );
        assert_eq!(
            e.tier(core),
            Some(ExpertTier::Hot),
            "core expert was evicted"
        );
    }

    /// Under pressure SLRU must keep at least as many hot experts resident as LRU.
    #[test]
    fn slru_resists_pollution_better_than_lru() {
        let mut metrics = Vec::new();
        for policy in [Policy::Lru, Policy::Slru] {
            let mut e = engine(policy, 10_000); // 10 slots
                                                // power-law traffic: experts 0..4 get most hits, 4..64 rare
            for t in 0..400u64 {
                let token = e.begin_token();
                let pick = (t % 5) as usize;
                e.plan_and_record(token, &[(ExpertKey::new(0, pick), 0.5)]);
                let rare = ExpertKey::new(1, (t % 60) as usize);
                e.plan_and_record(token, &[(rare, 0.1)]);
            }
            let protected = e.hot_set().iter().filter(|k| k.layer == 0).count();
            metrics.push((policy, e.hit_rate(), protected));
        }
        assert!(
            metrics[1].2 >= metrics[0].2,
            "SLRU kept fewer real experts than LRU: {:?}",
            metrics
        );
    }
}
