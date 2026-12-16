//! Expert residency tiers for Mixture-of-Experts models.
//!
//! The dense INT4 path needs one buffer per layer; an MoE layer needs one per
//! *expert*, and the working set (top-k of E) is chosen per token. These types
//! describe where each expert currently lives and give the promotion/eviction
//! policy a home. No execution path uses them yet — the engine has no MoE
//! loader — so they exist as the typed foundation the router will drive.

/// Where an expert's weights currently reside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertTier {
    /// Resident in GPU memory (a Vulkan SSBO slot), usable without a copy.
    VramHot,
    /// Resident in system RAM, reachable by the CPU kernels.
    RamWarm,
    /// Only in the mmap'd container (local NVMe or a network peer): a page fault
    /// or a remote fetch is required before use.
    MmapCold,
}

impl ExpertTier {
    pub fn as_str(self) -> &'static str {
        match self {
            ExpertTier::VramHot => "vram_hot",
            ExpertTier::RamWarm => "ram_warm",
            ExpertTier::MmapCold => "mmap_cold",
        }
    }
}

/// Per-expert residency record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertMetadata {
    pub expert_id: usize,
    pub tier: ExpertTier,
    pub size_bytes: usize,
    pub last_used_token: u64,
}

/// LRU registry over a fixed VRAM budget.
///
/// Policy: every hit warms the expert toward `VramHot`; when the VRAM budget is
/// exceeded the least-recently-used *resident* expert is demoted to `RamWarm`.
/// Nothing is silently dropped — a demoted expert remains addressable through
/// its tier, which is why `tier_of` never returns `None`.
#[derive(Debug, Clone)]
pub struct ExpertRegistry {
    experts: Vec<ExpertMetadata>,
    vram_budget_bytes: usize,
    resident_bytes: usize,
}

impl ExpertRegistry {
    pub fn new(n_experts: usize, expert_bytes: usize, vram_budget_bytes: usize) -> Self {
        Self {
            experts: (0..n_experts)
                .map(|id| ExpertMetadata {
                    expert_id: id,
                    tier: ExpertTier::MmapCold,
                    size_bytes: expert_bytes,
                    last_used_token: 0,
                })
                .collect(),
            vram_budget_bytes,
            resident_bytes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.experts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    pub fn expert(&self, id: usize) -> Option<&ExpertMetadata> {
        self.experts.get(id)
    }

    pub fn tier_of(&self, id: usize) -> Option<ExpertTier> {
        self.experts.get(id).map(|e| e.tier)
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Records a routed hit and promotes the expert into VRAM if the budget
    /// allows, evicting the coldest resident expert first.
    pub fn note_hit(&mut self, id: usize, token: u64) -> Result<Vec<usize>, String> {
        let size = {
            let n = self.experts.len();
            let meta = self
                .experts
                .get_mut(id)
                .ok_or_else(|| format!("expert {} out of range ({})", id, n))?;
            meta.last_used_token = token;
            if meta.tier == ExpertTier::VramHot {
                return Ok(Vec::new());
            }
            meta.size_bytes
        };

        let mut evicted = Vec::new();
        while self.resident_bytes + size > self.vram_budget_bytes {
            // coldest resident expert, excluding the one being promoted
            let victim = self
                .experts
                .iter()
                .enumerate()
                .filter(|(i, e)| *i != id && e.tier == ExpertTier::VramHot)
                .min_by_key(|(_, e)| e.last_used_token)
                .map(|(i, _)| i);
            match victim {
                Some(v) => {
                    let victim_size = self.experts[v].size_bytes;
                    self.experts[v].tier = ExpertTier::RamWarm;
                    self.resident_bytes -= victim_size;
                    evicted.push(v);
                }
                None => break, // budget smaller than one expert: stay warm in RAM
            }
        }

        if self.resident_bytes + size <= self.vram_budget_bytes {
            self.experts[id].tier = ExpertTier::VramHot;
            self.resident_bytes += size;
        } else {
            self.experts[id].tier = ExpertTier::RamWarm;
        }
        Ok(evicted)
    }

    /// Demotes every resident expert colder than `token - max_idle` to RAM.
    pub fn evict_idle(&mut self, token: u64, max_idle: u64) -> Vec<usize> {
        let mut demoted = Vec::new();
        for (i, e) in self.experts.iter_mut().enumerate() {
            if e.tier == ExpertTier::VramHot && token.saturating_sub(e.last_used_token) > max_idle {
                e.tier = ExpertTier::RamWarm;
                self.resident_bytes -= e.size_bytes;
                demoted.push(i);
            }
        }
        demoted
    }

    pub fn count(&self, tier: ExpertTier) -> usize {
        self.experts.iter().filter(|e| e.tier == tier).count()
    }
}

/// Top-k expert selection from a router matrix.
///
/// `router_rows` is the row-major `ffn_gate_inp.weight` (`n_experts × d_model`).
/// Returns `(expert_id, weight)` sorted by descending logit, with the weights
/// renormalised over the selected set (softmax restricted to the top-k, which is
/// what llama.cpp does for MoE models with `expert_weights_norm`).
///
/// Ties break on the lower expert id so the selection is deterministic.
pub fn route_topk(
    router_rows: &[f32],
    n_experts: usize,
    d_model: usize,
    x: &[f32],
    k: usize,
) -> Result<Vec<(usize, f32)>, String> {
    if x.len() != d_model {
        return Err(format!("x has {} elements, expected {}", x.len(), d_model));
    }
    if router_rows.len() < n_experts * d_model {
        return Err(format!(
            "router matrix has {} elements, expected {}",
            router_rows.len(),
            n_experts * d_model
        ));
    }
    if k == 0 || k > n_experts {
        return Err(format!(
            "top-k {} out of range for {} experts",
            k, n_experts
        ));
    }

    let mut logits: Vec<(usize, f32)> = (0..n_experts)
        .map(|e| {
            let row = &router_rows[e * d_model..(e + 1) * d_model];
            let dot: f32 = row.iter().zip(x).map(|(w, v)| w * v).sum();
            (e, dot)
        })
        .collect();

    logits.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    logits.truncate(k);

    // Softmax over ALL experts (qwen3moe / qwen3next semantics), then top-k, then
    // renormalise the selected weights to sum to 1.0.
    let max = logits
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits.iter().map(|(e, v)| (*e, (v - max).exp())).collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("router softmax is degenerate".to_string());
    }
    for p in probs.iter_mut() {
        p.1 /= total;
    }
    probs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    probs.truncate(k);
    let kept: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !kept.is_finite() || kept <= 0.0 {
        return Err("selected router weights are degenerate".to_string());
    }
    for p in probs.iter_mut() {
        p.1 /= kept;
    }
    Ok(probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_respects_the_vram_budget() {
        // 4 experts x 1 MiB, budget fits exactly two.
        let mut reg = ExpertRegistry::new(4, 1 << 20, 2 << 20);
        assert_eq!(reg.count(ExpertTier::VramHot), 0);

        assert!(reg.note_hit(0, 1).unwrap().is_empty());
        assert!(reg.note_hit(1, 2).unwrap().is_empty());
        assert_eq!(reg.count(ExpertTier::VramHot), 2);
        assert_eq!(reg.resident_bytes(), 2 << 20);

        // third hit forces exactly one eviction, and it is the coldest (id 0)
        let evicted = reg.note_hit(2, 3).unwrap();
        assert_eq!(evicted, vec![0]);
        assert_eq!(reg.tier_of(0), Some(ExpertTier::RamWarm));
        assert_eq!(reg.tier_of(2), Some(ExpertTier::VramHot));
        assert_eq!(reg.resident_bytes(), 2 << 20);
    }

    #[test]
    fn repeat_hits_are_free_and_demote_nothing() {
        let mut reg = ExpertRegistry::new(2, 1024, 4096);
        reg.note_hit(0, 1).unwrap();
        assert!(reg.note_hit(0, 2).unwrap().is_empty());
        assert_eq!(reg.count(ExpertTier::VramHot), 1);
    }

    #[test]
    fn idle_experts_are_demoted_and_stay_addressable() {
        let mut reg = ExpertRegistry::new(3, 1024, 4096);
        reg.note_hit(0, 10).unwrap();
        reg.note_hit(1, 11).unwrap();
        let demoted = reg.evict_idle(100, 50);
        assert_eq!(demoted.len(), 2);
        assert_eq!(reg.resident_bytes(), 0);
        // still addressable: demotion is a tier change, never a drop
        assert_eq!(reg.tier_of(0), Some(ExpertTier::RamWarm));
        assert_eq!(reg.tier_of(2), Some(ExpertTier::MmapCold));
    }

    #[test]
    fn out_of_range_expert_is_an_error() {
        let mut reg = ExpertRegistry::new(2, 1024, 4096);
        assert!(reg.note_hit(7, 1).is_err());
        assert_eq!(reg.tier_of(7), None);
    }
}
