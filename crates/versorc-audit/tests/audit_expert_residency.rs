//! Residency stress: heavy expert switching must respect the VRAM budget and
//! never leave an expert unaddressable.
use versorc_moe::runtime::expert_tier::{ExpertRegistry, ExpertTier};

#[test]
fn heavy_switching_stays_within_budget() {
    let n_experts = 64usize;
    let expert_bytes = 1 << 20; // 1 MiB each
    let budget = 8 << 20; // room for exactly 8
    let mut reg = ExpertRegistry::new(n_experts, expert_bytes, budget);

    let mut token = 0u64;
    let mut total_evictions = 0usize;
    // 20 000 routed hits across all experts, worst-case switching order
    for i in 0..20_000usize {
        token += 1;
        let id = (i * 37 + i / 7) % n_experts;
        let evicted = reg.note_hit(id, token).expect("note_hit");
        total_evictions += evicted.len();
        assert_eq!(
            reg.tier_of(id),
            Some(ExpertTier::VramHot),
            "hit must promote"
        );
        assert!(
            reg.resident_bytes() <= budget,
            "budget exceeded: {} > {}",
            reg.resident_bytes(),
            budget
        );
        assert!(reg.count(ExpertTier::VramHot) <= budget / expert_bytes);
        // every expert remains addressable regardless of tier
        assert!(reg.tier_of(id).is_some());
    }
    println!(
        "20k routed hits | evictions={} | resident={} B | vram={} ram={} cold={}",
        total_evictions,
        reg.resident_bytes(),
        reg.count(ExpertTier::VramHot),
        reg.count(ExpertTier::RamWarm),
        reg.count(ExpertTier::MmapCold)
    );
    assert!(total_evictions > 0, "stress pattern produced no switching");

    // idle sweep must free the pool without losing experts
    let demoted = reg.evict_idle(token + 10_000, 100);
    assert_eq!(reg.resident_bytes(), 0);
    assert_eq!(demoted.len(), 8);
    assert_eq!(reg.count(ExpertTier::VramHot), 0);
    assert_eq!(reg.len(), n_experts);
}

#[test]
fn budget_smaller_than_one_expert_does_not_thrash() {
    let mut reg = ExpertRegistry::new(4, 4 << 20, 1 << 20);
    let evicted = reg.note_hit(0, 1).expect("note_hit");
    assert!(evicted.is_empty());
    assert_eq!(
        reg.tier_of(0),
        Some(ExpertTier::RamWarm),
        "cannot fit: stays warm"
    );
    assert_eq!(reg.resident_bytes(), 0);
}
