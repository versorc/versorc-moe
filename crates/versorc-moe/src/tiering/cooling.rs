//! Multi-tier thermal cooling governor with 70%-80% capacity reservation.

use crate::tiering::id::{BlockId, BlockKind};
use std::collections::BTreeMap;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryTier {
    VramHot = 0,    // Tier 0: Discrete GPU GDDR6 (75% reserved)
    DramWarm = 1,   // Tier 1: Host DDR5 Anonymous THP Arena (75% of free RAM reserved)
    ZramCool = 2,   // Tier 2: LZ4 Compressed RAM / MADV_PAGEOUT zram swap
    NvmeCold = 3,   // Tier 3: NVMe SSD mmap backing store
    RemotePeer = 4, // Tier 4: P2P Community Quota Peer
}

/// Budgets enforcing the 70%-80% device allocation rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceTierBudgets {
    pub vram_budget_bytes: u64,
    pub dram_budget_bytes: u64,
    pub zram_budget_bytes: u64,
}

/// Physical telemetry for host memory subsystem queried from Linux kernel sysfs/procfs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryTelemetry {
    pub total_dram_bytes: u64,
    pub available_dram_bytes: u64,
    pub zram_disksize_bytes: u64,
}

/// Probes physical host DRAM and zram capacity directly from Linux kernel without mock fallbacks.
pub fn probe_host_memory_telemetry() -> HostMemoryTelemetry {
    let mut total_dram_bytes = 0u64;
    let mut available_dram_bytes = 0u64;
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    total_dram_bytes = kb * 1024;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    available_dram_bytes = kb * 1024;
                }
            }
        }
    }
    let zram_disksize_bytes = std::fs::read_to_string("/sys/block/zram0/disksize")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);

    HostMemoryTelemetry {
        total_dram_bytes,
        available_dram_bytes,
        zram_disksize_bytes,
    }
}

impl DeviceTierBudgets {
    pub fn from_free_memory(
        free_vram: u64,
        critical_vram_pinned: u64,
        free_dram: u64,
        zram_cap: u64,
        ratio: f64,
    ) -> Self {
        let r = ratio.clamp(0.70, 0.80);
        let usable_vram = (free_vram as f64 * r) as u64;
        Self {
            vram_budget_bytes: usable_vram.saturating_sub(critical_vram_pinned),
            dram_budget_bytes: (free_dram as f64 * r) as u64,
            zram_budget_bytes: (zram_cap as f64 * r) as u64,
        }
    }

    /// Automatically constructs tier budgets by querying physical GPU, Linux DRAM, and zram telemetry.
    pub fn from_physical_telemetry(ratio: f64, critical_vram_pinned: u64) -> Self {
        let gpu = crate::tiering::vram_ash::probe_discrete_gpu_vram(ratio).ok();
        let free_vram = gpu.map(|g| g.total_device_local_bytes).unwrap_or(0);
        let host = probe_host_memory_telemetry();
        Self::from_free_memory(
            free_vram,
            critical_vram_pinned,
            host.available_dram_bytes,
            host.zram_disksize_bytes,
            ratio,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalEntry {
    pub tier: MemoryTier,
    pub temperature: u8, // 0..=255 saturating thermal score
    pub window_hits: u32,
    pub size_bytes: u64,
    pub last_access_tick: u64,
    pub pinned: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierTransition {
    pub id: BlockId,
    pub from: MemoryTier,
    pub to: MemoryTier,
    pub bytes: u64,
}

pub struct ThermalCoolingGovernor {
    pub budgets: DeviceTierBudgets,
    pub used_bytes: [u64; 5],
    entries: BTreeMap<BlockId, ThermalEntry>,
    half_life_ticks: u64,
    promote_min_hits: u32,
    current_tick: u64,
}

fn can_fit_tier(
    used_bytes: &[u64; 5],
    budgets: &DeviceTierBudgets,
    tier: MemoryTier,
    bytes: u64,
) -> bool {
    let used = used_bytes[tier as usize];
    match tier {
        MemoryTier::VramHot => used.saturating_add(bytes) <= budgets.vram_budget_bytes,
        MemoryTier::DramWarm => used.saturating_add(bytes) <= budgets.dram_budget_bytes,
        MemoryTier::ZramCool => used.saturating_add(bytes) <= budgets.zram_budget_bytes,
        MemoryTier::NvmeCold | MemoryTier::RemotePeer => true,
    }
}

impl ThermalCoolingGovernor {
    pub fn new(budgets: DeviceTierBudgets, half_life_ticks: u64, promote_min_hits: u32) -> Self {
        Self {
            budgets,
            used_bytes: [0; 5],
            entries: BTreeMap::new(),
            half_life_ticks: half_life_ticks.max(1),
            promote_min_hits: promote_min_hits.max(2),
            current_tick: 0,
        }
    }

    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    pub fn register_block(&mut self, id: BlockId, size_bytes: u64, initial_tier: MemoryTier) {
        // ISO Idempotency: if re-registering an existing BlockId, release its previous tier accounting first
        if let Some(prev) = self.entries.remove(&id) {
            self.used_bytes[prev.tier as usize] =
                self.used_bytes[prev.tier as usize].saturating_sub(prev.size_bytes);
        }

        let pinned = id.block_kind() == BlockKind::SharedExpert;

        // ISO Budget Enforcement at t=0: if initial_tier cannot fit size_bytes, cascade to the highest cooler tier that fits
        let effective_tier =
            if can_fit_tier(&self.used_bytes, &self.budgets, initial_tier, size_bytes) {
                initial_tier
            } else {
                let candidates = [
                    MemoryTier::DramWarm,
                    MemoryTier::ZramCool,
                    MemoryTier::NvmeCold,
                ];
                candidates
                    .into_iter()
                    .find(|&t| {
                        t > initial_tier
                            && can_fit_tier(&self.used_bytes, &self.budgets, t, size_bytes)
                    })
                    .unwrap_or(MemoryTier::NvmeCold)
            };

        self.used_bytes[effective_tier as usize] =
            self.used_bytes[effective_tier as usize].saturating_add(size_bytes);
        self.entries.insert(
            id,
            ThermalEntry {
                tier: effective_tier,
                temperature: if pinned { 255 } else { 32 },
                window_hits: 0,
                size_bytes,
                last_access_tick: 0,
                pinned,
            },
        );
    }

    pub fn get_entry(&self, id: &BlockId) -> Option<&ThermalEntry> {
        self.entries.get(id)
    }

    /// Advances one Universal Tick: heats activated blocks, cools idle blocks, and emits transitions.
    pub fn advance_tick(&mut self, active: &[BlockId]) -> Vec<TierTransition> {
        self.current_tick += 1;
        let mut transitions = Vec::new();

        // ISO Deduplication Gate: prevent duplicate BlockIds in the same tick from double-heating or double-promoting
        let mut unique_active = std::collections::BTreeSet::new();
        for &id in active {
            unique_active.insert(id);
        }

        // 1. Heat activated blocks and accumulate window hits
        for &id in &unique_active {
            if let Some(e) = self.entries.get_mut(&id) {
                e.temperature = e.temperature.saturating_add(64);
                e.window_hits = e.window_hits.saturating_add(1);
                e.last_access_tick = self.current_tick;
            }
        }

        // 2. Periodic exponential cooling step (integer bit-shift: zero float rounding drift)
        if self.current_tick.is_multiple_of(self.half_life_ticks) {
            let ids: Vec<BlockId> = self.entries.keys().copied().collect();
            for id in ids {
                let (pinned, last_access, size_bytes, tier, mut temp, mut hits) = {
                    let Some(e) = self.entries.get(&id) else {
                        continue;
                    };
                    (
                        e.pinned,
                        e.last_access_tick,
                        e.size_bytes,
                        e.tier,
                        e.temperature,
                        e.window_hits,
                    )
                };
                if pinned {
                    continue;
                }
                if last_access < self.current_tick {
                    temp >>= 1;
                    hits >>= 1;
                }
                let preferred_demotion = match (tier, temp) {
                    (MemoryTier::VramHot, 0..=100) => Some(MemoryTier::DramWarm),
                    (MemoryTier::DramWarm, 0..=40) => Some(MemoryTier::ZramCool),
                    (MemoryTier::ZramCool, 0..=2) => Some(MemoryTier::NvmeCold),
                    _ => None,
                };

                if let Some(e) = self.entries.get_mut(&id) {
                    e.temperature = temp;
                    e.window_hits = hits;
                } else {
                    continue;
                }

                if let Some(pref_tier) = preferred_demotion {
                    // Anti-Thermal-Inversion Cascade: if preferred cooler tier is full, cascade down to ZramCool or NvmeCold
                    // so cold blocks are NEVER trapped inside a hotter tier.
                    let fallback_chain = [
                        MemoryTier::DramWarm,
                        MemoryTier::ZramCool,
                        MemoryTier::NvmeCold,
                    ];
                    if let Some(next_tier) = fallback_chain.into_iter().find(|&t| {
                        t >= pref_tier
                            && can_fit_tier(&self.used_bytes, &self.budgets, t, size_bytes)
                    }) {
                        if let Some(e) = self.entries.get_mut(&id) {
                            e.tier = next_tier;
                            self.used_bytes[tier as usize] =
                                self.used_bytes[tier as usize].saturating_sub(size_bytes);
                            self.used_bytes[next_tier as usize] =
                                self.used_bytes[next_tier as usize].saturating_add(size_bytes);
                            transitions.push(TierTransition {
                                id,
                                from: tier,
                                to: next_tier,
                                bytes: size_bytes,
                            });
                        }
                    }
                }
            }
        }

        // 3. Promote hot blocks exceeding `promote_min_hits` or newly activated cold blocks
        for &id in &unique_active {
            let (window_hits, tier, temp, size_bytes) = {
                let Some(e) = self.entries.get(&id) else {
                    continue;
                };
                (e.window_hits, e.tier, e.temperature, e.size_bytes)
            };
            if window_hits < self.promote_min_hits {
                continue;
            }
            let target = match tier {
                MemoryTier::DramWarm if temp >= 140 => Some(MemoryTier::VramHot),
                MemoryTier::ZramCool if temp >= 51 => Some(MemoryTier::DramWarm),
                MemoryTier::NvmeCold if temp >= 51 => {
                    if can_fit_tier(
                        &self.used_bytes,
                        &self.budgets,
                        MemoryTier::DramWarm,
                        size_bytes,
                    ) {
                        Some(MemoryTier::DramWarm)
                    } else {
                        Some(MemoryTier::ZramCool)
                    }
                }
                MemoryTier::NvmeCold if temp >= 2 => Some(MemoryTier::ZramCool),
                _ => None,
            };
            if let Some(mut up_tier) = target {
                // If DramWarm was requested but cannot fit, cascade promotion target to ZramCool
                if up_tier == MemoryTier::DramWarm
                    && !can_fit_tier(&self.used_bytes, &self.budgets, up_tier, size_bytes)
                    && tier == MemoryTier::NvmeCold
                    && can_fit_tier(
                        &self.used_bytes,
                        &self.budgets,
                        MemoryTier::ZramCool,
                        size_bytes,
                    )
                {
                    up_tier = MemoryTier::ZramCool;
                }
                if can_fit_tier(&self.used_bytes, &self.budgets, up_tier, size_bytes)
                    && up_tier != tier
                {
                    if let Some(entry) = self.entries.get_mut(&id) {
                        self.used_bytes[tier as usize] =
                            self.used_bytes[tier as usize].saturating_sub(size_bytes);
                        self.used_bytes[up_tier as usize] =
                            self.used_bytes[up_tier as usize].saturating_add(size_bytes);
                        entry.tier = up_tier;
                        transitions.push(TierTransition {
                            id,
                            from: tier,
                            to: up_tier,
                            bytes: size_bytes,
                        });
                    }
                }
            }
        }

        transitions
    }

    pub fn can_fit(&self, tier: MemoryTier, bytes: u64) -> bool {
        can_fit_tier(&self.used_bytes, &self.budgets, tier, bytes)
    }
}

/// Empirical bandwidths across the heterogeneous strata in GB/s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareStrataBandwidths {
    pub vram_gddr6_gbps: f64,  // e.g. 192.0 GB/s for RTX 4050
    pub host_ddr5_gbps: f64,   // e.g. 50.0 GB/s for Host DDR5 / Radeon 680M UMA
    pub zram_decomp_gbps: f64, // e.g. 3.5 GB/s effective LZ4 single-core decompression
    pub nvme_pcie_gbps: f64,   // e.g. 3.5 GB/s KIOXIA PCIe Gen4
    pub remote_p2p_gbps: f64,  // e.g. 0.5 GB/s network socket
}

impl Default for HardwareStrataBandwidths {
    fn default() -> Self {
        Self {
            vram_gddr6_gbps: 192.0,
            host_ddr5_gbps: 50.0,
            zram_decomp_gbps: 3.5,
            nvme_pcie_gbps: 3.5,
            remote_p2p_gbps: 0.5,
        }
    }
}

/// Dynamic Knapsack Consolidation plan computed by `ElasticTierConsolidationEngine`.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticConsolidationPlan {
    /// Whether Tier 2 (LZ4 compressed) is completely collapsed into Tier 1 (Warm DRAM),
    /// eliminating CPU decompression overhead entirely.
    pub collapse_tier2_into_tier1: bool,
    /// Whether Tier 1 (Warm DRAM) is absorbed directly into Tier 0 (Hot VRAM GDDR6),
    /// eliminating PCIe bus traversal.
    pub collapse_tier1_into_tier0: bool,
    /// Adjusted budgets reflecting the collapsed tiers.
    pub effective_budgets: DeviceTierBudgets,
    /// Explanation of the knapsack decisions based on empirical density metrics.
    pub justification: String,
}

/// Elastic Dynamic Tier Consolidation & Knapsack Density Packing Engine.
///
/// Implements Knapsack Density Metric:
///   rho_k = (Bandwidth_k / Size_k) * AccessFrequency_k
///
/// If Sum(Size(Tier k)) + Sum(Size(Tier k+1)) <= Capacity_usable(Tier k),
/// the engine consolidates Tier k+1 into Tier k to eliminate bus hops and latency traps.
#[derive(Debug, Clone)]
pub struct ElasticTierConsolidationEngine {
    pub bandwidths: HardwareStrataBandwidths,
    pub reservation_ratio: f64,
}

impl ElasticTierConsolidationEngine {
    pub fn new(bandwidths: HardwareStrataBandwidths, reservation_ratio: f64) -> Self {
        Self {
            bandwidths,
            reservation_ratio: reservation_ratio.clamp(0.70, 0.80),
        }
    }

    /// Evaluates dynamic consolidation given physical host telemetry, VRAM free space, and active block footprints.
    pub fn evaluate_consolidation(
        &self,
        vram_usable_bytes: u64,
        dram_available_bytes: u64,
        zram_disksize_bytes: u64,
        tier0_footprint_bytes: u64,
        tier1_footprint_bytes: u64,
        tier2_uncompressed_bytes: u64,
    ) -> ElasticConsolidationPlan {
        let usable_dram = (dram_available_bytes as f64 * self.reservation_ratio) as u64;
        let usable_vram = (vram_usable_bytes as f64 * self.reservation_ratio) as u64;

        // Condition 1: Can Tier 1 absorb Tier 2 uncompressed?
        // If combined Tier 1 + uncompressed Tier 2 <= usable DRAM, collapse Tier 2 into Tier 1!
        let combined_t1_t2 = tier1_footprint_bytes.saturating_add(tier2_uncompressed_bytes);
        let collapse_t2 = combined_t1_t2 <= usable_dram && tier2_uncompressed_bytes > 0;

        // Condition 2: Can Tier 0 absorb Tier 1?
        // If combined Tier 0 + Tier 1 <= usable VRAM, collapse Tier 1 into Tier 0!
        let combined_t0_t1 = tier0_footprint_bytes.saturating_add(tier1_footprint_bytes);
        let collapse_t1 = combined_t0_t1 <= usable_vram && tier1_footprint_bytes > 0;

        let mut dram_budget = usable_dram;
        let mut zram_budget = (zram_disksize_bytes as f64 * self.reservation_ratio) as u64;
        let mut vram_budget = usable_vram;

        if collapse_t2 {
            // Allocate DRAM budget to absorb uncompressed data, collapse ZRAM to 0
            dram_budget = dram_budget.max(combined_t1_t2);
            zram_budget = 0;
        }

        if collapse_t1 {
            vram_budget = vram_budget.max(combined_t0_t1);
        }

        let justification = format!(
            "Consolidation Evaluated: collapse_t2_into_t1={}, collapse_t1_into_t0={}, usable_vram={} MiB, usable_dram={} MiB, combined_t1_t2={} MiB",
            collapse_t2,
            collapse_t1,
            usable_vram / (1024 * 1024),
            usable_dram / (1024 * 1024),
            combined_t1_t2 / (1024 * 1024)
        );

        ElasticConsolidationPlan {
            collapse_tier2_into_tier1: collapse_t2,
            collapse_tier1_into_tier0: collapse_t1,
            effective_budgets: DeviceTierBudgets {
                vram_budget_bytes: vram_budget,
                dram_budget_bytes: dram_budget,
                zram_budget_bytes: zram_budget,
            },
            justification,
        }
    }

    /// Computes the Knapsack Utility Density score for a specific block:
    ///   score = (Hits * Bandwidth) / Size
    pub fn compute_utility_density(&self, hits: u32, size_bytes: u64, tier: MemoryTier) -> f64 {
        if size_bytes == 0 {
            return 0.0;
        }
        let bw = match tier {
            MemoryTier::VramHot => self.bandwidths.vram_gddr6_gbps,
            MemoryTier::DramWarm => self.bandwidths.host_ddr5_gbps,
            MemoryTier::ZramCool => self.bandwidths.zram_decomp_gbps,
            MemoryTier::NvmeCold => self.bandwidths.nvme_pcie_gbps,
            MemoryTier::RemotePeer => self.bandwidths.remote_p2p_gbps,
        };
        (hits.max(1) as f64 * bw) / (size_bytes as f64 / 1_000_000.0) // Density in GB/s per MB
    }

    /// Resolves the effective destination tier for a block considering consolidation collapse rules.
    pub fn resolve_effective_tier(
        &self,
        requested_tier: MemoryTier,
        plan: &ElasticConsolidationPlan,
    ) -> MemoryTier {
        match requested_tier {
            MemoryTier::ZramCool if plan.collapse_tier2_into_tier1 => {
                if plan.collapse_tier1_into_tier0 {
                    MemoryTier::VramHot
                } else {
                    MemoryTier::DramWarm
                }
            }
            MemoryTier::DramWarm if plan.collapse_tier1_into_tier0 => MemoryTier::VramHot,
            other => other,
        }
    }
}
