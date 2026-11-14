//! Dynamic Proportional Multi-Strata Budget Policy (α = 0.80).
//! Replaces static MB limits with physical silicon capacity percentages
//! and geometric scaling across VRAM, DRAM, ZRAM, and NVMe.
//! License: Apache-2.0
//! Directives: Absolute Technical Rigor, Zero Mock Data, Invariant I-1 (No Double Counting).

use std::fs;

/// Proportional budget configuration across the memory strata hierarchy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProportionalBudgetPolicy {
    /// Fraction of available VRAM budget dedicated to Tier 0 Hot Arena (default: 0.80).
    pub alpha_vram: f64,
    /// Fraction of available Host RAM dedicated to Tier 1 Warm Arena (default: 0.80).
    pub alpha_dram: f64,
    /// Ratio of ZRAM cool compressed tier relative to DRAM (default: Golden Ratio conjugate φ⁻¹ = 0.6180339887).
    pub zram_ratio: f64,
    /// Safety headroom reservation percentage for OS and compositor (default: 0.20 = 20%).
    pub os_reserve_pct: f64,
}

impl Default for ProportionalBudgetPolicy {
    fn default() -> Self {
        Self {
            alpha_vram: 0.80,
            alpha_dram: 0.80,
            zram_ratio: 0.618033988749895, // Golden Ratio φ⁻¹
            os_reserve_pct: 0.20,
        }
    }
}

/// Calculated multi-strata capacity budgets in bytes and expert slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StrataCapacityBudget {
    /// Tier 0: Dedicated GPU VRAM capacity in bytes.
    pub vram_hot_bytes: usize,
    /// Tier 1: Host DDR5 DRAM THP arena capacity in bytes.
    pub dram_warm_bytes: usize,
    /// Tier 2: Uncompressed logical capacity accommodated in ZRAM LZ4 pool.
    pub zram_cool_uncompressed_bytes: usize,
    /// Tier 2: Physical RAM budget allocated for ZRAM compressed pages.
    pub zram_cool_physical_bytes: usize,
    /// Maximum expert slots for Tier 0 VRAM.
    pub vram_slots: usize,
    /// Maximum expert slots for Tier 1 DRAM THP Arena.
    pub dram_slots: usize,
    /// Estimated uncompressed expert slots accommodated in Tier 2 ZRAM.
    pub zram_slots_est: usize,
    /// Available Host RAM at time of calculation.
    pub host_ram_available_bytes: usize,
    /// VRAM budget measured from GPU driver at time of calculation.
    pub vram_budget_bytes: u64,
}

impl ProportionalBudgetPolicy {
    /// Constructs a validated proportional budget policy.
    pub fn new(alpha_vram: f64, alpha_dram: f64, zram_ratio: f64) -> Result<Self, String> {
        let policy = Self {
            alpha_vram,
            alpha_dram,
            zram_ratio,
            os_reserve_pct: 0.20,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validates that all proportions are strictly within stable mathematical bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.alpha_vram.is_nan() || self.alpha_vram < 0.0 || self.alpha_vram > 0.95 {
            return Err(format!(
                "alpha_vram ({}) must be between 0.0 and 0.95",
                self.alpha_vram
            ));
        }
        if self.alpha_dram.is_nan() || self.alpha_dram < 0.0 || self.alpha_dram > 0.95 {
            return Err(format!(
                "alpha_dram ({}) must be between 0.0 and 0.95",
                self.alpha_dram
            ));
        }
        if self.zram_ratio.is_nan() || self.zram_ratio < 0.0 || self.zram_ratio > 2.0 {
            return Err(format!(
                "zram_ratio ({}) must be between 0.0 and 2.0",
                self.zram_ratio
            ));
        }
        Ok(())
    }

    /// Reads real-time `MemAvailable` from `/proc/meminfo` without external syscall tools.
    pub fn read_host_mem_available() -> usize {
        if let Ok(content) = fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemAvailable:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<usize>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
        // Fallback to 4 GiB if /proc/meminfo is inaccessible
        4 * 1024 * 1024 * 1024
    }

    /// Calculates multi-strata capacities satisfying Invariant I-1 (No Double Counting).
    ///
    /// The physical RAM allocated to DRAM arena plus ZRAM compressed storage
    /// is guaranteed to not exceed `alpha_dram * host_mem_available`.
    pub fn calculate_strata_budgets(
        &self,
        host_mem_available: usize,
        vram_heap_budget: u64,
        explicit_dram_override: Option<usize>,
        slot_size_bytes: usize,
    ) -> StrataCapacityBudget {
        let slot_size = slot_size_bytes.max(64 * 1024);
        let lz4_compression_ratio = 1.70f64; // Conservative empirical LZ4 ratio for Q4_K/Q6_K weights

        // 1. Host Physical Memory Budget (Invariant I-1: Shared between DRAM and ZRAM)
        let total_host_budget = (host_mem_available as f64 * self.alpha_dram) as usize;

        let (dram_warm_bytes, zram_cool_physical_bytes) =
            if let Some(dram_override) = explicit_dram_override {
                let clamped_dram =
                    dram_override.min(total_host_budget.saturating_sub(256 * 1024 * 1024));
                let remaining = total_host_budget.saturating_sub(clamped_dram);
                (clamped_dram, remaining)
            } else {
                // Golden Ratio geometric split:
                // dram + (dram * zram_ratio / lz4_ratio) = total_host_budget
                let divisor = 1.0 + (self.zram_ratio / lz4_compression_ratio);
                let dram = (total_host_budget as f64 / divisor) as usize;
                let zram_phys = total_host_budget.saturating_sub(dram);
                (dram, zram_phys)
            };

        let zram_cool_uncompressed_bytes =
            (zram_cool_physical_bytes as f64 * lz4_compression_ratio) as usize;

        // 2. Dedicated VRAM Budget (Tier 0)
        // Capped by Vulkan 32-bit maxStorageBufferRange (4 GiB - 64 KiB)
        let max_vulkan_storage_buffer = 4096usize * 1024 * 1024 - 65536;
        let raw_vram = (vram_heap_budget as f64 * self.alpha_vram) as usize;
        let vram_hot_bytes = raw_vram.min(max_vulkan_storage_buffer);

        let vram_slots = vram_hot_bytes / slot_size;
        let dram_slots = dram_warm_bytes / slot_size;
        let zram_slots_est = zram_cool_uncompressed_bytes / slot_size;

        StrataCapacityBudget {
            vram_hot_bytes,
            dram_warm_bytes,
            zram_cool_uncompressed_bytes,
            zram_cool_physical_bytes,
            vram_slots,
            dram_slots,
            zram_slots_est,
            host_ram_available_bytes: host_mem_available,
            vram_budget_bytes: vram_heap_budget,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u1_policy_validation_and_bounds() {
        let policy = ProportionalBudgetPolicy::default();
        assert!(policy.validate().is_ok());

        assert!(ProportionalBudgetPolicy::new(0.80, 0.80, 0.618).is_ok());
        assert!(ProportionalBudgetPolicy::new(-0.1, 0.80, 0.618).is_err());
        assert!(ProportionalBudgetPolicy::new(0.80, 0.99, 0.618).is_err());
        assert!(ProportionalBudgetPolicy::new(0.80, 0.80, -0.5).is_err());
        assert!(ProportionalBudgetPolicy::new(f64::NAN, 0.80, 0.618).is_err());
    }

    #[test]
    fn test_u2_conservation_no_double_counting_invariant() {
        let policy = ProportionalBudgetPolicy::default();
        let avail_ram = 10 * 1024 * 1024 * 1024; // 10 GiB available
        let vram_budget = 4 * 1024 * 1024 * 1024; // 4 GiB VRAM
        let slot_size = 1_769_472; // ~1.76 MB per Qwen3-Next expert

        let budget = policy.calculate_strata_budgets(avail_ram, vram_budget, None, slot_size);

        // Invariant I-1: Physical RAM used by DRAM + ZRAM <= alpha_dram * avail_ram
        let total_phys_ram = budget.dram_warm_bytes + budget.zram_cool_physical_bytes;
        let max_allowed = (avail_ram as f64 * policy.alpha_dram) as usize;
        assert!(
            total_phys_ram <= max_allowed,
            "Physical RAM budget ({}) exceeded ceiling ({})",
            total_phys_ram,
            max_allowed
        );

        // VRAM <= alpha_vram * vram_budget
        assert!(budget.vram_hot_bytes <= (vram_budget as f64 * policy.alpha_vram) as usize);

        // Slots must be greater than zero and properly budgeted
        assert!(budget.dram_slots > 1000);
        assert!(budget.zram_slots_est > 1000);
        assert!(budget.vram_slots > 1000);
    }

    #[test]
    fn test_u3_explicit_dram_override_preserves_safety() {
        let policy = ProportionalBudgetPolicy::default();
        let avail_ram = 8 * 1024 * 1024 * 1024; // 8 GiB
        let vram_budget = 3 * 1024 * 1024 * 1024; // 3 GiB
        let slot_size = 2 * 1024 * 1024;

        let override_dram = 3 * 1024 * 1024 * 1024; // 3 GiB override
        let budget =
            policy.calculate_strata_budgets(avail_ram, vram_budget, Some(override_dram), slot_size);

        assert_eq!(budget.dram_warm_bytes, override_dram);
        let total_phys = budget.dram_warm_bytes + budget.zram_cool_physical_bytes;
        assert!(total_phys <= (avail_ram as f64 * policy.alpha_dram) as usize);
    }
}
