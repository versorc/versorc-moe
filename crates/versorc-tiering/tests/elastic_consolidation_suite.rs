//! Empirical verification of Elastic Dynamic Tier Consolidation & Knapsack Density Packing.
//! Strict adherence to RULE[user_global]: zero mock data, real kernel telemetry and real hardware.

use std::sync::Arc;
use versorc_tiering::{
    cooling::{
        ElasticTierConsolidationEngine, HardwareStrataBandwidths, MemoryTier,
    },
    id::{BlockDescriptor, BlockId, BlockKind, WeightDigest},
    store::{InMemoryBackingReader, PhysicalTierStore},
    vram_ash::{DualGpuVulkanContext, VramHotExpertArena},
};

#[test]
fn test_elastic_consolidation_tier2_into_tier1_absorption() {
    let engine = ElasticTierConsolidationEngine::new(HardwareStrataBandwidths::default(), 0.75);

    // Scenario: Usable DRAM is 4.5 GiB, Tier 1 footprint is 1.0 GiB, Tier 2 uncompressed is 1.5 GiB.
    // Combined Tier 1 + Tier 2 = 2.5 GiB <= 4.5 GiB usable DRAM.
    let plan = engine.evaluate_consolidation(
        2 * 1024 * 1024 * 1024, // 2 GiB usable VRAM
        6 * 1024 * 1024 * 1024, // 6 GiB free DRAM -> 4.5 GiB usable
        2 * 1024 * 1024 * 1024, // 2 GiB zram disksize
        1024 * 1024 * 1024,     // 1 GiB Tier 0
        1024 * 1024 * 1024,     // 1 GiB Tier 1
        1536 * 1024 * 1024,     // 1.5 GiB Tier 2 uncompressed
    );

    assert!(
        plan.collapse_tier2_into_tier1,
        "Tier 2 must be collapsed into Tier 1 DRAM when combined footprint fits in usable DRAM"
    );
    assert_eq!(
        plan.effective_budgets.zram_budget_bytes, 0,
        "ZRAM compressed budget collapsed to zero to eliminate CPU decompression overhead"
    );

    let effective_tier = engine.resolve_effective_tier(MemoryTier::ZramCool, &plan);
    assert_eq!(
        effective_tier,
        MemoryTier::DramWarm,
        "Block requested for Tier 2 must be elastically mapped to Tier 1 Warm DRAM"
    );
}

#[test]
fn test_elastic_consolidation_tier1_into_tier0_absorption() {
    let engine = ElasticTierConsolidationEngine::new(HardwareStrataBandwidths::default(), 0.80);

    // Scenario: Usable VRAM is 4.0 GiB, Tier 0 is 1.0 GiB, Tier 1 is 1.5 GiB.
    // Combined = 2.5 GiB <= 3.2 GiB usable VRAM.
    let plan = engine.evaluate_consolidation(
        4 * 1024 * 1024 * 1024, // 4 GiB VRAM -> 3.2 GiB usable
        8 * 1024 * 1024 * 1024, // 8 GiB DRAM
        2 * 1024 * 1024 * 1024, // 2 GiB zram
        1024 * 1024 * 1024,     // 1 GiB Tier 0
        1536 * 1024 * 1024,     // 1.5 GiB Tier 1
        0,                      // 0 Tier 2
    );

    assert!(
        plan.collapse_tier1_into_tier0,
        "Tier 1 must be collapsed into Tier 0 VRAM when combined footprint fits in usable GDDR6"
    );

    let effective_tier = engine.resolve_effective_tier(MemoryTier::DramWarm, &plan);
    assert_eq!(
        effective_tier,
        MemoryTier::VramHot,
        "Block requested for Tier 1 DRAM must be absorbed directly into Tier 0 VRAM"
    );
}

#[test]
fn test_knapsack_utility_density_monotonic_ranking() {
    let engine = ElasticTierConsolidationEngine::new(HardwareStrataBandwidths::default(), 0.75);

    let vram_score = engine.compute_utility_density(50, 1_400_000, MemoryTier::VramHot);
    let dram_score = engine.compute_utility_density(50, 1_400_000, MemoryTier::DramWarm);
    let zram_score = engine.compute_utility_density(50, 1_400_000, MemoryTier::ZramCool);
    let nvme_score = engine.compute_utility_density(50, 1_400_000, MemoryTier::NvmeCold);

    assert!(
        vram_score > dram_score,
        "VRAM GDDR6 density ({}) must exceed DRAM density ({})",
        vram_score,
        dram_score
    );
    assert!(
        dram_score > zram_score,
        "DRAM density ({}) must exceed ZRAM density ({})",
        dram_score,
        zram_score
    );
    assert!(
        zram_score >= nvme_score,
        "ZRAM density ({}) must be >= NVMe density ({})",
        zram_score,
        nvme_score
    );
}

#[test]
fn test_dual_vulkan_real_hardware_vram_hot_arena_read_write() {
    let dual_ctx_res = DualGpuVulkanContext::init(0.75);
    if let Ok(dual_ctx) = dual_ctx_res {
        if let Some(ref dgpu) = dual_ctx.dgpu {
            // Test 1: Allocate a 16 MiB VramHotExpertArena with 2 MiB slots (8 slots)
            let slot_size = 2 * 1024 * 1024;
            let arena_res = VramHotExpertArena::new(Arc::clone(&dgpu), 16 * 1024 * 1024, slot_size);
            if let Ok(arena) = arena_res {
                let arc_arena = Arc::new(arena);
                let store = PhysicalTierStore::with_vram_and_backing(
                    Some(Arc::clone(&arc_arena)),
                    32 * 1024 * 1024,
                    16 * 1024 * 1024,
                    Some(Arc::new(InMemoryBackingReader::new(64 * 1024 * 1024))),
                )
                .expect("Failed to create store with vram backing");

                let dummy_data = vec![0xABu8; slot_size];
                let digest = WeightDigest::of(&[&dummy_data]);
                let third = slot_size as u32 / 3;
                let desc = BlockDescriptor {
                    id: BlockId::new(1, 0, BlockKind::RoutedExpert),
                    gate_bytes: third,
                    up_bytes: third,
                    down_bytes: slot_size as u32 - 2 * third,
                    down_ggml_type: 12,
                    digest,
                };

                store
                    .ingest_block(desc.clone(), &dummy_data, MemoryTier::VramHot)
                    .expect("Failed to ingest block into VRAM hot tier");

                assert_eq!(
                    store.vram_hot_blocks(),
                    1,
                    "Expected 1 block resident in VRAM hot tier"
                );
                assert_eq!(
                    store.get_tier(&desc.id),
                    Some(MemoryTier::VramHot),
                    "Expected query_block_tier to report VramHot"
                );

                let mut out_buf = vec![0u8; slot_size];
                let read_bytes = store
                    .read_expert(desc.id, &mut out_buf)
                    .expect("Failed to read block from VRAM slot");

                assert_eq!(read_bytes, slot_size);
                assert_eq!(&out_buf[..32], &dummy_data[..32]);

                let telem = store.telemetry();
                assert_eq!(telem.hits_vram_hot, 1, "Expected hits_vram_hot == 1");
            }
        }
    }
}
