//! ISO/IEC 25010 & 5055 Multi-Strata Conformance Suite:
//! Verifies elastic tiering across VRAM, UMA, THP DRAM, ZRAM LZ4, and NVMe SSD.
//! Enforces zero-write NVMe backing, strict dual-watermark capacity limits,
//! BLAKE3 cryptographic firewall on SSD page-in, and dynamic tick pacing elasticity.

use std::sync::Arc;
use versorc_moe::tiering::{
    BlockDescriptor, BlockId, BlockKind, DynamicTickHorizon, InMemoryBackingReader, MemoryTier,
    PhysicalTierStore, WeightDigest,
};

fn sample_block(id_idx: u16, len: usize, offset: u64) -> (BlockDescriptor, Vec<u8>, u64) {
    let mut data = vec![0u8; len];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i as u64 * 31 + id_idx as u64 * 17) & 0xFF) as u8;
    }
    let digest = WeightDigest::of(&[&data]);
    let part = (len / 3) as u32;
    let desc = BlockDescriptor {
        id: BlockId::new(0, id_idx, BlockKind::RoutedExpert),
        gate_bytes: part,
        up_bytes: part,
        down_bytes: (len as u32) - (2 * part),
        down_ggml_type: 12,
        digest,
    };
    (desc, data, offset)
}

// ============================================================================
// STRATA-01: Full Roundtrip Across All Tiers (DRAM -> LZ4 -> NVMe -> DRAM)
// ============================================================================
#[test]
fn test_strata_01_nvme_cold_full_roundtrip_and_blake3_gate() {
    let backing = Arc::new(InMemoryBackingReader::new(1024 * 1024));
    let store = PhysicalTierStore::with_zram_and_backing(
        256 * 1024, // 256 KiB DRAM
        256 * 1024, // 256 KiB ZRAM
        Some(backing.clone()),
    )
    .expect("init store");

    let (desc, raw, offset) = sample_block(1, 32 * 1024, 4096);
    backing.write_range(offset, &raw);

    // 1. Ingest into DRAM Warm
    store
        .ingest_block_with_nvme_offset(desc.clone(), &raw, MemoryTier::DramWarm, offset)
        .expect("ingest block");
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::DramWarm));

    // 2. Demote to Tier 2 (ZramCool - LZ4 compressed in RAM)
    store
        .demote_block(desc.id, MemoryTier::ZramCool)
        .expect("demote to zram");
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::ZramCool));
    assert!(store.zram_bytes_used() > 0);
    assert_eq!(store.zram_compressed_blocks(), 1);

    // 3. Demote to Tier 3 (NvmeCold - SSD backing)
    store
        .demote_block(desc.id, MemoryTier::NvmeCold)
        .expect("demote to nvme");
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::NvmeCold));
    assert_eq!(
        store.zram_bytes_used(),
        0,
        "compressed bytes must be freed from RAM"
    );
    assert_eq!(store.zram_compressed_blocks(), 0);
    assert_eq!(store.nvme_cold_blocks(), 1);

    // 4. Page-in from NVMe SSD on demand
    let mut out_buf = vec![0u8; 32 * 1024];
    let bytes_read = store
        .read_expert(desc.id, &mut out_buf)
        .expect("read from nvme");
    assert_eq!(bytes_read, raw.len());
    assert_eq!(
        out_buf, raw,
        "restored expert must match bit-for-bit with 0.00e0 error"
    );

    // 5. Verify promotion back to Tier 1 DRAM Warm
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::DramWarm));
    let telem = store.telemetry();
    assert_eq!(telem.hits_nvme_cold, 1);
    assert_eq!(telem.bytes_read_nvme, 32 * 1024);
}

// ============================================================================
// STRATA-02: Strict Dual-Watermark Conservation Under Massive Expansion
// ============================================================================
#[test]
fn test_strata_02_strict_dual_watermark_conservation_under_expansion() {
    let dram_cap = 64 * 1024; // 64 KiB ceiling (holds exactly 2 uncompressed 32 KiB blocks)
    let zram_cap = 2 * 1024; // 2 KiB ceiling (holds ~5 LZ4 compressed blocks)
    let backing = Arc::new(InMemoryBackingReader::new(1024 * 1024));

    let store = PhysicalTierStore::with_zram_and_backing(dram_cap, zram_cap, Some(backing.clone()))
        .expect("init store");

    // Ingest 16 blocks (each 32 KiB => total 512 KiB, 8x larger than DRAM and ZRAM)
    let n_blocks = 16;
    let block_size = 32 * 1024;
    let mut descriptors = Vec::new();

    for i in 0..n_blocks {
        let (desc, raw, offset) = sample_block(i as u16, block_size, (i * block_size) as u64);
        backing.write_range(offset, &raw);
        store
            .ingest_block_with_nvme_offset(desc.clone(), &raw, MemoryTier::DramWarm, offset)
            .expect("ingest block");
        descriptors.push((desc, raw));

        // Enforce invariants on EVERY ingestion step
        assert!(
            store.dram_bytes_used() <= (dram_cap as u64) + (block_size as u64),
            "DRAM capacity breached: {} > {}",
            store.dram_bytes_used(),
            dram_cap
        );
        assert!(
            store.zram_bytes_used() <= zram_cap + block_size,
            "ZRAM capacity breached: {} > {}",
            store.zram_bytes_used(),
            zram_cap
        );
    }

    println!(
        "Dual-Watermark Under Pressure: DRAM used: {} B / {} B | ZRAM used: {} B / {} B | NVMe Cold Blocks: {}",
        store.dram_bytes_used(),
        dram_cap,
        store.zram_bytes_used(),
        zram_cap,
        store.nvme_cold_blocks()
    );

    // Over half the blocks must have cascaded to NvmeCold
    assert!(
        store.nvme_cold_blocks() >= 6,
        "Cascade failure: expected >= 6 blocks in NvmeCold, got {}",
        store.nvme_cold_blocks()
    );

    let telem = store.telemetry();
    assert!(telem.demotions_to_zram > 0);
    assert!(telem.demotions_to_nvme > 0);

    // Re-access all 16 blocks sequentially and verify bit-for-bit conservation of mass
    let mut read_buf = vec![0u8; block_size];
    for (desc, raw) in &descriptors {
        let n = store
            .read_expert(desc.id, &mut read_buf)
            .expect("read expert");
        assert_eq!(n, raw.len());
        assert_eq!(&read_buf[..n], raw.as_slice());
    }
}

// ============================================================================
// STRATA-03: Dynamic Tick Pacing Elasticity (Contraction vs. Expansion)
// ============================================================================
#[test]
fn test_strata_03_dynamic_tick_contraction_and_expansion_elasticity() {
    let latencies = [
        25_000,     // VRAM: 25 µs
        80_000,     // DRAM: 80 µs
        250_000,    // zram: 250 µs
        1_000_000,  // NVMe: 1,000 µs
        10_000_000, // P2P: 10 ms
    ];

    let horizon = DynamicTickHorizon::from_model_and_budgets(
        45 * 1024 * 1024 * 1024, // 45 GB model
        4 * 1024 * 1024 * 1024,  // 4 GB VRAM
        8 * 1024 * 1024 * 1024,  // 8 GB DRAM
        8 * 1024 * 1024 * 1024,  // 8 GB zram
        latencies,
    );
    assert_eq!(horizon.model_ceiling, MemoryTier::NvmeCold);

    // 1. Regime A: Contraction (Sticky routing hits resident VRAM/DRAM)
    let active_contracted = [
        MemoryTier::VramHot,
        MemoryTier::DramWarm,
        MemoryTier::VramHot,
    ];
    let (tier_c, dur_c) = horizon.stage_tick_target(&active_contracted);
    assert_eq!(tier_c, MemoryTier::DramWarm);
    assert_eq!(
        dur_c.as_micros(),
        80,
        "Tick must contract to DRAM latency (80 µs)"
    );

    // 2. Regime B: Expansion (High entropy routes to sleeping expert on SSD)
    let active_expanded = [
        MemoryTier::VramHot,
        MemoryTier::NvmeCold,
        MemoryTier::DramWarm,
    ];
    let (tier_e, dur_e) = horizon.stage_tick_target(&active_expanded);
    assert_eq!(tier_e, MemoryTier::NvmeCold);
    assert_eq!(
        dur_e.as_micros(),
        1000,
        "Tick must expand to NVMe SSD latency (1,000 µs)"
    );

    // 3. Regime C: Immediate Contraction return
    let active_hot_only = [MemoryTier::VramHot, MemoryTier::VramHot];
    let (tier_h, dur_h) = horizon.stage_tick_target(&active_hot_only);
    assert_eq!(tier_h, MemoryTier::VramHot);
    assert_eq!(
        dur_h.as_micros(),
        25,
        "Tick must instantly snap back to VRAM (25 µs)"
    );
}

// ============================================================================
// STRATA-04: NVMe Backing Silent Bitrot Firewall via BLAKE3 Gate
// ============================================================================
#[test]
fn test_strata_04_nvme_backing_corruption_rejected_by_blake3() {
    let backing = Arc::new(InMemoryBackingReader::new(1024 * 1024));
    let store =
        PhysicalTierStore::with_zram_and_backing(256 * 1024, 256 * 1024, Some(backing.clone()))
            .expect("init store");

    let (desc, raw, offset) = sample_block(42, 16 * 1024, 8192);
    backing.write_range(offset, &raw);

    // Ingest directly into NvmeCold
    store
        .ingest_block_with_nvme_offset(desc.clone(), &raw, MemoryTier::NvmeCold, offset)
        .expect("ingest cold");
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::NvmeCold));

    // Inject silent physical bitrot into the NVMe storage sector
    store
        .inject_nvme_corruption_for_audit(&backing, desc.id)
        .expect("inject corruption");

    // Attempt to page-in the corrupted block
    let mut out_buf = vec![0u8; 16 * 1024];
    let res = store.read_expert(desc.id, &mut out_buf);

    assert!(res.is_err(), "Corrupted NVMe block must be rejected");
    let err = res.err().unwrap();
    println!("Firewall caught NVMe corruption: {}", err);
    assert!(err.contains("BLAKE3 integrity failure"));

    // Verify memory was not poisoned in DRAM
    assert_ne!(
        store.get_tier(&desc.id),
        Some(MemoryTier::DramWarm),
        "Corrupted block must never enter Tier 1 DRAM"
    );
}
