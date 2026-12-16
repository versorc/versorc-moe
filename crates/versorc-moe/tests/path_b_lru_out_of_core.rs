//! Deterministic Path B multi-layer out-of-core LRU/tiering thrash test.
//!
//! Exercises `PhysicalTierStore` under tight DRAM + ZRAM capacity bounds across
//! multiple layers (working set > DRAM + ZRAM combined capacity), verifying
//! bit-exact reads after DRAM -> ZRAM -> NVMe demotions, cold fault telemetry,
//! and strict BLAKE3 tamper rejection on backing corruption.

use std::sync::Arc;
use versorc_moe::tiering::{
    BlockDescriptor, BlockId, BlockKind, InMemoryBackingReader, MemoryTier, PhysicalTierStore,
    WeightDigest,
};

fn build_expert_payload(layer: u16, unit: u16, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((layer as u64) << 16) ^ (unit as u64);
    for (i, byte) in out.iter_mut().enumerate() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407 ^ (i as u64));
        *byte = (state >> 56) as u8;
    }
    out
}

#[test]
fn test_path_b_multi_layer_out_of_core_thrash_and_integrity() {
    const BLOCK_BYTES: usize = 32 * 1024;
    const NUM_LAYERS: u16 = 4;
    const EXPERTS_PER_LAYER: u16 = 4;
    const TOTAL_BLOCKS: usize = (NUM_LAYERS as usize) * (EXPERTS_PER_LAYER as usize);

    // 512 KiB working set compressed into 64 KiB DRAM + 48 KiB ZRAM -> guaranteed cold spills
    let dram_cap = 64 * 1024;
    let zram_cap = 48 * 1024;
    let backing = Arc::new(InMemoryBackingReader::new(TOTAL_BLOCKS * BLOCK_BYTES));
    let store = PhysicalTierStore::with_zram_and_backing(dram_cap, zram_cap, Some(backing.clone()))
        .expect("PhysicalTierStore::with_zram_and_backing must initialize");

    let mut ids = Vec::with_capacity(TOTAL_BLOCKS);
    let mut expected_payloads = Vec::with_capacity(TOTAL_BLOCKS);
    let mut nvme_offsets = Vec::with_capacity(TOTAL_BLOCKS);

    let gate_b = 12 * 1024u32;
    let up_b = 12 * 1024u32;
    let down_b = 8 * 1024u32;
    assert_eq!((gate_b + up_b + down_b) as usize, BLOCK_BYTES);

    for layer in 0..NUM_LAYERS {
        for unit in 0..EXPERTS_PER_LAYER {
            let idx = (layer * EXPERTS_PER_LAYER + unit) as usize;
            let offset = (idx * BLOCK_BYTES) as u64;
            let payload = build_expert_payload(layer, unit, BLOCK_BYTES);
            backing.write_range(offset, &payload);

            let id = BlockId::new(layer, unit, BlockKind::RoutedExpert);
            let desc = BlockDescriptor {
                id,
                gate_bytes: gate_b,
                up_bytes: up_b,
                down_bytes: down_b,
                down_ggml_type: 100,
                digest: WeightDigest::of(&[&payload]),
            };
            store
                .ingest_block_with_nvme_offset(desc, &payload, MemoryTier::DramWarm, offset)
                .expect("ingest_block_with_nvme_offset must succeed");

            ids.push(id);
            expected_payloads.push(payload);
            nvme_offsets.push(offset);
        }
    }

    assert!(
        store.dram_bytes_used() <= dram_cap as u64 + BLOCK_BYTES as u64,
        "DRAM bytes {} should stay near tight budget {}",
        store.dram_bytes_used(),
        dram_cap
    );
    assert!(
        store.nvme_cold_blocks() > 0,
        "512 KiB ingested into 64 KiB DRAM + 48 KiB ZRAM must spill cold blocks to NVMe"
    );

    // Thrash reads backwards and forwards across all 4 layers; verify bit-for-bit integrity
    let mut scratch = vec![0u8; BLOCK_BYTES];
    for idx in (0..TOTAL_BLOCKS).rev() {
        let n = store
            .read_expert(ids[idx], &mut scratch)
            .expect("out-of-core read_expert must succeed");
        assert_eq!(n, BLOCK_BYTES);
        assert_eq!(
            &scratch[..],
            &expected_payloads[idx][..],
            "payload mismatch on block idx={idx}"
        );
    }

    for &hot_idx in &[0usize, 1, 4, 5, 12, 15] {
        let n = store
            .read_expert(ids[hot_idx], &mut scratch)
            .expect("hot subset read_expert must succeed");
        assert_eq!(n, BLOCK_BYTES);
        assert_eq!(&scratch[..], &expected_payloads[hot_idx][..]);
        assert_eq!(store.get_tier(&ids[hot_idx]), Some(MemoryTier::DramWarm));
    }

    let tele = store.telemetry();
    assert!(
        tele.demotions_to_zram > 0 || tele.demotions_to_nvme > 0,
        "expected cascaded demotions, got {:?}",
        tele
    );
    assert!(
        tele.hits_nvme_cold > 0,
        "expected cold NVMe fault-ins during reverse thrash, got {:?}",
        tele
    );

    // Corrupt a cold-evicted block on NVMe backing; BLAKE3 integrity gate must fail loudly.
    let mut victim_idx = None;
    for (idx, id) in ids.iter().enumerate() {
        if store.get_tier(id) == Some(MemoryTier::NvmeCold) {
            victim_idx = Some(idx);
            break;
        }
    }
    let victim = victim_idx.expect("at least one block must currently reside in NvmeCold");
    let mut tampered = expected_payloads[victim].clone();
    tampered[123] ^= 0xFF;
    backing.write_range(nvme_offsets[victim], &tampered);

    let err = store
        .read_expert(ids[victim], &mut scratch)
        .expect_err("corrupt NVMe backing payload must be rejected by BLAKE3 verification");
    assert!(
        err.to_lowercase().contains("blake3")
            || err.to_lowercase().contains("digest")
            || err.to_lowercase().contains("mismatch")
            || err.to_lowercase().contains("integrity"),
        "unexpected error message for tamper detection: {err}"
    );
}
