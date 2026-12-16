//! Empirical verification of DOP Expert Tag Table (SoA) and Linux io_uring asynchronous NVMe streaming.
//! Empirical verification of DOP Expert Tag Table (SoA) and real kernel io_uring on physical silicon.

use std::sync::Arc;
use versorc_moe::tiering::{
    cooling::MemoryTier,
    id::{
        BlockDescriptor, BlockId, BlockKind, DopExpertTagTable, ProcessingAttractor, WeightDigest,
    },
    store::{IoUringNvmeDirectReader, NvmeBackingReader, NvmeExtent, PhysicalTierStore},
};

#[test]
fn test_dop_tag_table_24k_experts_soa_access() {
    // 48 layers * 512 experts = 24,576 experts (Qwen3-Next MoE scale)
    let num_layers = 48;
    let experts_per_layer = 512;
    let mut table = DopExpertTagTable::new(num_layers, experts_per_layer);

    assert_eq!(table.total_experts, 24576);

    let digest_sample = [0x5Au8; 32];
    table
        .set_expert(
            12,
            45,
            MemoryTier::VramHot as u8,
            ProcessingAttractor::DiscreteGpu,
            12, // Q4_K
            1048576,
            1456000,
            digest_sample,
        )
        .expect("Failed to set expert tag");

    table
        .set_expert(
            24,
            100,
            MemoryTier::DramWarm as u8,
            ProcessingAttractor::IntegratedGpu,
            14, // Q6_K
            2097152,
            1720000,
            [0x3Cu8; 32],
        )
        .expect("Failed to set expert tag");

    assert_eq!(
        table.get_attractor(12, 45),
        Some(ProcessingAttractor::DiscreteGpu)
    );
    assert_eq!(
        table.get_attractor(24, 100),
        Some(ProcessingAttractor::IntegratedGpu)
    );
    assert_eq!(
        table.get_attractor(0, 0),
        Some(ProcessingAttractor::HostCpu),
        "Default attractor must be HostCpu"
    );

    assert_eq!(table.get_extent(12, 45), Some((1048576, 1456000)));
    assert_eq!(table.get_digest(12, 45), Some(digest_sample));

    // Dynamic tier migration update
    table
        .update_tier(12, 45, MemoryTier::DramWarm as u8)
        .expect("Failed to update tier");
    let idx = table.index_of(12, 45).unwrap();
    assert_eq!(table.current_tiers[idx], MemoryTier::DramWarm as u8);

    // Out-of-bounds guardrail check
    assert!(table.index_of(48, 0).is_none());
    assert!(table.index_of(0, 512).is_none());
}

#[test]
fn test_io_uring_direct_reader_real_file_reads() {
    let temp_dir = tempfile::tempdir().expect("Failed to create tempdir");
    let test_file = temp_dir.path().join("test_nvme_weights.bin");

    // Write 64 KiB of deterministic binary data
    let mut data = vec![0u8; 65536];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i * 31 + 7) & 0xFF) as u8;
    }
    std::fs::write(&test_file, &data).expect("Failed to write test file");

    let reader =
        IoUringNvmeDirectReader::open(&test_file, 32).expect("Failed to open file with io_uring");

    // 1. Single synchronous range read via io_uring
    let mut out = vec![0u8; 2048];
    reader
        .read_nvme_range(4096, 2048, &mut out)
        .expect("io_uring read_nvme_range failed");
    assert_eq!(&out[..], &data[4096..6144]);

    // 2. Batch prefetch read via io_uring
    let mut buf1 = vec![0u8; 1024];
    let mut buf2 = vec![0u8; 1024];
    let batch = [
        (1024u64, 1024usize, buf1.as_mut_ptr()),
        (8192u64, 1024usize, buf2.as_mut_ptr()),
    ];

    let completed = reader
        .submit_batch_reads(&batch)
        .expect("io_uring submit_batch_reads failed");
    assert_eq!(completed, 2);
    assert_eq!(&buf1[..], &data[1024..2048]);
    assert_eq!(&buf2[..], &data[8192..9216]);

    // 3. Out-of-bounds safety check
    let mut err_buf = vec![0u8; 4096];
    let oob_err = reader.read_nvme_range(65000, 4096, &mut err_buf);
    assert!(oob_err.is_err(), "Expected error on out-of-bounds read");
}

#[test]
fn test_io_uring_integrated_with_physical_tier_store() {
    let temp_dir = tempfile::tempdir().expect("Failed to create tempdir");
    let test_file = temp_dir.path().join("expert_store.bin");

    let expert_len = 8192;
    let mut dummy_expert = vec![0u8; expert_len];
    for (i, b) in dummy_expert.iter_mut().enumerate() {
        *b = ((i ^ 0xAA) & 0xFF) as u8;
    }
    std::fs::write(&test_file, &dummy_expert).expect("Failed to write expert file");

    let uring_reader = Arc::new(
        IoUringNvmeDirectReader::open(&test_file, 16).expect("Failed to open io_uring reader"),
    );

    let store = PhysicalTierStore::with_zram_and_backing(
        32 * 1024 * 1024,
        16 * 1024 * 1024,
        Some(uring_reader),
    )
    .expect("Failed to create PhysicalTierStore with io_uring backing");

    let digest = WeightDigest::of(&[&dummy_expert]);
    let desc = BlockDescriptor {
        id: BlockId::new(5, 12, BlockKind::RoutedExpert),
        gate_bytes: 2048,
        up_bytes: 2048,
        down_bytes: 4096,
        down_ggml_type: 12,
        digest,
    };

    // Register expert as NVMe cold block
    store
        .register_nvme_cold_block(
            desc.clone(),
            vec![NvmeExtent {
                offset: 0,
                len: expert_len,
            }],
        )
        .expect("Failed to register cold block");

    assert_eq!(store.nvme_cold_blocks(), 1);
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::NvmeCold));

    // Page-in cold expert through io_uring
    let mut read_buf = vec![0u8; expert_len];
    let n = store
        .read_expert(desc.id, &mut read_buf)
        .expect("Failed to read cold expert via io_uring");

    assert_eq!(n, expert_len);
    assert_eq!(&read_buf[..], &dummy_expert[..]);

    // Verify it is promoted to DRAM Warm and telemetry recorded
    assert_eq!(store.get_tier(&desc.id), Some(MemoryTier::DramWarm));
    let telem = store.telemetry();
    assert_eq!(telem.hits_nvme_cold, 1);
}
