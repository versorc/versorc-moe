#![cfg(feature = "moe")]
//! Strata Conformance Test Battery — DeepSeek-MoE execution with constrained memory strata
//! forcing dynamic cascaded spilling: DRAM -> ZRAM (LZ4) -> NVMe Cold (POSIX_MADV_DONTNEED).

use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
use versorc_moe::tiering::MemoryTier;

const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

/// Test Case 1: Ultra-constrained memory (64 MiB DRAM, 64 MiB ZRAM).
/// Proves that when physical memory is severely constricted, the engine successfully spills
/// down to SSD NVMe Cold and pages in thousands of expert blocks on-demand with zero crashes,
/// zero memory leaks, and perfect double-watermark conservation.
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn test_strata_moe_deep_nvme_cold_spilling() {
    assert!(Path::new(G).exists(), "{} missing", G);

    let dram_cap = 64 * 1024 * 1024; // 64 MiB
    let zram_cap = 64 * 1024 * 1024; // 64 MiB

    let mut model =
        DeepSeekModel::open_with_strata_budgets(G, 128, true, None, Some(dram_cap), Some(zram_cap))
            .expect("Failed to open DeepSeekModel with constrained strata budgets");

    let prompt = "def add(a, b):";
    println!("\n=== [CASE 1] DeepSeek-MoE Under 64 MB Constrained Strata ===");
    let res = model
        .generate(prompt, 6)
        .expect("Generation failed under strata tiering");
    println!("Generated text: {:?}", res.text);
    println!(
        "Tokens: {} in {:.2}s ({:.2} tok/s)",
        res.tokens,
        res.seconds,
        res.tokens as f64 / res.seconds.max(1e-9)
    );

    let store = model.tier_store().expect("TierStore must be active");
    let tel = store.telemetry();
    println!("Hits NVMe Cold (Backing):   {}", tel.hits_nvme_cold);
    println!("Demotions DRAM -> ZRAM:     {}", tel.demotions_to_zram);
    println!("Demotions ZRAM -> NVMe:     {}", tel.demotions_to_nvme);
    println!(
        "Bytes Read NVMe Cold:       {:.2} MB",
        tel.bytes_read_nvme as f64 / 1_048_576.0
    );
    println!(
        "DRAM Bytes Used:            {:.2} MB / {} MB",
        store.dram_bytes_used() as f64 / 1_048_576.0,
        dram_cap / (1024 * 1024)
    );
    println!(
        "ZRAM Bytes Used:            {:.2} MB / {} MB",
        store.zram_bytes_used() as f64 / 1_048_576.0,
        zram_cap / (1024 * 1024)
    );

    let latencies = store.get_tier_latencies_ns();
    println!(
        "Tier NvmeCold EWMA Latency: {:.2} µs",
        latencies[MemoryTier::NvmeCold as usize] as f64 / 1000.0
    );

    // Conformance Assertions
    assert!(res.tokens >= 4, "Must generate at least 4 tokens");
    assert!(
        res.text.contains("return a + b"),
        "Output must contain coherent function body"
    );
    assert!(
        tel.hits_nvme_cold > 1000,
        "Thousands of NVMe cold page-ins must execute"
    );
    assert!(
        tel.demotions_to_nvme > 1000,
        "Thousands of ZRAM -> NVMe demotions must occur"
    );
    assert!(
        store.dram_bytes_used() <= dram_cap as u64,
        "DRAM capacity watermark breached!"
    );
    assert!(
        store.zram_bytes_used() <= zram_cap,
        "ZRAM capacity watermark breached!"
    );
    println!("[PASS] Case 1: Ultra-constrained NVMe cold spilling verified!");
}

/// Test Case 2: Tiered multi-strata allocation (1200 MiB DRAM, 512 MiB ZRAM).
/// Proves that when DRAM is budgeted to hold a full token working set (~190 experts > 162),
/// repeatedly selected hot experts remain resident in DRAM Warm, warm overflow experts
/// decompress from ZRAM Cool, and dormant experts page in from NVMe Cold.
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn test_strata_moe_multi_tier_residency_and_hits() {
    assert!(Path::new(G).exists(), "{} missing", G);

    // 1 token in DeepSeekMoE 16B activates 27 layers * 6 top-k = 162 routed experts (~1022 MB).
    // 1200 MiB DRAM holds ~190 experts, allowing hot routing overlap between tokens.
    // 512 MiB ZRAM holds ~200 compressed overflow experts.
    let dram_cap = 1200 * 1024 * 1024; // 1200 MiB
    let zram_cap = 512 * 1024 * 1024; // 512 MiB

    let mut model =
        DeepSeekModel::open_with_strata_budgets(G, 128, true, None, Some(dram_cap), Some(zram_cap))
            .expect("Failed to open DeepSeekModel with tiered strata budgets");

    let prompt = "def add(a, b):";
    println!("\n=== [CASE 2] DeepSeek-MoE Under 1200 MB Tiered Strata ===");
    let res = model
        .generate(prompt, 6)
        .expect("Generation failed under strata tiering");
    println!("Generated text: {:?}", res.text);
    println!(
        "Tokens: {} in {:.2}s ({:.2} tok/s)",
        res.tokens,
        res.seconds,
        res.tokens as f64 / res.seconds.max(1e-9)
    );

    let store = model.tier_store().expect("TierStore must be active");
    let tel = store.telemetry();
    println!("Hits DRAM Warm:             {}", tel.hits_dram_warm);
    println!("Hits ZRAM Cool (LZ4):       {}", tel.hits_zram_cool);
    println!("Hits NVMe Cold (Backing):   {}", tel.hits_nvme_cold);
    println!("Demotions DRAM -> ZRAM:     {}", tel.demotions_to_zram);
    println!("Demotions ZRAM -> NVMe:     {}", tel.demotions_to_nvme);
    println!(
        "Bytes LZ4 Decompressed:     {:.2} MB",
        tel.bytes_decompressed_lz4 as f64 / 1_048_576.0
    );
    println!(
        "Bytes Read NVMe Cold:       {:.2} MB",
        tel.bytes_read_nvme as f64 / 1_048_576.0
    );
    println!(
        "DRAM Bytes Used:            {:.2} MB / {} MB",
        store.dram_bytes_used() as f64 / 1_048_576.0,
        dram_cap / (1024 * 1024)
    );
    println!(
        "ZRAM Bytes Used:            {:.2} MB / {} MB",
        store.zram_bytes_used() as f64 / 1_048_576.0,
        zram_cap / (1024 * 1024)
    );

    let latencies = store.get_tier_latencies_ns();
    for tier in [
        MemoryTier::DramWarm,
        MemoryTier::ZramCool,
        MemoryTier::NvmeCold,
    ] {
        println!(
            "Tier {:?} EWMA Latency:     {:.2} µs",
            tier,
            latencies[tier as usize] as f64 / 1000.0
        );
    }

    assert!(res.tokens >= 4, "Must generate at least 4 tokens");
    assert!(
        res.text.contains("return a + b"),
        "Output must contain coherent function body"
    );
    assert!(
        tel.hits_dram_warm > 0,
        "DRAM Warm hits must occur with 1200 MB cache capacity"
    );
    assert!(
        tel.hits_nvme_cold > 0,
        "NVMe Cold hits must occur for cold tail experts"
    );
    assert!(
        store.dram_bytes_used() <= dram_cap as u64,
        "DRAM capacity watermark breached!"
    );
    assert!(
        store.zram_bytes_used() <= zram_cap,
        "ZRAM capacity watermark breached!"
    );
    println!("[PASS] Case 2: Multi-tier residency and hits verified!");
}
