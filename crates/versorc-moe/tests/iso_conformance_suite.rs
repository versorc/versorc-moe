//! ISO-referenced verification test suite for versorc-tiering.
//! Validates anti-starvation, coarse block granularity, Vulkan discrete GPU discovery,
//! thermal cooling cascade, lock-free quota leases, and Universal Tick synchronization.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use versorc_moe::tiering::*;

// ============================================================================
// 1. GUARDRAIL & GRANULARITY ENFORCEMENT (ISO 5055 / CWE-400 / G-01, G-02)
// ============================================================================

#[test]
fn test_guard_01_coarse_block_granularity_enforcement() {
    let id_valid = BlockId::new(1, 4, BlockKind::RoutedExpert);
    let digest = WeightDigest::of(&[&[1u8, 2, 3, 4]]);

    // Valid: 4.86 MB expert block
    let desc_valid = BlockDescriptor {
        id: id_valid,
        gate_bytes: 1_622_016,
        up_bytes: 1_622_016,
        down_bytes: 1_622_016,
        down_ggml_type: 100, // VrcAsym64
        digest,
    };
    assert!(desc_valid.validate().is_ok());

    // Invalid: single scattered row of 256 bytes (Guardrail G-02 violation)
    let desc_invalid = BlockDescriptor {
        id: BlockId::new(1, 4, BlockKind::ContiguousColumnTile),
        gate_bytes: 128,
        up_bytes: 128,
        down_bytes: 0,
        down_ggml_type: 100,
        digest,
    };
    let err = desc_invalid.validate().unwrap_err();
    assert!(err.contains("Guardrail G-02 violation"));
}

// ============================================================================
// 2. DISCRETE GPU DISCOVERY & 75% VRAM BUDGET (ISO 25010 / G-04)
// ============================================================================

#[test]
#[ignore = "requires VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"]
fn test_guard_04_discrete_gpu_vram_probe_no_mock() {
    let probe_result = probe_discrete_gpu_vram(0.75);
    match probe_result {
        Ok(budget) => {
            println!(
                "Hardware Detected: {} | Total Device-Local: {:.2} GiB | Tier0 75% Budget: {:.2} GiB",
                budget.device_name,
                budget.total_device_local_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                budget.tier0_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            assert!(
                budget.device_name.to_lowercase().contains("rtx")
                    || budget.device_name.to_lowercase().contains("geforce")
                    || budget.device_name.to_lowercase().contains("nvidia"),
                "expected discrete NVIDIA GPU, got: {}",
                budget.device_name
            );
            assert!(budget.total_device_local_bytes >= 4 * 1024 * 1024 * 1024);
            assert_eq!(
                budget.tier0_budget_bytes,
                (budget.heap_budget_bytes as f64 * 0.75) as u64
            );
        }
        Err(e) => {
            panic!("Vulkan discrete GPU probe failed: {}", e);
        }
    }
}

// ============================================================================
// 3. ANONYMOUS THP ARENA & CACHE-LINE BUFFERS (ISO 25010 / G-03)
// ============================================================================

#[test]
fn test_arena_01_thp_dram_arena_and_cache_buffers() {
    // 1. CacheLineBuffer alignment
    let cbuf = alloc_cache_aligned_f32(2048);
    let addr = cbuf.as_ptr() as usize;
    assert_eq!(
        addr % 64,
        0,
        "buffer not 64-byte cache-line aligned: 0x{:x}",
        addr
    );

    // 2. Anonymous THP Arena
    let arena = ThpDramArena::new(4 * 1024 * 1024).expect("allocate 4 MiB THP arena");
    assert!(arena.capacity() >= 4 * 1024 * 1024);
    assert_eq!(arena.capacity() % (2 * 1024 * 1024), 0);

    // Read/write slice
    let slice = arena.slice(0, 1024).expect("slice");
    assert_eq!(slice[0], 0);

    // Apply OS cooling advice
    arena.apply_cooling_advice(0, 2 * 1024 * 1024, MemoryTier::ZramCool);
    arena.apply_cooling_advice(2 * 1024 * 1024, 2 * 1024 * 1024, MemoryTier::NvmeCold);
}

// ============================================================================
// 4. ANTI-STARVATION THREAD GOVERNOR (ISO 25010 / G-07)
// ============================================================================

#[test]
fn test_gov_01_thread_anti_starvation_sched_batch() {
    let pool = build_non_starving_compute_pool(4).expect("build thread pool");
    let results: Vec<(i32, i32)> = pool.install(|| {
        use rayon::prelude::*;
        (0..4)
            .into_par_iter()
            .map(|_| versorc_moe::tiering::thread_gov::inspect_current_thread_priority())
            .collect()
    });

    #[cfg(target_os = "linux")]
    for (idx, (policy, nice)) in results.into_iter().enumerate() {
        println!("Worker {}: policy={}, nice={}", idx, policy, nice);
        // SCHED_BATCH in Linux is 3
        assert_eq!(policy, libc::SCHED_BATCH, "expected SCHED_BATCH (3)");
        assert!(nice >= 10, "expected nice >= 10, got {}", nice);
    }
}

// ============================================================================
// 5. THERMAL COOLING CASCADE & CAPACITY CEILING (ISO 29119 / ISO 25010)
// ============================================================================

#[test]
fn test_cool_01_monotonic_thermal_cooling_cascade() {
    let budgets = DeviceTierBudgets {
        vram_budget_bytes: 10 * 1024 * 1024,
        dram_budget_bytes: 20 * 1024 * 1024,
        zram_budget_bytes: 20 * 1024 * 1024,
    };
    let mut gov = ThermalCoolingGovernor::new(budgets, 2, 2);

    let exp1 = BlockId::new(1, 0, BlockKind::RoutedExpert);
    let shared = BlockId::new(1, 1, BlockKind::SharedExpert);

    gov.register_block(exp1, 5 * 1024 * 1024, MemoryTier::VramHot);
    gov.register_block(shared, 5 * 1024 * 1024, MemoryTier::VramHot);

    // Initial state
    assert_eq!(gov.get_entry(&exp1).unwrap().tier, MemoryTier::VramHot);
    assert_eq!(gov.get_entry(&shared).unwrap().tier, MemoryTier::VramHot);

    // Step tick 1: touch shared, do not touch exp1
    gov.advance_tick(&[shared]);

    // Step tick 2: half_life reached -> exp1 cools VramHot -> DramWarm
    let trans = gov.advance_tick(&[shared]);
    assert!(trans
        .iter()
        .any(|t| t.id == exp1 && t.from == MemoryTier::VramHot && t.to == MemoryTier::DramWarm));
    assert_eq!(gov.get_entry(&exp1).unwrap().tier, MemoryTier::DramWarm);
    // Shared expert is pinned: never cools down
    assert_eq!(gov.get_entry(&shared).unwrap().tier, MemoryTier::VramHot);

    // Step tick 3 & 4: exp1 cools DramWarm -> ZramCool
    gov.advance_tick(&[shared]);
    let trans4 = gov.advance_tick(&[shared]);
    assert!(trans4
        .iter()
        .any(|t| t.id == exp1 && t.to == MemoryTier::ZramCool));
    assert_eq!(gov.get_entry(&exp1).unwrap().tier, MemoryTier::ZramCool);
}

// ============================================================================
// 6. CRYPTOGRAPHIC DIGEST INTEGRITY (ISO 27002 §8.24)
// ============================================================================

#[test]
fn test_int_01_blake3_cryptographic_weight_digest() {
    let data_a = vec![0x42u8; 4096];
    let mut data_b = data_a.clone();
    data_b[2048] ^= 0x01; // Flip exactly 1 bit

    let d_a = WeightDigest::of(&[&data_a]);
    let d_b = WeightDigest::of(&[&data_b]);

    assert_ne!(d_a, d_b, "BLAKE3 digest collision under 1-bit mutation");

    // Header serialization & deserialization
    let id = BlockId::new(2, 5, BlockKind::RoutedExpert);
    let header = VerifiedExpertPulseHeader::new(100, id, 0.42, 2048, d_a);
    let bytes = header.as_bytes();
    assert_eq!(bytes.len(), 64);

    let parsed = VerifiedExpertPulseHeader::from_bytes(bytes).expect("parse header");
    assert_eq!(parsed.tick_id, 100);
    assert_eq!(parsed.id, id);
    assert_eq!(parsed.digest, d_a.0);
}

// ============================================================================
// 7. LOCK-FREE COMMUNITY QUOTA CONTENTION (ISO 5055 / CWE-362)
// ============================================================================

#[test]
fn test_quota_01_lock_free_community_quota_contention() {
    let quota = Arc::new(CommunityQuota::new(10 * 1024 * 1024)); // 10 MiB limit
    let threads = 8;
    let iterations = 10_000;

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let q = Arc::clone(&quota);
            std::thread::spawn(move || {
                for i in 0..iterations {
                    let req = ((i % 5) + 1) * 1024 * 1024; // 1 to 5 MiB
                    if let Some(_lease) = q.try_acquire(req) {
                        assert!(
                            q.used() <= q.limit(),
                            "quota ceiling breached: {} > {}",
                            q.used(),
                            q.limit()
                        );
                        // Lease dropped here
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(quota.used(), 0, "residual leaks in community quota");
}

// ============================================================================
// 8. UNIVERSAL TICK MULTI-TIER SYNCHRONIZATION (ISO 25010)
// ============================================================================

struct MockTierBackend {
    id: BackendId,
    tier: MemoryTier,
    submit_count: Arc<AtomicUsize>,
}

impl TierBackend for MockTierBackend {
    fn id(&self) -> BackendId {
        self.id
    }
    fn tier(&self) -> MemoryTier {
        self.tier
    }
    fn load_verified(&mut self, _desc: &BlockDescriptor, _raw: &[u8]) -> Result<(), TierError> {
        Ok(())
    }
    fn evict(&mut self, _id: BlockId) -> Result<(), TierError> {
        Ok(())
    }
    fn prefetch_async(&self, _ids: &[BlockId]) {}
    fn submit_batch(
        &self,
        _x: &[f32],
        items: &[(BlockId, f32)],
    ) -> Result<DispatchTicket, TierError> {
        self.submit_count.fetch_add(items.len(), Ordering::Relaxed);
        Ok(DispatchTicket(1))
    }
    fn wait_and_accumulate(
        &self,
        _ticket: DispatchTicket,
        out: &mut [f32],
    ) -> Result<(), TierError> {
        // Each mock backend contributes 1.0 to all coordinates
        for v in out.iter_mut() {
            *v += 1.0;
        }
        Ok(())
    }
}

#[test]
fn test_tick_01_universal_tick_multi_tier_aggregation() {
    let submit_gpu = Arc::new(AtomicUsize::new(0));
    let submit_cpu = Arc::new(AtomicUsize::new(0));

    let mut backends: BTreeMap<BackendId, Box<dyn TierBackend>> = BTreeMap::new();
    backends.insert(
        BackendId(0),
        Box::new(MockTierBackend {
            id: BackendId(0),
            tier: MemoryTier::VramHot,
            submit_count: Arc::clone(&submit_gpu),
        }),
    );
    backends.insert(
        BackendId(1),
        Box::new(MockTierBackend {
            id: BackendId(1),
            tier: MemoryTier::NvmeCold,
            submit_count: Arc::clone(&submit_cpu),
        }),
    );

    let mut coord = UniversalTickCoordinator::new(backends, 8);
    let mut sink = InMemoryStageSink::default();

    let x = [1.0f32; 8];
    let routed = vec![
        (
            BlockId::new(0, 1, BlockKind::RoutedExpert),
            0.5,
            BackendId(0),
        ),
        (
            BlockId::new(0, 2, BlockKind::RoutedExpert),
            0.5,
            BackendId(1),
        ),
    ];
    let mut out = [0.0f32; 8];

    let metrics = coord
        .execute_universal_tick(0, &x, &routed, &[], &mut out, &mut sink)
        .expect("tick execute");

    // Both backends were called: 1.0 + 1.0 = 2.0
    for v in out {
        assert_eq!(v, 2.0);
    }
    // The pacing tier must be the slowest (NvmeCold)
    assert_eq!(metrics.pacing_tier, MemoryTier::NvmeCold);
    assert_eq!(coord.tick_counter(), 1);
    assert_eq!(sink.last_stage, 0);
}

// ============================================================================
// 9. STEP 1: CACHE TOPOLOGY & DYNAMIC TICK HORIZON (ISO 25010)
// ============================================================================

#[test]
fn test_step_1_cache_topology_and_dynamic_tick_horizon() {
    let topo = CpuCacheTopology::probe();
    println!(
        "Cache Probed: L1d={} KiB | L2={} KiB | L3={} MiB | Line={} B | Cores={}",
        topo.l1d_bytes_per_core / 1024,
        topo.l2_bytes_per_core / 1024,
        topo.l3_total_bytes / (1024 * 1024),
        topo.line_size_bytes,
        topo.num_physical_cores
    );
    assert!(topo.l1d_bytes_per_core >= 32 * 1024);
    assert!(topo.l2_bytes_per_core >= 256 * 1024);
    assert_eq!(topo.line_size_bytes, 64);

    let l2_tile = topo.optimal_l2_tile_rows(2048, 1);
    assert!((32..=512).contains(&l2_tile));

    // Dynamic tick horizon bounds
    let latencies = [50_000, 200_000, 600_000, 1_400_000, 15_000_000]; // ns
    let horizon_small = DynamicTickHorizon::from_model_and_budgets(
        2 * 1024 * 1024 * 1024, // 2 GB model
        4 * 1024 * 1024 * 1024, // 4 GB VRAM
        8 * 1024 * 1024 * 1024,
        2 * 1024 * 1024 * 1024,
        latencies,
    );
    assert_eq!(horizon_small.model_ceiling, MemoryTier::VramHot);
    assert!(!horizon_small.needs_disk_or_zram_prefetch());

    let (tier, dur) = horizon_small.stage_tick_target(&[MemoryTier::VramHot]);
    assert_eq!(tier, MemoryTier::VramHot);
    assert_eq!(dur.as_nanos(), 50_000);
}

// ============================================================================
// 10. STEP 2: SLOT-INDEXED PARALLEL EXPERT DISPATCH (ISO 5055 / CWE-362)
// ============================================================================

#[test]
fn test_step_2_slot_scratchpad_pool_parallel_execution() {
    let mut pool = SlotScratchpadPool::new(8, 2048, 1408);
    let selected = vec![
        (0usize, 0.25f32),
        (1usize, 0.50f32),
        (2usize, 0.75f32),
        (3usize, 1.00f32),
        (4usize, 0.10f32),
        (5usize, 0.20f32),
    ];
    let mut out = vec![0.0f32; 2048];

    // Evaluate experts in parallel across physical cores with 0 mutexes and 0 deadlocks
    let res = pool.execute_parallel(&selected, &mut out, |expert_id, weight, scratch| {
        // Mock inner GEMV: fill gate/up, compute act, write to out
        scratch.gate[0] = 1.0;
        scratch.up[0] = 2.0;
        scratch.act[0] = scratch.gate[0] * scratch.up[0];
        for v in scratch.acc.iter_mut() {
            *v += weight * (expert_id as f32 + 1.0);
        }
        Ok(())
    });

    assert!(res.is_ok(), "parallel execution failed");
    // Expected sum: 0.25*1 + 0.50*2 + 0.75*3 + 1.00*4 + 0.10*5 + 0.20*6 = 0.25 + 1.0 + 2.25 + 4.0 + 0.5 + 1.2 = 9.20
    let expected = 0.25 * 1.0 + 0.50 * 2.0 + 0.75 * 3.0 + 1.00 * 4.0 + 0.10 * 5.0 + 0.20 * 6.0;
    assert!(
        (out[0] - expected).abs() < 1e-4,
        "got {} expected {}",
        out[0],
        expected
    );
    assert!((out[2047] - expected).abs() < 1e-4);
}

// ============================================================================
// 11. STEP 3: PHYSICAL TIER STORE WITH LZ4 & W-TINYLFU (ISO 25010)
// ============================================================================

#[test]
fn test_step_3_physical_tier_store_lz4_and_moka() {
    let store = PhysicalTierStore::new(8 * 1024 * 1024).expect("init physical store");
    let raw_payload = vec![0x37u8; 16 * 1024]; // 16 KB raw expert block
    let digest = WeightDigest::of(&[&raw_payload]);
    let block_id = BlockId::new(1, 7, BlockKind::RoutedExpert);

    let desc = BlockDescriptor {
        id: block_id,
        gate_bytes: 4096,
        up_bytes: 4096,
        down_bytes: 8192,
        down_ggml_type: 100,
        digest,
    };

    // 1. Ingest into Tier 2 (LZ4 compressed RAM)
    store
        .ingest_block(desc, &raw_payload, MemoryTier::ZramCool)
        .expect("ingest");
    assert_eq!(store.zram_compressed_blocks(), 1);

    // 2. Read expert with on-the-fly LZ4 decompression
    let mut read_buf = vec![0u8; 16 * 1024];
    let n_read = store
        .read_expert(block_id, &mut read_buf)
        .expect("read expert");
    assert_eq!(n_read, 16 * 1024);
    assert_eq!(read_buf, raw_payload);

    // 3. Verify digest matches bit-for-bit
    let read_digest = WeightDigest::of(&[&read_buf]);
    assert_eq!(read_digest, digest);
}

// ============================================================================
// 12. STEP 4: DUAL VULKAN GPU ENUMERATION WITHOUT MOCK DATA (ISO 25010 / G-04)
// ============================================================================

#[test]
#[ignore = "requires VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"]
fn test_step_4_dual_vulkan_gpu_probe_no_mock() {
    let topo = probe_vulkan_topology(0.75).expect("probe vulkan topology");
    println!("=== Real Physical Vulkan Devices Enumerated ===");
    if let Some(ref d) = topo.discrete {
        println!(
            "Discrete GPU:   {} | VRAM: {:.2} GiB | Tier0 Budget (75%): {:.2} GiB",
            d.device_name,
            d.total_device_local_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            d.tier0_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        assert!(d.total_device_local_bytes >= 4 * 1024 * 1024 * 1024);
    } else {
        panic!("Discrete GPU must be present on this host");
    }

    if let Some(ref i) = topo.integrated {
        println!(
            "Integrated GPU: {} | Shared UMA: {:.2} GiB | UMA Budget (75%): {:.2} GiB",
            i.device_name,
            i.shared_uma_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            i.tier_uma_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        assert!(
            i.device_name.to_lowercase().contains("amd")
                || i.device_name.to_lowercase().contains("radeon")
        );
    } else {
        println!("Note: Integrated GPU not exposed via Vulkan loader on this session");
    }

    // Solve layer split across real units
    let compiler = IntelligentTopologyCompiler::new(
        CpuCacheTopology::probe(),
        vec![
            CalibratedUnitCost {
                unit: ComputeUnit::DiscreteGpuVulkan { device_index: 0 },
                resident_eval_us: 45.0,
                activation_rtt_us: 12.0,
                weight_migration_us: 420.0,
                ddr5_bus_contention: 0.0,
            },
            CalibratedUnitCost {
                unit: ComputeUnit::CpuAvx2Tiled,
                resident_eval_us: 180.0,
                activation_rtt_us: 0.0,
                weight_migration_us: 0.0,
                ddr5_bus_contention: 0.0,
            },
        ],
    );
    let plan = compiler.solve_layer_split(6, 4); // 4 resident hits in VRAM out of 6
    println!(
        "Optimal Split for k=6 (4 hits): dGPU={}, iGPU={}, CPU={} | predicted latency: {} µs",
        plan.on_discrete_gpu, plan.on_integrated_gpu, plan.on_cpu_avx2, plan.predicted_tick_us
    );
    assert_eq!(plan.on_discrete_gpu, 4);
    assert_eq!(plan.on_cpu_avx2, 2);
}

// ============================================================================
// 13. HOST PHYSICAL MEMORY TELEMETRY WITHOUT HARDCODED FALLBACKS
// ============================================================================

#[test]
fn test_telemetry_01_physical_kernel_memory_probe() {
    let host = probe_host_memory_telemetry();
    println!(
        "Physical Telemetry Probed: Total DRAM: {:.2} GiB | Available DRAM: {:.2} GiB | zram: {:.2} GiB",
        host.total_dram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        host.available_dram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        host.zram_disksize_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    assert!(
        host.total_dram_bytes >= 8 * 1024 * 1024 * 1024,
        "Total DRAM must be >= 8 GiB on this host"
    );
    assert!(host.available_dram_bytes > 0, "Available DRAM must be > 0");

    let budgets = DeviceTierBudgets::from_physical_telemetry(0.75, 1_220_000_000);
    println!(
        "75% Budgets Constructed: VRAM: {:.2} GiB | DRAM: {:.2} GiB | zram: {:.2} GiB",
        budgets.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        budgets.dram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        budgets.zram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    if versorc_moe::tiering::probe_discrete_gpu_vram(0.75).is_ok() {
        assert!(budgets.vram_budget_bytes > 0);
    } else {
        assert_eq!(budgets.vram_budget_bytes, 0);
    }
    assert!(budgets.dram_budget_bytes > 0);
}

// ============================================================================
// 14. UNIVERSAL MEMORY ARCHITECTURE CLASSIFICATION (ReBAR / UMA INTROSPECTION)
// ============================================================================

#[test]
#[ignore = "requires Vulkan compute device (GPU)"]
fn test_guard_05_universal_memory_architecture_classification() {
    let topo = probe_vulkan_topology(0.75).expect("probe_vulkan_topology");
    assert!(
        topo.discrete.is_some() || topo.integrated.is_some(),
        "Expected at least one Vulkan discrete or integrated GPU"
    );
    if let Some(discrete) = topo.discrete {
        println!(
            "Discrete GPU: {} | Architecture: {} | Supports ReBAR: {}",
            discrete.device_name, discrete.architecture, discrete.supports_rebar
        );
        assert!(discrete.total_device_local_bytes > 0);
        assert!(matches!(
            discrete.architecture,
            versorc_moe::tiering::GpuMemoryArchitecture::DiscreteReBar
                | versorc_moe::tiering::GpuMemoryArchitecture::DiscreteStaged
        ));
    }
    if let Some(integrated) = topo.integrated {
        println!(
            "Integrated GPU: {} | Architecture: {}",
            integrated.device_name, integrated.architecture
        );
        assert_eq!(
            integrated.architecture,
            versorc_moe::tiering::GpuMemoryArchitecture::UnifiedMemory
        );
    }
}
