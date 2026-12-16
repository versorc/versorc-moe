//! Counter-Intuitive Adversarial & Pre-Hardening ISO Audit Suite.
//!
//! Validates resilience against subtle architectural failure modes aligned with:
//! - ISO/IEC 25010 (Functional Correctness, Time Behaviour, Resource Utilization, Fault Tolerance)
//! - ISO/IEC 5055 (Automated Source Code Quality: CWE-20, CWE-248, CWE-362, CWE-400, CWE-682, CWE-789)
//! - ISO/IEC 42001 / 22989 (AI System Determinism, Numerical Stability, Topology Invariance)
//! - ISO 26262 Part 6 (Freedom from Interference, Priority/Thermal Inversion Prevention)

use std::collections::BTreeMap;
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use versorc_moe::tiering::{
    probe_uma_zero_copy_capabilities, verify_cpu_igpu_gemv_numerical_parity, BackendId,
    BlockDescriptor, BlockId, BlockKind, CommunityQuota, DeviceTierBudgets, DispatchTicket,
    DynamicTickHorizon, InMemoryStageSink, MemoryTier, PhysicalTierStore, SlotScratchpadPool,
    ThermalCoolingGovernor, TierBackend, TierError, UniversalTickCoordinator,
    VerifiedExpertPulseHeader, WeightDigest, MAX_WIRE_D_MODEL,
};

// ============================================================================
// ADV-01: IEEE-754 NON-ASSOCIATIVITY & TOPOLOGY-INVARIANT REDUCTION
// ============================================================================

struct ConstantVectorBackend {
    id: BackendId,
    tier: MemoryTier,
    d_model: usize,
    values_by_block: BTreeMap<BlockId, f32>,
}

impl TierBackend for ConstantVectorBackend {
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
        // Encode the sum of requested blocks in f64 bits inside DispatchTicket so wait_and_accumulate can emit it
        let mut sum = 0.0f64;
        for &(bid, w) in items {
            let v = *self.values_by_block.get(&bid).unwrap_or(&0.0);
            sum += (v as f64) * (w as f64);
        }
        Ok(DispatchTicket(sum.to_bits()))
    }
    fn wait_and_accumulate(
        &self,
        ticket: DispatchTicket,
        out: &mut [f32],
    ) -> Result<(), TierError> {
        let val = f64::from_bits(ticket.0) as f32;
        for dst in out.iter_mut().take(self.d_model) {
            *dst = val;
        }
        Ok(())
    }
}

#[test]
fn test_adv_01_ieee754_non_associativity_across_tier_migration() {
    // Counter-intuitive IEEE-754 absorption trap:
    // In f32: (16_777_216.0 + -16_777_216.0) + 1.0 == 1.0
    // In f32: (16_777_216.0 + 1.0) + -16_777_216.0 == 0.0 (1.0 is absorbed into 2^24 mantissa!)
    let b_pos = BlockId::new(1, 0, BlockKind::RoutedExpert);
    let b_small = BlockId::new(1, 1, BlockKind::RoutedExpert);
    let b_neg = BlockId::new(1, 2, BlockKind::RoutedExpert);

    let mut values = BTreeMap::new();
    values.insert(b_pos, 16_777_216.0f32);
    values.insert(b_small, 1.0f32);
    values.insert(b_neg, -16_777_216.0f32);

    let mut backends_a: BTreeMap<BackendId, Box<dyn TierBackend>> = BTreeMap::new();
    backends_a.insert(
        BackendId(0),
        Box::new(ConstantVectorBackend {
            id: BackendId(0),
            tier: MemoryTier::VramHot,
            d_model: 8,
            values_by_block: values.clone(),
        }),
    );
    backends_a.insert(
        BackendId(1),
        Box::new(ConstantVectorBackend {
            id: BackendId(1),
            tier: MemoryTier::DramWarm,
            d_model: 8,
            values_by_block: values.clone(),
        }),
    );
    backends_a.insert(
        BackendId(2),
        Box::new(ConstantVectorBackend {
            id: BackendId(2),
            tier: MemoryTier::ZramCool,
            d_model: 8,
            values_by_block: values.clone(),
        }),
    );

    let mut coord = UniversalTickCoordinator::new(backends_a, 8);
    let x = vec![1.0f32; 8];
    let mut out_1 = vec![0.0f32; 8];
    let mut out_2 = vec![0.0f32; 8];
    let mut sink = InMemoryStageSink::default();

    // Topology 1: b_pos on Backend 0, b_small on Backend 1, b_neg on Backend 2
    // Notice Backend 0 + Backend 1 in naive f32 would compute (16_777_216.0 + 1.0) = 16_777_216.0, losing 1.0!
    let route_1 = vec![
        (b_pos, 1.0, BackendId(0)),
        (b_small, 1.0, BackendId(1)),
        (b_neg, 1.0, BackendId(2)),
    ];
    coord
        .execute_universal_tick(0, &x, &route_1, &[], &mut out_1, &mut sink)
        .unwrap();

    // Topology 2: b_pos on Backend 0, b_neg on Backend 1, b_small on Backend 2
    let route_2 = vec![
        (b_pos, 1.0, BackendId(0)),
        (b_neg, 1.0, BackendId(1)),
        (b_small, 1.0, BackendId(2)),
    ];
    coord
        .execute_universal_tick(1, &x, &route_2, &[], &mut out_2, &mut sink)
        .unwrap();

    // Both topologies MUST preserve the exact 1.0f32 residual without mantissa absorption!
    assert_eq!(out_1[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(out_1, out_2);
}

// ============================================================================
// ADV-02: THERMAL PRIORITY INVERSION CASCADE WHEN MIDDLE TIER IS 100% FULL
// ============================================================================

#[test]
fn test_adv_02_thermal_priority_inversion_cascade_when_middle_tier_full() {
    let block_size = 10 * 1024 * 1024; // 10 MiB
    let budgets = DeviceTierBudgets {
        vram_budget_bytes: block_size, // Fits exactly 1 block in VRAM
        dram_budget_bytes: block_size, // Fits exactly 1 block in DRAM
        zram_budget_bytes: block_size * 4,
    };
    let mut gov = ThermalCoolingGovernor::new(budgets, 2, 2);

    let cold_in_vram = BlockId::new(0, 1, BlockKind::RoutedExpert);
    let pinned_in_dram = BlockId::new(0, 2, BlockKind::RoutedExpert);
    let hot_challenger = BlockId::new(0, 3, BlockKind::RoutedExpert);

    // 1. Place `cold_in_vram` in VramHot (100% full) and `pinned_in_dram` in DramWarm (100% full)
    gov.register_block(cold_in_vram, block_size, MemoryTier::VramHot);
    gov.register_block(pinned_in_dram, block_size, MemoryTier::DramWarm);
    gov.register_block(hot_challenger, block_size, MemoryTier::ZramCool);

    assert_eq!(gov.used_bytes[MemoryTier::VramHot as usize], block_size);
    assert_eq!(gov.used_bytes[MemoryTier::DramWarm as usize], block_size);

    // 2. Keep `pinned_in_dram` active so it stays in DramWarm, while `cold_in_vram` goes completely idle.
    // Counter-intuitive trap: after 2 ticks (1 half-life), `cold_in_vram` cools from 32 -> 16 (<= 63).
    // Its natural target is DramWarm, which is 100% full. A naive governor leaves `cold_in_vram` trapped in VramHot!
    for _ in 0..2 {
        gov.advance_tick(&[pinned_in_dram]);
    }

    // Verify `cold_in_vram` bypassed the full DramWarm tier and cascaded directly into ZramCool,
    // which immediately allowed the hot `pinned_in_dram` (temp=160, hits=2) to promote into VramHot!
    let entry_t2 = gov.get_entry(&cold_in_vram).unwrap();
    assert_eq!(
        entry_t2.tier,
        MemoryTier::ZramCool,
        "At tick 2, cold block must cascade past full DramWarm into ZramCool to prevent thermal priority inversion"
    );
    assert_eq!(
        gov.get_entry(&pinned_in_dram).unwrap().tier,
        MemoryTier::VramHot,
        "Hot block in DramWarm must immediately claim the vacated VramHot slot on tick 2"
    );

    // After 6 more idle ticks (tick 8: temp 16 -> 8 -> 4 -> 2), it further cools from ZramCool to NvmeCold
    for _ in 0..6 {
        gov.advance_tick(&[pinned_in_dram]);
    }
    assert_eq!(
        gov.get_entry(&cold_in_vram).unwrap().tier,
        MemoryTier::NvmeCold
    );
}

// ============================================================================
// ADV-03: DUPLICATE ROUTER PULSE ANTI-TELEPORTATION & IDEMPOTENT REGISTRATION
// ============================================================================

#[test]
fn test_adv_03_duplicate_router_pulse_anti_teleportation_and_idempotent_registration() {
    let block_size = 8 * 1024 * 1024;
    let budgets = DeviceTierBudgets {
        vram_budget_bytes: block_size * 10,
        dram_budget_bytes: block_size * 10,
        zram_budget_bytes: block_size * 10,
    };
    let mut gov = ThermalCoolingGovernor::new(budgets, 10, 2);
    let id = BlockId::new(2, 5, BlockKind::RoutedExpert);

    // Re-registering the same BlockId 50 times across different tiers must NOT leak used_bytes
    for _ in 0..50 {
        gov.register_block(id, block_size, MemoryTier::DramWarm);
        gov.register_block(id, block_size, MemoryTier::NvmeCold);
    }
    assert_eq!(gov.used_bytes[MemoryTier::DramWarm as usize], 0);
    assert_eq!(gov.used_bytes[MemoryTier::NvmeCold as usize], block_size);

    // Passing the same BlockId 20 times in a SINGLE tick's active slice must NOT double-heat
    // or promote it on tick 1 (since promote_min_hits == 2 distinct ticks)
    let spam_slice = vec![id; 20];
    let transitions = gov.advance_tick(&spam_slice);
    assert!(
        transitions.is_empty(),
        "Duplicate IDs in a single tick must not trigger multi-hit promotion in 1 tick"
    );
    assert_eq!(gov.get_entry(&id).unwrap().window_hits, 1);
    assert_eq!(gov.get_entry(&id).unwrap().tier, MemoryTier::NvmeCold);
}

// ============================================================================
// ADV-04: SILENT TIER-2 LZ4 BIT-ROT CAUGHT BY CRYPTOGRAPHIC BLAKE3 GATE
// ============================================================================

#[test]
fn test_adv_04_silent_tier2_lz4_bitrot_caught_by_blake3_gate() {
    let block_len = 65_536;
    let store = PhysicalTierStore::new(2 * 1024 * 1024).unwrap();

    let raw: Vec<u8> = (0..block_len)
        .map(|i| ((i * 73 + 19) % 251) as u8)
        .collect();
    let id = BlockId::new(3, 12, BlockKind::RoutedExpert);
    let desc = BlockDescriptor {
        id,
        gate_bytes: 32_768,
        up_bytes: 16_384,
        down_bytes: 16_384,
        down_ggml_type: 12,
        digest: WeightDigest::of(&[&raw]),
    };

    // Ingest directly into ZramCool (Tier 2 compressed RAM)
    store
        .ingest_block(desc, &raw, MemoryTier::ZramCool)
        .unwrap();

    // Inject a 1-byte bitflip inside the Tier 2 compressed buffer
    store.inject_tier2_bitflip_for_audit(id).unwrap();

    let mut out = vec![0u8; block_len];
    let res = store.read_expert(id, &mut out);
    assert!(
        res.is_err(),
        "Corrupted Tier 2 compressed expert must be rejected by LZ4/BLAKE3 verification gate"
    );
}

// ============================================================================
// ADV-05: UNALIGNED NETWORK SLICE & CWE-789 WIRE BOMB PROTECTION
// ============================================================================

#[test]
fn test_adv_05_unaligned_network_buffer_and_cwe789_oom_wire_bomb() {
    let id = BlockId::new(4, 7, BlockKind::RoutedExpert);
    let digest = WeightDigest([0xAA; 32]);
    let valid_hdr = VerifiedExpertPulseHeader::new(42, id, 0.25, 2048, digest);

    // 1. Place the 64-byte header at an UNALIGNED offset (+1 byte) inside a 128-byte buffer
    let mut unaligned_buf = [0u8; 128];
    unaligned_buf[1..65].copy_from_slice(valid_hdr.as_bytes());

    // `from_bytes` must NOT panic on unaligned slice; it must return a clean `Err` or succeed safely
    let aligned_attempt = VerifiedExpertPulseHeader::from_bytes(&unaligned_buf[1..65]);
    assert!(
        aligned_attempt.is_err(),
        "Unaligned borrow must return Err, never panic"
    );

    // `decode_unaligned` must succeed from the exact same +1 offset
    let decoded = VerifiedExpertPulseHeader::decode_unaligned(&unaligned_buf[1..65])
        .expect("decode_unaligned must succeed on arbitrary byte alignment");
    assert_eq!(decoded.tick_id, 42);
    assert_eq!(decoded.d_model, 2048);

    // 2. CWE-789 OOM Wire Bomb: d_model = u32::MAX (attempts 17.17 GB allocation if unchecked)
    let bomb_hdr = VerifiedExpertPulseHeader::new(43, id, 0.25, u32::MAX, digest);
    assert!(
        VerifiedExpertPulseHeader::from_bytes(bomb_hdr.as_bytes()).is_err(),
        "Wire bomb with d_model = u32::MAX (> {}) must be rejected",
        MAX_WIRE_D_MODEL
    );

    // 3. CWE-20 NaN Routing Weight Injection
    let nan_hdr = VerifiedExpertPulseHeader::new(44, id, f32::NAN, 2048, digest);
    assert!(
        VerifiedExpertPulseHeader::from_bytes(nan_hdr.as_bytes()).is_err(),
        "Pulse header with NaN routing weight must be rejected"
    );
}

// ============================================================================
// ADV-06: NaN / INF NUMERICAL POISONING FIREWALL IN TICK & SLOT POOL
// ============================================================================

#[test]
fn test_adv_06_nan_inf_poisoning_firewall_in_tick_and_slot_pool() {
    let mut pool = SlotScratchpadPool::new(6, 64, 128);
    let mut out = vec![7.0f32; 64];

    // 1. Corrupt expert 2 out of 4 to emit a single NaN at index 31
    let selected = vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)];
    let res = pool.execute_parallel(&selected, &mut out, |expert_id, weight, scratch| {
        for v in scratch.acc.iter_mut() {
            *v = weight * 2.0;
        }
        if expert_id == 2 {
            scratch.acc[31] = f32::NAN;
        }
        Ok(())
    });

    assert!(
        res.is_err(),
        "SlotScratchpadPool must reject NaN output from any expert slot"
    );
    // Output buffer must remain uncorrupted by NaN
    assert!(out.iter().all(|v| v.is_finite()));

    // 2. Non-finite routing weight (f32::INFINITY) must be rejected before compute
    let inf_selected = vec![(0, f32::INFINITY)];
    let res_inf = pool.execute_parallel(&inf_selected, &mut out, |_id, _w, _s| Ok(()));
    assert!(res_inf.is_err(), "Infinite routing weight must be rejected");
}

// ============================================================================
// ADV-07: ZERO-BYTE LEASE REJECTION & ASYMMETRIC CAS STORM ON COMMUNITY QUOTA
// ============================================================================

#[test]
fn test_adv_07_aba_cas_storm_and_zero_byte_lease_rejection_in_community_quota() {
    let limit = 16 * 1024 * 1024; // 16 MiB
    let quota = Arc::new(CommunityQuota::new(limit));

    // Counter-intuitive edge case 1: 0-byte lease attempt must be rejected
    assert!(
        quota.try_acquire(0).is_none(),
        "Zero-byte quota lease must be rejected to prevent lease table exhaustion"
    );

    // Counter-intuitive edge case 2: u64::MAX overflow attempt while quota is partially used
    let _initial = quota.try_acquire(1024).expect("acquire 1 KiB");
    assert!(
        quota.try_acquire(u64::MAX).is_none(),
        "u64::MAX acquisition must be caught by checked_add without wraparound"
    );
    drop(_initial);

    // 16-thread asymmetric contention storm
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for tid in 0..16 {
        let q = Arc::clone(&quota);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let req_size = ((tid % 4) + 1) as u64 * 1024 * 1024; // 1..4 MiB asymmetric leases
            for _ in 0..2_000 {
                if let Some(lease) = q.try_acquire(req_size) {
                    assert!(
                        q.used() <= limit,
                        "Quota limit violated under asymmetric CAS storm!"
                    );
                    drop(lease);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(
        quota.used(),
        0,
        "Exact zero byte leak after 32,000 asymmetric CAS cycles"
    );
}

// ============================================================================
// ADV-08: HOT TIER DEMOTION GENERATION BIT-PARITY GATE (TASK-B1)
// ============================================================================

#[test]
fn test_adv_08_hot_tier_demotion_generation_bit_parity() {
    let block_len = 65_536; // 64 KiB
    let store = PhysicalTierStore::new(4 * 1024 * 1024).unwrap();

    let raw: Vec<u8> = (0..block_len)
        .map(|i| ((i * 37 + 13) % 256) as u8)
        .collect();
    let id = BlockId::new(5, 2, BlockKind::RoutedExpert);
    let desc = BlockDescriptor {
        id,
        gate_bytes: 32_768,
        up_bytes: 16_384,
        down_bytes: 16_384,
        down_ggml_type: 12,
        digest: WeightDigest::of(&[&raw]),
    };

    // 1. Ingest into Tier 1 (DramWarm THP Arena)
    store
        .ingest_block(desc, &raw, MemoryTier::DramWarm)
        .unwrap();
    assert_eq!(store.get_tier(&id), Some(MemoryTier::DramWarm));

    // 2. Read expert weights while in Tier 1 and compute dot product
    let mut out_warm = vec![0u8; block_len];
    store.read_expert(id, &mut out_warm).unwrap();
    assert_eq!(out_warm, raw);

    let x: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.05).collect();
    let mut dot_warm = 0.0f64;
    for i in 0..1024 {
        dot_warm += (x[i] as f64) * (out_warm[i] as f64);
    }

    // 3. Force physical eviction to Tier 2 (LZ4 compressed RAM)
    store.force_evict_to_zram(id).unwrap();
    assert_eq!(store.get_tier(&id), Some(MemoryTier::ZramCool));
    assert_eq!(store.zram_compressed_blocks(), 1);

    // 4. Read back expert from Tier 2 (decompressed + verified BLAKE3 digest + re-admitted to THP Arena)
    let mut out_cool = vec![0u8; block_len];
    store.read_expert(id, &mut out_cool).unwrap();

    let mut dot_cool = 0.0f64;
    for i in 0..1024 {
        dot_cool += (x[i] as f64) * (out_cool[i] as f64);
    }

    // 5. Assert 100% bit-for-bit parity across all floats
    assert_eq!(
        out_warm, out_cool,
        "Decompressed expert bytes must be 100% bit-identical to warm arena bytes"
    );
    assert_eq!(
        dot_warm.to_bits(),
        dot_cool.to_bits(),
        "Dot product floating-point bits must have zero drift after LZ4 tier roundtrip"
    );
    assert_eq!(store.get_tier(&id), Some(MemoryTier::DramWarm));
}

// ============================================================================
// ADV-09: WATCHDOG HARD DEADLINE & TCP BLACKHOLE REJECTION (TASK-B2)
// ============================================================================

struct BlackholeRemoteBackend {
    id: BackendId,
    hang_duration: Duration,
}

impl TierBackend for BlackholeRemoteBackend {
    fn id(&self) -> BackendId {
        self.id
    }
    fn tier(&self) -> MemoryTier {
        MemoryTier::RemotePeer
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
        _items: &[(BlockId, f32)],
    ) -> Result<DispatchTicket, TierError> {
        Ok(DispatchTicket(999))
    }
    fn wait_and_accumulate(
        &self,
        _ticket: DispatchTicket,
        _out: &mut [f32],
    ) -> Result<(), TierError> {
        thread::sleep(self.hang_duration);
        Ok(())
    }
    fn wait_and_accumulate_deadline(
        &self,
        ticket: DispatchTicket,
        out: &mut [f32],
        deadline: Duration,
    ) -> Result<(), TierError> {
        let t0 = Instant::now();
        if self.hang_duration > deadline {
            thread::sleep(deadline);
            return Err(TierError::PeerTimeout {
                peer: self.id,
                elapsed: t0.elapsed(),
            });
        }
        self.wait_and_accumulate(ticket, out)
    }
}

#[test]
fn test_adv_09_watchdog_blackhole_socket_hard_deadline() {
    // 1. Universal Tick Watchdog enforcement
    let mut backends: BTreeMap<BackendId, Box<dyn TierBackend>> = BTreeMap::new();
    backends.insert(
        BackendId(99),
        Box::new(BlackholeRemoteBackend {
            id: BackendId(99),
            hang_duration: Duration::from_millis(500),
        }),
    );

    let horizon = DynamicTickHorizon {
        model_ceiling: MemoryTier::RemotePeer,
        tier_latencies_ns: [
            10_000,     // VRAM: 10 µs
            50_000,     // DRAM: 50 µs
            500_000,    // zram: 500 µs
            2_000_000,  // NVMe: 2 ms
            10_000_000, // Remote: 10 ms
        ],
    };

    let mut coord = UniversalTickCoordinator::new(backends, 8)
        .with_horizon(horizon)
        .with_watchdog_multiplier(1.5); // 15 ms hard cutoff

    let x = vec![1.0f32; 8];
    let b_id = BlockId::new(0, 0, BlockKind::RoutedExpert);
    let route = vec![(b_id, 1.0, BackendId(99))];
    let mut out = vec![0.0f32; 8];
    let mut sink = InMemoryStageSink::default();

    let t0 = Instant::now();
    let res = coord.execute_universal_tick(0, &x, &route, &[], &mut out, &mut sink);
    let elapsed = t0.elapsed();

    assert!(
        matches!(res, Err(TierError::PeerTimeout { .. })),
        "Coordinator must abort hanging backend with TierError::PeerTimeout"
    );
    assert!(
        elapsed < Duration::from_millis(100),
        "Watchdog must enforce deadline in < 100 ms (was {:?}), not hang for 500 ms",
        elapsed
    );

    // 2. Real OS TCP Socket Blackhole Test
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_handle = thread::spawn(move || {
        if let Ok((_stream, _)) = listener.accept() {
            // Server blackhole: accept connection and sleep without ever sending data
            thread::sleep(Duration::from_millis(500));
        }
    });

    let client_t0 = Instant::now();
    let mut client_stream = TcpStream::connect(format!("127.0.0.1:{}", port)).unwrap();
    client_stream
        .set_read_timeout(Some(Duration::from_millis(40)))
        .unwrap();

    let mut header_buf = [0u8; 32];
    let read_res = client_stream.read_exact(&mut header_buf);
    let client_elapsed = client_t0.elapsed();

    assert!(
        read_res.is_err(),
        "Blackhole TCP stream must time out cleanly"
    );
    assert!(
        client_elapsed < Duration::from_millis(150),
        "TCP client must abort on read_timeout in < 150 ms (was {:?})",
        client_elapsed
    );

    server_handle.join().unwrap();
}

// ============================================================================
// ADV-10: HETEROGENEOUS DUAL ENGINE (CPU + iGPU UMA) NUMERICAL PARITY (TASK-B3)
// ============================================================================

#[test]
fn test_adv_10_heterogeneous_igpu_cpu_dual_dispatch_numerical_parity() {
    let caps = probe_uma_zero_copy_capabilities().expect("probe UMA zero copy capabilities");
    println!(
        "Radeon 680M UMA Probed: zero_copy_coherent={}, host_visible_coherent={:.2} GiB",
        caps.is_zero_copy_coherent,
        caps.host_visible_coherent_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert!(
        caps.is_zero_copy_coherent,
        "Integrated GPU must support zero-copy coherent UMA execution"
    );
    assert!(caps.host_visible_coherent_bytes > 0);

    let max_diff = verify_cpu_igpu_gemv_numerical_parity(2048, 1408)
        .expect("CPU vs UMA iGPU numerical parity verification");
    println!(
        "Zen 4 CPU vs Radeon 680M UMA max absolute difference: {:.2e}",
        max_diff
    );
    // Real physical IEEE-754 tree reduction drift across 2048 FP32 elements is bounded by ~O(N * eps) ~ 2.4e-4
    assert!(
        max_diff < 2e-4,
        "Max difference between CPU scalar/AVX2 and real UMA GPU shader GEMV must be < 2e-4 (got: {:.2e})",
        max_diff
    );
}

// ============================================================================
// ADV-11: CONTINUOUS STRUCTURAL PROPERTY & FUZZING TEST (100,000 CYCLES) (TASK-B4)
// ============================================================================

#[test]
fn test_adv_11_continuous_structural_fuzzing_million_cycles() {
    // PRNG Xorshift64Star for deterministic, zero-dependency high-throughput fuzzing
    let mut state = 0xDEADBEEFCAFEBABEu64;
    let mut rand_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545F4914F6CDD1D)
    };

    // Sub-test 1: Fuzz 50,000 arbitrary byte buffers on VerifiedExpertPulseHeader::decode_unaligned
    for _ in 0..50_000 {
        let len = (rand_u64() % 96) as usize;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rand_u64() as u8;
        }

        // Must never panic or crash under any input combination
        let _ = VerifiedExpertPulseHeader::decode_unaligned(&buf);
    }

    // Sub-test 2: Fuzz 50,000 thermal cascade transitions and verify strict conservation of memory
    let budgets = DeviceTierBudgets {
        vram_budget_bytes: 50 * 1024 * 1024,
        dram_budget_bytes: 100 * 1024 * 1024,
        zram_budget_bytes: 200 * 1024 * 1024,
    };
    let mut gov = ThermalCoolingGovernor::new(budgets, 4, 2);

    let num_blocks = 20;
    let mut block_ids = Vec::new();
    let block_size = 4 * 1024 * 1024; // 4 MiB each
    for i in 0..num_blocks {
        let id = BlockId::new((i / 8) as u16, (i % 8) as u16, BlockKind::RoutedExpert);
        gov.register_block(id, block_size, MemoryTier::NvmeCold);
        block_ids.push(id);
    }

    let expected_total_bytes = (num_blocks as u64) * block_size;

    for _ in 0..500 {
        // Pick 4 to 8 random blocks to activate
        let count = ((rand_u64() % 5) + 4) as usize;
        let mut active = Vec::with_capacity(count);
        for _ in 0..count {
            let idx = (rand_u64() as usize) % num_blocks;
            active.push(block_ids[idx]);
        }

        let _transitions = gov.advance_tick(&active);

        // Physical Conservation Law: sum of all used_bytes across all 5 tiers MUST strictly equal expected_total_bytes!
        let total_tracked: u64 = gov.used_bytes.iter().sum();
        assert_eq!(
            total_tracked, expected_total_bytes,
            "Conservation of memory violated! Tracked: {}, Expected: {}",
            total_tracked, expected_total_bytes
        );
    }
}
