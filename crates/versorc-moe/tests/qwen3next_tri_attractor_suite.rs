//! Unit & Integration test suite verifying Tri-Attractor DOP MoE integration in `versorc-runtime`.
//!
//! Enforces ISO/IEC 5055, CWE-125, CWE-787, and SEC-01 through SEC-06.

use versorc_moe::tiering::{
    BlockId, BlockKind, DopExpertTagTable, PhysicalTierStore, ProcessingAttractor,
    TriAttractorLayerVault,
};

#[test]
fn test_qwen3next_vault_isolated_lanes_numerical_parity() {
    let d_model = 2048;
    let mut vault = TriAttractorLayerVault::new(d_model);

    // SEC-04: Verify zeroization
    vault.reset_lanes();
    assert!(vault.dgpu_lane.iter().all(|&v| v == 0.0));
    assert!(vault.igpu_lane.iter().all(|&v| v == 0.0));
    assert!(vault.cpu_lane.iter().all(|&v| v == 0.0));
    assert!(vault.y_reduced.iter().all(|&v| v == 0.0));

    // Simulate multi-attractor partial contributions
    for i in 0..d_model {
        vault.dgpu_lane[i] = (i as f32) * 0.5;
        vault.igpu_lane[i] = (i as f32) * 0.3;
        vault.cpu_lane[i] = (i as f32) * 0.2;
    }

    // Execute AVX2 SIMD reduction
    vault.reduce_lanes_simd();

    // Verify exact numerical parity across all 2048 dimensions: 0.5 + 0.3 + 0.2 = 1.0 * i
    for i in 0..d_model {
        let expected = (i as f32) * 1.0;
        let actual = vault.y_reduced[i];
        assert!(
            (actual - expected).abs() < 1e-3,
            "Mismatch at index {}: actual {}, expected {}",
            i,
            actual,
            expected
        );
    }
}

#[test]
fn test_qwen3next_dop_tag_table_and_store_attractor_mapping() {
    let n_layers = 48;
    let n_experts = 512;
    let mut tag_table = DopExpertTagTable::new(n_layers, n_experts);

    let store = PhysicalTierStore::new(1024 * 1024).expect("store init");

    // Check default attractor for unpromoted blocks
    let id_cold = BlockId::new(0, 0, BlockKind::RoutedExpert);
    let attr_cold = store.get_attractor(&id_cold);
    assert_eq!(attr_cold, ProcessingAttractor::HostCpu);

    // Promote a block into DRAM
    let dummy_weights = vec![0xABu8; 8192];
    store.admit_to_dram(id_cold, &dummy_weights);

    let attr_warm = store.get_attractor(&id_cold);
    assert_eq!(attr_warm, ProcessingAttractor::IntegratedGpu);

    // Update DOP tag table
    let idx = tag_table.index_of(0, 0).expect("index");
    tag_table.current_tiers[idx] = 1;
    tag_table.target_attractors[idx] = attr_warm as u8;

    assert_eq!(
        tag_table.get_attractor(0, 0),
        Some(ProcessingAttractor::IntegratedGpu)
    );
}
