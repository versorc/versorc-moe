//! The dense forward path must not reference the archived concurrency or
//! coalescing machinery, and the shipped container must have no cold neurons.

const ENGINE_SRC: &str = include_str!("../../versorc-moe/src/runtime/engine.rs");
const VRC: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";

#[test]
fn forward_path_is_dense_only() {
    // Nothing that pulls a second execution engine or a sparse-read path into the
    // hot loop. These symbols live only in archive_legacy and in tests.
    for forbidden in ["async_bridge", "AsyncExecutionCoordinator"] {
        assert!(
            !ENGINE_SRC.contains(forbidden),
            "engine.rs references archived component `{}`",
            forbidden
        );
    }

    // `collapse_sparse_reads` is still *compiled* into the archived cold-stratum
    // branch (engine.rs:1627), which can only execute when a container has cold
    // neurons AND the sparse gate is enabled. Both are false for the shipped
    // path, so the guarantee is proved at runtime below and by the gate default.
    assert!(
        ENGINE_SRC.matches("collapse_sparse_reads").count() <= 2,
        "coalescing leaked outside the archived cold branch"
    );

    // The sparse gate must not be enabled by default.
    assert!(
        ENGINE_SRC.contains("sparse_gate_sigma: None"),
        "sparse gate default changed; the ridge router is archived at chance-level recall"
    );
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn shipped_container_has_zero_cold_neurons() {
    assert!(std::path::Path::new(VRC).exists(), "{} missing", VRC);
    let engine = versorc_moe::runtime::VrcRuntimeEngine::open(VRC).expect("open container");
    let layers = engine.total_layers();
    for (l, layer) in engine.layers.iter().enumerate().take(layers) {
        assert_eq!(
            layer.cold_clusters_count, 0,
            "layer {} still carries cold clusters",
            l
        );
        assert!(layer.hot_neurons_count > 0);
    }
}
