//! # Archived research subsystem registry
//!
//! The 100 % INT4 (4.02 bpw) dense path superseded the mixed hot/cold design on
//! 2026-10-27, after the sub-stage autopsy measured the 2-bit cold bitplane
//! decoder at 53.7 % of layer time and the whole cold stratum at 96 %.
//!
//! Nothing here deletes code. This module is the single authoritative index of
//! what was retired, where it still lives, how to re-enable it, and the measured
//! verdict that justified retiring it. Anything listed as `Active` is still
//! reachable from a shipped code path; `Gated` means it only compiles when its
//! cargo feature is enabled; `Legacy` means the tests are `#[ignore]`d.
//!
//! ## Why keep it
//!
//! Three of these subsystems are referenced by published claims (E8 lattice,
//! dual-rotor routing, silicon PUF). Keeping the implementation and its measured
//! numbers in-tree is what allows a reader to check the claim instead of trusting
//! the prose. Do not delete; re-derive.

/// Archived theta-gap read coalescer (see the registry entry below).
pub mod access_collapse;

/// Archived DualRotor 1-bit/2-bit Clifford plane prototype (superseded by Clifford3 DyadicWalshVersor + 3-bit codebook).
pub mod clifford;

/// Archived Hull-Dobell NCO/PUF deterministic phase router (zero inference callers).
pub mod nco_router;

/// One retired subsystem: name, status, location, re-enable path, measured verdict.
pub struct Retired {
    /// Human name of the subsystem.
    pub name: &'static str,
    /// `Active`, `Gated` or `Legacy`.
    pub status: &'static str,
    /// `file:line` of the surviving implementation, or the module that owns it.
    pub location: &'static str,
    /// How to bring it back into a build.
    pub reenable: &'static str,
    /// The measurement that retired it. Numbers are from `docs`/reports in-repo.
    pub verdict: &'static str,
}

/// The authoritative list. Keep in sync when retiring anything else.
pub const RETIRED: &[Retired] = &[
    Retired {
        name: "2-bit cold bitplane decoder",
        status: "Active (unused by the default container)",
        location: "src/quant.rs (unpack_2bit_row, u2_dot_blocks*), src/engine.rs cold block",
        reenable: "compile with --hot-ratio < 1.0; the runtime path is unchanged",
        verdict: "53.7 % of a 14.29 ms layer for gate/up decode; 4.16x slower than INT4 end-to-end",
    },
    Retired {
        name: "Ridge / ARX dynamic sparsity gate",
        status: "Gated (feature `experimental_sparsity`)",
        location: "src/engine.rs set_sparse_gate + threshold block",
        reenable: "cargo build -p versorc-runtime --features experimental_sparsity",
        verdict: "Recall@20 % = 0.264 vs 0.20 chance; cosine 0.866->0.749 at 2.2-4.6x speedup",
    },
    Retired {
        name: "Clifford DualRotor (1-bit XOR+POPCNT value path)",
        status: "Legacy",
        location: "crates/versorc-core/src/archive_legacy/clifford.rs, audit crucible kernels::dual_rotor",
        reenable: "call directly from a research binary or versorc-audit; no runtime path",
        verdict: "Value cosine 0.7936, amplitude 0.6105; superseded by Clifford3 DyadicWalshVersor + 3-bit Lloyd-Max",
    },
    Retired {
        name: "E8 sign codebook (self-styled 'E8 lattice')",
        status: "Legacy",
        location: "src/math/e8_lattice_decoder.rs (E8LatticeCodebook::new)",
        reenable: "audit Stage 3 still asserts the codebook contents",
        verdict: "128 even-parity +/-1 centroids: a 7-bit hypercube sign code, not E8 roots",
    },
    Retired {
        name: "AsyncExecutionCoordinator (lock-free CPU/GPU split)",
        status: "Gated (feature `experimental_bridge`)",
        location: "crates/versorc-bridge-ffi/src/async_bridge.rs",
        reenable: "cargo build -p versorc-bridge-ffi --features experimental_bridge",
        verdict: "never on the inference path: engine fences per layer; only audit tests reference it",
    },
    Retired {
        name: "Access-collapse coalescing (theta-gap bursts)",
        status: "Gated (feature `experimental_collapse` + archived core module)",
        location: "crates/versorc-core/src/archive_legacy/access_collapse.rs",
        reenable: "cargo build -p versorc-runtime --features experimental_collapse",
        verdict: "no caller in the dense path; the 100 % INT4 container issues no sparse reads",
    },
    Retired {
        name: "W_ridge hot/cold tiering solver",
        status: "Active for legacy containers only",
        location: "versorc-compiler tiering_solver.rs",
        reenable: "compile with --hot-ratio < 1.0",
        verdict: "superseded: full-FFN INT4 removes the need to rank neurons at all",
    },
    Retired {
        name: "PufNcoRouter (Hull-Dobell phase accumulator)",
        status: "Legacy",
        location: "crates/versorc-core/src/archive_legacy/nco_router.rs",
        reenable: "use versorc_core::archive_legacy::nco_router::PufNcoRouter",
        verdict: "no inference callers; superseded by VrcClusterRouter and Dense INT4 / Clifford3 routing",
    },
    Retired {
        name: "versorc-sys experimental prototypes & duplicate kernels",
        status: "Legacy",
        location: "archive_legacy/versorc-sys/{src,bin}",
        reenable: "moved outside crates/versorc-sys/src so `--all-features` builds cleanly without stubs",
        verdict: "18 experimental modules and 25 non-production binaries had zero workspace callers; 7 duplicate modules removed",
    },
];

/// Renders the registry as a table for reports and CLI output.
pub fn render_registry() -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<46} {:<44} {}\n",
        "subsystem", "status", "re-enable"
    ));
    out.push_str(&"-".repeat(150));
    out.push('\n');
    for r in RETIRED {
        out.push_str(&format!("{:<46} {:<44} {}\n", r.name, r.status, r.reenable));
        out.push_str(&format!("    where : {}\n", r.location));
        out.push_str(&format!("    verdict: {}\n", r.verdict));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_entries_are_complete() {
        assert!(RETIRED.len() >= 5);
        for r in RETIRED {
            assert!(!r.name.is_empty() && !r.location.is_empty() && !r.verdict.is_empty());
            assert!(["Active", "Gated", "Legacy"]
                .iter()
                .any(|p| r.status.starts_with(p)));
        }
    }

    #[test]
    fn archived_modules_are_catalogued() {
        // Every subsystem moved out of the runtime must have a registry row, and
        // the code must still be compiled and callable from its new home.
        assert!(RETIRED.iter().any(|r| r.name.contains("Access-collapse")));
        assert!(RETIRED
            .iter()
            .any(|r| r.name.contains("AsyncExecutionCoordinator")));

        let mut bursts = [access_collapse::MemoryBurstRange::default(); 8];
        let n = access_collapse::collapse_sparse_reads(&[1, 2, 3, 10, 11], 2, 16, &mut bursts);
        assert!((1..=5).contains(&n), "coalescer returned {} bursts", n);
        assert!(bursts[..n].iter().any(|b| b.block_count >= 2));
    }

    #[test]
    fn registry_renders_every_entry() {
        let text = render_registry();
        for r in RETIRED {
            assert!(
                text.contains(r.name),
                "missing {} in rendered registry",
                r.name
            );
        }
    }
}
