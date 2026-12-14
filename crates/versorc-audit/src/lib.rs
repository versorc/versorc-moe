// ============================================================================
// VERSORC AUDIT SUITE: COMPREHENSIVE EMPIRICAL DIAGNOSTIC BATTERY
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

pub mod audit_01_fidelity;
pub mod audit_02_lookahead;
pub mod audit_03_zero_alloc;
pub mod audit_04_puf_resonance;
pub mod audit_05_bandwidth;
pub mod audit_06_symbiosis;
pub mod audit_07_architecture_coherence;
pub mod audit_08_harness_conformance;
pub mod audit_09_throughput_frontier;
#[cfg(feature = "moe")]
pub mod audit_10_qwen3next_moe;
#[cfg(feature = "moe")]
pub mod audit_11_tri_attractor_dop;
pub mod audit_12_libdis_p2p;
#[cfg(feature = "moe")]
pub mod audit_13_moe_dynamics;
pub mod audit_14_vulkan_dense_primitives;
pub mod audit_15_vulkan_flash_attention;
pub mod audit_16_vulkan_dense_layer;
pub mod audit_17_multistrata_moe_orchestration;
pub mod audit_18_endpoint_monitor;
pub mod audit_19_post_inference_telemetry;
#[cfg(feature = "moe")]
pub mod audit_20_competitive_viability;
pub mod audit_22_tool_grammar_execution;
pub mod audit_23_agent_tool_pathologies;
pub mod audit_24_real_world_eval;
#[cfg(feature = "moe")]
pub mod audit_25_silicon_roofline;
pub mod audit_26_module_matrix;
pub mod crucible;
pub mod diagnostic;
pub mod provenance;

use std::path::Path;

#[derive(Debug, Clone)]
pub struct FullAuditSuiteReport {
    pub fidelity: audit_01_fidelity::FidelityAuditReport,
    pub lookahead: audit_02_lookahead::LookaheadAuditReport,
    pub zero_alloc: audit_03_zero_alloc::ZeroAllocAuditReport,
    pub puf_resonance: audit_04_puf_resonance::PufResonanceAuditReport,
    pub bandwidth: audit_05_bandwidth::BandwidthAuditReport,
    pub symbiosis: audit_06_symbiosis::SymbiosisAuditReport,
    pub coherence: audit_07_architecture_coherence::ArchitectureCoherenceReport,
    pub harness: audit_08_harness_conformance::HarnessConformanceReport,
    pub all_passed: bool,
}

pub fn run_full_audit_suite<P: AsRef<Path>, Q: AsRef<Path>>(
    gguf_path: Option<P>,
    vrc_path: Option<Q>,
) -> Result<FullAuditSuiteReport, String> {
    let fidelity = audit_01_fidelity::run_fidelity_audit(gguf_path.as_ref(), 4, 100)?;
    let lookahead = audit_02_lookahead::run_lookahead_audit(vrc_path.as_ref(), 50)?;
    let zero_alloc = audit_03_zero_alloc::run_zero_alloc_audit(vrc_path.as_ref())?;
    let puf_resonance = audit_04_puf_resonance::run_puf_resonance_audit(200)?;
    let bandwidth = audit_05_bandwidth::run_bandwidth_audit(vrc_path.as_ref())?;
    let symbiosis = audit_06_symbiosis::run_symbiosis_audit(200_000)?;
    let coherence = audit_07_architecture_coherence::run_architecture_coherence_audit(
        vrc_path.as_ref(),
        gguf_path.as_ref(),
    )?;
    let harness = audit_08_harness_conformance::run_harness_conformance_audit(
        vrc_path.as_ref(),
        gguf_path.as_ref(),
    )?;

    // A suite cannot be "all passed" if any report was synthetic or inapplicable.
    let all_measured = [
        fidelity.data_source,
        lookahead.data_source,
        zero_alloc.data_source,
        puf_resonance.data_source,
        bandwidth.data_source,
        symbiosis.data_source,
    ]
    .iter()
    .all(|s| s.is_pass_eligible());

    let all_passed = all_measured
        && fidelity.passed_drift_boundary
        && lookahead.passed_lookahead_boundary
        && zero_alloc.passed_hardware_boundary
        && puf_resonance.passed_resonance_boundary
        && bandwidth.passed_bandwidth_budget
        && symbiosis.passed_symbiosis_boundary
        && coherence.passed_coherence_boundary
        && harness.status;

    Ok(FullAuditSuiteReport {
        fidelity,
        lookahead,
        zero_alloc,
        puf_resonance,
        bandwidth,
        symbiosis,
        coherence,
        harness,
        all_passed,
    })
}

/// Mutual exclusion guard for hardware GPU tests.
///
/// Ensures tests requiring dedicated VRAM (e.g., allocating 1GB+ Vulkan buffers)
/// run sequentially both across threads (via std::sync::Mutex) and across processes
/// (via libc::flock) rather than exhausting physical GPU memory during parallel test runs.
static GPU_TEST_THREAD_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub struct GpuTestGuard {
    _mutex_guard: std::sync::MutexGuard<'static, ()>,
    _file: std::fs::File,
}

impl GpuTestGuard {
    pub fn acquire() -> Self {
        let mutex_guard = GPU_TEST_THREAD_MUTEX
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let lock_path = std::env::temp_dir().join("versorc_gpu_test.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap_or_else(|e| {
                panic!("Failed to open GPU test lockfile at {:?}: {}", lock_path, e)
            });

        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        let ret = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if ret != 0 {
            panic!(
                "Failed to acquire exclusive lock on GPU test lockfile: {}",
                std::io::Error::last_os_error()
            );
        }

        Self {
            _mutex_guard: mutex_guard,
            _file: file,
        }
    }
}

impl Drop for GpuTestGuard {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        let fd = self._file.as_raw_fd();
        unsafe {
            libc::flock(fd, libc::LOCK_UN);
        }
    }
}
