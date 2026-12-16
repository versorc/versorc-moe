// ============================================================================
// VERSORC AUDIT 03: HARDWARE COUNTERS, ZERO-ALLOC & CACHE LOCALITY
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
//
// The previous implementation reported `heap_allocations = 0` as a literal and
// took the L1d efficiencies from 4/64 and 1.0. Both are gone: the heap delta is
// now read from glibc `mallinfo2()` across real `forward_layer` calls, and the
// line-utilisation figures are labelled theoretical.
// ============================================================================

use std::path::Path;
use std::time::{Duration, Instant};

use versorc_moe::core::vrc::VrcMmapModel;
use versorc_moe::runtime::VrcRuntimeEngine;

use crate::provenance::DataSource;

#[derive(Debug, Clone)]
pub struct ZeroAllocAuditReport {
    pub total_layers: usize,
    pub d_model: usize,
    pub sub_tensors_audited: usize,
    pub sub_tensors_aligned_64b: usize,
    pub alignment_drift_detected: bool,
    /// Heap bytes still in use before/after N real `forward_layer` calls, divided
    /// by N. Positive means the call leaked or retained allocations.
    pub heap_bytes_delta_per_layer: i64,
    pub heap_calls_measured: usize,
    /// Theoretical floor for a 4-byte word fetched from a 64-byte line.
    pub theoretical_strided_line_utilization: f32,
    /// A unit-stride SAXPY touches every byte it fetches.
    pub theoretical_sequential_line_utilization: f32,
    pub measured_speedup_sequential_vs_strided: f32,
    pub data_source: DataSource,
    pub status_detail: String,
    pub passed_hardware_boundary: bool,
}

fn glibc_heap_in_use() -> Option<i64> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        let info = libc::mallinfo2();
        Some(info.uordblks as i64)
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        None
    }
}

pub fn run_zero_alloc_audit<P: AsRef<Path>>(
    vrc_path: Option<P>,
) -> Result<ZeroAllocAuditReport, String> {
    let path = vrc_path.ok_or(
        "audit_03 requires a .vrc container (--vrc <path>); the fabricated 280/280 fallback was removed",
    )?;
    let m = VrcMmapModel::open(path.as_ref())
        .map_err(|e| format!("Failed to open .vrc model: {:?}", e))?;

    let total_layers = m.total_layers();
    let d_model = m.header().d_model as usize;
    let d_ff = m.header().intermediate_size as usize;
    let entry0 = m.layer_entry(0).ok_or("No layer entry 0 in .vrc")?;
    let hot_count = entry0.hot_neurons_count as usize;

    let mut aligned = 0usize;
    let mut total = 0usize;
    for l in 0..total_layers {
        if let Some(entry) = m.layer_entry(l) {
            total += 4;
            if entry.hot_block_offset % 64 == 0 {
                aligned += 1;
            }
            if entry.w_ridge_offset % 64 == 0 {
                aligned += 1;
            }
            if entry.cluster_table_offset % 64 == 0 {
                aligned += 1;
            }
            if entry.cold_payload_offset % 64 == 0 {
                aligned += 1;
            }

            if let Some(cold_raw) = m.cold_payload_bytes(l) {
                if cold_raw.len() >= std::mem::size_of::<versorc_moe::core::vrc::VrcColdPayloadHeader>()
                {
                    let ch = unsafe {
                        std::ptr::read_unaligned(
                            cold_raw.as_ptr() as *const versorc_moe::core::vrc::VrcColdPayloadHeader
                        )
                    };
                    total += 6;
                    if ch.gate_bp0_offset % 64 == 0 {
                        aligned += 1;
                    }
                    if ch.gate_bp1_offset % 64 == 0 {
                        aligned += 1;
                    }
                    if ch.up_bp0_offset % 64 == 0 {
                        aligned += 1;
                    }
                    if ch.up_bp1_offset % 64 == 0 {
                        aligned += 1;
                    }
                    if ch.down_weights_offset % 64 == 0 {
                        aligned += 1;
                    }
                    if ch.scales_offset % 64 == 0 {
                        aligned += 1;
                    }
                }
            }
        }
    }
    let alignment_drift = aligned < total;

    // ---- Real heap measurement across forward_layer calls -------------------
    let (heap_delta, heap_calls, heap_detail) = {
        let mut engine = VrcRuntimeEngine::open(path.as_ref())
            .map_err(|e| format!("Failed to open runtime engine: {:?}", e))?;
        let layer = 0usize;
        let input = vec![0.01f32; d_model];
        let mut output = vec![0.0f32; d_model];

        for _ in 0..3 {
            engine
                .forward_layer(layer, &input, &mut output)
                .map_err(|e| format!("Warm-up forward_layer failed: {}", e))?;
        }

        match glibc_heap_in_use() {
            Some(before) => {
                const CALLS: usize = 50;
                for _ in 0..CALLS {
                    engine
                        .forward_layer(layer, &input, &mut output)
                        .map_err(|e| format!("forward_layer failed: {}", e))?;
                }
                let after = glibc_heap_in_use().unwrap_or(before);
                (
                    (after - before) / CALLS as i64,
                    CALLS,
                    format!(
                        "mallinfo2().uordblks delta across {} forward_layer calls",
                        CALLS
                    ),
                )
            }
            None => (
                0,
                0,
                "mallinfo2 unavailable on this platform; heap delta not measured".to_string(),
            ),
        }
    };

    // ---- Silicon microbenchmark: strided gather vs unit-stride SAXPY -------
    let n_hot = hot_count.min(d_ff).clamp(1, 2048);
    let down_w = vec![0.01f32; n_hot * d_model];
    let h = vec![0.5f32; n_hot];
    let mut out_strided = vec![0.0f32; d_model];
    let mut out_sequential = vec![0.0f32; d_model];

    let passes = 500;
    const TRIALS: usize = 3;

    let mut elapsed_strided = Duration::from_secs(u64::MAX);
    for _ in 0..TRIALS {
        let t0 = Instant::now();
        for _ in 0..passes {
            for j in 0..d_model {
                let mut down_acc = 0.0f32;
                for i in 0..n_hot {
                    down_acc += down_w[i * d_model + j] * h[i];
                }
                out_strided[j] += down_acc;
            }
        }
        elapsed_strided = elapsed_strided.min(t0.elapsed());
    }

    let mut elapsed_sequential = Duration::from_secs(u64::MAX);
    for _ in 0..TRIALS {
        let t1 = Instant::now();
        for _ in 0..passes {
            for i in 0..n_hot {
                let act = h[i];
                let down_col = &down_w[i * d_model..(i + 1) * d_model];
                for j in 0..d_model {
                    out_sequential[j] += down_col[j] * act;
                }
            }
        }
        elapsed_sequential = elapsed_sequential.min(t1.elapsed());
    }

    let speedup = elapsed_strided.as_secs_f64() / elapsed_sequential.as_secs_f64().max(1e-9);

    let eff_strided = 4.0 / 64.0;
    let eff_sequential = 1.0;

    // PASS requires measured alignment, a measured heap delta of 0 bytes/layer,
    // and the measured stride speedup.
    let passed = aligned == total && heap_calls > 0 && heap_delta <= 0 && speedup >= 1.20;

    Ok(ZeroAllocAuditReport {
        total_layers,
        d_model,
        sub_tensors_audited: total,
        sub_tensors_aligned_64b: aligned,
        alignment_drift_detected: alignment_drift,
        heap_bytes_delta_per_layer: heap_delta,
        heap_calls_measured: heap_calls,
        theoretical_strided_line_utilization: eff_strided,
        theoretical_sequential_line_utilization: eff_sequential,
        measured_speedup_sequential_vs_strided: speedup as f32,
        data_source: DataSource::Measured,
        status_detail: heap_detail,
        passed_hardware_boundary: passed,
    })
}
