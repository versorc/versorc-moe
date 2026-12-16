// ============================================================================
// VERSORC AUDIT 05: TRIAD COMPRESSION & BUS BANDWIDTH BUDGET
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use std::path::Path;
use versorc_moe::core::vrc::VrcMmapModel;

use crate::provenance::DataSource;

#[derive(Debug, Clone)]
pub struct BandwidthAuditReport {
    pub total_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub hot_neurons: usize,
    pub cold_neurons: usize,
    pub total_cold_payload_bytes_per_layer: usize,
    pub down_weights_bytes_per_layer: usize,
    pub down_weights_percentage_of_cold: f32,
    pub cold_bytes_with_e8_down_per_layer: usize,
    pub compression_vs_dense_current: f32,
    pub compression_vs_dense_with_e8: f32,
    pub active_bytes_transferred_per_token_mb: f32,
    pub active_bytes_transferred_with_e8_mb: f32,
    pub applicable: bool,
    pub data_source: DataSource,
    pub status_detail: String,
    pub passed_bandwidth_budget: bool,
}

pub fn run_bandwidth_audit<P: AsRef<Path>>(
    vrc_path: Option<P>,
) -> Result<BandwidthAuditReport, String> {
    // No fallback architecture: without a container there is nothing to measure.
    let path = vrc_path.ok_or(
        "audit_05 requires a .vrc container (--vrc <path>); the hardcoded Qwen2.5-0.5B fallback was removed",
    )?;
    let m = VrcMmapModel::open(path.as_ref())
        .map_err(|e| format!("Failed to open .vrc model: {:?}", e))?;

    let total_layers = m.total_layers();
    let d_model = m.header().d_model as usize;
    let d_ff = m.header().intermediate_size as usize;
    let entry0 = m.layer_entry(0).ok_or("No layer entry 0 in .vrc")?;
    let hot_count = entry0.hot_neurons_count as usize;
    let cold_count = d_ff.saturating_sub(hot_count);
    let cold_payload_bytes = entry0.cold_payload_bytes as usize;

    // A 100%-hot container has no cold payload. Every ratio below would divide by
    // zero and the old `<= 0.55` test would pass by vacuity.
    if cold_count == 0 || cold_payload_bytes == 0 {
        return Ok(BandwidthAuditReport {
            total_layers,
            d_model,
            d_ff,
            hot_neurons: hot_count,
            cold_neurons: 0,
            total_cold_payload_bytes_per_layer: 0,
            down_weights_bytes_per_layer: 0,
            down_weights_percentage_of_cold: 0.0,
            cold_bytes_with_e8_down_per_layer: 0,
            compression_vs_dense_current: 0.0,
            compression_vs_dense_with_e8: 0.0,
            active_bytes_transferred_per_token_mb: 0.0,
            active_bytes_transferred_with_e8_mb: 0.0,
            applicable: false,
            data_source: DataSource::NotApplicable,
            status_detail: format!(
                "container is 100% hot (hot={} cold={} cold_payload={} B); there is no cold bus budget to audit",
                hot_count, cold_count, cold_payload_bytes
            ),
            passed_bandwidth_budget: false,
        });
    }

    let down_mode = m
        .cold_payload_bytes(0)
        .filter(|raw| raw.len() >= std::mem::size_of::<versorc_moe::core::vrc::VrcColdPayloadHeader>())
        .map(|raw| unsafe {
            std::ptr::read_unaligned(raw.as_ptr() as *const versorc_moe::core::vrc::VrcColdPayloadHeader)
                .down_mode
        })
        .unwrap_or(0);

    // E8 8-D blocks pack 8 weights into 4 bytes = 4 bits per weight.
    let down_e8_bytes = (cold_count * d_model) / 2;
    let down_bytes = if down_mode == 1 {
        down_e8_bytes
    } else {
        cold_count * d_model * 4
    };
    let down_percentage = (down_bytes as f64 / cold_payload_bytes as f64 * 100.0) as f32;

    let cold_with_e8 = if down_mode == 1 {
        cold_payload_bytes
    } else {
        cold_payload_bytes
            .saturating_sub(cold_count * d_model * 4)
            .saturating_add(down_e8_bytes)
    };

    let dense_fp32_bytes = 3 * d_ff * d_model * 4;
    let comp_current = dense_fp32_bytes as f32 / cold_payload_bytes as f32;
    let comp_with_e8 = dense_fp32_bytes as f32 / cold_with_e8.max(1) as f32;

    // At a 20% active cold-cluster budget. This is a byte-model projection, not a
    // measured transfer; the measured DRAM bandwidth lives in audit 06.
    let active_ratio = 0.20f32;
    let hot_bytes = 3 * hot_count * d_model * 4;
    let active_bytes_curr =
        (hot_bytes as f32 + (cold_payload_bytes as f32 * active_ratio)) * total_layers as f32;
    let active_bytes_e8 =
        (hot_bytes as f32 + (cold_with_e8 as f32 * active_ratio)) * total_layers as f32;

    let active_mb_curr = active_bytes_curr / (1024.0 * 1024.0);
    let active_mb_e8 = active_bytes_e8 / (1024.0 * 1024.0);

    // Target: with E8, down weights should not exceed 55% of the cold payload.
    let passed = down_percentage <= 55.0;

    Ok(BandwidthAuditReport {
        total_layers,
        d_model,
        d_ff,
        hot_neurons: hot_count,
        cold_neurons: cold_count,
        total_cold_payload_bytes_per_layer: cold_payload_bytes,
        down_weights_bytes_per_layer: down_bytes,
        down_weights_percentage_of_cold: down_percentage,
        cold_bytes_with_e8_down_per_layer: cold_with_e8,
        compression_vs_dense_current: comp_current,
        compression_vs_dense_with_e8: comp_with_e8,
        active_bytes_transferred_per_token_mb: active_mb_curr,
        active_bytes_transferred_with_e8_mb: active_mb_e8,
        applicable: true,
        data_source: DataSource::Measured,
        status_detail: format!(
            "cold payload {:.2} MB/layer, down_mode={}, E8 down = {:.1}% of cold",
            cold_payload_bytes as f64 / (1024.0 * 1024.0),
            down_mode,
            down_percentage
        ),
        passed_bandwidth_budget: passed,
    })
}
