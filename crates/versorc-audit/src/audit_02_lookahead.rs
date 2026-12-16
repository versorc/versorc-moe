// ============================================================================
// VERSORC AUDIT 02: LOOKAHEAD PREDICTOR ACCURACY
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
//
// The previous implementation fabricated the activation trajectory with
// sin/cos of the index, fabricated cluster weights from `(c*31 + j*13) % 2`,
// and hardcoded a 1.000 prefetch-byte coverage. All three are gone.
//
// What remains is the only question the container can answer offline: does the
// stored W_ridge rank cold clusters in the same order as the container's own
// 2-bit gate bitplanes, on probe vectors taken from W_ridge itself? That is a
// predictor/quantiser agreement test, not a token-trajectory test; the report
// says so in `status_detail`.
// ============================================================================

use std::collections::HashSet;
use std::path::Path;

use versorc_moe::core::vrc::VrcMmapModel;

use crate::provenance::DataSource;

#[derive(Debug, Clone)]
pub struct LookaheadAuditReport {
    pub total_layers: usize,
    pub cold_clusters_per_layer: usize,
    pub top_k_budget: usize,
    pub probes_evaluated: usize,
    pub mean_recall_at_k: f32,
    pub mean_precision_at_k: f32,
    pub cache_waste_ratio: f32,
    pub ridge_bitplane_score_correlation: f32,
    pub applicable: bool,
    pub data_source: DataSource,
    pub status_detail: String,
    pub passed_lookahead_boundary: bool,
}

pub fn run_lookahead_audit<P: AsRef<Path>>(
    vrc_path: Option<P>,
    num_tokens: usize,
) -> Result<LookaheadAuditReport, String> {
    let path = vrc_path.ok_or(
        "audit_02 requires a .vrc container (--vrc <path>); the synthetic trajectory was removed",
    )?;
    let m = VrcMmapModel::open(path.as_ref())
        .map_err(|e| format!("Failed to open .vrc model: {:?}", e))?;

    let total_layers = m.total_layers();
    let d_model = m.header().d_model as usize;
    let entry0 = m.layer_entry(0).ok_or("No layer entry 0 in .vrc")?;
    let cold_clusters = entry0.cold_clusters_count as usize;

    if cold_clusters == 0 {
        return Ok(LookaheadAuditReport {
            total_layers,
            cold_clusters_per_layer: 0,
            top_k_budget: 0,
            probes_evaluated: 0,
            mean_recall_at_k: 0.0,
            mean_precision_at_k: 0.0,
            cache_waste_ratio: 0.0,
            ridge_bitplane_score_correlation: 0.0,
            applicable: false,
            data_source: DataSource::NotApplicable,
            status_detail: format!(
                "container is 100% hot (n_cold = 0 on layer 0 of {}); the cold-cluster predictor has no domain",
                total_layers
            ),
            passed_lookahead_boundary: false,
        });
    }

    let k_budget = (((cold_clusters as f32) * 0.20).ceil() as usize).max(1);
    let words_per_row = d_model.div_ceil(64);
    let mut recall_sum = 0.0f64;
    let mut precision_sum = 0.0f64;
    let mut waste_sum = 0.0f64;
    let mut corr_sum = 0.0f64;
    let mut probes = 0usize;
    let mut layers_with_data = 0usize;

    let probe_budget = num_tokens.max(8).min(cold_clusters);

    for l in 0..total_layers {
        let Some(ridge_raw) = m.w_ridge_bytes(l) else {
            continue;
        };
        let Some(cold_raw) = m.cold_payload_bytes(l) else {
            continue;
        };
        if ridge_raw.len() < cold_clusters * d_model * std::mem::size_of::<f32>() {
            continue;
        }
        if cold_raw.len() < std::mem::size_of::<versorc_moe::core::vrc::VrcColdPayloadHeader>() {
            continue;
        }

        let header = unsafe {
            std::ptr::read_unaligned(
                cold_raw.as_ptr() as *const versorc_moe::core::vrc::VrcColdPayloadHeader
            )
        };
        if header.n_cold as usize != cold_clusters || header.words_per_row as usize != words_per_row
        {
            continue;
        }

        // Real weight bytes from the container.
        let ridge: &[f32] = unsafe {
            std::slice::from_raw_parts(ridge_raw.as_ptr() as *const f32, cold_clusters * d_model)
        };
        let bias_present = ridge_raw.len() >= cold_clusters * d_model * 4 + cold_clusters * 4;
        let bias: &[f32] = if bias_present {
            unsafe {
                std::slice::from_raw_parts(
                    ridge_raw.as_ptr().add(cold_clusters * d_model * 4) as *const f32,
                    cold_clusters,
                )
            }
        } else {
            &[]
        };

        let bp0_gate = unsafe {
            std::slice::from_raw_parts(
                cold_raw.as_ptr().add(header.gate_bp0_offset as usize),
                cold_clusters * words_per_row * 8,
            )
        };
        let bp1_gate = unsafe {
            std::slice::from_raw_parts(
                cold_raw.as_ptr().add(header.gate_bp1_offset as usize),
                cold_clusters * words_per_row * 8,
            )
        };

        layers_with_data += 1;

        for p in 0..probe_budget {
            // Model-derived probe: one W_ridge row, L2-normalised.
            let row = &ridge[p * d_model..(p + 1) * d_model];
            let norm = row
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>()
                .sqrt();
            if norm < 1e-12 {
                continue;
            }
            let probe: Vec<f32> = row.iter().map(|v| *v / norm as f32).collect();

            let mut ridge_scores = vec![(0usize, 0.0f32); cold_clusters];
            for c in 0..cold_clusters {
                let r = &ridge[c * d_model..(c + 1) * d_model];
                let mut dot = 0.0f64;
                for j in 0..d_model {
                    dot += r[j] as f64 * probe[j] as f64;
                }
                if bias_present {
                    dot += bias[c] as f64;
                }
                ridge_scores[c] = (c, dot as f32);
            }

            let mut exact_scores = vec![(0usize, 0.0f32); cold_clusters];
            for (c, slot) in exact_scores.iter_mut().enumerate() {
                let off = c * words_per_row * 8;
                let row0: &[u64] = unsafe {
                    std::slice::from_raw_parts(
                        bp0_gate.as_ptr().add(off) as *const u64,
                        words_per_row,
                    )
                };
                let row1: &[u64] = unsafe {
                    std::slice::from_raw_parts(
                        bp1_gate.as_ptr().add(off) as *const u64,
                        words_per_row,
                    )
                };
                let score =
                    crate::audit_01_fidelity::eval_nibble_lut_dot(&probe, row0, row1, d_model);
                *slot = (c, score);
            }

            let mean_a =
                ridge_scores.iter().map(|(_, v)| *v as f64).sum::<f64>() / cold_clusters as f64;
            let mean_b =
                exact_scores.iter().map(|(_, v)| *v as f64).sum::<f64>() / cold_clusters as f64;
            let mut cov = 0.0f64;
            let mut va = 0.0f64;
            let mut vb = 0.0f64;
            for i in 0..cold_clusters {
                let a = ridge_scores[i].1 as f64 - mean_a;
                let b = exact_scores[i].1 as f64 - mean_b;
                cov += a * b;
                va += a * a;
                vb += b * b;
            }
            corr_sum += cov / (va.sqrt() * vb.sqrt()).max(1e-30);

            ridge_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            exact_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let pred: HashSet<usize> = ridge_scores
                .iter()
                .take(k_budget)
                .map(|&(c, _)| c)
                .collect();
            let truth: HashSet<usize> = exact_scores
                .iter()
                .take(k_budget)
                .map(|&(c, _)| c)
                .collect();
            let hits = pred.intersection(&truth).count();
            recall_sum += hits as f64 / k_budget as f64;
            precision_sum += hits as f64 / pred.len().max(1) as f64;
            waste_sum += (pred.len() - hits) as f64 / pred.len().max(1) as f64;
            probes += 1;
        }
    }

    if probes == 0 {
        return Ok(LookaheadAuditReport {
            total_layers,
            cold_clusters_per_layer: cold_clusters,
            top_k_budget: k_budget,
            probes_evaluated: 0,
            mean_recall_at_k: 0.0,
            mean_precision_at_k: 0.0,
            cache_waste_ratio: 0.0,
            ridge_bitplane_score_correlation: 0.0,
            applicable: false,
            data_source: DataSource::NotApplicable,
            status_detail:
                "no layer carries a usable W_ridge + cold bitplane pair; predictor not evaluable"
                    .to_string(),
            passed_lookahead_boundary: false,
        });
    }

    let n = probes as f64;
    let mean_recall = (recall_sum / n) as f32;
    let mean_precision = (precision_sum / n) as f32;
    let mean_waste = (waste_sum / n) as f32;
    let mean_corr = (corr_sum / n) as f32;

    let passed = mean_recall >= 0.70 && mean_corr >= 0.75;

    Ok(LookaheadAuditReport {
        total_layers,
        cold_clusters_per_layer: cold_clusters,
        top_k_budget: k_budget,
        probes_evaluated: probes,
        mean_recall_at_k: mean_recall,
        mean_precision_at_k: mean_precision,
        cache_waste_ratio: mean_waste,
        ridge_bitplane_score_correlation: mean_corr,
        applicable: true,
        data_source: DataSource::Measured,
        status_detail: format!(
            "W_ridge vs 2-bit gate-bitplane rank agreement on {} probes across {} layers (not a token trajectory)",
            probes, layers_with_data
        ),
        passed_lookahead_boundary: passed,
    })
}
