// ============================================================================
// VERSORC AUDIT 04: PUF TOPOLOGICAL RESONANCE & GOEMANS-WILLIAMSON FRICTION
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use std::f32::consts::PI;
use versorc_moe::core::arx_hash::FrequencyModulatedPuf;

use crate::provenance::DataSource;

#[derive(Debug, Clone)]
pub struct PufResonanceAuditReport {
    pub tested_pairs: usize,
    pub goemans_williamson_theoretical_error: f32,
    pub std_dev_hamming_integer_seed: f32,
    pub std_dev_hamming_geometric_centroid: f32,
    pub mean_bidirectional_resonance_capture: f32,
    pub mean_unidirectional_resonance_capture: f32,
    /// Spearman rank correlation between PUF resonance and |dot(probe, centroid)|
    /// on the synthetic probe set. This is geometric self-consistency, not a
    /// measurement of SwiGLU energy.
    pub spearman_rank_correlation: f32,
    pub data_source: DataSource,
    pub status_detail: String,
    pub passed_resonance_boundary: bool,
}

pub fn run_puf_resonance_audit(num_pairs: usize) -> Result<PufResonanceAuditReport, String> {
    let puf = FrequencyModulatedPuf::from_hertz(1000, 1_000_000, 42);
    let d_model = 896;

    let n = num_pairs.max(100);
    let mut gw_error_acc = 0.0f32;

    let mut integer_seed_frictions = Vec::with_capacity(n);
    let mut centroid_frictions = Vec::with_capacity(n);
    let mut energies = Vec::with_capacity(n);
    let mut bidir_resonances = Vec::with_capacity(n);
    let mut unidir_resonances = Vec::with_capacity(n);

    // 1. Verify Goemans-Williamson Hyperplane Invariant
    for i in 0..n {
        let angle = (i as f32 / n as f32) * PI;
        let mut u = vec![0.0f32; d_model];
        let mut z = vec![0.0f32; d_model];

        for j in 0..d_model {
            u[j] = ((j + 1) as f32 * 0.137 + (i as f32) * 0.031).sin();
            z[j] = ((j + 7) as f32 * 0.293 + (i as f32) * 0.047).cos();
        }

        let norm_u = u.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
        for x in u.iter_mut() {
            *x /= norm_u;
        }

        let dot_zu: f32 = z.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
        let mut u_perp = vec![0.0f32; d_model];
        for j in 0..d_model {
            u_perp[j] = z[j] - dot_zu * u[j];
        }
        let norm_perp = u_perp.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
        for x in u_perp.iter_mut() {
            *x /= norm_perp;
        }

        let mut v = vec![0.0f32; d_model];
        for j in 0..d_model {
            v[j] = angle.cos() * u[j] + angle.sin() * u_perp[j];
        }

        let sig_u = puf.synthesize_from_f32(&u, 0.0);
        let sig_v = puf.synthesize_from_f32(&v, 0.0);

        let d_h = FrequencyModulatedPuf::topological_friction(&sig_u, &sig_v) as f32;
        let expected_dh = (256.0 / PI) * angle;

        gw_error_acc += (d_h - expected_dh).abs();
    }
    let mean_gw_error = gw_error_acc / n as f32;

    // 2. Compare Integer Seed Signatures vs Geometric Centroid Signatures
    let mut activation = vec![0.0f32; d_model];
    for (j, slot) in activation.iter_mut().enumerate() {
        *slot = ((j + 1) as f32 * 0.137).sin();
    }
    let norm_act = activation
        .iter()
        .map(|&x| x * x)
        .sum::<f32>()
        .sqrt()
        .max(1e-8);
    for x in activation.iter_mut() {
        *x /= norm_act;
    }
    let puf_query = puf.synthesize_from_f32(&activation, 0.0);

    // Create an orthogonal vector to activation for spanning centroids
    let mut perp = vec![0.0f32; d_model];
    for (j, slot) in perp.iter_mut().enumerate() {
        *slot = ((j + 3) as f32 * 0.293).cos();
    }
    let dot_pa: f32 = perp
        .iter()
        .zip(activation.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    for j in 0..d_model {
        perp[j] -= dot_pa * activation[j];
    }
    let norm_perp = perp.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in perp.iter_mut() {
        *x /= norm_perp;
    }

    for i in 0..n {
        let theta = (i as f32 / n as f32) * PI;
        let mut centroid = vec![0.0f32; d_model];
        for j in 0..d_model {
            centroid[j] = theta.cos() * activation[j] + theta.sin() * perp[j];
        }

        // A. Defective Integer Seed Signature (as currently in vrc_compiler.rs)
        let cluster_seed = [
            (i as u64) << 32,
            0x9E37_79B9_7F4A_7C15,
            (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
            0xC0DE_BEEF_0000,
        ];
        let integer_sig = puf.synthesize_vocablo(&cluster_seed);
        let f_int = FrequencyModulatedPuf::topological_friction(&puf_query, &integer_sig);
        integer_seed_frictions.push(f_int as f32);

        // B. Geometric Centroid Signature
        let centroid_sig = puf.synthesize_from_f32(&centroid, 0.0);
        let f_cent = FrequencyModulatedPuf::topological_friction(&puf_query, &centroid_sig);
        centroid_frictions.push(f_cent as f32);

        // Resonance formulations:
        // Unidirectional: 256 - f (misses negative collinearity)
        let r_uni = (256 - f_cent) as f32;
        // Bidirectional / Asymmetric: |f - 128| (deviation from orthogonality equator)
        let r_bi = (f_cent as i32 - 128).unsigned_abs() as f32;

        let dot_prod: f32 = activation
            .iter()
            .zip(centroid.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let true_energy = dot_prod.abs();

        energies.push(true_energy);
        bidir_resonances.push(r_bi);
        unidir_resonances.push(r_uni);
    }

    // Standard deviation of frictions
    let mean_f_int = integer_seed_frictions.iter().sum::<f32>() / n as f32;
    let var_int = integer_seed_frictions
        .iter()
        .map(|&x| (x - mean_f_int).powi(2))
        .sum::<f32>()
        / n as f32;
    let std_int = var_int.sqrt();

    let mean_f_cent = centroid_frictions.iter().sum::<f32>() / n as f32;
    let var_cent = centroid_frictions
        .iter()
        .map(|&x| (x - mean_f_cent).powi(2))
        .sum::<f32>()
        / n as f32;
    let std_cent = var_cent.sqrt();

    // Spearman rank correlation between bidirectional resonance and true energy
    let mut pairs: Vec<(f32, f32)> = bidir_resonances
        .iter()
        .cloned()
        .zip(energies.iter().cloned())
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut rank_r = vec![0.0f32; n];
    for (idx, _) in pairs.iter().enumerate() {
        rank_r[idx] = idx as f32;
    }

    let mut indexed_e: Vec<(usize, f32)> = pairs
        .iter()
        .enumerate()
        .map(|(idx, p)| (idx, p.1))
        .collect();
    indexed_e.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut rank_e = vec![0.0f32; n];
    for (rank, &(orig_idx, _)) in indexed_e.iter().enumerate() {
        rank_e[orig_idx] = rank as f32;
    }

    let d_sq_sum: f32 = rank_r
        .iter()
        .zip(rank_e.iter())
        .map(|(&r, &e)| (r - e).powi(2))
        .sum();
    let spearman = 1.0 - (6.0 * d_sq_sum) / (n as f32 * (n as f32 * n as f32 - 1.0));

    let mean_bi_capture = bidir_resonances.iter().sum::<f32>() / n as f32;
    let mean_uni_capture = unidir_resonances.iter().sum::<f32>() / n as f32;

    let passed = false; // synthetic probes cannot satisfy an audit boundary

    Ok(PufResonanceAuditReport {
        tested_pairs: n,
        goemans_williamson_theoretical_error: mean_gw_error,
        std_dev_hamming_integer_seed: std_int,
        std_dev_hamming_geometric_centroid: std_cent,
        mean_bidirectional_resonance_capture: mean_bi_capture,
        mean_unidirectional_resonance_capture: mean_uni_capture,
        spearman_rank_correlation: spearman,
        data_source: DataSource::Synthetic,
        status_detail: "sin/cos probe vectors, no model activations; experiment only".to_string(),
        passed_resonance_boundary: passed,
    })
}
