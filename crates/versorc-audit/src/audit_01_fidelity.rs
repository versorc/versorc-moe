// ============================================================================
// VERSORC AUDIT 01: CLIFFORD GEOMETRIC FIDELITY & COMPOUNDING DRIFT
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use std::path::Path;
use versorc_moe::core::archive_legacy::clifford::{
    binarize_input, CliffordBinarizedMatrix, CliffordQuantStrategy,
};
use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};
use versorc_moe::core::math::ip_rht::IpRht;

use crate::provenance::DataSource;

#[derive(Debug, Clone)]
pub struct FidelityAuditReport {
    pub d_model: usize,
    pub d_ff: usize,
    pub evaluated_layers: usize,
    pub mean_cosine_naive_sign: f32,
    pub mean_cosine_nibble_lut: f32,
    pub mean_angular_drift_deg: f32,
    pub multi_layer_trajectory_cosine_naive: f32,
    pub multi_layer_trajectory_cosine_protected: f32,
    pub kurtosis_raw: f32,
    pub kurtosis_ip_rht: f32,
    /// L2 norm ratio of the nibble path BEFORE the restitution gain. Reporting the
    /// post-gamma value would be a tautology: gamma_l is chosen so the ratio is 1.
    pub scale_retention_ratio_raw: f32,
    pub data_source: DataSource,
    pub status_detail: String,
    pub passed_drift_boundary: bool,
}

fn calculate_kurtosis(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let n = slice.len() as f32;
    let mean = slice.iter().sum::<f32>() / n;
    let var = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n;
    if var < 1e-12 {
        return 0.0;
    }
    let fourth_moment = slice.iter().map(|&x| (x - mean).powi(4)).sum::<f32>() / n;
    fourth_moment / (var * var)
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn norm_f32(a: &[f32]) -> f32 {
    dot_f32(a, a).sqrt().max(1e-12)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let num = dot_f32(a, b);
    let den = norm_f32(a) * norm_f32(b);
    (num / den).clamp(-1.0, 1.0)
}

use versorc_moe::core::math::silu;

/// Dense reference SwiGLU forward pass for a single token
pub fn forward_dense_swiglu(
    input: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    d_model: usize,
    d_ff: usize,
    output: &mut [f32],
) {
    let mut h = vec![0.0f32; d_ff];
    for i in 0..d_ff {
        let gate_acc = dot_f32(input, &w_gate[i * d_model..(i + 1) * d_model]);
        let up_acc = dot_f32(input, &w_up[i * d_model..(i + 1) * d_model]);
        h[i] = silu(gate_acc) * up_acc;
    }

    output.fill(0.0);
    // SAXPY sequential stride
    for i in 0..d_ff {
        let act = h[i];
        let down_slice = &w_down[i * d_model..(i + 1) * d_model];
        for j in 0..d_model {
            output[j] += down_slice[j] * act;
        }
    }
}

/// Evaluates 16-entry Nibble LUT emulation (preserving continuous input amplitudes via logic multiplexing)
pub fn eval_nibble_lut_dot(input: &[f32], bp0: &[u64], bp1: &[u64], d_model: usize) -> f32 {
    let mut acc = 0.0f32;
    let n_nibbles = d_model.div_ceil(4);

    for nib in 0..n_nibbles {
        let bit_start = nib * 4;
        let mut sum = 0.0f32;
        for b in 0..4 {
            let dim = bit_start + b;
            if dim < d_model {
                let word_idx = dim / 64;
                let bit_idx = dim % 64;
                let b0 = (bp0[word_idx] >> bit_idx) & 1;
                let b1 = (bp1[word_idx] >> bit_idx) & 1;
                let s0 = if b0 == 1 { 1.0f32 } else { -1.0f32 };
                let s1 = if b1 == 1 { 0.5f32 } else { -0.5f32 };
                sum += input[dim] * (s0 + s1);
            }
        }
        acc += sum;
    }
    acc
}

pub fn run_fidelity_audit<P: AsRef<Path>>(
    model_path: Option<P>,
    num_layers: usize,
    _tokens: usize,
) -> Result<FidelityAuditReport, String> {
    let (d_model, d_ff, layers_data, seed_state) = if let Some(p) = model_path {
        let path_str = p.as_ref().to_string_lossy().to_string();
        let gguf = GgufMmapTensorReader::open(&path_str)
            .map_err(|e| format!("Failed to open GGUF model: {}", e))?;
        let (n_layers, dm, df) = gguf.infer_model_architecture();
        let count = num_layers.min(n_layers).max(1);

        let load_matrix = |name: &str, rows: usize, cols: usize| -> Option<Vec<f32>> {
            let info = gguf.tensors.get(name)?;
            let bytes = gguf.get_tensor_data(name)?;
            let mut mat = vec![0.0f32; rows * cols];
            let bytes_per_row = bytes.len() / rows;
            for r in 0..rows {
                let start = r * bytes_per_row;
                let end = start + bytes_per_row;
                let mut row = vec![0.0f32; cols];
                if dequantize_tensor_chunk_into(
                    info.tensor_type,
                    &bytes[start..end],
                    cols,
                    &mut row,
                )
                .is_err()
                {
                    return None;
                }
                mat[r * cols..(r + 1) * cols].copy_from_slice(&row);
            }
            Some(mat)
        };

        let mut extracted = Vec::new();
        for l in 0..count {
            let gate_name = format!("blk.{}.ffn_gate.weight", l);
            let up_name = format!("blk.{}.ffn_up.weight", l);
            let down_name = format!("blk.{}.ffn_down.weight", l);

            let gate = load_matrix(&gate_name, df, dm).ok_or(format!("Missing {}", gate_name))?;
            let up = load_matrix(&up_name, df, dm).ok_or(format!("Missing {}", up_name))?;
            let down_raw =
                load_matrix(&down_name, dm, df).ok_or(format!("Missing {}", down_name))?;
            let mut down = vec![0.0f32; df * dm];
            for j in 0..dm {
                for i in 0..df {
                    down[i * dm + j] = down_raw[j * df + i];
                }
            }

            extracted.push((gate, up, down));
        }

        // Real activation seed: embedding row 0, dequantized from the same GGUF.
        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or("Missing token_embd.weight in GGUF")?;
        let emb_raw = gguf
            .get_tensor_data("token_embd.weight")
            .ok_or("Unreadable token_embd.weight")?;
        let vocab = emb_info.dims[1] as usize;
        let bytes_per_emb_row = emb_raw.len() / vocab.max(1);
        let mut seed = vec![0.0f32; dm];
        dequantize_tensor_chunk_into(
            emb_info.tensor_type,
            &emb_raw[..bytes_per_emb_row],
            dm,
            &mut seed,
        )
        .map_err(|e| format!("Failed to dequantize token_embd row 0: {}", e))?;

        (dm, df, extracted, seed)
    } else {
        return Err(
            "audit_01 requires a GGUF model (--gguf <path>); the synthetic SwiGLU fallback was removed"
                .to_string(),
        );
    };

    let evaluated_layers = layers_data.len();
    let words_per_row = d_model.div_ceil(64);
    let mut total_cos_naive = 0.0f32;
    let mut total_cos_nibble = 0.0f32;
    let mut total_scale_retention = 0.0f32;
    let mut raw_kurt_acc = 0.0f32;
    let mut ip_rht_kurt_acc = 0.0f32;

    let mut state_dense = vec![0.0f32; d_model];
    let mut state_naive = vec![0.0f32; d_model];
    let mut state_protected = vec![0.0f32; d_model];

    // Seed from a real embedding row rather than an invented sine.
    for j in 0..d_model {
        let v = seed_state.get(j).copied().unwrap_or(0.0);
        state_dense[j] = v;
        state_naive[j] = v;
        state_protected[j] = v;
    }

    for (l, (gate, up, down)) in layers_data.iter().enumerate() {
        // Measure kurtosis on raw weights vs IP-RHT rotated weights
        let k_raw = calculate_kurtosis(gate);
        raw_kurt_acc += k_raw;

        let mut gate_rotated = gate.clone();
        let ip_rht = IpRht::new(d_model, (l as u64) + 1);
        let mut temp_row = vec![0.0f32; d_model];
        for row in 0..d_ff {
            let slice = &gate[row * d_model..(row + 1) * d_model];
            ip_rht.forward(slice, &mut temp_row);
            gate_rotated[row * d_model..(row + 1) * d_model].copy_from_slice(&temp_row);
        }
        let k_rot = calculate_kurtosis(&gate_rotated);
        ip_rht_kurt_acc += k_rot;

        // Binarize gate and up
        let binarized_gate = CliffordBinarizedMatrix::binarize(
            gate,
            d_ff,
            d_model,
            CliffordQuantStrategy::DualRotor2Bit,
        );
        let binarized_up = CliffordBinarizedMatrix::binarize(
            up,
            d_ff,
            d_model,
            CliffordQuantStrategy::DualRotor2Bit,
        );

        let mut y_dense = vec![0.0f32; d_model];
        forward_dense_swiglu(&state_dense, gate, up, down, d_model, d_ff, &mut y_dense);

        // Path A: Naive Sign Binarization on input
        let (input_bits, _beta) = binarize_input(&state_naive);
        let mut h_naive = vec![0.0f32; d_ff];
        for (i, h_slot) in h_naive.iter_mut().enumerate() {
            let row_g0 = &binarized_gate.bitplane_0[i * words_per_row..(i + 1) * words_per_row];
            let row_g1 = &binarized_gate.bitplane_1[i * words_per_row..(i + 1) * words_per_row];
            let mut mg0 = 0u32;
            let mut mg1 = 0u32;
            for w in 0..words_per_row {
                mg0 += (input_bits[w] ^ row_g0[w]).count_ones();
                mg1 += (input_bits[w] ^ row_g1[w]).count_ones();
            }
            let dot_g0 = (d_model as i32) - (2 * mg0 as i32);
            let dot_g1 = (d_model as i32) - (2 * mg1 as i32);
            let gate_approx =
                ((dot_g0 as f32) + 0.5 * (dot_g1 as f32)) * binarized_gate.row_scales[i];

            let row_u0 = &binarized_up.bitplane_0[i * words_per_row..(i + 1) * words_per_row];
            let row_u1 = &binarized_up.bitplane_1[i * words_per_row..(i + 1) * words_per_row];
            let mut mu0 = 0u32;
            let mut mu1 = 0u32;
            for w in 0..words_per_row {
                mu0 += (input_bits[w] ^ row_u0[w]).count_ones();
                mu1 += (input_bits[w] ^ row_u1[w]).count_ones();
            }
            let dot_u0 = (d_model as i32) - (2 * mu0 as i32);
            let dot_u1 = (d_model as i32) - (2 * mu1 as i32);
            let up_approx = ((dot_u0 as f32) + 0.5 * (dot_u1 as f32)) * binarized_up.row_scales[i];

            *h_slot = silu(gate_approx) * up_approx;
        }

        let mut y_naive = vec![0.0f32; d_model];
        for i in 0..d_ff {
            let act = h_naive[i];
            let down_slice = &down[i * d_model..(i + 1) * d_model];
            for j in 0..d_model {
                y_naive[j] += down_slice[j] * act;
            }
        }

        // Path B: Continuous-Input 16-Entry Nibble LUT
        let mut h_nibble = vec![0.0f32; d_ff];
        for (i, h_slot) in h_nibble.iter_mut().enumerate() {
            let row_g0 = &binarized_gate.bitplane_0[i * words_per_row..(i + 1) * words_per_row];
            let row_g1 = &binarized_gate.bitplane_1[i * words_per_row..(i + 1) * words_per_row];
            let gate_nibble = eval_nibble_lut_dot(&state_protected, row_g0, row_g1, d_model)
                * binarized_gate.row_scales[i];

            let row_u0 = &binarized_up.bitplane_0[i * words_per_row..(i + 1) * words_per_row];
            let row_u1 = &binarized_up.bitplane_1[i * words_per_row..(i + 1) * words_per_row];
            let up_nibble = eval_nibble_lut_dot(&state_protected, row_u0, row_u1, d_model)
                * binarized_up.row_scales[i];

            *h_slot = silu(gate_nibble) * up_nibble;
        }

        let mut y_nibble = vec![0.0f32; d_model];
        for i in 0..d_ff {
            let act = h_nibble[i];
            let down_slice = &down[i * d_model..(i + 1) * d_model];
            for j in 0..d_model {
                y_nibble[j] += down_slice[j] * act;
            }
        }

        // Apply calibrated layer scale restitution gamma_l = ||y_dense||_2 / ||y_nibble||_2
        let raw_nibble_norm = norm_f32(&y_nibble);
        let dense_norm = norm_f32(&y_dense);
        // Measured BEFORE restitution; the post-gamma ratio is 1.0 by construction.
        let raw_scale_ret = raw_nibble_norm / dense_norm.max(1e-12);
        let gamma_l = (dense_norm / raw_nibble_norm.max(1e-12)).clamp(0.25, 4.0);
        for val in &mut y_nibble {
            *val *= gamma_l;
        }

        let cos_n = cosine_similarity(&y_dense, &y_naive);
        let cos_lut = cosine_similarity(&y_dense, &y_nibble);

        total_cos_naive += cos_n;
        total_cos_nibble += cos_lut;
        total_scale_retention += raw_scale_ret;

        // Propagate residual trajectory
        for j in 0..d_model {
            state_dense[j] += y_dense[j];
            state_naive[j] += y_naive[j];
            state_protected[j] += y_nibble[j];
        }
    }

    let n = evaluated_layers as f32;
    let mean_cos_naive = total_cos_naive / n;
    let mean_cos_nibble = total_cos_nibble / n;
    let mean_scale = total_scale_retention / n;
    let avg_kurt_raw = raw_kurt_acc / n;
    let avg_kurt_rot = ip_rht_kurt_acc / n;

    let traj_cos_naive = cosine_similarity(&state_dense, &state_naive);
    let traj_cos_protected = cosine_similarity(&state_dense, &state_protected);
    let angular_drift_deg =
        traj_cos_protected.clamp(-1.0, 1.0).acos() * (180.0 / std::f32::consts::PI);

    let min_cos_threshold = if evaluated_layers > 4 { 0.75 } else { 0.85 };
    let passed = mean_cos_nibble >= min_cos_threshold && traj_cos_protected >= 0.80;

    Ok(FidelityAuditReport {
        d_model,
        d_ff,
        evaluated_layers,
        mean_cosine_naive_sign: mean_cos_naive,
        mean_cosine_nibble_lut: mean_cos_nibble,
        mean_angular_drift_deg: angular_drift_deg,
        multi_layer_trajectory_cosine_naive: traj_cos_naive,
        multi_layer_trajectory_cosine_protected: traj_cos_protected,
        kurtosis_raw: avg_kurt_raw,
        kurtosis_ip_rht: avg_kurt_rot,
        scale_retention_ratio_raw: mean_scale,
        data_source: DataSource::Measured,
        status_detail: format!(
            "{} FFN layers read from the GGUF; input seeded from token_embd row 0",
            evaluated_layers
        ),
        passed_drift_boundary: passed,
    })
}
