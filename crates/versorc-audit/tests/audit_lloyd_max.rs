//! Analytical (Gaussian) vs least-squares INT4 scale, measured on real rows.
use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};
use versorc_moe::core::quant::{analytical_int4_scale, quantize_int4_rows};

const GGUF: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        d += a[i] as f64 * b[i] as f64;
        na += (a[i] as f64).powi(2);
        nb += (b[i] as f64).powi(2);
    }
    d / (na.sqrt().max(1e-30) * nb.sqrt().max(1e-30))
}

/// Encodes with a caller-supplied scale and returns the reconstruction.
fn encode_with_scale(row: &[f32], scale: f32) -> Vec<f32> {
    let inv = 1.0 / scale;
    row.iter()
        .map(|v| (v * inv).round().clamp(-8.0, 7.0) * scale)
        .collect()
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
fn analytical_scale_is_measured_against_least_squares() {
    assert!(std::path::Path::new(GGUF).exists(), "{} missing", GGUF);
    let reader = GgufMmapTensorReader::open(GGUF).expect("open gguf");
    let arch = reader.get_architecture().unwrap_or_else(|| "qwen2".into());
    let d_model = reader
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .unwrap() as usize;
    let d_ff = reader
        .get_u32_meta(&format!("{}.feed_forward_length", arch))
        .unwrap() as usize;
    let info = reader
        .tensors
        .get("blk.0.ffn_gate.weight")
        .expect("gate tensor");
    let raw = reader
        .get_tensor_data("blk.0.ffn_gate.weight")
        .expect("gate data");
    let bpr = raw.len() / d_ff;

    let rows = 32usize;
    let mut gate = vec![0.0f32; rows * d_model];
    for r in 0..rows {
        dequantize_tensor_chunk_into(
            info.tensor_type,
            &raw[r * bpr..(r + 1) * bpr],
            d_model,
            &mut gate[r * d_model..(r + 1) * d_model],
        )
        .expect("dequant row");
    }

    // Production path: max-abs init + 3 least-squares refits.
    let (_packed, ls_scales) = quantize_int4_rows(&gate, rows, d_model);

    let (mut cos_ls, mut cos_an) = (0.0f64, 0.0f64);
    let mut max_rel_err = 0.0f64;
    for r in 0..rows {
        let row = &gate[r * d_model..(r + 1) * d_model];
        let ls = encode_with_scale(row, ls_scales[r]);
        let an_scale = analytical_int4_scale(row);
        let an = encode_with_scale(row, an_scale);
        cos_ls += cosine(row, &ls);
        cos_an += cosine(row, &an);
        let rel = ((an_scale - ls_scales[r]).abs() / ls_scales[r].max(1e-12)) as f64;
        max_rel_err = max_rel_err.max(rel);
    }
    let (cos_ls, cos_an) = (cos_ls / rows as f64, cos_an / rows as f64);

    println!(
        "rows={} | LS cosine={:.6} | analytical cosine={:.6} | delta={:+.6} | max |scale| delta={:.2}%",
        rows, cos_ls, cos_an, cos_an - cos_ls, max_rel_err * 100.0
    );

    // The LS refit must clear the quality floor the container was accepted at.
    assert!(cos_ls >= 0.98, "LS scale degraded: {:.6}", cos_ls);
    // Measured verdict: the Gaussian formula is materially worse on real rows
    // (its scale is up to ~90 % off, because a 1536-wide row is not N(0, sigma^2)
    // after rotation — it is near-Gaussian in bulk but has a heavy per-row tail).
    // This assertion encodes that finding, so the day the analytical path wins
    // the test fails and the default must be revisited.
    assert!(
        cos_ls > cos_an + 1e-4,
        "analytical scale is no longer worse ({:.6} vs {:.6}); revisit the default",
        cos_an,
        cos_ls
    );
}
