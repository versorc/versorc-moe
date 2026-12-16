//! Router math audit: top-k selection, determinism and softmax normalisation.
//!
//! Uses real tensor values from the local GGUF as the router matrix rows, so the
//! arithmetic runs on real magnitudes (not a fabricated matrix), while the claim
//! under test is only that the function selects and normalises correctly.
use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};
use versorc_moe::runtime::expert_tier::route_topk;

const GGUF: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
fn topk_selection_and_weights_are_consistent() {
    assert!(std::path::Path::new(GGUF).exists(), "{} missing", GGUF);
    let reader = GgufMmapTensorReader::open(GGUF).expect("open gguf");
    let arch = reader.get_architecture().unwrap_or_else(|| "qwen2".into());
    let d_model = reader
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .unwrap() as usize;
    let n_experts = 8usize;

    // First 8 embedding rows = an 8 x d_model matrix of real weights; row 0 is
    // also used as the activation, so expert 0 must win.
    let info = reader.tensors.get("token_embd.weight").expect("embd");
    let raw = reader
        .get_tensor_data("token_embd.weight")
        .expect("embd data");
    let bpr = raw.len()
        / (reader
            .get_u32_meta(&format!("{}.vocab_size", arch))
            .unwrap_or(151936) as usize);
    let mut rows = vec![0.0f32; n_experts * d_model];
    for r in 0..n_experts {
        dequantize_tensor_chunk_into(
            info.tensor_type,
            &raw[r * bpr..(r + 1) * bpr],
            d_model,
            &mut rows[r * d_model..(r + 1) * d_model],
        )
        .expect("dequant row");
    }
    let x: Vec<f32> = rows[0..d_model].to_vec();

    let top = route_topk(&rows, n_experts, d_model, &x, 3).expect("route");
    println!("top-3: {:?}", top);

    assert_eq!(top.len(), 3, "must return exactly k experts");
    assert_eq!(top[0].0, 0, "the expert whose row equals x must rank first");
    let sum: f32 = top.iter().map(|(_, w)| *w).sum();
    assert!(
        (sum - 1.0).abs() < 1e-5,
        "weights must sum to 1, got {}",
        sum
    );
    assert!(top.iter().all(|(_, w)| *w > 0.0 && w.is_finite()));
    for w in top.windows(2) {
        assert!(w[0].1 >= w[1].1, "weights must be descending");
    }
    // determinism: identical output on a repeat call
    let again = route_topk(&rows, n_experts, d_model, &x, 3).expect("route");
    assert_eq!(top, again, "routing must be deterministic");

    // error paths
    assert!(route_topk(&rows, n_experts, d_model, &x[..d_model - 1], 3).is_err());
    assert!(route_topk(&rows[..d_model], n_experts, d_model, &x, 3).is_err());
    assert!(route_topk(&rows, n_experts, d_model, &x, 0).is_err());
    assert!(route_topk(&rows, n_experts, d_model, &x, n_experts + 1).is_err());
}
