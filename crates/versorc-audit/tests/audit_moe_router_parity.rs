//! Gate 1 — router parity: Rust `route_topk` vs an independent NumPy reference.
//!
//! Real router weights (`blk.N.ffn_gate_inp.weight`, F32, [d_model, E]) from the
//! MoE GGUF; 8 deterministic input vectors × 48 layers. The Rust side writes both
//!  its result and the exact router bytes it used; `router_parity.py` recomputes
//!  independently from those bytes and compares. Two implementations, one dataset.
use std::io::Write;
use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::expert_tier::route_topk;

const GGUF: &str = "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf";
const OUT: &str = "../../target/moe_gate1";

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

#[test]
#[ignore = "requires local weights: Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf"]
fn router_matches_independent_reference() {
    assert!(std::path::Path::new(GGUF).exists(), "{} missing", GGUF);
    std::fs::create_dir_all(OUT).unwrap();
    let r = GgufMmapTensorReader::open(GGUF).expect("open gguf");
    let arch = r.get_architecture().unwrap_or_default();
    let d_model = r
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .unwrap() as usize;
    let n_experts = r.get_u32_meta(&format!("{}.expert_count", arch)).unwrap() as usize;
    let top_k = r
        .get_u32_meta(&format!("{}.expert_used_count", arch))
        .unwrap() as usize;
    let n_layers = r.get_u32_meta(&format!("{}.block_count", arch)).unwrap() as usize;

    // 8 deterministic input vectors
    let mut seed = 0x5EED_1234_ABCD_0001u64;
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|_| (0..d_model).map(|_| lcg(&mut seed) * 2.0).collect())
        .collect();
    let mut xf = std::fs::File::create(format!("{OUT}/inputs.f32")).unwrap();
    for x in &xs {
        xf.write_all(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })
            .unwrap();
    }

    let mut out = std::fs::File::create(format!("{OUT}/rust.jsonl")).unwrap();
    let mut max_abs = 0.0f32;
    for layer in 0..n_layers {
        let name = format!("blk.{}.ffn_gate_inp.weight", layer);
        let info = r.tensors.get(&name).expect("router tensor");
        assert_eq!(info.tensor_type, 0, "router must be F32 for this test");
        assert_eq!(info.dims, vec![d_model as u64, n_experts as u64]);
        let raw = r.get_tensor_data(&name).expect("router bytes");
        // dump this layer's router matrix verbatim for the reference implementation
        std::fs::write(format!("{OUT}/router_{layer:02}.f32"), raw).unwrap();
        let rows: &[f32] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n_experts * d_model) };
        for (xi, x) in xs.iter().enumerate() {
            let sel = route_topk(rows, n_experts, d_model, x, top_k).expect("route");
            let ids: Vec<usize> = sel.iter().map(|(e, _)| *e).collect();
            let ws: Vec<f32> = sel.iter().map(|(_, w)| *w).collect();
            writeln!(
                out,
                "{{\"layer\":{},\"x\":{},\"ids\":{:?},\"w\":{:?}}}",
                layer, xi, ids, ws
            )
            .unwrap();
            let s: f32 = ws.iter().sum();
            max_abs = max_abs.max((s - 1.0).abs());
        }
    }
    println!(
        "dumped {} layers x 8 vectors | d_model={} E={} k={} | max |sum(w)-1| = {:.3e}",
        n_layers, d_model, n_experts, top_k, max_abs
    );
    println!("artifacts: {OUT}/rust.jsonl, router_*.f32, inputs.f32");
    assert!(max_abs < 1e-6, "weights must normalise, got {}", max_abs);
}
