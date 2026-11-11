// ============================================================================
// VERSORC-CORE: END-TO-END FFN STACK INTEGRITY ON A REAL GGUF MODEL
// License: Apache-2.0
//
// Regression guard for the ggml-type dispatch bug where type 6 (Q5_0,
// 32 weights / 22 B blocks) was routed into the type 12 (Q4_K, 256 weights /
// 144 B superblocks) decoder, producing ~1e6 activation explosions and NaN
// logits on Qwen2.5-0.5B-Instruct-Q4_K_M.
//
// The test walks the real FFN stack (gate -> SiLU * up -> down) of every layer
// with the fast in-place matvec kernels and asserts that nothing explodes.
// It FAILS (not skips) when the model is present; it returns early only when
// the optional model file is absent from the checkout.
// ============================================================================

use versorc_core::gguf::{gguf_matvec_in_place, GgufMmapTensorReader};

fn model_path() -> Option<&'static str> {
    const CANDIDATES: [&str; 3] = [
        "../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    ];
    CANDIDATES
        .iter()
        .copied()
        .find(|p| std::path::Path::new(p).exists())
}

fn finite_or_panic(label: &str, v: &[f32], bound: f32) {
    for (i, x) in v.iter().enumerate() {
        assert!(
            x.is_finite(),
            "{}[{}] is not finite ({}) — ggml type dispatch or dequantization is corrupt",
            label,
            i,
            x
        );
        assert!(
            x.abs() <= bound,
            "{}[{}] = {} exceeds the sanity bound {} — activation explosion",
            label,
            i,
            x,
            bound
        );
    }
}

#[test]
fn test_qwen05b_ffn_stack_forward_is_finite() {
    let path = match model_path() {
        Some(p) => p,
        None => {
            eprintln!("[skip] Qwen2.5-0.5B-Instruct-Q4_K_M.gguf not present in models/");
            return;
        }
    };

    let reader = GgufMmapTensorReader::open(path).expect("GGUF must open");
    let (layers, d_model, d_ff) = reader.infer_model_architecture();
    assert!(layers >= 4, "unexpected layer count {}", layers);

    // Count type coverage so the test cannot silently pass on a model that
    // contains no Q5_0 tensors at all.
    let mut q5_0_tensors = 0usize;
    for (name, info) in reader.tensors.iter() {
        if info.tensor_type == 6 && name.starts_with("blk.") {
            q5_0_tensors += 1;
        }
    }
    assert!(
        q5_0_tensors > 0,
        "this regression test requires a GGUF containing Q5_0 (type 6) tensors"
    );

    // Deterministic, unit-norm input standing in for a post-RMSNorm activation.
    let mut x: Vec<f32> = (0..d_model)
        .map(|i| {
            let a = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5;
            a
        })
        .collect();
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in x.iter_mut() {
        *v /= norm;
    }

    let mut gate = vec![0.0f32; d_ff];
    let mut up = vec![0.0f32; d_ff];
    let mut act = vec![0.0f32; d_ff];
    let mut y = vec![0.0f32; d_model];

    for l in 0..layers {
        let g_name = format!("blk.{}.ffn_gate.weight", l);
        let u_name = format!("blk.{}.ffn_up.weight", l);
        let d_name = format!("blk.{}.ffn_down.weight", l);

        let (Some(gi), Some(ui), Some(di)) = (
            reader.tensors.get(&g_name),
            reader.tensors.get(&u_name),
            reader.tensors.get(&d_name),
        ) else {
            panic!("layer {} is missing FFN tensors", l);
        };
        let (Some(gr), Some(ur), Some(dr)) = (
            reader.get_tensor_data(&g_name),
            reader.get_tensor_data(&u_name),
            reader.get_tensor_data(&d_name),
        ) else {
            panic!("layer {} FFN tensor data is not mapped", l);
        };

        gguf_matvec_in_place(gi, gr, &x, &mut gate, None)
            .unwrap_or_else(|e| panic!("layer {} gate matvec failed: {}", l, e));
        gguf_matvec_in_place(ui, ur, &x, &mut up, None)
            .unwrap_or_else(|e| panic!("layer {} up matvec failed: {}", l, e));
        finite_or_panic(&format!("layer{}_gate", l), &gate, 1.0e3);
        finite_or_panic(&format!("layer{}_up", l), &up, 1.0e3);

        for i in 0..d_ff {
            let g = gate[i];
            act[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        finite_or_panic(&format!("layer{}_act", l), &act, 1.0e3);

        y.iter_mut().for_each(|v| *v = 0.0);
        gguf_matvec_in_place(di, dr, &act, &mut y, None)
            .unwrap_or_else(|e| panic!("layer {} down matvec failed: {}", l, e));
        finite_or_panic(&format!("layer{}_down", l), &y, 1.0e3);

        // Residual accumulation, kept in a bounded range so a silent numeric
        // regression shows up as an explosion rather than a late NaN.
        for j in 0..d_model {
            x[j] += y[j];
        }
        finite_or_panic(&format!("layer{}_residual", l), &x, 1.0e4);
    }
}
