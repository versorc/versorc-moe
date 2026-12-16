// ============================================================================
// RUNTIME VULKAN PARITY — GPU INT4 hot stratum vs CPU AVX2 fallback
// License: Apache-2.0
//
// Proves the wired runtime path agrees with the CPU path. The input vector is a
// deterministic stimulus (not model output): a parity test compares two
// implementations of the same arithmetic on the same input, so no model
// activation is required. Model-quality claims live in versorc-audit instead.
// ============================================================================

use std::path::Path;
use std::time::Instant;

use versorc_moe::runtime::{DeviceTarget, VrcRuntimeEngine};

const MODEL_REL: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";
const MODEL_ROOT: &str = "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";

fn stimulus(d: usize) -> Vec<f32> {
    (0..d)
        .map(|i| ((i as f32) * 0.017).sin() * 0.5 + ((i as f32) * 0.0031).cos() * 0.25)
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff = 0.0f64;
    for i in 0..a.len() {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
        let d = x - y;
        diff += d * d;
    }
    let na = na.max(1e-30).sqrt();
    let nb = nb.max(1e-30).sqrt();
    (dot / (na * nb), diff.sqrt() / na)
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn gpu_hot_stratum_matches_cpu_fallback() {
    let model_path = [MODEL_REL, MODEL_ROOT]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc missing");
    let mut engine = VrcRuntimeEngine::open(model_path).expect("open v4 container");
    let d = engine.d_model();
    let x = stimulus(d);

    // ---- CPU reference ----
    engine
        .set_device_target(DeviceTarget::Cpu)
        .expect("switch to CPU");
    assert!(
        !engine.int4_gpu_active(),
        "CPU target must not keep a GPU executor"
    );
    let mut y_cpu = vec![0.0f32; d];
    engine
        .forward_layer(0, &x, &mut y_cpu)
        .expect("cpu forward");

    // ---- GPU path ----
    let bound = engine
        .set_device_target(DeviceTarget::Auto)
        .expect("switch to GPU");
    assert!(
        bound && engine.int4_gpu_active(),
        "Vulkan INT4 GPU compute device required for GPU parity test"
    );
    println!(
        "[GPU] Active device: {}",
        engine.active_gpu_name().unwrap_or("<unknown>")
    );

    let mut y_gpu = vec![0.0f32; d];
    engine
        .forward_layer(0, &x, &mut y_gpu)
        .expect("gpu forward");

    let (cos, rel) = cosine(&y_cpu, &y_gpu);
    println!("[PARITY] cosine={:.6} rel_l2={:.3e}", cos, rel);
    assert!(
        cos >= 0.999,
        "GPU hot stratum diverges from CPU: cosine {:.6} (needs >= 0.999)",
        cos
    );
    assert!(y_gpu.iter().all(|v| v.is_finite()), "GPU output not finite");

    // ---- timing (informational: medians of a short burst, single thread) ----
    let iters = 20;
    let mut t0 = Instant::now();
    for _ in 0..iters {
        engine
            .forward_layer(0, &x, &mut y_gpu)
            .expect("gpu forward");
    }
    let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    engine
        .set_device_target(DeviceTarget::Cpu)
        .expect("switch back to CPU");
    t0 = Instant::now();
    for _ in 0..iters {
        engine
            .forward_layer(0, &x, &mut y_cpu)
            .expect("cpu forward");
    }
    let cpu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "[TIMING] layer0 GPU {:.0} us | CPU {:.0} us | GPU/CPU {:.2}x",
        gpu_us,
        cpu_us,
        cpu_us / gpu_us.max(1e-9)
    );
}
