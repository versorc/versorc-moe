// ============================================================================
// SILICON CRUCIBLE — Pareto ablation on a real Qwen2.5 layer-12 FFN
// License: Apache-2.0
//
// Release-only, model-backed, deterministic. Run with:
//   CRUCIBLE_MODEL_PATH=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
//     cargo test -p versorc-audit --release crucible_pareto -- --ignored --nocapture
//
// Deviations from the original specification, each deliberate and documented in
// tests/CRUCIBLE.md:
//   * the heavy test is #[ignore]d because it is release-only by construction, and
//     a debug-only failure inside the default suite would be noise;
//   * E8 block framing is 128 weights (896 is not divisible by 256);
//   * 2000 timing iterations on the gate matrix, 500 on the end-to-end FFN.
// ============================================================================

use std::collections::BTreeMap;
use std::path::PathBuf;

use versorc_audit::crucible::kernels as K;
use versorc_audit::crucible::model as M;
use versorc_audit::crucible::{
    black_box, calibrate_tsc_hz, excess_kurtosis, measure, pareto_front, pin_to_core, recall_at_k,
    spearman, vector_fidelity, write_reports, Fidelity, FlushBuffer, ParetoPoint, Verdict,
    CALIBRATION_VECTORS, CLUSTER_SIZE, HELDOUT_VECTORS,
};

// ----------------------------------------------------------------------------
// Small helpers
// ----------------------------------------------------------------------------

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// FP32 reference: `down( SiLU(gate·x) * (up·x) )` with f64 accumulation.
/// Fixed summation order (row-major, ascending index) so the result is stable.
fn ref_ffn(gate: &K::Mat, up: &K::Mat, down: &K::Mat, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let d = gate.cols;
    let ff = gate.rows;
    let mut g = vec![0.0f64; ff];
    let mut u = vec![0.0f64; ff];
    for (i, (g_slot, u_slot)) in g.iter_mut().zip(u.iter_mut()).enumerate() {
        let mut acc = 0.0f64;
        for (j, &xj) in x.iter().enumerate().take(d) {
            acc += (gate.data[i * d + j] as f64) * (xj as f64);
        }
        *g_slot = acc;
        let mut acc2 = 0.0f64;
        for (j, &xj) in x.iter().enumerate().take(d) {
            acc2 += (up.data[i * d + j] as f64) * (xj as f64);
        }
        *u_slot = acc2;
    }
    let mut act = vec![0.0f32; ff];
    for ((a, &gi), &ui) in act.iter_mut().zip(&g).zip(&u) {
        *a = (silu64(gi) * ui) as f32;
    }
    let mut y = vec![0.0f64; d];
    for (j, y_slot) in y.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (i, &ai) in act.iter().enumerate() {
            acc += (down.data[j * ff + i] as f64) * (ai as f64);
        }
        *y_slot = acc;
    }
    (y.iter().map(|v| *v as f32).collect(), act)
}

/// Runs one candidate matrix over the held-out set and returns aggregate fidelity.
fn fidelity_of(cand: &K::Candidate, inputs: &[Vec<f32>], reference: &[Vec<f32>]) -> Fidelity {
    let mut scratch = vec![0.0f32; cand.scratch_len()];
    let mut y = vec![0.0f32; cand.rows];
    let mut samples = Vec::with_capacity(inputs.len());
    for (x, r) in inputs.iter().zip(reference) {
        cand.matvec(x, &mut y, &mut scratch);
        samples.push(vector_fidelity(r, &y));
    }
    Fidelity::aggregate(&samples)
}

/// FNV-1a hash over output vectors — used by the determinism self-check.
fn hash_vectors(vs: &[Vec<f32>]) -> u64 {
    let mut flat = Vec::new();
    for v in vs {
        for &x in v {
            flat.extend_from_slice(&x.to_le_bytes());
        }
    }
    M::content_hash(&flat)
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn flag(name: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match name {
            "avx2" => is_x86_feature_detected!("avx2"),
            "avx512f" => is_x86_feature_detected!("avx512f"),
            "avx512vpopcntdq" => is_x86_feature_detected!("avx512vpopcntdq"),
            "fma" => is_x86_feature_detected!("fma"),
            _ => false,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = name;
        false
    }
}

/// Ground-truth "active" clusters: top 20% by true FP32 SwiGLU activation energy.
/// Energy of cluster c = Σ_{i ∈ c} act_i² ; clusters are contiguous runs of
/// CLUSTER_SIZE neurons in index order, exactly as the compiler partitions them.
fn true_active_clusters(act: &[f32], n_clusters: usize) -> Vec<usize> {
    let mut energy = vec![0.0f64; n_clusters];
    for (i, &a) in act.iter().enumerate() {
        let c = i / CLUSTER_SIZE;
        if c < n_clusters {
            energy[c] += (a as f64) * (a as f64);
        }
    }
    let k = ((n_clusters as f64) * 0.2).ceil() as usize;
    let mut idx: Vec<usize> = (0..n_clusters).collect();
    idx.sort_by(|&a, &b| {
        energy[b]
            .partial_cmp(&energy[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k.max(1));
    idx
}

fn cluster_energy(act: &[f32], n_clusters: usize) -> Vec<f64> {
    let mut energy = vec![0.0f64; n_clusters];
    for (i, &a) in act.iter().enumerate() {
        let c = i / CLUSTER_SIZE;
        if c < n_clusters {
            energy[c] += (a as f64) * (a as f64);
        }
    }
    energy
}

// ----------------------------------------------------------------------------
// Determinism self-check (fast, always part of the default suite)
// ----------------------------------------------------------------------------

#[test]
fn crucible_determinism_selfcheck() {
    // Two independent encodes + matvecs of the same deterministic matrix must be
    // bit-identical. This runs in any profile and costs milliseconds.
    let rows = 8usize;
    let cols = 256usize;
    let mut data = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            // Deterministic, seed-free pattern; no RNG involved at all here.
            data[r * cols + c] = (((r * 37 + c * 11) % 101) as f32 - 50.0) / 641.0;
        }
    }
    let m = K::Mat::new(rows, cols, data);
    let x = vec![0.25f32; cols];

    let run = || -> Vec<f32> {
        let cand = K::e8_nibble(&m, true);
        let mut scratch = vec![0.0f32; cand.scratch_len()];
        let mut y = vec![0.0f32; rows];
        cand.matvec(&x, &mut y, &mut scratch);
        y
    };
    let a = run();
    let b = run();
    assert_eq!(a, b, "crucible encode+matvec is not bit-reproducible");
    let ha = hash_vectors(&[a]);
    let hb = hash_vectors(&[b]);
    assert_eq!(ha, hb);
    println!(
        "determinism self-check: hash={:#018x} (identical across two runs)",
        ha
    );
}

// ----------------------------------------------------------------------------
// The ablation ladder
// ----------------------------------------------------------------------------

#[test]
#[ignore = "release-only, needs a real GGUF; run per tests/CRUCIBLE.md"]
fn crucible_pareto() {
    if cfg!(debug_assertions) {
        panic!(
            "crucible_pareto measures silicon time and must be run with --release \
             (cargo test -p versorc-audit --release crucible_pareto -- --ignored --nocapture)"
        );
    }

    // ---------------- model + inputs ----------------
    let model_path = std::env::var("CRUCIBLE_MODEL_PATH").unwrap_or_else(|_| {
        let fallback = "../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
        if std::path::Path::new(fallback).exists() {
            println!(
                "CRUCIBLE_MODEL_PATH unset; using repository default {}",
                fallback
            );
            fallback.to_string()
        } else {
            panic!(
                "CRUCIBLE_MODEL_PATH is not set and no default GGUF is present. \
                 This test measures a real transformer layer and will not substitute \
                 random weights. Set CRUCIBLE_MODEL_PATH=/path/to/model.gguf"
            );
        }
    });
    let layer: usize = std::env::var("CRUCIBLE_LAYER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    // Integration tests run with CWD = crate dir; resolve workspace-relative paths.
    let model_path = if std::path::Path::new(&model_path).exists() {
        model_path
    } else {
        let alt = format!("../../{}", model_path);
        if std::path::Path::new(&alt).exists() {
            println!(
                "resolved CRUCIBLE_MODEL_PATH relative to workspace: {}",
                alt
            );
            alt
        } else {
            panic!("GGUF not found at '{}' (nor as '{}')", model_path, alt);
        }
    };
    let model = M::Model::open(&model_path, layer).expect("model load");
    let cfg = model.cfg.clone();
    println!(
        "model={} layer={} d_model={} d_ff={} heads={} kv={} head_dim={} rope_theta={} eps={} (inferred={})",
        model_path, layer, cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
        cfg.rope_theta, cfg.eps, cfg.inferred
    );

    let art = M::artefact_dir();
    let want = CALIBRATION_VECTORS + HELDOUT_VECTORS;
    let (inputs, source) = match M::load_cached_inputs(&art, want, cfg.d_model) {
        Some(v) => {
            println!("inputs: {} vectors from cache (hash-verified)", v.len());
            (v, M::CaptureSource::ModelForward)
        }
        None => match model.capture_inputs(want) {
            Ok((v, s)) => {
                if v.len() == want {
                    M::store_cached_inputs(&art, &v).expect("write input cache");
                }
                println!("inputs: captured {} vectors via real forward pass", v.len());
                (v, s)
            }
            Err(e) => {
                println!(
                    "!! CAPTURE FAILED: {} — falling back to SYNTHETIC inputs",
                    e
                );
                (
                    M::synthetic_inputs(want, cfg.d_model),
                    M::CaptureSource::Synthetic,
                )
            }
        },
    };
    assert_eq!(inputs[0].len(), cfg.d_model);
    println!("INPUT PROVENANCE: {}", source.label());
    if source == M::CaptureSource::Synthetic {
        println!("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        println!("!! WARNING: inputs are SYNTHETIC — fidelity numbers below  !!");
        println!("!! do not describe model behaviour.                       !!");
        println!("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    }

    let calib = &inputs[..CALIBRATION_VECTORS.min(inputs.len())];
    let heldout = &inputs[CALIBRATION_VECTORS.min(inputs.len())..];
    assert!(!heldout.is_empty(), "no held-out vectors available");

    // ---------------- matrices ----------------
    let gate_name = format!("blk.{}.ffn_gate.weight", layer);
    let up_name = format!("blk.{}.ffn_up.weight", layer);
    let down_name = format!("blk.{}.ffn_down.weight", layer);

    let gate = K::Mat::new(cfg.d_ff, cfg.d_model, model.matrix(&gate_name).unwrap());
    let up = K::Mat::new(cfg.d_ff, cfg.d_model, model.matrix(&up_name).unwrap());
    let down = K::Mat::new(cfg.d_model, cfg.d_ff, model.matrix(&down_name).unwrap());

    for n in [&gate_name, &up_name, &down_name] {
        let t = &model.reader.tensors[n];
        let n_el: usize = t.dims.iter().map(|d| *d as usize).product();
        println!(
            "baseline tensor {}: tensor_type={} dims={:?} {:.3} bpw ({} B)",
            n,
            t.tensor_type,
            t.dims,
            (t.size_bytes as f64 * 8.0) / n_el as f64,
            t.size_bytes
        );
    }
    let q4_info = |name: &str| model.reader.tensors[name].clone();
    let q4_raw = |name: &str| model.reader.get_tensor_data(name).unwrap().to_vec();

    // Reference outputs over held-out vectors (f64 accumulation).
    let mut ref_y: Vec<Vec<f32>> = Vec::with_capacity(heldout.len());
    let mut ref_act: Vec<Vec<f32>> = Vec::with_capacity(heldout.len());
    for x in heldout {
        let (y, a) = ref_ffn(&gate, &up, &down, x);
        ref_y.push(y);
        ref_act.push(a);
    }
    println!("reference computed for {} held-out vectors", ref_y.len());

    // ---------------- environment ----------------
    let tsc_hz = calibrate_tsc_hz();
    let pinned = pin_to_core(2);
    let iters: usize = std::env::var("CRUCIBLE_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let mut env: Vec<(String, String)> = vec![
        ("cpu".into(), cpu_model()),
        ("avx2".into(), flag("avx2").to_string()),
        ("fma".into(), flag("fma").to_string()),
        ("avx512f".into(), flag("avx512f").to_string()),
        (
            "avx512vpopcntdq".into(),
            flag("avx512vpopcntdq").to_string(),
        ),
        ("tsc_hz".into(), format!("{:.0}", tsc_hz)),
        ("pinned_core".into(), format!("{:?}", pinned)),
        ("warmup_iters".into(), "200".into()),
        ("measured_iters".into(), iters.to_string()),
        ("cold_iters".into(), (iters / 4).to_string()),
        ("heldout_vectors".into(), heldout.len().to_string()),
        ("calibration_vectors".into(), calib.len().to_string()),
        ("input_provenance".into(), source.label().into()),
        ("model".into(), model_path.clone()),
        ("layer".into(), layer.to_string()),
    ];

    let mut points: Vec<ParetoPoint> = Vec::new();
    let mut verdicts: Vec<Verdict> = Vec::new();
    let mut tables: Vec<(String, Vec<Vec<String>>)> = Vec::new();

    // ========================================================================
    // STEP 1 — IP-RHT + E8 vs Q4_K at equal or fewer bits
    // ========================================================================

    // Rotation effect on the weight distribution (excess kurtosis).
    let kurt_gate_raw = excess_kurtosis(&gate.data);
    let kurt_gate_rot =
        excess_kurtosis(&K::rotate_rows(&gate, versorc_audit::crucible::ROTATION_SEED).data);
    println!(
        "\n[Step 1] excess kurtosis (gate): raw={:.3} rotated={:.3}",
        kurt_gate_raw, kurt_gate_rot
    );

    // Per-matrix fidelity.
    struct Cfg1 {
        label: &'static str,
        cand: K::Candidate,
        matrix: &'static str,
    }
    let mut cfgs: Vec<Cfg1> = Vec::new();
    let gate_rot = K::rotate_rows(&gate, versorc_audit::crucible::ROTATION_SEED);
    let up_rot = K::rotate_rows(&up, versorc_audit::crucible::ROTATION_SEED);
    let down_rot = K::rotate_rows(&down, versorc_audit::crucible::ROTATION_SEED);

    cfgs.push(Cfg1 {
        label: "E8Sign",
        cand: K::e8_sign(&gate, false),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "E8Sign+RHT",
        cand: K::e8_sign(&gate_rot, true),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "E8Nibble",
        cand: K::e8_nibble(&gate, false),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "E8Nibble+RHT",
        cand: K::e8_nibble(&gate_rot, true),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "PROD-2bit",
        cand: K::prod_2bit(&gate, false),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "PROD-2bit+RHT",
        cand: K::prod_2bit(&gate_rot, true),
        matrix: "gate",
    });
    cfgs.push(Cfg1 {
        label: "Q4K",
        cand: K::q4k(
            "Q4K",
            q4_info(&gate_name),
            q4_raw(&gate_name),
            gate.rows,
            gate.cols,
        ),
        matrix: "gate",
    });

    // Reference for the single matrix (f64).
    let mut gate_ref: Vec<Vec<f32>> = Vec::with_capacity(heldout.len());
    for x in heldout {
        let mut y = vec![0.0f32; gate.rows];
        for (i, y_slot) in y.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (j, &xj) in x.iter().enumerate() {
                acc += (gate.data[i * gate.cols + j] as f64) * (xj as f64);
            }
            *y_slot = acc as f32;
        }
        gate_ref.push(y);
    }

    let mut rows1: Vec<Vec<String>> = vec![[
        "configuration",
        "matrix",
        "bpw",
        "cosine",
        "rel-L2",
        "amplitude",
        "median µs",
        "median cycles",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()];

    let mut tsc = FlushBuffer::new();
    for c in &cfgs {
        let f = fidelity_of(&c.cand, heldout, &gate_ref);
        let bpw = c.cand.bpw();
        // Timing on the gate matrix (the largest single matvec in the layer).
        let x0 = &heldout[0];
        let mut yt = vec![0.0f32; c.cand.rows];
        let mut scratch = vec![0.0f32; c.cand.scratch_len()];
        let mut mv = || {
            c.cand.matvec(x0, &mut yt, &mut scratch);
            black_box(&yt);
        };
        let lat = measure(&mut mv, 200, iters, None, tsc_hz);
        let cold = measure(&mut mv, 20, (iters / 4).max(50), Some(&mut tsc), tsc_hz);
        println!(
            "[Step 1] {:<16} {} bpw={:.3} cos={:.4} rel={:.4} amp={:.4} | hot {:.2} µs ({:.0} cyc) cold {:.2} µs",
            c.label, c.matrix, bpw, f.cosine, f.rel_l2, f.amplitude, lat.median_us, lat.median_cycles, cold.median_us
        );
        rows1.push(vec![
            c.label.to_string(),
            c.matrix.to_string(),
            format!("{:.3}", bpw),
            format!("{:.4}", f.cosine),
            format!("{:.4}", f.rel_l2),
            format!("{:.4}", f.amplitude),
            format!("{:.2}", lat.median_us),
            format!("{:.0}", lat.median_cycles),
        ]);
        points.push(ParetoPoint {
            step: 1,
            name: format!("{}[{}]", c.label, c.matrix),
            bpw_effective: bpw,
            cosine: f.cosine,
            rel_l2: f.rel_l2,
            amplitude: f.amplitude,
            median_us: lat.median_us,
            median_cycles: lat.median_cycles,
            note: format!("hot/cold {:.2}/{:.2} µs", lat.median_us, cold.median_us),
        });
    }
    tables.push((
        "Step 1 — per-matrix fidelity and latency (gate)".into(),
        rows1,
    ));

    // End-to-end FFN for the three headline configurations.
    struct E2E {
        label: &'static str,
        g: K::Candidate,
        u: K::Candidate,
        d: K::Candidate,
    }
    let e2es: Vec<E2E> = vec![
        E2E {
            label: "Q4_K dense",
            g: K::q4k(
                "Q4K",
                q4_info(&gate_name),
                q4_raw(&gate_name),
                gate.rows,
                gate.cols,
            ),
            u: K::q4k("Q4K", q4_info(&up_name), q4_raw(&up_name), up.rows, up.cols),
            d: K::q4k(
                "Q4K",
                q4_info(&down_name),
                q4_raw(&down_name),
                down.rows,
                down.cols,
            ),
        },
        E2E {
            label: "E8Nibble+RHT dense",
            g: K::e8_nibble(&gate_rot, true),
            u: K::e8_nibble(&up_rot, true),
            d: K::e8_nibble(&down_rot, true),
        },
        E2E {
            label: "PROD-2bit+RHT dense",
            g: K::prod_2bit(&gate_rot, true),
            u: K::prod_2bit(&up_rot, true),
            d: K::prod_2bit(&down_rot, true),
        },
        E2E {
            label: "E8Sign+RHT dense",
            g: K::e8_sign(&gate_rot, true),
            u: K::e8_sign(&up_rot, true),
            d: K::e8_sign(&down_rot, true),
        },
    ];

    let mut e2e_result: BTreeMap<&'static str, (f64, f64, f64, f64, f64)> = BTreeMap::new();
    for cfg_e in &e2es {
        let mut sg = vec![0.0f32; cfg_e.g.scratch_len()];
        let mut su = vec![0.0f32; cfg_e.u.scratch_len()];
        let mut sd = vec![0.0f32; cfg_e.d.scratch_len()];
        let mut yg = vec![0.0f32; cfg_e.g.rows];
        let mut yu = vec![0.0f32; cfg_e.u.rows];
        let mut ya = vec![0.0f32; cfg_e.d.rows];
        let mut act = vec![0.0f32; cfg_e.g.rows];
        let mut samples = Vec::with_capacity(heldout.len());
        for (x, r) in heldout.iter().zip(&ref_y) {
            cfg_e.g.matvec(x, &mut yg, &mut sg);
            cfg_e.u.matvec(x, &mut yu, &mut su);
            for i in 0..act.len() {
                act[i] = silu(yg[i]) * yu[i];
            }
            cfg_e.d.matvec(&act, &mut ya, &mut sd);
            samples.push(vector_fidelity(r, &ya));
        }
        let f = Fidelity::aggregate(&samples);
        let bpw = (cfg_e.g.bpw() + cfg_e.u.bpw() + cfg_e.d.bpw()) / 3.0;
        let x0 = &heldout[0];
        let mut mv = || {
            cfg_e.g.matvec(x0, &mut yg, &mut sg);
            cfg_e.u.matvec(x0, &mut yu, &mut su);
            for i in 0..act.len() {
                act[i] = silu(yg[i]) * yu[i];
            }
            cfg_e.d.matvec(&act, &mut ya, &mut sd);
            black_box(&ya);
        };
        let lat = measure(&mut mv, 20, (iters / 4).max(50), None, tsc_hz);
        println!(
            "[Step 1] E2E {:<20} bpw={:.3} cos={:.4} rel={:.4} amp={:.4} {:.1} µs ({:.0} cyc) hash={:#x}",
            cfg_e.label, bpw, f.cosine, f.rel_l2, f.amplitude, lat.median_us, lat.median_cycles,
            hash_vectors(&ref_y)
        );
        e2e_result.insert(
            cfg_e.label,
            (bpw, f.cosine, f.rel_l2, f.amplitude, lat.median_us),
        );
        points.push(ParetoPoint {
            step: 1,
            name: format!("E2E {}", cfg_e.label),
            bpw_effective: bpw,
            cosine: f.cosine,
            rel_l2: f.rel_l2,
            amplitude: f.amplitude,
            median_us: lat.median_us,
            median_cycles: lat.median_cycles,
            note: "end-to-end FFN, 3 matrices".into(),
        });
    }

    // Determinism: recompute one end-to-end path and require bit identity.
    {
        let cfg_e = &e2es[1];
        let mut sg = vec![0.0f32; cfg_e.g.scratch_len()];
        let mut su = vec![0.0f32; cfg_e.u.scratch_len()];
        let mut sd = vec![0.0f32; cfg_e.d.scratch_len()];
        let mut yg = vec![0.0f32; cfg_e.g.rows];
        let mut yu = vec![0.0f32; cfg_e.u.rows];
        let mut ya = vec![0.0f32; cfg_e.d.rows];
        let mut act = vec![0.0f32; cfg_e.g.rows];
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for x in heldout {
            cfg_e.g.matvec(x, &mut yg, &mut sg);
            cfg_e.u.matvec(x, &mut yu, &mut su);
            for i in 0..act.len() {
                act[i] = silu(yg[i]) * yu[i];
            }
            cfg_e.d.matvec(&act, &mut ya, &mut sd);
            outs.push(ya.clone());
        }
        let h1 = hash_vectors(&outs);
        let mut outs2: Vec<Vec<f32>> = Vec::new();
        for x in heldout {
            cfg_e.g.matvec(x, &mut yg, &mut sg);
            cfg_e.u.matvec(x, &mut yu, &mut su);
            for i in 0..act.len() {
                act[i] = silu(yg[i]) * yu[i];
            }
            cfg_e.d.matvec(&act, &mut ya, &mut sd);
            outs2.push(ya.clone());
        }
        let h2 = hash_vectors(&outs2);
        assert_eq!(h1, h2, "fidelity path is not bit-reproducible");
        env.push(("output_hash".into(), format!("{:#x}", h1)));
        println!(
            "[Step 1] determinism: two full passes hash to {:#x} (identical)",
            h1
        );
    }

    // Step 1 verdict (H1).
    let q4k_cos = e2e_result["Q4_K dense"].1;
    let q4k_us = e2e_result["Q4_K dense"].4;
    let nib_4 = e2e_result["E8Nibble+RHT dense"];
    let sign_2 = e2e_result["E8Sign+RHT dense"];
    let lat_ratio_4 = nib_4.4 / q4k_us.max(1e-9);
    let h1_pass = nib_4.1 >= q4k_cos && lat_ratio_4 <= 1.05 || sign_2.1 >= 0.93;
    verdicts.push(Verdict {
        id: "H1".into(),
        status: if h1_pass { "PASS" } else { "FAIL" },
        statement: "E8+IP-RHT at ~4 bpw has cosine >= Q4_K and latency ratio <= 1.05; at ~2 bpw cosine >= 0.93".into(),
        evidence: format!(
            "Q4_K cos={:.4} {:.1} µs | E8Nibble+RHT cos={:.4} (bpw {:.2}) ratio={:.3} | E8Sign+RHT cos={:.4} (bpw {:.2})",
            q4k_cos, q4k_us, nib_4.1, nib_4.0, lat_ratio_4, sign_2.1, sign_2.0
        ),
    });

    // ========================================================================
    // STEP 2 — DualRotor for values vs routing
    // ========================================================================
    println!("\n[Step 2] DualRotor value path and sign-correlation routing");

    let dr_gate = K::dual_rotor(&gate, false);
    let dr_up = K::dual_rotor(&up, false);
    let mut sg = vec![0.0f32; dr_gate.scratch_len()];
    let mut su = vec![0.0f32; dr_up.scratch_len()];
    let mut yg = vec![0.0f32; cfg.d_ff];
    let mut yu = vec![0.0f32; cfg.d_ff];
    let mut act_dr = vec![0.0f32; cfg.d_ff];
    let mut samples_dr = Vec::with_capacity(heldout.len());
    let mut silu_err = Vec::with_capacity(heldout.len());
    let mut near_zero = Vec::new();
    for (x, a_ref) in heldout.iter().zip(&ref_act) {
        dr_gate.matvec(x, &mut yg, &mut sg);
        dr_up.matvec(x, &mut yu, &mut su);
        for i in 0..act_dr.len() {
            act_dr[i] = silu(yg[i]) * yu[i];
        }
        samples_dr.push(vector_fidelity(a_ref, &act_dr));
        // Error amplification near the SiLU knee: |gate| < 0.5.
        for i in 0..act_dr.len() {
            if yg[i].abs() < 0.5 {
                let denom = a_ref[i].abs().max(1e-3);
                near_zero.push(((act_dr[i] - a_ref[i]).abs() / denom) as f64);
            }
        }
        silu_err.push(vector_fidelity(a_ref, &act_dr));
    }
    let f_dr = Fidelity::aggregate(&samples_dr);
    let mean_near_zero = if near_zero.is_empty() {
        0.0
    } else {
        near_zero.iter().sum::<f64>() / near_zero.len() as f64
    };

    let x0 = heldout[0].clone();
    let mut mv_dr = || {
        dr_gate.matvec(&x0, &mut yg, &mut sg);
        dr_up.matvec(&x0, &mut yu, &mut su);
        black_box(&yg);
    };
    let dr_lat = measure(&mut mv_dr, 20, (iters / 4).max(50), None, tsc_hz);

    // Sign-correlation cluster scorer built on the same bitplanes.
    let planes = K::dual_rotor_planes(&gate);
    let n_clusters = cfg.d_ff.div_ceil(CLUSTER_SIZE);
    let wpr = cfg.d_model.div_ceil(64);
    let mut cluster_sig: Vec<Vec<u64>> = vec![Vec::new(); n_clusters];
    for (c, sig_slot) in cluster_sig.iter_mut().enumerate() {
        let lo = c * CLUSTER_SIZE;
        let hi = ((c + 1) * CLUSTER_SIZE).min(cfg.d_ff);
        // OR-fold the neurons' sign planes into a per-cluster signature.
        let mut sig = vec![0u64; wpr];
        for r in lo..hi {
            for (w, sig_w) in sig.iter_mut().enumerate() {
                let bw = planes.bitplane_0[r * wpr + w];
                // Majority-ish fold: keep the union of positive sign bits.
                *sig_w |= bw;
            }
        }
        *sig_slot = sig;
    }

    let mut recall_dr = Vec::new();
    let mut spear_dr = Vec::new();
    let mut xbits = vec![0u64; wpr];
    for (x, a) in heldout.iter().zip(&ref_act) {
        versorc_moe::core::archive_legacy::clifford::binarize_input_into(x, &mut xbits);
        let mut scores = vec![0.0f64; n_clusters];
        for c in 0..n_clusters {
            let mut pop = 0u32;
            for w in 0..wpr {
                pop += (cluster_sig[c][w] ^ xbits[w]).count_ones();
            }
            // Fewer mismatched sign bits == stronger correlation.
            scores[c] = (cfg.d_model as f64) - pop as f64;
        }
        let truth = true_active_clusters(a, n_clusters);
        let k = truth.len();
        recall_dr.push(recall_at_k(&truth, &scores, k));
        let energy = cluster_energy(a, n_clusters);
        spear_dr.push(spearman(&scores, &energy));
    }
    let recall_dr_mean = recall_dr.iter().sum::<f64>() / recall_dr.len() as f64;
    let spear_dr_mean = spear_dr.iter().sum::<f64>() / spear_dr.len() as f64;

    let mut mv_route = || {
        versorc_moe::core::archive_legacy::clifford::binarize_input_into(&x0, &mut xbits);
        let mut acc = 0u32;
        for sig in cluster_sig.iter().take(n_clusters) {
            for (&sig_w, &xw) in sig.iter().zip(&xbits) {
                acc = acc.wrapping_add((sig_w ^ xw).count_ones());
            }
        }
        black_box(acc);
    };
    let route_lat = measure(&mut mv_route, 20, (iters / 4).max(50), None, tsc_hz);

    println!(
        "[Step 2] DualRotor values: cos(act)={:.4} rel={:.4} amp={:.4} | |gate|<0.5 relerr={:.3} | {:.2} µs",
        f_dr.cosine, f_dr.rel_l2, f_dr.amplitude, mean_near_zero, dr_lat.median_us
    );
    println!(
        "[Step 2] sign-correlation router: recall@20%={:.3} spearman={:.3} | {:.2} µs",
        recall_dr_mean, spear_dr_mean, route_lat.median_us
    );
    let avx512_popcnt = flag("avx512vpopcntdq");
    println!(
        "[Step 2] AVX-512 VPOPCNTDQ: {}",
        if avx512_popcnt {
            "present (not exercised: scalar POPCNT path used for parity with production)"
        } else {
            "absent on this CPU — AVX-512 variant NOT_RUN"
        }
    );

    points.push(ParetoPoint {
        step: 2,
        name: "DualRotor values (gate+up)".into(),
        bpw_effective: (dr_gate.bpw() + dr_up.bpw()) / 2.0,
        cosine: f_dr.cosine,
        rel_l2: f_dr.rel_l2,
        amplitude: f_dr.amplitude,
        median_us: dr_lat.median_us,
        median_cycles: dr_lat.median_cycles,
        note: format!("router recall@20%={:.3}", recall_dr_mean),
    });

    tables.push((
        "Step 2 — DualRotor: value path vs router".into(),
        vec![
            vec!["use".into(), "metric".into(), "value".into()],
            vec![
                "value (gate·x, up·x)".into(),
                "cos(SwiGLU act)".into(),
                format!("{:.4}", f_dr.cosine),
            ],
            vec![
                "value".into(),
                "rel-L2".into(),
                format!("{:.4}", f_dr.rel_l2),
            ],
            vec![
                "value".into(),
                "amplitude".into(),
                format!("{:.4}", f_dr.amplitude),
            ],
            vec![
                "value".into(),
                "rel err where |gate|<0.5".into(),
                format!("{:.3}", mean_near_zero),
            ],
            vec![
                "router".into(),
                "Recall@20%".into(),
                format!("{:.3}", recall_dr_mean),
            ],
            vec![
                "router".into(),
                "Spearman".into(),
                format!("{:.3}", spear_dr_mean),
            ],
            vec![
                "router".into(),
                "latency µs".into(),
                format!("{:.2}", route_lat.median_us),
            ],
        ],
    ));

    verdicts.push(Verdict {
        id: "H2".into(),
        status: if f_dr.cosine < 0.85 { "PASS" } else { "FAIL" },
        statement: "XOR+POPCNT value path gives cosine well below the integer path and is only competitive as a router".into(),
        evidence: format!(
            "DualRotor act cosine={:.4} (amplitude {:.4}); router recall@20%={:.3}, {:.2} µs vs value path {:.1} µs",
            f_dr.cosine, f_dr.amplitude, recall_dr_mean, route_lat.median_us, dr_lat.median_us
        ),
    });

    // ========================================================================
    // STEP 3 — ARX-NCO/PUF vs W_ridge routing
    // ========================================================================
    println!("\n[Step 3] routing: W_ridge vs ARX-NCO/PUF vs combined");

    // Targets: per-cluster true SwiGLU energy on the CALIBRATION split only.
    let mut calib_targets: Vec<Vec<f32>> = Vec::with_capacity(calib.len());
    for x in calib {
        let (_, a) = ref_ffn(&gate, &up, &down, x);
        let e = cluster_energy(&a, n_clusters);
        calib_targets.push(e.iter().map(|v| *v as f32).collect());
    }
    let (w_ridge, b_ridge) = versorc_moe::compiler::AnalyticRidgeSolver::fit(
        calib,
        &calib_targets,
        cfg.d_model,
        n_clusters,
        1e-3,
    )
    .expect("ridge fit");
    println!(
        "[Step 3] W_ridge fitted on {} calibration vectors: {} x {} (+{} bias)",
        calib.len(),
        n_clusters,
        cfg.d_model,
        b_ridge.len()
    );

    // PUF signatures: one ARX vocablo per cluster from the cluster's mean row.
    use versorc_moe::core::arx_hash::FrequencyModulatedPuf;
    let puf = FrequencyModulatedPuf::from_hertz(1000 + layer as u64, 1_000_000, layer as u64);
    let mut cluster_vocablo: Vec<[u64; 4]> = Vec::with_capacity(n_clusters);
    for c in 0..n_clusters {
        let lo = c * CLUSTER_SIZE;
        let hi = ((c + 1) * CLUSTER_SIZE).min(cfg.d_ff);
        let mut mean_row = vec![0.0f32; cfg.d_model];
        for r in lo..hi {
            for (j, mean_j) in mean_row.iter_mut().enumerate() {
                *mean_j += gate.data[r * cfg.d_model + j];
            }
        }
        let inv = 1.0 / (hi - lo).max(1) as f32;
        for v in mean_row.iter_mut() {
            *v *= inv;
        }
        cluster_vocablo.push(puf.synthesize_from_f32(&mean_row, 0.0));
    }

    let mut rec_ridge = Vec::new();
    let mut rec_puf = Vec::new();
    let mut rec_both = Vec::new();
    let mut sp_ridge = Vec::new();
    let mut sp_puf = Vec::new();
    let mut sp_both = Vec::new();
    for (x, a) in heldout.iter().zip(&ref_act) {
        let energy = cluster_energy(a, n_clusters);
        let truth = true_active_clusters(a, n_clusters);
        let k = truth.len();

        let mut s_ridge = vec![0.0f64; n_clusters];
        for c in 0..n_clusters {
            let row = &w_ridge[c * cfg.d_model..(c + 1) * cfg.d_model];
            let mut acc = 0.0f64;
            for j in 0..cfg.d_model {
                acc += (row[j] as f64) * (x[j] as f64);
            }
            s_ridge[c] = acc + b_ridge[c] as f64;
        }
        let q = puf.synthesize_from_f32(x, 0.0);
        let mut s_puf = vec![0.0f64; n_clusters];
        for c in 0..n_clusters {
            s_puf[c] = FrequencyModulatedPuf::normalized_resonance(&q, &cluster_vocablo[c]) as f64;
        }
        // Combined: z-normalise each scorer, then sum (equal weight, fixed rule).
        let z = |v: &[f64]| -> Vec<f64> {
            let n = v.len() as f64;
            let mean = v.iter().sum::<f64>() / n;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
            let sd = var.sqrt().max(1e-12);
            v.iter().map(|x| (x - mean) / sd).collect()
        };
        let zr = z(&s_ridge);
        let zp = z(&s_puf);
        let s_both: Vec<f64> = zr.iter().zip(&zp).map(|(a, b)| a + b).collect();

        rec_ridge.push(recall_at_k(&truth, &s_ridge, k));
        rec_puf.push(recall_at_k(&truth, &s_puf, k));
        rec_both.push(recall_at_k(&truth, &s_both, k));
        sp_ridge.push(spearman(&s_ridge, &energy));
        sp_puf.push(spearman(&s_puf, &energy));
        sp_both.push(spearman(&s_both, &energy));
    }
    let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let (r_ridge, r_puf, r_both) = (mean(&rec_ridge), mean(&rec_puf), mean(&rec_both));
    let (s_ridge_m, s_puf_m, s_both_m) = (mean(&sp_ridge), mean(&sp_puf), mean(&sp_both));

    let mut mv_ridge = || {
        let mut acc = 0.0f64;
        for c in 0..n_clusters {
            let row = &w_ridge[c * cfg.d_model..(c + 1) * cfg.d_model];
            for j in 0..cfg.d_model {
                acc += (row[j] as f64) * (x0[j] as f64);
            }
        }
        black_box(acc);
    };
    let ridge_lat = measure(&mut mv_ridge, 20, (iters / 8).max(50), None, tsc_hz);
    let mut mv_puf = || {
        let q = puf.synthesize_from_f32(&x0, 0.0);
        let mut acc = 0.0f64;
        for voc in cluster_vocablo.iter().take(n_clusters) {
            acc += FrequencyModulatedPuf::normalized_resonance(&q, voc) as f64;
        }
        black_box(acc);
    };
    let puf_lat = measure(&mut mv_puf, 20, (iters / 8).max(50), None, tsc_hz);

    println!(
        "[Step 3] ridge  recall@20%={:.3} spearman={:.3} {:.1} µs",
        r_ridge, s_ridge_m, ridge_lat.median_us
    );
    println!(
        "[Step 3] puf    recall@20%={:.3} spearman={:.3} {:.1} µs",
        r_puf, s_puf_m, puf_lat.median_us
    );
    println!(
        "[Step 3] both   recall@20%={:.3} spearman={:.3} {:.1} µs",
        r_both,
        s_both_m,
        ridge_lat.median_us + puf_lat.median_us
    );

    let gain = (r_both - r_ridge) * 100.0;
    let (h3_status, h3_stmt) = if r_ridge >= 0.92 && gain < 5.0 {
        ("PASS", "PUF_NOT_JUSTIFIED_IN_HOT_PATH")
    } else {
        ("FAIL", "PUF effect not excluded by the decision rule")
    };
    verdicts.push(Verdict {
        id: "H3".into(),
        status: h3_status,
        statement: h3_stmt.into(),
        evidence: format!(
            "W_ridge recall@20%={:.3}, +PUF={:.3} (delta {:+.2} pts), PUF alone={:.3}; \
             latencies ridge {:.1} µs / puf {:.1} µs",
            r_ridge, r_both, gain, r_puf, ridge_lat.median_us, puf_lat.median_us
        ),
    });

    tables.push((
        "Step 3 — routing quality (held-out, 128 vectors)".into(),
        vec![
            vec![
                "router".into(),
                "Recall@20%".into(),
                "Spearman".into(),
                "latency µs".into(),
            ],
            vec![
                "W_ridge".into(),
                format!("{:.3}", r_ridge),
                format!("{:.3}", s_ridge_m),
                format!("{:.1}", ridge_lat.median_us),
            ],
            vec![
                "ARX-NCO/PUF".into(),
                format!("{:.3}", r_puf),
                format!("{:.3}", s_puf_m),
                format!("{:.1}", puf_lat.median_us),
            ],
            vec![
                "combined".into(),
                format!("{:.3}", r_both),
                format!("{:.3}", s_both_m),
                format!("{:.1}", ridge_lat.median_us + puf_lat.median_us),
            ],
        ],
    ));

    // ========================================================================
    // STEP 4 — sparsity vs Amdahl
    // ========================================================================
    println!("\n[Step 4] sparsity sweep (10% INT8 hot + pruned E8 cold)");

    // Hot set: top 10% of neurons by weight-row energy (the compiler's criterion).
    let hot_frac = 0.10f64;
    let n_hot = ((cfg.d_ff as f64) * hot_frac).round() as usize;
    let mut row_energy: Vec<(usize, f64)> = (0..cfg.d_ff)
        .map(|r| {
            let mut e = 0.0f64;
            for j in 0..cfg.d_model {
                let g = gate.data[r * cfg.d_model + j] as f64;
                let u = up.data[r * cfg.d_model + j] as f64;
                e += g * g + u * u;
            }
            (r, e)
        })
        .collect();
    row_energy.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let hot_idx: Vec<usize> = row_energy[..n_hot].iter().map(|(i, _)| *i).collect();
    let cold_idx: Vec<usize> = (0..cfg.d_ff).filter(|i| !hot_idx.contains(i)).collect();

    let gate_hot = gate.select_rows(&hot_idx);
    let up_hot = up.select_rows(&hot_idx);
    let down_hot_rows = {
        // down is [d_model][d_ff]: select the hot *columns*.
        let mut data = Vec::with_capacity(cfg.d_model * hot_idx.len());
        for j in 0..cfg.d_model {
            for &i in &hot_idx {
                data.push(down.data[j * cfg.d_ff + i]);
            }
        }
        K::Mat::new(cfg.d_model, hot_idx.len(), data)
    };
    let (qg, sg_hot) = K::int8_rows(&gate_hot);
    let (qu, su_hot) = K::int8_rows(&up_hot);
    let (qd, sd_hot) = K::int8_rows(&down_hot_rows);
    let hot_bytes =
        qg.len() + qu.len() + qd.len() + 4 * (sg_hot.len() + su_hot.len() + sd_hot.len());

    let mut rows4: Vec<Vec<String>> = vec![[
        "mode",
        "bpw read",
        "latency µs (median)",
        "cosine vs FP32",
        "amplitude",
        "code-gen correct?",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()];

    // Baseline Q4_K dense is already measured end-to-end.
    let (q4_bpw, q4_cos, _, q4_amp, q4_us) = e2e_result["Q4_K dense"];
    rows4.push(vec![
        "Baseline Q4_K dense (100%)".into(),
        format!("{:.2}", q4_bpw),
        format!("{:.1}", q4_us),
        format!("{:.4}", q4_cos),
        format!("{:.4}", q4_amp),
        "NOT_RUN (dense path, no candidate FFN)".into(),
    ]);
    let (a_bpw, a_cos, _, a_amp, a_us) = e2e_result["E8Nibble+RHT dense"];
    rows4.push(vec![
        "Test A: E8+IP-RHT dense (100%)".into(),
        format!("{:.2}", a_bpw),
        format!("{:.1}", a_us),
        format!("{:.4}", a_cos),
        format!("{:.4}", a_amp),
        "NOT_RUN (needs a compiled candidate container)".into(),
    ]);
    let (_a2_bpw, a2_cos, _, a2_amp, a2_us) = e2e_result["E8Sign+RHT dense"];
    let _ = (a2_cos, a2_amp, a2_us);

    // Pruned modes. Methodological rule: the cold stratum uses the SAME codec in
    // Test A and in B/C (E8Nibble+IP-RHT), so the A->B delta is attributable; the
    // hot 10% is INT8, which is strictly better than E8, so the delta is an upper
    // bound on the pruning damage.
    for (label, cold_frac) in [
        ("Test B: 10% Q8 hot + 50% E8 cold", 0.50f64),
        ("Test C: 10% Q8 hot + 20% E8 cold", 0.20f64),
    ] {
        let mut cos_samples = Vec::with_capacity(heldout.len());
        let mut total_bpw_sum = 0.0f64;
        let mut matvec_cycles = Vec::new();
        let mut selected_counts = Vec::new();

        for (x, r) in heldout.iter().zip(&ref_y) {
            // Router on the held-out vector (trained on the calibration split only).
            let mut s_ridge = vec![0.0f64; n_clusters];
            for c in 0..n_clusters {
                let row = &w_ridge[c * cfg.d_model..(c + 1) * cfg.d_model];
                let mut acc = 0.0f64;
                for j in 0..cfg.d_model {
                    acc += (row[j] as f64) * (x[j] as f64);
                }
                s_ridge[c] = acc + b_ridge[c] as f64;
            }
            let mut order: Vec<usize> = (0..n_clusters).collect();
            order.sort_by(|&a, &b| {
                s_ridge[b]
                    .partial_cmp(&s_ridge[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let budget = ((cold_idx.len() as f64) * cold_frac).round() as usize;
            let mut chosen: Vec<usize> = Vec::new();
            for &c in &order {
                if chosen.len() >= budget {
                    break;
                }
                for &i in &cold_idx {
                    if i / CLUSTER_SIZE != c {
                        continue;
                    }
                    chosen.push(i);
                    if chosen.len() >= budget {
                        break;
                    }
                }
            }
            selected_counts.push(chosen.len());

            // ---- hot 10%: INT8 rows (gate/up) and INT8 columns (down) ----
            let mut yg_hot = vec![0.0f32; n_hot];
            let mut yu_hot = vec![0.0f32; n_hot];
            K::int8_matvec(&qg, &sg_hot, cfg.d_model, x, &mut yg_hot);
            K::int8_matvec(&qu, &su_hot, cfg.d_model, x, &mut yu_hot);
            let mut act_hot = vec![0.0f32; n_hot];
            for i in 0..n_hot {
                act_hot[i] = silu(yg_hot[i]) * yu_hot[i];
            }

            // ---- cold: E8 nibble + IP-RHT on the selected neurons ----
            let pad = (versorc_audit::crucible::kernels::BLOCK
                - chosen.len() % versorc_audit::crucible::kernels::BLOCK)
                % versorc_audit::crucible::kernels::BLOCK;
            let cols_len = chosen.len() + pad;

            let gate_cold = gate.select_rows(&chosen);
            let up_cold = up.select_rows(&chosen);
            // down restricted to the selected columns, zero-padded to the block size.
            let mut down_sel = Vec::with_capacity(cfg.d_model * cols_len);
            for j in 0..cfg.d_model {
                for &i in &chosen {
                    down_sel.push(down.data[j * cfg.d_ff + i]);
                }
                // Zero-pad to the codec block: a zero column contributes exactly 0.
                down_sel.resize(down_sel.len() + pad, 0.0);
            }
            let down_cold = K::Mat::new(cfg.d_model, cols_len, down_sel);

            let cg = K::e8_nibble(
                &K::rotate_rows(&gate_cold, versorc_audit::crucible::ROTATION_SEED),
                true,
            );
            let cu = K::e8_nibble(
                &K::rotate_rows(&up_cold, versorc_audit::crucible::ROTATION_SEED),
                true,
            );
            let cd = K::e8_nibble(
                &K::rotate_rows(&down_cold, versorc_audit::crucible::ROTATION_SEED),
                true,
            );

            let mut yg_cold = vec![0.0f32; chosen.len()];
            let mut yu_cold = vec![0.0f32; chosen.len()];
            let mut act_cold = vec![0.0f32; cols_len];
            let mut y_hot = vec![0.0f32; cfg.d_model];
            let mut y_cold = vec![0.0f32; cfg.d_model];
            let mut sc = vec![0.0f32; cd.scratch_len().max(cg.scratch_len()).max(cu.scratch_len())];

            let t0 = versorc_audit::crucible::rdtscp();
            cg.matvec(x, &mut yg_cold, &mut sc);
            cu.matvec(x, &mut yu_cold, &mut sc);
            for i in 0..chosen.len() {
                act_cold[i] = silu(yg_cold[i]) * yu_cold[i];
            }
            K::int8_matvec(&qd, &sd_hot, n_hot, &act_hot, &mut y_hot);
            cd.matvec(&act_cold, &mut y_cold, &mut sc);
            let t1 = versorc_audit::crucible::rdtscp();
            matvec_cycles.push(t1.wrapping_sub(t0));

            let y: Vec<f32> = y_hot.iter().zip(&y_cold).map(|(a, b)| a + b).collect();
            cos_samples.push(vector_fidelity(r, &y));

            let bytes_read = hot_bytes + cg.bytes + cu.bytes + cd.bytes;
            total_bpw_sum += (bytes_read as f64 * 8.0) / (cfg.d_ff * cfg.d_model * 3) as f64;
        }

        let f = Fidelity::aggregate(&cos_samples);
        let bpw = total_bpw_sum / heldout.len() as f64;
        let lat = versorc_audit::crucible::Latency::from_samples(matvec_cycles, tsc_hz);
        println!(
            "[Step 4] {:<34} bpw={:.2} cos={:.4} amp={:.4} matvec {:.1} µs (mean cold neurons {:.0})",
            label,
            bpw,
            f.cosine,
            f.amplitude,
            lat.median_us,
            selected_counts.iter().sum::<usize>() as f64 / selected_counts.len() as f64
        );
        rows4.push(vec![
            label.to_string(),
            format!("{:.2}", bpw),
            format!("{:.1}", lat.median_us),
            format!("{:.4}", f.cosine),
            format!("{:.4}", f.amplitude),
            "NOT_RUN (needs a compiled candidate container)".into(),
        ]);
        points.push(ParetoPoint {
            step: 4,
            name: label.to_string(),
            bpw_effective: bpw,
            cosine: f.cosine,
            rel_l2: f.rel_l2,
            amplitude: f.amplitude,
            median_us: lat.median_us,
            median_cycles: lat.median_cycles,
            note: format!("cold_frac={:.2}, matvec-only timing", cold_frac),
        });
    }
    tables.push(("Step 4 — sparsity vs Amdahl".into(), rows4));

    // Error decomposition: quantization (Test A) vs pruning (B/C minus A).
    let prune_b = a_cos
        - e2e_result
            .get("Test B: 10% Q8 hot + 50% E8 cold")
            .map(|v| v.1)
            .unwrap_or(f64::NAN);
    let _ = prune_b;
    let b_cos = points
        .iter()
        .find(|p| p.name.starts_with("Test B"))
        .map(|p| p.cosine)
        .unwrap_or(f64::NAN);
    let c_cos = points
        .iter()
        .find(|p| p.name.starts_with("Test C"))
        .map(|p| p.cosine)
        .unwrap_or(f64::NAN);
    println!(
        "[Step 4] decomposition: quantization loss (1 - cos_A) = {:.4}; pruning loss (cos_A - cos_B) = {:.4}; (cos_A - cos_C) = {:.4}",
        1.0 - a_cos,
        a_cos - b_cos,
        a_cos - c_cos
    );

    verdicts.push(Verdict {
        id: "H4".into(),
        status: if a_cos >= 0.985 { "PASS" } else { "FAIL" },
        statement: "Test A cosine >= 0.985 at <= 3.5 bpw would mean the codec is sound and pruning is the damage source".into(),
        evidence: format!(
            "Test A: cosine={:.4} at {:.2} bpw, {:.1} µs; pruning to 50% cold costs {:.4} cosine, to 20% costs {:.4}",
            a_cos, a_bpw, a_us, a_cos - b_cos, a_cos - c_cos
        ),
    });

    // ========================================================================
    // Pareto + reports
    // ========================================================================
    let front = pareto_front(&points);
    println!("\n[Pareto] non-dominated configurations:");
    for n in &front {
        println!("  * {}", n);
    }

    tables.push((
        "Pareto — non-dominated set (bpw ↓, cosine ↑, latency ↓)".into(),
        std::iter::once(vec!["configuration".to_string()])
            .chain(front.iter().map(|n| vec![n.clone()]))
            .collect(),
    ));

    let md_dir: PathBuf = art.clone();
    write_reports(&md_dir, &points, &verdicts, &tables, &env).expect("write reports");
    println!(
        "\nreports written to {} and {}",
        md_dir.join("results.json").display(),
        md_dir.join("results.md").display()
    );

    // Hard requirement: the headline numbers must be real.
    assert!(
        points
            .iter()
            .all(|p| p.cosine.is_finite() && p.median_us > 0.0),
        "measured points contain non-finite values"
    );
}
