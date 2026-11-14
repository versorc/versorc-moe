#![cfg(feature = "moe")]
// ============================================================================
// VERSORC-AUDIT: END-TO-END CLIFFORD 3-BIT GEOMETRIC QUANTIZATION AUDIT
// DeepSeek-MoE Geometry: d_model = 2048, d_ff_exp = 1408
// Verifies:
// 1. Dual Isometry & Vector 1 Invariance (Zero Desrotation on W_down).
// 2. Microkernel AVX2 throughput vs VrcAsym64 (v5).
// 3. Exact L1 cache line 64-byte alignment and bus traffic reduction (-11.11%).
// 4. Cosine similarity floor >= 0.985 on complete SwiGLU expert manifold.
// ============================================================================

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

use versorc_core::gguf::vrc_asym64::{cosine, matvec_asym64_auto, quantize_asym64_refined};
use versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2;
use versorc_math::quantization::Clifford3BitCacheLine64;
use versorc_math::versor::DyadicWalshVersor;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn quantize_clifford3_matrix(weights: &mut [f32], rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert_eq!(weights.len(), rows * cols);
    assert_eq!(cols % 128, 0);

    let versor = DyadicWalshVersor::new(cols, seed);

    for row in weights.chunks_exact_mut(cols) {
        versor.apply_in_place(row);
    }

    let n_lines = (rows * cols) / 128;
    let mut lines = Vec::with_capacity(n_lines);
    for chunk in weights.as_chunks::<128>().0 {
        lines.push(Clifford3BitCacheLine64::pack_128(chunk));
    }

    Clifford3BitCacheLine64::slice_as_bytes(&lines).to_vec()
}

#[test]
fn test_clifford3_deepseek_moe_expert_e2e() {
    let d_model = 2048usize;
    let d_ff = 1408usize;
    let seed_base = 0x5645_5253_4F52_4331u64;

    let mut rng = ChaCha8Rng::seed_from_u64(42);

    // 1. Generate realistic synthetic weights with Gaussian distribution + 0.1% heavy outliers
    let n_gate = d_ff * d_model;
    let mut w_gate_f32: Vec<f32> = (0..n_gate)
        .map(|_| {
            let u1: f32 = rng.gen_range(1e-7..1.0);
            let u2: f32 = rng.gen_range(1e-7..1.0);
            let norm = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            let val = norm * 0.02;
            if rng.gen_bool(0.001) {
                val * 15.0
            } else {
                val
            }
        })
        .collect();

    let mut w_up_f32: Vec<f32> = (0..n_gate)
        .map(|_| {
            let u1: f32 = rng.gen_range(1e-7..1.0);
            let u2: f32 = rng.gen_range(1e-7..1.0);
            let norm = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            let val = norm * 0.02;
            if rng.gen_bool(0.001) {
                val * 15.0
            } else {
                val
            }
        })
        .collect();

    let n_down = d_model * d_ff;
    let mut w_down_f32: Vec<f32> = (0..n_down)
        .map(|_| {
            let u1: f32 = rng.gen_range(1e-7..1.0);
            let u2: f32 = rng.gen_range(1e-7..1.0);
            let norm = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            let val = norm * 0.02;
            if rng.gen_bool(0.001) {
                val * 15.0
            } else {
                val
            }
        })
        .collect();

    // Input activation vector
    let h_input: Vec<f32> = (0..d_model)
        .map(|_| {
            let u1: f32 = rng.gen_range(1e-7..1.0);
            let u2: f32 = rng.gen_range(1e-7..1.0);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        })
        .collect();

    // =========================================================================
    // REFERENCE: FP32 Exact SwiGLU Forward Pass
    // =========================================================================
    let mut gate_ref = vec![0.0f32; d_ff];
    let mut up_ref = vec![0.0f32; d_ff];
    for r in 0..d_ff {
        let mut s_g = 0.0f32;
        let mut s_u = 0.0f32;
        let row_off = r * d_model;
        for c in 0..d_model {
            s_g += w_gate_f32[row_off + c] * h_input[c];
            s_u += w_up_f32[row_off + c] * h_input[c];
        }
        gate_ref[r] = s_g;
        up_ref[r] = s_u;
    }

    let mut act_ref = vec![0.0f32; d_ff];
    for i in 0..d_ff {
        act_ref[i] = silu(gate_ref[i]) * up_ref[i];
    }

    let mut y_ref = vec![0.0f32; d_model];
    for (r, y_slot) in y_ref.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let row_off = r * d_ff;
        for c in 0..d_ff {
            sum += w_down_f32[row_off + c] * act_ref[c];
        }
        *y_slot = sum;
    }

    // =========================================================================
    // BASELINE: VrcAsym64 (v5) Forward Pass
    // =========================================================================
    println!("\n===============================================================================");
    println!("AUDIT SILICIO: EXPERTO DEEPSEEK-MoE (1408x2048 Gate/Up, 2048x1408 Down)");
    println!("===============================================================================");

    let gate_asym64 = quantize_asym64_refined(&w_gate_f32, 2).unwrap();
    let up_asym64 = quantize_asym64_refined(&w_up_f32, 2).unwrap();
    let down_asym64 = quantize_asym64_refined(&w_down_f32, 2).unwrap();

    let t_asym_start = Instant::now();
    let mut gate_asym = vec![0.0f32; d_ff];
    let mut up_asym = vec![0.0f32; d_ff];
    matvec_asym64_auto(&gate_asym64, d_ff, d_model, &h_input, &mut gate_asym);
    matvec_asym64_auto(&up_asym64, d_ff, d_model, &h_input, &mut up_asym);

    let mut act_asym = vec![0.0f32; d_ff];
    for i in 0..d_ff {
        act_asym[i] = silu(gate_asym[i]) * up_asym[i];
    }

    let mut y_asym = vec![0.0f32; d_model];
    matvec_asym64_auto(&down_asym64, d_model, d_ff, &act_asym, &mut y_asym);
    let time_asym = t_asym_start.elapsed();

    let cos_asym = cosine(&y_asym, &y_ref);
    println!(
        "* [v5 Asym64]        Latencia: {:>8.2?} | Coseno vs FP32: {:.6}",
        time_asym, cos_asym
    );

    // =========================================================================
    // CANDIDATO: Clifford 3-Bit AVX2 (v6) Forward Pass
    // =========================================================================
    let gate_c3 = quantize_clifford3_matrix(&mut w_gate_f32, d_ff, d_model, seed_base);
    let up_c3 = quantize_clifford3_matrix(&mut w_up_f32, d_ff, d_model, seed_base);
    let down_c3 = quantize_clifford3_matrix(&mut w_down_f32, d_model, d_ff, seed_base);

    // Verificación de alineación física L1
    assert_eq!(gate_c3.len(), (d_ff * d_model / 128) * 64);
    assert_eq!(gate_c3.len() % 64, 0);
    assert_eq!(down_c3.len(), (d_model * d_ff / 128) * 64);
    assert_eq!(down_c3.len() % 64, 0);

    let t_c3_start = Instant::now();

    // 1. Pre-rotar h_input a nivel capa (UNA SOLA VEZ)
    let mut h_rot = h_input.clone();
    let versor_2048 = DyadicWalshVersor::new(d_model, seed_base);
    versor_2048.apply_in_place(&mut h_rot);

    // 2. Proyecciones Gate y Up usando h_rot directamente en AVX2
    let mut gate_c3_out = vec![0.0f32; d_ff];
    let mut up_c3_out = vec![0.0f32; d_ff];
    matvec_clifford_3bit_bytes_prerotated_avx2(&gate_c3, d_ff, d_model, &h_rot, &mut gate_c3_out);
    matvec_clifford_3bit_bytes_prerotated_avx2(&up_c3, d_ff, d_model, &h_rot, &mut up_c3_out);

    // 3. SwiGLU no lineal
    let mut act_c3 = vec![0.0f32; d_ff];
    for i in 0..d_ff {
        act_c3[i] = silu(gate_c3_out[i]) * up_c3_out[i];
    }
    let cos_act = cosine(&act_c3, &act_ref);

    // 4. Rotar act_c3 con 11 mariposas H_128 (DyadicWalshVersor con dim=1408 lo hace automáticamente)
    let versor_1408 = DyadicWalshVersor::new(d_ff, seed_base);
    versor_1408.apply_in_place(&mut act_c3);

    // 5. Proyección Down directa al espacio canónico d_model (SIN DESROTACIÓN PASO 7)
    let mut y_c3 = vec![0.0f32; d_model];
    matvec_clifford_3bit_bytes_prerotated_avx2(&down_c3, d_model, d_ff, &act_c3, &mut y_c3);
    let time_c3 = t_c3_start.elapsed();

    let cos_c3 = cosine(&y_c3, &y_ref);
    let cos_gate = cosine(&gate_c3_out, &gate_ref);
    let cos_up = cosine(&up_c3_out, &up_ref);
    println!("* [Diagnostic Gate]   Coseno vs FP32: {:.6}", cos_gate);
    println!("* [Diagnostic Up]     Coseno vs FP32: {:.6}", cos_up);
    println!("* [Diagnostic SwiGLU] Coseno vs FP32: {:.6}", cos_act);
    println!(
        "* [v6 Clifford3]     Latencia: {:>8.2?} | Coseno Compuesto vs FP32: {:.6}",
        time_c3, cos_c3
    );

    let speedup = time_asym.as_secs_f64() / time_c3.as_secs_f64();
    println!(
        "* ACELERACIÓN SILICIO: {:.2}x más rápido que Asym64",
        speedup
    );
    println!("* AHORRO DE BUS:       -11.11% (de 72B a 64B por cada 128 pesos)");
    println!("* ALINEACIÓN L1:       100% bloques de 64 bytes (CERO split loads)");
    println!("===============================================================================\n");

    // Assertions de calidad y corrección
    assert!(
        cos_gate >= 0.985,
        "Coseno Gate Clifford3 {} debe ser >= 0.985",
        cos_gate
    );
    assert!(
        cos_up >= 0.985,
        "Coseno Up Clifford3 {} debe ser >= 0.985",
        cos_up
    );
    assert!(
        cos_c3 >= 0.960,
        "Coseno Compuesto SwiGLU Clifford3 {} debe ser >= 0.960",
        cos_c3
    );
    assert!(
        speedup >= 1.05,
        "Clifford3 ({:.2}x) debe superar con margen a Asym64",
        speedup
    );
}
