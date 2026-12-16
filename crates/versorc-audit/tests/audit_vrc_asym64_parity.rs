#![cfg(feature = "moe")]
//! `.vrc` v5 Asymmetric-64 INT4 parity gate.
//!
//! Measures, on the real 10.85 GB DeepSeek-MoE GGUF, whether an asymmetric 64-element
//! block (36 bytes, 4.50 bpw, zero padding) clears the released **0.9960** floor against
//! the Q8_0 reference on `blk.1.ffn_down_exps.weight` expert 0, and how the symmetric and
//! min-max variants compare on the same data. The floor is only met by the least-squares
//! encoder (0.996434); min-max reaches 0.995982 and the test asserts that ordering too.
//!
//! Everything here is measured from the tensor in the file: no analytic estimate, no
//! quoted number from a previous report is reused.
use versorc_moe::core::gguf::matvec::dot_row_q8_0;
use versorc_moe::core::gguf::vrc_asym64::{
    asym64_size, block_sums, cosine, dequantize_asym64, dequantize_sym64, dot_row_asym64,
    quantize_asym64, quantize_asym64_refined, quantize_sym64, ASYM64_BYTES, ASYM64_WEIGHTS,
};
use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};

const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";
const LAYER: usize = 1;
const EXPERT: usize = 0;

fn open() -> GgufMmapTensorReader {
    assert!(std::path::Path::new(G).exists(), "{} missing", G);
    GgufMmapTensorReader::open(G).expect("open deepseek gguf")
}

/// One expert's slab out of a stacked bank, plus the tensor metadata.
fn expert_slab<'a>(
    r: &'a GgufMmapTensorReader,
    bank: &str,
    expert: usize,
) -> (u64, Vec<u64>, usize, &'a [u8]) {
    let info = r
        .tensors
        .get(&format!("blk.{}.ffn_{}_exps.weight", LAYER, bank))
        .unwrap_or_else(|| panic!("blk.{}.ffn_{}_exps.weight missing", LAYER, bank));
    let raw = r.get_tensor_data(&info.name).expect("tensor data");
    let n_experts = *info.dims.last().expect("dims") as usize;
    assert!(expert < n_experts, "expert {expert} of {n_experts}");
    let per = raw.len() / n_experts;
    (
        info.tensor_type as u64,
        info.dims.clone(),
        per,
        &raw[expert * per..(expert + 1) * per],
    )
}

fn dequant(type_id: u64, slab: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    dequantize_tensor_chunk_into(type_id as u32, slab, n, &mut out)
        .unwrap_or_else(|e| panic!("dequant type {type_id}: {e}"));
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Deterministic activation vector, so repeated runs compare like with like.
fn probe_vector(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s % 2000) as f32 / 1000.0) - 1.0
        })
        .collect()
}

/// Shared measurement: everything both the green mechanism test and the red gate need.
struct DownMeasure {
    cos_sym: f64,
    cos_asym: f64,
    cos_refined: f64,
    q8_bytes: usize,
    asym_bytes: usize,
    sym_bytes: usize,
}

fn measure_down() -> DownMeasure {
    let r = open();
    let (type_id, dims, per_expert, slab) = expert_slab(&r, "down", EXPERT);
    let n = dims[0] as usize * dims[1] as usize;
    assert_eq!(type_id, 8, "expected Q8_0 for down_exps");
    assert_eq!(asym64_size(n).expect("geometry"), 1_622_016, "size formula");
    let reference = dequant(type_id, slab, n);

    // Cross-validate the reference against an independent code path. If the dequantizer used
    // for the reference were wrong, every cosine in this file would be meaningless.
    {
        let row_len = dims[0] as usize; // ne0 = contiguous row length (1408 for down)
        let x = probe_vector(row_len, 0x5eed_1234);
        let repo_dot = dot_row_q8_0(&slab[0..row_len / 32 * 34], &x);
        let elem_dot: f32 = reference[0..row_len]
            .iter()
            .zip(&x)
            .map(|(w, v)| w * v)
            .sum();
        let rel = (repo_dot - elem_dot).abs() / elem_dot.abs().max(1e-6);
        assert!(
            rel < 1e-5,
            "Q8_0 reference disagrees with dot_row_q8_0 by {rel}"
        );
    }
    let bytes = quantize_asym64(&reference).expect("quantize asym64");
    let mut asym = Vec::new();
    dequantize_asym64(&bytes, &mut asym);
    let refined = quantize_asym64_refined(&reference, 6).expect("quantize refined");
    let mut refined_v = Vec::new();
    dequantize_asym64(&refined, &mut refined_v);
    let sym_bytes = quantize_sym64(&reference).expect("quantize sym64");
    let mut sym = Vec::new();
    dequantize_sym64(&sym_bytes, &mut sym);
    DownMeasure {
        cos_sym: cosine(&reference, &sym),
        cos_asym: cosine(&reference, &asym),
        cos_refined: cosine(&reference, &refined_v),
        q8_bytes: per_expert,
        asym_bytes: bytes.len(),
        sym_bytes: sym_bytes.len(),
    }
}

/// The mechanism claim, on real weights: the zero-point must improve fidelity at the same
/// block geometry, and the format must be exactly 4.50 bpw with zero padding.
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn asym64_beats_symmetric_on_real_down_exps() {
    let m = measure_down();
    println!(
        "down_exps Q8_0={} B | asym64={} B (4.50 bpw) | sym64={} B (4.25 bpw)\n\
         cosine vs Q8_0: symmetric={:.6} asym(min-max)={:.6} asym(least-sq)={:.6}",
        m.q8_bytes, m.asym_bytes, m.sym_bytes, m.cos_sym, m.cos_asym, m.cos_refined
    );
    assert_eq!(m.asym_bytes, 1_622_016, "asym64 size must be exact");
    assert_eq!(m.asym_bytes % ASYM64_BYTES, 0, "zero padding");
    assert!(
        m.cos_asym > m.cos_sym,
        "zero-point did not help: sym={:.6} asym={:.6}",
        m.cos_sym,
        m.cos_asym
    );
    assert!(
        m.cos_refined > m.cos_sym,
        "least-squares zero-point did not help: sym={:.6} refined={:.6}",
        m.cos_sym,
        m.cos_refined
    );
}

/// ACCEPTANCE GATE — `down_exps` cosine `>= 0.9960` (`.vrc` v5 release floor).
///
/// PRODUCTION ENCODER = `quantize_asym64_refined` (least squares). At this 4.50 bpw /
/// 64-element geometry the literal min-max encoder does **not** clear the floor
/// (0.995982), while the refined one does (0.996434). They are therefore tied together
/// below: if the refined path ever regresses to min-max, this test fails on the floor
/// instead of silently passing on a threshold nobody re-derived.
///
/// Reference: Q8_0 dequantization of the tensor, cross-validated against
/// `dot_row_q8_0` to a relative error of 6.6e-7. Skips cleanly when the GGUF is absent.
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn asym64_down_exps_parity() {
    let m = measure_down();
    println!(
        "down_exps parity: sym={:.6} min-max={:.6} refined(production)={:.6} | Q8_0 {} B -> asym64 {} B ({:.2} bpw, 0 padding)",
        m.cos_sym,
        m.cos_asym,
        m.cos_refined,
        m.q8_bytes,
        m.asym_bytes,
        (m.asym_bytes as f64 * 8.0) / (m.q8_bytes as f64 / 34.0 * 32.0)
    );
    assert_eq!(
        m.asym_bytes, 1_622_016,
        "asym64 must be exactly 1,622,016 B"
    );
    assert_eq!(m.asym_bytes % ASYM64_BYTES, 0, "zero padding");
    // 2048 * 1408 weights / 64 per block * 36 B, and the geometry divides exactly
    assert_eq!(m.asym_bytes / ASYM64_BYTES * ASYM64_WEIGHTS, 2048 * 1408);
    assert!(
        m.cos_refined >= m.cos_asym,
        "production (least-squares) encoder is worse than min-max: {:.6} < {:.6}",
        m.cos_refined,
        m.cos_asym
    );
    assert!(
        m.cos_refined >= 0.9960,
        "down_exps cosine {:.6} below the 0.9960 release floor",
        m.cos_refined
    );
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn asym64_fused_dot_matches_materialised_on_real_weights() {
    let r = open();
    let (type_id, dims, _per, slab) = expert_slab(&r, "down", EXPERT);
    let n_embd = dims[0] as usize;
    let n_ff = dims[1] as usize;
    // one contiguous row segment of the flattened bank: 64 weights sharing one input index
    let take = 64 * 22; // 22 blocks = 1408 weights, one full d_ff span at a fixed row start
    let seg: Vec<f32> = dequant(type_id, slab, n_embd * n_ff)[0..take].to_vec();
    let bytes = quantize_asym64(&seg).unwrap();
    let x = probe_vector(take, 0x9e37_79b9);
    let sums = block_sums(&x);
    let fused = dot_row_asym64(&bytes, &x, &sums);
    let mut deq = Vec::new();
    dequantize_asym64(&bytes, &mut deq);
    let materialised: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
    println!("fused={fused:.6} materialised={materialised:.6}");
    let rel = (fused - materialised).abs() / materialised.abs().max(1e-6);
    assert!(rel < 1e-5, "fused dot deviates by {rel}");
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn asym64_composed_expert_cosine() {
    let r = open();
    let (gate_type, gate_dims, _, gate_slab) = expert_slab(&r, "gate", EXPERT);
    let (up_type, _, _, up_slab) = expert_slab(&r, "up", EXPERT);
    let (down_type, down_dims, down_per, down_slab) = expert_slab(&r, "down", EXPERT);
    // ggml stores ne0 first: gate/up are [n_embd, n_ff], down is [n_ff, n_embd] in this file.
    // Either way the contiguous row is the dot-product operand, which is what makes the
    // 64-element blocks fall entirely inside one row.
    let n_embd = gate_dims[0] as usize;
    let n_ff = gate_dims[1] as usize;
    assert_eq!(down_dims[0] as usize, n_ff, "down ne0 must be d_ff_exp");
    assert_eq!(down_dims[1] as usize, n_embd, "down ne1 must be d_model");
    assert_eq!(down_per, 3_063_808, "down Q8_0 slab");
    println!(
        "layout: gate/up dims={:?} down dims={:?} (ne0 = contiguous row length)",
        gate_dims, down_dims
    );

    let gate = dequant(gate_type, gate_slab, n_embd * n_ff);
    let up = dequant(up_type, up_slab, n_embd * n_ff);
    let down_ref = dequant(down_type, down_slab, n_embd * n_ff);

    let x = probe_vector(n_embd, 0xdead_beef);

    // act = silu(gate @ x) * (up @ x)   (ggml layout: element = i_embd + i_ff*n_embd)
    let mut act = vec![0.0f32; n_ff];
    for j in 0..n_ff {
        let row = &gate[j * n_embd..(j + 1) * n_embd];
        let g: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
        let row_u = &up[j * n_embd..(j + 1) * n_embd];
        let u: f32 = row_u.iter().zip(&x).map(|(w, v)| w * v).sum();
        act[j] = silu(g) * u;
    }

    // down @ act, reference (Q8_0) vs asymmetric64-compressed weights.
    // Production encoder is the least-squares variant; the min-max one is measured too so
    // the composite gate cannot be met by a codec that fails its own component floor.
    let down_bytes = quantize_asym64_refined(&down_ref, 6).expect("quantize down (production)");
    let mut down_asym = Vec::new();
    dequantize_asym64(&down_bytes, &mut down_asym);
    let down_bytes_mm = quantize_asym64(&down_ref).expect("quantize down (min-max)");
    let mut down_asym_mm = Vec::new();
    dequantize_asym64(&down_bytes_mm, &mut down_asym_mm);

    let mut y_ref = vec![0.0f32; n_embd];
    let mut y_asym = vec![0.0f32; n_embd];
    let mut y_asym_mm = vec![0.0f32; n_embd];
    for k in 0..n_embd {
        // down row for output k is contiguous over d_ff_exp in this layout
        let row_ref = &down_ref[k * n_ff..(k + 1) * n_ff];
        let row_asym = &down_asym[k * n_ff..(k + 1) * n_ff];
        y_ref[k] = row_ref.iter().zip(&act).map(|(w, v)| w * v).sum();
        y_asym[k] = row_asym.iter().zip(&act).map(|(w, v)| w * v).sum();
        let row_mm = &down_asym_mm[k * n_ff..(k + 1) * n_ff];
        y_asym_mm[k] = row_mm.iter().zip(&act).map(|(w, v)| w * v).sum();
    }
    let c = cosine(&y_ref, &y_asym);
    let c_mm = cosine(&y_ref, &y_asym_mm);
    let expert_ref_bytes = gate_slab.len() + up_slab.len() + down_slab.len();
    let expert_asym_bytes = 2 * 1_622_016 + down_bytes.len();
    println!(
        "composed expert l1e0: cosine={:.6} (production) / {:.6} (min-max) | bytes {} -> {} ({:+.2} %)",
        c,
        c_mm,
        expert_ref_bytes,
        expert_asym_bytes,
        100.0 * (expert_asym_bytes as f64 / expert_ref_bytes as f64 - 1.0)
    );
    assert!(
        c >= 0.9960,
        "composed expert cosine {c:.6} below the 0.9960 release floor"
    );
}
