// ============================================================================
// VERSORC-AUDIT: SILICON CRUCIBLE — Pareto ablation harness
// License: Apache-2.0
//
// Decides, with measured numbers, whether the compression stack beats dense
// Q4_K on a real transformer FFN layer. Axes: effective bits read per weight,
// fidelity vs an f64 FP32 reference, and real silicon time (RDTSC cycles).
//
// Everything here REUSES the production code paths:
//   * GGUF loading ......... versorc_core::gguf::{GgufMmapTensorReader, dequantize_tensor_chunk_into}
//   * Q4_K reference kernel  versorc_core::gguf::matvec::gguf_matvec_in_place
//   * E8 lattice codec ..... versorc_core::math::e8_lattice_decoder::E8LatticeCodebook
//   * IP-RHT rotation ...... versorc_core::math::ip_rht::IpRht
//   * DualRotor / Clifford . versorc_core::clifford::CliffordBinarizedMatrix
//   * W_ridge .............. versorc_compiler::AnalyticRidgeSolver
//   * ARX-NCO / PUF ........ versorc_arx_hash::FrequencyModulatedPuf
//   * attention + RMSNorm .. versorc_runtime::{GqaAttentionLayer, rms_norm, KvCache, RoPeTable}
//
// Nothing above is reimplemented here. The only new code is the measurement
// scaffolding (encoding wrappers, metrics, timing, reporting) and the E8
// block framing, which the repo did not have as a standalone encoder.
// ============================================================================

pub mod kernels;
pub mod model;

use std::fmt::Write as _;

// ----------------------------------------------------------------------------
// Deterministic configuration
// ----------------------------------------------------------------------------

/// Every stochastic decision in this harness derives from this seed (ChaCha8).
pub const MASTER_SEED: u64 = 0x0C0F_FEE0_1234_5678;
/// ChaCha8 seed used when the real activation capture is unavailable.
pub const SYNTHETIC_INPUT_SEED: u64 = 0x0C0F_FEE0_C0FF_EE00;
/// IP-RHT rotation seed (must match the production container seed family).
pub const ROTATION_SEED: u64 = 0x5645_5253_4F52_4331;
/// Held-out vectors used for ALL reported metrics.
pub const HELDOUT_VECTORS: usize = 128;
/// Calibration vectors (W_ridge fitting, any learned component).
pub const CALIBRATION_VECTORS: usize = 128;
/// Neuron cluster granularity, matching the compiler default.
pub const CLUSTER_SIZE: usize = 256;

// ----------------------------------------------------------------------------
// Metrics
// ----------------------------------------------------------------------------

/// Fidelity of one candidate against the f64 FP32 reference on the same input.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fidelity {
    /// Cosine similarity, mean over vectors.
    pub cosine: f64,
    /// ‖ŷ − y‖₂ / ‖y‖₂, mean over vectors.
    pub rel_l2: f64,
    /// ‖ŷ‖₂ / ‖y‖₂, mean over vectors.
    pub amplitude: f64,
    /// Worst per-vector cosine.
    pub min_cosine: f64,
}

impl Fidelity {
    /// Aggregates per-vector fidelity. All reductions are in f64 in vector order
    /// (no parallel reduction, no reordering) so results are bit-reproducible.
    pub fn aggregate(samples: &[(f64, f64, f64)]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let n = samples.len() as f64;
        let mut cos = 0.0f64;
        let mut rel = 0.0f64;
        let mut amp = 0.0f64;
        let mut min_cos = f64::MAX;
        for &(c, r, a) in samples {
            cos += c;
            rel += r;
            amp += a;
            if c < min_cos {
                min_cos = c;
            }
        }
        Self {
            cosine: cos / n,
            rel_l2: rel / n,
            amplitude: amp / n,
            min_cosine: min_cos,
        }
    }
}

/// Single-vector fidelity against `reference`.
pub fn vector_fidelity(reference: &[f32], candidate: &[f32]) -> (f64, f64, f64) {
    debug_assert_eq!(reference.len(), candidate.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff_sq = 0.0f64;
    for i in 0..reference.len() {
        let a = reference[i] as f64;
        let b = candidate[i] as f64;
        dot += a * b;
        na += a * a;
        nb += b * b;
        let d = b - a;
        diff_sq += d * d;
    }
    let na = na.max(1e-30).sqrt();
    let nb = nb.max(1e-30).sqrt();
    let cosine = dot / (na * nb);
    let rel_l2 = diff_sq.max(0.0).sqrt() / na;
    let amplitude = nb / na;
    (cosine, rel_l2, amplitude)
}

/// Excess kurtosis (Fisher, normal == 0) of a flattened weight block.
pub fn excess_kurtosis(values: &[f32]) -> f64 {
    let n = values.len() as f64;
    if n < 4.0 {
        return 0.0;
    }
    let mut mean = 0.0f64;
    for &v in values {
        mean += v as f64;
    }
    mean /= n;
    let mut m2 = 0.0f64;
    let mut m4 = 0.0f64;
    for &v in values {
        let d = v as f64 - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    if m2 <= 1e-30 {
        return 0.0;
    }
    m4 / (m2 * m2) - 3.0
}

/// Spearman rank correlation with average ranks for ties. Deterministic:
/// ties are broken by index order before ranking, and the reduction is serial.
pub fn spearman(scores_a: &[f64], scores_b: &[f64]) -> f64 {
    assert_eq!(scores_a.len(), scores_b.len());
    let n = scores_a.len();
    if n < 3 {
        return 0.0;
    }
    let ra = ranks(scores_a);
    let rb = ranks(scores_b);
    let mut d2 = 0.0f64;
    for i in 0..n {
        let d = ra[i] - rb[i];
        d2 += d * d;
    }
    let nf = n as f64;
    1.0 - (6.0 * d2) / (nf * (nf * nf - 1.0))
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    // Stable sort by (value, index) so equal scores resolve deterministically.
    idx.sort_by(|&i, &j| {
        v[i].partial_cmp(&v[j])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    let mut out = vec![0.0f64; v.len()];
    for (rank, &i) in idx.iter().enumerate() {
        out[i] = rank as f64 + 1.0;
    }
    out
}

/// Recall@k of the top-k truth set by the scorer's top-k.
pub fn recall_at_k(truth: &[usize], scored: &[f64], k: usize) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let mut idx: Vec<usize> = (0..scored.len()).collect();
    idx.sort_by(|&i, &j| {
        scored[j]
            .partial_cmp(&scored[i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    let top = k.min(idx.len());
    let mut hits = 0usize;
    for &t in truth {
        if idx[..top].contains(&t) {
            hits += 1;
        }
    }
    hits as f64 / truth.len() as f64
}

// ----------------------------------------------------------------------------
// Timing
// ----------------------------------------------------------------------------

/// Serialising read of the time-stamp counter.
#[inline(always)]
pub fn rdtscp() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut aux: u32 = 0;
        core::arch::x86_64::__rdtscp(&mut aux)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Compiler barrier so the measured work cannot be optimised away.
#[inline(always)]
pub fn black_box<T>(v: T) -> T {
    std::hint::black_box(v)
}

/// Calibrates the TSC against the monotonic clock. Returns Hz.
pub fn calibrate_tsc_hz() -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let c0 = rdtscp();
        while t0.elapsed().as_millis() < 20 {
            std::hint::spin_loop();
        }
        let c1 = rdtscp();
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 {
            let hz = (c1.wrapping_sub(c0)) as f64 / secs;
            if hz > 0.0 && hz < best {
                best = hz;
            }
        }
    }
    best
}

/// Latency distribution of one measured kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Latency {
    pub median_cycles: f64,
    pub p5_cycles: f64,
    pub p95_cycles: f64,
    pub min_cycles: f64,
    pub median_us: f64,
}

impl Latency {
    pub fn from_samples(mut cycles: Vec<u64>, tsc_hz: f64) -> Self {
        if cycles.is_empty() {
            return Self::default();
        }
        cycles.sort_unstable();
        let pick = |q: f64| -> f64 {
            let idx = ((cycles.len() - 1) as f64 * q).round() as usize;
            cycles[idx.min(cycles.len() - 1)] as f64
        };
        let median = pick(0.5);
        Self {
            median_cycles: median,
            p5_cycles: pick(0.05),
            p95_cycles: pick(0.95),
            min_cycles: cycles[0] as f64,
            median_us: if tsc_hz > 0.0 {
                median * 1e6 / tsc_hz
            } else {
                0.0
            },
        }
    }
}

/// Pins the calling thread to one physical core so the latency half is stable.
/// Returns the core actually pinned to, or None if pinning was refused.
pub fn pin_to_core(core: usize) -> Option<usize> {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core % libc::CPU_SETSIZE as usize, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc == 0 {
            return Some(core);
        }
        // Fall back to core 0 explicitly rather than silently running unpinned.
        let rc0 = libc::sched_setaffinity(
            0,
            std::mem::size_of::<libc::cpu_set_t>(),
            {
                let mut s2: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut s2);
                libc::CPU_SET(0, &mut s2);
                &s2
            },
        );
        if rc0 == 0 {
            Some(0)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = core;
        None
    }
}

/// Cache-thrashing buffer (32 MiB) used to evict the weights between "cold"
/// iterations. Sized well beyond the 1 MiB L2 of a Zen-class core.
pub struct FlushBuffer(Vec<u8>);

impl FlushBuffer {
    pub fn new() -> Self {
        Self(vec![0u8; 32 * 1024 * 1024])
    }

    /// Touches every cache line so the next iteration starts from DRAM.
    #[inline(never)]
    pub fn flush(&mut self) {
        let mut acc = 0u8;
        let mut i = 0usize;
        while i < self.0.len() {
            self.0[i] = self.0[i].wrapping_add(1);
            acc = acc.wrapping_add(self.0[i]);
            i += 64;
        }
        black_box(acc);
    }
}

impl Default for FlushBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Measures `f` with warm-up, then `iterations` serialised RDTSC samples.
pub fn measure<F: FnMut()>(
    f: &mut F,
    warmup: usize,
    iterations: usize,
    flush: Option<&mut FlushBuffer>,
    tsc_hz: f64,
) -> Latency {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iterations);
    match flush {
        Some(buf) => {
            for _ in 0..iterations {
                buf.flush();
                let t0 = rdtscp();
                f();
                let t1 = rdtscp();
                samples.push(t1.wrapping_sub(t0));
            }
        }
        None => {
            for _ in 0..iterations {
                let t0 = rdtscp();
                f();
                let t1 = rdtscp();
                samples.push(t1.wrapping_sub(t0));
            }
        }
    }
    Latency::from_samples(samples, tsc_hz)
}

// ----------------------------------------------------------------------------
// Report
// ----------------------------------------------------------------------------

/// One measured configuration on the Pareto surface.
#[derive(Debug, Clone)]
pub struct ParetoPoint {
    pub step: u8,
    pub name: String,
    pub bpw_effective: f64,
    pub cosine: f64,
    pub rel_l2: f64,
    pub amplitude: f64,
    pub median_us: f64,
    pub median_cycles: f64,
    pub note: String,
}

/// Verdict for one hypothesis.
#[derive(Debug, Clone)]
pub struct Verdict {
    pub id: String,
    pub status: &'static str,
    pub statement: String,
    pub evidence: String,
}

pub fn write_reports(
    dir: &std::path::Path,
    points: &[ParetoPoint],
    verdicts: &[Verdict],
    tables: &[(String, Vec<Vec<String>>)],
    environment: &[(String, String)],
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;

    // ---- JSON (hand-rolled: no serde_json dependency in this crate) ----
    let mut json = String::from("{\n");
    json.push_str("  \"environment\": {\n");
    for (i, (k, v)) in environment.iter().enumerate() {
        let comma = if i + 1 == environment.len() { "" } else { "," };
        let _ = writeln!(json, "    {}: {},{}", jstr(k), jstr(v), comma);
    }
    json.push_str("  },\n  \"points\": [\n");
    for (i, p) in points.iter().enumerate() {
        let comma = if i + 1 == points.len() { "" } else { "," };
        let _ = writeln!(
            json,
            "    {{\"step\": {}, \"name\": {}, \"bpw_effective\": {:.6}, \"cosine\": {:.6}, \
             \"rel_l2\": {:.6}, \"amplitude\": {:.6}, \"median_us\": {:.4}, \
             \"median_cycles\": {:.1}, \"note\": {}}}{}",
            p.step,
            jstr(&p.name),
            p.bpw_effective,
            p.cosine,
            p.rel_l2,
            p.amplitude,
            p.median_us,
            p.median_cycles,
            jstr(&p.note),
            comma
        );
    }
    json.push_str("  ],\n  \"verdicts\": [\n");
    for (i, v) in verdicts.iter().enumerate() {
        let comma = if i + 1 == verdicts.len() { "" } else { "," };
        let _ = writeln!(
            json,
            "    {{\"id\": {}, \"status\": {}, \"statement\": {}, \"evidence\": {}}}{}",
            jstr(&v.id),
            jstr(v.status),
            jstr(&v.statement),
            jstr(&v.evidence),
            comma
        );
    }
    json.push_str("  ],\n  \"tables\": {\n");
    for (ti, (name, rows)) in tables.iter().enumerate() {
        let tcomma = if ti + 1 == tables.len() { "" } else { "," };
        let _ = writeln!(json, "    {}: [", jstr(name));
        for (ri, row) in rows.iter().enumerate() {
            let rcomma = if ri + 1 == rows.len() { "" } else { "," };
            let cells: Vec<String> = row.iter().map(|c| jstr(c)).collect();
            let _ = writeln!(json, "      [{}]{}", cells.join(", "), rcomma);
        }
        let _ = writeln!(json, "    ]{}", tcomma);
    }
    json.push_str("  }\n}\n");
    std::fs::write(dir.join("results.json"), json)?;

    // ---- Markdown ----
    let mut md = String::new();
    md.push_str("# Silicon Crucible — Pareto ablation\n\n## Environment\n\n");
    for (k, v) in environment {
        let _ = writeln!(md, "- **{}**: {}", k, v);
    }
    md.push_str("\n## Measured points\n\n");
    md.push_str("| step | configuration | bpw | cosine | rel-L2 | amplitude | median µs | median cycles | note |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---|\n");
    for p in points {
        let _ = writeln!(
            md,
            "| {} | {} | {:.3} | {:.4} | {:.4} | {:.4} | {:.2} | {:.0} | {} |",
            p.step,
            p.name,
            p.bpw_effective,
            p.cosine,
            p.rel_l2,
            p.amplitude,
            p.median_us,
            p.median_cycles,
            p.note
        );
    }
    for (name, rows) in tables {
        let _ = writeln!(md, "\n## {}\n", name);
        for (ri, row) in rows.iter().enumerate() {
            let _ = writeln!(md, "| {} |", row.join(" | "));
            if ri == 0 {
                let sep: Vec<&str> = row.iter().map(|_| "---").collect();
                let _ = writeln!(md, "| {} |", sep.join(" | "));
            }
        }
    }
    md.push_str("\n## Verdicts\n\n");
    for v in verdicts {
        let _ = writeln!(
            md,
            "### {} — **{}**\n\n{}\n\nEvidence: {}\n",
            v.id, v.status, v.statement, v.evidence
        );
    }
    std::fs::write(dir.join("results.md"), md)?;
    Ok(())
}

fn jstr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Collects the non-dominated set across (bpw ↓, cosine ↑, latency ↓).
pub fn pareto_front(points: &[ParetoPoint]) -> Vec<String> {
    let mut front = Vec::new();
    for (i, a) in points.iter().enumerate() {
        let mut dominated = false;
        for (j, b) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            let no_worse = b.bpw_effective <= a.bpw_effective
                && b.cosine >= a.cosine
                && b.median_us <= a.median_us;
            let strictly_better = b.bpw_effective < a.bpw_effective
                || b.cosine > a.cosine
                || b.median_us < a.median_us;
            if no_worse && strictly_better {
                dominated = true;
                break;
            }
        }
        if !dominated {
            front.push(a.name.clone());
        }
    }
    front
}
