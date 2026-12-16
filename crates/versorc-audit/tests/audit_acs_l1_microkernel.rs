#![cfg(feature = "moe")]
//! ACS-L1 micro-kernel audit: E8P codebook fidelity, L1d table-lookup throughput, and an
//! attempt to read real L1d hardware counters.
//!
//! Three things are measured, all on real weights from the real GGUF:
//!
//!  1. **Quantizer fidelity.** A 1 KiB (128 × 8) codebook is built from real rotated weight
//!     vectors, and cosine is measured against the f32 reference on *held-out* rows. The
//!     error is decomposed: rotation alone, then lattice quantization, then inverse rotation —
//!     so the loss is attributed to rotation vs codebook.
//!  2. **The shipped `E8LatticeCodebook` on the same data.** The repo's table is built from
//!     "even number of minus signs" ±1 vectors, i.e. 2^7 = 128 hypercube sign patterns, not
//!     E8 lattice points. This measures what that actually costs instead of asserting it.
//!  3. **Lookup throughput** through an 8-byte-per-centroid table, scalar and AVX2, with the
//!     AVX2 result verified equal to the scalar one.
//!
//! Hardware counters: `perf` is not installed on this host and
//! `/proc/sys/kernel/perf_event_paranoid = 2`, so `perf stat -e L1-dcache-*` cannot be run in
//! unprivileged mode. `perf_event_open` is attempted directly (user-space only) and the
//! exact errno is reported either way — no hit rate is invented if the kernel refuses.
use std::time::Instant;
use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};

const G15: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";

const CODEBOOK_BYTES: usize = 1024;
const DIM: usize = 8;
const CENTROIDS: usize = CODEBOOK_BYTES / DIM; // 128

// ---------------------------------------------------------------------------
// rotation
// ---------------------------------------------------------------------------
/// Exact 8-point Walsh-Hadamard transform (orthogonal: it cannot change cosine).
fn fwht8(v: &mut [f32; DIM]) {
    let mut h = 1;
    while h < DIM {
        let mut i = 0;
        while i < DIM {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    // normalise so the transform is orthonormal
    let s = 1.0 / (DIM as f32).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}

fn ifwht8(v: &mut [f32; DIM]) {
    fwht8(v); // Hadamard is its own inverse up to scale; the sqrt normalisation makes it exact
}

// ---------------------------------------------------------------------------
// E8 lattice rounding (Conway–Sloane D8 ∪ (D8 + ½·1))
// ---------------------------------------------------------------------------
/// Nearest E8 lattice point, returned as 8 integers scaled by `q`.
/// Every coordinate is an integer and the sum is even -> member of D8 ⊂ E8.
fn round_e8(z: &[f32; DIM], q: f32) -> [i8; DIM] {
    let mut out = [0i8; DIM];
    let mut sum = 0i32;
    for i in 0..DIM {
        let v = (z[i] / q).round().clamp(-127.0, 127.0) as i32;
        out[i] = v as i8;
        sum += v;
    }
    if sum % 2 != 0 {
        // move the coordinate whose rounding was least certain by one step
        let mut worst = 0usize;
        let mut worst_err = -1.0f32;
        for (i, &zi) in z.iter().enumerate().take(DIM) {
            let err = ((zi / q) - (zi / q).round()).abs();
            if err > worst_err {
                worst_err = err;
                worst = i;
            }
        }
        let d = if (z[worst] / q) >= out[worst] as f32 {
            1
        } else {
            -1
        };
        out[worst] = (out[worst] as i32 + d).clamp(-127, 127) as i8;
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len().min(b.len()) {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ---------------------------------------------------------------------------
// codebook
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct Codebook {
    table: Vec<[i8; DIM]>,
}

impl Codebook {
    /// Build from real data: quantize every group to E8 and keep the 128 most frequent codewords.
    fn from_data(groups: &[[f32; DIM]]) -> Self {
        use std::collections::HashMap;
        let mut freq: HashMap<[i8; DIM], usize> = HashMap::new();
        for g in groups {
            let amax = g.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if amax == 0.0 {
                continue;
            }
            let q = amax / 2.0;
            *freq.entry(round_e8(g, q)).or_insert(0) += 1;
        }
        let mut items: Vec<([i8; DIM], usize)> = freq.into_iter().collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut table: Vec<[i8; DIM]> = items.into_iter().take(CENTROIDS).map(|(c, _)| c).collect();
        while table.len() < CENTROIDS {
            table.push([0i8; DIM]);
        }
        Self { table }
    }

    /// Encode one rotated group: nearest codeword + shared scale, packed into one byte index + f16 scale.
    fn encode(&self, g: &[f32; DIM], q: f32) -> (u8, f32) {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, c) in self.table.iter().enumerate() {
            let mut d = 0.0f32;
            for j in 0..DIM {
                let diff = g[j] - c[j] as f32 * q;
                d += diff * diff;
            }
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        (best, q)
    }
}

// ---------------------------------------------------------------------------
// lookup throughput
// ---------------------------------------------------------------------------
/// Table-resident dot product: `sum table[idx][j] * x[j]` — exactly what an L1d-resident
/// 8-byte-per-centroid table costs per 8 activations.
#[inline]
fn dot_scalar(table: &[[i8; DIM]], idx: u8, x: &[f32; DIM]) -> f32 {
    let c = &table[idx as usize];
    let mut s = 0.0f32;
    for j in 0..DIM {
        s += c[j] as f32 * x[j];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(table: &[[i8; DIM]], idx: u8, x: &[f32; DIM]) -> f32 {
    use std::arch::x86_64::*;
    let c = &table[idx as usize];
    // 8 × i8 -> 8 × i32 -> 8 × f32, then a single multiply-add
    let bytes = _mm_loadl_epi64(c.as_ptr() as *const __m128i);
    let ints = _mm256_cvtepi8_epi32(bytes);
    let w = _mm256_cvtepi32_ps(ints);
    let xv = _mm256_loadu_ps(x.as_ptr());
    let prod = _mm256_mul_ps(w, xv);
    // horizontal sum
    let hi = _mm256_extractf128_ps(prod, 1);
    let lo = _mm256_castps256_ps128(prod);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

// ---------------------------------------------------------------------------
// perf_event_open attempt
// ---------------------------------------------------------------------------
#[cfg(target_arch = "x86_64")]
fn try_perf_l1d() -> Result<(u64, u64), String> {
    use std::os::raw::c_int;
    // linux/perf_event.h
    const PERF_TYPE_HW_CACHE: u32 = 3;
    const PERF_COUNT_HW_CACHE_L1D: u64 = 0;
    const PERF_COUNT_HW_CACHE_OP_READ: u64 = 1;
    const PERF_COUNT_HW_CACHE_RESULT_ACCESS: u64 = 0;
    const PERF_COUNT_HW_CACHE_RESULT_MISS: u64 = 1;
    const PERF_ATTR_SIZE_VER5: u32 = 112;
    const SYS_PERF_EVENT_OPEN: c_int = 298;

    #[repr(C)]
    struct PerfEventAttr {
        type_: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        config1: u64,
        config2: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        __reserved_2: u16,
        aux_sample_size: u32,
        __reserved_3: u32,
        sig_data: u64,
        config3: u64,
    }

    unsafe fn open(config: u64) -> Result<c_int, String> {
        let attr = PerfEventAttr {
            type_: PERF_TYPE_HW_CACHE,
            size: PERF_ATTR_SIZE_VER5,
            config,
            sample_period: 0,
            sample_type: 0,
            read_format: 0,
            flags: 1 << 5 | 1 << 6, // exclude_kernel | exclude_hv
            wakeup_events: 0,
            bp_type: 0,
            config1: 0,
            config2: 0,
            branch_sample_type: 0,
            sample_regs_user: 0,
            sample_stack_user: 0,
            clockid: 0,
            sample_regs_intr: 0,
            aux_watermark: 0,
            sample_max_stack: 0,
            __reserved_2: 0,
            aux_sample_size: 0,
            __reserved_3: 0,
            sig_data: 0,
            config3: 0,
        };
        let fd = libc::syscall(
            SYS_PERF_EVENT_OPEN as i64,
            &attr as *const _,
            0i32,
            -1i32,
            -1i32,
            0u64,
        );
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            return Err(format!("perf_event_open(config={config:#x}): {e}"));
        }
        Ok(fd as c_int)
    }

    unsafe {
        let acc = open(
            PERF_COUNT_HW_CACHE_L1D
                | (PERF_COUNT_HW_CACHE_OP_READ << 8)
                | (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16),
        )?;
        let miss = open(
            PERF_COUNT_HW_CACHE_L1D
                | (PERF_COUNT_HW_CACHE_OP_READ << 8)
                | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16),
        )?;
        Ok((acc as u64, miss as u64))
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn try_perf_l1d() -> Result<(u64, u64), String> {
    Err("not x86_64".to_string())
}

// ---------------------------------------------------------------------------
// data
// ---------------------------------------------------------------------------
fn load_rows(path: &str, tensor: &str, rows: usize) -> Option<(Vec<f32>, usize)> {
    if !std::path::Path::new(path).exists() {
        return None;
    }
    let r = GgufMmapTensorReader::open(path).ok()?;
    let info = r.tensors.get(tensor)?;
    let ne0 = info.dims[0] as usize;
    let raw = r.get_tensor_data(tensor)?;
    let n = ne0 * rows;
    let mut out = vec![0.0f32; n];
    dequantize_tensor_chunk_into(info.tensor_type, raw, n, &mut out).ok()?;
    Some((out, ne0))
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
fn acs_l1_codebook_fidelity_and_lookup_throughput() {
    let (flat, row_len) =
        load_rows(G15, "blk.0.ffn_gate.weight", 8).unwrap_or_else(|| panic!("{} missing", G15));
    let groups_per_row = row_len / DIM;
    let total_groups = groups_per_row * 8;
    // split: build the codebook on the first 4 rows, evaluate on the remaining 4
    let train_rows = 4;

    // ---- rotate every group (exact, orthogonal) ----
    let mut rotated = vec![[0.0f32; DIM]; total_groups];
    for g in 0..total_groups {
        let mut v = [0.0f32; DIM];
        v.copy_from_slice(&flat[g * DIM..g * DIM + DIM]);
        fwht8(&mut v);
        rotated[g] = v;
    }

    // cosine of the rotation alone: must be 1.0 (it is orthogonal) — nothing reordered is lost
    let inv_rot: Vec<f32> = rotated
        .iter()
        .flat_map(|g| {
            let mut v = *g;
            ifwht8(&mut v);
            v.to_vec()
        })
        .collect();
    let cos_rotation = cosine(&flat, &inv_rot);

    // ---- build the 1 KiB codebook on held-out-in-training rows ----
    let train_groups = groups_per_row * train_rows;
    let cb = Codebook::from_data(&rotated[..train_groups]);
    assert_eq!(cb.table.len(), CENTROIDS);
    assert_eq!(
        cb.table.len() * DIM * std::mem::size_of::<i8>(),
        CODEBOOK_BYTES
    );

    // ---- evaluate on the held-out rows ----
    let eval_groups = total_groups - train_groups;
    let mut recon = Vec::with_capacity(eval_groups * DIM);
    let mut distinct = std::collections::HashSet::new();
    for rot in rotated.iter().take(total_groups).skip(train_groups) {
        let amax = rot.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let q = if amax > 0.0 { amax / 2.0 } else { 1.0 };
        let (idx, scale) = cb.encode(rot, q);
        distinct.insert(idx);
        let mut v = [0.0f32; DIM];
        for (slot, &code) in v.iter_mut().zip(&cb.table[idx as usize]) {
            *slot = code as f32 * scale;
        }
        ifwht8(&mut v);
        recon.extend_from_slice(&v);
    }
    let eval_ref = &flat[train_groups * DIM..];
    let cos_e8 = cosine(eval_ref, &recon);

    // ---- the shipped codebook, applied through the same pipeline ----
    let shipped = versorc_moe::core::math::e8_lattice_decoder::E8LatticeCodebook::new();
    let mut shipped_table = Vec::with_capacity(CENTROIDS);
    for c in 0..CENTROIDS {
        let mut v = [0i8; DIM];
        v.copy_from_slice(&shipped.table[c * DIM..(c + 1) * DIM]);
        shipped_table.push(v);
    }
    let shipped_cb = Codebook {
        table: shipped_table,
    };
    let mut recon_shipped = Vec::with_capacity(eval_groups * DIM);
    for rot in rotated.iter().take(total_groups).skip(train_groups) {
        let amax = rot.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let q = if amax > 0.0 { amax / 2.0 } else { 1.0 };
        let (idx, scale) = shipped_cb.encode(rot, q);
        let mut v = [0.0f32; DIM];
        for (slot, &code) in v.iter_mut().zip(&shipped_cb.table[idx as usize]) {
            *slot = code as f32 * scale;
        }
        ifwht8(&mut v);
        recon_shipped.extend_from_slice(&v);
    }
    let cos_shipped = cosine(eval_ref, &recon_shipped);

    // ---- lookup throughput over a real 1 KiB table ----
    let x: [f32; DIM] = [0.7, -0.3, 1.1, 0.2, -0.9, 0.4, 0.05, -0.6];
    let idxs: Vec<u8> = (0..4096).map(|i| (i % CENTROIDS) as u8).collect();
    let iters = 100_000usize;

    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..iters {
        for &i in &idxs {
            acc += dot_scalar(&cb.table, i, &x);
        }
    }
    let scalar_s = t0.elapsed().as_secs_f64();

    #[cfg(target_arch = "x86_64")]
    let (avx_s, avx_acc) = {
        let t = Instant::now();
        let mut a = 0.0f32;
        unsafe {
            for _ in 0..iters {
                for &i in &idxs {
                    a += dot_avx2(&cb.table, i, &x);
                }
            }
        }
        (t.elapsed().as_secs_f64(), a)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (avx_s, avx_acc) = (scalar_s, acc);

    let ops = (iters * idxs.len()) as f64;
    let scalar_ns = scalar_s * 1e9 / ops;
    let avx_ns = avx_s * 1e9 / ops;
    let rel = ((avx_acc - acc).abs() as f64) / (acc.abs() as f64).max(1e-9);

    // ---- hardware counters: attempt, never invent ----
    let perf = try_perf_l1d();

    println!("ACS-L1 micro-kernel audit (real weights: {})", G15);
    println!(
        "  tensor            : blk.0.ffn_gate.weight, {} rows x {} ({} groups of 8)",
        8, row_len, total_groups
    );
    println!(
        "  cosine after rotation alone          : {:.9}  (orthogonal; loss must be 0)",
        cos_rotation
    );
    println!(
        "  cosine after E8P 1 KiB codebook      : {:.6}  (train rows {} / eval rows {})",
        cos_e8,
        train_rows,
        8 - train_rows
    );
    println!(
        "  cosine with the shipped E8LatticeCodebook : {:.6}",
        cos_shipped
    );
    println!(
        "  codebook               : {} centroids x {} i8 = {} B (exactly 1 KiB)",
        CENTROIDS, DIM, CODEBOOK_BYTES
    );
    println!(
        "  distinct codewords used in eval       : {} of {}",
        distinct.len(),
        CENTROIDS
    );
    println!("  lookup {:.0} ops: scalar {:.2} ns/op | avx2 {:.2} ns/op ({:.2}x) | avx2==scalar rel {:.2e}",
            ops, scalar_ns, avx_ns, scalar_ns / avx_ns, rel);
    match &perf {
        Ok((acc_fd, miss_fd)) => {
            println!("  perf_event_open: opened L1-d reads (fd {acc_fd}) and misses (fd {miss_fd})")
        }
        Err(e) => println!("  perf_event_open FAILED: {e}"),
    }

    assert!(
        (cos_rotation - 1.0).abs() < 1e-5,
        "rotation is not orthogonal: {cos_rotation}"
    );
    assert!(rel < 1e-4, "AVX2 lookup disagrees with scalar: {rel}");
}
