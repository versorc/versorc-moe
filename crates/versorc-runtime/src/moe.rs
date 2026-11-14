//! Native Mixture-of-Experts execution straight from a GGUF mmap (Phases 0–2).
//!
//! Feature-gated behind `moe` so the dense INT4 engine is untouched. Nothing here
//! dequantizes weights to the heap: each expert is sliced out of the mapped file by
//! stride and fed to the validated CPU row-dot kernels.

use std::collections::BTreeMap;

use versorc_core::gguf::matvec::gguf_matvec_in_place;
use versorc_core::gguf::{GgufMmapTensorReader, GgufTensorInfo};

use crate::expert_tier::route_topk;

/// `getrusage(RUSAGE_SELF)` page-fault counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PageFaults {
    pub majflt: i64,
    pub minflt: i64,
}

impl PageFaults {
    pub fn delta(self, before: PageFaults) -> PageFaults {
        PageFaults {
            majflt: self.majflt - before.majflt,
            minflt: self.minflt - before.minflt,
        }
    }
}

/// Reads the process page-fault counters.
#[cfg(unix)]
pub fn page_faults() -> PageFaults {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if rc != 0 {
        return PageFaults::default();
    }
    PageFaults {
        majflt: ru.ru_majflt as i64,
        minflt: ru.ru_minflt as i64,
    }
}

#[cfg(not(unix))]
pub fn page_faults() -> PageFaults {
    PageFaults::default()
}

/// Marks a mapped range `MADV_RANDOM`: expert banks are accessed sparsely (10 of 512
/// banks per layer), so sequential read-ahead would drag in neighbours that are never
/// evaluated and evict the attention/KV pages we do want.
#[cfg(unix)]
pub fn madvise_random(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    // madvise requires a page-aligned start: round down and extend the length so the
    // requested range is still fully covered.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let page = if page == 0 { 4096 } else { page };
    let addr = bytes.as_ptr() as usize;
    let start = addr & !(page - 1);
    let len = addr + bytes.len() - start;
    let rc = unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_RANDOM) };
    if rc != 0 {
        return Err(format!(
            "madvise(MADV_RANDOM) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn madvise_random(_bytes: &[u8]) -> Result<(), String> {
    Ok(())
}

/// Starts asynchronous readahead for a mapped range (`MADV_WILLNEED`).
///
/// The pages land in the page cache but are not mapped into this process yet, so the
/// later touch is a *minor* fault instead of a *major* one — which is exactly the
/// counter this optimisation is judged on.
#[cfg(unix)]
pub fn madvise_willneed(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let page = if page == 0 { 4096 } else { page };
    let addr = bytes.as_ptr() as usize;
    let start = addr & !(page - 1);
    let len = addr + bytes.len() - start;
    let rc = unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_WILLNEED) };
    if rc != 0 {
        return Err(format!(
            "madvise(MADV_WILLNEED) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn madvise_willneed(_bytes: &[u8]) -> Result<(), String> {
    Ok(())
}

/// Locks a mapped range into RAM. Bounded by `RLIMIT_MEMLOCK`, which is 8 MB on this
/// host (soft and hard), so this succeeds only for small ranges — the caller records
/// how much it actually got rather than assuming it worked.
#[cfg(unix)]
pub fn mlock_bytes(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let page = if page == 0 { 4096 } else { page };
    let addr = bytes.as_ptr() as usize;
    let start = addr & !(page - 1);
    let len = addr + bytes.len() - start;
    let rc = unsafe { libc::mlock(start as *const libc::c_void, len) };
    if rc != 0 {
        return Err(format!(
            "mlock failed (RLIMIT_MEMLOCK): {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn mlock_bytes(_bytes: &[u8]) -> Result<(), String> {
    Ok(())
}

/// Reads one byte per page so the range is faulted into RAM.
pub fn touch_pages(bytes: &[u8]) -> u64 {
    let mut acc = 0u64;
    let mut i = 0;
    while i < bytes.len() {
        acc = acc.wrapping_add(bytes[i] as u64);
        i += 4096;
    }
    std::hint::black_box(acc);
    bytes.len() as u64
}

/// Shape of the MoE block for one model, taken from its GGUF metadata.
#[derive(Debug, Clone, Copy)]
pub struct MoeShape {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub d_ff_expert: usize,
    pub has_shared_expert: bool,
}

impl MoeShape {
    /// Reads the MoE block shape from a GGUF header. Returns `None` for dense models.
    pub fn from_reader(reader: &GgufMmapTensorReader) -> Option<MoeShape> {
        let arch = reader.get_architecture()?;
        let meta = |k: &str| {
            reader
                .get_u32_meta(&format!("{}.{}", arch, k))
                .map(|v| v as usize)
        };
        let n_experts = meta("expert_count")?;
        if n_experts == 0 {
            return None;
        }
        Some(MoeShape {
            n_layers: meta("block_count")?,
            d_model: meta("embedding_length")?,
            n_experts,
            top_k: meta("expert_used_count")?,
            d_ff_expert: meta("expert_feed_forward_length")?,
            has_shared_expert: meta("expert_shared_feed_forward_length").unwrap_or(0) > 0,
        })
    }

    fn bank_name(&self, layer: usize, which: &str) -> String {
        format!("blk.{}.ffn_{}_exps.weight", layer, which)
    }
}

/// One evaluated MoE layer.
#[derive(Debug, Clone)]
pub struct MoeLayerResult {
    /// Layer output, `d_model` wide, including the shared expert.
    pub out: Vec<f32>,
    /// Selected experts and their normalised weights, in descending weight order.
    pub experts: Vec<(usize, f32)>,
    /// Raw router probabilities over all experts, for parity checks.
    pub router_logits: Vec<f32>,
    pub faults: PageFaults,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Builds a 2-D tensor descriptor for expert `e` inside a stacked bank.
///
/// The bank's own `dims` are `(in, out, n_experts)`; the per-expert matrix is the
/// first two entries, and the byte range is `len / n_experts` wide starting at
/// `e * per`.
pub fn expert_view<'a>(
    reader: &'a GgufMmapTensorReader,
    name: &str,
    expert: usize,
) -> Result<(GgufTensorInfo, &'a [u8]), String> {
    let info = reader
        .tensors
        .get(name)
        .ok_or_else(|| format!("{}: tensor not found", name))?;
    if info.dims.len() < 3 {
        return Err(format!("{}: expected 3 dims, got {:?}", name, info.dims));
    }
    let raw = reader
        .get_tensor_data(name)
        .ok_or_else(|| format!("{}: no mmap data", name))?;
    let n_experts = info.dims[2] as usize;
    if expert >= n_experts {
        return Err(format!("{}: expert {} >= {}", name, expert, n_experts));
    }
    let per = raw.len() / n_experts;
    let view = GgufTensorInfo {
        name: format!("{}#{}", name, expert),
        n_dims: 2,
        dims: vec![info.dims[0], info.dims[1]],
        tensor_type: info.tensor_type,
        offset: info.offset + (expert * per) as u64,
        size_bytes: per,
    };
    Ok((view, &raw[expert * per..(expert + 1) * per]))
}

/// Single expert: `down(SiLU(gate(x)) * up(x))`, written into `acc` scaled by `w`.
pub fn accumulate_expert(
    reader: &GgufMmapTensorReader,
    shape: &MoeShape,
    layer: usize,
    expert: usize,
    x: &[f32],
    w: f32,
    acc: &mut [f32],
) -> Result<(), String> {
    let mut gate = vec![0.0f32; shape.d_ff_expert];
    let mut up = vec![0.0f32; shape.d_ff_expert];
    let mut act = vec![0.0f32; shape.d_ff_expert];
    let mut out = vec![0.0f32; shape.d_model];
    accumulate_expert_scratch(
        reader, shape, layer, expert, x, w, &mut gate, &mut up, &mut act, &mut out, acc,
    )
}

/// Zero-allocation expert execution using pre-allocated workspace slices.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_expert_scratch(
    reader: &GgufMmapTensorReader,
    shape: &MoeShape,
    layer: usize,
    expert: usize,
    x: &[f32],
    w: f32,
    gate: &mut [f32],
    up: &mut [f32],
    act: &mut [f32],
    out: &mut [f32],
    acc: &mut [f32],
) -> Result<(), String> {
    let (g_info, g_bytes) = expert_view(reader, &shape.bank_name(layer, "gate"), expert)?;
    let (u_info, u_bytes) = expert_view(reader, &shape.bank_name(layer, "up"), expert)?;
    let (d_info, d_bytes) = expert_view(reader, &shape.bank_name(layer, "down"), expert)?;

    let n_ff = shape.d_ff_expert;
    let d = shape.d_model;
    if g_info.dims != vec![d as u64, n_ff as u64] {
        return Err(format!(
            "layer {} gate bank dims {:?} != [{}, {}]",
            layer, g_info.dims, d, n_ff
        ));
    }
    if d_info.dims != vec![n_ff as u64, d as u64] {
        return Err(format!(
            "layer {} down bank dims {:?} != [{}, {}]",
            layer, d_info.dims, n_ff, d
        ));
    }

    debug_assert!(
        gate.len() >= n_ff
            && up.len() >= n_ff
            && act.len() >= n_ff
            && out.len() >= d
            && acc.len() >= d
    );

    let gate_slice = &mut gate[..n_ff];
    let up_slice = &mut up[..n_ff];
    let act_slice = &mut act[..n_ff];
    let out_slice = &mut out[..d];

    gguf_matvec_in_place(&g_info, g_bytes, x, gate_slice, None)?;
    gguf_matvec_in_place(&u_info, u_bytes, x, up_slice, None)?;

    for i in 0..n_ff {
        act_slice[i] = silu(gate_slice[i]) * up_slice[i];
    }

    gguf_matvec_in_place(&d_info, d_bytes, act_slice, out_slice, None)?;
    for i in 0..d {
        acc[i] += w * out_slice[i];
    }
    Ok(())
}

/// Always-on shared expert of a `qwen3next`-style block (a plain 2-D FFN).
fn accumulate_shared_expert(
    reader: &GgufMmapTensorReader,
    shape: &MoeShape,
    layer: usize,
    x: &[f32],
    acc: &mut [f32],
) -> Result<(), String> {
    let name = |w: &str| format!("blk.{}.ffn_{}_shexp.weight", layer, w);
    let get = |w: &str| -> Result<(GgufTensorInfo, &[u8]), String> {
        let n = name(w);
        let info = reader
            .tensors
            .get(&n)
            .ok_or_else(|| format!("{}: not found", n))?
            .clone();
        let raw = reader
            .get_tensor_data(&n)
            .ok_or_else(|| format!("{}: no mmap data", n))?;
        Ok((info, raw))
    };
    let (g_info, g_raw) = get("gate")?;
    let (u_info, u_raw) = get("up")?;
    let (d_info, d_raw) = get("down")?;

    let n_ff = g_info.dims[1] as usize;
    let d = shape.d_model;
    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    gguf_matvec_in_place(&g_info, g_raw, x, &mut gate, None)?;
    gguf_matvec_in_place(&u_info, u_raw, x, &mut up, None)?;

    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }
    let mut out = vec![0.0f32; d];
    gguf_matvec_in_place(&d_info, d_raw, &act, &mut out, None)?;
    for i in 0..d {
        acc[i] += out[i];
    }
    Ok(())
}

/// Runs the MoE half of one layer: router → top-k experts → weighted sum → shared expert.
///
/// Only the `top_k` selected experts are ever touched, so the weight traffic per token
/// is `top_k * 3 * d_model * d_ff_expert` values instead of `n_experts` times that.
pub fn moe_ffn(
    reader: &GgufMmapTensorReader,
    shape: &MoeShape,
    layer: usize,
    x: &[f32],
) -> Result<MoeLayerResult, String> {
    if layer >= shape.n_layers {
        return Err(format!("layer {} >= {}", layer, shape.n_layers));
    }
    if x.len() != shape.d_model {
        return Err(format!(
            "x has {} values, expected {}",
            x.len(),
            shape.d_model
        ));
    }

    let router_name = format!("blk.{}.ffn_gate_inp.weight", layer);
    let router_info = reader
        .tensors
        .get(&router_name)
        .ok_or_else(|| format!("{}: router not found", router_name))?;
    if router_info.tensor_type != 0 {
        return Err(format!(
            "{}: router must be F32 for the native path, got type {}",
            router_name, router_info.tensor_type
        ));
    }
    let router_raw = reader
        .get_tensor_data(&router_name)
        .ok_or_else(|| format!("{}: no mmap data", router_name))?;
    let rows: &[f32] = unsafe {
        std::slice::from_raw_parts(
            router_raw.as_ptr() as *const f32,
            shape.n_experts * shape.d_model,
        )
    };

    let router_logits: Vec<f32> = (0..shape.n_experts)
        .map(|e| {
            let r = &rows[e * shape.d_model..(e + 1) * shape.d_model];
            r.iter().zip(x).map(|(w, v)| w * v).sum()
        })
        .collect();

    let selected = route_topk(rows, shape.n_experts, shape.d_model, x, shape.top_k)?;

    let before = page_faults();
    let mut acc = vec![0.0f32; shape.d_model];
    for &(expert, w) in &selected {
        accumulate_expert(reader, shape, layer, expert, x, w, &mut acc)?;
    }
    if shape.has_shared_expert {
        accumulate_shared_expert(reader, shape, layer, x, &mut acc)?;
    }
    let faults = page_faults().delta(before);

    Ok(MoeLayerResult {
        out: acc,
        experts: selected,
        router_logits,
        faults,
    })
}

/// Applies `MADV_RANDOM` to every expert bank of every layer, returning the number of
/// ranges accepted by the kernel.
pub fn madvise_expert_banks(
    reader: &GgufMmapTensorReader,
    shape: &MoeShape,
) -> Result<usize, String> {
    let mut ok = 0usize;
    for layer in 0..shape.n_layers {
        for which in ["gate", "up", "down"] {
            let name = shape.bank_name(layer, which);
            if let Some(raw) = reader.get_tensor_data(&name) {
                madvise_random(raw)?;
                ok += 1;
            }
        }
    }
    Ok(ok)
}

/// Per-token MoE decode trace: latency and page faults, for Gate 2 telemetry.
#[derive(Debug, Default, Clone)]
pub struct MoeTokenTrace {
    pub per_layer_faults: BTreeMap<usize, PageFaults>,
    pub experts_per_layer: BTreeMap<usize, Vec<usize>>,
    pub elapsed_us: f64,
}
