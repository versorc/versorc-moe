// ============================================================================
// DIAGNOSTIC — (1) sub-stage autopsy of the dense FFN layer,
//               (2) 100%-INT4 hot stratum ceiling on real weights.
//
// Every number comes from release-mode execution on this host. Nothing here
// fabricates data: the ceiling test loads layer `L` from a real GGUF, rotates
// and quantises it with the production codecs, and compares against a dense
// f64-accumulated reference computed from the same weights.
// ============================================================================

use std::time::Instant;

use versorc_moe::core::gguf::{dequantize_tensor_chunk_into, GgufMmapTensorReader};
use versorc_moe::core::hal::vulkan::VulkanInt4Executor;
use versorc_moe::core::math::ip_rht::IpRht;
use versorc_moe::core::quant::{
    int8_dot_blocks, quantize_activation_blocks, quantize_int4_rows, saxpy_i8_to_f32, ACT_BLOCK,
};
use versorc_moe::core::vrc::{HOT_BLOCK_MAGIC, HOT_HEADER_BYTES, HOT_LAYOUT_INT4};
use versorc_moe::runtime::{DeviceTarget, VrcRuntimeEngine};

fn arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

pub fn run_cli(kind: &str, args: &[String]) -> Result<(), String> {
    match kind {
        "autopsy" => {
            let vrc = arg(args, "--vrc").ok_or("autopsy requires --vrc <container.vrc>")?;
            let device = arg(args, "--device").unwrap_or("cpu");
            let iters: usize = arg(args, "--iters")
                .unwrap_or("3")
                .parse()
                .map_err(|e| format!("--iters: {}", e))?;
            println!("{}", autopsy(vrc, device, iters)?);
            Ok(())
        }
        "profile-dispatch" => {
            let vrc =
                arg(args, "--vrc").ok_or("profile-dispatch requires --vrc <container.vrc>")?;
            let device = arg(args, "--device").unwrap_or("igpu");
            let layers = arg(args, "--layers").unwrap_or("0..27");
            let iters: usize = arg(args, "--iters").unwrap_or("10").parse().unwrap_or(10);
            println!("{}", profile_dispatch(vrc, device, layers, iters)?);
            Ok(())
        }
        "ceiling" => {
            let gguf = arg(args, "--gguf").ok_or("ceiling requires --gguf <model.gguf>")?;
            let layer: usize = arg(args, "--layer").unwrap_or("0").parse().unwrap_or(0);
            let iters: usize = arg(args, "--iters").unwrap_or("20").parse().unwrap_or(20);
            let device = arg(args, "--device").unwrap_or("auto");
            println!("{}", ceiling(gguf, layer, iters, device)?);
            Ok(())
        }
        other => Err(format!("unknown diagnostic '{}'", other)),
    }
}

// ---------------------------------------------------------------------------
// 1. Sub-stage autopsy
// ---------------------------------------------------------------------------

pub fn autopsy(vrc: &str, device: &str, iters: usize) -> Result<String, String> {
    let mut engine = VrcRuntimeEngine::open(vrc).map_err(|e| e.to_string())?;
    engine.set_device_target(DeviceTarget::from_str(device)?)?;
    engine.set_substage_profiling(true);
    engine.reset_substage_profile();

    let d = engine.d_model();
    let n_layers = engine.total_layers();
    // Fixed unit-RMS stimulus: FFN cost is data-independent (no data-dependent
    // branches in the dense path), so a deterministic vector measures the same
    // work as a captured activation.
    let x: Vec<f32> = (0..d)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i as f32) * 0.0037).cos() * 0.25)
        .collect();
    let mut y = vec![0.0f32; d];

    // Warm-up (page in weights, size caches, calibrate TSC).
    for l in 0..n_layers {
        engine.forward_layer_profiled(l, &x, &mut y)?;
    }
    engine.reset_substage_profile();

    let t0 = Instant::now();
    for _ in 0..iters {
        for l in 0..n_layers {
            engine.forward_layer_profiled(l, &x, &mut y)?;
        }
    }
    let wall_us = t0.elapsed().as_secs_f64() * 1e6;

    let calls = (n_layers * iters) as f64;
    let p = engine.last_substage.scaled(calls);
    let gpu = engine.int4_gpu_active();
    let gpu_name = engine.active_gpu_name().unwrap_or("<none>").to_string();

    let parts = [
        ("t_ip_rht (rotation)", p.ip_rht_us),
        ("t_act_quant (INT8 blocks)", p.act_quant_us),
        (
            "t_router (ridge + hash + prefetch)",
            p.router_us + p.prefetch_us,
        ),
        (
            if gpu {
                "t_hot_gpu (INT4 dispatch)"
            } else {
                "t_hot_cpu (INT4 AVX2)"
            },
            p.hot_cpu_us + p.hot_gpu_us,
        ),
        ("  . gpu copy_in", p.gpu_copy_in_us),
        ("  . gpu submit (driver call)", p.gpu_submit_us),
        ("  . gpu host wait (fence)", p.gpu_host_wait_us),
        ("  . gpu copy_out+accum", p.gpu_copy_out_us),
        ("t_cold_gate_up (2-bit decode+dot)", p.cold_gate_up_us),
        ("t_cold_silu_mul", p.cold_silu_mul_us),
        ("t_cold_down (INT4 saxpy)", p.cold_down_us),
    ];
    let accounted: f64 = p.router_us
        + p.prefetch_us
        + p.ip_rht_us
        + p.act_quant_us
        + p.hot_cpu_us
        + p.hot_gpu_us
        + p.cold_gate_up_us
        + p.cold_silu_mul_us
        + p.cold_down_us;

    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("COMMAND 1.1 — SUB-STAGE AUTOPSY (per layer, mean of ");
    out.push_str(&format!("{} calls)\n", calls));
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!("container   : {}\n", vrc));
    out.push_str(&format!(
        "device      : {} ({})\n",
        gpu_name,
        if gpu {
            "INT4 GPU hot stratum"
        } else {
            "CPU AVX2"
        }
    ));
    out.push_str(&format!(
        "layers      : {} | d_model {} | TSC {:.3} GHz\n",
        n_layers,
        d,
        engine.tsc_ghz()
    ));
    out.push_str(&format!(
        "wall clock  : {:.1} us total | {:.1} us/layer (uninstrumented roll-up)\n\n",
        wall_us,
        wall_us / calls
    ));
    out.push_str(&format!(
        "{:<38} {:>12} {:>9}\n",
        "sub-stage", "us/layer", "% layer"
    ));
    out.push_str(&format!("{}\n", "-".repeat(62)));
    for (name, us) in parts {
        let pct = if p.total_us > 0.0 {
            us / p.total_us * 100.0
        } else {
            0.0
        };
        out.push_str(&format!("{:<38} {:>12.1} {:>8.1}%\n", name, us, pct));
    }
    out.push_str(&format!("{}\n", "-".repeat(62)));
    out.push_str(&format!(
        "{:<38} {:>12.1} {:>8.1}%\n",
        "measured layer total",
        p.total_us,
        if p.total_us > 0.0 { 100.0 } else { 0.0 }
    ));
    let unacc = p.total_us - accounted;
    out.push_str(&format!(
        "{:<38} {:>12.1} {:>8.1}%\n",
        "unaccounted (residual/branch)",
        unacc,
        if p.total_us > 0.0 {
            unacc / p.total_us * 100.0
        } else {
            0.0
        }
    ));
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. 100 % INT4 ceiling — no container format change needed, one layer at a time
// ---------------------------------------------------------------------------

struct Matrix {
    data: Vec<f32>,
}

fn load_matrix(
    reader: &GgufMmapTensorReader,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Matrix, String> {
    let info = reader
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {}", name))?;
    let raw = reader
        .get_tensor_data(name)
        .ok_or_else(|| format!("unmapped tensor {}", name))?;
    let bytes_per_row = raw.len() / rows;
    let mut data = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_tensor_chunk_into(
            info.tensor_type,
            &raw[r * bytes_per_row..(r + 1) * bytes_per_row],
            cols,
            &mut data[r * cols..(r + 1) * cols],
        )
        .map_err(|e| format!("dequantising {} row {}: {}", name, r, e))?;
    }
    Ok(Matrix { data })
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.max(1e-30).sqrt() * nb.max(1e-30).sqrt())
}

/// Packs a 100 %-hot HOT8 INT4 block: header + 3*n interleaved scale arrays +
/// gate/up/down nibble rows (each d_model/2 bytes).
#[allow(clippy::too_many_arguments)]
fn pack_hot_int4(
    d_model: usize,
    n_hot: usize,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    sg: &[f32],
    su: &[f32],
    sd: &[f32],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(HOT_HEADER_BYTES + 12 * n_hot + 3 * n_hot * (d_model / 2));
    buf.extend_from_slice(&HOT_BLOCK_MAGIC.to_le_bytes());
    buf.extend_from_slice(&(n_hot as u32).to_le_bytes());
    buf.extend_from_slice(&(d_model as u32).to_le_bytes());
    buf.extend_from_slice(&HOT_LAYOUT_INT4.to_le_bytes());
    buf.resize(HOT_HEADER_BYTES, 0);
    for s in sg.iter().chain(su.iter()).chain(sd.iter()) {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf.extend_from_slice(gate);
    buf.extend_from_slice(up);
    buf.extend_from_slice(down);
    buf
}

pub fn ceiling(gguf: &str, layer: usize, iters: usize, device: &str) -> Result<String, String> {
    let reader = GgufMmapTensorReader::open(gguf).map_err(|e| e.to_string())?;
    let arch = reader
        .get_architecture()
        .unwrap_or_else(|| "qwen2".to_string());
    let d_model = reader
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .ok_or("missing embedding_length")? as usize;
    let d_ff = reader
        .get_u32_meta(&format!("{}.feed_forward_length", arch))
        .ok_or("missing feed_forward_length")? as usize;
    if !d_model.is_multiple_of(2) {
        return Err(format!(
            "d_model {} is odd; INT4 hot blocks need even",
            d_model
        ));
    }

    let gate = load_matrix(
        &reader,
        &format!("blk.{}.ffn_gate.weight", layer),
        d_ff,
        d_model,
    )?;
    let up = load_matrix(
        &reader,
        &format!("blk.{}.ffn_up.weight", layer),
        d_ff,
        d_model,
    )?;
    // down_proj is [d_model, d_ff] in GGUF; the hot block stores its transpose as
    // n_hot rows of length d_model (one column per neuron).
    let down_raw = load_matrix(
        &reader,
        &format!("blk.{}.ffn_down.weight", layer),
        d_model,
        d_ff,
    )?;
    let mut down_t = vec![0.0f32; d_ff * d_model];
    for j in 0..d_model {
        for i in 0..d_ff {
            down_t[i * d_model + j] = down_raw.data[j * d_ff + i];
        }
    }

    // ---- real IP-RHT rotation, same seed the compiler uses ----
    let rht = IpRht::new(d_model, versorc_moe::core::vrc::VRC_ROTATION_SEED);
    let mut rot_tmp = vec![0.0f32; d_model];
    let mut rotate_rows = |m: &mut [f32], rows: usize, cols: usize| {
        for r in 0..rows {
            rht.forward(&m[r * cols..(r + 1) * cols], &mut rot_tmp);
            m[r * cols..(r + 1) * cols].copy_from_slice(&rot_tmp);
        }
    };
    let mut gate_r = gate.data.clone();
    let mut up_r = up.data.clone();
    rotate_rows(&mut gate_r, d_ff, d_model);
    rotate_rows(&mut up_r, d_ff, d_model);

    // ---- 100 % INT4, per-row scales (production codec) ----
    let (g_nib, g_s) = quantize_int4_rows(&gate_r, d_ff, d_model);
    let (u_nib, u_s) = quantize_int4_rows(&up_r, d_ff, d_model);
    let (d_nib, d_s) = quantize_int4_rows(&down_t, d_ff, d_model);
    let block = pack_hot_int4(d_model, d_ff, &g_nib, &u_nib, &d_nib, &g_s, &u_s, &d_s);
    let bpw = (block.len() as f64 * 8.0) / (d_ff as f64 * d_model as f64 * 3.0);

    // ---- stimulus ----
    let x_raw: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i as f32) * 0.0037).cos() * 0.25)
        .collect();
    let mut x_rot = vec![0.0f32; d_model];
    rht.forward(&x_raw, &mut x_rot);

    // ---- dense f64 reference from the ORIGINAL weights ----
    // Gate/up are computed once per neuron (O(d_ff*d_model)), then the down
    // projection is a single f64 accumulation over the same hidden vector.
    let mut h_ref = vec![0.0f64; d_ff];
    for (i, h_slot) in h_ref.iter_mut().enumerate() {
        let mut g = 0.0f64;
        let mut u = 0.0f64;
        for (k, &xk_raw) in x_raw.iter().enumerate().take(d_model) {
            let xk = xk_raw as f64;
            g += gate.data[i * d_model + k] as f64 * xk;
            u += up.data[i * d_model + k] as f64 * xk;
        }
        *h_slot = (g / (1.0 + (-g).exp())) * u;
    }
    let mut y_ref = vec![0.0f64; d_model];
    for (j, y_slot) in y_ref.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (i, &hi) in h_ref.iter().enumerate().take(d_ff) {
            acc += hi * down_raw.data[j * d_ff + i] as f64;
        }
        *y_slot = acc;
    }
    let y_ref32: Vec<f32> = y_ref.iter().map(|v| *v as f32).collect();

    // ---- CPU INT4 path (production kernels, same order as the engine) ----
    let mut x_i8 = vec![0i8; d_model];
    let mut x_scales = vec![0.0f32; d_model.div_ceil(ACT_BLOCK)];
    let mut x_sums = vec![0i32; d_model.div_ceil(ACT_BLOCK)];
    let x_blocks = quantize_activation_blocks(&x_rot, &mut x_i8, &mut x_scales, &mut x_sums);
    let avx2 = is_x86_feature_detected!("avx2");

    let mut row_i8 = vec![0i8; d_model];
    let mut y_cpu = vec![0.0f32; d_model];
    let cpu_t = Instant::now();
    for _ in 0..iters {
        y_cpu.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..d_ff {
            let off = i * (d_model / 2);
            versorc_moe::runtime::unpack_int4_row(&g_nib[off..off + d_model / 2], &mut row_i8, d_model);
            let g = unsafe {
                int8_dot_blocks(row_i8.as_ptr(), &x_i8, &x_scales, d_model, x_blocks, avx2)
            } * g_s[i];
            versorc_moe::runtime::unpack_int4_row(&u_nib[off..off + d_model / 2], &mut row_i8, d_model);
            let u = unsafe {
                int8_dot_blocks(row_i8.as_ptr(), &x_i8, &x_scales, d_model, x_blocks, avx2)
            } * u_s[i];
            let h = (g / (1.0 + (-g).exp())) * u;
            versorc_moe::runtime::unpack_int4_row(&d_nib[off..off + d_model / 2], &mut row_i8, d_model);
            unsafe {
                saxpy_i8_to_f32(h * d_s[i], row_i8.as_ptr(), &mut y_cpu, d_model);
            }
        }
    }
    let cpu_us = cpu_t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let cos_cpu = cosine(&y_ref32, &y_cpu);

    // ---- GPU INT4 dispatch ----
    let prefer_nvidia = device.eq_ignore_ascii_case("dgpu");
    let mut gpu_us = f64::NAN;
    let mut cos_gpu = f64::NAN;
    let gpu_report =
        match VulkanInt4Executor::new(d_model, &[(block.as_slice(), d_ff as u32)], prefer_nvidia) {
            Ok(mut exec) => {
                let mut y_gpu = vec![0.0f32; d_model];
                exec.execute_layer(0, &x_rot, &mut y_gpu)?; // warm-up dispatch
                let t = Instant::now();
                for _ in 0..iters {
                    exec.execute_layer(0, &x_rot, &mut y_gpu)?;
                }
                gpu_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                cos_gpu = cosine(&y_ref32, &y_gpu);
                let lt = exec.last_timings;
                format!(
                "device         : {} | copy_in {:.0} us | submit+wait {:.0} us | copy_out {:.0} us",
                exec.device_name, lt.copy_in_us, lt.submit_us, lt.copy_out_us
            )
            }
            Err(e) => format!("device         : UNAVAILABLE ({})", e),
        };

    let layers = reader
        .get_u32_meta(&format!("{}.block_count", arch))
        .unwrap_or(28) as f64;
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "COMMAND 1.2 — 100% HOT INT4 CEILING (layer {}, real weights)\n",
        layer
    ));
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!("model          : {}\n", gguf));
    out.push_str(&format!(
        "shape          : d_model {} | d_ff {} | n_hot {} (100%), n_cold 0\n",
        d_model, d_ff, d_ff
    ));
    out.push_str(&format!(
        "block size     : {} B ({:.2} bpw, header+scales included)\n",
        block.len(),
        bpw
    ));
    out.push_str(&gpu_report);
    out.push_str("\n\n");
    out.push_str(&format!(
        "{:<28} {:>12} {:>10} {:>14}\n",
        "path", "us/layer", "cosine", "proj. tok/s"
    ));
    out.push_str(&format!("{}\n", "-".repeat(68)));
    out.push_str(&format!(
        "{:<28} {:>12.1} {:>10.6} {:>14.2}\n",
        "CPU AVX2 (100% INT4)",
        cpu_us,
        cos_cpu,
        1e6 / (layers * cpu_us)
    ));
    if gpu_us.is_finite() {
        out.push_str(&format!(
            "{:<28} {:>12.1} {:>10.6} {:>14.2}\n",
            "GPU Vulkan (100% INT4)",
            gpu_us,
            cos_gpu,
            1e6 / (layers * gpu_us)
        ));
        out.push_str(&format!(
            "{:<28} {:>12.2}x\n",
            "GPU speedup vs CPU",
            cpu_us / gpu_us
        ));
    }
    out.push_str(&format!("{}\n", "-".repeat(68)));
    out.push_str(&format!(
        "projection basis: {} layers x {:.1} us = {:.1} ms/token (FFN only)",
        layers,
        cpu_us,
        layers * cpu_us / 1000.0
    ));
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. Dispatch-latency profiler (Vulkan timestamp queries + host spans)
// ---------------------------------------------------------------------------

struct DispatchRow {
    layer: usize,
    copy_in: f64,
    submit: f64,
    gpu_shader: f64,
    gpu_barrier: f64,
    host_wait: f64,
    copy_out: f64,
    query_read: f64,
    gpu_total: f64,
    ts_valid: bool,
}

impl DispatchRow {
    fn wall(&self) -> f64 {
        self.copy_in + self.submit + self.host_wait + self.copy_out + self.query_read
    }
}

pub fn profile_dispatch(
    vrc: &str,
    device: &str,
    layers: &str,
    iters: usize,
) -> Result<String, String> {
    let mut engine = VrcRuntimeEngine::open(vrc).map_err(|e| e.to_string())?;
    engine.set_device_target(DeviceTarget::from_str(device)?)?;
    if !engine.int4_gpu_active() {
        return Err(format!(
            "no INT4 GPU executor bound for device '{}'",
            device
        ));
    }
    let d = engine.d_model();
    let x: Vec<f32> = (0..d)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i as f32) * 0.0037).cos() * 0.25)
        .collect();
    let mut y = vec![0.0f32; d];

    let range = layers.trim();
    let (lo, hi) = if let Some((a, b)) = range.split_once("..") {
        (
            a.parse::<usize>()
                .map_err(|e| format!("--layers start: {}", e))?,
            b.parse::<usize>()
                .map_err(|e| format!("--layers end: {}", e))?,
        )
    } else {
        let one: usize = range.parse().map_err(|e| format!("--layers: {}", e))?;
        (one, one)
    };
    let total_layers = engine.total_layers();
    let hi = hi.min(total_layers.saturating_sub(1));
    if lo > hi {
        return Err(format!("empty layer range {}..{}", lo, hi));
    }

    let n = iters.max(1);
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("VULKAN DISPATCH ORCHESTRATION PROFILE\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!("container : {}\n", vrc));
    out.push_str(&format!(
        "device    : {}\n",
        engine.active_gpu_name().unwrap_or("<unknown>")
    ));
    out.push_str(&format!(
        "layers    : {}..{} | iters {} | d_model {}\n\n",
        lo, hi, n, d
    ));

    let mut spin_wall_per_layer = 0.0f64;
    for &blocking in &[false, true] {
        let mut rows: Vec<DispatchRow> = Vec::new();
        {
            let exec = engine.int4_executor_mut().ok_or("executor disappeared")?;
            exec.wait_blocking = blocking;
            for layer in lo..=hi {
                // warm-up dispatch (paging, pipeline residency)
                exec.execute_layer(layer, &x, &mut y)?;
                let (mut ci, mut su, mut gs, mut gb, mut hw, mut co, mut qr, mut gt) =
                    (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                let mut valid = true;
                for _ in 0..n {
                    exec.execute_layer(layer, &x, &mut y)?;
                    let t = exec.last_timings;
                    ci += t.copy_in_us;
                    su += t.submit_us;
                    hw += t.host_wait_us;
                    co += t.copy_out_us;
                    qr += t.query_read_us;
                    gs += t.gpu_shader_ns as f64 / 1000.0;
                    gb += t.gpu_barrier_ns as f64 / 1000.0;
                    gt += t.gpu_total_ns as f64 / 1000.0;
                    valid &= t.timestamp_valid;
                }
                let k = n as f64;
                rows.push(DispatchRow {
                    layer,
                    copy_in: ci / k,
                    submit: su / k,
                    gpu_shader: gs / k,
                    gpu_barrier: gb / k,
                    host_wait: hw / k,
                    copy_out: co / k,
                    query_read: qr / k,
                    gpu_total: gt / k,
                    ts_valid: valid,
                });
            }
        }

        out.push_str(&format!(
            "---- host wait: {} ----\n",
            if blocking {
                "BLOCKING vkWaitForFences"
            } else {
                "SPIN on vkGetFenceStatus"
            }
        ));
        out.push_str(&format!(
            "{:>6} {:>9} {:>9} {:>11} {:>11} {:>10} {:>9} {:>8} {:>10}\n",
            "layer",
            "copy_in",
            "submit",
            "gpu_shader",
            "gpu_barrier",
            "host_wait",
            "copy_out",
            "query",
            "wall"
        ));
        out.push_str(&format!("{}\n", "-".repeat(90)));
        for r in &rows {
            out.push_str(&format!(
                "{:>6} {:>9.1} {:>9.1} {:>11.1} {:>11.1} {:>10.1} {:>9.1} {:>8.1} {:>10.1}\n",
                r.layer,
                r.copy_in,
                r.submit,
                r.gpu_shader,
                r.gpu_barrier,
                r.host_wait,
                r.copy_out,
                r.query_read,
                r.wall()
            ));
        }
        let m = rows.len().max(1) as f64;
        let sum = |f: fn(&DispatchRow) -> f64| rows.iter().map(f).sum::<f64>() / m;
        let (ci, su, gs, gb, hw, co, qr) = (
            sum(|r| r.copy_in),
            sum(|r| r.submit),
            sum(|r| r.gpu_shader),
            sum(|r| r.gpu_barrier),
            sum(|r| r.host_wait),
            sum(|r| r.copy_out),
            sum(|r| r.query_read),
        );
        let wall = ci + su + hw + co + qr;
        if !blocking {
            spin_wall_per_layer = wall;
        }
        out.push_str(&format!("{}\n", "-".repeat(90)));
        out.push_str(&format!(
            "{:>6} {:>9.1} {:>9.1} {:>11.1} {:>11.1} {:>10.1} {:>9.1} {:>8.1} {:>10.1}\n",
            "MEAN", ci, su, gs, gb, hw, co, qr, wall
        ));
        out.push_str(&format!(
            "share of host wall time: submit {:.1}% | host_wait {:.1}% | copy_in {:.1}% | copy_out {:.1}% | query {:.1}%\n",
            su / wall * 100.0,
            hw / wall * 100.0,
            ci / wall * 100.0,
            co / wall * 100.0,
            qr / wall * 100.0
        ));
        let gt = sum(|r| r.gpu_total);
        out.push_str(&format!(
            "GPU timestamps: shader {:.0} ticks | barrier+flush {:.0} ticks | buffer total {:.0} ticks\n",
            gs * 1000.0,
            gb * 1000.0,
            gt * 1000.0
        ));
        out.push_str(&format!(
            "tick span / host wall: {:.2}  (1.0 would mean a fixed-rate counter; != 1.0 means the\n\
             timestamp clock tracks GPU DVFS and cannot be converted to wall ns on this device)\n",
            gt / wall
        ));
        if !rows.iter().all(|r| r.ts_valid) {
            out.push_str("WARNING: timestamp queries unavailable or invalid on this device; GPU columns are zero\n");
        }
        out.push('\n');
    }

    // ---- batched-submit probe -------------------------------------------------------------
    // Upper bound on what "single submit per token" can buy: the same real dispatches, on the
    // same real weights, issued from ONE vkQueueSubmit and waited for ONCE. The activations are
    // not ping-ponged, so the numbers this produces are meaningless — the timing is not.
    {
        let layer_list: Vec<usize> = (lo..=hi).collect();
        let exec = engine.int4_executor_mut().ok_or("executor disappeared")?;
        let (b_submit, b_wait) = exec.probe_batched_submit(&layer_list, iters)?;
        let n = layer_list.len() as f64;
        let per_layer_path = spin_wall_per_layer * n;
        let batched_path = b_submit + b_wait;
        out.push_str(&format!(
            "---- batched-submit probe: {} dispatches in ONE vkQueueSubmit (TIMING ONLY; activations \n\
             are not ping-ponged, so the output is numerically meaningless) ----\n\
             per-layer path : {:.1} us/layer x {} = {:.1} us per token\n\
             batched path   : submit {:.1} us + fence wait {:.1} us = {:.1} us per token\n\
             removable      : {:.1} us per token ({:.1}% of the per-layer path), {:.2}x\n\
             floor if removed: {:.1} us/layer\n",
            layer_list.len(),
            spin_wall_per_layer,
            layer_list.len(),
            per_layer_path,
            b_submit,
            b_wait,
            batched_path,
            per_layer_path - batched_path,
            (per_layer_path - batched_path) / per_layer_path * 100.0,
            per_layer_path / batched_path.max(1e-9),
            batched_path / n
        ));
    }
    out.push('\n');
    Ok(out)
}
