// ============================================================================
// AUDIT 25: HARD SILICON ROOFLINE & CODING-HARNESS BRIDGE BENCHMARK
// License: Apache-2.0
// Specification: explanations/07_verification_and_auditing/README.md
//                explanations/07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md
//
// Measures all 10 objective indicators (S1-S7 Hard Silicon + H1-H3 Harness Bridge)
// directly on physical Vulkan 1.3 GPUs, Linux hardware sensors, and real llguidance
// + KV Prefix Pool execution — ZERO synthetic mocks.
// ============================================================================

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use versorc_moe::serve::{load_configured_backend_with_dram_and_ctx, InferenceBackend};
use versorc_moe::runtime::deepseek::{DeepSeekModel, SiliconHardwareSummary};
use versorc_moe::runtime::grammar::{GrammarConstraint, GrammarEngine};
use versorc_moe::tiering::vram_full_model::SiliconTokenSample;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionProfile {
    /// 100% of active model weights resident in discrete GPU VRAM.
    ProfileAFullVram,
    /// Dual-GPU Strata v2 overflow (hot experts in dGPU VRAM + cold experts on iGPU UMA DDR5).
    ProfileBDualGpuStrata,
    /// Extreme overflow (<=30% VRAM, Solo-iGPU, CPU fallback, or NVMe Tier-3 streaming).
    ProfileCExtremeOverflow,
}

impl ExecutionProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::ProfileAFullVram => "Profile A (Full VRAM)",
            Self::ProfileBDualGpuStrata => "Profile B (Dual-GPU Strata v2)",
            Self::ProfileCExtremeOverflow => "Profile C (Extreme Overflow / Modest Silicon)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateStatus {
    Pass,
    Warn,
    Fail,
    NotApplicable,
}

impl GateStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
            Self::NotApplicable => "N/A ",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KpiGateResult {
    pub id: String,
    pub name: String,
    pub measured: String,
    pub threshold: String,
    pub status: GateStatus,
}

#[derive(Debug, Clone)]
pub struct SiliconRooflineConfig {
    pub vrc_path: PathBuf,
    pub tokens: usize,
    pub ctx_size: usize,
    pub prompt_tokens: usize,
    pub run_contention: bool,
    pub dgpu_peak_gbs_override: Option<f64>,
    pub uma_peak_gbs_override: Option<f64>,
    pub out_json: Option<PathBuf>,
}

impl Default for SiliconRooflineConfig {
    fn default() -> Self {
        Self {
            vrc_path: PathBuf::from("models/granite-3.1-3b-clifford4-dp4a.vrc"),
            tokens: 256,
            ctx_size: 4096,
            prompt_tokens: 0,
            run_contention: true,
            dgpu_peak_gbs_override: None,
            uma_peak_gbs_override: None,
            out_json: Some(PathBuf::from("audit/silicon_roofline_latest.json")),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ThermalSample {
    pub elapsed_s: f64,
    pub dgpu_gfx_mhz: Option<f64>,
    pub dgpu_mem_mhz: Option<f64>,
    pub dgpu_power_w: Option<f64>,
    pub dgpu_temp_c: Option<f64>,
    pub dgpu_throttle_mask: Option<u64>,
    pub igpu_sclk_mhz: Option<f64>,
    pub igpu_mclk_mhz: Option<f64>,
    pub igpu_busy_pct: Option<f64>,
    pub apu_power_w: Option<f64>,
    pub apu_temp_c: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiliconRooflineReport {
    pub timestamp_utc: String,
    pub model_path: String,
    pub profile: ExecutionProfile,
    pub dgpu_name: String,
    pub igpu_name: Option<String>,
    pub dgpu_peak_gbs: f64,
    pub uma_peak_gbs: f64,
    pub vram_slots: usize,
    pub total_experts: usize,
    pub vram_residency_pct: f64,
    pub partial_layers: usize,
    pub ctx_size: usize,
    pub tokens_decoded: usize,
    pub dgpu_timestamp_valid_bits: u32,
    pub igpu_timestamp_valid_bits: u32,

    // Prefill & Decode Headline
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_mean_tok_s: f64,
    pub decode_mean_itl_ms: f64,

    // S1: Bus Roofline
    pub s1a_dgpu_eff_gbs: f64,
    pub s1a_dgpu_peak_pct: f64,
    pub s1b_uma_eff_gbs: Option<f64>,
    pub s1b_uma_peak_pct: Option<f64>,
    pub nvme_tier3_reads: u64,
    pub nvme_tier3_mb: f64,
    pub nvme_tier3_mb_s: f64,

    // S2: GPU Hardware Clock & Bubble
    pub s2_dgpu_hw_mean_ms: f64,
    pub s2_igpu_hw_mean_ms: f64,
    pub s2_gpu_bubble_pct: f64,

    // S3: Dual-GPU Overlap Efficiency
    pub s3_dual_gpu_overlap_pct: Option<f64>,
    pub s3_mean_hot_moe_hw_ms: f64,
    pub s3_mean_cold_host_ms: f64,
    pub s3_mean_overlap_wall_ms: f64,
    pub s3_zero_cold_splits_merged: u64,

    // S4: Tail Latency & Cold Miss Histogram
    pub s4_itl_p50_ms: f64,
    pub s4_itl_p95_ms: f64,
    pub s4_itl_p99_ms: f64,
    pub s4_itl_p999_ms: f64,
    pub s4_p99_over_p50: f64,
    pub s4_max_cold_misses_layer: u32,
    pub s4_cold_misses_hist: Vec<u32>,

    // S5: PCIe Sync RTT, KV-Cache BW Share & Zipf Swap ROI
    pub s5a_pcie_sync_rtt_us_per_layer: Option<f64>,
    pub s5b_kv_read_mb_per_tok_mean: f64,
    pub s5b_kv_bw_share_measured_pct: f64,
    pub s5b_kv_bw_share_at_2048_pct: f64,
    pub s5b_kv_bw_share_at_4096_pct: f64,
    pub s5c_vram_hit_rate_q1_pct: f64,
    pub s5c_vram_hit_rate_q4_pct: f64,
    pub s5c_zipf_delta_pp: f64,
    pub s5c_zipf_lift_vs_static_pp: f64,
    pub s5c_zipf_swaps: u64,
    pub s5c_zipf_swap_ms: f64,
    pub s5c_zipf_thrash_evictions: u64,
    pub s5c_zipf_mmap_fallbacks: u64,

    // S6: OS Page Faults & DDR5 Contention
    pub s6a_majflt_delta: u64,
    pub s6a_minflt_delta: u64,
    pub s6a_rss_mb: f64,
    pub s6b_clean_tok_s: Option<f64>,
    pub s6b_contended_tok_s: Option<f64>,
    pub s6b_contention_drop_pct: Option<f64>,
    pub s6b_tdp_clock_drop_pct: Option<f64>,
    pub s6b_host_ddr5_drop_pct: Option<f64>,
    pub s6b_detail: Option<String>,

    // S7: Sustained Thermodynamics & Energy
    pub s7a_first_quarter_tok_s: f64,
    pub s7a_last_quarter_tok_s: f64,
    pub s7a_sustained_to_burst_ratio: f64,
    pub s7b_mean_dgpu_w: f64,
    pub s7b_mean_apu_w: f64,
    pub s7b_total_joules: f64,
    pub s7b_tok_per_joule: f64,
    pub s7b_mean_dgpu_mhz: f64,
    pub s7b_mean_igpu_mhz: f64,
    pub s7b_max_dgpu_temp_c: f64,
    pub s7b_max_apu_temp_c: f64,
    pub s7b_thermal_throttled: bool,
    pub s7_sensor_samples: usize,

    // H1-H3: Silicon <-> Harness Bridge
    pub h1_grammar_mean_us: f64,
    pub h1_grammar_p99_us: f64,
    pub h1_grammar_overhead_pct: f64,
    pub h2_turn1_prefill_ms: f64,
    pub h2_turn2_prefill_ms: f64,
    pub h2_turn2_speedup_x: f64,
    pub h2_prefix_reuse_pct: f64,
    pub h2_primary_evictions: u64,
    pub h3_time_to_valid_tool_call_ms: f64,
    pub h3_tool_tokens: usize,
    pub h3_tool_json_valid: bool,
    pub h3_tool_output_preview: String,

    // Gate Evaluation Summary
    pub gates: Vec<KpiGateResult>,
    pub passed_count: usize,
    pub warn_count: usize,
    pub fail_count: usize,
    pub na_count: usize,
}

fn infer_dgpu_peak_gbs(name: &str) -> f64 {
    if let Ok(v) = std::env::var("VERSORC_DGPU_PEAK_GBS") {
        if let Ok(parsed) = v.parse::<f64>() {
            if parsed > 0.0 {
                return parsed;
            }
        }
    }
    let lower = name.to_lowercase();
    if lower.contains("intel")
        || lower.contains("uhd")
        || lower.contains("iris")
        || lower.contains("adl-n")
        || lower.contains("radeon 680m")
        || lower.contains("radeon 780m")
        || lower.contains("radeon 880m")
        || lower.contains("radeon 890m")
        || lower.contains("llvmpipe")
        || lower.contains("lavapipe")
    {
        return infer_uma_peak_gbs();
    }
    if lower.contains("4090") && !lower.contains("laptop") {
        1008.0
    } else if lower.contains("4080") && !lower.contains("laptop") {
        716.8
    } else if lower.contains("4070") && !lower.contains("laptop") {
        504.0
    } else if lower.contains("3060") && !lower.contains("laptop") {
        360.0
    } else if lower.contains("4060") {
        272.0
    } else {
        // RTX 4050 / 3050 / 1650 / 1660 class laptop/modest GDDR6 default
        192.0
    }
}

fn infer_uma_peak_gbs() -> f64 {
    if let Ok(v) = std::env::var("VERSORC_UMA_PEAK_GBS") {
        if let Ok(parsed) = v.parse::<f64>() {
            if parsed > 0.0 {
                return parsed;
            }
        }
    }
    // Dual-channel DDR5-4800 practical iGPU UMA read ceiling (~48 GB/s; theoretical 76.8 GB/s)
    48.0
}

fn read_proc_faults() -> (u64, u64) {
    let Ok(raw) = fs::read_to_string("/proc/self/stat") else {
        return (0, 0);
    };
    let Some(rparen) = raw.rfind(')') else {
        return (0, 0);
    };
    let fields: Vec<&str> = raw[rparen + 2..].split_whitespace().collect();
    // After ')': index 0 is state (field 3), so field 10 (minflt) = index 7, field 12 (majflt) = index 9.
    let minflt = fields.get(7).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    let majflt = fields.get(9).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    (minflt, majflt)
}

fn read_proc_rss_mb() -> f64 {
    let Ok(raw) = fs::read_to_string("/proc/self/statm") else {
        return 0.0;
    };
    let pages = raw
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    (pages * page_size) as f64 / 1_048_576.0
}

fn find_drm_device_dir_by_vendor(vendor_hex: &str) -> Option<PathBuf> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        if let Ok(vendor) = fs::read_to_string(dev.join("vendor")) {
            if vendor.trim().eq_ignore_ascii_case(vendor_hex) {
                return Some(dev);
            }
        }
    }
    None
}

fn find_amdgpu_device_dir() -> Option<PathBuf> {
    find_drm_device_dir_by_vendor("0x1002")
}

fn find_intel_gpu_device_dir() -> Option<PathBuf> {
    find_drm_device_dir_by_vendor("0x8086")
}

fn read_intel_rapl_energy_uj() -> Option<u64> {
    fs::read_to_string("/sys/class/powercap/intel-rapl:0/energy_uj")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
}

fn read_intel_gpu_act_freq_mhz(dev: &Path) -> Option<f64> {
    let card_dir = dev.parent()?;
    let candidates = [
        card_dir.join("gt_act_freq_mhz"),
        card_dir.join("gt/gt0/rps_act_freq_mhz"),
        dev.join("tile0/gt0/freq0/act_freq"),
        card_dir.join("gt_cur_freq_mhz"),
        card_dir.join("gt/gt0/rps_cur_freq_mhz"),
    ];
    for path in candidates {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(mhz) = raw.trim().parse::<f64>() {
                if mhz > 0.0 {
                    return Some(mhz);
                }
            }
        }
    }
    None
}

fn parse_dpm_active_mhz(path: &Path) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    for line in raw.lines() {
        if line.contains('*') {
            for tok in line.split_whitespace() {
                let t = tok.trim_end_matches("Mhz").trim_end_matches("MHz");
                if t.len() < tok.len() {
                    if let Ok(v) = t.parse::<f64>() {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

fn sample_hardware_sensors(
    elapsed_s: f64,
    amd_dev: Option<&Path>,
    intel_dev: Option<&Path>,
    prev_rapl: &mut Option<(f64, u64)>,
) -> ThermalSample {
    let mut s = ThermalSample {
        elapsed_s,
        ..Default::default()
    };

    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = line.lines().next() {
                let parts: Vec<&str> = first.split(',').map(|p| p.trim()).collect();
                if parts.len() >= 5 {
                    s.dgpu_gfx_mhz = parts[0].parse::<f64>().ok();
                    s.dgpu_mem_mhz = parts[1].parse::<f64>().ok();
                    s.dgpu_power_w = parts[2].parse::<f64>().ok();
                    s.dgpu_temp_c = parts[3].parse::<f64>().ok();
                    let mask_str = parts[4].trim_start_matches("0x").trim_start_matches("0X");
                    s.dgpu_throttle_mask = u64::from_str_radix(mask_str, 16).ok();
                }
            }
        }
    }

    if let Some(dev) = amd_dev {
        s.igpu_busy_pct = fs::read_to_string(dev.join("gpu_busy_percent"))
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok());
        s.igpu_sclk_mhz = parse_dpm_active_mhz(&dev.join("pp_dpm_sclk"));
        s.igpu_mclk_mhz = parse_dpm_active_mhz(&dev.join("pp_dpm_mclk"));
        if let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) {
            for h in hwmons.flatten() {
                let hp = h.path();
                if s.apu_power_w.is_none() {
                    let p_raw = fs::read_to_string(hp.join("power1_average"))
                        .or_else(|_| fs::read_to_string(hp.join("power1_input")));
                    if let Ok(v) = p_raw {
                        if let Ok(uw) = v.trim().parse::<f64>() {
                            s.apu_power_w = Some(uw * 1e-6);
                        }
                    }
                }
                if s.apu_temp_c.is_none() {
                    if let Ok(v) = fs::read_to_string(hp.join("temp1_input")) {
                        if let Ok(mc) = v.trim().parse::<f64>() {
                            s.apu_temp_c = Some(mc * 1e-3);
                        }
                    }
                }
            }
        }
    }

    if let Some(dev) = intel_dev {
        if s.igpu_sclk_mhz.is_none() {
            s.igpu_sclk_mhz = read_intel_gpu_act_freq_mhz(dev);
        }
        if s.apu_temp_c.is_none() {
            if let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) {
                for h in hwmons.flatten() {
                    if let Ok(v) = fs::read_to_string(h.path().join("temp1_input")) {
                        if let Ok(mc) = v.trim().parse::<f64>() {
                            s.apu_temp_c = Some(mc * 1e-3);
                            break;
                        }
                    }
                }
            }
        }
    }

    if s.apu_power_w.is_none() {
        if let Some(cur_uj) = read_intel_rapl_energy_uj() {
            if let Some((prev_t, prev_uj)) = *prev_rapl {
                let dt = elapsed_s - prev_t;
                if dt > 0.0 && cur_uj >= prev_uj {
                    s.apu_power_w = Some(((cur_uj - prev_uj) as f64) * 1e-6 / dt);
                }
            }
            *prev_rapl = Some((elapsed_s, cur_uj));
        }
    }

    s
}

struct ThermalMonitorHandle {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<Vec<ThermalSample>>>,
}

impl ThermalMonitorHandle {
    fn start(interval_ms: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let amd_dev = find_amdgpu_device_dir();
        let intel_dev = find_intel_gpu_device_dir();
        let join = std::thread::spawn(move || {
            let t0 = Instant::now();
            let mut prev_rapl: Option<(f64, u64)> = None;
            let mut out = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                out.push(sample_hardware_sensors(
                    t0.elapsed().as_secs_f64(),
                    amd_dev.as_deref(),
                    intel_dev.as_deref(),
                    &mut prev_rapl,
                ));
                std::thread::sleep(Duration::from_millis(interval_ms));
            }
            out.push(sample_hardware_sensors(
                t0.elapsed().as_secs_f64(),
                amd_dev.as_deref(),
                intel_dev.as_deref(),
                &mut prev_rapl,
            ));
            out
        });
        Self {
            stop,
            join: Some(join),
        }
    }

    fn stop_and_collect(mut self) -> Vec<ThermalSample> {
        self.stop.store(true, Ordering::Relaxed);
        self.join
            .take()
            .and_then(|j| j.join().ok())
            .unwrap_or_default()
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn argmax_non_eos(logits: &[f32], eos_id: u32) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if i as u32 == eos_id {
            continue;
        }
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn argmax_all(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn decode_n_tokens_sustained(
    model: &mut DeepSeekModel,
    start_pos: usize,
    first_token: u32,
    n_tokens: usize,
    eos_id: u32,
) -> Result<(u32, usize, f64), String> {
    let mut cur_tok = first_token;
    let mut pos = start_pos;
    let t0 = Instant::now();
    for _ in 0..n_tokens {
        model.forward_with_logits(cur_tok, pos, true)?;
        cur_tok = argmax_non_eos(&model.logits, eos_id);
        pos += 1;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok((cur_tok, pos, elapsed_s))
}

fn eval_threshold_ge(val: f64, pass_min: f64, warn_min: f64) -> GateStatus {
    if val >= pass_min {
        GateStatus::Pass
    } else if val >= warn_min {
        GateStatus::Warn
    } else {
        GateStatus::Fail
    }
}

fn eval_threshold_le(val: f64, pass_max: f64, warn_max: f64) -> GateStatus {
    if val <= pass_max {
        GateStatus::Pass
    } else if val <= warn_max {
        GateStatus::Warn
    } else {
        GateStatus::Fail
    }
}

fn classify_profile(hw: &SiliconHardwareSummary) -> ExecutionProfile {
    if !hw.has_offloaded_experts || hw.cold_experts == 0 {
        ExecutionProfile::ProfileAFullVram
    } else {
        let pct = if hw.total_experts > 0 {
            100.0 * (hw.vram_slots as f64) / (hw.total_experts as f64)
        } else {
            0.0
        };
        if pct > 30.0 && hw.igpu_name.is_some() {
            ExecutionProfile::ProfileBDualGpuStrata
        } else {
            ExecutionProfile::ProfileCExtremeOverflow
        }
    }
}

struct ContentionBreakdown {
    clean_tok_s: f64,
    contended_tok_s: f64,
    drop_pct: f64,
    tdp_clock_drop_pct: f64,
    host_ddr5_drop_pct: f64,
    detail: String,
}

fn run_ddr5_contention_probe(
    model: &mut DeepSeekModel,
    prompt_tokens: &[u32],
    eos_id: u32,
) -> Result<ContentionBreakdown, String> {
    let probe_tokens = 64usize;

    let summarize_phase = |samples: &[SiliconTokenSample], therm: &[ThermalSample]| -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let n = samples.len().max(1) as f64;
        let wall_ms = samples.iter().map(|s| s.wall_total_ns as f64 * 1e-6).sum::<f64>() / n;
        let dgpu_hw_ms = samples.iter().map(|s| s.dgpu_shader_ns as f64 * 1e-6).sum::<f64>() / n;
        let cold_ms = samples.iter().map(|s| s.cold_host_wall_ns as f64 * 1e-6).sum::<f64>() / n;
        let rec_ms = samples
            .iter()
            .map(|s| s.wall_total_ns.saturating_sub(s.tail_submit_wait_ns) as f64 * 1e-6)
            .sum::<f64>()
            / n;
        let wait_ovh_ms = samples
            .iter()
            .map(|s| s.tail_submit_wait_ns.saturating_sub(s.tail_dgpu_hw_ns) as f64 * 1e-6)
            .sum::<f64>()
            / n;
        let avg = |f: fn(&ThermalSample) -> Option<f64>| -> f64 {
            let v: Vec<f64> = therm.iter().filter_map(f).collect();
            if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / (v.len() as f64) }
        };
        (
            wall_ms,
            dgpu_hw_ms,
            cold_ms,
            avg(|t| t.dgpu_gfx_mhz),
            avg(|t| t.dgpu_power_w),
            avg(|t| t.apu_power_w),
            rec_ms,
            wait_ovh_ms,
        )
    };

    // 1) Clean decode baseline (64 tokens) with hardware timestamp + thermal sampling
    model.reset_cache();
    let (_, _) = model.prefill_cached(prompt_tokens)?;
    let first_tok = argmax_non_eos(&model.logits, eos_id);
    model.set_silicon_profiling(true);
    let _ = model.drain_silicon_samples();
    let th_clean = ThermalMonitorHandle::start(150);
    let (_, _, clean_s) =
        decode_n_tokens_sustained(model, prompt_tokens.len(), first_tok, probe_tokens, eos_id)?;
    let therm_clean = th_clean.stop_and_collect();
    let samp_clean = model.drain_silicon_samples();
    model.set_silicon_profiling(false);
    let clean_tok_s = (probe_tokens as f64) / clean_s.max(1e-6);
    let (cl_wall, cl_hw, cl_cold, cl_mhz, cl_dw, cl_aw, cl_rec, cl_wov) =
        summarize_phase(&samp_clean, &therm_clean);

    // 2) Contended decode while 4 host threads stream across 64 MiB DRAM (simulating cargo check / ripgrep)
    model.reset_cache();
    let (_, _) = model.prefill_cached(prompt_tokens)?;
    let first_tok2 = argmax_non_eos(&model.logits, eos_id);

    let stop = Arc::new(AtomicBool::new(false));
    let mut workers = Vec::new();
    for tid in 0..4usize {
        let stop_t = Arc::clone(&stop);
        workers.push(std::thread::spawn(move || {
            let mut buf = vec![(tid as u64).wrapping_add(1); 2 * 1024 * 1024]; // 16 MiB per thread = 64 MiB total
            let mut acc = 0u64;
            let mut step = 0usize;
            while !stop_t.load(Ordering::Relaxed) {
                for chunk in buf.as_chunks_mut::<8>().0 {
                    acc = acc.wrapping_add(chunk[0]);
                    chunk[0] = chunk[0].wrapping_add(1);
                }
                step = step.wrapping_add(1);
            }
            std::hint::black_box((acc, step))
        }));
    }
    // Give threads 15 ms to warm up their DDR5 streams
    std::thread::sleep(Duration::from_millis(15));

    model.set_silicon_profiling(true);
    let _ = model.drain_silicon_samples();
    let th_cont = ThermalMonitorHandle::start(150);
    let (_, _, contended_s) =
        decode_n_tokens_sustained(model, prompt_tokens.len(), first_tok2, probe_tokens, eos_id)?;
    let therm_cont = th_cont.stop_and_collect();
    let samp_cont = model.drain_silicon_samples();
    model.set_silicon_profiling(false);

    stop.store(true, Ordering::Relaxed);
    for w in workers {
        let _ = w.join();
    }
    let contended_tok_s = (probe_tokens as f64) / contended_s.max(1e-6);
    let drop_pct = ((1.0 - (contended_tok_s / clean_tok_s.max(1e-6))) * 100.0).max(0.0);
    let (ct_wall, ct_hw, ct_cold, ct_mhz, ct_dw, ct_aw, ct_rec, ct_wov) =
        summarize_phase(&samp_cont, &therm_cont);

    // Decompose total ITL increase into:
    //  - dGPU HW slowdown (laptop Dynamic Boost / TDP clock drop when APU jumps to 40W+)
    //  - Host/DDR5 stall (non-dGPU wall increase: cold UMA contention + OS scheduling + PCIe)
    let delta_wall = (ct_wall - cl_wall).max(0.0);
    let delta_hw = (ct_hw - cl_hw).max(0.0).min(delta_wall);
    let delta_host = (delta_wall - delta_hw).max(0.0);
    let tdp_clock_drop_pct = if delta_wall > 1e-6 {
        drop_pct * (delta_hw / delta_wall)
    } else {
        0.0
    };
    let host_ddr5_drop_pct = if delta_wall > 1e-6 {
        drop_pct * (delta_host / delta_wall)
    } else {
        0.0
    };
    let is_partial = samp_clean.iter().any(|s| s.partial_layers > 0);
    let detail = if is_partial {
        let cl_other = (cl_wall - cl_hw - cl_cold).max(0.0);
        let ct_other = (ct_wall - ct_hw - ct_cold).max(0.0);
        format!(
            "dGPU_hw:{:.2}->{:.2}ms ({:.0}->{:.0}MHz, {:.0}->{:.0}W, APU {:.0}->{:.0}W) | cold_uma:{:.2}->{:.2}ms host_rec/sync:{:.2}->{:.2}ms | tdp={:.1}% host/ddr5={:.1}%",
            cl_hw, ct_hw, cl_mhz, ct_mhz, cl_dw, ct_dw, cl_aw, ct_aw, cl_cold, ct_cold, cl_other, ct_other, tdp_clock_drop_pct, host_ddr5_drop_pct
        )
    } else {
        format!(
            "dGPU_hw:{:.2}->{:.2}ms ({:.0}->{:.0}MHz, {:.0}->{:.0}W, APU {:.0}->{:.0}W) | cmd_rec:{:.2}->{:.2}ms wait_ovh:{:.2}->{:.2}ms | tdp={:.1}% host/ddr5={:.1}%",
            cl_hw, ct_hw, cl_mhz, ct_mhz, cl_dw, ct_dw, cl_aw, ct_aw, cl_rec, ct_rec, cl_wov, ct_wov, tdp_clock_drop_pct, host_ddr5_drop_pct
        )
    };

    Ok(ContentionBreakdown {
        clean_tok_s,
        contended_tok_s,
        drop_pct,
        tdp_clock_drop_pct,
        host_ddr5_drop_pct,
        detail,
    })
}

struct HarnessBridgeMetrics {
    grammar_mean_us: f64,
    grammar_p99_us: f64,
    turn1_prefill_ms: f64,
    turn2_prefill_ms: f64,
    turn2_speedup_x: f64,
    prefix_reuse_pct: f64,
    primary_evictions: u64,
    time_to_valid_tool_call_ms: f64,
    tool_tokens: usize,
    tool_json_valid: bool,
    tool_output_preview: String,
}

fn run_harness_bridge_probes(
    model: &mut DeepSeekModel,
    tokenizer: &versorc_moe::runtime::tokenizer::VersorCTokenizer,
    eos_id: u32,
) -> Result<HarnessBridgeMetrics, String> {
    // --- H2: Multi-Turn KV Prefix Reuse + Interleaved Sidecar Subagent Isolation ---
    model.reset_cache();
    let evictions_before = model.silicon_hardware_summary().kv_prefix_evictions;

    let system_and_repo = concat!(
        "System: You are an expert Rust systems engineer working inside an automated coding harness. ",
        "Follow strict zero-allocation and Vulkan 1.3 synchronization invariants.\n",
        "Repository map:\n",
        "- crates/versorc-tiering/src/vram_full_model.rs: Full-VRAM single-submit graph + Strata v2 overlap\n",
        "- crates/versorc-tiering/src/igpu_cold_moe.rs: Radeon 680M UMA grouped TILE_M=8 prefill GEMM\n",
        "- crates/versorc-runtime/src/deepseek.rs: Online Zipf hot-expert rebalancing + multi-slot KV Prefix Pool\n",
        "- crates/versorc-cli/src/serve.rs: OpenAI /v1/chat/completions + Anthropic /v1/messages + Ollama /api/chat\n",
        "User Turn 1: Inspect igpu_cold_moe.rs and verify how TILE_M=8 amortizes DDR5 weight bandwidth.\n",
        "Assistant Turn 1: Grouped TILE_M=8 sorts active (token, k) pairs by expert_id so each cold expert is loaded once per 8 tokens."
    );
    let turn1_tokens = tokenizer.encode(system_and_repo);
    let t_p1 = Instant::now();
    let (_, _) = model.prefill_cached(&turn1_tokens)?;
    let turn1_prefill_ms = t_p1.elapsed().as_secs_f64() * 1e3;
    // Decode 4 tokens on main thread so its prefix slot is saved with generated state
    let mut tok = argmax_non_eos(&model.logits, eos_id);
    for step in 0..4 {
        model.forward_with_logits(tok, turn1_tokens.len() + step, true)?;
        tok = argmax_non_eos(&model.logits, eos_id);
    }

    // Interleaved Sidecar Subagent (different prompt -> must occupy a separate KV pool slot, NOT evict primary!)
    let sidecar_prompt = "Sidecar classifier: Return a 3-word git commit title for adding Vulkan timestamp queries to the audit crate.";
    let sidecar_tokens = tokenizer.encode(sidecar_prompt);
    let (_, _) = model.prefill_cached(&sidecar_tokens)?;
    let s_tok = argmax_non_eos(&model.logits, eos_id);
    model.forward_with_logits(s_tok, sidecar_tokens.len(), true)?;

    // Main Agent Turn 2 (exact Turn 1 prefix + new user diff/tool_result)
    let turn2_prompt = format!(
        "{}\nUser Turn 2: Now check whether cmd_reset_query_pool is called before cmd_write_timestamp on both dGPU and iGPU.",
        system_and_repo
    );
    let turn2_tokens = tokenizer.encode(&turn2_prompt);
    let t_p2 = Instant::now();
    let (cached_n, _eval_n) = model.prefill_cached(&turn2_tokens)?;
    let turn2_prefill_ms = t_p2.elapsed().as_secs_f64() * 1e3;
    let prefix_reuse_pct = if !turn2_tokens.is_empty() {
        100.0 * (cached_n as f64) / (turn2_tokens.len() as f64)
    } else {
        0.0
    };
    let turn2_speedup_x = turn1_prefill_ms / turn2_prefill_ms.max(0.01);
    let primary_evictions = model
        .silicon_hardware_summary()
        .kv_prefix_evictions
        .saturating_sub(evictions_before);

    // --- H1 (llguidance Grammar Mask CPU Overhead) + H3 (Time-to-Valid-Tool-Call) ---
    let grammar_engine = GrammarEngine::new(tokenizer)?;
    let tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a source file from the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a verification command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" }
                    },
                    "required": ["cmd"],
                    "additionalProperties": false
                }
            }
        }),
    ];
    let mut constraint = GrammarConstraint::from_tools_schema(&grammar_engine, &tools)?;

    model.reset_cache();
    let tool_prompt = "You are a coding assistant. Call read_file on Cargo.toml as strict JSON {\"name\": \"read_file\", \"arguments\": {\"path\": \"Cargo.toml\"}}:\n";
    let tool_prompt_tokens = tokenizer.encode(tool_prompt);

    let t_tool_start = Instant::now();
    let (_, _) = model.prefill_cached(&tool_prompt_tokens)?;
    let mut mask_times_us: Vec<f64> = Vec::with_capacity(48);
    let mut generated_ids: Vec<u32> = Vec::with_capacity(48);

    for pos in (tool_prompt_tokens.len()..).take(48) {
        let t_m = Instant::now();
        let stopped = constraint.apply_mask(&mut model.logits)?;
        let mut mask_us = t_m.elapsed().as_secs_f64() * 1e6;
        if stopped {
            mask_times_us.push(mask_us);
            break;
        }
        let next_tok = argmax_all(&model.logits);
        let t_c = Instant::now();
        let commit_stopped = constraint.commit_token(next_tok)?;
        mask_us += t_c.elapsed().as_secs_f64() * 1e6;
        mask_times_us.push(mask_us);
        generated_ids.push(next_tok);
        if commit_stopped || next_tok == eos_id {
            break;
        }
        model.forward_with_logits(next_tok, pos, true)?;
    }
    let time_to_valid_tool_call_ms = t_tool_start.elapsed().as_secs_f64() * 1e3;
    let tool_text = tokenizer.decode(&generated_ids);
    let parsed_valid = serde_json::from_str::<serde_json::Value>(tool_text.trim())
        .ok()
        .is_some_and(|v| v.get("name").is_some() && v.get("arguments").is_some());

    mask_times_us.sort_by(|a, b| a.total_cmp(b));
    let grammar_mean_us = if !mask_times_us.is_empty() {
        mask_times_us.iter().sum::<f64>() / (mask_times_us.len() as f64)
    } else {
        0.0
    };
    let grammar_p99_us = percentile_sorted(&mask_times_us, 99.0);

    Ok(HarnessBridgeMetrics {
        grammar_mean_us,
        grammar_p99_us,
        turn1_prefill_ms,
        turn2_prefill_ms,
        turn2_speedup_x,
        prefix_reuse_pct,
        primary_evictions,
        time_to_valid_tool_call_ms,
        tool_tokens: generated_ids.len(),
        tool_json_valid: parsed_valid,
        tool_output_preview: tool_text.trim().to_string(),
    })
}

pub fn run_silicon_roofline_audit(
    cfg: &SiliconRooflineConfig,
) -> Result<SiliconRooflineReport, String> {
    let _gpu_guard = crate::GpuTestGuard::acquire();

    if !cfg.vrc_path.exists() {
        return Err(format!(
            "VRC model not found at '{}'. Pass --vrc <path>.",
            cfg.vrc_path.display()
        ));
    }

    let vrc_str = cfg.vrc_path.to_string_lossy().to_string();
    let (backend, tokenizer, _model_name) =
        load_configured_backend_with_dram_and_ctx(Some(&vrc_str), None, None, None, cfg.ctx_size)?;

    let mut model = match backend {
        InferenceBackend::MoE(m) => m
            .into_inner()
            .map_err(|_| "Failed to unwrap MoE DeepSeekModel mutex".to_string())?,
        _ => {
            return Err(
                "Audit 25 (silicon-roofline) currently targets MoE VRC pipelines (DeepSeek/OLMoE/Granite)."
                    .to_string(),
            );
        }
    };

    let eos_id = tokenizer.eos_id.unwrap_or(u32::MAX);
    let hw_initial = model.silicon_hardware_summary();
    let profile = classify_profile(&hw_initial);
    let dgpu_peak_gbs = cfg
        .dgpu_peak_gbs_override
        .unwrap_or_else(|| infer_dgpu_peak_gbs(&hw_initial.dgpu_name));
    let uma_peak_gbs = cfg.uma_peak_gbs_override.unwrap_or_else(infer_uma_peak_gbs);

    // 1. Coding context prompt (~130 tokens) -> measure real prefill + warmup
    let coding_prompt = concat!(
        "You are a senior Rust systems and Vulkan compute shader engineer.\n",
        "Analyze the memory hierarchy trade-offs of running sparse Mixture-of-Experts transformers across ",
        "a 6 GB discrete GDDR6 GPU, an integrated RDNA2/RDNA3 GPU sharing DDR5 UMA memory, and an NVMe Gen4 SSD.\n",
        "Specifically address:\n",
        "1. Roofline bandwidth utilization of Clifford4-Sym-DP4A (4.25 bpw) versus dense FP16.\n",
        "2. Asynchronous dual-GPU overlap between VRAM hot experts and UMA cold experts without PCIe weight paging.\n",
        "3. Online Zipf hot-expert promotion and KV-cache prefix pooling inside multi-turn coding harnesses.\n",
        "Provide a thorough, structured technical analysis:\n"
    );
    let base_prompt_tokens = tokenizer.encode(coding_prompt);
    let prompt_tokens = if cfg.prompt_tokens > base_prompt_tokens.len() {
        let mut ext = Vec::with_capacity(cfg.prompt_tokens);
        // Repeat real repository source code / technical analysis to reach exact target prompt_tokens
        let repo_seed = fs::read_to_string("crates/versorc-moe/src/tiering/vram_full_model.rs")
            .unwrap_or_else(|_| coding_prompt.to_string());
        let seed_toks = tokenizer.encode(&repo_seed[..repo_seed.len().min(65536)]);
        ext.extend_from_slice(&base_prompt_tokens);
        while ext.len() < cfg.prompt_tokens {
            let need = cfg.prompt_tokens - ext.len();
            let take = need.min(seed_toks.len());
            ext.extend_from_slice(&seed_toks[..take]);
        }
        ext
    } else {
        base_prompt_tokens
    };
    let prefill_tokens = prompt_tokens.len();

    // Short GPU clock/pipeline warmup before timing Headline Prefill so cold P8->P0
    // clock wake-up and first-submit shader compilation do not skew prefill_tok_s.
    let warmup_n = prompt_tokens.len().min(16);
    if warmup_n >= 4 {
        model.reset_cache();
        let _ = model.prefill_cached(&prompt_tokens[..warmup_n])?;
    }

    model.reset_cache();
    let t_pf = Instant::now();
    let (_, _) = model.prefill_cached(&prompt_tokens)?;
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    let prefill_tok_s = (prefill_tokens as f64) / (prefill_ms * 1e-3).max(1e-6);

    // 4-token warmup to stabilize GPU clocks & caches before hardware sampling
    let mut next_tok = argmax_non_eos(&model.logits, eos_id);
    let mut pos = prefill_tokens;
    for _ in 0..4 {
        model.forward_with_logits(next_tok, pos, true)?;
        next_tok = argmax_non_eos(&model.logits, eos_id);
        pos += 1;
    }

    // 2. Sustained Decode with VkQueryPool Hardware Timestamps + Thermal/Power Monitor + /proc/self/stat
    let target_tokens = cfg.tokens.max(32);
    let hw_decode_start = model.silicon_hardware_summary();
    model.set_silicon_profiling(true);
    let _ = model.drain_silicon_samples();

    let (minflt_before, majflt_before) = read_proc_faults();
    let thermal = ThermalMonitorHandle::start(250);
    let (_, _end_pos, decode_wall_s) =
        decode_n_tokens_sustained(&mut model, pos, next_tok, target_tokens, eos_id)?;
    let thermal_samples = thermal.stop_and_collect();
    let (minflt_after, majflt_after) = read_proc_faults();
    let rss_mb = read_proc_rss_mb();

    let samples: Vec<SiliconTokenSample> = model.drain_silicon_samples();
    model.set_silicon_profiling(false);
    let hw_after = model.silicon_hardware_summary();

    let n_samp = samples.len().max(1);
    let decode_mean_tok_s = (target_tokens as f64) / decode_wall_s.max(1e-6);
    let decode_mean_itl_ms = (decode_wall_s * 1e3) / (target_tokens as f64);

    // --- Aggregate S1: Effective Bus Roofline (% Peak BW) ---
    let total_dgpu_bytes: u64 = samples.iter().map(|s| s.active_bytes_dgpu).sum();
    let total_dgpu_hw_ns: u64 = samples.iter().map(|s| s.dgpu_shader_ns).sum();
    let total_cold_bytes: u64 = samples.iter().map(|s| s.active_bytes_cold).sum();
    let total_uma_bytes: u64 = samples.iter().map(|s| s.active_bytes_uma).sum();
    let total_igpu_hw_ns: u64 = samples.iter().map(|s| s.igpu_shader_ns).sum();
    let total_wall_ns: u64 = samples.iter().map(|s| s.wall_total_ns).sum();
    let nvme_tier3_reads = hw_after
        .nvme_tier3_reads
        .saturating_sub(hw_decode_start.nvme_tier3_reads);
    let nvme_tier3_bytes = hw_after
        .nvme_tier3_bytes
        .saturating_sub(hw_decode_start.nvme_tier3_bytes);
    let nvme_tier3_mb = (nvme_tier3_bytes as f64) / 1_048_576.0;
    let nvme_tier3_mb_s = nvme_tier3_mb / decode_wall_s.max(1e-6);

    let dgpu_time_s = if total_dgpu_hw_ns > 0 {
        (total_dgpu_hw_ns as f64) * 1e-9
    } else {
        (total_wall_ns as f64) * 1e-9
    };
    let s1a_dgpu_eff_gbs = (total_dgpu_bytes as f64) / (dgpu_time_s.max(1e-9) * 1e9);
    let s1a_dgpu_peak_pct = (s1a_dgpu_eff_gbs / dgpu_peak_gbs.max(1.0)) * 100.0;

    let (s1b_uma_eff_gbs, s1b_uma_peak_pct) = if total_uma_bytes > 0 && total_igpu_hw_ns > 0 {
        // Strict UMA-only bandwidth: excludes Tier-3 NVMe/CPU fallback bytes so S1b cannot be inflated in 3-Tier mode.
        let uma_gbs = (total_uma_bytes as f64) / ((total_igpu_hw_ns as f64) * 1e-9 * 1e9);
        (Some(uma_gbs), Some((uma_gbs / uma_peak_gbs.max(1.0)) * 100.0))
    } else if total_cold_bytes > 0 && total_igpu_hw_ns > 0 {
        let uma_gbs = (total_cold_bytes as f64) / ((total_igpu_hw_ns as f64) * 1e-9 * 1e9);
        (Some(uma_gbs), Some((uma_gbs / uma_peak_gbs.max(1.0)) * 100.0))
    } else if total_cold_bytes > 0 {
        let cold_wall_ns: u64 = samples.iter().map(|s| s.cold_host_wall_ns).sum();
        if cold_wall_ns > 0 {
            let uma_gbs = (total_cold_bytes as f64) / ((cold_wall_ns as f64) * 1e-9 * 1e9);
            (Some(uma_gbs), Some((uma_gbs / uma_peak_gbs.max(1.0)) * 100.0))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // --- Aggregate S2: Hardware GPU Clock & Bubble Ratio ---
    let s2_dgpu_hw_mean_ms = (total_dgpu_hw_ns as f64) * 1e-6 / (n_samp as f64);
    let s2_igpu_hw_mean_ms = (total_igpu_hw_ns as f64) * 1e-6 / (n_samp as f64);
    // Active silicon time = dGPU hw time + any non-overlapped iGPU hw time (`max(0, igpu_hw - dgpu_hot_moe_hw)`)
    let total_active_silicon_ns: u64 = samples
        .iter()
        .map(|s| {
            let extra_igpu = s.igpu_shader_ns.saturating_sub(s.dgpu_hot_moe_hw_ns);
            (s.dgpu_shader_ns + extra_igpu).min(s.wall_total_ns)
        })
        .sum();
    let s2_gpu_bubble_pct = if total_wall_ns > 0 && total_dgpu_hw_ns > 0 {
        (1.0 - (total_active_silicon_ns as f64) / (total_wall_ns as f64)) * 100.0
    } else {
        0.0
    };

    // --- Aggregate S3: Dual-GPU Overlap Efficiency (co-executed layers: vram_hits > 0 && n_cold > 0) ---
    let mut overlap_ratios = Vec::new();
    let mut sum_hot_ns = 0u64;
    let mut sum_cold_ns = 0u64;
    let mut sum_ov_wall_ns = 0u64;
    let mut ov_count = 0usize;
    let s3_zero_cold_splits_merged: u64 = samples.iter().map(|s| s.wasted_zero_cold_splits as u64).sum();
    for s in &samples {
        if s.partial_layers > 0 && s.dgpu_hot_moe_hw_ns > 0 && s.overlap_cold_wall_ns > 0 {
            sum_hot_ns += s.dgpu_hot_moe_hw_ns;
            sum_cold_ns += s.overlap_cold_wall_ns;
            sum_ov_wall_ns += s.overlap_wall_ns;
            ov_count += 1;
            let hot = s.dgpu_hot_moe_hw_ns as f64;
            let cold = s.overlap_cold_wall_ns as f64;
            let wall = s.overlap_wall_ns as f64;
            let denom = hot.min(cold).max(1.0);
            let ov = ((hot + cold - wall) / denom).clamp(0.0, 1.0) * 100.0;
            overlap_ratios.push(ov);
        }
    }
    let s3_dual_gpu_overlap_pct = if !overlap_ratios.is_empty() {
        Some(overlap_ratios.iter().sum::<f64>() / (overlap_ratios.len() as f64))
    } else {
        None
    };
    let s3_mean_hot_moe_hw_ms = if ov_count > 0 {
        (sum_hot_ns as f64) * 1e-6 / (ov_count as f64)
    } else {
        0.0
    };
    let s3_mean_cold_host_ms = if ov_count > 0 {
        (sum_cold_ns as f64) * 1e-6 / (ov_count as f64)
    } else {
        0.0
    };
    let s3_mean_overlap_wall_ms = if ov_count > 0 {
        (sum_ov_wall_ns as f64) * 1e-6 / (ov_count as f64)
    } else {
        0.0
    };

    // --- Aggregate S4: Tail Latency & Cold Miss Histogram ---
    let mut itls_ms: Vec<f64> = samples
        .iter()
        .map(|s| (s.wall_total_ns as f64) * 1e-6)
        .collect();
    itls_ms.sort_by(|a, b| a.total_cmp(b));
    let s4_itl_p50_ms = percentile_sorted(&itls_ms, 50.0);
    let s4_itl_p95_ms = percentile_sorted(&itls_ms, 95.0);
    let s4_itl_p99_ms = percentile_sorted(&itls_ms, 99.0);
    let s4_itl_p999_ms = percentile_sorted(&itls_ms, 99.9);
    let s4_p99_over_p50 = s4_itl_p99_ms / s4_itl_p50_ms.max(1e-6);

    let s4_max_cold_misses_layer = samples
        .iter()
        .map(|s| s.max_cold_misses_in_layer)
        .max()
        .unwrap_or(0);
    let mut hist_total = vec![0u32; (hw_after.top_k + 1).min(16)];
    for s in &samples {
        for (k, slot) in hist_total.iter_mut().enumerate() {
            *slot += s.cold_misses_hist[k];
        }
    }

    // --- Aggregate S5: PCIe Sync RTT, KV-Cache BW Share & Zipf Swap ROI ---
    let total_partial_layers: u64 = samples.iter().map(|s| s.partial_layers as u64).sum();
    let s5a_pcie_sync_rtt_us_per_layer = if total_partial_layers > 0 {
        let total_rtt_ns: u64 = samples
            .iter()
            .map(|s| s.dgpu_pre_split_wall_ns.saturating_sub(s.dgpu_pre_split_hw_ns))
            .sum();
        Some((total_rtt_ns as f64) * 1e-3 / (total_partial_layers as f64))
    } else {
        None
    };

    let mean_kv_bytes = (samples.iter().map(|s| s.kv_read_bytes).sum::<u64>() as f64) / (n_samp as f64);
    let mean_dgpu_bytes = (total_dgpu_bytes as f64) / (n_samp as f64);
    let s5b_kv_read_mb_per_tok_mean = mean_kv_bytes / 1_048_576.0;
    let s5b_kv_bw_share_measured_pct = (mean_kv_bytes / mean_dgpu_bytes.max(1.0)) * 100.0;
    let mean_non_kv_dgpu = (mean_dgpu_bytes - mean_kv_bytes).max(1.0);
    let kv_bytes_per_tok = if hw_after.kv_bytes_per_tok > 0 {
        hw_after.kv_bytes_per_tok as f64
    } else {
        (hw_after.n_layers * 2 * hw_after.n_kv_heads * hw_after.head_dim * 2) as f64
    };
    let kv_2048 = kv_bytes_per_tok * 2048.0;
    let kv_4096 = kv_bytes_per_tok * 4096.0;
    let s5b_kv_bw_share_at_2048_pct = (kv_2048 / (mean_non_kv_dgpu + kv_2048)) * 100.0;
    let s5b_kv_bw_share_at_4096_pct = (kv_4096 / (mean_non_kv_dgpu + kv_4096)) * 100.0;

    let q_len = (samples.len() / 4).max(1);
    let hit_rate_slice = |sl: &[SiliconTokenSample]| -> f64 {
        let hits: u64 = sl.iter().map(|s| s.vram_hits as u64).sum();
        let misses: u64 = sl.iter().map(|s| s.cold_misses as u64).sum();
        let tot = hits + misses;
        if tot > 0 {
            100.0 * (hits as f64) / (tot as f64)
        } else {
            100.0
        }
    };
    let s5c_vram_hit_rate_q1_pct = hit_rate_slice(&samples[..q_len]);
    let s5c_vram_hit_rate_q4_pct = hit_rate_slice(&samples[samples.len() - q_len..]);
    let s5c_zipf_delta_pp = s5c_vram_hit_rate_q4_pct - s5c_vram_hit_rate_q1_pct;
    let s5c_zipf_swap_ms = (hw_after.zipf_swap_total_ns as f64) * 1e-6;

    // --- Aggregate S7: Sustained-to-Burst & Thermodynamics ---
    let q1_wall_s: f64 = samples[..q_len]
        .iter()
        .map(|s| (s.wall_total_ns as f64) * 1e-9)
        .sum();
    let q4_wall_s: f64 = samples[samples.len() - q_len..]
        .iter()
        .map(|s| (s.wall_total_ns as f64) * 1e-9)
        .sum();
    let s7a_first_quarter_tok_s = (q_len as f64) / q1_wall_s.max(1e-6);
    let s7a_last_quarter_tok_s = (q_len as f64) / q4_wall_s.max(1e-6);
    let s7a_sustained_to_burst_ratio =
        s7a_last_quarter_tok_s / s7a_first_quarter_tok_s.max(1e-6);

    let avg_opt = |f: fn(&ThermalSample) -> Option<f64>| -> f64 {
        let vals: Vec<f64> = thermal_samples.iter().filter_map(f).collect();
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / (vals.len() as f64)
        }
    };
    let max_opt = |f: fn(&ThermalSample) -> Option<f64>| -> f64 {
        thermal_samples
            .iter()
            .filter_map(f)
            .fold(0.0f64, f64::max)
    };
    let s7b_mean_dgpu_w = avg_opt(|t| t.dgpu_power_w);
    let s7b_mean_apu_w = avg_opt(|t| t.apu_power_w);
    let s7b_mean_dgpu_mhz = avg_opt(|t| t.dgpu_gfx_mhz);
    let s7b_mean_igpu_mhz = avg_opt(|t| t.igpu_sclk_mhz);
    let s7b_max_dgpu_temp_c = max_opt(|t| t.dgpu_temp_c);
    let s7b_max_apu_temp_c = max_opt(|t| t.apu_temp_c);
    // Thermal/Power slowdown bits (exclude 0x01 GPU Idle and 0x02 Applications Clocks Setting)
    let s7b_thermal_throttled = thermal_samples
        .iter()
        .filter_map(|t| t.dgpu_throttle_mask)
        .any(|m| (m & 0x0000_0000_0000_00EC) != 0);

    let mut s7b_total_joules = 0.0;
    if thermal_samples.len() >= 2 {
        for win in thermal_samples.windows(2) {
            let dt = (win[1].elapsed_s - win[0].elapsed_s).max(0.0);
            let p0 = win[0].dgpu_power_w.unwrap_or(0.0) + win[0].apu_power_w.unwrap_or(0.0);
            let p1 = win[1].dgpu_power_w.unwrap_or(0.0) + win[1].apu_power_w.unwrap_or(0.0);
            s7b_total_joules += 0.5 * (p0 + p1) * dt;
        }
    } else {
        s7b_total_joules = (s7b_mean_dgpu_w + s7b_mean_apu_w) * decode_wall_s;
    }
    let s7b_tok_per_joule = if s7b_total_joules > 0.0 {
        (target_tokens as f64) / s7b_total_joules
    } else {
        0.0
    };

    // 3. DDR5 Harness-Compile Contention Probe (S6b)
    let (
        s6b_clean_tok_s,
        s6b_contended_tok_s,
        s6b_contention_drop_pct,
        s6b_tdp_clock_drop_pct,
        s6b_host_ddr5_drop_pct,
        s6b_detail,
    ) = if cfg.run_contention {
        let cb = run_ddr5_contention_probe(&mut model, &prompt_tokens, eos_id)?;
        (
            Some(cb.clean_tok_s),
            Some(cb.contended_tok_s),
            Some(cb.drop_pct),
            Some(cb.tdp_clock_drop_pct),
            Some(cb.host_ddr5_drop_pct),
            Some(cb.detail),
        )
    } else {
        (None, None, None, None, None, None)
    };

    // 4. Silicon <-> Harness Bridge Probes (H1, H2, H3)
    let hb = run_harness_bridge_probes(&mut model, &tokenizer, eos_id)?;
    let h1_grammar_mean_us = hb.grammar_mean_us;
    let h1_grammar_p99_us = hb.grammar_p99_us;
    let h2_turn1_prefill_ms = hb.turn1_prefill_ms;
    let h2_turn2_prefill_ms = hb.turn2_prefill_ms;
    let h2_turn2_speedup_x = hb.turn2_speedup_x;
    let h2_prefix_reuse_pct = hb.prefix_reuse_pct;
    let h2_primary_evictions = hb.primary_evictions;
    let h3_time_to_valid_tool_call_ms = hb.time_to_valid_tool_call_ms;
    let h3_tool_tokens = hb.tool_tokens;
    let h3_tool_json_valid = hb.tool_json_valid;
    let h3_tool_output_preview = hb.tool_output_preview;

    let h1_grammar_overhead_pct =
        (h1_grammar_mean_us / (s4_itl_p50_ms * 1000.0).max(1.0)) * 100.0;

    let s6a_majflt_delta = majflt_after.saturating_sub(majflt_before);
    let s6a_minflt_delta = minflt_after.saturating_sub(minflt_before);
    let vram_residency_pct = if hw_after.total_experts > 0 {
        100.0 * (hw_after.vram_slots as f64) / (hw_after.total_experts as f64)
    } else {
        100.0
    };

    // 5. Evaluate All Gates strictly against explanations/07_verification_and_auditing/README.md
    let mut gates = Vec::new();
    let (s1a_pass, s1a_warn) = match profile {
        ExecutionProfile::ProfileAFullVram => (55.0, 40.0),
        ExecutionProfile::ProfileBDualGpuStrata => (45.0, 30.0),
        ExecutionProfile::ProfileCExtremeOverflow => (35.0, 20.0),
    };
    gates.push(KpiGateResult {
        id: "S1a".into(),
        name: "GDDR6 Effective Roofline".into(),
        measured: format!("{:.1} GB/s ({:.1}%)", s1a_dgpu_eff_gbs, s1a_dgpu_peak_pct),
        threshold: format!(">= {:.0}% (warn >= {:.0}%)", s1a_pass, s1a_warn),
        status: eval_threshold_ge(s1a_dgpu_peak_pct, s1a_pass, s1a_warn),
    });

    if let (Some(uma_gbs), Some(uma_pct)) = (s1b_uma_eff_gbs, s1b_uma_peak_pct) {
        let (p, w) = match profile {
            ExecutionProfile::ProfileBDualGpuStrata => (55.0, 40.0),
            _ => (50.0, 35.0),
        };
        gates.push(KpiGateResult {
            id: "S1b".into(),
            name: "DDR5 UMA Effective Roofline".into(),
            measured: format!("{:.1} GB/s ({:.1}%)", uma_gbs, uma_pct),
            threshold: format!(">= {:.0}% (warn >= {:.0}%)", p, w),
            status: eval_threshold_ge(uma_pct, p, w),
        });
    } else {
        gates.push(KpiGateResult {
            id: "S1b".into(),
            name: "DDR5 UMA Effective Roofline".into(),
            measured: "Full VRAM (0 cold)".into(),
            threshold: "N/A".into(),
            status: GateStatus::NotApplicable,
        });
    }

    let (s2_pass, s2_warn) = match profile {
        ExecutionProfile::ProfileAFullVram => (15.0, 25.0),
        ExecutionProfile::ProfileBDualGpuStrata => (25.0, 38.0),
        ExecutionProfile::ProfileCExtremeOverflow => (35.0, 50.0),
    };
    gates.push(KpiGateResult {
        id: "S2".into(),
        name: "GPU HW Bubble Ratio (VkQueryPool)".into(),
        measured: format!(
            "{:.1}% (dGPU={:.2}ms, wall={:.2}ms)",
            s2_gpu_bubble_pct, s2_dgpu_hw_mean_ms, decode_mean_itl_ms
        ),
        threshold: format!("<= {:.0}% (warn <= {:.0}%)", s2_pass, s2_warn),
        status: eval_threshold_le(s2_gpu_bubble_pct, s2_pass, s2_warn),
    });

    if let Some(ov) = s3_dual_gpu_overlap_pct {
        let (p, w) = match profile {
            ExecutionProfile::ProfileBDualGpuStrata => (65.0, 45.0),
            _ => (55.0, 35.0),
        };
        gates.push(KpiGateResult {
            id: "S3".into(),
            name: "Dual-GPU Overlap Efficiency".into(),
            measured: format!(
                "{:.1}% (hot={:.2}ms, cold={:.2}ms, wall={:.2}ms)",
                ov, s3_mean_hot_moe_hw_ms, s3_mean_cold_host_ms, s3_mean_overlap_wall_ms
            ),
            threshold: format!(">= {:.0}% (warn >= {:.0}%)", p, w),
            status: eval_threshold_ge(ov, p, w),
        });
    } else {
        gates.push(KpiGateResult {
            id: "S3".into(),
            name: "Dual-GPU Overlap Efficiency".into(),
            measured: "Full VRAM (0 splits)".into(),
            threshold: "N/A".into(),
            status: GateStatus::NotApplicable,
        });
    }

    let (s4a_p, s4a_w, s4b_p, s4b_w) = match profile {
        ExecutionProfile::ProfileAFullVram => (1.25, 1.50, 10.0, 15.0),
        ExecutionProfile::ProfileBDualGpuStrata => (1.50, 2.00, 18.0, 28.0),
        ExecutionProfile::ProfileCExtremeOverflow => (2.25, 3.00, 55.0, 85.0),
    };
    gates.push(KpiGateResult {
        id: "S4a".into(),
        name: "Tail Latency Ratio (ITL p99/p50)".into(),
        measured: format!(
            "{:.2}x (p50={:.2}ms, p95={:.2}ms, p99={:.2}ms)",
            s4_p99_over_p50, s4_itl_p50_ms, s4_itl_p95_ms, s4_itl_p99_ms
        ),
        threshold: format!("<= {:.2}x (warn <= {:.2}x)", s4a_p, s4a_w),
        status: eval_threshold_le(s4_p99_over_p50, s4a_p, s4a_w),
    });
    gates.push(KpiGateResult {
        id: "S4b".into(),
        name: "Absolute Decode ITL p99".into(),
        measured: format!("{:.2} ms (max cold/layer={})", s4_itl_p99_ms, s4_max_cold_misses_layer),
        threshold: format!("<= {:.1} ms (warn <= {:.1} ms)", s4b_p, s4b_w),
        status: eval_threshold_le(s4_itl_p99_ms, s4b_p, s4b_w),
    });

    if let Some(rtt_us) = s5a_pcie_sync_rtt_us_per_layer {
        let (p, w) = match profile {
            ExecutionProfile::ProfileBDualGpuStrata => (120.0, 250.0),
            _ => (200.0, 350.0),
        };
        gates.push(KpiGateResult {
            id: "S5a".into(),
            name: "PCIe Activation Sync RTT / Layer".into(),
            measured: format!("{:.1} us/layer", rtt_us),
            threshold: format!("<= {:.0} us (warn <= {:.0} us)", p, w),
            status: eval_threshold_le(rtt_us, p, w),
        });
    } else {
        gates.push(KpiGateResult {
            id: "S5a".into(),
            name: "PCIe Activation Sync RTT / Layer".into(),
            measured: "Full VRAM (0 splits)".into(),
            threshold: "N/A".into(),
            status: GateStatus::NotApplicable,
        });
    }

    let (s5b_p, s5b_w) = match profile {
        ExecutionProfile::ProfileAFullVram => (25.0, 40.0),
        ExecutionProfile::ProfileBDualGpuStrata => (30.0, 45.0),
        ExecutionProfile::ProfileCExtremeOverflow => (35.0, 50.0),
    };
    gates.push(KpiGateResult {
        id: "S5b".into(),
        name: "KV-Cache GDDR6 BW Share @ ctx=2048".into(),
        measured: format!(
            "{:.1}% (now={:.1}%, @4096={:.1}%)",
            s5b_kv_bw_share_at_2048_pct, s5b_kv_bw_share_measured_pct, s5b_kv_bw_share_at_4096_pct
        ),
        threshold: format!("<= {:.0}% (warn <= {:.0}%)", s5b_p, s5b_w),
        status: eval_threshold_le(s5b_kv_bw_share_at_2048_pct, s5b_p, s5b_w),
    });

    let s5c_zipf_lift_vs_static_pp = s5c_vram_hit_rate_q4_pct - vram_residency_pct;
    if hw_after.has_offloaded_experts {
        let zipf_status = if hw_after.zipf_thrash_evictions > 2
            || s5c_zipf_lift_vs_static_pp < 0.0
            || s5c_zipf_delta_pp < -2.0
        {
            GateStatus::Fail
        } else if s5c_zipf_lift_vs_static_pp >= 5.0
            && s5c_zipf_delta_pp >= -0.5
            && hw_after.zipf_thrash_evictions == 0
        {
            GateStatus::Pass
        } else {
            GateStatus::Warn
        };
        gates.push(KpiGateResult {
            id: "S5c".into(),
            name: "Zipf Swap ROI & Thrashing".into(),
            measured: format!(
                "{:+.1} pp vs static ({:.1}%->{:.1}%->{:.1}%, {} swaps/{:.1}ms, thrash={}, mmap_fb={})",
                s5c_zipf_lift_vs_static_pp,
                vram_residency_pct,
                s5c_vram_hit_rate_q1_pct,
                s5c_vram_hit_rate_q4_pct,
                hw_after.zipf_swaps_total,
                s5c_zipf_swap_ms,
                hw_after.zipf_thrash_evictions,
                hw_after.zipf_mmap_fallbacks
            ),
            threshold: ">= +5 pp vs static & 0 thrash".into(),
            status: zipf_status,
        });
    } else {
        gates.push(KpiGateResult {
            id: "S5c".into(),
            name: "Zipf Swap ROI & Thrashing".into(),
            measured: "Full VRAM (100% resident)".into(),
            threshold: "N/A".into(),
            status: GateStatus::NotApplicable,
        });
    }

    gates.push(KpiGateResult {
        id: "S6a".into(),
        name: "Synchronous Major Page Faults".into(),
        measured: format!("majflt={} (minflt={}, RSS={:.0}MB)", s6a_majflt_delta, s6a_minflt_delta, rss_mb),
        threshold: "0".into(),
        status: if s6a_majflt_delta == 0 {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
    });

    if let (Some(cl), Some(ct), Some(drop)) =
        (s6b_clean_tok_s, s6b_contended_tok_s, s6b_contention_drop_pct)
    {
        let (p, w) = match profile {
            ExecutionProfile::ProfileAFullVram => (5.0, 10.0),
            ExecutionProfile::ProfileBDualGpuStrata => (20.0, 35.0),
            ExecutionProfile::ProfileCExtremeOverflow => (30.0, 45.0),
        };
        if hw_after.dgpu_timestamp_valid_bits > 0 {
            if let (Some(host_drop), Some(tdp_drop)) =
                (s6b_host_ddr5_drop_pct, s6b_tdp_clock_drop_pct)
            {
                gates.push(KpiGateResult {
                    id: "S6b".into(),
                    name: "DDR5/Host Contention Drop (vs TDP)".into(),
                    measured: format!(
                        "host={:.1}% | tdp={:.1}% ({:.0}->{:.0})",
                        host_drop, tdp_drop, cl, ct
                    ),
                    threshold: format!("host <= {:.0}% (warn <= {:.0}%)", p, w),
                    status: eval_threshold_le(host_drop, p, w),
                });
            } else {
                gates.push(KpiGateResult {
                    id: "S6b".into(),
                    name: "DDR5 Harness-Compile Contention Drop".into(),
                    measured: format!("{:.1}% ({:.1}->{:.1} tok/s)", drop, cl, ct),
                    threshold: format!("<= {:.0}% (warn <= {:.0}%)", p, w),
                    status: eval_threshold_le(drop, p, w),
                });
            }
        } else {
            gates.push(KpiGateResult {
                id: "S6b".into(),
                name: "DDR5 Harness-Compile Contention Drop".into(),
                measured: format!("{:.1}% ({:.1}->{:.1} tok/s)", drop, cl, ct),
                threshold: format!("<= {:.0}% (warn <= {:.0}%)", p, w),
                status: eval_threshold_le(drop, p, w),
            });
        }
    } else {
        gates.push(KpiGateResult {
            id: "S6b".into(),
            name: "DDR5 Harness-Compile Contention Drop".into(),
            measured: "Skipped (--no-contention)".into(),
            threshold: "N/A".into(),
            status: GateStatus::NotApplicable,
        });
    }

    let (s7a_p, s7a_w, s7b_p, s7b_w) = match profile {
        ExecutionProfile::ProfileAFullVram => (0.92, 0.85, 4.0, 2.5),
        ExecutionProfile::ProfileBDualGpuStrata => (0.88, 0.80, 2.0, 1.2),
        ExecutionProfile::ProfileCExtremeOverflow => (0.85, 0.75, 0.8, 0.4),
    };
    gates.push(KpiGateResult {
        id: "S7a".into(),
        name: "Sustained-to-Burst Ratio".into(),
        measured: format!(
            "{:.2}x ({:.1}->{:.1} tok/s)",
            s7a_sustained_to_burst_ratio, s7a_first_quarter_tok_s, s7a_last_quarter_tok_s
        ),
        threshold: format!(">= {:.2} (warn >= {:.2})", s7a_p, s7a_w),
        status: eval_threshold_ge(s7a_sustained_to_burst_ratio, s7a_p, s7a_w),
    });
    gates.push(KpiGateResult {
        id: "S7b".into(),
        name: "Silicon Energy Efficiency (tok/J)".into(),
        measured: format!(
            "{:.2} tok/J (dGPU={:.1}W/{:.0}MHz, APU={:.1}W/{:.0}MHz, max={:.0}C/{:.0}C)",
            s7b_tok_per_joule,
            s7b_mean_dgpu_w,
            s7b_mean_dgpu_mhz,
            s7b_mean_apu_w,
            s7b_mean_igpu_mhz,
            s7b_max_dgpu_temp_c,
            s7b_max_apu_temp_c
        ),
        threshold: format!(">= {:.1} tok/J (warn >= {:.1})", s7b_p, s7b_w),
        status: if s7b_total_joules <= 0.0 {
            GateStatus::NotApplicable
        } else {
            eval_threshold_ge(s7b_tok_per_joule, s7b_p, s7b_w)
        },
    });

    // Harness Bridge Gates (H1-H3)
    gates.push(KpiGateResult {
        id: "H1".into(),
        name: "llguidance Grammar Mask Overhead".into(),
        measured: format!(
            "{:.1}% (mean={:.0} us, p99={:.0} us)",
            h1_grammar_overhead_pct, h1_grammar_mean_us, h1_grammar_p99_us
        ),
        threshold: "<= 8% (warn <= 15%)".into(),
        status: eval_threshold_le(h1_grammar_overhead_pct, 8.0, 15.0),
    });

    let h2_status = if h2_primary_evictions > 0 || h2_prefix_reuse_pct < 50.0 {
        GateStatus::Fail
    } else if h2_prefix_reuse_pct >= 70.0 {
        GateStatus::Pass
    } else {
        GateStatus::Warn
    };
    gates.push(KpiGateResult {
        id: "H2".into(),
        name: "KV Prefix Reuse + Subagent Isolation".into(),
        measured: format!(
            "{:.1}% reuse ({:.1}ms->{:.1}ms, {:.2}x, evict={})",
            h2_prefix_reuse_pct,
            h2_turn1_prefill_ms,
            h2_turn2_prefill_ms,
            h2_turn2_speedup_x,
            h2_primary_evictions
        ),
        threshold: ">= 70% reuse & 0 evict".into(),
        status: h2_status,
    });

    let (h3_p, h3_w) = match profile {
        ExecutionProfile::ProfileAFullVram => (450.0, 900.0),
        _ => (750.0, 1400.0),
    };
    gates.push(KpiGateResult {
        id: "H3".into(),
        name: "Time-to-Valid-Tool-Call".into(),
        measured: format!(
            "{:.1} ms ({} tok, valid_json={})",
            h3_time_to_valid_tool_call_ms, h3_tool_tokens, h3_tool_json_valid
        ),
        threshold: format!("<= {:.0} ms & valid JSON", h3_p),
        status: if !h3_tool_json_valid {
            GateStatus::Fail
        } else {
            eval_threshold_le(h3_time_to_valid_tool_call_ms, h3_p, h3_w)
        },
    });

    let passed_count = gates.iter().filter(|g| g.status == GateStatus::Pass).count();
    let warn_count = gates.iter().filter(|g| g.status == GateStatus::Warn).count();
    let fail_count = gates.iter().filter(|g| g.status == GateStatus::Fail).count();
    let na_count = gates
        .iter()
        .filter(|g| g.status == GateStatus::NotApplicable)
        .count();

    let report = SiliconRooflineReport {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        model_path: vrc_str,
        profile,
        dgpu_name: hw_after.dgpu_name,
        igpu_name: hw_after.igpu_name,
        dgpu_peak_gbs,
        uma_peak_gbs,
        vram_slots: hw_after.vram_slots,
        total_experts: hw_after.total_experts,
        vram_residency_pct,
        partial_layers: hw_after.partial_layers,
        ctx_size: cfg.ctx_size,
        tokens_decoded: target_tokens,
        dgpu_timestamp_valid_bits: hw_after.dgpu_timestamp_valid_bits,
        igpu_timestamp_valid_bits: hw_after.igpu_timestamp_valid_bits,
        prefill_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_mean_tok_s,
        decode_mean_itl_ms,
        s1a_dgpu_eff_gbs,
        s1a_dgpu_peak_pct,
        s1b_uma_eff_gbs,
        s1b_uma_peak_pct,
        nvme_tier3_reads,
        nvme_tier3_mb,
        nvme_tier3_mb_s,
        s2_dgpu_hw_mean_ms,
        s2_igpu_hw_mean_ms,
        s2_gpu_bubble_pct,
        s3_dual_gpu_overlap_pct,
        s3_mean_hot_moe_hw_ms,
        s3_mean_cold_host_ms,
        s3_mean_overlap_wall_ms,
        s3_zero_cold_splits_merged,
        s4_itl_p50_ms,
        s4_itl_p95_ms,
        s4_itl_p99_ms,
        s4_itl_p999_ms,
        s4_p99_over_p50,
        s4_max_cold_misses_layer,
        s4_cold_misses_hist: hist_total,
        s5a_pcie_sync_rtt_us_per_layer,
        s5b_kv_read_mb_per_tok_mean,
        s5b_kv_bw_share_measured_pct,
        s5b_kv_bw_share_at_2048_pct,
        s5b_kv_bw_share_at_4096_pct,
        s5c_vram_hit_rate_q1_pct,
        s5c_vram_hit_rate_q4_pct,
        s5c_zipf_delta_pp,
        s5c_zipf_lift_vs_static_pp,
        s5c_zipf_swaps: hw_after.zipf_swaps_total,
        s5c_zipf_swap_ms,
        s5c_zipf_thrash_evictions: hw_after.zipf_thrash_evictions,
        s5c_zipf_mmap_fallbacks: hw_after.zipf_mmap_fallbacks,
        s6a_majflt_delta,
        s6a_minflt_delta,
        s6a_rss_mb: rss_mb,
        s6b_clean_tok_s,
        s6b_contended_tok_s,
        s6b_contention_drop_pct,
        s6b_tdp_clock_drop_pct,
        s6b_host_ddr5_drop_pct,
        s6b_detail,
        s7a_first_quarter_tok_s,
        s7a_last_quarter_tok_s,
        s7a_sustained_to_burst_ratio,
        s7b_mean_dgpu_w,
        s7b_mean_apu_w,
        s7b_total_joules,
        s7b_tok_per_joule,
        s7b_mean_dgpu_mhz,
        s7b_mean_igpu_mhz,
        s7b_max_dgpu_temp_c,
        s7b_max_apu_temp_c,
        s7b_thermal_throttled,
        s7_sensor_samples: thermal_samples.len(),
        h1_grammar_mean_us,
        h1_grammar_p99_us,
        h1_grammar_overhead_pct,
        h2_turn1_prefill_ms,
        h2_turn2_prefill_ms,
        h2_turn2_speedup_x,
        h2_prefix_reuse_pct,
        h2_primary_evictions,
        h3_time_to_valid_tool_call_ms,
        h3_tool_tokens,
        h3_tool_json_valid,
        h3_tool_output_preview,
        gates,
        passed_count,
        warn_count,
        fail_count,
        na_count,
    };

    if let Some(ref out_path) = cfg.out_json {
        if let Some(parent) = out_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize silicon roofline JSON: {}", e))?;
        fs::write(out_path, json)
            .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
    }

    Ok(report)
}

pub fn print_silicon_roofline_report(r: &SiliconRooflineReport) {
    println!("\n\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC AUDIT 25 — HARD SILICON ROOFLINE & CODING-HARNESS BRIDGE BENCHMARK             ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════════════════╝\x1b[0m");
    println!("  Model:    {} | Profile: {}", r.model_path, r.profile.label());
    println!(
        "  Silicon:  dGPU={} (peak={:.0} GB/s, ts_bits={}) | iGPU={} (peak={:.0} GB/s, ts_bits={})",
        r.dgpu_name,
        r.dgpu_peak_gbs,
        r.dgpu_timestamp_valid_bits,
        r.igpu_name.as_deref().unwrap_or("none"),
        r.uma_peak_gbs,
        r.igpu_timestamp_valid_bits
    );
    println!(
        "  Residency: {}/{} experts in VRAM ({:.1}%), {} partial layers | ctx={} | N={} decode tok",
        r.vram_slots, r.total_experts, r.vram_residency_pct, r.partial_layers, r.ctx_size, r.tokens_decoded
    );
    println!(
        "  Headline:  Prefill={:.1} tok/s ({:.1} ms, {}t) | Decode={:.1} tok/s (mean ITL={:.2} ms)",
        r.prefill_tok_s, r.prefill_ms, r.prefill_tokens, r.decode_mean_tok_s, r.decode_mean_itl_ms
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    println!(
        "  {:<5} {:<38} {:<34} {:<16} GATE",
        "ID", "INDICATOR", "MEASURED (REAL SILICON)", "THRESHOLD"
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    for g in &r.gates {
        let color = match g.status {
            GateStatus::Pass => "\x1b[32m",
            GateStatus::Warn => "\x1b[33m",
            GateStatus::Fail => "\x1b[31m",
            GateStatus::NotApplicable => "\x1b[90m",
        };
        println!(
            "  {:<5} {:<38} {:<34} {:<16} {}[{}]\x1b[0m",
            g.id,
            g.name,
            g.measured,
            g.threshold,
            color,
            g.status.as_str()
        );
    }
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    if !r.s4_cold_misses_hist.is_empty() && r.partial_layers > 0 {
        println!(
            "  Cold-Misses-per-Partial-Layer Histogram [0..=K]: {:?} (zero-cold merged: {})",
            r.s4_cold_misses_hist, r.s3_zero_cold_splits_merged
        );
    }
    if r.nvme_tier3_reads > 0 {
        println!(
            "  Tier-3 NVMe (io_uring): {} expert reads | {:.1} MiB ({:.1} MiB/s sustained decode)",
            r.nvme_tier3_reads, r.nvme_tier3_mb, r.nvme_tier3_mb_s
        );
    }
    if let Some(ref detail) = r.s6b_detail {
        println!("  S6b Contention Attribution: {}", detail);
    }
    println!(
        "  Tool Call Preview (H3): {}",
        r.h3_tool_output_preview
    );
    println!(
        "  Summary: \x1b[32m{} PASS\x1b[0m | \x1b[33m{} WARN\x1b[0m | \x1b[31m{} FAIL\x1b[0m | {} N/A",
        r.passed_count, r.warn_count, r.fail_count, r.na_count
    );
}
