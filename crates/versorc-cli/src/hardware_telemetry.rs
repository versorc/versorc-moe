// ============================================================================
// VERSORC HARDWARE TELEMETRY SAMPLER
// Zero-Bloatware, Empirical Inspection of All Memories & Compute Cores
// ============================================================================

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct SystemMemorySnapshot {
    pub ram_total_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_used_bytes: u64,
    pub process_rss_bytes: u64,
    pub process_virt_bytes: u64,
    pub dgpu_vram_total_mb: u64,
    pub dgpu_vram_used_mb: u64,
    pub dgpu_power_mw: u64,
    pub dgpu_gfx_mhz: u64,
    pub dgpu_temp_c: u64,
    pub igpu_vram_total_mb: u64,
    pub igpu_vram_used_mb: u64,
    pub igpu_gtt_total_mb: u64,
    pub igpu_gtt_used_mb: u64,
    pub igpu_sclk_mhz: u64,
    pub apu_power_mw: u64,
    pub apu_temp_c: u64,
    pub process_majflt: u64,
}

#[derive(Clone, Debug)]
pub struct CpuTopologyAndLoad {
    pub model_name: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub core_loads_pct: Vec<f32>,
    pub overall_cpu_pct: f32,
    pub simd_description: &'static str,
}

pub fn detect_simd_capabilities() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            "AVX-512 (Host Hardware Active)"
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            "AVX2 + FMA + BMI2 (Host Hardware Active)"
        } else if is_x86_feature_detected!("avx") {
            "AVX (Host Hardware Active)"
        } else if is_x86_feature_detected!("sse4.2") {
            "SSE4.2 (Host Hardware Active)"
        } else {
            "x86_64 Baseline (No Advanced SIMD)"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "ARM NEON (Host Hardware Active)"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "Generic Scalar / SIMD Baseline"
    }
}

impl Default for CpuTopologyAndLoad {
    fn default() -> Self {
        Self {
            model_name: "Generic Processor".to_string(),
            physical_cores: 1,
            logical_threads: 1,
            core_loads_pct: vec![0.0],
            overall_cpu_pct: 0.0,
            simd_description: detect_simd_capabilities(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ComputeEngines {
    pub dgpu_name: String,
    pub igpu_name: String,
    pub mesh_cluster: String,
}

impl Default for ComputeEngines {
    fn default() -> Self {
        Self {
            dgpu_name: "None (Not Present)".to_string(),
            igpu_name: "None (Not Present)".to_string(),
            mesh_cluster: "Single-Node Multi-Tier Local Engine".to_string(),
        }
    }
}

impl ComputeEngines {
    pub fn probe() -> Self {
        let (dgpu, igpu) = match versorc_tiering::probe_vulkan_topology(0.75) {
            Ok(topo) => (
                topo.discrete
                    .map(|d| {
                        if d.supports_rebar {
                            format!(
                                "{} ({} MB VRAM, ReBAR Enabled)",
                                d.device_name,
                                d.total_device_local_bytes / (1024 * 1024)
                            )
                        } else {
                            format!(
                                "{} ({} MB VRAM)",
                                d.device_name,
                                d.total_device_local_bytes / (1024 * 1024)
                            )
                        }
                    })
                    .unwrap_or_else(|| "None (Not Present)".to_string()),
                topo.integrated
                    .map(|i| format!("{} (UMA Unified Memory)", i.device_name))
                    .unwrap_or_else(|| "None (Not Present)".to_string()),
            ),
            Err(_) => (
                "None (Not Present)".to_string(),
                "None (Not Present)".to_string(),
            ),
        };

        Self {
            dgpu_name: dgpu,
            igpu_name: igpu,
            mesh_cluster: "Single-Node Multi-Tier Local Engine".to_string(),
        }
    }
}

struct CpuJiffies {
    busy: u64,
    total: u64,
}

pub struct HardwareTelemetrySampler {
    prev_overall: CpuJiffies,
    prev_cores: Vec<CpuJiffies>,
    pub last_stat_sample: Instant,
    cached_cpu_info: (String, usize, usize),
    cached_engines: ComputeEngines,
    // Async dGPU cache (updated by background thread without blocking render loop)
    dgpu_total_mb: Arc<AtomicU64>,
    dgpu_used_mb: Arc<AtomicU64>,
    dgpu_power_mw: Arc<AtomicU64>,
    dgpu_gfx_mhz: Arc<AtomicU64>,
    dgpu_temp_c: Arc<AtomicU64>,
    pub enabled: Arc<AtomicBool>,
    pub interval_ms: Arc<AtomicU64>,
    cached_snapshot: (SystemMemorySnapshot, CpuTopologyAndLoad, ComputeEngines),
    _bg_worker: Option<std::thread::JoinHandle<()>>,
}

impl Default for HardwareTelemetrySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareTelemetrySampler {
    pub fn new() -> Self {
        Self::with_config(true, 4.0)
    }

    pub fn with_config(enabled: bool, interval_secs: f32) -> Self {
        let cpu_info = Self::detect_cpu_info();
        let logical = cpu_info.2.max(1);

        let engines = ComputeEngines::probe();
        let has_discrete = !engines.dgpu_name.starts_with("None");

        let (init_dgpu_total, init_dgpu_used) =
            if let Ok(topo) = versorc_tiering::probe_vulkan_topology(0.75) {
                if let Some(d) = topo.discrete {
                    (
                        d.total_device_local_bytes / (1024 * 1024),
                        d.heap_usage_bytes / (1024 * 1024),
                    )
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

        let dgpu_total = Arc::new(AtomicU64::new(init_dgpu_total));
        let dgpu_used = Arc::new(AtomicU64::new(init_dgpu_used));
        let dgpu_power = Arc::new(AtomicU64::new(0));
        let dgpu_gfx = Arc::new(AtomicU64::new(0));
        let dgpu_temp = Arc::new(AtomicU64::new(0));

        let dt = dgpu_total.clone();
        let du = dgpu_used.clone();
        let dp = dgpu_power.clone();
        let dg = dgpu_gfx.clone();
        let dtmp = dgpu_temp.clone();
        let is_enabled = Arc::new(AtomicBool::new(enabled));
        let int_ms = Arc::new(AtomicU64::new((interval_secs.max(0.5) * 1000.0) as u64));

        let en_clone = is_enabled.clone();
        let int_clone = int_ms.clone();

        // Spawn a lightweight non-blocking background thread to query nvidia-smi every configured interval
        // ONLY if a discrete GPU was detected.
        let bg = if has_discrete {
            std::thread::Builder::new()
                .name("versorc-dgpu-telemetry".to_string())
                .spawn(move || loop {
                    if en_clone.load(Ordering::Relaxed) {
                        if let Ok(output) = std::process::Command::new("nvidia-smi")
                            .args([
                                "--query-gpu=memory.total,memory.used,power.draw,clocks.current.graphics,temperature.gpu",
                                "--format=csv,noheader,nounits",
                            ])
                            .output()
                        {
                            if output.status.success() {
                                let text = String::from_utf8_lossy(&output.stdout);
                                if let Some(first) = text.lines().next() {
                                    let parts: Vec<&str> = first.trim().split(',').collect();
                                    if parts.len() >= 2 {
                                        if let (Ok(tot), Ok(used)) = (
                                            parts[0].trim().parse::<u64>(),
                                            parts[1].trim().parse::<u64>(),
                                        ) {
                                            dt.store(tot, Ordering::Relaxed);
                                            du.store(used, Ordering::Relaxed);
                                        }
                                    }
                                    if parts.len() >= 5 {
                                        if let Ok(pw) = parts[2].trim().parse::<f64>() {
                                            dp.store((pw * 1000.0).round() as u64, Ordering::Relaxed);
                                        }
                                        if let Ok(mhz) = parts[3].trim().parse::<f64>() {
                                            dg.store(mhz.round() as u64, Ordering::Relaxed);
                                        }
                                        if let Ok(tc) = parts[4].trim().parse::<f64>() {
                                            dtmp.store(tc.round() as u64, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let dur = int_clone.load(Ordering::Relaxed).max(500);
                    std::thread::sleep(Duration::from_millis(dur));
                })
                .ok()
        } else {
            None
        };

        let initial_cores: Vec<CpuJiffies> = (0..logical)
            .map(|_| CpuJiffies { busy: 0, total: 0 })
            .collect();

        let (initial_overall, initial_per_core) = Self::sample_cpu_jiffies_static();

        let mut sampler = Self {
            prev_overall: initial_overall,
            prev_cores: if initial_per_core.is_empty() {
                initial_cores
            } else {
                initial_per_core
            },
            last_stat_sample: Instant::now() - Duration::from_secs(10), // Force first sample
            cached_cpu_info: cpu_info.clone(),
            cached_engines: engines.clone(),
            dgpu_total_mb: dgpu_total,
            dgpu_used_mb: dgpu_used,
            dgpu_power_mw: dgpu_power,
            dgpu_gfx_mhz: dgpu_gfx,
            dgpu_temp_c: dgpu_temp,
            enabled: is_enabled,
            interval_ms: int_ms,
            cached_snapshot: (
                SystemMemorySnapshot::default(),
                CpuTopologyAndLoad {
                    model_name: cpu_info.0.clone(),
                    physical_cores: cpu_info.1,
                    logical_threads: logical,
                    core_loads_pct: vec![0.0; logical],
                    overall_cpu_pct: 0.0,
                    simd_description: detect_simd_capabilities(),
                },
                engines.clone(),
            ),
            _bg_worker: bg,
        };

        let mem = sampler.sample_memory();
        let cpu = sampler.sample_cpu();
        sampler.cached_snapshot = (mem, cpu, engines);
        sampler.last_stat_sample = Instant::now();
        sampler
    }

    pub fn set_enabled(&self, val: bool) {
        self.enabled.store(val, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_interval_secs(&self, secs: f32) {
        self.interval_ms
            .store((secs.max(0.5) * 1000.0) as u64, Ordering::Relaxed);
    }

    pub fn interval_secs(&self) -> f32 {
        self.interval_ms.load(Ordering::Relaxed) as f32 / 1000.0
    }

    fn sample_cpu_jiffies_static() -> (CpuJiffies, Vec<CpuJiffies>) {
        let mut overall = CpuJiffies { busy: 0, total: 0 };
        let mut cores = Vec::new();

        if let Ok(content) = fs::read_to_string("/proc/stat") {
            for line in content.lines() {
                if line.starts_with("cpu ") {
                    overall = parse_stat_line(line);
                } else if line.starts_with("cpu") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if let Some(name) = parts.first() {
                        if name[3..].parse::<usize>().is_ok() {
                            cores.push(parse_stat_line(line));
                        }
                    }
                }
            }
        }
        (overall, cores)
    }

    fn detect_cpu_info() -> (String, usize, usize) {
        let logical_fallback = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let mut model = "Host Processor".to_string();
        let mut physical = logical_fallback;
        let mut logical = logical_fallback;

        if let Ok(content) = fs::read_to_string("/proc/cpuinfo") {
            let mut seen_cores = std::collections::HashSet::new();
            let mut count = 0;
            for line in content.lines() {
                if line.starts_with("model name") {
                    if let Some(name) = line.split(':').nth(1) {
                        model = name.trim().to_string();
                    }
                } else if line.starts_with("core id") {
                    if let Some(id) = line.split(':').nth(1) {
                        seen_cores.insert(id.trim().to_string());
                    }
                } else if line.starts_with("processor") {
                    count += 1;
                }
            }
            if !seen_cores.is_empty() {
                physical = seen_cores.len();
            }
            if count > 0 {
                logical = count;
            }
        }
        (model, physical, logical)
    }

    pub fn sample(&mut self) -> (SystemMemorySnapshot, CpuTopologyAndLoad, ComputeEngines) {
        if !self.enabled.load(Ordering::Relaxed) {
            return self.cached_snapshot.clone();
        }

        let interval = self.interval_ms.load(Ordering::Relaxed);
        if self.last_stat_sample.elapsed() < Duration::from_millis(interval) {
            return self.cached_snapshot.clone();
        }

        let mem = self.sample_memory();
        let cpu = self.sample_cpu();
        let engines = self.cached_engines.clone();
        self.last_stat_sample = Instant::now();
        self.cached_snapshot = (mem, cpu, engines);
        self.cached_snapshot.clone()
    }

    fn sample_memory(&self) -> SystemMemorySnapshot {
        let mut snap = SystemMemorySnapshot::default();

        // 1. Host RAM & Swap from /proc/meminfo
        if let Ok(content) = fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemTotal:") {
                    if let Some(kb) = extract_kb(line) {
                        snap.ram_total_bytes = kb * 1024;
                    }
                } else if line.starts_with("MemAvailable:") {
                    if let Some(kb) = extract_kb(line) {
                        snap.ram_available_bytes = kb * 1024;
                    }
                } else if line.starts_with("SwapTotal:") {
                    if let Some(kb) = extract_kb(line) {
                        snap.swap_total_bytes = kb * 1024;
                    }
                } else if line.starts_with("SwapFree:") {
                    if let Some(kb) = extract_kb(line) {
                        let free_b = kb * 1024;
                        snap.swap_used_bytes = snap.swap_total_bytes.saturating_sub(free_b);
                    }
                }
            }
            snap.ram_used_bytes = snap
                .ram_total_bytes
                .saturating_sub(snap.ram_available_bytes);
        }

        // 2. Process RSS and VIRT from /proc/self/status
        if let Ok(content) = fs::read_to_string("/proc/self/status") {
            for line in content.lines() {
                if line.starts_with("VmSize:") {
                    if let Some(kb) = extract_kb(line) {
                        snap.process_virt_bytes = kb * 1024;
                    }
                } else if line.starts_with("VmRSS:") {
                    if let Some(kb) = extract_kb(line) {
                        snap.process_rss_bytes = kb * 1024;
                    }
                }
            }
        }

        // 3. iGPU VRAM & GTT from sysfs (scans /sys/class/drm/card* dynamically)
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(file_name) = path.file_name().and_then(|s| s.to_str()) {
                    if file_name.starts_with("card") && !file_name.contains('-') {
                        let dev = path.join("device");
                        if let Ok(s) = fs::read_to_string(dev.join("mem_info_vram_total")) {
                            if let Ok(v) = s.trim().parse::<u64>() {
                                if v > 0 {
                                    snap.igpu_vram_total_mb = v / (1024 * 1024);
                                }
                            }
                        }
                        if let Ok(s) = fs::read_to_string(dev.join("mem_info_vram_used")) {
                            if let Ok(v) = s.trim().parse::<u64>() {
                                if v > 0 {
                                    snap.igpu_vram_used_mb = v / (1024 * 1024);
                                }
                            }
                        }
                        if let Ok(s) = fs::read_to_string(dev.join("mem_info_gtt_total")) {
                            if let Ok(v) = s.trim().parse::<u64>() {
                                if v > 0 {
                                    snap.igpu_gtt_total_mb = v / (1024 * 1024);
                                }
                            }
                        }
                        if let Ok(s) = fs::read_to_string(dev.join("mem_info_gtt_used")) {
                            if let Ok(v) = s.trim().parse::<u64>() {
                                if v > 0 {
                                    snap.igpu_gtt_used_mb = v / (1024 * 1024);
                                }
                            }
                        }
                        if let Ok(sclk_raw) = fs::read_to_string(dev.join("pp_dpm_sclk")) {
                            for line in sclk_raw.lines() {
                                if line.contains('*') {
                                    for tok in line.split_whitespace() {
                                        let trimmed = tok.trim_end_matches("Mhz").trim_end_matches("MHz");
                                        if trimmed.len() < tok.len() {
                                            if let Ok(mhz) = trimmed.parse::<u64>() {
                                                snap.igpu_sclk_mhz = mhz;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) {
                            for h in hwmons.flatten() {
                                let hp = h.path();
                                if snap.apu_power_mw == 0 {
                                    let p_raw = fs::read_to_string(hp.join("power1_average"))
                                        .or_else(|_| fs::read_to_string(hp.join("power1_input")));
                                    if let Ok(v) = p_raw {
                                        if let Ok(uw) = v.trim().parse::<u64>() {
                                            snap.apu_power_mw = uw / 1000;
                                        }
                                    }
                                }
                                if snap.apu_temp_c == 0 {
                                    if let Ok(v) = fs::read_to_string(hp.join("temp1_input")) {
                                        if let Ok(mc) = v.trim().parse::<u64>() {
                                            snap.apu_temp_c = mc / 1000;
                                        }
                                    }
                                }
                            }
                        }
                        if snap.igpu_gtt_total_mb > 0 || snap.igpu_vram_total_mb > 0 {
                            break;
                        }
                    }
                }
            }
        }

        // 4. Process major page faults from /proc/self/stat (field 12 -> index 9 after ')')
        if let Ok(raw) = fs::read_to_string("/proc/self/stat") {
            if let Some(rp) = raw.rfind(')') {
                if let Some(mf) = raw[rp + 2..].split_whitespace().nth(9) {
                    if let Ok(v) = mf.parse::<u64>() {
                        snap.process_majflt = v;
                    }
                }
            }
        }

        // 5. NVIDIA dGPU from async atomic cache
        snap.dgpu_vram_total_mb = self.dgpu_total_mb.load(Ordering::Relaxed);
        snap.dgpu_vram_used_mb = self.dgpu_used_mb.load(Ordering::Relaxed);
        snap.dgpu_power_mw = self.dgpu_power_mw.load(Ordering::Relaxed);
        snap.dgpu_gfx_mhz = self.dgpu_gfx_mhz.load(Ordering::Relaxed);
        snap.dgpu_temp_c = self.dgpu_temp_c.load(Ordering::Relaxed);

        snap
    }

    fn sample_cpu(&mut self) -> CpuTopologyAndLoad {
        let (overall, cores) = self.sample_cpu_jiffies();

        let mut core_pcts = Vec::with_capacity(cores.len());
        for (i, cur) in cores.iter().enumerate() {
            let prev = self
                .prev_cores
                .get(i)
                .unwrap_or(&CpuJiffies { busy: 0, total: 0 });
            let d_busy = cur.busy.saturating_sub(prev.busy) as f32;
            let d_tot = cur.total.saturating_sub(prev.total) as f32;
            let pct = if d_tot > 0.0 {
                (d_busy / d_tot) * 100.0
            } else {
                0.0
            };
            core_pcts.push(pct.clamp(0.0, 100.0));
        }

        let d_overall_busy = overall.busy.saturating_sub(self.prev_overall.busy) as f32;
        let d_overall_tot = overall.total.saturating_sub(self.prev_overall.total) as f32;
        let overall_pct = if d_overall_tot > 0.0 {
            (d_overall_busy / d_overall_tot) * 100.0
        } else {
            0.0
        };

        self.prev_overall = overall;
        self.prev_cores = cores;

        CpuTopologyAndLoad {
            model_name: self.cached_cpu_info.0.clone(),
            physical_cores: self.cached_cpu_info.1,
            logical_threads: self.cached_cpu_info.2,
            core_loads_pct: core_pcts,
            overall_cpu_pct: overall_pct.clamp(0.0, 100.0),
            simd_description: detect_simd_capabilities(),
        }
    }

    fn sample_cpu_jiffies(&self) -> (CpuJiffies, Vec<CpuJiffies>) {
        let mut overall = CpuJiffies { busy: 0, total: 0 };
        let mut cores = Vec::new();

        if let Ok(content) = fs::read_to_string("/proc/stat") {
            for line in content.lines() {
                if line.starts_with("cpu ") {
                    overall = parse_stat_line(line);
                } else if line.starts_with("cpu") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if let Some(name) = parts.first() {
                        if name[3..].parse::<usize>().is_ok() {
                            cores.push(parse_stat_line(line));
                        }
                    }
                }
            }
        }
        (overall, cores)
    }
}

fn parse_stat_line(line: &str) -> CpuJiffies {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() >= 5 {
        let user = parts[1].parse::<u64>().unwrap_or(0);
        let nice = parts[2].parse::<u64>().unwrap_or(0);
        let system = parts[3].parse::<u64>().unwrap_or(0);
        let idle = parts[4].parse::<u64>().unwrap_or(0);
        let iowait = parts
            .get(5)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let irq = parts
            .get(6)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let softirq = parts
            .get(7)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let steal = parts
            .get(8)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);

        let busy = user + nice + system + irq + softirq + steal;
        let total = busy + idle + iowait;
        CpuJiffies { busy, total }
    } else {
        CpuJiffies { busy: 0, total: 0 }
    }
}

fn extract_kb(line: &str) -> Option<u64> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() >= 2 {
        parts[1].parse::<u64>().ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardware_telemetry_probes_real_silicon() {
        let mut sampler = HardwareTelemetrySampler::new();
        let (mem, cpu, engines) = sampler.sample();

        // 1. Verify Host RAM
        assert!(
            mem.ram_total_bytes > 1024 * 1024 * 1024,
            "Total RAM must be > 1 GB"
        );
        assert!(mem.ram_available_bytes > 0, "Available RAM must be > 0");
        assert!(
            mem.ram_used_bytes <= mem.ram_total_bytes,
            "Used RAM cannot exceed Total RAM"
        );

        // 2. Verify CPU Topology & Cores
        assert!(cpu.physical_cores >= 1, "Physical cores must be >= 1");
        assert!(
            cpu.logical_threads >= cpu.physical_cores,
            "Logical threads must be >= physical cores"
        );
        assert_eq!(
            cpu.core_loads_pct.len(),
            cpu.logical_threads,
            "Must report load for all logical threads"
        );

        // 3. Verify Compute Engines
        assert!(
            !engines.dgpu_name.is_empty(),
            "dGPU descriptor must be present"
        );
        assert!(
            !engines.igpu_name.is_empty(),
            "iGPU descriptor must be present"
        );
        assert!(
            !engines.mesh_cluster.is_empty(),
            "Mesh descriptor must be present"
        );

        println!("[Empirical Telemetry Verified]");
        println!(
            "  * CPU: {} ({}C/{}T)",
            cpu.model_name, cpu.physical_cores, cpu.logical_threads
        );
        println!(
            "  * RAM: {:.2} GB Total | {:.2} GB Used",
            mem.ram_total_bytes as f64 / 1e9,
            mem.ram_used_bytes as f64 / 1e9
        );
        println!("  * Cores Count: {}", cpu.core_loads_pct.len());
        println!(
            "  * dGPU VRAM: {} MB | iGPU GTT: {} MB",
            mem.dgpu_vram_total_mb, mem.igpu_gtt_total_mb
        );
    }

    #[test]
    fn test_compute_engines_default_has_no_hardcoded_devices() {
        let def = ComputeEngines::default();
        assert_eq!(def.dgpu_name, "None (Not Present)");
        assert_eq!(def.igpu_name, "None (Not Present)");
    }

    #[test]
    fn test_hardware_telemetry_disabled_and_interval() {
        let mut sampler = HardwareTelemetrySampler::with_config(false, 4.0);
        assert!(!sampler.is_enabled());
        assert_eq!(sampler.interval_secs(), 4.0);

        let t0 = Instant::now();
        let (mem, cpu, _) = sampler.sample();
        let elapsed = t0.elapsed();
        // Disabled sample must return the cached snapshot immediately (tolerant of CI VM scheduling jitter)
        assert!(
            elapsed.as_micros() < 5_000,
            "Disabled sample must be instantaneous cache return (got {} us)",
            elapsed.as_micros()
        );
        assert!(mem.ram_total_bytes > 0);
        assert!(cpu.logical_threads > 0);

        // Re-enable and verify interval update
        sampler.set_enabled(true);
        assert!(sampler.is_enabled());
        sampler.set_interval_secs(3.0);
        assert_eq!(sampler.interval_secs(), 3.0);
    }
}
