use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

// ============================================================================
// VERSORC: UNIFIED SYSTEM SUITE & DUAL-BRAIN HTOP COCKPIT
// Designed for AMD Ryzen 7 (16 Threads) + NVIDIA RTX 4050 Dedicated GPU
// ============================================================================

const SHM_HEARTBEAT_PATH: &str = "/dev/shm/versorc_heartbeat";
const SHM_STATUS_PATH: &str = "/dev/shm/hardware_status";
const SHM_MODE_PATH: &str = "/dev/shm/versorc_mode";

static RUNNING: AtomicBool = AtomicBool::new(true);

extern "C" fn sig_handler(_sig: libc::c_int) {
    RUNNING.store(false, Ordering::SeqCst);
}

fn setup_signals() {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::signal(libc::SIGINT, sig_handler as *const () as usize);
        libc::signal(libc::SIGTERM, sig_handler as *const () as usize);
    }
}

// --- MODULE 1: UNIFIED THERMODYNAMIC CONTROLLER (AMD CPU + NVIDIA GPU) ---
struct AmdNvidiaThermalGovernor {
    last_amd_epp: String,
    is_cooling: bool,
}

impl AmdNvidiaThermalGovernor {
    fn new() -> Self {
        Self {
            last_amd_epp: "balance_performance".to_string(),
            is_cooling: false,
        }
    }

    fn read_cpu_temp_mc(&self) -> i64 {
        let mut max_temp_mc = 0i64;

        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let hwmon_path = entry.path();
                let name_path = hwmon_path.join("name");

                let is_amd_sensor = if let Ok(name_content) = fs::read_to_string(&name_path) {
                    let name_str = name_content.trim().to_lowercase();
                    name_str.contains("k10temp")
                        || name_str.contains("zenpower")
                        || name_str.contains("acpitz")
                } else {
                    false
                };

                if is_amd_sensor {
                    if let Ok(file_entries) = fs::read_dir(&hwmon_path) {
                        for file_entry in file_entries.flatten() {
                            let fname = file_entry.file_name();
                            let name_str = fname.to_string_lossy();
                            if name_str.starts_with("temp") && name_str.ends_with("_input") {
                                if let Ok(content) = fs::read_to_string(file_entry.path()) {
                                    if let Ok(val) = content.trim().parse::<i64>() {
                                        if val > max_temp_mc {
                                            max_temp_mc = val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if max_temp_mc == 0 {
            if let Ok(content) = fs::read_to_string("/sys/class/thermal/thermal_zone0/temp") {
                if let Ok(val) = content.trim().parse::<i64>() {
                    max_temp_mc = val;
                }
            }
        }

        if max_temp_mc > 0 {
            max_temp_mc
        } else {
            // Conservative fallback to 50°C if sensors temporarily stall
            50_000
        }
    }

    fn read_gpu_temp_mc(&self) -> i64 {
        if is_nvidia_gpu_suspended() {
            return 35_000;
        }

        // 1. Try sysfs in NVIDIA card hwmon
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let name_path = entry.path().join("name");
                if let Ok(name) = fs::read_to_string(name_path) {
                    if name.trim().to_lowercase().contains("nvidia") {
                        let temp_path = entry.path().join("temp1_input");
                        if let Ok(content) = fs::read_to_string(temp_path) {
                            if let Ok(val) = content.trim().parse::<i64>() {
                                return val;
                            }
                        }
                    }
                }
            }
        }

        // 2. Fast fallback via nvidia-smi
        let output = Command::new("nvidia-smi")
            .args([
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output();

        if let Ok(out) = output {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                if let Ok(temp_c) = stdout.trim().parse::<i64>() {
                    return temp_c * 1000;
                }
            }
        }

        35_000
    }

    fn set_amd_epp(&mut self, epp_mode: &str) {
        if self.last_amd_epp != epp_mode {
            if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name_str = name.to_string_lossy();
                    if name_str.starts_with("cpu")
                        && name_str[3..].chars().all(|c| c.is_ascii_digit())
                    {
                        let epp_path = entry.path().join("cpufreq/energy_performance_preference");
                        if epp_path.exists() {
                            let _ = fs::write(&epp_path, epp_mode);
                        }
                    }
                }
            }

            // Also synchronize with operating system power-profiles-daemon
            let pctl_profile = match epp_mode {
                "power" => "power-saver",
                "balance_power" => "power-saver",
                _ => "balanced",
            };
            let _ = Command::new("powerprofilesctl")
                .args(["set", pctl_profile])
                .output();

            self.last_amd_epp = epp_mode.to_string();
        }
    }

    fn run_cycle(&mut self) {
        let cpu_temp_mc = self.read_cpu_temp_mc();
        let gpu_temp_mc = self.read_gpu_temp_mc();
        let max_temp_mc = cpu_temp_mc.max(gpu_temp_mc);

        if !self.is_cooling && max_temp_mc >= 72_000 {
            self.is_cooling = true;
            self.set_amd_epp("power");
            println!("[THERMAL-PACEMAKER] Thermal Diastole Activated (CPU: {} C | GPU: {} C). Profile: POWER.", cpu_temp_mc / 1000, gpu_temp_mc / 1000);
        } else if self.is_cooling && max_temp_mc <= 52_000 {
            self.is_cooling = false;
            self.set_amd_epp("balance_power");
            println!("[THERMAL-PACEMAKER] Thermal Systole Restored (CPU: {} C | GPU: {} C). Profile: BALANCED.", cpu_temp_mc / 1000, gpu_temp_mc / 1000);
        }
    }
}

// --- MODULE 2: STACCATO v25.0 ADAPTIVE RHYTHMIC ENGINE (NATIVE RUST) ---
struct StaccatoEngine {
    pub pulse_intensity: Arc<AtomicU8>,
}

impl StaccatoEngine {
    fn new() -> Self {
        Self {
            pulse_intensity: Arc::new(AtomicU8::new(0)),
        }
    }

    fn start_rhythmic_pulse(&self) {
        let intensity_ref = self.pulse_intensity.clone();

        thread::spawn(move || {
            let mut in_panic = false;

            while RUNNING.load(Ordering::Relaxed) {
                let cycle_start = Instant::now();

                let mode = fs::read_to_string(SHM_MODE_PATH)
                    .unwrap_or_else(|_| "comfort".to_string())
                    .trim()
                    .to_lowercase();

                let target_burst_ratio_x1000 = if mode == "boost" { 400u64 } else { 50u64 };

                let temp_mc = Self::read_temp_mc();
                let load_x100 = UniversalHarmonicGovernor::read_load_avg_x100();

                let (burst_ratio_x1000, peak_target) = if temp_mc > 75_000 || load_x100 > 1200 {
                    if !in_panic {
                        let current_user =
                            env::var("USER").unwrap_or_else(|_| "versorc".to_string());
                        let _ = Command::new("pkill")
                            .args(["-CONT", "-u", &current_user])
                            .output();
                        in_panic = true;
                        println!("[STACCATO] Panic/Failsafe mode activated. Resuming threads (User: {}).", current_user);
                    }
                    (10u64, 48u8)
                } else if temp_mc > 62_000 {
                    in_panic = false;
                    let target_peak = if mode == "boost" { 160u8 } else { 96u8 };
                    (target_burst_ratio_x1000 / 2, target_peak)
                } else {
                    in_panic = false;
                    let target_peak = if mode == "boost" { 160u8 } else { 96u8 };
                    (target_burst_ratio_x1000, target_peak)
                };

                let cycle_us = 33_000u64;
                let burst_us = (cycle_us * burst_ratio_x1000) / 1000;
                let ramp_us = 10_000u64.min((burst_us * 300) / 1000);
                let hold_us = burst_us.saturating_sub(ramp_us);
                let rest_us = cycle_us.saturating_sub(burst_us);

                let steps = 10u64;
                let step_us = ramp_us / steps;
                for step in 1..=steps {
                    let intensity = ((step * peak_target as u64) / steps) as u8;
                    Self::write_shm_intensity(intensity);
                    intensity_ref.store(intensity, Ordering::Relaxed);
                    if step_us > 0 {
                        thread::sleep(Duration::from_micros(step_us));
                    }
                }

                Self::write_shm_intensity(peak_target);
                intensity_ref.store(peak_target, Ordering::Relaxed);
                if hold_us > 0 {
                    thread::sleep(Duration::from_micros(hold_us));
                }

                Self::write_shm_intensity(0x00);
                intensity_ref.store(0x00, Ordering::Relaxed);

                let elapsed_us = cycle_start.elapsed().as_micros() as u64;
                let remaining_us = cycle_us.saturating_sub(elapsed_us).min(rest_us);
                if remaining_us > 0 {
                    thread::sleep(Duration::from_micros(remaining_us));
                }
            }
        });
    }

    fn write_shm_intensity(val: u8) {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(SHM_HEARTBEAT_PATH)
        {
            let _ = f.write_all(&[val]);
            let _ = f.flush();
        }
    }

    fn read_temp_mc() -> i64 {
        // 1. Try thermal_zone0
        if let Ok(content) = fs::read_to_string("/sys/class/thermal/thermal_zone0/temp") {
            if let Ok(val) = content.trim().parse::<i64>() {
                if val > 0 {
                    return val;
                }
            }
        }
        // 2. Fallback to AMD hwmon (k10temp)
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let temp_path = entry.path().join("temp1_input");
                if let Ok(c) = fs::read_to_string(temp_path) {
                    if let Ok(val) = c.trim().parse::<i64>() {
                        if val > 0 {
                            return val;
                        }
                    }
                }
            }
        }
        50_000 // Conservative safety fallback (50C) if all hardware sensors temporarily fail
    }
}

// --- MODULE 3: AMD RYZEN + NVIDIA HARMONIC GOVERNOR ---
struct UniversalHarmonicGovernor {
    last_temp_mc: i64,
    last_tick: Instant,
    high_load_secs: u32,
    mode: String,
}

impl UniversalHarmonicGovernor {
    fn new() -> Self {
        Self {
            last_temp_mc: 45_000,
            last_tick: Instant::now(),
            high_load_secs: 0,
            mode: "comfort".to_string(),
        }
    }

    fn inspect(&mut self, current_temp_mc: i64, thermal_gov: &mut AmdNvidiaThermalGovernor) {
        let now = Instant::now();
        let dt_ms = now.duration_since(self.last_tick).as_millis() as i64;
        self.last_tick = now;

        let dt_sec = if dt_ms > 0 { dt_ms } else { 1000 };
        let delta_t_mc = current_temp_mc - self.last_temp_mc;
        let d_t_dt_mc_per_sec = (delta_t_mc * 1000) / dt_sec;
        self.last_temp_mc = current_temp_mc;

        let load_x100 = Self::read_load_avg_x100();

        if current_temp_mc >= 75_000 {
            if self.mode != "comfort" {
                println!("[HARMONIC-GOVERNOR] Thermodynamic limit exceeded ({} C). Forcing COMFORT (AMD EPP power).", current_temp_mc / 1000);
                self.mode = "comfort".to_string();
                thermal_gov.set_amd_epp("power");
                let _ = fs::write(SHM_MODE_PATH, "comfort");
            }
            self.high_load_secs = 0;
        } else if current_temp_mc >= 65_000 && d_t_dt_mc_per_sec > 600 {
            if self.mode != "comfort" {
                println!("[HARMONIC-GOVERNOR] Accelerated thermal inertia (+{} mC/s). Damping in COMFORT.", d_t_dt_mc_per_sec);
                self.mode = "comfort".to_string();
                thermal_gov.set_amd_epp("balance_power");
                let _ = fs::write(SHM_MODE_PATH, "comfort");
            }
        } else {
            if load_x100 > 800 {
                self.high_load_secs += 1;
            } else {
                self.high_load_secs = self.high_load_secs.saturating_sub(1);
            }

            if self.high_load_secs >= 10 && self.mode != "boost" {
                println!("[HARMONIC-GOVERNOR] Sustained demand detected. Activating BOOST (AMD EPP balance_performance).");
                self.mode = "boost".to_string();
                thermal_gov.set_amd_epp("balance_performance");
                let _ = fs::write(SHM_MODE_PATH, "boost");
            } else if self.high_load_secs == 0 && self.mode != "comfort" {
                println!("[HARMONIC-GOVERNOR] System stabilized. Entering COMFORT (AMD EPP balance_power).");
                self.mode = "comfort".to_string();
                thermal_gov.set_amd_epp("balance_power");
                let _ = fs::write(SHM_MODE_PATH, "comfort");
            }
        }
    }

    fn read_load_avg_x100() -> u64 {
        if let Ok(content) = fs::read_to_string("/proc/loadavg") {
            let parts: Vec<&str> = content.split_whitespace().collect();
            if !parts.is_empty() {
                if let Ok(val) = parts[0].parse::<f64>() {
                    return (val * 100.0) as u64;
                }
            }
        }
        0
    }
}

// --- MODULE 4: OMNIENGINE ---
struct OmniEngine {
    seen_pids: HashSet<i32>,
}

impl OmniEngine {
    fn new() -> Self {
        Self {
            seen_pids: HashSet::new(),
        }
    }

    fn inspect_processes(&mut self) {
        if let Ok(entries) = fs::read_dir("/proc") {
            let mut current_pids = HashSet::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if let Ok(pid) = name_str.parse::<i32>() {
                    if pid < 100 {
                        continue;
                    }
                    current_pids.insert(pid);
                }
            }
            self.seen_pids.retain(|p| current_pids.contains(p));
        }
    }
}

// --- MODULE 5: HARDWARE WATCHDOG (PHYSICAL BATTERY BAT0/BAT1) ---
struct HardwareWatchdog;

impl HardwareWatchdog {
    fn inspect() {
        if let Some(voltage_mv) = Self::read_battery_voltage_mv() {
            if voltage_mv < 7000 {
                println!("[WATCHDOG] Critical battery voltage: {} mV", voltage_mv);
                let _ = fs::write(SHM_STATUS_PATH, "EMERGENCY_VOLTAGE");
            } else {
                let _ = fs::write(SHM_STATUS_PATH, "OK");
            }
        } else {
            let _ = fs::write(SHM_STATUS_PATH, "AC_ONLINE");
        }
    }

    fn read_battery_voltage_mv() -> Option<u64> {
        // Physical battery interface reading (BAT1 / BAT0)
        if let Ok(content) = fs::read_to_string("/sys/class/power_supply/BAT1/voltage_now") {
            if let Ok(uvolts) = content.trim().parse::<u64>() {
                return Some(uvolts / 1000);
            }
        } else if let Ok(content) = fs::read_to_string("/sys/class/power_supply/BAT0/voltage_now") {
            if let Ok(uvolts) = content.trim().parse::<u64>() {
                return Some(uvolts / 1000);
            }
        }
        None // No battery (Desktop / Server / Direct AC Power)
    }
}

// --- MODULE 6: DEDICATED NVIDIA RTX GPU METRICS ---
struct NvidiaGpuMetrics {
    utilization_pct: u32,
    temp_c: u32,
    mem_used_mb: u32,
    mem_total_mb: u32,
    driver_version: String,
}

fn is_nvidia_gpu_suspended() -> bool {
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        for entry in entries.flatten() {
            let path = entry.path();
            let vendor_path = path.join("vendor");
            if let Ok(vendor) = fs::read_to_string(vendor_path) {
                if vendor.trim().to_lowercase().contains("0x10de") {
                    let runtime_path = path.join("power/runtime_status");
                    if let Ok(status) = fs::read_to_string(runtime_path) {
                        if status.trim().to_lowercase().contains("suspended") {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn query_nvidia_driver_version() -> String {
    if let Ok(content) = fs::read_to_string("/proc/driver/nvidia/version") {
        if let Some(line) = content.lines().next() {
            if let Some(start) = line.find("NVRM version:") {
                let rest = &line[start + 13..];
                let ver: String = rest.split_whitespace().next().unwrap_or("").to_string();
                if !ver.is_empty() {
                    return format!("NVIDIA {}", ver);
                }
            }
        }
    }
    "NVIDIA Driver".to_string()
}

fn query_nvidia_rtx_metrics() -> NvidiaGpuMetrics {
    let driver_ver = query_nvidia_driver_version();

    if is_nvidia_gpu_suspended() {
        return NvidiaGpuMetrics {
            utilization_pct: 0,
            temp_c: 0,
            mem_used_mb: 0,
            mem_total_mb: 6144,
            driver_version: driver_ver,
        };
    }

    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(out) = output {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = stdout.trim().split(',').map(|s| s.trim()).collect();
            if parts.len() >= 4 {
                let util = parts[0].parse::<u32>().unwrap_or(0);
                let temp = parts[1].parse::<u32>().unwrap_or(0);
                let mem_used = parts[2].parse::<u32>().unwrap_or(0);
                let mem_total = parts[3].parse::<u32>().unwrap_or(6144);
                let ver_str = if parts.len() >= 5 {
                    format!("NVIDIA {}", parts[4])
                } else {
                    driver_ver
                };
                return NvidiaGpuMetrics {
                    utilization_pct: util,
                    temp_c: temp,
                    mem_used_mb: mem_used,
                    mem_total_mb: mem_total,
                    driver_version: ver_str,
                };
            }
        }
    }

    NvidiaGpuMetrics {
        utilization_pct: 0,
        temp_c: 0,
        mem_used_mb: 0,
        mem_total_mb: 6144,
        driver_version: driver_ver,
    }
}

// ============================================================================
// INTERACTIVE PROCESS INSPECTION
// ============================================================================
#[derive(Clone)]
struct ProcessInfo {
    pid: i32,
    user: String,
    mem_kb: u64,
    cmd: String,
}

fn resolve_username_from_uid(uid: u32) -> String {
    if let Ok(content) = fs::read_to_string("/etc/passwd") {
        for line in content.lines() {
            let parts: Vec<&str> = line.split(':').collect();
            if parts.len() >= 3 {
                if let Ok(parsed_uid) = parts[2].parse::<u32>() {
                    if parsed_uid == uid {
                        return parts[0].to_string();
                    }
                }
            }
        }
    }
    format!("uid_{}", uid)
}

fn is_process_using_gpu(pid: i32, cmd_lower: &str) -> bool {
    // 1. Precise detection by open file descriptors (/dev/nvidia* or /dev/dri/*)
    let fd_dir = format!("/proc/{}/fd", pid);
    if let Ok(entries) = fs::read_dir(fd_dir) {
        for entry in entries.flatten() {
            if let Ok(link) = fs::read_link(entry.path()) {
                let link_str = link.to_string_lossy().to_lowercase();
                if link_str.contains("/dev/nvidia")
                    || link_str.contains("/dev/dri/card")
                    || link_str.contains("/dev/dri/render")
                {
                    return true;
                }
            }
        }
    }

    // 2. Heuristic fallback if /proc/[pid]/fd permissions are restricted
    cmd_lower.contains("nvidia")
        || cmd_lower.contains("cuda")
        || cmd_lower.contains("vulkan")
        || cmd_lower.contains("gnome-shell")
}

fn fetch_process_list() -> (Vec<ProcessInfo>, Vec<ProcessInfo>) {
    let mut cpu_procs = Vec::new();
    let mut gpu_procs = Vec::new();

    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if let Ok(pid) = name_str.parse::<i32>() {
                if pid < 1 {
                    continue;
                }
                let path = entry.path();
                let status_path = path.join("status");
                let cmdline_path = path.join("cmdline");

                let mut user = "user".to_string();
                let mut mem_kb = 0u64;

                if let Ok(status_str) = fs::read_to_string(status_path) {
                    for line in status_str.lines() {
                        if line.starts_with("Uid:") {
                            let parts: Vec<&str> = line.split_whitespace().collect();
                            if parts.len() >= 2 {
                                if let Ok(uid) = parts[1].parse::<u32>() {
                                    user = resolve_username_from_uid(uid);
                                }
                            }
                        } else if line.starts_with("VmRSS:") {
                            let parts: Vec<&str> = line.split_whitespace().collect();
                            if parts.len() >= 2 {
                                mem_kb = parts[1].parse().unwrap_or(0);
                            }
                        }
                    }
                }

                let mut cmd = String::new();
                if let Ok(cmd_bytes) = fs::read(cmdline_path) {
                    let parts: Vec<String> = cmd_bytes
                        .split(|&b| b == 0)
                        .filter(|s| !s.is_empty())
                        .map(|s| String::from_utf8_lossy(s).to_string())
                        .collect();
                    cmd = parts.join(" ");
                }

                if cmd.is_empty() {
                    if let Ok(comm) = fs::read_to_string(path.join("comm")) {
                        cmd = format!("[{}]", comm.trim());
                    }
                }

                if !cmd.is_empty() {
                    let cmd_lower = cmd.to_lowercase();
                    let is_gpu = is_process_using_gpu(pid, &cmd_lower);

                    let item = ProcessInfo {
                        pid,
                        user,
                        mem_kb,
                        cmd,
                    };

                    if is_gpu {
                        gpu_procs.push(item);
                    } else {
                        cpu_procs.push(item);
                    }
                }
            }
        }
    }

    cpu_procs.sort_by_key(|p| std::cmp::Reverse(p.mem_kb));
    gpu_procs.sort_by_key(|p| std::cmp::Reverse(p.mem_kb));
    cpu_procs.truncate(8);
    gpu_procs.truncate(8);

    (cpu_procs, gpu_procs)
}

struct CpuCoreStat {
    total: u64,
    idle: u64,
}

fn read_per_core_stats() -> Vec<CpuCoreStat> {
    let mut stats = Vec::new();
    if let Ok(content) = fs::read_to_string("/proc/stat") {
        for line in content.lines() {
            if line.starts_with("cpu")
                && line.len() > 3
                && line.chars().nth(3).unwrap().is_ascii_digit()
            {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 5 {
                    let user: u64 = parts[1].parse().unwrap_or(0);
                    let nice: u64 = parts[2].parse().unwrap_or(0);
                    let sys: u64 = parts[3].parse().unwrap_or(0);
                    let idle: u64 = parts[4].parse().unwrap_or(0);
                    let iowait: u64 = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let irq: u64 = parts.get(6).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let softirq: u64 = parts.get(7).and_then(|s| s.parse().ok()).unwrap_or(0);

                    let total = user + nice + sys + idle + iowait + irq + softirq;
                    stats.push(CpuCoreStat { total, idle });
                }
            }
        }
    }
    stats
}

fn enable_raw_mode() -> Option<libc::termios> {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut orig_termios: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(libc::STDIN_FILENO, &mut orig_termios) == 0 {
            let mut raw = orig_termios;
            raw.c_lflag &= !(libc::ECHO | libc::ICANON);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 1;
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw);
            return Some(orig_termios);
        }
    }
    None
}

fn disable_raw_mode(orig_termios: Option<libc::termios>) {
    if let Some(orig) = orig_termios {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig);
        }
    }
}

// ============================================================================
// DASHBOARD DUAL-BRAIN HTOP COCKPIT (`ch` - AMD RYZEN 16T + NVIDIA RTX 4050)
// ============================================================================
fn run_terminal_cockpit_dashboard() {
    let orig_termios = enable_raw_mode();
    let thermal_gov = AmdNvidiaThermalGovernor::new();

    let mut selected_idx = 0usize;
    let mut kill_message: Option<String> = None;

    let mut prev_cpu_stats = read_per_core_stats();

    while RUNNING.load(Ordering::Relaxed) {
        let (cpu_procs, gpu_procs) = fetch_process_list();

        let mut all_procs = Vec::new();
        all_procs.extend(cpu_procs.clone());
        all_procs.extend(gpu_procs.clone());

        if selected_idx >= all_procs.len() && !all_procs.is_empty() {
            selected_idx = all_procs.len() - 1;
        }

        print!("\x1B[2J\x1B[H");

        let curr_cpu_stats = read_per_core_stats();
        let num_cores = curr_cpu_stats.len().min(16);
        let mut cpu_percents = vec![0.0f64; num_cores];
        for i in 0..num_cores {
            if i < curr_cpu_stats.len() && i < prev_cpu_stats.len() {
                let d_total = curr_cpu_stats[i]
                    .total
                    .saturating_sub(prev_cpu_stats[i].total) as f64;
                let d_idle = curr_cpu_stats[i]
                    .idle
                    .saturating_sub(prev_cpu_stats[i].idle) as f64;
                if d_total > 0.0 {
                    cpu_percents[i] = ((d_total - d_idle) / d_total * 100.0).clamp(0.0, 100.0);
                }
            }
        }
        prev_cpu_stats = curr_cpu_stats;

        let nvidia_metrics = query_nvidia_rtx_metrics();

        let cpu_temp_mc = thermal_gov.read_cpu_temp_mc();
        let cpu_temp_c = cpu_temp_mc as f64 / 1000.0;
        let battery_mv = HardwareWatchdog::read_battery_voltage_mv();
        let load_x100 = UniversalHarmonicGovernor::read_load_avg_x100();
        let load_float = load_x100 as f64 / 100.0;

        let mode = fs::read_to_string(SHM_MODE_PATH).unwrap_or_else(|_| "comfort".to_string());
        let hw_status = fs::read_to_string(SHM_STATUS_PATH).unwrap_or_else(|_| "OK".to_string());

        let heartbeat_val = if let Ok(mut f) = fs::File::open(SHM_HEARTBEAT_PATH) {
            let mut buf = [0u8; 1];
            if f.read_exact(&mut buf).is_ok() {
                buf[0]
            } else {
                0
            }
        } else {
            0
        };

        println!("\x1B[1;36m================================================================================\x1B[0m");
        println!("\x1B[1;32m   CNET VERSORC COCKPIT v25.0 \x1B[0m | \x1B[1;33mAMD Ryzen 7 (16 Threads) + NVIDIA RTX 4050\x1B[0m");
        println!("\x1B[1;36m================================================================================\x1B[0m");

        println!("\x1B[1;34m [AMD RYZEN 7 (16 CPU THREADS)] \x1B[0m      \x1B[1;35m [NVIDIA GEFORCE RTX 4050 DEDICATED] \x1B[0m");

        let display_rows = 8;
        for r in 0..display_rows {
            let c_left = r;
            let c_right = r + 8;

            let pct_left = if c_left < cpu_percents.len() {
                cpu_percents[c_left]
            } else {
                0.0
            };
            let w_left = ((pct_left as usize) * 10) / 100;
            let bar_left = format!(
                "[{}{}{}]",
                "\x1B[1;32m",
                "|".repeat(w_left),
                " ".repeat(10 - w_left)
            );

            if c_right < cpu_percents.len() {
                let pct_right = cpu_percents[c_right];
                let w_right = ((pct_right as usize) * 10) / 100;
                let bar_right = format!(
                    "[{}{}{}]",
                    "\x1B[1;32m",
                    "|".repeat(w_right),
                    " ".repeat(10 - w_right)
                );

                if r == 0 {
                    let gpu_w = ((nvidia_metrics.utilization_pct as usize) * 12) / 100;
                    let gpu_bar = format!(
                        "[{}{}{}]",
                        "\x1B[1;35m",
                        "|".repeat(gpu_w),
                        " ".repeat(12 - gpu_w)
                    );
                    println!(
                        " T{:<2} {} {:>4.0}% | T{:<2} {} {:>4.0}% | GPU Util : {} {:>3}%",
                        c_left,
                        bar_left,
                        pct_left,
                        c_right,
                        bar_right,
                        pct_right,
                        gpu_bar,
                        nvidia_metrics.utilization_pct
                    );
                } else if r == 1 {
                    println!(" T{:<2} {} {:>4.0}% | T{:<2} {} {:>4.0}% | GPU Temp : \x1B[1;31m{} C\x1B[0m", 
                             c_left, bar_left, pct_left, c_right, bar_right, pct_right, nvidia_metrics.temp_c);
                } else if r == 2 {
                    println!(" T{:<2} {} {:>4.0}% | T{:<2} {} {:>4.0}% | VRAM Usage: \x1B[1;33m{} / {} MB\x1B[0m", 
                             c_left, bar_left, pct_left, c_right, bar_right, pct_right, nvidia_metrics.mem_used_mb, nvidia_metrics.mem_total_mb);
                } else if r == 3 {
                    println!(" T{:<2} {} {:>4.0}% | T{:<2} {} {:>4.0}% | Driver   : \x1B[1;36m{:<20}\x1B[0m", 
                             c_left, bar_left, pct_left, c_right, bar_right, pct_right, nvidia_metrics.driver_version);
                } else {
                    println!(" T{:<2} {} {:>4.0}% | T{:<2} {} {:>4.0}% | Kernel EPP: \x1B[1;32mamd-pstate active\x1B[0m", 
                             c_left, bar_left, pct_left, c_right, bar_right, pct_right);
                }
            }
        }

        println!("\x1B[1;36m--------------------------------------------------------------------------------\x1B[0m");
        let bat_str = match battery_mv {
            Some(mv) => format!("{:.2}V", mv as f64 / 1000.0),
            None => "AC-Online".to_string(),
        };
        let gpu_temp_str = if nvidia_metrics.temp_c > 0 {
            format!("{} C", nvidia_metrics.temp_c)
        } else {
            "Sleep".to_string()
        };

        println!("\x1B[1;34m[THERMODYNAMICS]\x1B[0m Temp CPU: \x1B[1;31m{:.1} C\x1B[0m | Temp GPU: \x1B[1;35m{}\x1B[0m | Power: \x1B[1;32m{}\x1B[0m | Load: \x1B[1;33m{:.2}\x1B[0m | Mode: \x1B[1;35m{}\x1B[0m", 
                 cpu_temp_c, gpu_temp_str, bat_str, load_float, mode.trim().to_uppercase());

        let heart_bar_width = ((heartbeat_val as usize) * 18) / 255;
        let heart_bar = "|".repeat(heart_bar_width);
        let heart_space = " ".repeat(18 - heart_bar_width);
        println!("\x1B[1;34m[STACCATO HEARTBEAT]\x1B[0m Pulse: {} [\x1B[1;36m\x1B[1;36m{}\x1B[0m{}] | IPC: \x1B[1;32m{}\x1B[0m", 
                 heartbeat_val, heart_bar, heart_space, hw_status.trim());

        if let Some(ref msg) = kill_message {
            println!("\n\x1B[1;41;37m {} \x1B[0m", msg);
        }

        println!("\n\x1B[1;37;44m DOMAIN: CPU AMD RYZEN (HOST PROCESSES)                                        \x1B[0m");
        for (idx, proc) in cpu_procs.iter().enumerate() {
            let global_idx = idx;
            let is_selected = global_idx == selected_idx;
            let mem_mb = proc.mem_kb as f64 / 1024.0;
            let truncated_cmd: String = proc.cmd.chars().take(45).collect();

            if is_selected {
                println!(
                    "\x1B[1;30;47m > {:<6} {:<8} {:<10.1} {:<45} < \x1B[0m",
                    proc.pid, proc.user, mem_mb, truncated_cmd
                );
            } else {
                println!(
                    "   {:<6} {:<8} {:<10.1} {:<45}",
                    proc.pid, proc.user, mem_mb, truncated_cmd
                );
            }
        }

        println!("\x1B[1;37;45m DOMAIN: GPU NVIDIA RTX 4050 (VULKAN / CUDA / GRAPHICS PROCESSES)             \x1B[0m");
        for (idx, proc) in gpu_procs.iter().enumerate() {
            let global_idx = cpu_procs.len() + idx;
            let is_selected = global_idx == selected_idx;
            let mem_mb = proc.mem_kb as f64 / 1024.0;
            let truncated_cmd: String = proc.cmd.chars().take(45).collect();

            if is_selected {
                println!(
                    "\x1B[1;30;47m > {:<6} {:<8} {:<10.1} {:<45} < \x1B[0m",
                    proc.pid, proc.user, mem_mb, truncated_cmd
                );
            } else {
                println!(
                    "   {:<6} {:<8} {:<10.1} {:<45}",
                    proc.pid, proc.user, mem_mb, truncated_cmd
                );
            }
        }

        println!("\x1B[1;36m================================================================================\x1B[0m");
        println!("\x1B[1;33m [Flechas ↑/↓: Navegar]  [k / Enter: MATAR PROCESO]  [q / Ctrl+C: SALIR] \x1B[0m");

        let mut input_buf = [0u8; 8];
        #[cfg(target_os = "linux")]
        unsafe {
            let bytes_read = libc::read(
                libc::STDIN_FILENO,
                input_buf.as_mut_ptr() as *mut libc::c_void,
                input_buf.len(),
            );
            if bytes_read > 0 {
                let bytes = &input_buf[..bytes_read as usize];
                if bytes == b"q" || bytes == b"\x03" {
                    disable_raw_mode(orig_termios);
                    print!("\x1B[2J\x1B[H");
                    let _ = std::io::stdout().flush();
                    std::process::exit(0);
                } else if bytes == b"\x1b[A" {
                    selected_idx = selected_idx.saturating_sub(1);
                } else if bytes == b"\x1b[B" {
                    if selected_idx + 1 < all_procs.len() {
                        selected_idx += 1;
                    }
                } else if (bytes == b"k" || bytes == b"\r" || bytes == b"\n")
                    && selected_idx < all_procs.len()
                {
                    let target_proc = &all_procs[selected_idx];
                    let res = libc::kill(target_proc.pid, libc::SIGKILL);
                    if res == 0 {
                        kill_message = Some(format!(
                            "Proceso {} ({}) terminado exitosamente",
                            target_proc.pid,
                            target_proc.cmd.chars().take(20).collect::<String>()
                        ));
                    } else {
                        kill_message = Some(format!("Fallo al matar proceso {}", target_proc.pid));
                    }
                }
            }
        }

        thread::sleep(Duration::from_millis(400));
    }

    disable_raw_mode(orig_termios);
    print!("\x1B[2J\x1B[H");
    let _ = std::io::stdout().flush();
    std::process::exit(0);
}

fn main() {
    setup_signals();
    let args: Vec<String> = env::args().collect();

    if args.len() > 1 && (args[1] == "ch" || args[1] == "--dashboard" || args[1] == "dashboard") {
        run_terminal_cockpit_dashboard();
        return;
    }

    println!("=== CNET UNIFIED SYSTEM SUITE v25.0 (AMD RYZEN + NVIDIA RTX RUST) ===");
    println!(
        "[ORCHESTRATION] Servidor de Gobernancia Segura: AMD-Pstate EPP + NVML + Staccato Pulse"
    );

    let mut thermal_gov = AmdNvidiaThermalGovernor::new();
    let staccato = StaccatoEngine::new();
    let mut harmonic_governor = UniversalHarmonicGovernor::new();
    let mut omni_engine = OmniEngine::new();
    let mut core_rotator = versorc_sys::thermal_core_rotator::ThermalCoreRotator::new(30);

    let mut whitelist = versorc_sys::permissive_whitelist::PermissiveWhitelist::new();

    staccato.start_rhythmic_pulse();
    versorc_sys::hardware_fan_curve::HardwareFanCurve::apply_proactive_curve();

    let mut cycle_count = 0u64;

    while RUNNING.load(Ordering::Relaxed) {
        let current_temp_mc = thermal_gov.read_cpu_temp_mc();
        let is_permissive = whitelist.scan_and_evaluate();

        if is_permissive {
            // NATIVE PERMISSIVE MODE (FPU / GAMING / CRITICAL PROCESSES):
            // 1. Zero clock throttling or core pinning interference.
            // 2. Thermal control 100% delegated to proactive hardware fan curves.
            let _ = fs::write(
                SHM_MODE_PATH,
                "PERMISSIVE_PASSTHROUGH (Native Drivers Active)",
            );
            if cycle_count.is_multiple_of(3) {
                versorc_sys::hardware_fan_curve::HardwareFanCurve::apply_proactive_curve();
            }
        } else {
            // STANDARD SYSTEM MODE
            thermal_gov.run_cycle();
            harmonic_governor.inspect(current_temp_mc, &mut thermal_gov);
            core_rotator.tick_and_rotate();

            if cycle_count.is_multiple_of(3) {
                omni_engine.inspect_processes();
                HardwareWatchdog::inspect();
                versorc_sys::hardware_fan_curve::HardwareFanCurve::apply_proactive_curve();
            }
        }

        cycle_count += 1;
        // Standard production monitoring cadence (5 seconds per cycle)
        thread::sleep(Duration::from_secs(5));
    }

    println!("[ORCHESTRATION] Unified suite completed cleanly.");
}
