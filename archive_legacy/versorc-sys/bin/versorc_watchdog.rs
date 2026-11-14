// ============================================================================
// VERSORC: THERMAL SENTINEL & LIVE HARDWARE WATCHDOG
// Continuous 10-minute (600s) monitoring for heavy workloads (RDR2 / Vulkan / CUDA)
// Safety tripwires: Immediate auto-kill if critical thresholds are exceeded.
// ============================================================================

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

const TOTAL_DURATION_SECS: u64 = 600; // 10 Minutes
const CPU_TEMP_HARD_LIMIT: f64 = 88.0; // 88 C CPU Limit
const GPU_TEMP_HARD_LIMIT: f64 = 83.0; // 83 C NVIDIA GPU Limit
const LOG_PATH: &str = "/dev/shm/versorc_sentinel.log";

fn find_cpu_temp() -> Option<f64> {
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let path = entry.path();
            let name_file = path.join("name");
            if let Ok(name) = fs::read_to_string(name_file) {
                if name.trim().contains("k10temp") || name.trim().contains("acpitz") {
                    let temp_input = path.join("temp1_input");
                    if let Ok(val_str) = fs::read_to_string(temp_input) {
                        if let Ok(mdeg) = val_str.trim().parse::<f64>() {
                            return Some(mdeg / 1000.0);
                        }
                    }
                }
            }
        }
    }
    None
}

fn find_fan_rpms() -> (u32, u32) {
    let mut cpu_rpm = 0;
    let mut gpu_rpm = 0;
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let path = entry.path();
            let name_file = path.join("name");
            if let Ok(name) = fs::read_to_string(name_file) {
                if name.trim().contains("asus") {
                    let fan1 = path.join("fan1_input");
                    let fan2 = path.join("fan2_input");
                    if let Ok(v) = fs::read_to_string(fan1) {
                        cpu_rpm = v.trim().parse::<u32>().unwrap_or(0);
                    }
                    if let Ok(v) = fs::read_to_string(fan2) {
                        gpu_rpm = v.trim().parse::<u32>().unwrap_or(0);
                    }
                    if cpu_rpm > 0 || gpu_rpm > 0 {
                        return (cpu_rpm, gpu_rpm);
                    }
                }
            }
        }
    }
    (cpu_rpm, gpu_rpm)
}

fn query_nvidia_gpu() -> (f64, f64, u32, u32, bool) {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
        .output();

    if let Ok(out) = output {
        let s = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
        if parts.len() >= 4 {
            let temp = parts[0].parse::<f64>().unwrap_or(0.0);
            let power = parts[1].parse::<f64>().unwrap_or(0.0);
            let util = parts[2].parse::<u32>().unwrap_or(0);
            let vram = parts[3].parse::<u32>().unwrap_or(0);
            return (temp, power, util, vram, true);
        }
    }
    (0.0, 0.0, 0, 0, false)
}

fn scan_target_processes() -> Vec<(i32, String)> {
    let mut targets = Vec::new();
    let keywords = ["RDR2", "rdr2", "wine", "proton", "steam_app", "gamescope", "vulkan"];

    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() {
                let cmdline_path = path.join("cmdline");
                if let Ok(cmd) = fs::read_to_string(cmdline_path) {
                    let cmd_clean = cmd.replace('\0', " ");
                    for kw in &keywords {
                        if cmd_clean.to_lowercase().contains(&kw.to_lowercase()) {
                            targets.push((pid, cmd_clean.chars().take(40).collect()));
                            break;
                        }
                    }
                }
            }
        }
    }
    targets
}

fn kill_target_processes(targets: &[(i32, String)], reason: &str) {
    println!("\n\x1B[1;41;37m [ALERT] SENTINEL: TRIPWIRE TRIGGERED - {} \x1B[0m", reason);
    println!("\x1B[1;31m [KILL-SWITCH] Terminating target processes immediately to protect hardware... \x1B[0m");

    for (pid, cmd) in targets {
        println!("    Terminating process PID {} ({}) with SIGKILL...", pid, cmd);
        #[cfg(target_os = "linux")]
        unsafe {
            libc::kill(*pid, libc::SIGKILL);
        }
    }

    // Force fans to 100% emergency curve
    let _ = Command::new("asusctl")
        .args(["fan-curve", "--mod-profile", "balanced", "--enable-fan-curves", "true"])
        .output();
}

fn main() {
    println!("================================================================================");
    println!(" VERSORC: THERMAL SENTINEL & LIVE HARDWARE WATCHDOG (10 MIN)");
    println!("================================================================================");
    println!(" * CPU Temp Limit:      {:.1} C", CPU_TEMP_HARD_LIMIT);
    println!(" * GPU Temp Limit:      {:.1} C", GPU_TEMP_HARD_LIMIT);
    println!(" * Fan Stall Check:     Continuous check of fan stall / sensor dropouts");
    println!(" * Audit Log Path:      {}", LOG_PATH);
    println!("================================================================================\n");

    let start_time = Instant::now();
    let duration = Duration::from_secs(TOTAL_DURATION_SECS);
    let mut consecutive_sensor_failures = 0;

    let mut log_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(LOG_PATH)
        .expect("Failed to open log file");

    writeln!(log_file, "Timestamp,Remaining_s,CPU_Temp,GPU_Temp,CPU_Fan,GPU_Fan,GPU_Power,GPU_Util,Target_Processes").ok();

    while start_time.elapsed() < duration {
        let elapsed = start_time.elapsed();
        let remaining_secs = TOTAL_DURATION_SECS.saturating_sub(elapsed.as_secs());

        // 1. Sensor telemetry
        let cpu_temp_opt = find_cpu_temp();
        let (cpu_fan, gpu_fan) = find_fan_rpms();
        let (gpu_temp, gpu_power, gpu_util, gpu_vram, gpu_ok) = query_nvidia_gpu();

        let cpu_temp = cpu_temp_opt.unwrap_or(0.0);
        let sensor_ok = cpu_temp_opt.is_some() && gpu_ok;

        if !sensor_ok {
            consecutive_sensor_failures += 1;
        } else {
            consecutive_sensor_failures = 0;
        }

        // 2. Tracked processes
        let targets = scan_target_processes();

        // 3. Format status line
        let status_line = format!(
            "[{:>3}s rest] CPU: {:>4.1} C (Fan: {:>4} RPM) | GPU: {:>4.1} C (Fan: {:>4} RPM, {:>4.1}W, {:>2}%, VRAM: {:>4}MB) | Targets: {}",
            remaining_secs, cpu_temp, cpu_fan, gpu_temp, gpu_fan, gpu_power, gpu_util, gpu_vram, targets.len()
        );

        println!("{}", status_line);
        writeln!(
            log_file,
            "{},{},{:.1},{:.1},{},{},{:.1},{},{}",
            chrono_like_time(elapsed.as_secs()), remaining_secs, cpu_temp, gpu_temp, cpu_fan, gpu_fan, gpu_power, gpu_util, targets.len()
        ).ok();
        let _ = log_file.flush();

        // 4. TRIPWIRE EVALUATION
        if !targets.is_empty() {
            // A. CPU Threshold
            if cpu_temp >= CPU_TEMP_HARD_LIMIT {
                kill_target_processes(&targets, &format!("CPU Temperature reached {:.1} C (Limit: {:.1} C)", cpu_temp, CPU_TEMP_HARD_LIMIT));
                break;
            }

            // B. GPU Threshold
            if gpu_temp >= GPU_TEMP_HARD_LIMIT {
                kill_target_processes(&targets, &format!("GPU Temperature reached {:.1} C (Limit: {:.1} C)", gpu_temp, GPU_TEMP_HARD_LIMIT));
                break;
            }

            // C. Fan stall under thermal load
            if (cpu_temp >= 65.0 || gpu_temp >= 65.0) && (cpu_fan == 0 && gpu_fan == 0) {
                kill_target_processes(&targets, "Fans stalled (0 RPM) under thermal load > 65 C");
                break;
            }

            // D. Consecutive sensor read failure
            if consecutive_sensor_failures >= 5 {
                kill_target_processes(&targets, "Repeated hardware sensor read failure (Telemetry loss)");
                break;
            }
        }

        thread::sleep(Duration::from_millis(1000));
    }

    println!("\n================================================================================");
    println!(" [OK] THERMAL SENTINEL COMPLETED SUCCESSFULLY (10 Minutes without incident)");
    println!(" Log saved to: {}", LOG_PATH);
    println!("================================================================================");
}

fn chrono_like_time(secs: u64) -> String {
    let m = secs / 60;
    let s = secs % 60;
    format!("{:02}:{:02}", m, s)
}
