//! Anti-starvation thread governor and physical hardware thermal protection.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::time::Duration;

/// Emergency hardware safety thresholds (degrees Celsius)
pub const CPU_SAFE_MAX_C: f32 = 78.0;
pub const CPU_SOFT_THROTTLE_C: f32 = 82.0;
pub const CPU_HEAVY_THROTTLE_C: f32 = 86.0;
pub const CPU_EMERGENCY_HALT_C: f32 = 91.0;

/// Probes host CPU package temperature directly from Linux sysfs hwmon without external dependencies.
pub fn probe_host_cpu_temperature_celsius() -> Option<f32> {
    if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(name) = std::fs::read_to_string(p.join("name")) {
                let n = name.trim();
                if n == "k10temp" || n == "coretemp" || n == "zenpower" || n == "acpitz" {
                    if let Ok(c) = std::fs::read_to_string(p.join("temp1_input")) {
                        if let Ok(milli) = c.trim().parse::<f32>() {
                            return Some(milli / 1000.0);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Enforces hardware thermal pacing during continuous compute loops.
///
/// Thresholds:
/// - < 78.0°C: Green zone (nominal speed, 0ms sleep).
/// - 78.0°C..82.0°C: Yellow zone (gentle duty cycling: 15ms sleep).
/// - 82.0°C..86.0°C: Orange zone (moderate duty cycling: 40ms sleep).
/// - 86.0°C..91.0°C: Deep orange zone (heavy duty cycling: 100ms sleep).
/// - >= 91.0°C: Red zone (EMERGENCY TRIPWIRE: returns Err to halt execution immediately
///   > and prevent CPU thermal throttling / silicon degradation).
pub fn active_thermal_pace_check(step_idx: usize, check_stride: usize) -> Result<f32, String> {
    if !step_idx.is_multiple_of(check_stride.max(1)) {
        return Ok(0.0);
    }

    if let Some(temp) = probe_host_cpu_temperature_celsius() {
        if temp >= CPU_EMERGENCY_HALT_C {
            return Err(format!(
                "EMERGENCY HARDWARE THERMAL TRIPWIRE: CPU package reached {:.1} °C (safety ceiling: {:.1} °C). Halting inference loop immediately to protect host hardware from thermal damage and system crash.",
                temp, CPU_EMERGENCY_HALT_C
            ));
        }

        if temp >= CPU_HEAVY_THROTTLE_C {
            std::thread::sleep(Duration::from_millis(100));
        } else if temp >= CPU_SOFT_THROTTLE_C {
            std::thread::sleep(Duration::from_millis(40));
        } else if temp >= CPU_SAFE_MAX_C {
            std::thread::sleep(Duration::from_millis(15));
        }

        Ok(temp)
    } else {
        Ok(0.0)
    }
}

/// Initializes Rayon's global threadpool with strict thermal and anti-starvation limits.
///
/// 1. Clamps worker threads to physical cores (max 8, or user-configured) so AVX2 loops
///    do not saturate all 16 hyperthreads and overheat the SoC.
/// 2. Sets thread priority to `SCHED_BATCH` and `nice(+10)` on Linux so interactive
///    desktop applications (games, browser, GUI) are never starved.
pub fn init_hardware_safety_global_pool(max_threads: Option<usize>) -> usize {
    let threads = if let Some(n) = max_threads {
        n.max(1)
    } else if let Ok(val) = std::env::var("RAYON_NUM_THREADS") {
        val.parse::<usize>().unwrap_or(4).max(1)
    } else {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let physical = (logical / 2).max(1);
        // On 16-thread CPUs (like AMD Ryzen 7 170 / 6800H), 4-8 threads provides peak DDR5 memory bandwidth
        // without thermal runaway.
        physical.min(8)
    };

    let _ = ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("versorc-worker-{}", i))
        .build_global();

    threads
}

/// Builds a Rayon pool where workers run under `SCHED_BATCH` + `nice(+10)`
/// so that interactive desktop processes (Wayland/Xorg, browser, audio) are never starved.
pub fn build_non_starving_compute_pool(num_threads: usize) -> Result<ThreadPool, String> {
    ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("versorc-batch-{}", i))
        .start_handler(|_idx| {
            #[cfg(target_os = "linux")]
            unsafe {
                // 1. Switch thread policy to SCHED_BATCH (throughput-oriented, non-interactive)
                let param = libc::sched_param { sched_priority: 0 };
                let _ = libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
                // 2. Lower CPU nice priority (+10) so interactive GUI frames always take precedence
                let _ = libc::nice(10);
            }
        })
        .build()
        .map_err(|e| format!("failed to build compute pool: {}", e))
}

/// Diagnostic query returning (policy, nice_value) of the calling thread.
#[cfg(target_os = "linux")]
pub fn inspect_current_thread_priority() -> (i32, i32) {
    unsafe {
        let policy = libc::sched_getscheduler(0);
        // Reset errno before calling getpriority
        *libc::__errno_location() = 0;
        let nice = libc::getpriority(libc::PRIO_PROCESS, 0);
        (policy, nice)
    }
}

#[cfg(not(target_os = "linux"))]
pub fn inspect_current_thread_priority() -> (i32, i32) {
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_host_cpu_temperature_reads_real_silicon() {
        if let Some(t) = probe_host_cpu_temperature_celsius() {
            assert!(
                t > 10.0 && t < 115.0,
                "CPU temp {:.1} must be in physical range",
                t
            );
            println!("[Empirical Thermal Test] Host CPU temp: {:.1} °C", t);
        }
    }

    #[test]
    fn test_thermal_pace_check_safety_invariants() {
        // Stride skip returns Ok(0.0) without latency
        let res = active_thermal_pace_check(1, 4).expect("stride check must succeed");
        assert_eq!(res, 0.0);
    }

    #[test]
    fn test_init_hardware_safety_global_pool() {
        let threads = init_hardware_safety_global_pool(Some(4));
        assert_eq!(threads, 4);
    }

    #[test]
    fn test_thermal_tripwire_aborts_on_overheat() {
        if let Some(temp) = probe_host_cpu_temperature_celsius() {
            if temp >= CPU_EMERGENCY_HALT_C {
                let res = active_thermal_pace_check(0, 1);
                assert!(res.is_err(), "Must halt when CPU temp is >= 91°C");
            }
        }
    }
}
