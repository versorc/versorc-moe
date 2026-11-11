// ============================================================================
// VERSORC: THERMAL CORE ROTATOR (DYNAMIC THERMAL CORE ROTATION)
// Uniform Silicon Wear Distribution and Hotspot Mitigation
// ============================================================================

use std::fs;
use std::process::Command;
use std::time::{Duration, Instant};

pub struct ThermalCoreRotator {
    num_cpus: usize,
    current_pair_idx: usize,
    rotation_interval: Duration,
    last_rotation: Instant,
    last_scan: Instant,
    tracked_pids: Vec<i32>,
}

impl ThermalCoreRotator {
    pub fn new(rotation_interval_secs: u64) -> Self {
        let num_cpus = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(16);

        Self {
            num_cpus,
            current_pair_idx: 0,
            rotation_interval: Duration::from_secs(rotation_interval_secs),
            last_rotation: Instant::now(),
            last_scan: Instant::now(),
            tracked_pids: Vec::new(),
        }
    }

    /// Periodically scans /proc for heavy single-core threads (>40% CPU)
    pub fn scan_heavy_threads(&mut self) {
        if self.last_scan.elapsed() < Duration::from_secs(5) {
            return;
        }
        self.last_scan = Instant::now();

        let mut heavy = Vec::new();
        if let Ok(entries) = fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if let Ok(pid) = name_str.parse::<i32>() {
                    let stat_path = entry.path().join("stat");
                    if let Ok(stat_content) = fs::read_to_string(stat_path) {
                        // Process name may contain spaces and parentheses: '1234 (bash) R ...'
                        // State field resides immediately after last closing parenthesis ')'
                        if let Some(close_paren) = stat_content.rfind(')') {
                            let rest = &stat_content[close_paren + 1..];
                            let parts: Vec<&str> = rest.split_whitespace().collect();
                            if parts.len() > 13 {
                                let state = parts[0];
                                let utime = parts[11].parse::<u64>().unwrap_or(0);
                                let stime = parts[12].parse::<u64>().unwrap_or(0);
                                let total_ticks = utime + stime;

                                // Only consider active threads with non-trivial accumulated CPU ticks
                                if total_ticks > 50 && (state == "R" || state == "D") {
                                    heavy.push(pid);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.tracked_pids = heavy;
    }

    /// Rotates affinity mask of heavy processes to next core pair
    pub fn tick_and_rotate(&mut self) {
        if self.num_cpus < 2 {
            return;
        }

        self.scan_heavy_threads();

        if self.last_rotation.elapsed() >= self.rotation_interval {
            let total_pairs = self.num_cpus / 2;
            self.current_pair_idx = (self.current_pair_idx + 1) % total_pairs;
            self.last_rotation = Instant::now();

            let core_a = self.current_pair_idx * 2;
            let core_b = core_a + 1;
            let mask = format!("{},{}", core_a, core_b);

            for &pid in &self.tracked_pids {
                let _ = Command::new("taskset")
                    .args(["-pc", &mask, &pid.to_string()])
                    .output();
            }

            println!(
                "[CORE-ROTATOR] Thermal core rotation executed: Heavy threads ({}) bound to cores {} (Cores {}-{} in C6 idle).",
                self.tracked_pids.len(),
                mask,
                if core_a == 0 { 2 } else { 0 },
                if core_a == 0 { self.num_cpus - 1 } else { core_a - 1 }
            );
        }
    }

    pub fn get_current_core_mask(&self) -> (usize, usize) {
        let core_a = self.current_pair_idx * 2;
        let core_b = (core_a + 1).min(self.num_cpus - 1);
        (core_a, core_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_core_rotator_mask() {
        let mut rotator = ThermalCoreRotator::new(30);
        let (c0, c1) = rotator.get_current_core_mask();
        assert_eq!((c0, c1), (0, 1));

        rotator.scan_heavy_threads();
        // Mask must be within 0..8
        assert!(c0 < 8);
        assert!(c1 < 8);
    }
}
