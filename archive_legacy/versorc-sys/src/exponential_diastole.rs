// ============================================================================
// VERSORC: EXPONENTIAL DIASTOLE GOVERNOR MODULE V2 (RUST NATIVE)
// Multi-Level Thermal Controller (Cgroups v2 + AMD P-State EPP + Boost Gate)
// ============================================================================

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalLevel {
    Idle,
    Warm,
    Hot,
    Critical,
    Emergency,
}

pub struct RollbackState {
    pub original_governor: String,
    pub original_epp: String,
    pub original_boost: i32,
    pub captured: bool,
}

pub struct DiastoleV2Governor {
    pub current_level: ThermalLevel,
    pub rollback: RollbackState,
    pub last_level_switch_tick: Instant,
    num_cpus: usize,
    max_freq_khz: u64,
}

impl DiastoleV2Governor {
    pub fn new() -> Self {
        let num_cpus = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(16);
            
        let max_freq_khz = Self::sysfs_read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4800000);

        Self {
            current_level: ThermalLevel::Idle,
            rollback: RollbackState {
                original_governor: String::new(),
                original_epp: String::new(),
                original_boost: 1,
                captured: false,
            },
            last_level_switch_tick: Instant::now(),
            num_cpus,
            max_freq_khz,
        }
    }

    fn sysfs_read(path: &str) -> Option<String> {
        fs::read_to_string(path).ok().map(|s| s.trim().to_string())
    }

    fn sysfs_write(path: &str, value: &str) -> bool {
        if let Ok(mut file) = OpenOptions::new().write(true).open(path) {
            file.write_all(value.as_bytes()).is_ok()
        } else {
            false
        }
    }

    fn set_all_cpus_governor(&self, governor: &str) {
        for i in 0..self.num_cpus {
            Self::sysfs_write(&format!("/sys/devices/system/cpu/cpu{}/cpufreq/scaling_governor", i), governor);
        }
    }

    fn set_all_cpus_epp(&self, epp: &str) {
        for i in 0..self.num_cpus {
            Self::sysfs_write(&format!("/sys/devices/system/cpu/cpu{}/cpufreq/energy_performance_preference", i), epp);
        }
    }

    fn set_boost(&self, enabled: bool) {
        let val = if enabled { "1" } else { "0" };
        Self::sysfs_write("/sys/devices/system/cpu/cpufreq/boost", val);
    }

    fn set_max_freq_all_cpus(&self, freq_khz: u64) {
        let val = freq_khz.to_string();
        for i in 0..self.num_cpus {
            Self::sysfs_write(&format!("/sys/devices/system/cpu/cpu{}/cpufreq/scaling_max_freq", i), &val);
        }
    }

    fn enforce_cgroup_quota(&self, quota_us: i32, period_us: i32) {
        let path = "/sys/fs/cgroup/cpu.max";
        let content = if quota_us >= period_us {
            format!("max {}\n", period_us)
        } else {
            format!("{} {}\n", quota_us, period_us)
        };
        Self::sysfs_write(path, &content);
    }

    pub fn capture_rollback_state(&mut self) {
        if self.rollback.captured { return; }
        
        self.rollback.original_governor = Self::sysfs_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").unwrap_or_else(|| "performance".to_string());
        self.rollback.original_epp = Self::sysfs_read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference").unwrap_or_else(|| "performance".to_string());
        
        if let Some(b) = Self::sysfs_read("/sys/devices/system/cpu/cpufreq/boost") {
            self.rollback.original_boost = b.parse().unwrap_or(1);
        }

        self.rollback.captured = true;
    }

    pub fn restore_original_state(&self) {
        if !self.rollback.captured { return; }
        
        self.set_boost(self.rollback.original_boost != 0);
        self.set_max_freq_all_cpus(self.max_freq_khz);
        self.set_all_cpus_governor(&self.rollback.original_governor);
        self.set_all_cpus_epp(&self.rollback.original_epp);
        self.enforce_cgroup_quota(100000, 100000);
    }

    pub fn calculate_thermal_level(&self, temp_c: f64) -> ThermalLevel {
        if temp_c >= 90.0 { return ThermalLevel::Emergency; }
        if temp_c >= 75.0 { return ThermalLevel::Critical; }
        if temp_c >= 65.0 { return ThermalLevel::Hot; }
        if temp_c >= 55.0 { return ThermalLevel::Warm; }

        match self.current_level {
            ThermalLevel::Emergency => if temp_c < 87.0 { ThermalLevel::Critical } else { ThermalLevel::Emergency },
            ThermalLevel::Critical  => if temp_c < 72.0 { ThermalLevel::Hot } else { ThermalLevel::Critical },
            ThermalLevel::Hot       => if temp_c < 62.0 { ThermalLevel::Warm } else { ThermalLevel::Hot },
            ThermalLevel::Warm      => if temp_c < 52.0 { ThermalLevel::Idle } else { ThermalLevel::Warm },
            ThermalLevel::Idle      => ThermalLevel::Idle,
        }
    }

    pub fn apply_thermal_level(&mut self, new_level: ThermalLevel) {
        if new_level == self.current_level { return; }

        // Anti-Chattering Dwell Time: Mantener al menos 1000 ms por estado (salvo Emergencia)
        if new_level != ThermalLevel::Emergency && self.last_level_switch_tick.elapsed().as_millis() < 1000 {
            return;
        }

        match new_level {
            ThermalLevel::Idle => {
                self.restore_original_state();
            }
            ThermalLevel::Warm => {
                self.set_all_cpus_governor("powersave");
                self.set_all_cpus_epp("balance_performance");
                self.set_boost(true);
                self.set_max_freq_all_cpus(self.max_freq_khz);
                self.enforce_cgroup_quota(100000, 100000);
            }
            ThermalLevel::Hot => {
                self.set_all_cpus_governor("powersave");
                self.set_all_cpus_epp("balance_power");
                self.set_boost(false);
                self.set_max_freq_all_cpus(self.max_freq_khz);
                self.enforce_cgroup_quota(100000, 100000);
            }
            ThermalLevel::Critical => {
                self.set_all_cpus_governor("powersave");
                self.set_all_cpus_epp("power");
                self.set_boost(false);
                self.set_max_freq_all_cpus(3000000);
                self.enforce_cgroup_quota(70000, 100000);
            }
            ThermalLevel::Emergency => {
                self.set_all_cpus_governor("powersave");
                self.set_all_cpus_epp("power");
                self.set_boost(false);
                self.set_max_freq_all_cpus(1105800);
                self.enforce_cgroup_quota(35000, 100000);
            }
        }
        self.current_level = new_level;
        self.last_level_switch_tick = Instant::now();
    }
}
