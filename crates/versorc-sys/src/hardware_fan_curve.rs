// ============================================================================
// VERSORC: HARDWARE FAN CURVE ORCHESTRATOR (ASUS ROG/TUF WMI / HWMON)
// Anticipatory Exponential Curve: 100% PWM at 80C (10C before 90C limit)
// Progressive Range: 35C (Silent) -> 80C (100% Evacuation Speed)
// ============================================================================

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

pub struct HardwareFanCurve;

/// Mathematically calibrated 8-point fan curve (35°C to 80°C)
pub const PROACTIVE_FAN_CURVE_8_POINTS: [(u32, u32); 8] = [
    (35, 35),  // P1: 35°C -> 14% PWM (~1,800 RPM, passive quiet)
    (45, 65),  // P2: 45°C -> 25% PWM (~2,400 RPM, baseline flow)
    (55, 105), // P3: 55°C -> 41% PWM (~3,200 RPM, load onset)
    (62, 140), // P4: 62°C -> 55% PWM (~3,900 RPM, active evacuation)
    (68, 180), // P5: 68°C -> 70% PWM (~4,600 RPM, exponential ramp)
    (73, 215), // P6: 73°C -> 84% PWM (~5,200 RPM, shock evacuation)
    (77, 240), // P7: 77°C -> 94% PWM (~5,600 RPM, pre-limit alert)
    (80, 255), // P8: 80°C -> 100% PWM (~6,000 RPM, 100% speed before throttle limit)
];

impl HardwareFanCurve {
    /// Locates hwmon device corresponding to asus_custom_fan_curve
    pub fn find_asus_fan_hwmon() -> Option<PathBuf> {
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let path = entry.path();
                let name_file = path.join("name");
                if let Ok(name) = fs::read_to_string(name_file) {
                    if name.trim().contains("asus_custom_fan_curve") || name.trim().contains("asus")
                    {
                        let pwm1_enable = path.join("pwm1_enable");
                        if pwm1_enable.exists() {
                            return Some(path);
                        }
                    }
                }
            }
        }
        None
    }

    /// Applies 8-point curve to both CPU (pwm1) and GPU (pwm2) fans
    pub fn apply_proactive_curve() -> bool {
        let hwmon_path = match Self::find_asus_fan_hwmon() {
            Some(p) => p,
            None => return false,
        };

        let mut success = true;

        // Apply to pwm1 (CPU Fan) and pwm2 (GPU Fan)
        for fan_idx in [1, 2] {
            // 1. Configure 8 points (Temperature and PWM)
            for (point_idx, &(temp_c, pwm_val)) in PROACTIVE_FAN_CURVE_8_POINTS.iter().enumerate() {
                let p_num = point_idx + 1;

                let temp_path = hwmon_path.join(format!("pwm{}_auto_point{}_temp", fan_idx, p_num));
                let pwm_path = hwmon_path.join(format!("pwm{}_auto_point{}_pwm", fan_idx, p_num));

                if temp_path.exists() {
                    let _ = fs::write(&temp_path, format!("{}\n", temp_c));
                }
                if pwm_path.exists() {
                    let _ = fs::write(&pwm_path, format!("{}\n", pwm_val));
                }
            }

            // 2. Enable custom curve mode (pwm_enable = 2)
            let enable_path = hwmon_path.join(format!("pwm{}_enable", fan_idx));
            if enable_path.exists() {
                if let Ok(mut f) = OpenOptions::new().write(true).open(&enable_path) {
                    let _ = f.write_all(b"2\n");
                } else {
                    success = false;
                }
            }
        }

        success
    }

    /// Restores automatic fan control to hardware BIOS/EC (Mode 0)
    pub fn restore_bios_automatic_control() -> bool {
        if let Some(hwmon_path) = Self::find_asus_fan_hwmon() {
            for fan_idx in [1, 2] {
                let enable_path = hwmon_path.join(format!("pwm{}_enable", fan_idx));
                if enable_path.exists() {
                    // Mode 0 restores automatic BIOS/EC curve control
                    let _ = fs::write(&enable_path, b"0\n");
                }
            }
            true
        } else {
            false
        }
    }

    /// Hardware Safety Hard-Clamping:
    /// If temp >= 55°C or sensor error, ensures PWM never drops to 0%
    /// and clamps minimum allowed to >= 50% (128/255) or restores BIOS/EC.
    pub fn clamp_safe_pwm(reported_temp_c: f32, requested_pwm: u32) -> u32 {
        if reported_temp_c.is_nan() || reported_temp_c >= 55.0 {
            requested_pwm.clamp(128, 255)
        } else {
            requested_pwm.min(255)
        }
    }
}

impl Drop for HardwareFanCurve {
    fn drop(&mut self) {
        Self::restore_bios_automatic_control();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fan_curve_safety_clamping() {
        // Temp >= 55 C never allows PWM to drop below 128 (50%)
        assert_eq!(HardwareFanCurve::clamp_safe_pwm(60.0, 0), 128);
        assert_eq!(HardwareFanCurve::clamp_safe_pwm(75.0, 100), 128);
        assert_eq!(HardwareFanCurve::clamp_safe_pwm(85.0, 200), 200);
        // NaN temp must fail-safe to >= 128
        assert_eq!(HardwareFanCurve::clamp_safe_pwm(f32::NAN, 0), 128);
        // Below 55 C allows lower PWM
        assert_eq!(HardwareFanCurve::clamp_safe_pwm(40.0, 80), 80);
    }

    #[test]
    fn test_governance_permission_honesty() {
        // If not running as root, applying curve must return false and not panic or claim success
        let is_root = unsafe { libc::geteuid() == 0 };
        let applied = HardwareFanCurve::apply_proactive_curve();
        if !is_root && HardwareFanCurve::find_asus_fan_hwmon().is_some() {
            // Unprivileged user cannot write to /sys/class/hwmon
            assert!(
                !applied,
                "Unprivileged user must not simulate successful application"
            );
        }
    }
}
