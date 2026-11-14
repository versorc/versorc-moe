// ============================================================================
// VERSORC: PERMISSIVE WHITELIST & NATIVE DRIVER PASSTHROUGH ENGINE
// Enables critical processes (3D Games, Vulkan, Renderers) to run in
// 100% native mode with zero background driver throttling.
// ============================================================================

use std::fs;
use std::process::Command;

pub struct PermissiveWhitelist {
    whitelist_entries: Vec<String>,
    pub is_permissive_active: bool,
    pub detected_whitelisted_process: Option<String>,
}

impl Default for PermissiveWhitelist {
    fn default() -> Self {
        Self::new()
    }
}

impl PermissiveWhitelist {
    pub fn new() -> Self {
        let mut default_entries = vec![
            "rdr2".to_string(),
            "rdr2.exe".to_string(),
            "playrdr2.exe".to_string(),
            "wine".to_string(),
            "wineserver".to_string(),
            "wine64-preloader".to_string(),
            "proton".to_string(),
            "steam".to_string(),
            "heroic".to_string(),
            "gamescope".to_string(),
            "dxvk".to_string(),
            "vkd3d".to_string(),
            "vulkan".to_string(),
            "cyberpunk2077".to_string(),
            "starfield".to_string(),
            "eldenring".to_string(),
            "openssl".to_string(),
            "ssh".to_string(),
            "gpg".to_string(),
            "crypto".to_string(),
            "blender".to_string(),
        ];

        // Load additional entries from configuration file if available
        let candidate_paths = [
            std::env::var("VERSORC_WHITELIST_CONF").unwrap_or_default(),
            "./whitelist.conf".to_string(),
            "/etc/versorc/whitelist.conf".to_string(),
        ];

        for path in &candidate_paths {
            if !path.is_empty() && std::path::Path::new(path).exists() {
                if let Ok(content) = fs::read_to_string(path) {
                    for line in content.lines() {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() && !trimmed.starts_with('#') {
                            default_entries.push(trimmed.to_lowercase());
                        }
                    }
                    break;
                }
            }
        }

        Self {
            whitelist_entries: default_entries,
            is_permissive_active: false,
            detected_whitelisted_process: None,
        }
    }

    /// Checks if a command line string belongs to whitelist
    pub fn is_whitelisted_string(&self, cmdline: &str) -> bool {
        let cmd_lower = cmdline.to_lowercase();
        for entry in &self.whitelist_entries {
            if cmd_lower.contains(entry) {
                return true;
            }
        }
        false
    }

    /// Scans /proc to verify if any whitelisted process is active
    pub fn scan_and_evaluate(&mut self) -> bool {
        let mut found_proc = None;

        if let Ok(entries) = fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Ok(_pid) = entry.file_name().to_string_lossy().parse::<i32>() {
                    let cmdline_path = path.join("cmdline");
                    if let Ok(cmd) = fs::read_to_string(cmdline_path) {
                        let cmd_lower = cmd.to_lowercase();
                        for entry in &self.whitelist_entries {
                            if cmd_lower.contains(entry) {
                                found_proc = Some(entry.clone());
                                break;
                            }
                        }
                        if found_proc.is_some() {
                            break;
                        }
                    }
                }
            }
        }

        if let Some(proc_name) = found_proc {
            if !self.is_permissive_active {
                println!(
                    "\n\x1B[1;32m[PERMISSIVE-WHITELIST] Whitelisted process detected: '{}'. \x1B[0m",
                    proc_name
                );
                println!(
                    "\x1B[1;32m[PERMISSIVE-WHITELIST] ENTERING PERMISSIVE MODE: Zero throttling, native driver passthrough, 100% proactive cooling. \x1B[0m"
                );
                self.enforce_permissive_passthrough();
            }
            self.is_permissive_active = true;
            self.detected_whitelisted_process = Some(proc_name);
            true
        } else {
            if self.is_permissive_active {
                println!(
                    "\x1B[1;33m[PERMISSIVE-WHITELIST] Whitelisted process exited. Restoring balanced governance. \x1B[0m"
                );
            }
            self.is_permissive_active = false;
            self.detected_whitelisted_process = None;
            false
        }
    }

    /// Activates permissive mode: Maximum silicon performance and 100% cooling control
    pub fn enforce_permissive_passthrough(&self) {
        // 1. CPU EPP to performance
        let _ = Command::new("powerprofilesctl")
            .args(["set", "performance"])
            .output();

        // 2. ASUS ROG Performance profile
        let _ = Command::new("asusctl")
            .args(["profile", "set", "Performance"])
            .output();

        // 3. GPU PowerMizer to maximum performance
        let _ = Command::new("nvidia-settings")
            .args(["-a", "[gpu:0]/GPUPowerMizerMode=1"])
            .output();

        // 4. Enforce physical proactive fan curve (100% at 80C)
        crate::hardware_fan_curve::HardwareFanCurve::apply_proactive_curve();
    }
}
