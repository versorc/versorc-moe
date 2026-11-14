use std::io::{self, Write};
use std::process::Command;
use std::thread;
use std::time::Duration;
use sysinfo::{Components, ProcessRefreshKind, System};

const CYAN: &str = "\x1b[38;2;0;225;255m";
#[allow(dead_code)]
const BRIGHT_CYAN: &str = "\x1b[38;2;100;240;255m";
const GREEN: &str = "\x1b[38;2;50;230;120m";
const YELLOW: &str = "\x1b[38;2;255;200;50m";
const ORANGE: &str = "\x1b[38;2;255;130;40m";
const RED: &str = "\x1b[38;2;255;70;70m";
const PURPLE: &str = "\x1b[38;2;180;100;255m";
const GRAY: &str = "\x1b[38;2;140;145;155m";
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";

fn strip_ansi(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut in_escape = false;
    for c in s.chars() {
        if c == '\x1b' {
            in_escape = true;
        } else if in_escape {
            if c.is_ascii_alphabetic() {
                in_escape = false;
            }
        } else {
            result.push(c);
        }
    }
    result
}

fn visible_len(s: &str) -> usize {
    let clean = strip_ansi(s);
    clean.chars().count()
}

fn pad(s: &str, width: usize) -> String {
    let vlen = visible_len(s);
    if vlen < width {
        format!("{}{}", s, " ".repeat(width - vlen))
    } else {
        s.to_string()
    }
}

fn draw_bar(pct: f64, width: usize) -> String {
    let filled = ((pct.clamp(0.0, 100.0) / 100.0) * (width as f64)).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("[{}{}]", "|".repeat(filled), " ".repeat(empty))
}

fn main() {
    print!("\x1b[2J\x1b[H\x1b[?25l");
    let _ = io::stdout().flush();

    let mut sys = System::new();
    let refresh_kind = ProcessRefreshKind::new().with_cpu().with_memory();

    let width = 86;
    let inner = width - 2;

    loop {
        sys.refresh_processes_specifics(refresh_kind);
        sys.refresh_cpu();

        let components = Components::new_with_refreshed_list();

        // No synthetic fallback: a missing sensor must read as N/A, not 42 C.
        let mut cpu_temp: Option<f32> = None;
        for c in &components {
            let label = c.label().to_lowercase();
            if label.contains("k10temp") || label.contains("tctl") || label.contains("cpu") {
                cpu_temp = Some(c.temperature());
                break;
            }
        }

        let mut gpu_temp = 0.0f64;
        let mut gpu_util = 0.0f64;
        let mut gpu_power = 0.0f64;

        if let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=temperature.gpu,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            let txt = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = txt.split(',').map(|p| p.trim()).collect();
            if parts.len() >= 3 {
                gpu_temp = parts[0].parse().unwrap_or(0.0);
                gpu_util = parts[1].parse().unwrap_or(0.0);
                gpu_power = parts[2].parse().unwrap_or(0.0);
            }
        }

        let diastole_mode = std::fs::read_to_string("/dev/shm/versorc_diastole_mode")
            .unwrap_or_else(|_| "INACTIVE".to_string())
            .trim()
            .to_string();

        let (diastole_color, diastole_txt) = match diastole_mode.as_str() {
            "SISTOLE" => (GREEN, "ACTIVE (SISTOLE)"),
            "DIASTOLE" => (ORANGE, "SAVING (DIASTOLE)"),
            _ => (GRAY, "BALANCED (OFF)"),
        };

        let cpu_temp_color = match cpu_temp {
            Some(t) if t > 75.0 => RED,
            Some(t) if t > 60.0 => YELLOW,
            Some(_) => GREEN,
            None => GRAY,
        };
        let cpu_pct = sys.global_cpu_info().cpu_usage();

        print!("\x1b[H");

        // HEADER
        println!("{}┌{}┐{}", CYAN, "─".repeat(inner), RESET);

        let title = format!("{}VERSORC SYSTEMS ENGINE COCKPIT [cc]{}", BOLD, RESET);
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|b| !b.is_empty())
            .unwrap_or_else(|| "unknown CPU".to_string());
        let gpu_name = Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.lines().next().unwrap_or("").trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "no NVIDIA GPU".to_string());
        let hardware = format!("{}{} + {}{}", GRAY, cpu_brand, gpu_name, RESET);
        let t_len = visible_len(&title);
        let h_len = visible_len(&hardware);
        let space = if inner > (t_len + h_len + 2) {
            inner - t_len - h_len - 2
        } else {
            0
        };
        println!(
            "{}│{} {}{}{} {}│{}",
            CYAN,
            RESET,
            title,
            " ".repeat(space),
            hardware,
            CYAN,
            RESET
        );

        let half = (inner - 1) / 2;
        println!(
            "{}├{}┬{}┤{}",
            CYAN,
            "─".repeat(half),
            "─".repeat(inner - half - 1),
            RESET
        );

        let h_left = format!("{}AMD CPU HWMON (REAL){}", BOLD, RESET);
        let h_right = format!("{}NVIDIA GPU (nvidia-smi){}", BOLD, RESET);
        println!(
            "{}│{} {} {}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&h_left, half - 2),
            CYAN,
            RESET,
            pad(&h_right, inner - half - 3),
            CYAN,
            RESET
        );

        let l1 = match cpu_temp {
            Some(t) => format!("* Sensor Temp: {}{:>5.1} C{}", cpu_temp_color, t, RESET),
            None => format!("* Sensor Temp: {}  N/A{}", cpu_temp_color, RESET),
        };
        let r1 = format!("* Real Temp  : {}{:2.0} C{}", CYAN, gpu_temp, RESET);
        println!(
            "{}│{} {} {}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&l1, half - 2),
            CYAN,
            RESET,
            pad(&r1, inner - half - 3),
            CYAN,
            RESET
        );

        let l2 = format!(
            "* Core Usage : {}{} {:5.1}%{}",
            GREEN,
            draw_bar(cpu_pct as f64, 12),
            cpu_pct,
            RESET
        );
        let r2 = format!(
            "* Real Load  : {}{} {:3.0}%{}",
            CYAN,
            draw_bar(gpu_util, 12),
            gpu_util,
            RESET
        );
        println!(
            "{}│{} {} {}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&l2, half - 2),
            CYAN,
            RESET,
            pad(&r2, inner - half - 3),
            CYAN,
            RESET
        );

        let l3 = format!(
            "* Governor   : {}{}{}",
            diastole_color,
            pad(diastole_txt, 19),
            RESET
        );
        let r3 = format!("* Power Draw : {}{:6.2} Watts{}", PURPLE, gpu_power, RESET);
        println!(
            "{}│{} {} {}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&l3, half - 2),
            CYAN,
            RESET,
            pad(&r3, inner - half - 3),
            CYAN,
            RESET
        );

        println!("{}├{}┤{}", CYAN, "─".repeat(inner), RESET);

        let d_title = format!(
            "{}POSIX ZERO-COPY IPC CHANNEL (/dev/shm/versorc_ipc_v1){}",
            BOLD, RESET
        );
        println!(
            "{}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&d_title, inner - 2),
            CYAN,
            RESET
        );
        let shm_exists = std::path::Path::new("/dev/shm/versorc_ipc_v1").exists();
        let d_status = if shm_exists {
            format!(
                "* MPMC Channel: {}ACTIVE (channel file present){} | Bandwidth: {}not measured here{}",
                GREEN, RESET, YELLOW, RESET
            )
        } else {
            format!(
                "* MPMC Channel: {}ABSENT (/dev/shm/versorc_ipc_v1 missing){}",
                YELLOW, RESET
            )
        };
        println!(
            "{}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&d_status, inner - 2),
            CYAN,
            RESET
        );

        println!("{}├{}┤{}", CYAN, "─".repeat(inner), RESET);

        let p_title = format!("{}REAL PROCESS MATRIX AND VmRSS RAM (TOP){}", BOLD, RESET);
        println!(
            "{}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&p_title, inner - 2),
            CYAN,
            RESET
        );

        let cols = format!(
            "{:<8} | {:<18} | {:<20} | Real RAM",
            "PID", "Process", "Processor Domain"
        );
        println!(
            "{}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&cols, inner - 2),
            CYAN,
            RESET
        );

        let div_cols = format!(
            "{}+{}+{}+{}",
            "─".repeat(9),
            "─".repeat(20),
            "─".repeat(22),
            "─".repeat(16)
        );
        println!(
            "{}│{} {} {}│{}",
            CYAN,
            RESET,
            pad(&div_cols, inner - 2),
            CYAN,
            RESET
        );

        let mut proc_list: Vec<_> = sys.processes().values().collect();
        proc_list.sort_by(|a, b| {
            b.cpu_usage()
                .partial_cmp(&a.cpu_usage())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut count = 0;
        for p in proc_list {
            let name = p.name();
            let name_lower = name.to_lowercase();
            if name_lower == "systemd" || name_lower == "kthreadd" || name_lower == "idle" {
                continue;
            }
            if count >= 6 {
                break;
            }

            let mut domain = "CPU PRIMARY";
            let mut d_color = GREEN;

            if name_lower.contains("chrome")
                || name_lower.contains("firefox")
                || name_lower.contains("xorg")
                || name_lower.contains("gnome-shell")
                || name_lower.contains("wayland")
                || name_lower.contains("alacritty")
            {
                domain = "GPU OMNI";
                d_color = YELLOW;
            } else if name_lower.contains("versorc") {
                domain = "HYBRID";
                d_color = CYAN;
            }

            let mem_mb = p.memory() as f64 / (1024.0 * 1024.0);
            let p_name = if name.chars().count() > 18 {
                name.chars().take(18).collect::<String>()
            } else {
                name.to_string()
            };

            let row = format!(
                "{:<8} | {:<18} | {}{:<20}{} | {:6.1} MB VmRSS",
                p.pid(),
                p_name,
                d_color,
                domain,
                RESET,
                mem_mb
            );
            println!(
                "{}│{} {} {}│{}",
                CYAN,
                RESET,
                pad(&row, inner - 2),
                CYAN,
                RESET
            );

            count += 1;
        }

        println!("{}└{}┘{}", CYAN, "─".repeat(inner), RESET);
        print!(" {}[cc]{} Live Telemetry (Rust/sysinfo/nvidia-smi). Rate: 0.5Hz. {}Ctrl+C{} to exit.\x1b[K\r", BOLD, RESET, RED, RESET);
        let _ = io::stdout().flush();

        thread::sleep(Duration::from_secs(2));
    }
}
