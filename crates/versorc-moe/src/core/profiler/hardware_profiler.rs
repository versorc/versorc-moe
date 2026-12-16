// ============================================================================
// VERSORC-CORE: HARDWARE PROFILER & FLASH TOPOLOGY DETECTOR
// Startup Introspection (<50 ms): DDR/VRAM/PCIe Bandwidth and L1/L2 Topology
// ============================================================================

use std::fs;
use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

/// Hardware Profile representing empirical silicon properties
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub l1d_cache_bytes: usize,
    pub l2_cache_bytes: usize,
    pub l3_cache_bytes: usize,
    pub cache_line_bytes: usize,
    pub vector_width_bytes: usize,
    pub host_ram_bw_gb_s: f64,
    pub pcie_bw_gb_s: f64,
    pub vram_total_bytes: usize,
    pub vram_free_bytes: usize,
    pub profile_duration_ms: f64,
}

pub struct HardwareProfiler;

impl HardwareProfiler {
    /// Runs full flash hardware profiling in under 50 milliseconds
    pub fn profile_system() -> HardwareProfile {
        let start = Instant::now();

        let (l1d, l2, l3, line_size) = Self::detect_cpu_cache_topology();
        let vec_width = Self::detect_vector_register_width();
        let ram_bw = Self::measure_host_ram_bandwidth_gb_s();
        let (vram_tot, vram_free, pcie_bw) = Self::detect_gpu_and_pcie();

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        HardwareProfile {
            l1d_cache_bytes: l1d,
            l2_cache_bytes: l2,
            l3_cache_bytes: l3,
            cache_line_bytes: line_size,
            vector_width_bytes: vec_width,
            host_ram_bw_gb_s: ram_bw,
            pcie_bw_gb_s: pcie_bw,
            vram_total_bytes: vram_tot,
            vram_free_bytes: vram_free,
            profile_duration_ms: elapsed_ms,
        }
    }

    fn detect_cpu_cache_topology() -> (usize, usize, usize, usize) {
        let mut l1d = 32 * 1024;
        let mut l2 = 512 * 1024;
        let mut l3 = 16 * 1024 * 1024;
        let mut line_size = 64;

        if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu/cpu0/cache") {
            for entry in entries.flatten() {
                let path = entry.path();
                let type_str = fs::read_to_string(path.join("type")).unwrap_or_default();
                let level_str = fs::read_to_string(path.join("level")).unwrap_or_default();
                let size_str = fs::read_to_string(path.join("size")).unwrap_or_default();
                let line_str =
                    fs::read_to_string(path.join("coherency_line_size")).unwrap_or_default();

                let level: u32 = level_str.trim().parse().unwrap_or(0);
                let bytes = Self::parse_size_bytes(size_str.trim());

                if let Ok(l) = line_str.trim().parse::<usize>() {
                    if l > 0 {
                        line_size = l;
                    }
                }

                match level {
                    1 if type_str.trim().eq_ignore_ascii_case("Data") => l1d = bytes,
                    2 => l2 = bytes,
                    3 => l3 = bytes,
                    _ => {}
                }
            }
        }

        (l1d, l2, l3, line_size)
    }

    fn parse_size_bytes(size_str: &str) -> usize {
        let s = size_str.trim();
        if s.ends_with('K') || s.ends_with('k') {
            s[..s.len() - 1].parse::<usize>().unwrap_or(32) * 1024
        } else if s.ends_with('M') || s.ends_with('m') {
            s[..s.len() - 1].parse::<usize>().unwrap_or(16) * 1024 * 1024
        } else if s.ends_with('G') || s.ends_with('g') {
            s[..s.len() - 1].parse::<usize>().unwrap_or(1) * 1024 * 1024 * 1024
        } else {
            s.parse::<usize>().unwrap_or(32768)
        }
    }

    fn detect_vector_register_width() -> usize {
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            if cpuinfo.contains("avx512f") {
                return 64;
            } else if cpuinfo.contains("avx2") {
                return 32;
            }
        }
        16
    }

    fn measure_host_ram_bandwidth_gb_s() -> f64 {
        const BUFFER_SIZE: usize = 4 * 1024 * 1024;
        let mut buffer = vec![0xAAu8; BUFFER_SIZE];
        let slice = buffer.as_mut_slice();

        const ITERATIONS: usize = 4;
        let t0 = Instant::now();

        let mut checksum: u64 = 0;
        for _ in 0..ITERATIONS {
            for chunk in slice.as_chunks::<64>().0 {
                let val = unsafe { *(chunk.as_ptr() as *const u64) };
                checksum = checksum.wrapping_add(val);
            }
        }
        black_box(checksum);

        let dt = t0.elapsed().as_secs_f64();
        let total_bytes = (BUFFER_SIZE * ITERATIONS) as f64;
        if dt > 0.0 {
            (total_bytes / dt) / 1e9
        } else {
            0.0
        }
    }

    fn detect_gpu_and_pcie() -> (usize, usize, f64) {
        let mut vram_tot: usize = 0;
        let mut vram_free: usize = 0;
        let mut pcie_bw: f64 = 0.0;

        // 1. Detect PCIe link speed and width from sysfs
        if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Ok(vendor) = fs::read_to_string(path.join("vendor")) {
                    // NVIDIA Vendor ID 0x10de
                    if vendor.trim().to_lowercase().contains("0x10de") {
                        let speed_str =
                            fs::read_to_string(path.join("current_link_speed")).unwrap_or_default();
                        let width_str =
                            fs::read_to_string(path.join("current_link_width")).unwrap_or_default();
                        let lanes = width_str.trim().parse::<f64>().unwrap_or(8.0);
                        let (gt_s, ratio) = if speed_str.contains("32.0") {
                            (32.0, 128.0 / 130.0)
                        } else if speed_str.contains("16.0") {
                            (16.0, 128.0 / 130.0)
                        } else if speed_str.contains("8.0") {
                            (8.0, 128.0 / 130.0)
                        } else {
                            (5.0, 8.0 / 10.0)
                        };
                        let raw_bps = gt_s * 1e9 * ratio * lanes / 8.0;
                        pcie_bw = (raw_bps * 0.85) / 1e9;
                    }
                }
            }
        }

        // 2. Query GPU VRAM via nvidia-smi if available
        if let Ok(output) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if output.status.success() {
                let out_str = String::from_utf8_lossy(&output.stdout);
                if let Some(first_line) = out_str.lines().next() {
                    let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 2 {
                        if let (Ok(tot_mb), Ok(free_mb)) =
                            (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                        {
                            vram_tot = tot_mb * 1024 * 1024;
                            vram_free = free_mb * 1024 * 1024;
                        }
                    }
                }
            }
        }

        (vram_tot, vram_free, pcie_bw)
    }
}
