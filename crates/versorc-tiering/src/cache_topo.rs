//! Hardware cache topology discovery (L1d, L2, L3 SRAM) and tile sizing.

use raw_cpuid::CpuId;

/// Discovered CPU SRAM cache hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCacheTopology {
    pub line_size_bytes: usize,
    pub l1d_bytes_per_core: usize,
    pub l2_bytes_per_core: usize,
    pub l3_total_bytes: usize,
    pub num_physical_cores: usize,
}

impl CpuCacheTopology {
    /// Discovers cache geometry using CPUID with sysfs verification on Linux.
    pub fn probe() -> Self {
        let mut line_size = 64usize;
        let mut l1d = 32 * 1024;
        let mut l2 = 512 * 1024;
        let mut l3 = 16 * 1024 * 1024;

        let cpuid = CpuId::new();
        // 1. Try Deterministic Cache Parameters (leaf 4 on Intel or leaf 0x8000001D on AMD)
        if let Some(cparams) = cpuid.get_cache_parameters() {
            for c in cparams {
                let bytes = (c.coherency_line_size() + 1)
                    * (c.physical_line_partitions() + 1)
                    * (c.associativity() + 1)
                    * (c.sets() + 1);
                match c.level() {
                    1 if c.cache_type() == raw_cpuid::CacheType::Data => {
                        l1d = bytes;
                        line_size = c.coherency_line_size() + 1;
                    }
                    2 => l2 = bytes,
                    3 => l3 = bytes,
                    _ => {}
                }
            }
        }

        // 2. Fallback / verification via Linux sysfs
        #[cfg(target_os = "linux")]
        {
            if let Ok(content) =
                std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index0/size")
            {
                if let Some(b) = parse_sysfs_size(&content) {
                    l1d = b;
                }
            }
            if let Ok(content) =
                std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size")
            {
                if let Some(b) = parse_sysfs_size(&content) {
                    l2 = b;
                }
            }
            if let Ok(content) =
                std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size")
            {
                if let Some(b) = parse_sysfs_size(&content) {
                    l3 = b;
                }
            }
            if let Ok(content) = std::fs::read_to_string(
                "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size",
            ) {
                if let Ok(ls) = content.trim().parse::<usize>() {
                    line_size = ls;
                }
            }
        }

        let num_physical_cores = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(8);

        Self {
            line_size_bytes: line_size,
            l1d_bytes_per_core: l1d,
            l2_bytes_per_core: l2,
            l3_total_bytes: l3,
            num_physical_cores,
        }
    }

    /// Computes the recommended inner GEMV row tile count such that the active weights
    /// and input vector occupy at most 50% of L2 cache, leaving 50% for activations and prefetch.
    pub fn optimal_l2_tile_rows(&self, d_model: usize, bytes_per_weight_quant: usize) -> usize {
        let budget = self.l2_bytes_per_core / 2;
        let bytes_per_row = d_model * bytes_per_weight_quant;
        if bytes_per_row == 0 {
            return 64;
        }
        (budget / bytes_per_row).clamp(32, 512)
    }
}

#[cfg(target_os = "linux")]
fn parse_sysfs_size(s: &str) -> Option<usize> {
    let s = s.trim();
    if let Some(k) = s.strip_suffix('K') {
        k.parse::<usize>().ok().map(|n| n * 1024)
    } else if let Some(m) = s.strip_suffix('M') {
        m.parse::<usize>().ok().map(|n| n * 1024 * 1024)
    } else {
        s.parse::<usize>().ok()
    }
}
