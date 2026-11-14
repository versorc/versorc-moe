use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const NUM_THREADS: usize = 16;
const TEST_DURATION_SEC: u64 = 3;

fn read_amd_temp_mc() -> i64 {
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let name_path = entry.path().join("name");
            if let Ok(name) = fs::read_to_string(&name_path) {
                let name_str = name.trim().to_lowercase();
                if name_str.contains("k10temp") || name_str.contains("zenpower") || name_str.contains("acpitz") {
                    let temp_input = entry.path().join("temp1_input");
                    if let Ok(val_str) = fs::read_to_string(temp_input) {
                        if let Ok(val) = val_str.trim().parse::<i64>() {
                            return val;
                        }
                    }
                }
            }
        }
    }
    40_000
}

fn read_amd_epp() -> String {
    fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
        .unwrap_or_else(|_| "N/A".to_string())
        .trim()
        .to_string()
}

fn run_rust_spin_worker(thread_id: usize, ratio_pct: usize, total_ops_ref: Arc<AtomicU64>) {
    let start_time = Instant::now();
    let mut a = 0x1234_5678_9ABC_DEF0u64.wrapping_add(thread_id as u64);
    let mut b = 0xFEDC_BA98_7654_3210u64;
    let mut ops_count = 0u64;
    let chunk_size = 1000u64;

    while start_time.elapsed().as_secs() < TEST_DURATION_SEC {
        // 1. SYSTOLE PHASE (Discrete ALU Arithmetic)
        for _ in 0..chunk_size {
            a = (a ^ b).wrapping_add(0x9E37_79B9_7F4A_7C15u64);
            b = (b << 13) | (b >> 51);
            a = (a.wrapping_mul(b)) ^ (a >> 7);
        }
        ops_count = ops_count.wrapping_add(chunk_size);

        // 2. DIASTOLE PHASE (Paced rest)
        if ratio_pct < 100 {
            let spin_limit = (chunk_size * (100 - ratio_pct) as u64) / ratio_pct as u64;
            for _ in 0..spin_limit {
                std::hint::spin_loop();
            }
        }
    }

    total_ops_ref.fetch_add(ops_count, Ordering::Relaxed);
}

fn execute_rust_benchmark(ratio_pct: usize) {
    let initial_temp_mc = read_amd_temp_mc();
    let epp_mode = read_amd_epp();

    let total_ops = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();

    let start_instant = Instant::now();

    for i in 0..NUM_THREADS {
        let ops_ref = total_ops.clone();
        let handle = thread::spawn(move || {
            run_rust_spin_worker(i, ratio_pct, ops_ref);
        });
        handles.push(handle);
    }

    for handle in handles {
        let _ = handle.join();
    }

    let elapsed = start_instant.elapsed().as_secs_f64();
    let ops_done = total_ops.load(Ordering::Relaxed);
    let final_temp_mc = read_amd_temp_mc();
    let delta_temp_mc = final_temp_mc - initial_temp_mc;
    let dt_sec = if elapsed > 0.0 { elapsed } else { 3.0 };
    let d_t_dt_mc_per_sec = (delta_temp_mc as f64 / dt_sec) as i64;

    let giga_ops = ops_done as f64 / 1e9;
    let giga_ops_per_sec = giga_ops / dt_sec;

    println!(
        "  [Rust Ratio {:>3}%] EPP: {:<12} | Ops: {:>6.2} GOps | Rate: {:>7.2} GOps/s | Temp: {:.1}°C -> {:.1}°C | Delta T: {:>+5.1}°C | dT/dt: {:>+6.2}°C/s ({} m°C/s)",
        ratio_pct,
        epp_mode,
        giga_ops,
        giga_ops_per_sec,
        initial_temp_mc as f64 / 1000.0,
        final_temp_mc as f64 / 1000.0,
        delta_temp_mc as f64 / 1000.0,
        d_t_dt_mc_per_sec as f64 / 1000.0,
        d_t_dt_mc_per_sec
    );
}

fn main() {
    println!("=========================================================================================");
    printf_header();
    println!("=========================================================================================\n");

    let ratios = [100, 75, 50, 25];

    for &ratio in &ratios {
        execute_rust_benchmark(ratio);
        thread::sleep(Duration::from_secs(2));
    }

    println!("\n=========================================================================================");
    println!(" [VERSORC NATIVE RUST ARCHITECTURE DEMO]:");
    println!("  * All modules implemented 100% in Rust (crates/versorc-sys).");
    println!("  * Zero FPU overhead / Zero allocation in hot loop / Atomic primitives.");
    println!("=========================================================================================");
}

fn printf_header() {
    println!(" [VERSORC NATIVE RUST BENCHMARK - 3S STRESS TEST]");
}
