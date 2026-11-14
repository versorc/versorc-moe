// ============================================================================
// EMPIRICAL BENCHMARK: SIMD AVX2 (VPSHUFB) vs SCALAR ARITHMETIC
// ============================================================================

use std::time::Instant;
use versorc_sys::cpu_simd_topological::{CpuTopologicalEngine, CPU_LUT_AUDIO_LOG_DB};

fn main() {
    println!("============================================================");
    println!(" PERFORMANCE AUDIT: TOPOLOGICAL SIMD CPU ENGINE (AVX2)");
    println!("============================================================\n");

    const ITERATIONS: usize = 10_000_000;
    
    // Generate 32 bytes of test data
    let mut input = [0u8; 32];
    for i in 0..32 {
        input[i] = (i % 16) as u8;
    }
    
    let mut output_simd = [0u8; 32];
    let mut output_scalar = [0u8; 32];

    // 1. Scalar Benchmark (Traditional)
    let start_scalar = Instant::now();
    for _ in 0..ITERATIONS {
        CpuTopologicalEngine::execute_portable_fallback(
            std::hint::black_box(&input), 
            std::hint::black_box(&CPU_LUT_AUDIO_LOG_DB), 
            std::hint::black_box(&mut output_scalar)
        );
    }
    let elapsed_scalar = start_scalar.elapsed();

    // 2. Vectorized AVX2 Benchmark (Hardware VPSHUFB)
    let start_simd = Instant::now();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx2") {
            for _ in 0..ITERATIONS {
                CpuTopologicalEngine::execute_vpshufb_32bytes(
                    std::hint::black_box(&input), 
                    std::hint::black_box(&CPU_LUT_AUDIO_LOG_DB), 
                    std::hint::black_box(&mut output_simd)
                );
            }
        }
    }
    let elapsed_simd = start_simd.elapsed();

    println!("[INFO] Processed: {} Million elements (320 MB stream)", (ITERATIONS * 32) / 1_000_000);
    println!("------------------------------------------------------------");
    println!(">>> CPU Scalar Latency (Fallback):  {:?}", elapsed_scalar);
    println!(">>> SIMD AVX2 Latency (VPSHUFB):    {:?}", elapsed_simd);
    
    let speedup = elapsed_scalar.as_secs_f64() / elapsed_simd.as_secs_f64();
    println!(">>> HARDWARE SPEEDUP:               {:.2}x FASTER", speedup);
    println!("------------------------------------------------------------");
    
    // Integrity validation
    assert_eq!(output_simd, output_scalar, "Error: SIMD and scalar outputs do not match");
    println!("[VERIFICATION]: 100% Numerical agreement between SIMD and scalar.");
}
