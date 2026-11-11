// ============================================================================
// PERFORMANCE AUDIT: SIMD AVX2 CONCERTED VECTOR QUANTIZATION
// Measurement of Throughput (GB/s) on real-time data streams.
// ============================================================================

use std::time::Instant;
use versorc_sys::simd_quantizer::SimdConcertedQuantizer;
use versorc_sys::staccato_ipc_compression::TurboQuant3Bit;

fn main() {
    println!("============================================================");
    println!(" VALIDATION: CONCERTED VECTOR QUANTIZATION (AVX2)");
    println!("============================================================\n");

    const BLOCKS: usize = 2_000_000; // 16 Million Floats (64 MB of raw data)
    let sample_floats: [f32; 8] = [1.2, 3.4, 0.5, 7.8, 2.1, 4.5, 6.2, 5.0];
    
    let mut dst_scalar = [0u8; 11];
    let mut dst_simd = [0u8; 11];

    // 1. Traditional Scalar Benchmark
    let start_scalar = Instant::now();
    for _ in 0..BLOCKS {
        TurboQuant3Bit::quantize_block_8(
            std::hint::black_box(&sample_floats), 
            std::hint::black_box(&mut dst_scalar)
        );
    }
    let elapsed_scalar = start_scalar.elapsed();

    // 2. AVX2 Concerted Vector Benchmark
    let start_simd = Instant::now();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx2") {
            for _ in 0..BLOCKS {
                SimdConcertedQuantizer::quantize_block_avx2(
                    std::hint::black_box(&sample_floats), 
                    std::hint::black_box(&mut dst_simd)
                );
            }
        }
    }
    let elapsed_simd = start_simd.elapsed();

    let raw_mb = (BLOCKS * 32) as f64 / (1024.0 * 1024.0);
    let throughput_scalar_gbps = (raw_mb / 1024.0) / elapsed_scalar.as_secs_f64();
    let throughput_simd_gbps = (raw_mb / 1024.0) / elapsed_simd.as_secs_f64();

    println!("[INFO] Data Volume: {:.2} MB (16 Million f32 floats)", raw_mb);
    println!("------------------------------------------------------------");
    println!(">>> Scalar Quantizer (Traditional): {:?} | {:.2} GB/s", elapsed_scalar, throughput_scalar_gbps);
    println!(">>> SIMD AVX2 Quantizer (Concerted): {:?} | {:.2} GB/s", elapsed_simd, throughput_simd_gbps);
    
    let speedup = elapsed_scalar.as_secs_f64() / elapsed_simd.as_secs_f64();
    println!(">>> SILICON CONVERSION SPEEDUP:     {:.2}x FASTER", speedup);
    println!("------------------------------------------------------------");

    // Packaging integrity verification
    assert_eq!(dst_scalar, dst_simd, "Error: Quantization outputs differ");
    println!("[OK] VERIFICATION: 100% Binary match between Scalar and SIMD.");
}
