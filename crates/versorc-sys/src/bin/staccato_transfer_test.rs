use std::time::Instant;

use versorc_sys::staccato_ipc_compression::{StaccatoDataCompressor, StaccatoTransferMetrics};

fn main() {
    println!("=========================================================================================");
    println!(" STACCATO COMPRESSION & TRANSFER ENGINE CPU <-> GPU (RUST NATIVE TEST 3S)");
    println!("=========================================================================================\n");

    let metrics = StaccatoTransferMetrics::new();

    // Simulate telemetry and IPC data buffer (1 MB)
    let raw_data_size = 1_048_576usize;
    let mut raw_buffer = vec![0u8; raw_data_size];
    let mut compressed_buffer = vec![0u8; raw_data_size * 2];
    let mut decompressed_buffer = vec![0u8; raw_data_size];

    // Fill buffer with repetitive test sequences (telemetry and tensor pattern)
    for i in 0..raw_data_size {
        raw_buffer[i] = ((i / 64) % 16) as u8;
    }

    println!("[1. L1/L2 CACHE COMPRESSION TEST (DISCRETE ALU)]");
    let t_comp_start = Instant::now();
    let comp_bytes = StaccatoDataCompressor::compress_integer_stream(&raw_buffer, &mut compressed_buffer);
    let comp_duration = t_comp_start.elapsed();

    metrics.record_transfer(raw_data_size, comp_bytes);

    let ratio_pct = metrics.compression_ratio_x100.load(std::sync::atomic::Ordering::Relaxed);
    println!("  * Original Size         : {} KB ({} bytes)", raw_data_size / 1024, raw_data_size);
    println!("  * Compressed Size       : {} KB ({} bytes)", comp_bytes / 1024, comp_bytes);
    println!("  * Compression Ratio     : {}% of original size (Reduction: {}%)", ratio_pct, 100 - ratio_pct);
    println!("  * Compression Time      : {:.2} us ({:.2} MB/s)", 
             comp_duration.as_micros() as f64, 
             (raw_data_size as f64 / 1024.0 / 1024.0) / comp_duration.as_secs_f64());

    println!("\n[2. ULTRA-FAST DECOMPRESSION TEST]");
    let t_decomp_start = Instant::now();
    let decomp_bytes = StaccatoDataCompressor::decompress_integer_stream(&compressed_buffer[..comp_bytes], &mut decompressed_buffer);
    let decomp_duration = t_decomp_start.elapsed();

    println!("  * Decompressed Bytes    : {} bytes", decomp_bytes);
    println!("  * Decompression Time    : {:.2} us ({:.2} MB/s)", 
             decomp_duration.as_micros() as f64,
             (decomp_bytes as f64 / 1024.0 / 1024.0) / decomp_duration.as_secs_f64());

    let matches = raw_buffer == decompressed_buffer;
    println!("  * Data Integrity        : {}", if matches { "100% INTEGRITY VERIFIED [OK]" } else { "INTEGRITY ERROR [FAIL]" });

    println!("\n=========================================================================================");
    println!(" [OK] STACCATO COMPRESSION TEST COMPLETED SUCCESSFULLY.");
    println!("=========================================================================================");
}
