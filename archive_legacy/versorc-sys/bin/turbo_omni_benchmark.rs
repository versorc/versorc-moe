use std::time::Instant;
pub struct TurboQuant3Bit;
impl TurboQuant3Bit {
    pub fn quantize_block_8(src: &[f32; 8], dst: &mut [u8; 11]) {
        let mut min = src[0]; let mut max = src[0];
        for i in 1..8 {
            if src[i] < min { min = src[i]; }
            if src[i] > max { max = src[i]; }
        }
        let range = max - min;
        let scale = if range == 0.0 { 1.0 } else { range / 7.0 };
        let inv_scale = 1.0 / scale;
        dst[0..4].copy_from_slice(&min.to_le_bytes());
        dst[4..8].copy_from_slice(&scale.to_le_bytes());
        let mut packed = 0u32;
        for i in 0..8 {
            let q = ((src[i] - min) * inv_scale).round() as u32;
            packed |= q.clamp(0, 7) << (i * 3);
        }
        let bytes = packed.to_le_bytes();
        dst[8] = bytes[0]; dst[9] = bytes[1]; dst[10] = bytes[2];
    }
    pub fn dequantize_block_8(src: &[u8; 11], dst: &mut [f32; 8]) {
        let min = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let scale = f32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        let packed = u32::from_le_bytes([src[8], src[9], src[10], 0]);
        for i in 0..8 {
            let q = (packed >> (i * 3)) & 0b111;
            dst[i] = min + (q as f32 * scale);
        }
    }
}

fn main() {
    println!("============================================================");
    println!(" OMNI ENGINE: TURBO QUANT IPC PIPELINE PREVIEW (v1.0)");
    println!(" PCIe Transport Simulator - 3-Bit Compression");
    println!("============================================================\n");

    // Simulating 1 Million tensors/floating-point metrics (4 Megabytes)
    const TENSOR_SIZE: usize = 1_000_000;
    let mut raw_tensors = vec![0.0_f32; TENSOR_SIZE];
    
    // Populate with test data
    for i in 0..TENSOR_SIZE {
        raw_tensors[i] = (i as f32 % 100.0) + (i as f32 % 7.7);
    }

    // Prepare compressed buffer.
    // For each block of 8 (32 bytes), we use 11 bytes.
    let blocks = TENSOR_SIZE / 8;
    let compressed_size = blocks * 11;
    let mut compressed_payload = vec![0u8; compressed_size];

    println!(">>> STARTING BULK COMPRESSION (CPU -> PCIe Buffer)");
    println!("Raw Payload (f32):     {} bytes ({:.2} MB)", TENSOR_SIZE * 4, (TENSOR_SIZE * 4) as f64 / 1_048_576.0);
    println!("Target Compression:    {} bytes ({:.2} MB)", compressed_size, compressed_size as f64 / 1_048_576.0);
    
    let start_comp = Instant::now();

    for b in 0..blocks {
        let src_block: &[f32; 8] = raw_tensors[b * 8 .. b * 8 + 8].try_into().unwrap();
        let dst_block: &mut [u8; 11] = (&mut compressed_payload[b * 11 .. b * 11 + 11]).try_into().unwrap();
        TurboQuant3Bit::quantize_block_8(src_block, dst_block);
    }
    std::hint::black_box(&compressed_payload);

    let elapsed_comp = start_comp.elapsed();
    let megabytes_per_sec = ((TENSOR_SIZE * 4) as f64 / 1_048_576.0) / elapsed_comp.as_secs_f64();

    println!("\n[OK] COMPRESSION FINISHED");
    println!("CPU Time (Ryzen):         {:?}", elapsed_comp);
    println!("Injection Throughput:     {:.2} GB/s", megabytes_per_sec / 1024.0);
    println!("PCIe Bus Savings:         -{:.2} MB physically transferred", ((TENSOR_SIZE * 4) - compressed_size) as f64 / 1_048_576.0);

    // SIMULATED GPU DECOMPRESSION
    let mut decompressed_tensors = vec![0.0_f32; TENSOR_SIZE];
    
    println!("\n>>> STARTING BULK DECOMPRESSION (Simulating GPU VRAM)");
    let start_decomp = Instant::now();

    for b in 0..blocks {
        let src_block: &[u8; 11] = compressed_payload[b * 11 .. b * 11 + 11].try_into().unwrap();
        let dst_block: &mut [f32; 8] = (&mut decompressed_tensors[b * 8 .. b * 8 + 8]).try_into().unwrap();
        TurboQuant3Bit::dequantize_block_8(src_block, dst_block);
    }
    std::hint::black_box(&decompressed_tensors);

    let elapsed_decomp = start_decomp.elapsed();
    let mb_per_sec_decomp = ((TENSOR_SIZE * 4) as f64 / 1_048_576.0) / elapsed_decomp.as_secs_f64();

    println!("\n[OK] DECOMPRESSION FINISHED");
    println!("GPU/ALU Time:             {:?}", elapsed_decomp);
    println!("Decompression Throughput: {:.2} GB/s", mb_per_sec_decomp / 1024.0);

    println!("\n[INFO] PIPELINE CONCLUSION:");
    println!("Uncompressed transfers consume excessive PCIe bus bandwidth.");
    println!("With TurboQuant, throughput reaches {:.2} GB/s with reduced PCIe traffic.", megabytes_per_sec / 1024.0);
}
