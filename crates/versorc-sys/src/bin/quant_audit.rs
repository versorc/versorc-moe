pub struct TurboQuant3Bit;

impl TurboQuant3Bit {
    pub fn quantize_block_8(src: &[f32; 8], dst: &mut [u8; 11]) {
        let mut min = src[0];
        let mut max = src[0];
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
    println!("=== MATHEMATICAL AUDIT: TURBO QUANT 3-BIT ===");

    // Test cases: 8-dimensional telemetry vectors
    let test_vectors: [[f32; 8]; 4] = [
        // 1. Smooth Distribution (Temperatures)
        [45.1, 46.8, 47.5, 48.0, 50.2, 51.1, 55.0, 54.2],
        // 2. High variance with Outliers
        [-100.5, 10.0, 15.2, -5.5, 200.1, 8.8, 11.2, 12.0],
        // 3. Narrow Uniform Distribution
        [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
        // 4. Uniform identical values (Edge case - Division by zero)
        [42.0, 42.0, 42.0, 42.0, 42.0, 42.0, 42.0, 42.0],
    ];

    for (idx, original) in test_vectors.iter().enumerate() {
        let mut buffer = [0u8; 11];
        let mut reconstructed = [0f32; 8];

        // Execute algorithm
        TurboQuant3Bit::quantize_block_8(original, &mut buffer);
        TurboQuant3Bit::dequantize_block_8(&buffer, &mut reconstructed);

        // Rigorous mathematical analysis
        let min_val = f32::from_le_bytes([buffer[0], buffer[1], buffer[2], buffer[3]]);
        let scale = f32::from_le_bytes([buffer[4], buffer[5], buffer[6], buffer[7]]);
        let packed_bits = u32::from_le_bytes([buffer[8], buffer[9], buffer[10], 0]);

        let mut max_abs_error = 0.0_f32;
        let mut sum_sq_error = 0.0_f32;

        println!("--- TEST VECTOR {} ---", idx + 1);
        println!("Min={}, Scale={}", min_val, scale);
        println!("Packed bits (24-bit): {:024b}", packed_bits);

        for i in 0..8 {
            let error = (original[i] - reconstructed[i]).abs();
            if error > max_abs_error { max_abs_error = error; }
            sum_sq_error += error * error;
            
            println!("  [{}] Orig: {:8.3} | Reconst: {:8.3} | Err: {:6.3}", 
                     i, original[i], reconstructed[i], error);
        }

        let rmse = (sum_sq_error / 8.0).sqrt();
        println!("> Theoretical Maximum MAE (Scale / 2): {:.4}", scale / 2.0);
        println!("> Empirical Maximum MAE (Observed)  : {:.4}", max_abs_error);
        println!("> RMSE (Root Mean Square Error)     : {:.4}\n", rmse);
    }
}
