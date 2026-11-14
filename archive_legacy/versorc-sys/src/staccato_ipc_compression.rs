use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

// ============================================================================
// STACCATO CPU <-> GPU COMPRESSION & DATA TRANSFER ENGINE (RUST DISCRETE ALU)
// High-speed data compression/decompression in aligned memory (L1/L2 Cache)
// for PCIe bus optimization and transfer to host GPU.
// ============================================================================

pub struct StaccatoDataCompressor;

impl StaccatoDataCompressor {
    // Discrete integer RLE/Delta compression without FPU (Zero-Allocation, In-Place Buffer)
    pub fn compress_integer_stream(src: &[u8], dst: &mut [u8]) -> usize {
        if src.is_empty() || dst.len() < src.len() + 8 {
            return 0;
        }

        let mut src_idx = 0usize;
        let mut dst_idx = 0usize;

        while src_idx < src.len() && dst_idx + 2 < dst.len() {
            // Negative Expansion Guard: If RLE inflates data, abort compression
            if dst_idx >= src.len() {
                return 0; // Incompressible signal: emit raw stream
            }

            let byte_val = src[src_idx];
            let mut run_len = 1u8;

            while src_idx + (run_len as usize) < src.len() 
                  && src[src_idx + (run_len as usize)] == byte_val 
                  && run_len < 255 
            {
                run_len += 1;
            }

            dst[dst_idx] = run_len;
            dst[dst_idx + 1] = byte_val;
            dst_idx += 2;
            src_idx += run_len as usize;
        }

        dst_idx
    }

    // Fast discrete RLE/Delta decompression (single-cycle ALU decode)
    pub fn decompress_integer_stream(src: &[u8], dst: &mut [u8]) -> usize {
        let mut src_idx = 0usize;
        let mut dst_idx = 0usize;

        while src_idx + 1 < src.len() {
            let run_len = src[src_idx] as usize;
            let byte_val = src[src_idx + 1];

            if dst_idx + run_len > dst.len() {
                break;
            }

            for i in 0..run_len {
                dst[dst_idx + i] = byte_val;
            }

            dst_idx += run_len;
            src_idx += 2;
        }

        dst_idx
    }
}

// ============================================================================
// TURBO QUANT 3-BIT: Block Asymmetric Quantization (for Tensors/Weights)
// Packs 8 floats (32 bytes) into 11 bytes (~3x compression, minimal loss).
// Format per 8-block: [min(f32): 4B, scale(f32): 4B, data_3bit: 3B] = 11 bytes
// ============================================================================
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

        // Escribir cabeceras Float
        dst[0..4].copy_from_slice(&min.to_le_bytes());
        dst[4..8].copy_from_slice(&scale.to_le_bytes());

        // Cuantizar y empaquetar 8 valores x 3 bits = 24 bits (3 bytes)
        let mut packed = 0u32;
        for i in 0..8 {
            let q = ((src[i] - min) * inv_scale).round() as u32;
            let q_clamped = q.clamp(0, 7);
            packed |= q_clamped << (i * 3);
        }

        let bytes = packed.to_le_bytes();
        dst[8] = bytes[0];
        dst[9] = bytes[1];
        dst[10] = bytes[2];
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

// ============================================================================
// C-FFI (FOREIGN FUNCTION INTERFACE) EXPORTS FOR UNIVERSAL API
// Allows C, C++, Python or graphics engines to use TurboQuant
// ============================================================================

#[no_mangle]
pub extern "C" fn versorc_turboquant_quantize_block(src: *const f32, dst: *mut u8) {
    if src.is_null() || dst.is_null() { return; }
    unsafe {
        let src_array = &*(src as *const [f32; 8]);
        let dst_array = &mut *(dst as *mut [u8; 11]);
        TurboQuant3Bit::quantize_block_8(src_array, dst_array);
    }
}

#[no_mangle]
pub extern "C" fn versorc_turboquant_dequantize_block(src: *const u8, dst: *mut f32) {
    if src.is_null() || dst.is_null() { return; }
    unsafe {
        let src_array = &*(src as *const [u8; 11]);
        let dst_array = &mut *(dst as *mut [f32; 8]);
        TurboQuant3Bit::dequantize_block_8(src_array, dst_array);
    }
}

pub struct StaccatoTransferMetrics {
    pub total_raw_bytes: AtomicU64,
    pub total_compressed_bytes: AtomicU64,
    pub compression_ratio_x100: AtomicU8,
}

impl StaccatoTransferMetrics {
    pub fn new() -> Self {
        Self {
            total_raw_bytes: AtomicU64::new(0),
            total_compressed_bytes: AtomicU64::new(0),
            compression_ratio_x100: AtomicU8::new(100),
        }
    }

    pub fn record_transfer(&self, raw_size: usize, comp_size: usize) {
        self.total_raw_bytes.fetch_add(raw_size as u64, Ordering::Relaxed);
        self.total_compressed_bytes.fetch_add(comp_size as u64, Ordering::Relaxed);

        if raw_size > 0 {
            let ratio = ((comp_size * 100) / raw_size).min(100) as u8;
            self.compression_ratio_x100.store(ratio, Ordering::Relaxed);
        }
    }
}
