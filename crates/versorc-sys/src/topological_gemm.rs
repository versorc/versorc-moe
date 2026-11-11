// ============================================================================
// VERSORC: TOPOLOGICAL MATRIX MULTIPLICATION (BITPLANE GEMM) & GGUF
// Quantized Tensor Compute directly in the Discrete Domain (AVX2 VNNI/SIMD)
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ----------------------------------------------------------------------------
// PARSER BINARIO DE MODELOS GGUF (HEADER & TENSOR DIRECTORY COMPLETO)
// ----------------------------------------------------------------------------
pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" en Little-Endian

#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    TurboQuant3Bit = 99, // Custom type identifier
}

impl From<u32> for GgmlType {
    fn from(val: u32) -> Self {
        match val {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            8 => GgmlType::Q8_0,
            99 => GgmlType::TurboQuant3Bit,
            _ => GgmlType::F32,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dimensions: u32,
    pub dimensions: Vec<u64>,
    pub tensor_type: GgmlType,
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub tensors: Vec<GgufTensorInfo>,
}

impl GgufHeader {
    /// Parses GGUF v2/v3 binary header and decodes tensor directory.
    pub fn parse_from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 24 {
            return Err("Buffer too small for GGUF header");
        }

        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != GGUF_MAGIC {
            return Err("Magic signature does not match GGUF (0x46554747)");
        }

        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let metadata_kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());

        // If buffer contains more than basic header, parse with canonical reader
        let tensors = if bytes.len() > 24 {
            match crate::gguf_mmap_reader::GgufMmapTensorReader::from_bytes(bytes) {
                Ok(reader) => reader
                    .tensors
                    .values()
                    .map(|t| GgufTensorInfo {
                        name: t.name.clone(),
                        n_dimensions: t.n_dims,
                        dimensions: t.dims.clone(),
                        tensor_type: GgmlType::from(t.tensor_type),
                        offset: t.offset,
                    })
                    .collect(),
                Err(_) => Vec::new(),
            }
        } else {
            Vec::new()
        };

        Ok(Self {
            version,
            tensor_count,
            metadata_kv_count,
            tensors,
        })
    }
}

// ----------------------------------------------------------------------------
// VECTOR MATRIX MULTIPLICATION ENGINE (SIGNED INT8/INT4 GEMM)
// ----------------------------------------------------------------------------
pub struct TopologicalBitplaneGemm;

impl TopologicalBitplaneGemm {
    /// Dot product of 32 signed integer elements (i8 x i8)
    /// Performs sign extension to i16 to avoid sign collision in u8 x i8.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_product_32_elements_signed(a_32bytes: &[i8; 32], b_32bytes: &[i8; 32]) -> i32 {
        #[cfg(target_arch = "x86_64")]
        {
            // Load 32 bytes from A and B
            let va = _mm256_loadu_si256(a_32bytes.as_ptr() as *const __m256i);
            let vb = _mm256_loadu_si256(b_32bytes.as_ptr() as *const __m256i);

            // Extract low and high 16-byte lanes
            let va_low = _mm256_castsi256_si128(va);
            let va_high = _mm256_extracti128_si256(va, 1);
            let vb_low = _mm256_castsi256_si128(vb);
            let vb_high = _mm256_extracti128_si256(vb, 1);

            // Exact sign extension from i8 to i16
            let va16_low = _mm256_cvtepi8_epi16(va_low);
            let va16_high = _mm256_cvtepi8_epi16(va_high);
            let vb16_low = _mm256_cvtepi8_epi16(vb_low);
            let vb16_high = _mm256_cvtepi8_epi16(vb_high);

            // Precise signed integer multiply-accumulate: i16 x i16 -> i32
            let prod1 = _mm256_madd_epi16(va16_low, vb16_low);
            let prod2 = _mm256_madd_epi16(va16_high, vb16_high);
            let sum_i32 = _mm256_add_epi32(prod1, prod2);

            // Horizontal reduction to scalar i32
            let low = _mm256_castsi256_si128(sum_i32);
            let high = _mm256_extracti128_si256(sum_i32, 1);
            let sum128 = _mm_add_epi32(low, high);
            
            let shuf = _mm_shuffle_epi32(sum128, 0b01001110);
            let sum64 = _mm_add_epi32(sum128, shuf);
            let shuf2 = _mm_shuffle_epi32(sum64, 0b10110001);
            let final_sum = _mm_add_epi32(sum64, shuf2);

            _mm_cvtsi128_si32(final_sum)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut acc = 0i32;
            for i in 0..32 {
                acc += (a_32bytes[i] as i32) * (b_32bytes[i] as i32);
            }
            acc
        }
    }
}
