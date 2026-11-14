// ============================================================================
// VERSORC-CORE: GGUF ZERO-COPY TENSOR PARSER & EXACT DEQUANTIZATION
// License: Apache-2.0
// ============================================================================

pub mod dequant;
pub mod matvec;
pub mod reader;
pub mod vrc_asym64;

#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    /// Any type id this build does not model. Never silently coerced to F32:
    /// the dequantizer/matvec reject it with an explicit error instead.
    Unknown(u32),
}

impl From<u32> for GgmlType {
    fn from(val: u32) -> Self {
        match val {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2_K,
            11 => GgmlType::Q3_K,
            12 => GgmlType::Q4_K,
            13 => GgmlType::Q5_K,
            14 => GgmlType::Q6_K,
            15 => GgmlType::Q8_K,
            other => GgmlType::Unknown(other),
        }
    }
}

pub use dequant::{
    dequantize_block_q4_0, dequantize_block_q5_0, dequantize_block_q8_0,
    dequantize_tensor_chunk_into, fp16_to_fp32, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ5_0, BlockQ6K,
    BlockQ8_0,
};
#[cfg(target_arch = "x86_64")]
pub use matvec::dot_product_f16_f32_avx2;
pub use matvec::{
    dot_row_q4_0, dot_row_q5_0, dot_row_q8_0, gguf_matvec_in_place, matvec_f16_f32_parallel,
};
pub use reader::{GgufMetadataValue, GgufMmapTensorReader, GgufTensorInfo, GGUF_MAGIC};
pub use vrc_asym64::{
    asym64_size, block_sums, dequantize_asym64, dot_row_asym64, f16_bits_to_f32, f32_to_f16_bits,
    matvec_asym64, matvec_asym64_auto, quantize_asym64, quantize_asym64_refined, VrcAsym64Block,
    ASYM64_BYTES, ASYM64_WEIGHTS,
};

/// True for stacked expert banks (`ffn_{gate,up,down}_exps.weight`).
/// The router (`ffn_gate_inp.weight`) and shared experts (`*_shexp.weight`) are
/// deliberately excluded: they are per-layer, not per-expert.
pub fn is_expert_tensor(name: &str) -> bool {
    name.contains("_exps.weight")
}

/// Which of the three stacked expert projections a tensor name refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertKind {
    Gate,
    Up,
    Down,
}

/// Classifies an expert bank by name. Returns `None` for non-bank tensors.
pub fn expert_kind(name: &str) -> Option<ExpertKind> {
    if !name.contains("_exps.weight") {
        return None;
    }
    if name.contains("ffn_gate_exps") {
        Some(ExpertKind::Gate)
    } else if name.contains("ffn_up_exps") {
        Some(ExpertKind::Up)
    } else if name.contains("ffn_down_exps") {
        Some(ExpertKind::Down)
    } else {
        None
    }
}
