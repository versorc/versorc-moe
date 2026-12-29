// ============================================================================
// VERSORC-CORE: IEEE-754 FP16 / FP32 CONVERSION (DELEGATED TO `versorc-math`)
// License: Apache-2.0
// ============================================================================

/// Converts a 32-bit float to a 16-bit IEEE-754 half-precision float using `versorc-math`.
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    versorc_math::quantization::f32_to_f16(val)
}

/// Converts a 16-bit IEEE-754 half-precision float to a 32-bit float using `versorc-math`.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    versorc_math::quantization::f16_to_f32(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_roundtrip_precision() {
        let test_vals = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.001953125,
            65504.0,
            -65504.0,
        ];
        for &v in &test_vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert_eq!(v, back, "Roundtrip failed for {}", v);
        }
    }
}
