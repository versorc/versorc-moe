// ============================================================================
// VERSORC-CORE: FAST FP16 / FP32 CONVERSION & F16C HARDWARE DISPATCH
// License: Apache-2.0
// ============================================================================

/// Converts a 32-bit float to a 16-bit IEEE-754 half-precision float.
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            unsafe {
                use core::arch::x86_64::*;
                let v = _mm_set_ss(val);
                let h = _mm_cvtps_ph::<0>(v);
                return _mm_cvtsi128_si32(h) as u16;
            }
        }
    }
    // Software fallback for IEEE-754 FP32 -> FP16
    let b = val.to_bits();
    let sign = (b >> 31) & 0x1;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7fffff;

    if exp == 255 {
        // Inf / NaN
        ((sign << 15) | (0x1f << 10) | (mant >> 13).min(0x3ff).max(if mant != 0 { 1 } else { 0 }))
            as u16
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            ((sign << 15) | (0x1f << 10)) as u16 // Overflow to Inf
        } else if new_exp <= 0 {
            // Subnormal or zero
            let shift = 14 - new_exp;
            if shift > 24 {
                (sign << 15) as u16
            } else {
                let m = (mant | 0x800000) >> shift;
                ((sign << 15) | m) as u16
            }
        } else {
            let m = mant >> 13;
            ((sign << 15) | ((new_exp as u32) << 10) | m) as u16
        }
    }
}

/// Converts a 16-bit IEEE-754 half-precision float to a 32-bit float.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            unsafe {
                use core::arch::x86_64::*;
                let v = _mm_cvtsi32_si128(h as i32);
                let f = _mm_cvtph_ps(v);
                return _mm_cvtss_f32(f);
            }
        }
    }
    // Software fallback for FP16 -> FP32
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = 1;
            while (m & 0x400) == 0 {
                m <<= 1;
                e += 1;
            }
            let new_mant = (m & 0x3ff) << 13;
            let new_exp = (127 - 15 + 1 - e) as u32;
            f32::from_bits((sign << 31) | (new_exp << 23) | new_mant)
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13))
    } else {
        let new_exp = (exp + (127 - 15)) << 23;
        let new_mant = mant << 13;
        f32::from_bits((sign << 31) | new_exp | new_mant)
    }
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
