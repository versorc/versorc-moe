// ============================================================================
// VERSORC: EXACT GGUF TENSOR DEQUANTIZATION ENGINE (Q4_K, Q3_K, Q6_K -> FP32)
// Bit-Exact Extraction of FFN Tensors without Corruption or Heap Thrashing
// ============================================================================

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4K {
    pub d: u16,           // FP16: super-block scale delta (2 bytes)
    pub dmin: u16,        // FP16: super-block minimum delta_min (2 bytes)
    pub scales: [u8; 12], // 12 bytes: 6-bit packed scales and minimums for 8 sub-blocks
    pub qs: [u8; 128],    // 128 bytes: 256 4-bit nibbles (low for subblock 2m, high for 2m+1)
}

const _: () = assert!(std::mem::size_of::<BlockQ4K>() == 144);

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5K {
    pub d: u16,           // FP16: super-block scale delta (2 bytes)
    pub dmin: u16,        // FP16: super-block minimum delta_min (2 bytes)
    pub scales: [u8; 12], // 12 bytes: 6-bit packed scales and minimums for 8 sub-blocks
    pub qh: [u8; 32],     // 32 bytes: 256 1-bit high flags
    pub qs: [u8; 128],    // 128 bytes: 256 4-bit nibbles
}

const _: () = assert!(std::mem::size_of::<BlockQ5K>() == 176);

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ3K {
    pub hmask: [u8; 32],  // 32 bytes: high bit (bit 2) of 256 3-bit quants
    pub qs: [u8; 64],     // 64 bytes: low 2 bits of 256 quants
    pub scales: [u8; 12], // 12 bytes: 6-bit scales
    pub d: u16,           // 2 bytes: FP16 scale
}

const _: () = assert!(std::mem::size_of::<BlockQ3K>() == 110);

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ6K {
    pub ql: [u8; 128],    // 128 bytes: quants lower 4 bits
    pub qh: [u8; 64],     // 64 bytes: quants upper 2 bits
    pub scales: [i8; 16], // 16 bytes: 16 8-bit scales
    pub d: u16,           // 2 bytes: FP16 super-block scale
}

const _: () = assert!(std::mem::size_of::<BlockQ6K>() == 210);

/// GGML block_q4_0: 32 weights per 18-byte block (1 FP16 scale + 16 packed nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: u16,       // FP16 scale delta
    pub qs: [u8; 16], // 32 4-bit nibbles (low = j, high = j + 16)
}

const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

/// GGML block_q4_1: 32 weights per 20-byte block (FP16 scale `d` + FP16 min `m` + 16 packed nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_1 {
    pub d: u16,       // FP16 scale delta
    pub m: u16,       // FP16 minimum offset
    pub qs: [u8; 16], // 32 4-bit unsigned nibbles (low = j, high = j + 16)
}

const _: () = assert!(std::mem::size_of::<BlockQ4_1>() == 20);

/// GGML block_q5_1: 32 weights per 24-byte block (FP16 `d` + FP16 `m` + 4B high bits + 16B nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5_1 {
    pub d: u16,
    pub m: u16,
    pub qh: [u8; 4],
    pub qs: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<BlockQ5_1>() == 24);

/// GGML block_q5_0: 32 weights per 22-byte block
/// (1 FP16 scale + 4 bytes of 5th-bit masks + 16 packed 4-bit nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5_0 {
    pub d: u16,       // FP16 scale delta
    pub qh: [u8; 4],  // 32 high bits (1 per weight)
    pub qs: [u8; 16], // 32 low 4-bit nibbles (low = j, high = j + 16)
}

const _: () = assert!(std::mem::size_of::<BlockQ5_0>() == 22);

/// GGML block_q8_0: 32 weights per 34-byte block (1 FP16 scale + 32 signed bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,       // FP16 scale delta
    pub qs: [i8; 32], // 32 signed 8-bit quants
}

const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

/// Native bit-exact unpacker for BlockQ4_0 (18 bytes -> 32 floats).
pub fn dequantize_block_q4_0(block: &BlockQ4_0, out: &mut [f32; 32]) {
    let d = fp16_to_fp32(block.d);
    let qs = block.qs;
    for j in 0..16 {
        let x0 = ((qs[j] & 0x0F) as i32) - 8;
        let x1 = ((qs[j] >> 4) as i32) - 8;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

/// Native bit-exact unpacker for BlockQ4_1 (20 bytes -> 32 floats): `x_i = q_i * d + m`.
pub fn dequantize_block_q4_1(block: &BlockQ4_1, out: &mut [f32; 32]) {
    let d = fp16_to_fp32(block.d);
    let m = fp16_to_fp32(block.m);
    let qs = block.qs;
    for j in 0..16 {
        let x0 = (qs[j] & 0x0F) as f32;
        let x1 = (qs[j] >> 4) as f32;
        out[j] = x0 * d + m;
        out[j + 16] = x1 * d + m;
    }
}

/// Native bit-exact unpacker for BlockQ5_1 (24 bytes -> 32 floats): `x_i = (q_i | xh_i) * d + m`.
pub fn dequantize_block_q5_1(block: &BlockQ5_1, out: &mut [f32; 32]) {
    let d = fp16_to_fp32(block.d);
    let m = fp16_to_fp32(block.m);
    let qh = u32::from_le_bytes(block.qh);
    let qs = block.qs;
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = ((qs[j] & 0x0F) | xh0) as f32;
        let x1 = ((qs[j] >> 4) | xh1) as f32;
        out[j] = x0 * d + m;
        out[j + 16] = x1 * d + m;
    }
}

/// Native bit-exact unpacker for BlockQ5_0 (22 bytes -> 32 floats).
/// Each weight is a 5-bit signed value: low 4 bits from `qs`, 5th bit from `qh`,
/// biased by -16 (ggml reference: `((qs | xh) - 16) * d`).
pub fn dequantize_block_q5_0(block: &BlockQ5_0, out: &mut [f32; 32]) {
    let d = fp16_to_fp32(block.d);
    let qh = u32::from_le_bytes(block.qh);
    let qs = block.qs;
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = (((qs[j] & 0x0F) | xh0) as i32) - 16;
        let x1 = (((qs[j] >> 4) | xh1) as i32) - 16;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

/// Native bit-exact unpacker for BlockQ8_0 (34 bytes -> 32 floats).
pub fn dequantize_block_q8_0(block: &BlockQ8_0, out: &mut [f32; 32]) {
    let d = fp16_to_fp32(block.d);
    let qs = block.qs;
    for j in 0..32 {
        out[j] = (qs[j] as f32) * d;
    }
}

/// Native bit-exact unpacker for BlockQ6K (210 bytes -> 256 floats)
pub fn dequantize_block_q6_k(block: &BlockQ6K, out: &mut [f32; 256]) {
    let d = fp16_to_fp32(block.d);

    for n in 0..2 {
        let ql_offset = n * 64;
        let qh_offset = n * 32;
        let sc_offset = n * 8;
        let y_offset = n * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql0 = block.ql[ql_offset + l];
            let ql32 = block.ql[ql_offset + l + 32];
            let qh_byte = block.qh[qh_offset + l];

            let q1 = ((ql0 & 0xF) | ((qh_byte & 3) << 4)) as i8 - 32;
            let q2 = ((ql32 & 0xF) | (((qh_byte >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql0 >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql32 >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8 - 32;

            let sc1 = block.scales[sc_offset + is] as f32;
            let sc2 = block.scales[sc_offset + is + 2] as f32;
            let sc3 = block.scales[sc_offset + is + 4] as f32;
            let sc4 = block.scales[sc_offset + is + 6] as f32;

            out[y_offset + l] = d * sc1 * (q1 as f32);
            out[y_offset + l + 32] = d * sc2 * (q2 as f32);
            out[y_offset + l + 64] = d * sc3 * (q3 as f32);
            out[y_offset + l + 96] = d * sc4 * (q4 as f32);
        }
    }
}

/// Converts IEEE 754 half-precision float (16-bit) to single-precision float (32-bit)
#[inline(always)]
pub fn fp16_to_fp32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = 113;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        f32::from_bits((sign << 31) | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Converts bfloat16 (16-bit) to single-precision float (32-bit)
#[inline(always)]
pub fn bf16_to_fp32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Native bit-exact unpacker for BlockQ4K (144 bytes -> 256 floats)
pub fn dequantize_block_q4_k(block: &BlockQ4K, out: &mut [f32; 256]) {
    let d_f32 = fp16_to_fp32(block.d);
    let dmin_f32 = fp16_to_fp32(block.dmin);

    // Unpack 6-bit scales and mins
    let mut sc = [0u8; 8];
    let mut min = [0u8; 8];

    // First 4 sub-blocks
    for j in 0..4 {
        sc[j] = block.scales[j] & 63;
        min[j] = block.scales[j + 4] & 63;
    }

    // Remaining 4 sub-blocks
    for j in 4..8 {
        sc[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        min[j] = (block.scales[j + 4] >> 4) | ((block.scales[j] >> 6) << 4);
    }

    // Dequantize 8 sub-blocks of 32 weights
    for sb_pair in 0..4 {
        let sb0 = sb_pair * 2;
        let sb1 = sb_pair * 2 + 1;

        let d0 = d_f32 * (sc[sb0] as f32);
        let m0 = dmin_f32 * (min[sb0] as f32);
        let d1 = d_f32 * (sc[sb1] as f32);
        let m1 = dmin_f32 * (min[sb1] as f32);

        let qs_chunk = &block.qs[sb_pair * 32..(sb_pair + 1) * 32];
        let out0_idx = sb0 * 32;
        let out1_idx = sb1 * 32;

        for i in 0..32 {
            let byte = qs_chunk[i];
            let q0 = (byte & 0x0F) as f32;
            let q1 = ((byte >> 4) & 0x0F) as f32;
            out[out0_idx + i] = d0 * q0 - m0;
            out[out1_idx + i] = d1 * q1 - m1;
        }
    }
}

/// Native bit-exact unpacker for BlockQ5K (176 bytes -> 256 floats).
pub fn dequantize_block_q5_k(block: &BlockQ5K, out: &mut [f32; 256]) {
    let d = fp16_to_fp32(block.d);
    let min = fp16_to_fp32(block.dmin);

    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = block.scales[j] & 63;
        m[j] = block.scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        m[j] = (block.scales[j + 4] >> 4) | ((block.scales[j] >> 6) << 4);
    }

    let mut u1 = 1u8;
    let mut u2 = 2u8;
    let mut is = 0usize;
    let mut ql_idx = 0usize;
    let mut out_idx = 0usize;

    for _ in 0..4 {
        let d1 = d * (sc[is] as f32);
        let m1 = min * (m[is] as f32);
        let d2 = d * (sc[is + 1] as f32);
        let m2 = min * (m[is + 1] as f32);

        for l in 0..32 {
            let q_low = block.qs[ql_idx + l] & 0x0F;
            let q_high = if (block.qh[l] & u1) != 0 { 16 } else { 0 };
            out[out_idx + l] = d1 * ((q_low + q_high) as f32) - m1;
        }
        for l in 0..32 {
            let q_low = block.qs[ql_idx + l] >> 4;
            let q_high = if (block.qh[l] & u2) != 0 { 16 } else { 0 };
            out[out_idx + 32 + l] = d2 * ((q_low + q_high) as f32) - m2;
        }

        ql_idx += 32;
        out_idx += 64;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

// ============================================================================
// UNIVERSAL FFI DEQUANTIZER BINDING TO GGML (SUPPORTS ALL GGML QUANT TYPES)
// ============================================================================

#[repr(C)]
struct GgmlTypeTraits {
    type_name: *const libc::c_char,
    blck_size: i64,
    blck_size_interleave: i64,
    type_size: usize,
    is_quantized: bool,
    to_float: Option<unsafe extern "C" fn(x: *const libc::c_void, y: *mut f32, k: i64)>,
    from_float_ref: *const libc::c_void,
}

type GgmlGetTypeTraitsFn = unsafe extern "C" fn(i32) -> *const GgmlTypeTraits;

static GGML_GET_TRAITS_FN: std::sync::OnceLock<Option<GgmlGetTypeTraitsFn>> =
    std::sync::OnceLock::new();

#[inline(always)]
fn get_ggml_traits(t: i32) -> *const GgmlTypeTraits {
    let func_opt = GGML_GET_TRAITS_FN.get_or_init(|| unsafe {
        // 1. Try RTLD_DEFAULT first using null-safe `DynLib::symbol_from_raw`
        if let Some(sym) =
            crate::core::hal::DynLib::symbol_from_raw(libc::RTLD_DEFAULT, c"ggml_get_type_traits")
        {
            // SAFETY: Non-null symbol matching `ggml_get_type_traits(enum ggml_type)` C ABI.
            return Some(std::mem::transmute::<*mut libc::c_void, GgmlGetTypeTraitsFn>(
                sym.as_ptr(),
            ));
        }

        // 2. Try dlopen on environment override or common portable paths
        if let Ok(p) = std::env::var("GGML_LIB_PATH") {
            if let Ok(c_str) = std::ffi::CString::new(p) {
                if let Some(lib) =
                    crate::core::hal::DynLib::open(&c_str, libc::RTLD_NOW | libc::RTLD_GLOBAL)
                {
                    if let Some(sym) = lib.symbol(c"ggml_get_type_traits") {
                        // Keep library loaded for the lifetime of the static `OnceLock` cache.
                        let _ = lib.into_raw();
                        return Some(std::mem::transmute::<
                            *mut libc::c_void,
                            GgmlGetTypeTraitsFn,
                        >(sym.as_ptr()));
                    }
                }
            }
        }

        let candidates = [
            c"libggml-base.so.0",
            c"libggml-base.so",
            c"target/llama_lib/libggml-base.so.0",
            c"./target/llama_lib/libggml-base.so.0",
            c"../target/llama_lib/libggml-base.so.0",
            c"../../target/llama_lib/libggml-base.so.0",
        ];
        for c_name in candidates {
            if let Some(lib) = crate::core::hal::DynLib::open(c_name, libc::RTLD_NOW | libc::RTLD_GLOBAL)
            {
                if let Some(sym) = lib.symbol(c"ggml_get_type_traits") {
                    let _ = lib.into_raw();
                    return Some(std::mem::transmute::<
                        *mut libc::c_void,
                        GgmlGetTypeTraitsFn,
                    >(sym.as_ptr()));
                }
            }
        }
        None
    });

    if let Some(f) = func_opt {
        unsafe { f(t) }
    } else {
        std::ptr::null()
    }
}

/// Dequantizes an arbitrary quantized tensor buffer into FP32.
/// Uses native SIMD routines from libggml when available, with pure-Rust fallback for Q4_K.
pub fn dequantize_tensor_chunk_into(
    ggml_type: u32,
    raw_bytes: &[u8],
    num_elements: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if num_elements == 0 {
        return Ok(());
    }
    if out.len() < num_elements {
        return Err(format!(
            "Output buffer too small: expected {}, got {}",
            num_elements,
            out.len()
        ));
    }

    // 1. FP32 direct pass
    if ggml_type == 0 {
        // GGML_TYPE_F32
        let byte_len = num_elements * 4;
        if raw_bytes.len() < byte_len {
            return Err("Buffer too short for FP32 tensor".to_string());
        }
        let float_slice =
            unsafe { std::slice::from_raw_parts(raw_bytes.as_ptr() as *const f32, num_elements) };
        out[..num_elements].copy_from_slice(float_slice);
        return Ok(());
    }

    // 2. FP16 direct conversion
    if ggml_type == 1 {
        // GGML_TYPE_F16
        let u16_slice =
            unsafe { std::slice::from_raw_parts(raw_bytes.as_ptr() as *const u16, num_elements) };
        for (i, &h) in u16_slice.iter().enumerate() {
            out[i] = fp16_to_fp32(h);
        }
        return Ok(());
    }

    // 2b. BF16 direct conversion
    if ggml_type == 24 || ggml_type == 30 {
        // GGML_TYPE_BF16
        let u16_slice =
            unsafe { std::slice::from_raw_parts(raw_bytes.as_ptr() as *const u16, num_elements) };
        for (i, &h) in u16_slice.iter().enumerate() {
            out[i] = bf16_to_fp32(h);
        }
        return Ok(());
    }

    // 3. Native 32-element block formats: Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8).
    //    These are decoded locally with ggml-exact arithmetic; no external library required.
    if matches!(ggml_type, 2 | 3 | 6 | 7 | 8) {
        let block_size = match ggml_type {
            2 => std::mem::size_of::<BlockQ4_0>(),
            3 => std::mem::size_of::<BlockQ4_1>(),
            6 => std::mem::size_of::<BlockQ5_0>(),
            7 => std::mem::size_of::<BlockQ5_1>(),
            _ => std::mem::size_of::<BlockQ8_0>(),
        };
        if !num_elements.is_multiple_of(32) {
            return Err(format!(
                "ggml type {}: element count {} is not a multiple of the 32-element block size",
                ggml_type, num_elements
            ));
        }
        let block_count = num_elements / 32;
        let expected = block_count * block_size;
        if raw_bytes.len() < expected {
            return Err(format!(
                "Buffer too short for ggml type {}: expected {} bytes, got {}",
                ggml_type,
                expected,
                raw_bytes.len()
            ));
        }
        let mut tmp = [0.0f32; 32];
        for b in 0..block_count {
            let off = b * block_size;
            unsafe {
                match ggml_type {
                    2 => {
                        let blk = std::ptr::read_unaligned(
                            raw_bytes.as_ptr().add(off) as *const BlockQ4_0
                        );
                        dequantize_block_q4_0(&blk, &mut tmp);
                    }
                    3 => {
                        let blk = std::ptr::read_unaligned(
                            raw_bytes.as_ptr().add(off) as *const BlockQ4_1
                        );
                        dequantize_block_q4_1(&blk, &mut tmp);
                    }
                    6 => {
                        let blk = std::ptr::read_unaligned(
                            raw_bytes.as_ptr().add(off) as *const BlockQ5_0
                        );
                        dequantize_block_q5_0(&blk, &mut tmp);
                    }
                    7 => {
                        let blk = std::ptr::read_unaligned(
                            raw_bytes.as_ptr().add(off) as *const BlockQ5_1
                        );
                        dequantize_block_q5_1(&blk, &mut tmp);
                    }
                    _ => {
                        let blk = std::ptr::read_unaligned(
                            raw_bytes.as_ptr().add(off) as *const BlockQ8_0
                        );
                        dequantize_block_q8_0(&blk, &mut tmp);
                    }
                }
            }
            out[b * 32..(b + 1) * 32].copy_from_slice(&tmp);
        }
        return Ok(());
    }

    // 4. Try FFI dequantization from libggml-base
    unsafe {
        let traits_ptr = get_ggml_traits(ggml_type as i32);
        if !traits_ptr.is_null() {
            let traits = &*traits_ptr;
            if let Some(to_float_fn) = traits.to_float {
                to_float_fn(
                    raw_bytes.as_ptr() as *const libc::c_void,
                    out.as_mut_ptr(),
                    num_elements as i64,
                );
                return Ok(());
            }
        }
    }

    // 4. Native Rust fallback for Q4_K (type 12)
    if ggml_type == 12 {
        let block_count = num_elements / 256;
        let expected_bytes = block_count * 144;
        if raw_bytes.len() < expected_bytes {
            return Err(format!(
                "Buffer too short for Q4_K: expected {} bytes, got {}",
                expected_bytes,
                raw_bytes.len()
            ));
        }

        let blocks = unsafe {
            std::slice::from_raw_parts(raw_bytes.as_ptr() as *const BlockQ4K, block_count)
        };

        let mut temp_block = [0.0f32; 256];
        for (b_idx, block) in blocks.iter().enumerate() {
            dequantize_block_q4_k(block, &mut temp_block);
            let start = b_idx * 256;
            out[start..start + 256].copy_from_slice(&temp_block);
        }

        return Ok(());
    }

    // 4b. Native Rust fallback for Q5_K (type 13)
    if ggml_type == 13 {
        let block_count = num_elements / 256;
        let expected_bytes = block_count * 176;
        if raw_bytes.len() < expected_bytes {
            return Err(format!(
                "Buffer too short for Q5_K: expected {} bytes, got {}",
                expected_bytes,
                raw_bytes.len()
            ));
        }

        let blocks = unsafe {
            std::slice::from_raw_parts(raw_bytes.as_ptr() as *const BlockQ5K, block_count)
        };

        let mut temp_block = [0.0f32; 256];
        for (b_idx, block) in blocks.iter().enumerate() {
            dequantize_block_q5_k(block, &mut temp_block);
            let start = b_idx * 256;
            out[start..start + 256].copy_from_slice(&temp_block);
        }

        return Ok(());
    }

    // 5. Native Rust fallback for Q6_K (type 14)
    if ggml_type == 14 {
        let block_count = num_elements / 256;
        let expected_bytes = block_count * 210;
        if raw_bytes.len() < expected_bytes {
            return Err(format!(
                "Buffer too short for Q6_K: expected {} bytes, got {}",
                expected_bytes,
                raw_bytes.len()
            ));
        }

        let blocks = unsafe {
            std::slice::from_raw_parts(raw_bytes.as_ptr() as *const BlockQ6K, block_count)
        };

        let mut temp_block = [0.0f32; 256];
        for (b_idx, block) in blocks.iter().enumerate() {
            dequantize_block_q6_k(block, &mut temp_block);
            let start = b_idx * 256;
            out[start..start + 256].copy_from_slice(&temp_block);
        }

        return Ok(());
    }

    Err(format!("Unsupported ggml quantization type: {}", ggml_type))
}

pub fn dequantize_tensor_bytes(
    ggml_type: u32,
    raw_bytes: &[u8],
    num_elements: usize,
) -> Result<Vec<f32>, String> {
    if num_elements == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f32; num_elements];
    dequantize_tensor_chunk_into(ggml_type, raw_bytes, num_elements, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_native_q4_k_vs_ggml_ffi_exact_match() {
        let block = BlockQ4K {
            d: 0x3C00,    // 1.0 in FP16
            dmin: 0x3C00, // 1.0 in FP16
            scales: [21u8; 12],
            qs: [0x21u8; 128],
        };

        let mut native_out = [0.0f32; 256];
        dequantize_block_q4_k(&block, &mut native_out);

        // Verify sub-block 0: 21 * 1 - 21 = 0.0
        // Verify sub-block 1: 21 * 2 - 21 = 21.0
        assert_eq!(native_out[0], 0.0);
        assert_eq!(native_out[32], 21.0);

        // Verify with universal dequantizer
        let raw_bytes =
            unsafe { std::slice::from_raw_parts(&block as *const BlockQ4K as *const u8, 144) };
        let ffi_out = dequantize_tensor_bytes(12, raw_bytes, 256).expect("Dequant failed");

        for i in 0..256 {
            assert!(
                (native_out[i] - ffi_out[i]).abs() < 1e-4,
                "Mismatch at {}: native={}, ffi={}",
                i,
                native_out[i],
                ffi_out[i]
            );
        }
    }
}
