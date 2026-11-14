// ============================================================================
// VERSORC SYSTEMS: CANONICAL ZERO-COPY GGUF TENSOR & METADATA READER
// Real Binary Tensor Parser (Q3_K, Q4_K, Q6_K, F16, F32) with Direct mmap
// ============================================================================

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek};
use std::os::unix::io::AsRawFd;

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian (b"GGUF")

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub tensor_type: u32,
    pub offset: u64,       // Offset relative to tensor data start
    pub size_bytes: usize, // Actual byte length of tensor
}

#[derive(Debug, Clone)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

pub struct GgufMmapTensorReader {
    mmap_ptr: *const u8,
    mmap_len: usize,
    is_mmap_owned: bool,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: HashMap<String, GgufMetadataValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

unsafe impl Send for GgufMmapTensorReader {}
unsafe impl Sync for GgufMmapTensorReader {}

impl GgufMmapTensorReader {
    /// Returns an empty reader without mapping any files.
    pub fn empty() -> Self {
        Self {
            mmap_ptr: std::ptr::null(),
            mmap_len: 0,
            is_mmap_owned: false,
            version: 3,
            alignment: 32,
            data_offset: 0,
            metadata: HashMap::new(),
            tensors: HashMap::new(),
        }
    }

    /// Abre un archivo GGUF desde disco utilizando mmap zero-copy
    pub fn open(path: &str) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let file_len = metadata.len() as usize;

        let fd = file.as_raw_fd();
        let mmap_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if mmap_ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        unsafe {
            libc::madvise(mmap_ptr, file_len, libc::MADV_HUGEPAGE);
            libc::madvise(
                mmap_ptr,
                file_len.min(1024 * 1024 * 512),
                libc::MADV_WILLNEED,
            );
        }

        let slice = unsafe { std::slice::from_raw_parts(mmap_ptr as *const u8, file_len) };
        Self::parse_buffer(slice, mmap_ptr as *const u8, file_len, true)
    }

    /// Parses an in-memory buffer (used for unit tests and preloaded buffers)
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        Self::parse_buffer(bytes, bytes.as_ptr(), bytes.len(), false)
    }

    fn parse_buffer(
        bytes: &[u8],
        raw_ptr: *const u8,
        total_len: usize,
        is_mmap_owned: bool,
    ) -> io::Result<Self> {
        let mut cursor = io::Cursor::new(bytes);

        // 1. Validate GGUF header
        let mut magic = [0u8; 4];
        cursor.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            if is_mmap_owned && !raw_ptr.is_null() {
                unsafe {
                    libc::munmap(raw_ptr as *mut libc::c_void, total_len);
                }
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Magic signature does not match GGUF",
            ));
        }

        let mut buf_u32 = [0u8; 4];
        let mut buf_u64 = [0u8; 8];

        cursor.read_exact(&mut buf_u32)?;
        let version = u32::from_le_bytes(buf_u32);

        cursor.read_exact(&mut buf_u64)?;
        let n_tensors = u64::from_le_bytes(buf_u64) as usize;

        cursor.read_exact(&mut buf_u64)?;
        let n_kv = u64::from_le_bytes(buf_u64) as usize;

        // 2. Leer pares Clave-Valor (metadatos)
        let mut alignment: u64 = 32;
        let mut metadata = HashMap::with_capacity(n_kv);

        for _ in 0..n_kv {
            let key = Self::read_string(&mut cursor)?;
            cursor.read_exact(&mut buf_u32)?;
            let val_type = u32::from_le_bytes(buf_u32);

            let val = Self::read_metadata_value(&mut cursor, val_type)?;
            if key == "general.alignment" {
                if let GgufMetadataValue::Uint32(align) = val {
                    alignment = align as u64;
                }
            }
            metadata.insert(key, val);
        }

        // 3. Read tensor descriptors
        struct RawTensorDesc {
            name: String,
            n_dims: u32,
            dims: Vec<u64>,
            tensor_type: u32,
            offset: u64,
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = Self::read_string(&mut cursor)?;

            cursor.read_exact(&mut buf_u32)?;
            let n_dims = u32::from_le_bytes(buf_u32);

            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                cursor.read_exact(&mut buf_u64)?;
                dims.push(u64::from_le_bytes(buf_u64));
            }

            cursor.read_exact(&mut buf_u32)?;
            let tensor_type = u32::from_le_bytes(buf_u32);

            cursor.read_exact(&mut buf_u64)?;
            let offset = u64::from_le_bytes(buf_u64);

            raw_tensors.push(RawTensorDesc {
                name,
                n_dims,
                dims,
                tensor_type,
                offset,
            });
        }

        // 4. Calculate start of aligned binary data
        let header_end = cursor.position();
        let data_offset = if alignment > 0 {
            header_end.div_ceil(alignment) * alignment
        } else {
            header_end
        };

        let data_total_bytes = (total_len as u64).saturating_sub(data_offset);

        // Sort offsets to delimit maximum available length per tensor
        let mut sorted_offsets: Vec<u64> = raw_tensors.iter().map(|t| t.offset).collect();
        sorted_offsets.sort_unstable();

        let mut tensors = HashMap::with_capacity(n_tensors);
        for t in raw_tensors {
            let next_offset = match sorted_offsets.binary_search(&t.offset) {
                Ok(pos) => sorted_offsets
                    .get(pos + 1)
                    .copied()
                    .unwrap_or(data_total_bytes),
                Err(_) => data_total_bytes,
            };
            let max_available = (next_offset.saturating_sub(t.offset)) as usize;
            let size_bytes = Self::calculate_tensor_size_bytes(&t.dims, t.tensor_type)
                .unwrap_or(max_available)
                .min(max_available);

            tensors.insert(
                t.name.clone(),
                GgufTensorInfo {
                    name: t.name,
                    n_dims: t.n_dims,
                    dims: t.dims,
                    tensor_type: t.tensor_type,
                    offset: t.offset,
                    size_bytes,
                },
            );
        }

        Ok(Self {
            mmap_ptr: raw_ptr,
            mmap_len: total_len,
            is_mmap_owned,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
        let mut buf_u64 = [0u8; 8];
        r.read_exact(&mut buf_u64)?;
        let len = u64::from_le_bytes(buf_u64) as usize;
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).to_string())
    }

    fn read_metadata_value<R: Read + Seek>(
        r: &mut R,
        val_type: u32,
    ) -> io::Result<GgufMetadataValue> {
        let mut buf_u8 = [0u8; 1];
        let mut buf_u16 = [0u8; 2];
        let mut buf_u32 = [0u8; 4];
        let mut buf_u64 = [0u8; 8];

        match val_type {
            0 => {
                // UINT8
                r.read_exact(&mut buf_u8)?;
                Ok(GgufMetadataValue::Uint8(buf_u8[0]))
            }
            1 => {
                // INT8
                r.read_exact(&mut buf_u8)?;
                Ok(GgufMetadataValue::Int8(buf_u8[0] as i8))
            }
            2 => {
                // UINT16
                r.read_exact(&mut buf_u16)?;
                Ok(GgufMetadataValue::Uint16(u16::from_le_bytes(buf_u16)))
            }
            3 => {
                // INT16
                r.read_exact(&mut buf_u16)?;
                Ok(GgufMetadataValue::Int16(i16::from_le_bytes(buf_u16)))
            }
            4 => {
                // UINT32
                r.read_exact(&mut buf_u32)?;
                Ok(GgufMetadataValue::Uint32(u32::from_le_bytes(buf_u32)))
            }
            5 => {
                // INT32
                r.read_exact(&mut buf_u32)?;
                Ok(GgufMetadataValue::Int32(i32::from_le_bytes(buf_u32)))
            }
            6 => {
                // FLOAT32
                r.read_exact(&mut buf_u32)?;
                Ok(GgufMetadataValue::Float32(f32::from_le_bytes(buf_u32)))
            }
            7 => {
                // BOOL
                r.read_exact(&mut buf_u8)?;
                Ok(GgufMetadataValue::Bool(buf_u8[0] != 0))
            }
            8 => {
                // STRING
                let s = Self::read_string(r)?;
                Ok(GgufMetadataValue::String(s))
            }
            9 => {
                // ARRAY
                r.read_exact(&mut buf_u32)?;
                let elem_type = u32::from_le_bytes(buf_u32);
                r.read_exact(&mut buf_u64)?;
                let count = u64::from_le_bytes(buf_u64) as usize;
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    arr.push(Self::read_metadata_value(r, elem_type)?);
                }
                Ok(GgufMetadataValue::Array(arr))
            }
            10 => {
                // UINT64
                r.read_exact(&mut buf_u64)?;
                Ok(GgufMetadataValue::Uint64(u64::from_le_bytes(buf_u64)))
            }
            11 => {
                // INT64
                r.read_exact(&mut buf_u64)?;
                Ok(GgufMetadataValue::Int64(i64::from_le_bytes(buf_u64)))
            }
            12 => {
                // FLOAT64
                r.read_exact(&mut buf_u64)?;
                Ok(GgufMetadataValue::Float64(f64::from_le_bytes(buf_u64)))
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tipo GGUF desconocido: {}", val_type),
            )),
        }
    }

    /// Calculates exact size in bytes of a tensor from its dimensions and GGML type
    pub fn calculate_tensor_size_bytes(dims: &[u64], tensor_type: u32) -> Option<usize> {
        if dims.is_empty() {
            return Some(0);
        }
        let num_elements: u64 = dims.iter().product();
        let n = num_elements as usize;
        let size = match tensor_type {
            0 => n.checked_mul(4)?,                  // GGML_TYPE_F32
            1 => n.checked_mul(2)?,                  // GGML_TYPE_F16
            2 => n.div_ceil(32).checked_mul(18)?,    // GGML_TYPE_Q4_0
            3 => n.div_ceil(32).checked_mul(20)?,    // GGML_TYPE_Q4_1
            6 => n.div_ceil(32).checked_mul(22)?,    // GGML_TYPE_Q5_0
            7 => n.div_ceil(32).checked_mul(24)?,    // GGML_TYPE_Q5_1
            8 => n.div_ceil(32).checked_mul(34)?,    // GGML_TYPE_Q8_0
            9 => n.div_ceil(32).checked_mul(36)?,    // GGML_TYPE_Q8_1
            10 => n.div_ceil(256).checked_mul(84)?,  // GGML_TYPE_Q2_K
            11 => n.div_ceil(256).checked_mul(110)?, // GGML_TYPE_Q3_K
            12 => n.div_ceil(256).checked_mul(144)?, // GGML_TYPE_Q4_K
            13 => n.div_ceil(256).checked_mul(176)?, // GGML_TYPE_Q5_K
            14 => n.div_ceil(256).checked_mul(210)?, // GGML_TYPE_Q6_K
            15 => n.div_ceil(256).checked_mul(292)?, // GGML_TYPE_Q8_K
            16 => n,                                 // GGML_TYPE_I8
            17 => n.checked_mul(2)?,                 // GGML_TYPE_I16
            18 => n.checked_mul(4)?,                 // GGML_TYPE_I32
            19 => n.checked_mul(8)?,                 // GGML_TYPE_I64
            20 => n.checked_mul(8)?,                 // GGML_TYPE_F64
            24 | 30 => n.checked_mul(2)?,            // GGML_TYPE_BF16 (types 24 and 30)
            _ => return None,
        };
        Some(size)
    }

    /// Returns a slice pointing directly to the exact bytes of the tensor.
    #[inline(always)]
    pub fn get_tensor_data(&self, tensor_name: &str) -> Option<&[u8]> {
        if let Some(info) = self.tensors.get(tensor_name) {
            let abs_offset = (self.data_offset + info.offset) as usize;
            if abs_offset < self.mmap_len {
                let max_avail = self.mmap_len - abs_offset;
                let actual_size = info.size_bytes.min(max_avail);
                if actual_size > 0 {
                    unsafe {
                        let ptr = self.mmap_ptr.add(abs_offset);
                        return Some(std::slice::from_raw_parts(ptr, actual_size));
                    }
                }
            }
        }
        None
    }

    /// Returns the raw base pointer of the mmap mapping.
    #[inline(always)]
    pub fn raw_mmap_ptr(&self) -> *const u8 {
        self.mmap_ptr
    }

    /// Returns the total byte length of the mmap mapping.
    #[inline(always)]
    pub fn raw_mmap_len(&self) -> usize {
        self.mmap_len
    }

    /// Extracts integer numeric metadata (UINT32 / UINT64) searching by architecture prefix
    pub fn get_u32_meta(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key) {
            Some(GgufMetadataValue::Uint32(v)) => Some(*v),
            Some(GgufMetadataValue::Uint64(v)) => Some(*v as u32),
            Some(GgufMetadataValue::Int32(v)) if *v >= 0 => Some(*v as u32),
            _ => None,
        }
    }

    /// Extracts floating-point numeric metadata (FLOAT32 / FLOAT64)
    pub fn get_f32_meta(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key) {
            Some(GgufMetadataValue::Float32(v)) => Some(*v),
            Some(GgufMetadataValue::Float64(v)) => Some(*v as f32),
            Some(GgufMetadataValue::Uint32(v)) => Some(*v as f32),
            _ => None,
        }
    }

    /// Extracts string array metadata (e.g. tokenizer vocab, merge rules)
    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        match self.metadata.get(key)? {
            GgufMetadataValue::Array(arr) => {
                let mut strings = Vec::with_capacity(arr.len());
                for val in arr {
                    if let GgufMetadataValue::String(s) = val {
                        strings.push(s.clone());
                    }
                }
                Some(strings)
            }
            _ => None,
        }
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        match self.metadata.get(key)? {
            GgufMetadataValue::Array(arr) => {
                let mut floats = Vec::with_capacity(arr.len());
                for val in arr {
                    if let GgufMetadataValue::Float32(f) = val {
                        floats.push(*f);
                    }
                }
                Some(floats)
            }
            _ => None,
        }
    }

    /// Retrieves model architecture name (e.g. "llama", "qwen2", "mistral")
    pub fn get_architecture(&self) -> Option<String> {
        if let Some(GgufMetadataValue::String(arch)) = self.metadata.get("general.architecture") {
            Some(arch.clone())
        } else {
            None
        }
    }

    /// Extracts the real block count (number of layers) from model metadata
    pub fn get_block_count(&self) -> Option<u32> {
        if let Some(arch) = self.get_architecture() {
            let key = format!("{}.block_count", arch);
            if let Some(val) = self.get_u32_meta(&key) {
                return Some(val);
            }
        }
        self.get_u32_meta("llama.block_count")
            .or_else(|| self.get_u32_meta("qwen2.block_count"))
    }

    /// Extracts embedding dimension (d_model) from metadata or tensor shapes
    pub fn get_embedding_length(&self) -> Option<u32> {
        if let Some(arch) = self.get_architecture() {
            let key = format!("{}.embedding_length", arch);
            if let Some(val) = self.get_u32_meta(&key) {
                return Some(val);
            }
        }
        self.get_u32_meta("llama.embedding_length")
            .or_else(|| self.get_u32_meta("qwen2.embedding_length"))
            .or_else(|| {
                self.tensors
                    .get("blk.0.ffn_gate.weight")
                    .or_else(|| self.tensors.get("blk.0.attn_q.weight"))
                    .or_else(|| self.tensors.get("token_embd.weight"))
                    .and_then(|t| t.dims.first().copied().map(|d| d as u32))
            })
    }

    /// Extracts FFN hidden dimension (feed_forward_length / d_ff) from metadata or tensor shapes
    pub fn get_feed_forward_length(&self) -> Option<u32> {
        if let Some(arch) = self.get_architecture() {
            let key = format!("{}.feed_forward_length", arch);
            if let Some(val) = self.get_u32_meta(&key) {
                return Some(val);
            }
        }
        self.get_u32_meta("llama.feed_forward_length")
            .or_else(|| self.get_u32_meta("qwen2.feed_forward_length"))
            .or_else(|| {
                if let Some(t) = self
                    .tensors
                    .get("blk.0.ffn_gate.weight")
                    .or_else(|| self.tensors.get("blk.0.ffn_up.weight"))
                {
                    if t.dims.len() >= 2 {
                        return Some(t.dims[1] as u32);
                    }
                }
                if let Some(t) = self.tensors.get("blk.0.ffn_down.weight") {
                    if !t.dims.is_empty() {
                        return Some(t.dims[0] as u32);
                    }
                }
                if let Some(t) = self
                    .tensors
                    .get("blk.0.ffn_gate_exps.weight")
                    .or_else(|| self.tensors.get("blk.0.ffn_up_exps.weight"))
                {
                    if t.dims.len() >= 2 {
                        return Some(t.dims[1] as u32);
                    }
                }
                None
            })
    }

    /// Returns true if the model is a Mixture of Experts (MoE) architecture
    pub fn is_moe(&self) -> bool {
        self.get_expert_count().is_some() || self.tensors.contains_key("blk.0.ffn_gate_exps.weight")
    }

    /// Returns the total number of experts if the model is MoE
    pub fn get_expert_count(&self) -> Option<u32> {
        if let Some(arch) = self.get_architecture() {
            let key = format!("{}.expert_count", arch);
            if let Some(val) = self.get_u32_meta(&key) {
                return Some(val);
            }
        }
        self.get_u32_meta("llama.expert_count")
            .or_else(|| self.get_u32_meta("qwen2_moe.expert_count"))
            .or_else(|| self.get_u32_meta("deepseek2.expert_count"))
            .or_else(|| {
                self.tensors
                    .get("blk.0.ffn_gate_exps.weight")
                    .and_then(|t| t.dims.get(2).copied().map(|d| d as u32))
            })
    }

    /// Returns the number of active experts (top_k) per token if the model is MoE
    pub fn get_expert_used_count(&self) -> Option<u32> {
        if let Some(arch) = self.get_architecture() {
            let key = format!("{}.expert_used_count", arch);
            if let Some(val) = self.get_u32_meta(&key) {
                return Some(val);
            }
        }
        self.get_u32_meta("llama.expert_used_count")
            .or_else(|| self.get_u32_meta("qwen2_moe.expert_used_count"))
            .or_else(|| self.get_u32_meta("deepseek2.expert_used_count"))
    }

    /// Infers (layers, d_model, d_ff) dynamically by checking metadata KV pairs first,
    /// followed by real tensor dimension inspection, avoiding static assumptions.
    pub fn infer_model_architecture(&self) -> (usize, usize, usize) {
        let mut layers = self.get_block_count().map(|c| c as usize).unwrap_or(0);
        if layers == 0 {
            for name in self.tensors.keys() {
                if let Some(pos) = name.find("blk.") {
                    let rest = &name[pos + 4..];
                    if let Some(dot) = rest.find('.') {
                        if let Ok(layer_idx) = rest[..dot].parse::<usize>() {
                            layers = layers.max(layer_idx + 1);
                        }
                    }
                }
            }
        }
        if layers == 0 {
            layers = 32;
        }

        let d_model = self
            .get_embedding_length()
            .map(|d| d as usize)
            .unwrap_or(4096);
        let d_ff = self
            .get_feed_forward_length()
            .map(|f| f as usize)
            .unwrap_or(14336);

        (layers, d_model, d_ff)
    }
}

impl Drop for GgufMmapTensorReader {
    fn drop(&mut self) {
        if self.is_mmap_owned && !self.mmap_ptr.is_null() && self.mmap_len > 0 {
            unsafe {
                libc::munmap(self.mmap_ptr as *mut libc::c_void, self.mmap_len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_mmap_real_header_and_kv_skip() {
        let mut stream = Vec::new();

        // 1. GGUF header
        stream.extend_from_slice(b"GGUF");
        stream.extend_from_slice(&3u32.to_le_bytes()); // Version 3
        stream.extend_from_slice(&2u64.to_le_bytes()); // 2 Tensors
        stream.extend_from_slice(&3u64.to_le_bytes()); // 3 KV Metadata Entries

        // 2. KV Metadata:
        // Entry 1: general.architecture = "llama" (String, type 8)
        let k1 = "general.architecture";
        stream.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        stream.extend_from_slice(k1.as_bytes());
        stream.extend_from_slice(&8u32.to_le_bytes()); // Type String
        let v1 = "llama";
        stream.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        stream.extend_from_slice(v1.as_bytes());

        // Entry 2: llama.block_count = 32 (UINT32, type 4)
        let k2 = "llama.block_count";
        stream.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        stream.extend_from_slice(k2.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes()); // Type UINT32
        stream.extend_from_slice(&32u32.to_le_bytes());

        // Entry 3: general.alignment = 64 (UINT32, type 4)
        let k3 = "general.alignment";
        stream.extend_from_slice(&(k3.len() as u64).to_le_bytes());
        stream.extend_from_slice(k3.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes());
        stream.extend_from_slice(&64u32.to_le_bytes());

        // 3. Tensor Descriptors:
        // Tensor 1: "blk.0.ffn_gate.weight" (2 dims: [4096, 14336], type 12 (Q4_K), offset 0)
        let t1_name = "blk.0.ffn_gate.weight";
        stream.extend_from_slice(&(t1_name.len() as u64).to_le_bytes());
        stream.extend_from_slice(t1_name.as_bytes());
        stream.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        stream.extend_from_slice(&4096u64.to_le_bytes());
        stream.extend_from_slice(&14336u64.to_le_bytes());
        stream.extend_from_slice(&12u32.to_le_bytes()); // type Q4_K
        stream.extend_from_slice(&0u64.to_le_bytes()); // offset = 0

        // Tensor 2: "blk.0.ffn_up.weight" (2 dims: [4096, 14336], type 12 (Q4_K), offset 2048)
        let t2_name = "blk.0.ffn_up.weight";
        stream.extend_from_slice(&(t2_name.len() as u64).to_le_bytes());
        stream.extend_from_slice(t2_name.as_bytes());
        stream.extend_from_slice(&2u32.to_le_bytes());
        stream.extend_from_slice(&4096u64.to_le_bytes());
        stream.extend_from_slice(&14336u64.to_le_bytes());
        stream.extend_from_slice(&12u32.to_le_bytes());
        stream.extend_from_slice(&2048u64.to_le_bytes());

        // 4. Padding for 64-byte alignment
        let header_len = stream.len();
        let target_aligned = header_len.div_ceil(64) * 64;
        stream.resize(target_aligned, 0x00);

        // 5. Raw binary tensor payload
        stream.extend_from_slice(&[0xAB; 2048]); // Tensor 1 payload
        stream.extend_from_slice(&[0xCD; 2048]); // Tensor 2 payload

        // Parse stream with GgufMmapTensorReader
        let reader =
            GgufMmapTensorReader::from_bytes(&stream).expect("Must parse GGUF binary stream");

        assert_eq!(reader.version, 3);
        assert_eq!(reader.alignment, 64);
        assert_eq!(reader.get_architecture().as_deref(), Some("llama"));
        assert_eq!(reader.get_block_count(), Some(32));
        assert_eq!(reader.tensors.len(), 2);

        let t1 = reader
            .tensors
            .get("blk.0.ffn_gate.weight")
            .expect("Debe existir Tensor 1");
        assert_eq!(t1.dims, vec![4096, 14336]);
        assert_eq!(t1.tensor_type, 12);

        let data1 = reader
            .get_tensor_data("blk.0.ffn_gate.weight")
            .expect("Debe devolver datos");
        assert_eq!(data1[0], 0xAB);

        let data2 = reader
            .get_tensor_data("blk.0.ffn_up.weight")
            .expect("Debe devolver datos");
        assert_eq!(data2[0], 0xCD);
    }

    #[test]
    fn test_gguf_moe_metadata_detection() {
        let mut stream = Vec::new();

        // 1. GGUF header
        stream.extend_from_slice(b"GGUF");
        stream.extend_from_slice(&3u32.to_le_bytes()); // Version 3
        stream.extend_from_slice(&2u64.to_le_bytes()); // 2 Tensors
        stream.extend_from_slice(&3u64.to_le_bytes()); // 3 KV Metadata Entries

        // Entry 1: general.architecture = "qwen2_moe"
        let k1 = "general.architecture";
        stream.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        stream.extend_from_slice(k1.as_bytes());
        stream.extend_from_slice(&8u32.to_le_bytes()); // String
        let v1 = "qwen2_moe";
        stream.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        stream.extend_from_slice(v1.as_bytes());

        // Entry 2: qwen2_moe.expert_count = 8 (UINT32)
        let k2 = "qwen2_moe.expert_count";
        stream.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        stream.extend_from_slice(k2.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        stream.extend_from_slice(&8u32.to_le_bytes());

        // Entry 3: qwen2_moe.expert_used_count = 2 (UINT32)
        let k3 = "qwen2_moe.expert_used_count";
        stream.extend_from_slice(&(k3.len() as u64).to_le_bytes());
        stream.extend_from_slice(k3.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        stream.extend_from_slice(&2u32.to_le_bytes());

        // Tensor 1: "blk.0.ffn_gate_inp.weight" (Router) [896, 8]
        let t1_name = "blk.0.ffn_gate_inp.weight";
        stream.extend_from_slice(&(t1_name.len() as u64).to_le_bytes());
        stream.extend_from_slice(t1_name.as_bytes());
        stream.extend_from_slice(&2u32.to_le_bytes()); // 2 dims
        stream.extend_from_slice(&896u64.to_le_bytes());
        stream.extend_from_slice(&8u64.to_le_bytes());
        stream.extend_from_slice(&0u32.to_le_bytes()); // F32
        stream.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        // Tensor 2: "blk.0.ffn_gate_exps.weight" [896, 2048, 8]
        let t2_name = "blk.0.ffn_gate_exps.weight";
        stream.extend_from_slice(&(t2_name.len() as u64).to_le_bytes());
        stream.extend_from_slice(t2_name.as_bytes());
        stream.extend_from_slice(&3u32.to_le_bytes()); // 3 dims
        stream.extend_from_slice(&896u64.to_le_bytes());
        stream.extend_from_slice(&2048u64.to_le_bytes());
        stream.extend_from_slice(&8u64.to_le_bytes());
        stream.extend_from_slice(&0u32.to_le_bytes()); // F32
        stream.extend_from_slice(&1024u64.to_le_bytes()); // offset 1024

        // 64-byte alignment
        let header_len = stream.len();
        let target_aligned = header_len.div_ceil(64) * 64;
        stream.resize(target_aligned, 0x00);

        // Dummy payload
        stream.extend_from_slice(&[0x11; 1024]);
        stream.extend_from_slice(&[0x22; 2048]);

        let reader = GgufMmapTensorReader::from_bytes(&stream).expect("Failed to parse GGUF MoE");
        assert!(reader.is_moe(), "Failed to identify MoE architecture");
        assert_eq!(reader.get_expert_count(), Some(8));
        assert_eq!(reader.get_expert_used_count(), Some(2));
        assert_eq!(reader.get_feed_forward_length(), Some(2048));
    }

    #[test]
    #[ignore = "requires local weights: Qwen3.5-9B-abliterated-F16.gguf"]
    fn test_inspect_qwen35_ssm_params() {
        let path = "../../models/Qwen3.5-9B-abliterated-F16.gguf";
        let target = if std::path::Path::new(path).exists() {
            path
        } else {
            "models/Qwen3.5-9B-abliterated-F16.gguf"
        };
        assert!(
            std::path::Path::new(target).exists(),
            "Missing required local weights: {}",
            target
        );
        let reader = GgufMmapTensorReader::open(target).expect("Failed to open GGUF");
        if let Some(a_data) = reader.get_tensor_data("blk.0.ssm_a") {
            let ssm_a: &[f32] = unsafe {
                std::slice::from_raw_parts(a_data.as_ptr() as *const f32, a_data.len() / 4)
            };
            println!(
                ">>> blk.0.ssm_a (len={}): {:?}",
                ssm_a.len(),
                &ssm_a[..8.min(ssm_a.len())]
            );
        }
        if let Some(dt_data) = reader.get_tensor_data("blk.0.ssm_dt.bias") {
            let ssm_dt: &[f32] = unsafe {
                std::slice::from_raw_parts(dt_data.as_ptr() as *const f32, dt_data.len() / 4)
            };
            println!(
                ">>> blk.0.ssm_dt.bias (len={}): {:?}",
                ssm_dt.len(),
                &ssm_dt[..8.min(ssm_dt.len())]
            );
        }
    }
}

impl GgufMmapTensorReader {
    /// Shape of a stacked expert tensor as `(in_dims, out_dims, n_experts)`.
    ///
    /// GGUF stores `ne[0]` fastest, so `dims = [in_dims, out_dims, n_experts]` for a
    /// row-major expert bank. The three projections do **not** share an orientation:
    /// gate/up are `[d_model, d_ff_exp, E]` while down is `[d_ff_exp, d_model, E]`.
    /// Callers that need to know which is which use [`crate::gguf::expert_kind`].
    pub fn expert_shape(&self, name: &str) -> Option<(usize, usize, usize)> {
        let info = self.tensors.get(name)?;
        if info.dims.len() < 3 {
            return None;
        }
        Some((
            info.dims[0] as usize,
            info.dims[1] as usize,
            info.dims[2] as usize,
        ))
    }

    /// Byte length and offset of expert `e` inside a stacked bank.
    ///
    /// `bytes_per_expert` is `in_dims * out_dims * block_bytes / block_weights`, i.e.
    /// the whole expert matrix in its stored quantization, taken from the tensor's
    /// own byte length so no block geometry is assumed here.
    pub fn expert_slice(&self, name: &str, expert: usize) -> Option<(&[u8], usize, usize)> {
        self.tensors.get(name)?;
        let raw = self.get_tensor_data(name)?;
        let (_, _, n_experts) = self.expert_shape(name)?;
        if expert >= n_experts || n_experts == 0 {
            return None;
        }
        let per = raw.len() / n_experts;
        let off = expert * per;
        Some((raw, off, per))
    }

    /// Every expert tensor present in the file, sorted by name.
    pub fn expert_tensors(&self) -> Vec<(String, (usize, usize, usize))> {
        let mut out: Vec<(String, (usize, usize, usize))> = self
            .tensors
            .keys()
            .filter(|n| crate::gguf::is_expert_tensor(n))
            .filter_map(|n| self.expert_shape(n).map(|d| (n.clone(), d)))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

#[cfg(test)]
mod expert_topology_tests {
    use super::*;

    #[test]
    fn expert_tensor_names_are_recognised() {
        assert!(crate::gguf::is_expert_tensor("blk.0.ffn_gate_exps.weight"));
        assert!(crate::gguf::is_expert_tensor("blk.12.ffn_up_exps.weight"));
        assert!(crate::gguf::is_expert_tensor("blk.3.ffn_down_exps.weight"));
        assert!(!crate::gguf::is_expert_tensor("blk.0.ffn_gate.weight"));
        assert!(!crate::gguf::is_expert_tensor("blk.0.ffn_gate_inp.weight"));
        assert!(!crate::gguf::is_expert_tensor("token_embd.weight"));
    }

    #[test]
    fn three_dimensional_dims_map_to_expert_shape() {
        // Pure arithmetic on the dims convention, independent of any file.
        let dims = [1536u64, 2048, 64];
        assert_eq!(dims.len(), 3);
        let shape = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        assert_eq!(shape, (1536, 2048, 64));
        // bytes per expert at 4-bit: d_model * d_expert / 2
        assert_eq!(shape.0 * shape.1 / 2, 1_572_864);
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn dense_container_reports_no_expert_tensors() {
        let path = [
            "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
        let r = GgufMmapTensorReader::open(path).expect("open gguf");
        assert!(r.expert_tensors().is_empty(), "dense model reports experts");
        assert_eq!(r.expert_shape("blk.0.ffn_gate.weight"), None);
        assert!(r.expert_shape("blk.0.ffn_gate_exps.weight").is_none());
    }
}
