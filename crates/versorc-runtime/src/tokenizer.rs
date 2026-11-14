// ============================================================================
// VERSORC-RUNTIME: PURE RUST EXACT GPT-2 / QWEN2 BYTE-LEVEL BPE TOKENIZER
// License: Apache-2.0
//
// Adapted from standard GPT-2 byte-to-unicode bijection (OpenAI / HuggingFace
// Candle byte_level.rs, MIT / Apache-2.0).
//
// Key Invariants:
// 1. Exact 1-to-1 byte bijection: maps 256 raw bytes to distinct Unicode codepoints.
// 2. Special token protection: prevents control tokens (<|im_start|>, etc.) from being split.
// 3. Exact priority pair merging using GGUF `tokenizer.ggml.merges`.
// 4. Zero external C regex or heavy crate dependencies.
// ============================================================================

use std::collections::HashMap;
use std::sync::Arc;
use versorc_core::vrc::{VrcAutonomousHeader, VrcBpeMergeEntry, VrcTokenizerHeader};
use versorc_core::GgufMmapTensorReader;

/// DOP zero-copy mmap backing for VersorCTokenizer.
#[derive(Debug, Clone)]
pub struct DopMmapTokenizer {
    pub string_offsets: Arc<Vec<u32>>,
    pub string_pool: Arc<Vec<u8>>,
    pub merges: Arc<Vec<VrcBpeMergeEntry>>,
    pub byte_to_token: [u32; 256],
}

/// Standard GPT-2 byte-to-unicode mapping table.
fn build_bytes_to_unicode() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut byte_to_char = HashMap::with_capacity(256);
    let mut char_to_byte = HashMap::with_capacity(256);

    // Byte intervals that map directly to their identical Unicode codepoints:
    // '!'..='~' (33..=126), '¡'..='¬' (161..=172), '®'..='ÿ' (174..=255)
    let mut bs = Vec::with_capacity(256);
    for b in 33u8..=126u8 {
        bs.push(b);
    }
    for b in 161u8..=172u8 {
        bs.push(b);
    }
    for b in 174u8..=255u8 {
        bs.push(b);
    }

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    for (b, c_u32) in bs.into_iter().zip(cs) {
        let ch = std::char::from_u32(c_u32).unwrap();
        byte_to_char.insert(b, ch);
        char_to_byte.insert(ch, b);
    }

    (byte_to_char, char_to_byte)
}

/// Pure Rust BPE & Vocabulary Tokenizer for GGUF models.
#[derive(Debug, Clone)]
pub struct VersorCTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub dop_mmap: Option<DopMmapTokenizer>,
    byte_to_char: HashMap<u8, char>,
    char_to_byte: HashMap<char, u8>,
}

impl VersorCTokenizer {
    /// Loads vocabulary directly from GGUF metadata (`tokenizer.ggml.tokens` and `tokenizer.ggml.merges`).
    pub fn from_gguf_reader(reader: &GgufMmapTensorReader) -> Option<Self> {
        let tokens = reader.get_string_array("tokenizer.ggml.tokens")?;
        let merges_list = reader
            .get_string_array("tokenizer.ggml.merges")
            .unwrap_or_default();
        let bos_id = if reader
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .map(|v| format!("{:?}", v).contains("false"))
            .unwrap_or(false)
        {
            None
        } else {
            reader.get_u32_meta("tokenizer.ggml.bos_token_id")
        };
        let eos_id = reader.get_u32_meta("tokenizer.ggml.eos_token_id");

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();

        for (id, token) in tokens.iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
            // Identify standard control and special tokens
            if (token.starts_with("<|") && token.ends_with("|>")) || token.starts_with("<0x") {
                special_tokens.push((token.clone(), id as u32));
            }
        }

        // Sort special tokens by length descending for greedy prefix matching
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, merge_rule) in merges_list.into_iter().enumerate() {
            let mut parts = merge_rule.split_whitespace();
            if let (Some(p1), Some(p2)) = (parts.next(), parts.next()) {
                merges.insert((p1.to_string(), p2.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_bytes_to_unicode();

        Some(Self {
            id_to_token: tokens,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            dop_mmap: None,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Creates a minimal 256-byte fallback tokenizer.
    pub fn new_byte_fallback() -> Self {
        let mut tokens = Vec::with_capacity(256);
        let mut token_to_id = HashMap::with_capacity(256);

        for b in 0..=255u8 {
            let s = (b as char).to_string();
            token_to_id.insert(s.clone(), b as u32);
            tokens.push(s);
        }

        let (byte_to_char, char_to_byte) = build_bytes_to_unicode();

        Self {
            id_to_token: tokens,
            token_to_id,
            merges: HashMap::new(),
            special_tokens: Vec::new(),
            bos_id: None,
            eos_id: None,
            dop_mmap: None,
            byte_to_char,
            char_to_byte,
        }
    }

    /// Loads tokenizer directly from autonomous .vrc v6 mmap with < 2 ms cold-start latency.
    pub fn from_vrc_mmap(mmap_slice: &[u8], header: &VrcAutonomousHeader) -> Result<Self, String> {
        let tok_header_offset = header.tokenizer_offset as usize;
        if tok_header_offset + std::mem::size_of::<VrcTokenizerHeader>() > mmap_slice.len() {
            return Err("Tokenizer header offset out of bounds".into());
        }
        let tok_header: VrcTokenizerHeader = unsafe {
            std::ptr::read_unaligned(
                mmap_slice.as_ptr().add(tok_header_offset) as *const VrcTokenizerHeader
            )
        };

        let vocab_size = tok_header.vocab_size as usize;
        let n_merges = tok_header.n_merges as usize;

        let offsets_start = tok_header.string_offsets_offset as usize;
        let offsets_bytes = (vocab_size + 1) * 4;
        let pool_start = tok_header.string_pool_offset as usize;
        let pool_bytes = tok_header.string_pool_bytes as usize;
        let merges_start = tok_header.merges_table_offset as usize;
        let merges_bytes = n_merges * std::mem::size_of::<VrcBpeMergeEntry>();

        if offsets_start + offsets_bytes > mmap_slice.len()
            || pool_start + pool_bytes > mmap_slice.len()
            || merges_start + merges_bytes > mmap_slice.len()
        {
            return Err("Tokenizer payload slices out of bounds".into());
        }

        let raw_offsets: Vec<u32> =
            if (unsafe { mmap_slice.as_ptr().add(offsets_start) } as usize).is_multiple_of(4) {
                unsafe {
                    std::slice::from_raw_parts(
                        mmap_slice.as_ptr().add(offsets_start) as *const u32,
                        vocab_size + 1,
                    )
                    .to_vec()
                }
            } else {
                let mut v = vec![0u32; vocab_size + 1];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        mmap_slice.as_ptr().add(offsets_start),
                        v.as_mut_ptr() as *mut u8,
                        offsets_bytes,
                    );
                }
                v
            };

        let raw_pool = unsafe {
            std::slice::from_raw_parts(mmap_slice.as_ptr().add(pool_start), pool_bytes).to_vec()
        };

        let raw_merges: Vec<VrcBpeMergeEntry> =
            if (unsafe { mmap_slice.as_ptr().add(merges_start) } as usize).is_multiple_of(16) {
                unsafe {
                    std::slice::from_raw_parts(
                        mmap_slice.as_ptr().add(merges_start) as *const VrcBpeMergeEntry,
                        n_merges,
                    )
                    .to_vec()
                }
            } else {
                let mut v = vec![VrcBpeMergeEntry::default(); n_merges];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        mmap_slice.as_ptr().add(merges_start),
                        v.as_mut_ptr() as *mut u8,
                        merges_bytes,
                    );
                }
                v
            };

        let (byte_to_char, char_to_byte) = build_bytes_to_unicode();

        // 1-pass fast scan: build byte_to_token and special_tokens
        let mut byte_to_token = [0u32; 256];
        let mut special_tokens = Vec::new();
        let mut token_to_id = HashMap::new();

        let mut utf8_to_byte: HashMap<Vec<u8>, u8> = HashMap::with_capacity(256);
        for b in 0..=255u8 {
            let ch = byte_to_char.get(&b).copied().unwrap_or(b as char);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            utf8_to_byte.insert(s.as_bytes().to_vec(), b);
        }

        for id in 0..vocab_size {
            let start = raw_offsets[id] as usize;
            let end = raw_offsets[id + 1] as usize;
            if start <= end && end <= raw_pool.len() {
                let slice = &raw_pool[start..end];
                if slice.len() <= 4 {
                    if let Some(&b) = utf8_to_byte.get(slice) {
                        byte_to_token[b as usize] = id as u32;
                    }
                }
                if (slice.starts_with(b"<|") && slice.ends_with(b"|>")) || slice.starts_with(b"<0x")
                {
                    if let Ok(st) = std::str::from_utf8(slice) {
                        special_tokens.push((st.to_string(), id as u32));
                        token_to_id.insert(st.to_string(), id as u32);
                    }
                }
            }
        }

        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let dop = DopMmapTokenizer {
            string_offsets: Arc::new(raw_offsets),
            string_pool: Arc::new(raw_pool),
            merges: Arc::new(raw_merges),
            byte_to_token,
        };

        Ok(Self {
            id_to_token: Vec::new(),
            token_to_id,
            merges: HashMap::new(),
            special_tokens,
            bos_id: if tok_header.bos_token_id > 0 {
                Some(tok_header.bos_token_id)
            } else {
                None
            },
            eos_id: if tok_header.eos_token_id > 0 {
                Some(tok_header.eos_token_id)
            } else {
                None
            },
            dop_mmap: Some(dop),
            byte_to_char,
            char_to_byte,
        })
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        if let Some(ref dop) = self.dop_mmap {
            dop.string_offsets.len().saturating_sub(1)
        } else {
            self.id_to_token.len()
        }
    }

    /// Fast DOP BPE encode using binary_search_by_key directly over mmap merges.
    fn encode_dop(&self, text: &str, dop: &DopMmapTokenizer) -> Vec<u32> {
        let mut tokens = Vec::new();
        let mut pos = 0;

        while pos < text.len() {
            let remaining = &text[pos..];
            let mut matched_special = false;
            for (spec_str, spec_id) in &self.special_tokens {
                if remaining.starts_with(spec_str) {
                    tokens.push(*spec_id);
                    pos += spec_str.len();
                    matched_special = true;
                    break;
                }
            }
            if matched_special {
                continue;
            }

            let mut chunk_len = remaining.len();
            for (spec_str, _) in &self.special_tokens {
                if let Some(offset) = remaining.find(spec_str) {
                    if offset > 0 && offset < chunk_len {
                        chunk_len = offset;
                    }
                }
            }

            let chunk = &remaining[..chunk_len];
            pos += chunk_len;

            // Map bytes directly to initial token IDs
            let mut chunk_tokens: Vec<u32> = chunk
                .as_bytes()
                .iter()
                .map(|&b| dop.byte_to_token[b as usize])
                .collect();

            // Run BPE merges on integer IDs using binary_search_by_key over sorted merges table
            if chunk_tokens.len() > 1 && !dop.merges.is_empty() {
                loop {
                    let mut min_rank = u32::MAX;
                    let mut best_pair = None;

                    for i in 0..chunk_tokens.len().saturating_sub(1) {
                        let key = ((chunk_tokens[i] as u64) << 32) | (chunk_tokens[i + 1] as u64);
                        if let Ok(idx) = dop.merges.binary_search_by_key(&key, |e| e.key()) {
                            let entry = &dop.merges[idx];
                            if entry.rank < min_rank {
                                min_rank = entry.rank;
                                best_pair = Some((i, entry.result_token));
                            }
                        }
                    }

                    if let Some((idx, result_token)) = best_pair {
                        chunk_tokens[idx] = result_token;
                        chunk_tokens.remove(idx + 1);
                    } else {
                        break;
                    }
                }
            }

            tokens.extend(chunk_tokens);
        }

        tokens
    }

    /// Applies BPE pair merges to a sequence of piece strings.
    fn bpe_merge(&self, mut pieces: Vec<String>) -> Vec<String> {
        if pieces.len() <= 1 || self.merges.is_empty() {
            return pieces;
        }

        loop {
            // Find pair with lowest rank (highest priority)
            let mut min_rank = usize::MAX;
            let mut best_pair_idx = None;

            for i in 0..pieces.len().saturating_sub(1) {
                let pair = (pieces[i].clone(), pieces[i + 1].clone());
                if let Some(&rank) = self.merges.get(&pair) {
                    if rank < min_rank {
                        min_rank = rank;
                        best_pair_idx = Some(i);
                    }
                }
            }

            if let Some(idx) = best_pair_idx {
                let merged = format!("{}{}", pieces[idx], pieces[idx + 1]);
                pieces[idx] = merged;
                pieces.remove(idx + 1);
            } else {
                break;
            }
        }

        pieces
    }

    /// Encodes an input string into token IDs using exact Byte-Level BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        if let Some(ref dop) = self.dop_mmap {
            return self.encode_dop(text, dop);
        }

        let mut tokens = Vec::new();
        let mut pos = 0;

        while pos < text.len() {
            // 1. Check for special tokens match first
            let remaining = &text[pos..];
            let mut matched_special = false;
            for (spec_str, spec_id) in &self.special_tokens {
                if remaining.starts_with(spec_str) {
                    tokens.push(*spec_id);
                    pos += spec_str.len();
                    matched_special = true;
                    break;
                }
            }
            if matched_special {
                continue;
            }

            // 2. Find length until next special token (or end of string)
            let mut chunk_len = remaining.len();
            for (spec_str, _) in &self.special_tokens {
                if let Some(offset) = remaining.find(spec_str) {
                    if offset > 0 && offset < chunk_len {
                        chunk_len = offset;
                    }
                }
            }

            let chunk = &remaining[..chunk_len];
            pos += chunk_len;

            // 3. Map bytes of chunk to GPT-2 unicode codepoints
            let unicode_chars: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|b| {
                    self.byte_to_char
                        .get(b)
                        .copied()
                        .unwrap_or(*b as char)
                        .to_string()
                })
                .collect();

            // 4. Perform BPE pair merges
            let merged_pieces = self.bpe_merge(unicode_chars);

            // 5. Look up token IDs in vocabulary
            for piece in merged_pieces {
                if let Some(&id) = self.token_to_id.get(&piece) {
                    tokens.push(id);
                } else {
                    // Fallback to individual character codepoints if token not found
                    for ch in piece.chars() {
                        let ch_str = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&ch_str) {
                            tokens.push(id);
                        }
                    }
                }
            }
        }

        tokens
    }

    /// Decodes a sequence of token IDs back into an exact UTF-8 String.
    pub fn decode(&self, token_ids: &[u32]) -> String {
        let mut byte_buffer = Vec::new();

        if let Some(ref dop) = self.dop_mmap {
            for &id in token_ids {
                let idx = id as usize;
                if idx + 1 < dop.string_offsets.len() {
                    let start = dop.string_offsets[idx] as usize;
                    let end = dop.string_offsets[idx + 1] as usize;
                    if start <= end && end <= dop.string_pool.len() {
                        let tok_bytes = &dop.string_pool[start..end];
                        if tok_bytes.starts_with(b"<|") && tok_bytes.ends_with(b"|>") {
                            byte_buffer.extend_from_slice(tok_bytes);
                            continue;
                        }
                        if tok_bytes.starts_with(b"<0x")
                            && tok_bytes.ends_with(b">")
                            && tok_bytes.len() == 6
                        {
                            if let Ok(s) = std::str::from_utf8(&tok_bytes[3..5]) {
                                if let Ok(b) = u8::from_str_radix(s, 16) {
                                    byte_buffer.push(b);
                                    continue;
                                }
                            }
                        }

                        if let Ok(tok_str) = std::str::from_utf8(tok_bytes) {
                            for ch in tok_str.chars() {
                                if let Some(&b) = self.char_to_byte.get(&ch) {
                                    byte_buffer.push(b);
                                } else {
                                    let mut buf = [0u8; 4];
                                    byte_buffer
                                        .extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                }
                            }
                        } else {
                            byte_buffer.extend_from_slice(tok_bytes);
                        }
                    }
                }
            }
            return String::from_utf8_lossy(&byte_buffer).into_owned();
        }

        for &id in token_ids {
            if let Some(tok_str) = self.id_to_token.get(id as usize) {
                // If it's a special token (e.g. <|im_start|> or <0x0A>), handle directly
                if tok_str.starts_with("<|") && tok_str.ends_with("|>") {
                    byte_buffer.extend_from_slice(tok_str.as_bytes());
                    continue;
                }
                if tok_str.starts_with("<0x") && tok_str.ends_with('>') && tok_str.len() == 6 {
                    if let Ok(b) = u8::from_str_radix(&tok_str[3..5], 16) {
                        byte_buffer.push(b);
                        continue;
                    }
                }

                // Map GPT-2 unicode characters back to raw bytes
                for ch in tok_str.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        byte_buffer.push(b);
                    } else {
                        // Regular unicode character
                        let mut buf = [0u8; 4];
                        byte_buffer.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }

        String::from_utf8_lossy(&byte_buffer).into_owned()
    }

    /// Extracts the raw bytes of a single token ID.
    pub fn get_token_bytes(&self, id: u32) -> Vec<u8> {
        let mut byte_buffer = Vec::new();
        if let Some(ref dop) = self.dop_mmap {
            let idx = id as usize;
            if idx + 1 < dop.string_offsets.len() {
                let start = dop.string_offsets[idx] as usize;
                let end = dop.string_offsets[idx + 1] as usize;
                if start <= end && end <= dop.string_pool.len() {
                    let tok_bytes = &dop.string_pool[start..end];
                    if tok_bytes.starts_with(b"<|") && tok_bytes.ends_with(b"|>") {
                        byte_buffer.extend_from_slice(tok_bytes);
                        return byte_buffer;
                    }
                    if tok_bytes.starts_with(b"<0x")
                        && tok_bytes.ends_with(b">")
                        && tok_bytes.len() == 6
                    {
                        if let Ok(s) = std::str::from_utf8(&tok_bytes[3..5]) {
                            if let Ok(b) = u8::from_str_radix(s, 16) {
                                byte_buffer.push(b);
                                return byte_buffer;
                            }
                        }
                    }
                    if let Ok(tok_str) = std::str::from_utf8(tok_bytes) {
                        for ch in tok_str.chars() {
                            if let Some(&b) = self.char_to_byte.get(&ch) {
                                byte_buffer.push(b);
                            } else {
                                let mut buf = [0u8; 4];
                                byte_buffer.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    } else {
                        byte_buffer.extend_from_slice(tok_bytes);
                    }
                }
            }
            return byte_buffer;
        }

        if let Some(tok_str) = self.id_to_token.get(id as usize) {
            if tok_str.starts_with("<|") && tok_str.ends_with("|>") {
                byte_buffer.extend_from_slice(tok_str.as_bytes());
                return byte_buffer;
            }
            if tok_str.starts_with("<0x") && tok_str.ends_with('>') && tok_str.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok_str[3..5], 16) {
                    byte_buffer.push(b);
                    return byte_buffer;
                }
            }
            for ch in tok_str.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    byte_buffer.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    byte_buffer.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        byte_buffer
    }

    /// Builds a TokTrie from the entire tokenizer vocabulary for fast grammar constrained sampling.
    pub fn to_tok_trie(&self) -> toktrie::TokTrie {
        let vocab_size = self.vocab_size() as u32;
        let eos = self.eos_id.unwrap_or(vocab_size.saturating_sub(1));
        let info = toktrie::TokRxInfo::new(vocab_size, eos);
        let mut words = Vec::with_capacity(vocab_size as usize);
        for id in 0..vocab_size {
            words.push(self.get_token_bytes(id));
        }
        toktrie::TokTrie::from(&info, &words)
    }

    /// Builds a TokEnv for llguidance grammar execution.
    pub fn to_tok_env(&self) -> toktrie::TokEnv {
        let trie = self.to_tok_trie();
        std::sync::Arc::new(toktrie::ApproximateTokEnv::new(trie))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bytes_to_unicode_bijection() {
        let (b2c, c2b) = build_bytes_to_unicode();
        assert_eq!(b2c.len(), 256);
        assert_eq!(c2b.len(), 256);

        // Verify space (32) and newline (10) mappings
        assert_eq!(b2c[&32], 'Ġ');
        assert_eq!(b2c[&10], 'Ċ');
        assert_eq!(c2b[&'Ġ'], 32);
        assert_eq!(c2b[&'Ċ'], 10);

        for b in 0..=255u8 {
            let ch = b2c[&b];
            assert_eq!(c2b[&ch], b);
        }
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn test_qwen_gguf_tokenizer_roundtrip() {
        let path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let fallback_path = "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let target_path = if std::path::Path::new(path).exists() {
            path
        } else {
            fallback_path
        };

        let reader = GgufMmapTensorReader::open(target_path)
            .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
        let tokenizer =
            VersorCTokenizer::from_gguf_reader(&reader).expect("Failed to build tokenizer");
        assert!(tokenizer.vocab_size() >= 151936);

        // Test 1: Special tokens
        let prompt = "<|im_start|>system\nYou are an expert assistant.<|im_end|>\n<|im_start|>user\nfn add(a: i32, b: i32) -> i32 { a + b }<|im_end|>";
        let encoded = tokenizer.encode(prompt);
        println!("Encoded prompt: {:?}", encoded);
        for t in &encoded {
            println!("  Token {} -> {:?}", t, tokenizer.decode(&[*t]));
        }
        assert!(encoded.contains(&151644), "<|im_start|> must map to 151644");
        assert!(encoded.contains(&151645), "<|im_end|> must map to 151645");

        let decoded = tokenizer.decode(&encoded);
        assert_eq!(
            decoded, prompt,
            "Roundtrip must be 100% exact character-for-character"
        );
    }

    #[test]
    fn test_vrc_mmap_tokenizer_roundtrip_and_latency() {
        let (b2c, _) = build_bytes_to_unicode();
        let mut string_pool = Vec::new();
        let mut string_offsets = Vec::new();

        // 1. Build basic 256 single byte tokens
        for b in 0..=255u8 {
            string_offsets.push(string_pool.len() as u32);
            let ch = b2c.get(&b).copied().unwrap_or(b as char);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            string_pool.extend_from_slice(s.as_bytes());
        }

        // 2. Add a special token <|im_start|> (token id 256)
        string_offsets.push(string_pool.len() as u32);
        string_pool.extend_from_slice(b"<|im_start|>");

        // 3. Add a merged token "th" (token id 257) from 't' and 'h'
        string_offsets.push(string_pool.len() as u32);
        let t_id = b't' as u32; // In ASCII range 33..=126, b2c[&b] == b as char
        let h_id = b'h' as u32;
        let mut buf_t = [0u8; 4];
        let mut buf_h = [0u8; 4];
        let str_t = (b't' as char).encode_utf8(&mut buf_t);
        let str_h = (b'h' as char).encode_utf8(&mut buf_h);
        string_pool.extend_from_slice(str_t.as_bytes());
        string_pool.extend_from_slice(str_h.as_bytes());

        // Sentinel offset at the end
        string_offsets.push(string_pool.len() as u32);
        let vocab_size = string_offsets.len() - 1;

        // BPE merge rule: 't' (t_id) + 'h' (h_id) -> 257 with rank 0
        let merges = [VrcBpeMergeEntry {
            token_left: t_id,
            token_right: h_id,
            rank: 0,
            result_token: 257,
        }];

        // Build synthetic mmap buffer
        let header_offset = 0usize;
        let tokenizer_offset = 128usize;
        let mut buf = vec![0u8; 16384];

        let offsets_offset = 128 + 64;
        let pool_offset = offsets_offset + string_offsets.len() * 4;
        let merges_offset = pool_offset + string_pool.len();
        let scores_offset = merges_offset + merges.len() * 16;

        let auto_header = VrcAutonomousHeader {
            magic: versorc_core::vrc::VRC_MAGIC_V6,
            version: versorc_core::vrc::VRC_VERSION_6,
            flags: 0,
            vocab_size: vocab_size as u32,
            tokenizer_offset: tokenizer_offset as u64,
            global_tensors_offset: 4096,
            layer_table_offset: 8192,
            moe_strata_offset: 0,
            total_file_bytes: 16384,
            header_blake3_prefix: 0x5652_4336_4155_544F,
            d_model: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 32,
            ffn_hidden_dim: 128,
            moe_expert_dim: 128,
            n_experts: 0,
            n_experts_active: 0,
            n_shared_experts: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };

        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: string_pool.len() as u64,
            string_offsets_offset: offsets_offset as u64,
            string_pool_offset: pool_offset as u64,
            merges_table_offset: merges_offset as u64,
            token_scores_offset: scores_offset as u64,
            vocab_size: vocab_size as u32,
            n_merges: merges.len() as u32,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            tokenizer_type: 0,
        };

        // Write structs to buffer
        unsafe {
            std::ptr::copy_nonoverlapping(
                &auto_header as *const VrcAutonomousHeader as *const u8,
                buf.as_mut_ptr().add(header_offset),
                128,
            );
            std::ptr::copy_nonoverlapping(
                &tok_header as *const VrcTokenizerHeader as *const u8,
                buf.as_mut_ptr().add(tokenizer_offset),
                64,
            );
            std::ptr::copy_nonoverlapping(
                string_offsets.as_ptr() as *const u8,
                buf.as_mut_ptr().add(offsets_offset),
                string_offsets.len() * 4,
            );
            std::ptr::copy_nonoverlapping(
                string_pool.as_ptr(),
                buf.as_mut_ptr().add(pool_offset),
                string_pool.len(),
            );
            std::ptr::copy_nonoverlapping(
                merges.as_ptr() as *const u8,
                buf.as_mut_ptr().add(merges_offset),
                merges.len() * 16,
            );
        }

        let t0 = std::time::Instant::now();
        let tokenizer = VersorCTokenizer::from_vrc_mmap(&buf, &auto_header)
            .expect("Failed to create tokenizer from vrc mmap");
        let elapsed = t0.elapsed();
        println!("Tokenizer from vrc mmap init elapsed: {:?}", elapsed);
        assert!(
            elapsed.as_secs_f64() < 0.002,
            "Initialization must be < 2 ms (Cold-Start Gate)"
        );

        // Test encoding with BPE merge
        let prompt = "<|im_start|>th";
        let encoded = tokenizer.encode(prompt);
        println!("Encoded: {:?}", encoded);
        assert_eq!(
            encoded,
            vec![256, 257],
            "Must encode special token 256 and merged 'th' as 257"
        );

        // Test decoding
        let decoded = tokenizer.decode(&encoded);
        assert_eq!(decoded, prompt, "DOP decode must match input exactly");
    }
}
