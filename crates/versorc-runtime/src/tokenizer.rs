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
use versorc_core::vrc::{
    VrcAutonomousHeader, VrcBpeMergeEntry, VrcTokenizerHeader, VRC_PRE_TOKENIZER_DEEPSEEK,
    VRC_PRE_TOKENIZER_GPT2, VRC_PRE_TOKENIZER_LLAMA3, VRC_PRE_TOKENIZER_QWEN2,
    VRC_PRE_TOKENIZER_REFACT,
};
use versorc_core::GgufMmapTensorReader;

/// Byte-level BPE pre-tokenization family (matches GGUF `tokenizer.ggml.pre` / `llama.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// No pre-tokenization (raw byte-fallback / unit-test tokenizers without merges).
    None,
    /// OpenAI GPT-2 / OLMoE (` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`, `\s+(?!\S)`).
    Gpt2,
    /// IBM Granite 3.1 / StarCoder / Refact (two-stage: individual digits `\p{N}`, then GPT-2).
    Refact,
    /// Qwen2 / Qwen2.5 (`[^\r\n\p{L}\p{N}]?\p{L}+`, single digit `\p{N}`, ` ?[^\s\p{L}\p{N}]+[\r\n]*`).
    Qwen2,
    /// Llama-3 / cl100k_base (same as Qwen2 with 1..=3 digit groups `\p{N}{1,3}`).
    Llama3,
    /// DeepSeek-MoE / DeepSeek-LLM (single digit `\p{N}` + GPT-2 word/punct splits).
    DeepSeek,
}

impl PreTokenizerKind {
    pub fn from_gguf_pre(pre: &str) -> Option<Self> {
        match pre.to_ascii_lowercase().as_str() {
            "refact" | "starcoder" | "granite" => Some(Self::Refact),
            "qwen2" | "qwen" => Some(Self::Qwen2),
            "llama-bpe" | "llama3" | "dbrx" | "smaug-bpe" => Some(Self::Llama3),
            "deepseek-llm" | "deepseek-coder" | "deepseek-v3" => Some(Self::DeepSeek),
            "gpt2" | "olmo" | "olmoe" | "default" => Some(Self::Gpt2),
            _ => None,
        }
    }

    pub fn from_vrc_code(code: u32) -> Option<Self> {
        match code {
            VRC_PRE_TOKENIZER_GPT2 => Some(Self::Gpt2),
            VRC_PRE_TOKENIZER_REFACT => Some(Self::Refact),
            VRC_PRE_TOKENIZER_QWEN2 => Some(Self::Qwen2),
            VRC_PRE_TOKENIZER_LLAMA3 => Some(Self::Llama3),
            VRC_PRE_TOKENIZER_DEEPSEEK => Some(Self::DeepSeek),
            _ => None,
        }
    }
}

#[inline]
fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

/// Matches English contractions `'s|'t|'re|'ve|'m|'ll|'d` at the start of `s`.
#[inline]
fn match_contraction(s: &str, case_insensitive: bool) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let norm = |x: u8| if case_insensitive { x.to_ascii_lowercase() } else { x };
    let c1 = norm(b[1]);
    if b.len() >= 3 {
        let c2 = norm(b[2]);
        if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// Single-pass O(N) GPT-2 / OLMoE regex pre-tokenizer (zero regex crate, zero backtracking).
fn pre_tokenize_gpt2_core<'a>(seg: &'a str, out: &mut Vec<&'a str>) {
    let mut pos = 0usize;
    while pos < seg.len() {
        let rem = &seg[pos..];
        if let Some(len) = match_contraction(rem, false) {
            out.push(&rem[..len]);
            pos += len;
            continue;
        }

        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };

        // 1. Optional single ' ' + \p{L}+
        if c0.is_alphabetic() {
            let mut end = c0.len_utf8();
            for (idx, ch) in chars {
                if ch.is_alphabetic() {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }
        if c0 == ' ' {
            if let Some((i1, c1)) = chars.next() {
                if c1.is_alphabetic() {
                    let mut end = i1 + c1.len_utf8();
                    for (idx, ch) in chars {
                        if ch.is_alphabetic() {
                            end = idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&rem[..end]);
                    pos += end;
                    continue;
                }
                if c1.is_numeric() {
                    let mut end = i1 + c1.len_utf8();
                    for (idx, ch) in chars {
                        if ch.is_numeric() {
                            end = idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&rem[..end]);
                    pos += end;
                    continue;
                }
                if is_punct(c1) {
                    let mut end = i1 + c1.len_utf8();
                    for (idx, ch) in chars {
                        if is_punct(ch) {
                            end = idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&rem[..end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 2. \p{N}+
        if c0.is_numeric() {
            let mut end = c0.len_utf8();
            for (idx, ch) in rem[end..].char_indices() {
                if ch.is_numeric() {
                    end = c0.len_utf8() + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }

        // 3. [^\s\p{L}\p{N}]+
        if is_punct(c0) {
            let mut end = c0.len_utf8();
            for (idx, ch) in rem[end..].char_indices() {
                if is_punct(ch) {
                    end = c0.len_utf8() + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }

        // 4. Whitespace: \s+(?!\S) | \s+
        let mut ws_end = 0usize;
        let mut prev_ws_end = 0usize;
        let mut ws_count = 0usize;
        for (idx, ch) in rem.char_indices() {
            if ch.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = idx + ch.len_utf8();
                ws_count += 1;
            } else {
                break;
            }
        }
        let emit_end = if ws_end < rem.len() && ws_count >= 2 {
            prev_ws_end
        } else {
            ws_end
        };
        out.push(&rem[..emit_end]);
        pos += emit_end;
    }
}

/// Single-pass O(N) Qwen2 / Llama-3 pre-tokenizer (`max_digits = 1` for Qwen2, `3` for Llama-3).
fn pre_tokenize_qwen2_llama3<'a>(seg: &'a str, max_digits: usize, out: &mut Vec<&'a str>) {
    let mut pos = 0usize;
    while pos < seg.len() {
        let rem = &seg[pos..];
        if let Some(len) = match_contraction(rem, true) {
            out.push(&rem[..len]);
            pos += len;
            continue;
        }

        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };

        // 1. [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut end = c0.len_utf8();
            for (idx, ch) in chars {
                if ch.is_alphabetic() {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
            let mut peek = chars.clone();
            if let Some((i1, c1)) = peek.next() {
                if c1.is_alphabetic() {
                    let mut end = i1 + c1.len_utf8();
                    for (idx, ch) in peek {
                        if ch.is_alphabetic() {
                            end = idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&rem[..end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 2. \p{N}{1,max_digits}
        if c0.is_numeric() {
            let mut end = c0.len_utf8();
            let mut cnt = 1usize;
            for (idx, ch) in chars {
                if cnt < max_digits && ch.is_numeric() {
                    end = idx + ch.len_utf8();
                    cnt += 1;
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }

        // 3.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let punct_start_opt = if is_punct(c0) {
            Some(c0.len_utf8())
        } else if c0 == ' ' {
            chars
                .clone()
                .next()
                .filter(|&(_, c1)| is_punct(c1))
                .map(|(i1, c1)| i1 + c1.len_utf8())
        } else {
            None
        };
        if let Some(mut end) = punct_start_opt {
            for (idx, ch) in rem[end..].char_indices() {
                if is_punct(ch) {
                    end += ch.len_utf8();
                } else {
                    let _ = idx;
                    break;
                }
            }
            for (_, ch) in rem[end..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rem[..end]);
            pos += end;
            continue;
        }

        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut ws_end = 0usize;
        let mut prev_ws_end = 0usize;
        let mut last_nl_end = 0usize;
        let mut ws_count = 0usize;
        for (idx, ch) in rem.char_indices() {
            if ch.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = idx + ch.len_utf8();
                ws_count += 1;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = ws_end;
                }
            } else {
                break;
            }
        }
        let emit_end = if last_nl_end > 0 {
            last_nl_end
        } else if ws_end < rem.len() && ws_count >= 2 {
            prev_ws_end
        } else {
            ws_end
        };
        out.push(&rem[..emit_end]);
        pos += emit_end;
    }
}

/// Splits a non-special text chunk into BPE pre-tokens in strict O(N) time with zero allocations
/// per slice. Matches `llama.cpp` pre-tokenization for Refact/Granite, Qwen2, Llama-3, and GPT-2.
pub fn pre_tokenize_chunk<'a>(chunk: &'a str, kind: PreTokenizerKind, out: &mut Vec<&'a str>) {
    out.clear();
    if chunk.is_empty() {
        return;
    }
    match kind {
        PreTokenizerKind::None => out.push(chunk),
        PreTokenizerKind::Gpt2 => pre_tokenize_gpt2_core(chunk, out),
        PreTokenizerKind::Refact | PreTokenizerKind::DeepSeek => {
            // Exact two-stage `LLAMA_VOCAB_PRE_TYPE_REFACT` split:
            // Stage 1 isolates every single Unicode digit `\p{N}`;
            // Stage 2 applies GPT-2 pre-tokenization to each non-digit span.
            let mut seg_start = 0usize;
            for (idx, ch) in chunk.char_indices() {
                if ch.is_numeric() {
                    if idx > seg_start {
                        pre_tokenize_gpt2_core(&chunk[seg_start..idx], out);
                    }
                    let d_end = idx + ch.len_utf8();
                    out.push(&chunk[idx..d_end]);
                    seg_start = d_end;
                }
            }
            if seg_start < chunk.len() {
                pre_tokenize_gpt2_core(&chunk[seg_start..], out);
            }
        }
        PreTokenizerKind::Qwen2 => pre_tokenize_qwen2_llama3(chunk, 1, out),
        PreTokenizerKind::Llama3 => pre_tokenize_qwen2_llama3(chunk, 3, out),
    }
}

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
    pub chat_template: Option<String>,
    pub pre_tokenizer: PreTokenizerKind,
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
        let chat_template = reader
            .get_string("tokenizer.chat_template")
            .map(str::to_owned);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();

        let is_xml_control = |tok: &str| {
            matches!(
                tok,
                "<think>"
                    | "</think>"
                    | "<tool_call>"
                    | "</tool_call>"
                    | "<tool_response>"
                    | "</tool_response>"
            )
        };
        for (id, token) in tokens.iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
            // Identify standard control and special tokens
            if (token.starts_with("<|") && token.ends_with("|>"))
                || token.starts_with("<0x")
                || is_xml_control(token)
            {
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

        let pre_tokenizer = reader
            .get_string("tokenizer.ggml.pre")
            .and_then(PreTokenizerKind::from_gguf_pre)
            .unwrap_or_else(|| {
                if token_to_id.contains_key("<|start_of_role|>") {
                    PreTokenizerKind::Refact
                } else if token_to_id.contains_key("<|im_start|>") {
                    PreTokenizerKind::Qwen2
                } else if token_to_id.contains_key("<|start_header_id|>") {
                    PreTokenizerKind::Llama3
                } else if !merges.is_empty() {
                    PreTokenizerKind::Gpt2
                } else {
                    PreTokenizerKind::None
                }
            });

        let (byte_to_char, char_to_byte) = build_bytes_to_unicode();

        Some(Self {
            id_to_token: tokens,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            chat_template,
            pre_tokenizer,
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
            chat_template: None,
            pre_tokenizer: PreTokenizerKind::None,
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
                let is_xml_control_bytes = matches!(
                    slice,
                    b"<think>"
                        | b"</think>"
                        | b"<tool_call>"
                        | b"</tool_call>"
                        | b"<tool_response>"
                        | b"</tool_response>"
                );
                if (slice.starts_with(b"<|") && slice.ends_with(b"|>"))
                    || slice.starts_with(b"<0x")
                    || is_xml_control_bytes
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

        let resolved_eos_id = if tok_header.eos_token_id > 0
            && (tok_header.eos_token_id as usize) < tok_header.vocab_size as usize
        {
            Some(tok_header.eos_token_id)
        } else if tok_header.eos_token_id == 0 && dop.string_offsets.len() >= 2 {
            let s0 = dop.string_offsets[0] as usize;
            let e0 = dop.string_offsets[1] as usize;
            let tok0 = std::str::from_utf8(&dop.string_pool[s0..e0]).unwrap_or("");
            if tok0.contains("end") || tok0.contains("eos") || tok0 == "</s>" {
                Some(0)
            } else {
                None
            }
        } else {
            None
        };

        let chat_template =
            versorc_core::vrc::extract_chat_template_from_vrc_mmap(mmap_slice, header, &tok_header);

        let pre_tokenizer = PreTokenizerKind::from_vrc_code(tok_header.explicit_pre_tokenizer())
            .unwrap_or_else(|| {
                if header.explicit_arch_name() == Some("granitemoe")
                    || token_to_id.contains_key("<|start_of_role|>")
                {
                    PreTokenizerKind::Refact
                } else if header.explicit_arch_name() == Some("qwen")
                    || token_to_id.contains_key("<|im_start|>")
                {
                    PreTokenizerKind::Qwen2
                } else if token_to_id.contains_key("<|start_header_id|>") {
                    PreTokenizerKind::Llama3
                } else if header.explicit_arch_name() == Some("olmoe") {
                    PreTokenizerKind::Gpt2
                } else if header.explicit_arch_name() == Some("deepseek") {
                    PreTokenizerKind::DeepSeek
                } else if !dop.merges.is_empty() {
                    PreTokenizerKind::Gpt2
                } else {
                    PreTokenizerKind::None
                }
            });

        let resolved_bos_id = match tok_header.explicit_add_bos() {
            Some(false) => None,
            Some(true) => {
                if (tok_header.bos_token_id as usize) < tok_header.vocab_size as usize {
                    Some(tok_header.bos_token_id)
                } else {
                    None
                }
            }
            None => {
                if matches!(pre_tokenizer, PreTokenizerKind::Refact | PreTokenizerKind::Qwen2) {
                    None
                } else if tok_header.bos_token_id > 0 {
                    Some(tok_header.bos_token_id)
                } else {
                    None
                }
            }
        };

        Ok(Self {
            id_to_token: Vec::new(),
            token_to_id,
            merges: HashMap::new(),
            special_tokens,
            bos_id: resolved_bos_id,
            eos_id: resolved_eos_id,
            chat_template,
            pre_tokenizer,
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

    /// Fast DOP BPE encode using O(N) pre-tokenization + zero-alloc O(N log N) heap BPE
    /// directly over mmap merges.
    fn encode_dop(&self, text: &str, dop: &DopMmapTokenizer) -> Vec<u32> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        type DopMergeItem = (u32, usize, u32, u32, u32);

        let mut tokens = Vec::with_capacity(text.len() / 3 + 8);
        let mut pre_pieces: Vec<&str> = Vec::with_capacity(256);
        let mut chunk_tokens: Vec<u32> = Vec::with_capacity(64);
        let mut prev: Vec<u32> = Vec::with_capacity(64);
        let mut next: Vec<u32> = Vec::with_capacity(64);
        let mut alive: Vec<bool> = Vec::with_capacity(64);
        let mut heap: BinaryHeap<Reverse<DopMergeItem>> = BinaryHeap::with_capacity(64);

        let lookup_merge = |a: u32, b: u32| -> Option<(u32, u32)> {
            let key = ((a as u64) << 32) | (b as u64);
            dop.merges
                .binary_search_by_key(&key, |e| e.key())
                .ok()
                .map(|idx| {
                    let entry = &dop.merges[idx];
                    (entry.rank, entry.result_token)
                })
        };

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

            pre_tokenize_chunk(chunk, self.pre_tokenizer, &mut pre_pieces);

            for &piece in &pre_pieces {
                let bytes = piece.as_bytes();
                let n = bytes.len();
                if n == 0 {
                    continue;
                }
                if n == 1 || dop.merges.is_empty() {
                    for &b in bytes {
                        tokens.push(dop.byte_to_token[b as usize]);
                    }
                    continue;
                }
                if n == 2 {
                    let a = dop.byte_to_token[bytes[0] as usize];
                    let b = dop.byte_to_token[bytes[1] as usize];
                    if let Some((_rank, res)) = lookup_merge(a, b) {
                        tokens.push(res);
                    } else {
                        tokens.push(a);
                        tokens.push(b);
                    }
                    continue;
                }

                chunk_tokens.clear();
                chunk_tokens.extend(bytes.iter().map(|&b| dop.byte_to_token[b as usize]));

                prev.clear();
                next.clear();
                alive.clear();
                heap.clear();
                for i in 0..n {
                    prev.push(if i == 0 { u32::MAX } else { (i - 1) as u32 });
                    next.push(if i + 1 < n { (i + 1) as u32 } else { u32::MAX });
                    alive.push(true);
                }

                for i in 0..(n - 1) {
                    let a = chunk_tokens[i];
                    let b = chunk_tokens[i + 1];
                    if let Some((rank, res)) = lookup_merge(a, b) {
                        heap.push(Reverse((rank, i, a, b, res)));
                    }
                }

                while let Some(Reverse((_rank, i, exp_left, exp_right, merged_tok))) = heap.pop() {
                    if !alive[i] || chunk_tokens[i] != exp_left {
                        continue;
                    }
                    let j_u32 = next[i];
                    if j_u32 == u32::MAX {
                        continue;
                    }
                    let j = j_u32 as usize;
                    if !alive[j] || chunk_tokens[j] != exp_right {
                        continue;
                    }

                    chunk_tokens[i] = merged_tok;
                    alive[j] = false;
                    let nj = next[j];
                    next[i] = nj;
                    if nj != u32::MAX {
                        prev[nj as usize] = i as u32;
                    }

                    let pi = prev[i];
                    if pi != u32::MAX {
                        let pi_idx = pi as usize;
                        if alive[pi_idx] {
                            let a = chunk_tokens[pi_idx];
                            let b = chunk_tokens[i];
                            if let Some((rank, res)) = lookup_merge(a, b) {
                                heap.push(Reverse((rank, pi_idx, a, b, res)));
                            }
                        }
                    }
                    if nj != u32::MAX {
                        let nj_idx = nj as usize;
                        if alive[nj_idx] {
                            let a = chunk_tokens[i];
                            let b = chunk_tokens[nj_idx];
                            if let Some((rank, res)) = lookup_merge(a, b) {
                                heap.push(Reverse((rank, i, a, b, res)));
                            }
                        }
                    }
                }

                let mut cur = 0usize;
                while cur < n {
                    if alive[cur] {
                        tokens.push(chunk_tokens[cur]);
                    }
                    let nxt = next[cur];
                    if nxt == u32::MAX {
                        break;
                    }
                    cur = nxt as usize;
                }
            }
        }

        tokens
    }

    /// Applies BPE pair merges to a sequence of piece strings in O(N log N) time.
    fn bpe_merge(&self, mut pieces: Vec<String>) -> Vec<String> {
        let n = pieces.len();
        if n <= 1 || self.merges.is_empty() {
            return pieces;
        }

        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let mut prev: Vec<u32> = (0..n)
            .map(|i| if i == 0 { u32::MAX } else { (i - 1) as u32 })
            .collect();
        let mut next: Vec<u32> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as u32 } else { u32::MAX })
            .collect();
        let mut alive = vec![true; n];
        let mut version = vec![0u32; n];
        // Heap tuple: Reverse((rank, left_idx, right_idx, ver_left, ver_right))
        type PieceMergeItem = (usize, usize, usize, u32, u32);
        let mut heap: BinaryHeap<Reverse<PieceMergeItem>> = BinaryHeap::with_capacity(n);

        for i in 0..(n - 1) {
            if let Some(&rank) = self.merges.get(&(pieces[i].clone(), pieces[i + 1].clone())) {
                heap.push(Reverse((rank, i, i + 1, 0, 0)));
            }
        }

        while let Some(Reverse((_rank, i, j, vi, vj))) = heap.pop() {
            if !alive[i] || !alive[j] || next[i] != j as u32 || version[i] != vi || version[j] != vj
            {
                continue;
            }
            let right_piece = std::mem::take(&mut pieces[j]);
            pieces[i].push_str(&right_piece);
            version[i] = version[i].wrapping_add(1);
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if nj != u32::MAX {
                prev[nj as usize] = i as u32;
            }

            let pi = prev[i];
            if pi != u32::MAX {
                let pi_idx = pi as usize;
                if alive[pi_idx] {
                    if let Some(&rank) =
                        self.merges.get(&(pieces[pi_idx].clone(), pieces[i].clone()))
                    {
                        heap.push(Reverse((rank, pi_idx, i, version[pi_idx], version[i])));
                    }
                }
            }
            if nj != u32::MAX {
                let nj_idx = nj as usize;
                if alive[nj_idx] {
                    if let Some(&rank) =
                        self.merges.get(&(pieces[i].clone(), pieces[nj_idx].clone()))
                    {
                        heap.push(Reverse((rank, i, nj_idx, version[i], version[nj_idx])));
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        let mut cur = 0usize;
        while cur < n {
            if alive[cur] {
                out.push(std::mem::take(&mut pieces[cur]));
            }
            let nxt = next[cur];
            if nxt == u32::MAX {
                break;
            }
            cur = nxt as usize;
        }
        out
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
        let mut pre_pieces: Vec<&str> = Vec::with_capacity(256);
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

            // 3. Pre-tokenize into lexical BPE segments before merging
            pre_tokenize_chunk(chunk, self.pre_tokenizer, &mut pre_pieces);

            for &sub in &pre_pieces {
                let unicode_chars: Vec<String> = sub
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

                // 4. Perform BPE pair merges within each pre-tokenized piece
                let merged_pieces = self.bpe_merge(unicode_chars);

                // 5. Look up token IDs in vocabulary
                for piece in merged_pieces {
                    if let Some(&id) = self.token_to_id.get(&piece) {
                        tokens.push(id);
                    } else {
                        for ch in piece.chars() {
                            let ch_str = ch.to_string();
                            if let Some(&id) = self.token_to_id.get(&ch_str) {
                                tokens.push(id);
                            }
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

/// Stateful incremental UTF-8 stream decoder for byte-level BPE tokenizers.
/// Accumulates raw bytes emitted by `VersorCTokenizer::get_token_bytes(id)` and
/// flushes only complete valid UTF-8 characters per token step, holding back
/// incomplete 1..=3 byte UTF-8 prefixes until continuation bytes arrive.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(8),
        }
    }

    pub fn push_token(&mut self, tokenizer: &VersorCTokenizer, token_id: u32) -> String {
        let bytes = tokenizer.get_token_bytes(token_id);
        self.push_bytes(&bytes)
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: `from_utf8` guarantees `0..valid_up_to` is valid UTF-8.
                        let valid_prefix =
                            unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(valid_prefix);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid_up_to + invalid_len);
                        }
                        None => {
                            // Incomplete trailing multi-byte sequence (1..=3 bytes): keep for next token.
                            if valid_up_to > 0 {
                                self.pending.drain(..valid_up_to);
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_stream_decoder_split_multibyte_sequences() {
        let mut dec = Utf8StreamDecoder::new();
        // Split multi-byte UTF-8 sequence byte-by-byte across single-byte tokens
        let full = "¡HOLA! código";
        let mut reconstructed = String::new();
        for &b in full.as_bytes() {
            reconstructed.push_str(&dec.push_bytes(&[b]));
        }
        reconstructed.push_str(&dec.flush_lossy());
        assert_eq!(reconstructed, full);
        assert!(!reconstructed.contains('\u{FFFD}'));
    }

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

    #[test]
    fn test_bpe_heap_matches_naive_and_scales_linearly() {
        // Verify exact bitwise equivalence against naive O(N^2) BPE on cascading merges
        // and confirm 16 KB prompt tokenization finishes in milliseconds (not seconds).
        let mut id_to_token = Vec::new();
        let mut token_to_id = HashMap::new();
        for b in 0..=255u8 {
            let s = (b as char).to_string();
            token_to_id.insert(s.clone(), b as u32);
            id_to_token.push(s);
        }
        let mut merges = HashMap::new();
        // Cascading merges: ('a','b')->0, ('ab','c')->1, ('c','d')->2, ('ab','cd')->3, ('a','a')->4
        merges.insert(("a".to_string(), "b".to_string()), 0usize);
        merges.insert(("ab".to_string(), "c".to_string()), 1usize);
        merges.insert(("c".to_string(), "d".to_string()), 2usize);
        merges.insert(("ab".to_string(), "cd".to_string()), 3usize);
        merges.insert(("a".to_string(), "a".to_string()), 4usize);

        let (byte_to_char, char_to_byte) = build_bytes_to_unicode();
        let tok = VersorCTokenizer {
            id_to_token,
            token_to_id,
            merges: merges.clone(),
            special_tokens: Vec::new(),
            bos_id: None,
            eos_id: None,
            chat_template: None,
            pre_tokenizer: PreTokenizerKind::None,
            dop_mmap: None,
            byte_to_char,
            char_to_byte,
        };

        let sample = "aaababcdabcaaaababcd";
        let pieces: Vec<String> = sample.chars().map(|c| c.to_string()).collect();
        let fast = tok.bpe_merge(pieces.clone());

        // Reference naive O(N^2) merge loop
        let mut naive = pieces;
        loop {
            let mut min_rank = usize::MAX;
            let mut best = None;
            for i in 0..naive.len().saturating_sub(1) {
                if let Some(&r) = merges.get(&(naive[i].clone(), naive[i + 1].clone())) {
                    if r < min_rank {
                        min_rank = r;
                        best = Some(i);
                    }
                }
            }
            if let Some(i) = best {
                let m = format!("{}{}", naive[i], naive[i + 1]);
                naive[i] = m;
                naive.remove(i + 1);
            } else {
                break;
            }
        }
        assert_eq!(fast, naive, "O(N log N) heap BPE must be bitwise-identical to naive BPE");

        // Performance scaling check on 16 KB input (previously ~8+ seconds under O(N^2))
        let big: Vec<String> = "ababcdabcaaa".repeat(1400).chars().map(|c| c.to_string()).collect();
        let t0 = std::time::Instant::now();
        let big_out = tok.bpe_merge(big);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!big_out.is_empty());
        assert!(
            elapsed_ms < 250.0,
            "16 KB BPE merge took {:.1} ms (must be O(N log N) < 250 ms)",
            elapsed_ms
        );
    }

    #[test]
    fn test_pre_tokenize_refact_qwen2_and_gpt2_boundaries() {
        let mut out = Vec::new();

        // 1. Refact / Granite 3.1: single-digit isolation + GPT-2 word/punct splits
        pre_tokenize_chunk(
            "What is 42.5 + 185? def rle_encode(s: str) -> str:",
            PreTokenizerKind::Refact,
            &mut out,
        );
        assert_eq!(
            out,
            vec![
                "What", " is", " ", "4", "2", ".", "5", " +", " ", "1", "8", "5", "?", " def",
                " rle", "_", "encode", "(", "s", ":", " str", ")", " ->", " str", ":"
            ]
        );
        assert_eq!(out.concat(), "What is 42.5 + 185? def rle_encode(s: str) -> str:");

        // 2. Refact JSON indentation preserves \n   before trailing space + quote
        pre_tokenize_chunk("\n    \"name\": \"read_file\"", PreTokenizerKind::Refact, &mut out);
        assert_eq!(
            out,
            vec!["\n   ", " \"", "name", "\":", " \"", "read", "_", "file", "\""]
        );
        assert_eq!(out.concat(), "\n    \"name\": \"read_file\"");

        // 3. GPT-2 / OLMoE keeps multi-digit numbers with optional leading space
        pre_tokenize_chunk("year 2010 and 42", PreTokenizerKind::Gpt2, &mut out);
        assert_eq!(out, vec!["year", " 2010", " and", " 42"]);

        // 4. Qwen2 splits single digits and attaches non-newline prefix to letters
        pre_tokenize_chunk("don't fail 2026\n  ok", PreTokenizerKind::Qwen2, &mut out);
        assert_eq!(out, vec!["don", "'t", " fail", " ", "2", "0", "2", "6", "\n", " ", " ok"]);
        assert_eq!(out.concat(), "don't fail 2026\n  ok");

        // 5. Llama-3 groups digits up to 3
        pre_tokenize_chunk("202612", PreTokenizerKind::Llama3, &mut out);
        assert_eq!(out, vec!["202", "612"]);

        // 6. Linear scaling check on 64 KB text (< 10 ms)
        let big = "def func_123(x: int) -> int: return x + 42\n".repeat(1500);
        let t0 = std::time::Instant::now();
        pre_tokenize_chunk(&big, PreTokenizerKind::Refact, &mut out);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.concat().len(), big.len());
        assert!(ms < 50.0, "64 KB pre_tokenize_chunk took {:.2} ms", ms);
    }
}
