// ============================================================================
// VERSORC-CLI: MODEL ARTIFACT METADATA
// License: Apache-2.0
//
// The server used to answer /api/tags and /v1/models with invented values
// (size = 177500000, digest = "versorc-sha256-active-e8", parameter_size = "1.5B",
// modified_at = "2026-10-25T00:00:00Z", created = 1792348800). Everything here is
// derived from the file on disk: length, mtime, and a real SHA-256 over
// (file length || first 64 KiB). Name-derived fields (parameter size, quant tag)
// are parsed from the filename and stay empty when the name carries no token.
// ============================================================================

use std::io::Read;
use std::path::Path;

/// Size of the content prefix folded into the artifact digest.
const DIGEST_PREFIX_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Default)]
pub struct ArtifactMeta {
    pub size: u64,
    /// Unix seconds from the file mtime.
    pub created: i64,
    /// RFC3339 UTC rendering of `created`.
    pub modified: String,
    /// `sha256:<hex>` over (length || prefix). Empty when the file is unreadable.
    pub digest: String,
    /// Parsed from the filename (e.g. "1.5B"); empty when absent.
    pub parameter_size: String,
    /// Parsed from the filename (e.g. "Q4_K_M", "FP16"); empty when absent.
    pub quantization: String,
}

pub fn artifact_meta(path: &Path, fallback_size: u64) -> ArtifactMeta {
    let meta = std::fs::metadata(path).ok();
    let size = meta.as_ref().map(|m| m.len()).unwrap_or(fallback_size);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");

    ArtifactMeta {
        size,
        created: mtime,
        modified: utc_iso8601(mtime),
        digest: sha256_file_prefix(path)
            .map(|hex| format!("sha256:{}", hex))
            .unwrap_or_default(),
        parameter_size: parse_parameter_size(name).unwrap_or_default(),
        quantization: parse_quantization(name).unwrap_or_default(),
    }
}

/// Best-effort match between a loaded model name (a file stem) and a discovered artifact.
pub fn matches_model_name(artifact_name: &str, model_name: &str) -> bool {
    let stem = artifact_name
        .trim_end_matches(".vrc")
        .trim_end_matches(".gguf");
    stem == model_name || model_name.starts_with(stem) || stem.starts_with(model_name)
}

fn parse_parameter_size(name: &str) -> Option<String> {
    let stem = name.trim_end_matches(".gguf").trim_end_matches(".vrc");
    // Do NOT split on '.': the decimal point is part of tokens like "1.5B".
    for token in stem.split(['-', '_', ' ']) {
        let bytes = token.as_bytes();
        if bytes.len() < 2 {
            continue;
        }
        let last = bytes[bytes.len() - 1];
        if last != b'b' && last != b'B' {
            continue;
        }
        let head = &token[..token.len() - 1];
        if head.chars().all(|c| c.is_ascii_digit() || c == '.')
            && head.chars().any(|c| c.is_ascii_digit())
        {
            return Some(format!("{}B", head));
        }
    }
    None
}

fn parse_quantization(name: &str) -> Option<String> {
    let stem = name.trim_end_matches(".gguf").trim_end_matches(".vrc");
    // Keep underscores: they are part of tags such as Q4_K_M.
    for token in stem.split(['-', ' ']) {
        let upper = token.to_ascii_uppercase();
        if upper == "FP16" || upper == "F16" || upper == "FP32" || upper == "BF16" {
            return Some(upper);
        }
        if upper == "INT4" || upper == "INT8" {
            return Some(upper);
        }
        if (upper.starts_with('Q') || upper.starts_with("IQ"))
            && upper.chars().any(|c| c.is_ascii_digit())
            && upper.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Some(upper);
        }
    }
    None
}

/// Current wall-clock seconds since the Unix epoch.
pub fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Current UTC timestamp formatted as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn now_utc_iso8601() -> String {
    utc_iso8601(now_unix_secs())
}

/// Howard Hinnant's civil-from-days; avoids pulling a date crate into the CLI.
pub fn utc_iso8601(unix_secs: i64) -> String {
    if unix_secs <= 0 {
        return String::new();
    }
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

fn sha256_file_prefix(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut prefix = vec![0u8; DIGEST_PREFIX_BYTES];
    let mut filled = 0usize;
    while filled < prefix.len() {
        match file.read(&mut prefix[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => return None,
        }
    }
    prefix.truncate(filled);
    let len = std::fs::metadata(path).ok()?.len().to_le_bytes();
    let digest = sha256(&[&len, &prefix]);
    Some(digest.iter().map(|b| format!("{:02x}", b)).collect())
}

fn sha256(chunks: &[&[u8]]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut msg: Vec<u8> = Vec::new();
    for chunk in chunks {
        msg.extend_from_slice(chunk);
    }
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        let empty = sha256(&[b""]);
        assert_eq!(
            empty
                .iter()
                .map(|b| format!("{:02x}", b))
                .collect::<String>(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let abc = sha256(&[b"abc"]);
        assert_eq!(
            abc.iter().map(|b| format!("{:02x}", b)).collect::<String>(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn name_tokens_are_parsed_not_invented() {
        assert_eq!(
            parse_parameter_size("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
            Some("1.5B".to_string())
        );
        assert_eq!(
            parse_parameter_size("deepseek-moe-16b-base-q4_k_m.gguf"),
            Some("16B".to_string())
        );
        assert_eq!(
            parse_quantization("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
            Some("Q4_K_M".to_string())
        );
        assert_eq!(
            parse_quantization("Qwen2.5-0.5B-Instruct-fp16.vrc"),
            Some("FP16".to_string())
        );
        assert_eq!(parse_quantization("model.vrc"), None);
        assert_eq!(parse_parameter_size("model.vrc"), None);
    }

    #[test]
    fn iso8601_is_correct_for_epoch() {
        assert_eq!(utc_iso8601(1_700_000_000), "2023-11-14T22:13:20Z");
    }
}
