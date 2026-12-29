// ============================================================================
// VERSORC-CLI: MODEL HUB PULLER & ONE-COMMAND RUNNER (`pull` / `run`)
// License: Apache-2.0
//
// Resolves curated aliases (`granite-3b`, `olmoe-7b`, `qwen3-30b`), Hugging Face
// Hub coordinates (`hf:<owner>/<repo>/<file.gguf>` or `hf:<owner>/<repo>:<file>`),
// or direct HTTPS URLs into `~/.local/share/versorc/models`, downloads with HTTP
// resume (`curl -fL -C -` / `wget -c`), auto-crystallizes `.gguf -> .vrc v6`
// using smart hardware-aware defaults, and launches `chat`, `tui`, or `serve`.
// ============================================================================

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::resolver::{ModelFormat, ModelResolver};

#[derive(Debug, Clone)]
pub struct CuratedModelSpec {
    pub alias: &'static str,
    pub repo_id: &'static str,
    pub filename: &'static str,
    pub vrc_stem: &'static str,
    pub description: &'static str,
}

pub const CURATED_MODELS: &[CuratedModelSpec] = &[
    CuratedModelSpec {
        alias: "granite-1b",
        repo_id: "VersorC/granite-3.1-1b-a400m-instruct-VRC",
        filename: "granite-3.1-1b-a400m-clifford4-dp4a.vrc",
        vrc_stem: "granite-3.1-1b-a400m-clifford4-dp4a",
        description: "IBM Granite-3.1-1B-A400M MoE (1.3B, 777 MB .vrc, 100% VRAM @ ~275 tok/s, Chat/TUI & lean Hermes)",
    },
    CuratedModelSpec {
        alias: "granite-3b",
        repo_id: "VersorC/granite-3.1-3b-a800m-instruct-VRC",
        filename: "granite-3.1-3b-clifford4-dp4a.vrc",
        vrc_stem: "granite-3.1-3b-clifford4-dp4a",
        description: "IBM Granite-3.1-3B-A800M MoE (3.3B, 1.8 GB .vrc, 100% VRAM @ ~185-208 tok/s, 64K Hermes-ready)",
    },
    CuratedModelSpec {
        alias: "olmoe-7b",
        repo_id: "VersorC/OLMoE-1B-7B-0924-Instruct-VRC",
        filename: "olmoe-1b-7b-clifford4-dp4a.vrc",
        vrc_stem: "olmoe-1b-7b-clifford4-dp4a",
        description: "AllenAI OLMoE-1B-7B MoE (6.9B, 3.6 GB .vrc, 100% VRAM @ ~170 tok/s, 4K Chat/TUI)",
    },
    CuratedModelSpec {
        alias: "qwen3-30b",
        repo_id: "VersorC/Qwen3-30B-A3B-VRC",
        filename: "qwen3-30b-a3b-mixed-c4-e8.vrc",
        vrc_stem: "qwen3-30b-a3b-mixed-c4-e8",
        description: "Qwen3-30B-A3B MoE (30.5B, 10.24 GiB .vrc, Dual-GPU Strata C4+E8 @ ~36-38 tok/s, 64K Hermes-ready)",
    },
];

/// Returns `true` if `spec` matches one of the curated VersorC model aliases.
pub fn is_curated_alias(spec: &str) -> bool {
    let trimmed = spec.trim();
    CURATED_MODELS
        .iter()
        .any(|m| trimmed.eq_ignore_ascii_case(m.alias))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRemoteSource {
    pub display_name: String,
    pub url: String,
    pub filename: String,
    pub vrc_stem: String,
    pub hf_repo_and_path: Option<(String, String)>,
}

pub fn print_curated_registry() {
    println!("\x1b[1mCurated VersorC MoE Model Aliases:\x1b[0m\n");
    println!("  {:<14} {:<52} PROFILE", "ALIAS", "HUGGING FACE SOURCE");
    println!("  {}", "─".repeat(108));
    for m in CURATED_MODELS {
        println!(
            "  \x1b[36m{:<14}\x1b[0m {:<52} {}",
            m.alias,
            format!("hf:{}/{}", m.repo_id, m.filename),
            m.description
        );
    }
    println!("\nPre-compiled .vrc v6 containers download directly from https://huggingface.co/VersorC (zero compile wait).");
    println!("Canonical 4-mode workflow (works with aliases, local paths, or hf:<owner>/<repo>/<file>):");
    println!("  versorc-moe run granite-3b               # Interactive terminal chat (default)");
    println!("  versorc-moe run granite-3b --tui         # Full-screen DOP-TUI + live Silicon Roofline HUD");
    println!("  versorc-moe run qwen3-30b  --hermes      # 1-command 64K Hermes session + auto VRAM cleanup");
    println!("  versorc-moe run qwen3-30b  --serve       # Headless OpenAI / Anthropic / Ollama HTTP server");
    println!("  versorc-moe pull hf:<owner>/<repo>/<file.gguf>");
}

fn sanitize_stem(filename: &str) -> String {
    let base = filename
        .trim_end_matches(".gguf")
        .trim_end_matches(".GGUF")
        .trim_end_matches(".vrc")
        .trim_end_matches(".VRC");
    let mut out = String::with_capacity(base.len());
    for ch in base.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        "model".to_string()
    } else {
        out
    }
}

/// Parses a curated alias, `hf:<owner>/<repo>/<file>` (or `hf:<owner>/<repo>:<file>`),
/// or direct `https://...` URL into a downloadable source descriptor.
pub fn parse_remote_spec(spec: &str) -> Result<ResolvedRemoteSource, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("Empty model specification".to_string());
    }

    // 1. Curated alias lookup (case-insensitive)
    for m in CURATED_MODELS {
        if trimmed.eq_ignore_ascii_case(m.alias) {
            let url = format!(
                "https://huggingface.co/{}/resolve/main/{}",
                m.repo_id, m.filename
            );
            return Ok(ResolvedRemoteSource {
                display_name: m.alias.to_string(),
                url,
                filename: m.filename.to_string(),
                vrc_stem: m.vrc_stem.to_string(),
                hf_repo_and_path: Some((m.repo_id.to_string(), m.filename.to_string())),
            });
        }
    }

    // 2. Hugging Face shorthand: `hf:owner/repo/filename.gguf` or `hf:owner/repo:filename.gguf`
    if let Some(rest) = trimmed
        .strip_prefix("hf:")
        .or_else(|| trimmed.strip_prefix("HF:"))
    {
        let (repo_id, file_path) = if let Some((repo, file)) = rest.split_once(':') {
            (repo.trim(), file.trim())
        } else {
            let parts: Vec<&str> = rest.splitn(3, '/').collect();
            if parts.len() < 3 {
                return Err(format!(
                    "Invalid Hugging Face spec '{}'. Expected 'hf:<owner>/<repo>/<filename.gguf>' or 'hf:<owner>/<repo>:<filename.gguf>'.",
                    spec
                ));
            }
            // Reconstruct `owner/repo` cleanly
            let split_idx = parts[0].len() + 1 + parts[1].len();
            (&rest[..split_idx], parts[2])
        };

        if repo_id.is_empty() || file_path.is_empty() || !repo_id.contains('/') {
            return Err(format!(
                "Invalid Hugging Face spec '{}'. Expected 'hf:<owner>/<repo>/<filename.gguf>'.",
                spec
            ));
        }
        let filename = file_path
            .rsplit('/')
            .next()
            .unwrap_or(file_path)
            .to_string();
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, file_path
        );
        return Ok(ResolvedRemoteSource {
            display_name: format!("hf:{}/{}", repo_id, file_path),
            url,
            vrc_stem: sanitize_stem(&filename),
            filename,
            hf_repo_and_path: Some((repo_id.to_string(), file_path.to_string())),
        });
    }

    // 3. Direct HTTP(S) URL
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let no_query = trimmed.split('?').next().unwrap_or(trimmed);
        let filename = no_query
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gguf")
            .to_string();
        return Ok(ResolvedRemoteSource {
            display_name: filename.clone(),
            url: trimmed.to_string(),
            vrc_stem: sanitize_stem(&filename),
            filename,
            hf_repo_and_path: None,
        });
    }

    Err(format!(
        "Unrecognized remote model spec '{}'. Use a curated alias (granite-3b, olmoe-7b, qwen3-30b), 'hf:<owner>/<repo>/<file.gguf>', or an https:// URL.",
        spec
    ))
}

fn sidecar_sha256_path(file_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.sha256", file_path.display()))
}

fn file_mtime_nanos(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn fetch_hf_lfs_metadata(repo_id: &str, file_path: &str) -> Result<Option<(u64, String)>, String> {
    let api_url = format!(
        "https://huggingface.co/api/models/{}/tree/main?recursive=true",
        repo_id
    );
    let hf_token = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|t| !t.trim().is_empty());
    let mut curl = Command::new("curl");
    curl.args(["-fsSL", "--max-time", "20"]);
    if let Some(ref tok) = hf_token {
        curl.args(["-H", &format!("Authorization: Bearer {}", tok.trim())]);
    }
    curl.arg(&api_url);
    let out = curl
        .output()
        .map_err(|e| format!("Failed to query HuggingFace LFS metadata via curl: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "HuggingFace LFS metadata query failed for '{}' (HTTP/curl status {})",
            repo_id,
            out.status.code().unwrap_or(1)
        ));
    }
    let entries: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("Failed to parse HuggingFace tree JSON: {}", e))?;
    let Some(arr) = entries.as_array() else {
        return Ok(None);
    };
    for item in arr {
        if item.get("path").and_then(|p| p.as_str()) == Some(file_path) {
            if let Some(lfs) = item.get("lfs") {
                if let (Some(sz), Some(oid)) = (
                    lfs.get("size").and_then(|s| s.as_u64()),
                    lfs.get("oid").and_then(|o| o.as_str()),
                ) {
                    if oid.len() == 64 && oid.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Ok(Some((sz, oid.to_ascii_lowercase())));
                    }
                }
            }
            return Ok(None);
        }
    }
    Ok(None)
}

fn compute_file_sha256(path: &Path) -> Result<String, String> {
    if let Ok(out) = Command::new("sha256sum").arg(path).output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(hex) = text.split_whitespace().next() {
                if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Ok(hex.to_ascii_lowercase());
                }
            }
        }
    }
    if let Ok(out) = Command::new("shasum").args(["-a", "256"]).arg(path).output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(hex) = text.split_whitespace().next() {
                if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Ok(hex.to_ascii_lowercase());
                }
            }
        }
    }
    Err(format!(
        "Unable to compute SHA-256 for '{}' (neither sha256sum nor shasum succeeded)",
        path.display()
    ))
}

fn write_sha256_sidecar(file_path: &Path, expected_oid: &str, size: u64) -> Result<(), String> {
    let mtime_ns = file_mtime_nanos(file_path);
    let sidecar = sidecar_sha256_path(file_path);
    let tmp = PathBuf::from(format!("{}.tmp", sidecar.display()));
    let content = format!("{}  {}  {}\n", expected_oid.to_ascii_lowercase(), size, mtime_ns);
    fs::write(&tmp, content)
        .map_err(|e| format!("Failed to write SHA-256 sidecar {}: {}", tmp.display(), e))?;
    fs::rename(&tmp, &sidecar)
        .map_err(|e| format!("Failed to finalize SHA-256 sidecar {}: {}", sidecar.display(), e))
}

fn sidecar_matches_file(file_path: &Path, expected_oid: &str, expected_size: u64) -> bool {
    let sidecar = sidecar_sha256_path(file_path);
    let Ok(raw) = fs::read_to_string(&sidecar) else {
        return false;
    };
    let mut parts = raw.split_whitespace();
    let (Some(oid), Some(sz_s), Some(mt_s)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let actual_size = fs::metadata(file_path).map(|m| m.len()).unwrap_or(0);
    let actual_mtime = file_mtime_nanos(file_path);
    oid.eq_ignore_ascii_case(expected_oid)
        && sz_s.parse::<u64>().ok() == Some(expected_size)
        && actual_size == expected_size
        && mt_s.parse::<u128>().ok() == Some(actual_mtime)
}

fn verify_file_integrity(
    file_path: &Path,
    expected_lfs: Option<(u64, &str)>,
    force_rehash: bool,
) -> Result<(), String> {
    if let Some((expected_size, expected_oid)) = expected_lfs {
        let actual_size = fs::metadata(file_path)
            .map_err(|e| format!("Failed to stat {}: {}", file_path.display(), e))?
            .len();
        if actual_size != expected_size {
            return Err(format!(
                "Size mismatch for '{}': expected {} bytes, got {} bytes",
                file_path.display(),
                expected_size,
                actual_size
            ));
        }
        if !force_rehash && sidecar_matches_file(file_path, expected_oid, expected_size) {
            return Ok(());
        }
        println!("\x1b[36m[HUB] Verifying SHA-256 ({})...\x1b[0m", expected_oid);
        let actual_oid = compute_file_sha256(file_path)?;
        if actual_oid != expected_oid.to_ascii_lowercase() {
            return Err(format!(
                "SHA-256 mismatch for '{}': expected {}, got {}",
                file_path.display(),
                expected_oid,
                actual_oid
            ));
        }
        write_sha256_sidecar(file_path, expected_oid, expected_size)?;
    }

    if file_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vrc"))
        || file_path.to_string_lossy().ends_with(".vrc.part")
    {
        // Validate VRC6 header bounds strictly before trusting any container.
        crate::core::vrc::VrcAutonomousModel::open(file_path)
            .map_err(|e| format!("VRC6 structural verification failed for '{}': {}", file_path.display(), e))?;
    }
    Ok(())
}

fn download_with_resume(
    url: &str,
    dest_path: &Path,
    expected_lfs: Option<(u64, &str)>,
) -> Result<(), String> {
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create model directory {}: {}", parent.display(), e))?;
    }

    let part_path = PathBuf::from(format!("{}.part", dest_path.display()));
    let hf_token = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|t| !t.trim().is_empty());

    println!("\x1b[36m[HUB] Downloading {}\x1b[0m", url);
    println!("\x1b[90m      -> {}\x1b[0m", dest_path.display());

    // Prefer `curl` (resumable, progress bar, follows redirects, fails cleanly on 404/401).
    let mut curl = Command::new("curl");
    curl.args(["-fL", "-C", "-", "--progress-bar"]);
    if let Some(ref tok) = hf_token {
        curl.args(["-H", &format!("Authorization: Bearer {}", tok.trim())]);
    }
    curl.arg("-o").arg(&part_path).arg(url);

    let status_res = curl.status();
    let downloaded = match status_res {
        Ok(st) if st.success() => true,
        Ok(st) => {
            return Err(format!(
                "Download failed (curl exited with status {}). Check URL/network or set HF_TOKEN for gated repos.",
                st.code().unwrap_or(1)
            ));
        }
        Err(_) => {
            // Fallback to `wget` if `curl` is not installed.
            let mut wget = Command::new("wget");
            wget.args(["-c", "--show-progress"]);
            if let Some(ref tok) = hf_token {
                wget.arg(format!("--header=Authorization: Bearer {}", tok.trim()));
            }
            wget.arg("-O").arg(&part_path).arg(url);
            match wget.status() {
                Ok(st) if st.success() => true,
                Ok(st) => {
                    return Err(format!(
                        "Download failed (wget exited with status {}).",
                        st.code().unwrap_or(1)
                    ));
                }
                Err(e) => {
                    return Err(format!(
                        "Neither 'curl' nor 'wget' is available to download remote models ({}).",
                        e
                    ));
                }
            }
        }
    };

    if downloaded {
        verify_file_integrity(&part_path, expected_lfs, true).inspect_err(|_| {
            // Keep corrupted partial file out of the final store path.
            eprintln!(
                "\x1b[31m[HUB] Integrity check failed on '{}'; refusing to finalize.\x1b[0m",
                part_path.display()
            );
        })?;
        fs::rename(&part_path, dest_path).map_err(|e| {
            format!(
                "Failed to finalize downloaded model {}: {}",
                dest_path.display(),
                e
            )
        })?;
        if let Some((expected_size, expected_oid)) = expected_lfs {
            // Refresh sidecar mtime/metadata at final path.
            let _ = fs::remove_file(sidecar_sha256_path(&part_path));
            let _ = write_sha256_sidecar(dest_path, expected_oid, expected_size);
        }
    }
    Ok(())
}

fn find_local_model(query: &str) -> Option<(PathBuf, ModelFormat)> {
    let q_lower = query.trim().to_ascii_lowercase().replace(':', "-");
    if q_lower.is_empty() || q_lower.starts_with("hf:") || q_lower.starts_with("http") {
        return None;
    }
    let tokens: Vec<&str> = q_lower
        .split(['-', '_', '.'])
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return None;
    }
    let all = ModelResolver::scan_all_models();
    // Prefer .vrc where ALL query tokens match the filename.
    for fmt in [ModelFormat::Vrc, ModelFormat::Gguf] {
        if let Some(m) = all.iter().find(|m| {
            if m.format != fmt {
                return false;
            }
            let lower = m.name.to_ascii_lowercase();
            lower == q_lower
                || lower.trim_end_matches(".vrc") == q_lower
                || tokens.iter().all(|t| lower.contains(t))
        }) {
            return Some((m.path.clone(), m.format.clone()));
        }
    }
    None
}

/// Ensures `spec` is downloaded into the user model store and compiled into a standalone `.vrc v6`
/// container (unless `no_compile` is set). Returns the local path to the resulting `.vrc` (or `.gguf`).
pub fn pull_and_prepare(
    spec: &str,
    dest_dir_override: Option<&Path>,
    no_compile: bool,
    prune_gguf: bool,
    force: bool,
    extra_compile_args: &[String],
) -> Result<PathBuf, String> {
    pull_and_prepare_with_verify(
        spec,
        dest_dir_override,
        no_compile,
        prune_gguf,
        force,
        false,
        extra_compile_args,
    )
}

pub fn pull_and_prepare_with_verify(
    spec: &str,
    dest_dir_override: Option<&Path>,
    no_compile: bool,
    prune_gguf: bool,
    force: bool,
    verify: bool,
    extra_compile_args: &[String],
) -> Result<PathBuf, String> {
    let remote = parse_remote_spec(spec)?;
    let store_dir = dest_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(ModelResolver::user_models_dir);
    fs::create_dir_all(&store_dir)
        .map_err(|e| format!("Failed to create store directory {}: {}", store_dir.display(), e))?;

    let is_direct_vrc = remote.filename.to_ascii_lowercase().ends_with(".vrc");
    let target_vrc = store_dir.join(format!("{}.vrc", remote.vrc_stem));

    // Reuse an existing local `.vrc` unless `--force`, `--verify`, or `--no-compile` is specified.
    if !force && !verify && !no_compile {
        if target_vrc.is_file() {
            println!(
                "\x1b[32m[HUB] Model already ready: {}\x1b[0m",
                target_vrc.display()
            );
            return Ok(target_vrc);
        }
        // Also check already-discovered local/workspace stores for curated aliases.
        if let Some((path, ModelFormat::Vrc)) = find_local_model(&remote.vrc_stem) {
            println!(
                "\x1b[32m[HUB] Using existing local container: {}\x1b[0m",
                path.display()
            );
            return Ok(path);
        }
    }

    let expected_lfs = if let Some((ref repo_id, ref file_path)) = remote.hf_repo_and_path {
        match fetch_hf_lfs_metadata(repo_id, file_path) {
            Ok(meta) => meta,
            Err(e) => {
                eprintln!("\x1b[33m[HUB WARN] {} — proceeding with local container check only.\x1b[0m", e);
                None
            }
        }
    } else {
        None
    };

    let raw_dest = store_dir.join(&remote.filename);
    if !force && verify && !raw_dest.is_file() {
        if target_vrc.is_file() {
            verify_file_integrity(
                &target_vrc,
                if is_direct_vrc {
                    expected_lfs.as_ref().map(|(s, o)| (*s, o.as_str()))
                } else {
                    None
                },
                true,
            )?;
            println!(
                "\x1b[32m[HUB] Verified local container: {}\x1b[0m",
                target_vrc.display()
            );
            return Ok(target_vrc);
        }
        if let Some((path, ModelFormat::Vrc)) = find_local_model(&remote.vrc_stem) {
            verify_file_integrity(
                &path,
                if is_direct_vrc {
                    expected_lfs.as_ref().map(|(s, o)| (*s, o.as_str()))
                } else {
                    None
                },
                true,
            )?;
            println!(
                "\x1b[32m[HUB] Verified existing local container: {}\x1b[0m",
                path.display()
            );
            return Ok(path);
        }
    }

    if force || !raw_dest.is_file() {
        download_with_resume(
            &remote.url,
            &raw_dest,
            expected_lfs.as_ref().map(|(s, o)| (*s, o.as_str())),
        )?;
    } else {
        println!(
            "\x1b[32m[HUB] Using cached download: {}\x1b[0m",
            raw_dest.display()
        );
        if verify || expected_lfs.is_some() {
            verify_file_integrity(
                &raw_dest,
                expected_lfs.as_ref().map(|(s, o)| (*s, o.as_str())),
                verify,
            )?;
        }
        if verify {
            println!(
                "\x1b[32m[HUB] Integrity verification passed: {}\x1b[0m",
                raw_dest.display()
            );
        }
    }

    if is_direct_vrc || no_compile {
        return Ok(raw_dest);
    }

    // Auto-crystallize GGUF -> autonomous `.vrc v6` with hardware-aware smart defaults.
    println!(
        "\x1b[36m[HUB] Crystallizing {} -> {}\x1b[0m",
        raw_dest.display(),
        target_vrc.display()
    );
    let mut compile_args = vec![
        "-i".to_string(),
        raw_dest.to_string_lossy().to_string(),
        "-o".to_string(),
        target_vrc.to_string_lossy().to_string(),
    ];
    compile_args.extend_from_slice(extra_compile_args);
    crate::handle_compile(&compile_args)?;

    if prune_gguf && raw_dest.is_file() && target_vrc.is_file() {
        let _ = fs::remove_file(&raw_dest);
        println!(
            "\x1b[90m[HUB] Pruned source GGUF after crystallization: {}\x1b[0m",
            raw_dest.display()
        );
    }

    Ok(target_vrc)
}

pub fn handle_pull(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "--list" || a == "-l") {
        print_curated_registry();
        return Ok(());
    }

    let mut spec: Option<&str> = None;
    let mut dest_dir: Option<PathBuf> = None;
    let mut no_compile = false;
    let mut prune_gguf = false;
    let mut force = false;
    let mut verify = false;
    let mut extra_compile_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" | "-d" => {
                if let Some(v) = args.get(i + 1) {
                    dest_dir = Some(PathBuf::from(v));
                    i += 2;
                } else {
                    return Err("Missing directory path after --dir".to_string());
                }
            }
            "--no-compile" => {
                no_compile = true;
                i += 1;
            }
            "--prune-gguf" => {
                prune_gguf = true;
                i += 1;
            }
            "--force" => {
                force = true;
                i += 1;
            }
            "--verify" => {
                verify = true;
                i += 1;
            }
            "--codec" | "--cold-codec" | "--cold-from-layer" | "--versor-seed" | "--vram-budget" => {
                extra_compile_args.push(args[i].clone());
                if let Some(v) = args.get(i + 1) {
                    extra_compile_args.push(v.clone());
                    i += 2;
                } else {
                    return Err(format!("Missing value after {}", args[i]));
                }
            }
            other if !other.starts_with('-') && spec.is_none() => {
                spec = Some(other);
                i += 1;
            }
            other => {
                extra_compile_args.push(other.to_string());
                i += 1;
            }
        }
    }

    let target = spec.ok_or_else(|| {
        "Usage: versorc-moe pull <alias|hf:owner/repo/file.gguf|https://...> [--verify] [--force] [--no-compile] [--prune-gguf] [--dir <path>]\nRun 'versorc-moe pull --list' to see curated aliases.".to_string()
    })?;

    let final_path = pull_and_prepare_with_verify(
        target,
        dest_dir.as_deref(),
        no_compile,
        prune_gguf,
        force,
        verify,
        &extra_compile_args,
    )?;
    println!(
        "\n\x1b[1;32mReady!\x1b[0m Run it with:\n  versorc-moe chat {}\n  versorc-moe tui {}\n  versorc-moe serve {}",
        final_path.display(),
        final_path.display(),
        final_path.display()
    );
    Ok(())
}

/// Resolves a curated alias (`granite-1b`, `granite-3b`, `olmoe-7b`, `qwen3-30b`),
/// local `.vrc`/`.gguf` path, or remote `hf:<owner>/<repo>/<file>` / HTTPS URL into a ready
/// `.vrc` container path, pulling from Hugging Face Hub and auto-compiling GGUF if needed.
pub fn resolve_or_pull_model(spec: &str, prune_gguf: bool) -> Result<PathBuf, String> {
    if Path::new(spec).is_file() {
        let p = PathBuf::from(spec);
        if spec.to_ascii_lowercase().ends_with(".gguf") {
            let out_vrc = p.with_extension("vrc");
            if !out_vrc.is_file() {
                println!(
                    "\x1b[36m[RUN] Auto-crystallizing local GGUF {} -> {}\x1b[0m",
                    p.display(),
                    out_vrc.display()
                );
                crate::handle_compile(&[
                    "-i".to_string(),
                    p.to_string_lossy().to_string(),
                    "-o".to_string(),
                    out_vrc.to_string_lossy().to_string(),
                ])?;
            }
            return Ok(out_vrc);
        }
        return Ok(p);
    }

    if let Some((found_path, found_fmt)) = find_local_model(spec) {
        if found_fmt == ModelFormat::Gguf {
            let out_vrc = found_path.with_extension("vrc");
            if !out_vrc.is_file() {
                println!(
                    "\x1b[36m[RUN] Auto-crystallizing local GGUF {} -> {}\x1b[0m",
                    found_path.display(),
                    out_vrc.display()
                );
                crate::handle_compile(&[
                    "-i".to_string(),
                    found_path.to_string_lossy().to_string(),
                    "-o".to_string(),
                    out_vrc.to_string_lossy().to_string(),
                ])?;
            }
            return Ok(out_vrc);
        }
        return Ok(found_path);
    }

    pull_and_prepare(spec, None, false, prune_gguf, false, &[])
}

/// One-command entry point: resolves a local model, auto-compiles a local `.gguf`, or pulls &
/// compiles a remote alias / `hf:` model, then immediately launches `chat` (default), `tui`,
/// managed `hermes` (64K server + auto-launch + auto VRAM cleanup), or headless `serve`.
pub fn handle_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        print_curated_registry();
        return Err(
            "\nUsage: versorc-moe run <model|alias|hf:owner/repo/file> [--chat | --tui | --hermes | --serve] [options]"
                .to_string(),
        );
    }

    let mut target_spec: Option<String> = None;
    let mut mode = "chat";
    let mut launch_hermes = false;
    let mut server_only = false;
    let mut force_compat = false;
    let mut prune_gguf = false;
    let mut forwarded: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tui" => {
                mode = "tui";
                i += 1;
            }
            "--serve" => {
                mode = "serve";
                i += 1;
            }
            "--hermes" | "--agent" => {
                mode = "serve";
                launch_hermes = true;
                forwarded.push("--hermes".to_string());
                i += 1;
            }
            "--launch" => {
                launch_hermes = true;
                i += 1;
            }
            "--server-only" | "--no-launch" => {
                server_only = true;
                i += 1;
            }
            "--force" => {
                force_compat = true;
                forwarded.push("--force".to_string());
                i += 1;
            }
            "--chat" => {
                mode = "chat";
                i += 1;
            }
            "--prune-gguf" => {
                prune_gguf = true;
                i += 1;
            }
            "-m" | "--model" => {
                if let Some(v) = args.get(i + 1) {
                    target_spec = Some(v.clone());
                    i += 2;
                } else {
                    return Err("Missing model specification after -m/--model".to_string());
                }
            }
            other if !other.starts_with('-') && target_spec.is_none() => {
                target_spec = Some(other.to_string());
                i += 1;
            }
            other => {
                forwarded.push(other.to_string());
                i += 1;
            }
        }
    }

    let spec = target_spec.ok_or_else(|| {
        "Usage: versorc-moe run <model|alias|hf:owner/repo/file> [--chat | --tui | --hermes | --serve] [options]"
            .to_string()
    })?;

    let resolved_vrc = resolve_or_pull_model(&spec, prune_gguf)?;

    // Fast-fail 4K-native RoPE models (`rope_theta <= 10,000`, e.g. OLMoE-1B-7B) before spawning
    // a background 64K Hermes server so the user gets an immediate actionable error.
    let is_hermes = forwarded.iter().any(|a| a == "--hermes");
    if mode == "serve" && is_hermes && !force_compat {
        if let Some(rope_theta) = crate::serve::probe_vrc_rope_freq_base(&resolved_vrc) {
            if rope_theta > 0.0 && rope_theta <= 10_000.5 {
                let stem = resolved_vrc
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&spec);
                return Err(format!(
                    "Model '{}' has native RoPE theta={:.0} (4,096-token training window) and cannot coherently run 64K Hermes agentic sessions (exceeding 4,096 tokens causes RoPE attention collapse).\n\
                     Recommended 64K Hermes models: `versorc-moe run granite-3b --hermes` or `versorc-moe run qwen3-30b --hermes`.\n\
                     Use '{}' with `--chat` or `--tui`, or pass `--force` to override.",
                    stem, rope_theta, spec
                ));
            }
        }
    }

    if launch_hermes {
        let lower_stem = resolved_vrc
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower_stem.contains("granite-3.1-1b") || spec.trim().eq_ignore_ascii_case("granite-1b") {
            eprintln!(
                "\x1b[33m[WARNING] 'granite-1b' (400M active) supports 64K context (128K RoPE) but typically refuses or ignores tool calls under Hermes' default 17.8 KB system prompt + 19 tools + 55 skills.\n\
                 [WARNING] For full 19-tool Hermes sessions use 'granite-3b' or 'qwen3-30b', or trim Hermes via 'hermes tools' / 'hermes skills config'.\x1b[0m"
            );
        }
    }

    let mut launch_args = vec!["-m".to_string(), resolved_vrc.to_string_lossy().to_string()];
    launch_args.extend(forwarded);

    match mode {
        "tui" => {
            crate::dop_tui::handle_tui(&launch_args);
            Ok(())
        }
        "serve" if launch_hermes && !server_only => launch_managed_hermes_session(&launch_args),
        "serve" => crate::serve::handle_serve(&launch_args),
        _ => crate::chat::handle_chat(&launch_args),
    }
}

/// RAII process guard ensuring the managed background inference server is always terminated
/// and GPU VRAM is released when the interactive Hermes session exits.
struct ManagedServerGuard {
    child: Option<std::process::Child>,
}

impl Drop for ManagedServerGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(unix)]
            {
                let pid = child.id();
                let _ = Command::new("kill")
                    .args(["-TERM", &pid.to_string()])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while std::time::Instant::now() < deadline {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn server_health_ready(port: u16) -> bool {
    use std::io::{Read, Write};
    let addr = format!("127.0.0.1:{}", port);
    let Ok(mut s) = std::net::TcpStream::connect_timeout(
        &addr.parse().expect("valid loopback addr"),
        std::time::Duration::from_millis(500),
    ) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    matches!(s.read(&mut buf), Ok(n) if n > 0 && String::from_utf8_lossy(&buf[..n]).contains("200 OK"))
}

fn launch_managed_hermes_session(serve_args: &[String]) -> Result<(), String> {
    if !crate::harness::hermes_cli_available() {
        return Err(
            "Hermes CLI ('hermes') was not found on PATH. Install Hermes Agent first, or omit `--launch` to run the standalone 64K server."
                .to_string(),
        );
    }

    let port: u16 = serve_args
        .iter()
        .position(|a| a == "--port" || a == "-p")
        .and_then(|idx| serve_args.get(idx + 1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(11434);

    let log_dir = ModelResolver::user_models_dir()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("logs");
    let _ = fs::create_dir_all(&log_dir);
    let log_path = log_dir.join(format!("versorc-serve-{}.log", port));
    let log_file = fs::File::create(&log_path)
        .map_err(|e| format!("Failed to create server log {}: {}", log_path.display(), e))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("Failed to clone server log handle: {}", e))?;

    let exe = std::env::current_exe()
        .map_err(|e| format!("Failed to locate current versorc-moe binary: {}", e))?;

    println!(
        "\x1b[36m[VERSORC] Starting managed 64K TurboQuant64 server on http://127.0.0.1:{}...\x1b[0m",
        port
    );
    println!("  Server log: {}", log_path.display());

    let mut cmd = Command::new(exe);
    cmd.arg("serve")
        .args(serve_args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_err));

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn managed VersorC server: {}", e))?;
    let mut guard = ManagedServerGuard { child: Some(child) };

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    let mut ready = false;
    while std::time::Instant::now() < deadline {
        if let Some(ref mut ch) = guard.child {
            if let Ok(Some(status)) = ch.try_wait() {
                return Err(format!(
                    "Managed VersorC server exited prematurely ({}). Check {}",
                    status,
                    log_path.display()
                ));
            }
        }
        if server_health_ready(port) {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(350));
    }
    if !ready {
        return Err(format!(
            "Timed out waiting for VersorC server on port {}. Check {}",
            port,
            log_path.display()
        ));
    }

    let model_id = crate::harness::detect_live_model(port)
        .unwrap_or_else(|| "granite-3.1-3b-clifford4-dp4a".to_string());
    crate::harness::configure_hermes(port, &model_id)?;

    println!(
        "\x1b[32m[VERSORC] Ready ({} @ 65,536 ctx). Launching Hermes Agent (GPU VRAM will release automatically on exit)...\x1b[0m\n",
        model_id
    );

    let status = Command::new("hermes")
        .stdin(std::process::Stdio::inherit())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to launch `hermes`: {}", e))?;

    drop(guard);
    println!("\n\x1b[36m[VERSORC] Server stopped cleanly; GPU VRAM released.\x1b[0m");
    if !status.success() {
        return Err(format!("Hermes exited with status {}", status));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_curated_aliases() {
        let g1 = parse_remote_spec("granite-1b").expect("granite-1b alias");
        assert!(g1.url.starts_with(
            "https://huggingface.co/VersorC/granite-3.1-1b-a400m-instruct-VRC/resolve/main/"
        ));
        assert!(g1.filename.ends_with(".vrc"));

        let g = parse_remote_spec("granite-3b").expect("granite-3b alias");
        assert!(g.url.starts_with(
            "https://huggingface.co/VersorC/granite-3.1-3b-a800m-instruct-VRC/resolve/main/"
        ));
        assert_eq!(g.vrc_stem, "granite-3.1-3b-clifford4-dp4a");

        let q = parse_remote_spec("QWEN3-30B").expect("case-insensitive alias");
        assert!(q.url.contains("VersorC/Qwen3-30B-A3B-VRC"));
        assert!(q.filename.ends_with(".vrc"));
        assert_eq!(q.vrc_stem, "qwen3-30b-a3b-mixed-c4-e8");
    }

    #[test]
    fn resolves_hf_shorthand_slash_and_colon() {
        let a = parse_remote_spec("hf:org/repo/sub/model-Q4_K_M.gguf").expect("slash form");
        assert_eq!(
            a.url,
            "https://huggingface.co/org/repo/resolve/main/sub/model-Q4_K_M.gguf"
        );
        assert_eq!(a.filename, "model-Q4_K_M.gguf");
        assert_eq!(a.vrc_stem, "model-q4_k_m");

        let b = parse_remote_spec("hf:org/repo:model.gguf").expect("colon form");
        assert_eq!(b.url, "https://huggingface.co/org/repo/resolve/main/model.gguf");
        assert_eq!(b.filename, "model.gguf");
    }

    #[test]
    fn rejects_invalid_specs() {
        assert!(parse_remote_spec("hf:missing-file-only").is_err());
        assert!(parse_remote_spec("nonexistent-local-alias").is_err());
    }
}
