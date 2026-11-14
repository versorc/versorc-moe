// ============================================================================
// VERSORC-CLI: ALGORITHMIC MODEL RESOLVER & STORE DISCOVERY
// License: Apache-2.0
//
// Eliminates hardcoded absolute/local paths. Discovers and resolves models by
// tag or partial name across:
// 1. Local workspace models directory (./models)
// 2. XDG User Store (~/.local/share/versorc/models)
// 3. Environment override (VERSORC_MODELS_PATH)
// 4. Ollama Store (~/.ollama/models and /usr/share/ollama)
// 5. Hugging Face Hub cache (~/.cache/huggingface/hub)
// ============================================================================

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelFormat {
    Vrc,
    Gguf,
    Unknown(String),
}

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub format: ModelFormat,
    pub size_bytes: u64,
    pub store_source: String,
}

pub struct ModelResolver;

fn get_model_base_prefix(name: &str) -> &str {
    let s = name.trim_end_matches(".vrc").trim_end_matches(".gguf");
    if let Some(idx) = s.rfind('-') {
        let suffix = &s[idx + 1..];
        if suffix.eq_ignore_ascii_case("fp16")
            || suffix.eq_ignore_ascii_case("full")
            || suffix.starts_with('Q')
            || suffix.starts_with('q')
            || suffix.starts_with("IQ")
        {
            return &s[..idx];
        }
    }
    s
}

impl ModelResolver {
    /// Returns the canonical XDG user storage directory for VersorC models (~/.local/share/versorc/models).
    pub fn user_models_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("VERSORC_MODELS_PATH") {
            let p = PathBuf::from(dir.trim());
            if !p.as_os_str().is_empty() {
                return p;
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join(".local/share/versorc/models")
        } else {
            PathBuf::from("./models")
        }
    }

    /// Returns all search directories prioritized by locality and specificity.
    pub fn search_directories() -> Vec<(PathBuf, &'static str)> {
        let mut dirs = Vec::new();

        // 1. Local workspace models directory (relative to $PWD)
        dirs.push((PathBuf::from("./models"), "Local Project (./models)"));
        dirs.push((PathBuf::from("../models"), "Parent Project (../models)"));
        dirs.push((PathBuf::from("../../models"), "Root Project (../../models)"));

        // 2. Binary executable relative directories (works even when invoked from ~ or anywhere on the filesystem)
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                dirs.push((exe_dir.join("models"), "Binary Dir (models)"));
                dirs.push((exe_dir.join("../models"), "Binary Parent (../models)"));
                dirs.push((
                    exe_dir.join("../../models"),
                    "Workspace Root (../../models)",
                ));
                dirs.push((
                    exe_dir.join("../../../models"),
                    "Workspace Parent (../../../models)",
                ));
            }
        }

        // 3. Compile-time Cargo manifest workspace directories
        let compile_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        dirs.push((
            compile_manifest.join("../../models"),
            "Workspace Models (CARGO_MANIFEST_DIR/../../models)",
        ));
        dirs.push((compile_manifest.join("../models"), "Crate Parent Models"));
        dirs.push((compile_manifest.join("models"), "Crate Models"));

        // If runtime CARGO_MANIFEST_DIR is also set, check it
        if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
            let p = PathBuf::from(manifest_dir);
            dirs.push((p.join("models"), "Cargo Manifest models"));
            dirs.push((p.join("../../models"), "Cargo Workspace models"));
            dirs.push((p.join("../models"), "Cargo Parent models"));
        }

        // 4. Current working directory
        dirs.push((PathBuf::from("."), "Current Working Dir"));

        // 5. User store (~/.local/share/versorc/models)
        dirs.push((Self::user_models_dir(), "VersorC User Store"));

        // 6. Ollama stores
        if let Ok(home) = std::env::var("HOME") {
            let home_p = PathBuf::from(&home);
            dirs.push((home_p.join(".ollama/models/blobs"), "Ollama Store (User)"));
            dirs.push((home_p.join(".cache/huggingface/hub"), "Hugging Face Cache"));
        }
        dirs.push((
            PathBuf::from("/usr/share/ollama/.ollama/models/blobs"),
            "Ollama Store (System)",
        ));

        dirs
    }

    /// Discovers all available .vrc and .gguf models across all known stores.
    pub fn scan_all_models() -> Vec<DiscoveredModel> {
        let mut results = Vec::new();
        let mut seen_canonical = std::collections::HashSet::new();

        for (dir, source_label) in Self::search_directories() {
            if !dir.exists() {
                continue;
            }
            Self::scan_dir_recursive(&dir, source_label, &mut results, &mut seen_canonical, 0, 3);
        }

        results.sort_by(|a, b| {
            // Sort .vrc first, then by size descending
            match (&a.format, &b.format) {
                (ModelFormat::Vrc, ModelFormat::Gguf) => std::cmp::Ordering::Less,
                (ModelFormat::Gguf, ModelFormat::Vrc) => std::cmp::Ordering::Greater,
                _ => b.size_bytes.cmp(&a.size_bytes),
            }
        });

        results
    }

    fn scan_dir_recursive(
        dir: &Path,
        source_label: &str,
        out: &mut Vec<DiscoveredModel>,
        visited: &mut std::collections::HashSet<PathBuf>,
        depth: usize,
        max_depth: usize,
    ) {
        if depth > max_depth {
            return;
        }

        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if let Ok(canon) = path.canonicalize() {
                if !visited.insert(canon) {
                    continue; // Skip loops or duplicate symlinks
                }
            }

            if path.is_dir() {
                Self::scan_dir_recursive(&path, source_label, out, visited, depth + 1, max_depth);
            } else if path.is_file() {
                let filename = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let meta = path.metadata().ok();
                let size_bytes = meta.map(|m| m.len()).unwrap_or(0);

                if filename.ends_with(".vrc") {
                    out.push(DiscoveredModel {
                        name: filename.to_string(),
                        path,
                        format: ModelFormat::Vrc,
                        size_bytes,
                        store_source: source_label.to_string(),
                    });
                } else if filename.ends_with(".gguf") {
                    out.push(DiscoveredModel {
                        name: filename.to_string(),
                        path,
                        format: ModelFormat::Gguf,
                        size_bytes,
                        store_source: source_label.to_string(),
                    });
                }
            }
        }
    }

    /// Resolves a model query (tag, partial name, or file path) into a concrete .vrc model path.
    /// If companion GGUF is found, also returns the GGUF path.
    pub fn resolve_vrc_and_gguf(
        model_query: Option<&str>,
    ) -> Result<(PathBuf, Option<PathBuf>), String> {
        let all_models = Self::scan_all_models();

        // 1. Direct file path check
        if let Some(query) = model_query {
            let direct_path = PathBuf::from(query);
            if direct_path.exists() && direct_path.is_file() {
                if query.ends_with(".vrc") {
                    // Try to find matching GGUF companion in same directory or stores
                    let same_dir_gguf = direct_path.with_extension("gguf");
                    let companion = if same_dir_gguf.exists() {
                        Some(same_dir_gguf)
                    } else {
                        let stem = direct_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("");
                        let base_prefix = get_model_base_prefix(stem);
                        all_models
                            .iter()
                            .find(|m| {
                                m.format == ModelFormat::Gguf
                                    && (m.name.contains(stem)
                                        || stem.contains(&m.name[..m.name.len().saturating_sub(5)])
                                        || get_model_base_prefix(&m.name) == base_prefix)
                            })
                            .map(|m| m.path.clone())
                    };
                    return Ok((direct_path, companion));
                } else if query.ends_with(".gguf") {
                    // User supplied GGUF directly; check if .vrc twin exists in same dir or stores
                    let stem = direct_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    let same_dir_vrc = direct_path.with_extension("vrc");
                    let vrc_twin = if same_dir_vrc.exists() {
                        Some(same_dir_vrc)
                    } else {
                        let base_prefix = get_model_base_prefix(stem);
                        all_models
                            .iter()
                            .find(|m| {
                                m.format == ModelFormat::Vrc
                                    && (m.name.contains(stem)
                                        || stem.contains(&m.name[..m.name.len().saturating_sub(4)])
                                        || get_model_base_prefix(&m.name) == base_prefix)
                            })
                            .map(|m| m.path.clone())
                    };

                    if let Some(vrc) = vrc_twin {
                        return Ok((vrc, Some(direct_path)));
                    } else {
                        return Err(format!(
                            "GGUF model provided ('{}'), but no crystallized .vrc twin found.\n\
                            Please compile it first with:\n  versorc-moe compile -i {} -o ./models/{}.vrc",
                            query, query, stem
                        ));
                    }
                }
            }
        }

        // 2. Semantic query matching against discovered models
        let vrc_models: Vec<&DiscoveredModel> = all_models
            .iter()
            .filter(|m| m.format == ModelFormat::Vrc)
            .collect();
        let gguf_models: Vec<&DiscoveredModel> = all_models
            .iter()
            .filter(|m| m.format == ModelFormat::Gguf)
            .collect();

        if let Some(query) = model_query {
            let q_lower = query.to_lowercase().replace(':', "-");
            let tokens: Vec<&str> = q_lower
                .split(['-', '_', '.'])
                .filter(|s| !s.is_empty())
                .collect();

            // Best match among .vrc models
            let mut best_vrc: Option<(&DiscoveredModel, usize)> = None;
            for m in &vrc_models {
                let name_lower = m.name.to_lowercase();
                let matches = tokens.iter().filter(|&&t| name_lower.contains(t)).count();
                if matches > 0 && (best_vrc.is_none() || matches > best_vrc.unwrap().1) {
                    best_vrc = Some((m, matches));
                }
            }

            if let Some((matched_vrc, _)) = best_vrc {
                let stem = matched_vrc.name.trim_end_matches(".vrc");
                let companion = gguf_models
                    .iter()
                    .find(|gm| {
                        let g_lower = gm.name.to_lowercase();
                        tokens.iter().all(|&t| g_lower.contains(t))
                            || g_lower.contains(stem)
                            || get_model_base_prefix(&gm.name)
                                == get_model_base_prefix(&matched_vrc.name)
                    })
                    .map(|gm| gm.path.clone());

                return Ok((matched_vrc.path.clone(), companion));
            }

            // If no .vrc matched, check if a .gguf matched
            let mut best_gguf: Option<(&DiscoveredModel, usize)> = None;
            for m in &gguf_models {
                let name_lower = m.name.to_lowercase();
                let matches = tokens.iter().filter(|&&t| name_lower.contains(t)).count();
                if matches > 0 && (best_gguf.is_none() || matches > best_gguf.unwrap().1) {
                    best_gguf = Some((m, matches));
                }
            }

            if let Some((matched_gguf, _)) = best_gguf {
                let stem = matched_gguf
                    .path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                return Err(format!(
                    "Found base GGUF model '{}' in {}, but it has not been crystallized to .vrc yet.\n\
                    Run compilation:\n  versorc-moe compile --input {} --output ./models/{}.vrc",
                    matched_gguf.name, matched_gguf.store_source, matched_gguf.path.display(), stem
                ));
            }

            return Err(format!(
                "No model matched tag or query '{}'.\n\
                Use 'versorc-moe models' to list all discovered models in local and system stores.",
                query
            ));
        }

        // 3. Default fallback: Pick the best available .vrc model in stores
        if let Some(first_vrc) = vrc_models.first() {
            let stem = first_vrc.name.trim_end_matches(".vrc");
            let base_prefix = get_model_base_prefix(stem);
            let companion = gguf_models
                .iter()
                .find(|gm| {
                    gm.name.contains(stem)
                        || get_model_base_prefix(&gm.name) == base_prefix
                        || (base_prefix.len() > 5 && gm.name.starts_with(base_prefix))
                })
                .map(|gm| gm.path.clone());
            return Ok((first_vrc.path.clone(), companion));
        }

        Err("No .vrc models found in any store (./models, ~/.local/share/versorc/models, or Ollama).\n\
            Use 'versorc-moe models' to discover existing GGUFs or compile one with 'versorc-moe compile'."
            .to_string())
    }
}
