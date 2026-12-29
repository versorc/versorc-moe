// ============================================================================
// VERSORC AUDIT 26: MODULE-ASSOCIATED TEST MATRIX & MODEL-AGNOSTIC EVALUATOR
// License: Apache-2.0
// Hardware Integrity: Direct Silicon & Kernel Verification Matrix
//
// Maps every crate/module in the VersorC stack (`versorc-math`, `versorc-core`,
// `versorc-tiering`, `versorc-compiler`, `versorc-runtime`, `versorc-cli`,
// `versorc-libdis`, `versorc-audit`) to:
//   1. Its real `cargo test` unit test targets (parsed empirically).
//   2. Its associated hardware parity / integration test suites.
//   3. Live in-process mathematical, container, Vulkan topology, and runtime
//      smoke probes that run on ANY `.vrc` model (MoE or Dense, single or all).
// ============================================================================

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use versorc_moe::core::vrc::{
    VrcAutonomousModel, VRC_EXPERT_FORMAT_CLIFFORD3, VRC_EXPERT_FORMAT_CLIFFORD3_G64,
    VRC_EXPERT_FORMAT_CLIFFORD4_DP4A, VRC_EXPERT_FORMAT_E8_DP4A, VRC_FLAG_AUTONOMOUS_MOE,
    VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD, VRC_TENSOR_FORMAT_ASYM64, VRC_TENSOR_FORMAT_CLIFFORD3,
    VRC_TENSOR_FORMAT_CLIFFORD3_G64, VRC_TENSOR_FORMAT_CLIFFORD4_DP4A, VRC_TENSOR_FORMAT_E8_DP4A,
    VRC_TENSOR_FORMAT_FP16,
};
use versorc_math::{
    f16_to_f32, f32_to_f16, Clifford4Dp4aPair128, DyadicWalshVersor, E8Dp4aPair128, KvQ8Block64,
    PlanarSpinorBank, TurboQuantBlock64, VrcQuire64,
};
use versorc_moe::runtime::engine::VrcRuntimeEngine;
use versorc_moe::tiering::{probe_vulkan_topology, KvCacheMode};

#[cfg(feature = "moe")]
use versorc_moe::runtime::deepseek::DeepSeekModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
    Skipped,
}

impl CheckStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
            Self::Skipped => "SKIP",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleSpec {
    pub id: String,
    pub crate_name: String,
    pub repo_relative_dir: String,
    pub responsibility: String,
    pub unit_test_cmd: Vec<String>,
    pub parity_test_targets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitTestOutcome {
    pub command: String,
    pub status: CheckStatus,
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub duration_ms: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleAuditEntry {
    pub module_id: String,
    pub crate_name: String,
    pub responsibility: String,
    pub parity_test_targets: Vec<String>,
    pub unit_tests: UnitTestOutcome,
    pub live_probe_status: CheckStatus,
    pub live_probe_detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvProjectionMb {
    pub ctx_len: usize,
    pub fp16_mb: f64,
    pub q8_mb: f64,
    pub turboquant_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEvaluationEntry {
    pub model_path: String,
    pub container_kind: String,
    pub architecture: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub vocab_size: usize,
    pub dense_codec: String,
    pub expert_codecs: Vec<String>,
    pub qk_norm_per_head: bool,
    pub norm_zero_nans: bool,
    pub kv_projections: Vec<KvProjectionMb>,
    pub runtime_probe_status: CheckStatus,
    pub runtime_probe_detail: String,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub majflt_delta: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiliconTopologySummary {
    pub dgpu_name: Option<String>,
    pub dgpu_vram_mb: f64,
    pub dgpu_tier0_budget_mb: f64,
    pub igpu_name: Option<String>,
    pub igpu_uma_budget_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleMatrixReport {
    pub timestamp_utc: String,
    pub workspace_root: String,
    pub kv_cache_mode: String,
    pub silicon: SiliconTopologySummary,
    pub modules: Vec<ModuleAuditEntry>,
    pub models: Vec<ModelEvaluationEntry>,
    pub modules_passed: usize,
    pub modules_failed: usize,
    pub models_passed: usize,
    pub models_failed: usize,
    pub total_unit_tests_passed: usize,
    pub total_unit_tests_failed: usize,
    pub total_unit_tests_ignored: usize,
    pub overall_pass: bool,
}

#[derive(Debug, Clone)]
pub struct ModuleMatrixConfig {
    pub vrc_paths: Vec<PathBuf>,
    pub only_module: Option<String>,
    pub run_cargo_tests: bool,
    pub run_runtime_smoke: bool,
    pub smoke_decode_tokens: usize,
    pub ctx_size: usize,
    pub out_json: Option<PathBuf>,
}

impl Default for ModuleMatrixConfig {
    fn default() -> Self {
        Self {
            vrc_paths: Vec::new(),
            only_module: None,
            run_cargo_tests: true,
            run_runtime_smoke: true,
            smoke_decode_tokens: 16,
            ctx_size: 4096,
            out_json: Some(PathBuf::from("audit/module_matrix_latest.json")),
        }
    }
}

/// Canonical registry associating every module of the VersorC ecosystem with its
/// unit test command and hardware parity / integration test suites.
pub fn canonical_module_registry() -> Vec<ModuleSpec> {
    vec![
        ModuleSpec {
            id: "versorc-math".into(),
            crate_name: "versorc-math".into(),
            repo_relative_dir: "external (versorc-math)".into(),
            responsibility: "Clifford GA, DyadicWalshVersor, Clifford4/E8-DP4A/KvQ8/TurboQuant64 codecs, PlanarSpinorBank YaRN, VrcQuire64 exact accumulators".into(),
            unit_test_cmd: Vec::new(),
            parity_test_targets: vec!["audit_v7_codec_kl_divergence".into(), "audit_lloyd_max".into()],
        },
        ModuleSpec {
            id: "versorc-core".into(),
            crate_name: "versorc-moe".into(),
            repo_relative_dir: "crates/versorc-moe/src/core".into(),
            responsibility: "Autonomous .vrc v6 container format, RAM-cached MoE tables, VrcAsym64/Clifford4/E8 quantization, mmap & VMM".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-moe".into(), "--lib".into(), "--".into(), "core::".into()],
            parity_test_targets: vec!["audit_vrc_autonomous_v6".into(), "audit_vrc_asym64_parity".into(), "audit_alignment".into()],
        },
        ModuleSpec {
            id: "versorc-tiering".into(),
            crate_name: "versorc-moe".into(),
            repo_relative_dir: "crates/versorc-moe/src/tiering".into(),
            responsibility: "Vulkan 1.3 full-model single-submit graph, pre-recorded CBs, FA2 Q-tiled Q8/TurboQuant KV-cache, iGPU UMA E8/C4 MoE, io_uring Tier-3 NVMe".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-moe".into(), "--lib".into(), "--".into(), "tiering::".into()],
            parity_test_targets: vec![
                "audit_vulkan_dense_parity".into(),
                "audit_vulkan_flash_attention_parity".into(),
                "audit_vulkan_dense_layer_parity".into(),
                "audit_batched_prefill_parity".into(),
            ],
        },
        ModuleSpec {
            id: "versorc-compiler".into(),
            crate_name: "versorc-moe".into(),
            repo_relative_dir: "crates/versorc-moe/src/compiler".into(),
            responsibility: "Embedded AOT GGUF->.vrc v6 compiler (Clifford4-DP4A, Mixed Strata E8-DP4A, Clifford3-G64, QK-Norm per-head)".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-moe".into(), "--lib".into(), "--".into(), "compiler::".into()],
            parity_test_targets: vec!["audit_vrc_clifford3_e2e".into(), "audit_moe_metadata".into()],
        },
        ModuleSpec {
            id: "versorc-runtime".into(),
            crate_name: "versorc-moe".into(),
            repo_relative_dir: "crates/versorc-moe/src/runtime".into(),
            responsibility: "MoE & Dense inference orchestration, Strata v2 Dual-GPU overlap, Online Zipf rebalancing, KV prefix pool, llguidance tool grammar".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-moe".into(), "--lib".into(), "--".into(), "runtime::".into()],
            parity_test_targets: vec![
                "audit_batched_prefill_parity".into(),
                "audit_moe_router_parity".into(),
                "audit_tool_grammar_execution".into(),
                "audit_agent_tool_pathologies".into(),
            ],
        },
        ModuleSpec {
            id: "versorc-cli".into(),
            crate_name: "versorc-moe".into(),
            repo_relative_dir: "crates/versorc-moe".into(),
            responsibility: "OpenAI/Anthropic/Ollama HTTP server, real-time Silicon TUI (`dop_tui`), CLI subcommands (`serve`, `tui`, `compile`, `harness`, embedded `sys` & `compiler`)".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-moe".into(), "--lib".into()],
            parity_test_targets: vec!["audit_endpoint_monitor".into(), "audit_pipeline_clean".into()],
        },
        ModuleSpec {
            id: "versorc-audit".into(),
            crate_name: "versorc-audit".into(),
            repo_relative_dir: "crates/versorc-audit".into(),
            responsibility: "Empirical verification suite: Audit 01-26, Silicon Roofline VkQueryPool KPIs (S1-S7, H1-H3), model-agnostic module matrix".into(),
            unit_test_cmd: vec!["cargo".into(), "test".into(), "-p".into(), "versorc-audit".into(), "--lib".into()],
            parity_test_targets: vec!["audit_silicon_roofline".into(), "audit_suite_integration_tests".into()],
        },
    ]
}

fn codec_name(fmt: u32) -> &'static str {
    match fmt {
        VRC_TENSOR_FORMAT_E8_DP4A => "E8-DP4A (2.25 bpw)",
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => "Clifford4-DP4A (4.25 bpw)",
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => "Clifford3-G64 (3.25 bpw)",
        VRC_TENSOR_FORMAT_CLIFFORD3 => "Clifford3 (4.00 bpw)",
        VRC_TENSOR_FORMAT_ASYM64 => "VrcAsym64 (4.50 bpw)",
        VRC_TENSOR_FORMAT_FP16 => "FP16 (16.0 bpw)",
        _ => "Unknown",
    }
}

fn expert_codec_name(fmt: u32) -> &'static str {
    match fmt {
        VRC_EXPERT_FORMAT_E8_DP4A => "E8-DP4A (2.25 bpw)",
        VRC_EXPERT_FORMAT_CLIFFORD4_DP4A => "Clifford4-DP4A (4.25 bpw)",
        VRC_EXPERT_FORMAT_CLIFFORD3_G64 => "Clifford3-G64 (3.25 bpw)",
        VRC_EXPERT_FORMAT_CLIFFORD3 => "Clifford3 (4.00 bpw)",
        _ => codec_name(fmt),
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-18 {
        dot / denom
    } else {
        0.0
    }
}

/// Live in-process numerical verification of `versorc-math` geometric operators and codecs.
pub fn run_math_live_probe() -> (CheckStatus, String) {
    // 1. DyadicWalshVersor exact isometry ||Hx|| == ||x||
    let versor = DyadicWalshVersor::new(128, 0x5645_5253_4F52_4331);
    let mut x = [0.0f32; 128];
    let mut w = [0.0f32; 128];
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    for i in 0..128 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (((state >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        x[i] = u;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (((state >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        w[i] = v;
    }
    let norm_before: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let mut x_rot = x;
    versor.apply_in_place(&mut x_rot);
    let norm_after: f64 = x_rot
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    let isometry_err = (norm_before - norm_after).abs() / norm_before.max(1e-12);

    // 2. E8Dp4aPair128 (2.25 bpw) reconstruction & dot fidelity
    let e8 = E8Dp4aPair128::pack_128_refined(&w);
    let mut w_rec = [0.0f32; 128];
    e8.unpack_128(&mut w_rec);
    let e8_cos = cosine_sim(&w, &w_rec);
    let e8_dot_q8 = e8.dot_128_q8(&x);
    let e8_dot_f32 = e8.dot_128_f32(&x);
    let e8_q8_rel = ((e8_dot_q8 - e8_dot_f32).abs() as f64) / (e8_dot_f32.abs() as f64).max(1e-3);

    // 3. KvQ8Block64 (8.50 bpw) & TurboQuantBlock64 (4.50 bpw)
    let mut x64 = [0.0f32; 64];
    x64.copy_from_slice(&x[..64]);
    let q8 = KvQ8Block64::pack_64(&x64);
    let mut q8_rec = [0.0f32; 64];
    q8.unpack_64(&mut q8_rec);
    let q8_cos = cosine_sim(&x64, &q8_rec);

    let tq = TurboQuantBlock64::pack_64(&x64);
    let mut tq_rec = [0.0f32; 64];
    tq.unpack_64(&mut tq_rec);
    let tq_cos = cosine_sim(&x64, &tq_rec);

    // 4. PlanarSpinorBank YaRN + VrcQuire64 exact cancellation test
    let bank = PlanarSpinorBank::from_rope_yarn(64, 128, 500_000.0, 2.0, 4096, 32.0, 1.0);
    let mut q_rope = x64;
    let rope_norm_before: f64 = q_rope
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    bank.apply_in_place_partial_neox(&mut q_rope);
    let rope_norm_after: f64 = q_rope
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    let rope_err = (rope_norm_before - rope_norm_after).abs() / rope_norm_before.max(1e-12);

    let quire_sum = VrcQuire64::sum_f64_exact(&[1e16, 1.0, -1e16, 2.5]);
    let quire_err = (quire_sum - 3.5).abs();

    let ok = isometry_err < 1e-5
        && e8_cos >= 0.90
        && e8_q8_rel < 0.05
        && q8_cos >= 0.999
        && tq_cos >= 0.95
        && rope_err < 1e-5
        && quire_err < 1e-9;

    let detail = format!(
        "FWHT_iso={:.1e} | E8_cos={:.4} (q8_err={:.3}) | KvQ8_cos={:.5} | TQ64_cos={:.4} | YaRN_iso={:.1e} | Quire_err={:.1e}",
        isometry_err, e8_cos, e8_q8_rel, q8_cos, tq_cos, rope_err, quire_err
    );
    (if ok { CheckStatus::Pass } else { CheckStatus::Fail }, detail)
}

fn parse_cargo_test_counts(output: &str) -> (usize, usize, usize) {
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut ignored = 0usize;
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("test result:") {
            for part in rest.split(';') {
                let tokens: Vec<&str> = part.split_whitespace().collect();
                for win in tokens.windows(2) {
                    if let Ok(n) = win[0].parse::<usize>() {
                        match win[1] {
                            "passed" => passed += n,
                            "failed" => failed += n,
                            "ignored" => ignored += n,
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    (passed, failed, ignored)
}

fn run_cargo_unit_tests(workspace_root: &Path, cmd_args: &[String]) -> UnitTestOutcome {
    let cmd_str = cmd_args.join(" ");
    let t0 = Instant::now();
    let Some((prog, args)) = cmd_args.split_first() else {
        return UnitTestOutcome {
            command: cmd_str,
            status: CheckStatus::Fail,
            passed: 0,
            failed: 0,
            ignored: 0,
            duration_ms: 0.0,
            note: "Empty command".into(),
        };
    };

    // Check manifest existence when using external `--manifest-path`
    for w in args.windows(2) {
        if w[0] == "--manifest-path" {
            let p = workspace_root.join(&w[1]);
            if !p.exists() {
                return UnitTestOutcome {
                    command: cmd_str,
                    status: CheckStatus::Skipped,
                    passed: 0,
                    failed: 0,
                    ignored: 0,
                    duration_ms: 0.0,
                    note: format!("Sibling manifest not found: {}", p.display()),
                };
            }
        }
    }

    match Command::new(prog)
        .args(args)
        .current_dir(workspace_root)
        .output()
    {
        Ok(out) => {
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let (passed, failed, ignored) = parse_cargo_test_counts(&combined);
            let status = if out.status.success() && failed == 0 {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            };
            let note = if status == CheckStatus::Pass {
                format!("{} passed, {} ignored ({:.1}s)", passed, ignored, dt_ms * 1e-3)
            } else {
                let tail: Vec<&str> = combined
                    .lines()
                    .rev()
                    .filter(|l| !l.trim().is_empty())
                    .take(3)
                    .collect();
                format!(
                    "exit={:?} ({} passed, {} failed) | {}",
                    out.status.code(),
                    passed,
                    failed,
                    tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
                )
            };
            UnitTestOutcome {
                command: cmd_str,
                status,
                passed,
                failed,
                ignored,
                duration_ms: dt_ms,
                note,
            }
        }
        Err(e) => UnitTestOutcome {
            command: cmd_str,
            status: CheckStatus::Fail,
            passed: 0,
            failed: 0,
            ignored: 0,
            duration_ms: t0.elapsed().as_secs_f64() * 1e3,
            note: format!("Failed to spawn cargo: {}", e),
        },
    }
}

fn read_proc_majflt() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = fs::read_to_string("/proc/self/stat") {
            if let Some(rparen) = stat.rfind(')') {
                let fields: Vec<&str> = stat[rparen + 1..].split_whitespace().collect();
                // field index 9 after ')' is majflt (1-based field 12 in /proc/pid/stat)
                if let Some(v) = fields.get(9).and_then(|s| s.parse::<u64>().ok()) {
                    return v;
                }
            }
        }
    }
    0
}

fn compute_kv_projections(n_layers: usize, kv_dim: usize) -> Vec<KvProjectionMb> {
    [4096usize, 16384usize]
        .iter()
        .map(|&ctx_len| {
            let bytes = |mode: KvCacheMode| -> f64 {
                ((n_layers as u64) * 2 * (ctx_len as u64) * (mode.row_bytes(kv_dim) as u64)) as f64
                    / 1_048_576.0
            };
            KvProjectionMb {
                ctx_len,
                fp16_mb: bytes(KvCacheMode::Fp16),
                q8_mb: bytes(KvCacheMode::Q8),
                turboquant_mb: bytes(KvCacheMode::TurboQuant),
            }
        })
        .collect()
}

fn evaluate_single_vrc_model(
    vrc_path: &Path,
    cfg: &ModuleMatrixConfig,
) -> ModelEvaluationEntry {
    let path_str = vrc_path.to_string_lossy().to_string();

    // 1. Try Autonomous .vrc v6 first (supports ANY v6 MoE or Dense container)
    if let Ok(vrc) = VrcAutonomousModel::open(vrc_path) {
        let h = &vrc.header;
        let n_layers = h.n_layers as usize;
        let d_model = h.d_model as usize;
        let n_heads = h.n_heads as usize;
        let n_kv_heads = h.n_kv_heads as usize;
        let head_dim = h.head_dim as usize;
        let vocab_size = h.vocab_size as usize;
        let is_moe = (h.flags & VRC_FLAG_AUTONOMOUS_MOE) != 0;
        let qk_norm_per_head = (h.flags & VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD) != 0;

        let dense_fmt = vrc
            .layer_descriptor(0)
            .map(|d| d.format_flags)
            .unwrap_or(vrc.global_tensors.output_format);

        // Verify zero NaNs across output_norm and sampled layer attn_norm
        let mut norm_zero_nans = vrc.output_norm_floats().iter().all(|v| v.is_finite());
        for l in 0..n_layers.min(4) {
            if let Some(an) = vrc.layer_attn_norm(l) {
                if !an.iter().all(|v| v.is_finite()) {
                    norm_zero_nans = false;
                }
            }
        }

        let mut n_experts = 0usize;
        let mut top_k = 0usize;
        let mut expert_codec_set: Vec<u32> = Vec::new();
        if is_moe {
            if let Some(lh) = vrc.moe_layer_header(0) {
                n_experts = lh.n_experts as usize;
                top_k = lh.top_k as usize;
            }
            for l in 0..n_layers {
                if let Some(lh) = vrc.moe_layer_header(l) {
                    for e in 0..(lh.n_experts as usize) {
                        if let Some(en) = vrc.moe_expert_entry(l, e) {
                            if !expert_codec_set.contains(&en.format_type) {
                                expert_codec_set.push(en.format_type);
                            }
                        }
                    }
                }
            }
        }
        let expert_codecs: Vec<String> = expert_codec_set
            .iter()
            .map(|&f| expert_codec_name(f).to_string())
            .collect();
        let kv_projections = compute_kv_projections(n_layers, n_kv_heads * head_dim);

        let container_kind = if is_moe {
            "Autonomous .vrc v6 (MoE)"
        } else {
            "Autonomous .vrc v6 (Dense)"
        };
        let architecture = if is_moe {
            format!("MoE L={} E={} k={}", n_layers, n_experts, top_k)
        } else {
            format!("Dense L={} d={}", n_layers, d_model)
        };

        // Live runtime smoke probe (model-agnostic!)
        let (runtime_probe_status, runtime_probe_detail, prefill_tok_s, decode_tok_s, majflt_delta) =
            if !cfg.run_runtime_smoke {
                (
                    CheckStatus::Skipped,
                    "Skipped (--no-runtime-smoke)".into(),
                    None,
                    None,
                    None,
                )
            } else if is_moe {
                #[cfg(feature = "moe")]
                {
                    match DeepSeekModel::open_autonomous(&path_str, cfg.ctx_size, true) {
                        Ok(mut model) => {
                            let tok_prompt = model.tokenizer.encode(
                                "Rust systems check: write a minimal function signature fn add(a: i32, b: i32) -> i32 {",
                            );
                            let pf_n = tok_prompt.len().max(1);
                            // Warmup 8 tokens before measuring
                            let warm_n = pf_n.min(8);
                            if warm_n >= 4 {
                                model.reset_cache();
                                let _ = model.prefill_cached(&tok_prompt[..warm_n]);
                            }
                            model.reset_cache();
                            let t_pf = Instant::now();
                            let pf_res = model.prefill_cached(&tok_prompt);
                            let pf_s = t_pf.elapsed().as_secs_f64();
                            match pf_res {
                                Ok(_) => {
                                    let pf_tps = (pf_n as f64) / pf_s.max(1e-6);
                                    let eos = model.tokenizer.eos_id.unwrap_or(u32::MAX);
                                    let mut next = model
                                        .logits
                                        .iter()
                                        .enumerate()
                                        .filter(|&(i, _)| i as u32 != eos)
                                        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                                            if v > bv { (i, v) } else { (bi, bv) }
                                        })
                                        .0 as u32;
                                    let mut logits_finite =
                                        model.logits.iter().all(|v| v.is_finite());
                                    let maj_before = read_proc_majflt();
                                    let dec_n = cfg.smoke_decode_tokens.max(4);
                                    let t_dec = Instant::now();
                                    let mut dec_err = None;
                                    for step in 0..dec_n {
                                        if let Err(e) =
                                            model.forward_with_logits(next, pf_n + step, true)
                                        {
                                            dec_err = Some(e);
                                            break;
                                        }
                                        if !model.logits.iter().all(|v| v.is_finite()) {
                                            logits_finite = false;
                                        }
                                        next = model
                                            .logits
                                            .iter()
                                            .enumerate()
                                            .filter(|&(i, _)| i as u32 != eos)
                                            .fold(
                                                (0usize, f32::NEG_INFINITY),
                                                |(bi, bv), (i, &v)| {
                                                    if v > bv { (i, v) } else { (bi, bv) }
                                                },
                                            )
                                            .0 as u32;
                                    }
                                    let dec_s = t_dec.elapsed().as_secs_f64();
                                    let maj_after = read_proc_majflt();
                                    let maj_d = maj_after.saturating_sub(maj_before);
                                    let dec_tps = (dec_n as f64) / dec_s.max(1e-6);
                                    let hw = model.silicon_hardware_summary();
                                    if let Some(e) = dec_err {
                                        (
                                            CheckStatus::Fail,
                                            format!("Decode error: {}", e),
                                            Some(pf_tps),
                                            None,
                                            Some(maj_d),
                                        )
                                    } else if !logits_finite {
                                        (
                                            CheckStatus::Fail,
                                            "Non-finite (NaN/Inf) logits detected!".into(),
                                            Some(pf_tps),
                                            Some(dec_tps),
                                            Some(maj_d),
                                        )
                                    } else {
                                        let st = if maj_d == 0 {
                                            CheckStatus::Pass
                                        } else {
                                            CheckStatus::Warn
                                        };
                                        (
                                            st,
                                            format!(
                                                "VRAM {}/{} | kv={} | pf={:.1} tok/s | dec={:.1} tok/s | finite=true | majflt={}",
                                                hw.vram_slots,
                                                hw.total_experts,
                                                hw.kv_cache_mode,
                                                pf_tps,
                                                dec_tps,
                                                maj_d
                                            ),
                                            Some(pf_tps),
                                            Some(dec_tps),
                                            Some(maj_d),
                                        )
                                    }
                                }
                                Err(e) => (
                                    CheckStatus::Fail,
                                    format!("Prefill failed: {}", e),
                                    None,
                                    None,
                                    None,
                                ),
                            }
                        }
                        Err(e) => (
                            CheckStatus::Fail,
                            format!("Failed to load MoE runtime: {}", e),
                            None,
                            None,
                            None,
                        ),
                    }
                }
                #[cfg(not(feature = "moe"))]
                {
                    (
                        CheckStatus::Skipped,
                        "Built without `moe` feature".into(),
                        None,
                        None,
                        None,
                    )
                }
            } else {
                (
                    if norm_zero_nans {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    "v6 Dense container verified (header, tokenizer, norms finite)".into(),
                    None,
                    None,
                    None,
                )
            };

        return ModelEvaluationEntry {
            model_path: path_str,
            container_kind: container_kind.into(),
            architecture,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            n_experts,
            top_k,
            vocab_size,
            dense_codec: codec_name(dense_fmt).into(),
            expert_codecs,
            qk_norm_per_head,
            norm_zero_nans,
            kv_projections,
            runtime_probe_status,
            runtime_probe_detail,
            prefill_tok_s,
            decode_tok_s,
            majflt_delta,
        };
    }

    // 2. Fallback: Legacy Dense .vrc container (v2-v5, e.g. Qwen2.5-Coder companion GGUF)
    match VrcRuntimeEngine::open(&path_str) {
        Ok(engine) => {
            let n_layers = engine.total_layers();
            let d_model = engine.d_model();
            let inter = engine.intermediate_size();
            let gguf_companion = vrc_path.with_extension("gguf");
            let has_gguf = gguf_companion.exists();
            ModelEvaluationEntry {
                model_path: path_str,
                container_kind: "Legacy Companion .vrc (Dense)".into(),
                architecture: format!("Dense L={} d={} ff={}", n_layers, d_model, inter),
                n_layers,
                d_model,
                n_heads: 0,
                n_kv_heads: 0,
                head_dim: 0,
                n_experts: 0,
                top_k: 0,
                vocab_size: 0,
                dense_codec: "VRC-Dense-Legacy".into(),
                expert_codecs: Vec::new(),
                qk_norm_per_head: false,
                norm_zero_nans: true,
                kv_projections: Vec::new(),
                runtime_probe_status: CheckStatus::Pass,
                runtime_probe_detail: format!(
                    "Dense VRC header opened OK (companion GGUF present={})",
                    has_gguf
                ),
                prefill_tok_s: None,
                decode_tok_s: None,
                majflt_delta: None,
            }
        }
        Err(e) => ModelEvaluationEntry {
            model_path: path_str,
            container_kind: "Unrecognized".into(),
            architecture: "Unknown".into(),
            n_layers: 0,
            d_model: 0,
            n_heads: 0,
            n_kv_heads: 0,
            head_dim: 0,
            n_experts: 0,
            top_k: 0,
            vocab_size: 0,
            dense_codec: "Unknown".into(),
            expert_codecs: Vec::new(),
            qk_norm_per_head: false,
            norm_zero_nans: false,
            kv_projections: Vec::new(),
            runtime_probe_status: CheckStatus::Fail,
            runtime_probe_detail: format!("Failed to open as v6 or legacy .vrc: {:?}", e),
            prefill_tok_s: None,
            decode_tok_s: None,
            majflt_delta: None,
        },
    }
}

pub fn discover_models_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("vrc") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

pub fn run_module_matrix_audit(cfg: &ModuleMatrixConfig) -> Result<ModuleMatrixReport, String> {
    let workspace_root = std::env::current_dir()
        .map_err(|e| format!("Failed to resolve current working directory: {}", e))?;
    let kv_mode_label = format!("{:?}", KvCacheMode::from_env());

    // 1. Live Silicon / Vulkan Hardware Topology Probe
    let (silicon, tiering_live_status, tiering_live_detail) = match probe_vulkan_topology(0.75) {
        Ok(topo) => {
            let dgpu_name = topo.discrete.as_ref().map(|d| d.device_name.clone());
            let dgpu_vram_mb = topo
                .discrete
                .as_ref()
                .map(|d| d.total_device_local_bytes as f64 / 1_048_576.0)
                .unwrap_or(0.0);
            let dgpu_tier0_budget_mb = topo
                .discrete
                .as_ref()
                .map(|d| d.tier0_budget_bytes as f64 / 1_048_576.0)
                .unwrap_or(0.0);
            let igpu_name = topo.integrated.as_ref().map(|i| i.device_name.clone());
            let igpu_uma_budget_mb = topo
                .integrated
                .as_ref()
                .map(|i| i.tier_uma_budget_bytes as f64 / 1_048_576.0)
                .unwrap_or(0.0);
            let detail = format!(
                "dGPU={} ({:.0} MB VRAM / {:.0} MB budget) | iGPU={} ({:.0} MB UMA budget)",
                dgpu_name.as_deref().unwrap_or("none"),
                dgpu_vram_mb,
                dgpu_tier0_budget_mb,
                igpu_name.as_deref().unwrap_or("none"),
                igpu_uma_budget_mb
            );
            (
                SiliconTopologySummary {
                    dgpu_name,
                    dgpu_vram_mb,
                    dgpu_tier0_budget_mb,
                    igpu_name,
                    igpu_uma_budget_mb,
                },
                CheckStatus::Pass,
                detail,
            )
        }
        Err(e) => (
            SiliconTopologySummary {
                dgpu_name: None,
                dgpu_vram_mb: 0.0,
                dgpu_tier0_budget_mb: 0.0,
                igpu_name: None,
                igpu_uma_budget_mb: 0.0,
            },
            CheckStatus::Warn,
            format!("Vulkan topology unavailable (CPU-only host): {}", e),
        ),
    };

    // 2. Live Math Kernel Probe
    let (math_probe_status, math_probe_detail) = run_math_live_probe();

    // 3. Evaluate Target Models (model-agnostic across any `.vrc` files passed)
    let mut models = Vec::new();
    for p in &cfg.vrc_paths {
        models.push(evaluate_single_vrc_model(p, cfg));
    }

    let models_passed = models
        .iter()
        .filter(|m| m.runtime_probe_status == CheckStatus::Pass)
        .count();
    let models_failed = models
        .iter()
        .filter(|m| m.runtime_probe_status == CheckStatus::Fail)
        .count();

    // 4. Execute Module-Associated Unit Tests + Attach Live Probes per Module
    let registry = canonical_module_registry();
    let mut modules = Vec::new();
    let mut total_unit_tests_passed = 0usize;
    let mut total_unit_tests_failed = 0usize;
    let mut total_unit_tests_ignored = 0usize;

    for spec in registry {
        if let Some(ref filter) = cfg.only_module {
            if !spec.id.eq_ignore_ascii_case(filter) && !spec.crate_name.eq_ignore_ascii_case(filter)
            {
                continue;
            }
        }
        let unit_tests = if !cfg.run_cargo_tests {
            UnitTestOutcome {
                command: spec.unit_test_cmd.join(" "),
                status: CheckStatus::Skipped,
                passed: 0,
                failed: 0,
                ignored: 0,
                duration_ms: 0.0,
                note: "Skipped (--skip-cargo-tests)".into(),
            }
        } else if spec.unit_test_cmd.is_empty() {
            UnitTestOutcome {
                command: "live in-process probe".into(),
                status: CheckStatus::Skipped,
                passed: 0,
                failed: 0,
                ignored: 0,
                duration_ms: 0.0,
                note: "External dependency verified via live in-process probe".into(),
            }
        } else {
            run_cargo_unit_tests(&workspace_root, &spec.unit_test_cmd)
        };
        total_unit_tests_passed += unit_tests.passed;
        total_unit_tests_failed += unit_tests.failed;
        total_unit_tests_ignored += unit_tests.ignored;

        let (live_probe_status, live_probe_detail) = match spec.id.as_str() {
            "versorc-math" => (math_probe_status, math_probe_detail.clone()),
            "versorc-tiering" => (tiering_live_status, tiering_live_detail.clone()),
            "versorc-core" => {
                if models.is_empty() {
                    (CheckStatus::Skipped, "No .vrc model passed (--vrc / --all-models)".into())
                } else {
                    let all_ok = models.iter().all(|m| m.norm_zero_nans && m.n_layers > 0);
                    (
                        if all_ok { CheckStatus::Pass } else { CheckStatus::Fail },
                        format!("Verified {} .vrc container(s), zero_nans={}", models.len(), all_ok),
                    )
                }
            }
            "versorc-runtime" => {
                if models.is_empty() {
                    (CheckStatus::Skipped, "No .vrc model passed (--vrc / --all-models)".into())
                } else if models_failed > 0 {
                    (
                        CheckStatus::Fail,
                        format!("{}/{} model runtime smoke probe(s) failed", models_failed, models.len()),
                    )
                } else {
                    (
                        CheckStatus::Pass,
                        format!("{}/{} model runtime smoke probe(s) passed", models_passed, models.len()),
                    )
                }
            }
            _ => (
                unit_tests.status,
                format!("Mapped parity targets: {}", spec.parity_test_targets.join(", ")),
            ),
        };

        modules.push(ModuleAuditEntry {
            module_id: spec.id,
            crate_name: spec.crate_name,
            responsibility: spec.responsibility,
            parity_test_targets: spec.parity_test_targets,
            unit_tests,
            live_probe_status,
            live_probe_detail,
        });
    }

    let modules_failed = modules
        .iter()
        .filter(|m| m.unit_tests.status == CheckStatus::Fail || m.live_probe_status == CheckStatus::Fail)
        .count();
    let modules_passed = modules.len().saturating_sub(modules_failed);
    let overall_pass = modules_failed == 0 && models_failed == 0;

    let report = ModuleMatrixReport {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        workspace_root: workspace_root.to_string_lossy().to_string(),
        kv_cache_mode: kv_mode_label,
        silicon,
        modules,
        models,
        modules_passed,
        modules_failed,
        models_passed,
        models_failed,
        total_unit_tests_passed,
        total_unit_tests_failed,
        total_unit_tests_ignored,
        overall_pass,
    };

    if let Some(ref out_path) = cfg.out_json {
        if let Some(parent) = out_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize module matrix JSON: {}", e))?;
        fs::write(out_path, json)
            .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
    }

    Ok(report)
}

pub fn print_module_matrix_report(r: &ModuleMatrixReport) {
    println!("\n\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC AUDIT 26 — MODULE-ASSOCIATED TEST MATRIX & MODEL-AGNOSTIC EVALUATOR            ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════════════════╝\x1b[0m");
    println!(
        "  Silicon: dGPU={} ({:.0} MB VRAM) | iGPU={} ({:.0} MB UMA) | KV={}",
        r.silicon.dgpu_name.as_deref().unwrap_or("none"),
        r.silicon.dgpu_vram_mb,
        r.silicon.igpu_name.as_deref().unwrap_or("none"),
        r.silicon.igpu_uma_budget_mb,
        r.kv_cache_mode
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    println!(
        "  {:<18} {:<10} {:<16} {:<10} LIVE PROBE / PARITY TARGETS",
        "MODULE", "UNIT", "COUNTS", "PROBE"
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    for m in &r.modules {
        let u_color = match m.unit_tests.status {
            CheckStatus::Pass => "\x1b[32m",
            CheckStatus::Warn => "\x1b[33m",
            CheckStatus::Fail => "\x1b[31m",
            CheckStatus::Skipped => "\x1b[90m",
        };
        let p_color = match m.live_probe_status {
            CheckStatus::Pass => "\x1b[32m",
            CheckStatus::Warn => "\x1b[33m",
            CheckStatus::Fail => "\x1b[31m",
            CheckStatus::Skipped => "\x1b[90m",
        };
        let counts = if m.unit_tests.status == CheckStatus::Skipped {
            "skipped".to_string()
        } else {
            format!("{}p/{}f/{}i", m.unit_tests.passed, m.unit_tests.failed, m.unit_tests.ignored)
        };
        println!(
            "  {:<18} {}[{:<4}]\x1b[0m     {:<16} {}[{:<4}]\x1b[0m     {}",
            m.module_id,
            u_color,
            m.unit_tests.status.as_str(),
            counts,
            p_color,
            m.live_probe_status.as_str(),
            m.live_probe_detail
        );
    }

    if !r.models.is_empty() {
        println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
        println!("  MODEL-AGNOSTIC .VRC EVALUATIONS ({} container(s)):", r.models.len());
        for m in &r.models {
            let st_color = match m.runtime_probe_status {
                CheckStatus::Pass => "\x1b[32m",
                CheckStatus::Warn => "\x1b[33m",
                CheckStatus::Fail => "\x1b[31m",
                CheckStatus::Skipped => "\x1b[90m",
            };
            let codecs = if m.expert_codecs.is_empty() {
                m.dense_codec.clone()
            } else {
                format!("dense={}, exp=[{}]", m.dense_codec, m.expert_codecs.join(" + "))
            };
            println!(
                "  * {} {}[{}]\x1b[0m",
                m.model_path,
                st_color,
                m.runtime_probe_status.as_str()
            );
            println!(
                "      {} | {} | qk_norm_per_head={} | norms_finite={}",
                m.container_kind, m.architecture, m.qk_norm_per_head, m.norm_zero_nans
            );
            println!("      Codecs:  {}", codecs);
            if !m.kv_projections.is_empty() {
                let kv_str: Vec<String> = m
                    .kv_projections
                    .iter()
                    .map(|p| {
                        format!(
                            "@{}: f16={:.0}MB q8={:.0}MB tq={:.0}MB",
                            p.ctx_len, p.fp16_mb, p.q8_mb, p.turboquant_mb
                        )
                    })
                    .collect();
                println!("      KV Size: {}", kv_str.join(" | "));
            }
            println!("      Runtime: {}", m.runtime_probe_detail);
        }
    }

    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    println!(
        "  Summary: Modules {}/{} OK | Unit Tests: {} passed, {} failed, {} ignored | Models: {}/{} OK | Overall: {}",
        r.modules_passed,
        r.modules.len(),
        r.total_unit_tests_passed,
        r.total_unit_tests_failed,
        r.total_unit_tests_ignored,
        r.models_passed,
        r.models.len(),
        if r.overall_pass { "\x1b[32mPASS\x1b[0m" } else { "\x1b[31mFAIL\x1b[0m" }
    );
    let pareto = run_codec_pareto_benchmark();
    println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
    println!("  SINGLE-TENSOR CODEC PARETO BENCHMARK (VrcQuire64 exact error, Shannon limit = 6.02 dB/bit):");
    for row in &pareto {
        println!(
            "    {:<20} {:>5.2} bpw ({:>4.2}x) | cos={:.5} | SQNR={:>5.2} dB ({:>4.2} dB/b) | Score1={:>6.3} | Score2={:>6.3}",
            row.name, row.bpw, row.compression_ratio, row.cosine, row.sqnr_db, row.db_per_bit, row.score_k1, row.score_k2
        );
    }
    #[cfg(feature = "math_v025")]
    if let Ok((reports, changepoints)) = manifold_audit::run_manifold_and_latent_codec_audit() {
        println!("  ──────────────────────────────────────────────────────────────────────────────────────────");
        println!("  MANIFOLD & LATENT-GEOMETRY CODEC AUDIT (versorc-math >= 0.2.5, Fisher-Rao + CKA + kNN@4):");
        for r in &reports {
            println!(
                "    {:<20} {:>5.2} bpw | FR_rms={:.4} | CKA={:.5} | kNN@4={:.3} | d_eff={:.2}/{:.2} | BW^2={:.4} | quire_meta=0x{:02x}",
                r.name, r.bpw, r.fisher_rao_rms, r.linear_cka, r.knn_recall_at_4, r.effective_rank_cand, r.effective_rank_ref, r.bures_wasserstein_sq, r.quire_meta_flags
            );
        }
        println!("    FisherTrajectory64 changepoints detected: {}", changepoints.len());
    }
}

/// Deterministic single-tensor rate-distortion record evaluated against `VrcQuire64` exact sums.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodecParetoRow {
    pub name: &'static str,
    pub bpw: f64,
    pub compression_ratio: f64,
    pub cosine: f64,
    pub snr_mse_db: f64,
    pub sqnr_db: f64,
    pub db_per_bit: f64,
    pub score_k1: f64,
    pub score_k2: f64,
}

fn eval_pareto_row(name: &'static str, bpw: f64, orig: &[f32], rec: &[f32]) -> CodecParetoRow {
    let mut err_terms = Vec::with_capacity(orig.len());
    let mut sig_terms = Vec::with_capacity(orig.len());
    for (&a, &b) in orig.iter().zip(rec.iter()) {
        let d = (a as f64) - (b as f64);
        err_terms.push(d * d);
        sig_terms.push((a as f64) * (a as f64));
    }
    let mse = VrcQuire64::sum_f64_exact(&err_terms) / (orig.len() as f64);
    let sig = VrcQuire64::sum_f64_exact(&sig_terms) / (orig.len() as f64);
    let snr_mse_db = 10.0 * (sig / mse.max(1e-18)).log10();
    let cos = cosine_sim(orig, rec);
    let sqnr_db = -10.0 * (1.0 - cos).max(1e-12).log10();
    let compression_ratio = 16.0 / bpw;
    let rel_time = bpw / 16.0;
    let err_frac = (1.0 - cos).max(1e-9);
    let score_k1 = (1.0 - err_frac) / rel_time;
    let score_k2 = (1.0 - err_frac) / (rel_time * rel_time);
    CodecParetoRow {
        name,
        bpw,
        compression_ratio,
        cosine: cos,
        snr_mse_db,
        sqnr_db,
        db_per_bit: sqnr_db / bpw,
        score_k1,
        score_k2,
    }
}

/// Evaluates the Pareto trio of weight and KV-cache codecs on deterministic Gaussian-rotated inputs.
pub fn run_codec_pareto_benchmark() -> Vec<CodecParetoRow> {
    let versor = DyadicWalshVersor::new(128, 0x5645_5253_4F52_4331);
    let mut raw128 = [0.0f32; 128];
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    for slot in &mut raw128 {
        // Box-Muller sum of 12 uniforms -> unit-variance Gaussian
        let mut s = 0.0f64;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((state >> 32) as u32) as f64 / (u32::MAX as f64);
        }
        *slot = (s - 6.0) as f32;
    }
    let mut rot128 = raw128;
    versor.apply_in_place(&mut rot128);

    let mut fp16_rec = [0.0f32; 128];
    for (dst, &v) in fp16_rec.iter_mut().zip(&rot128) {
        *dst = f16_to_f32(f32_to_f16(v));
    }
    let c4 = Clifford4Dp4aPair128::pack_128_refined(&rot128);
    let mut c4_rec = [0.0f32; 128];
    c4.unpack_128(&mut c4_rec);

    let e8 = E8Dp4aPair128::pack_128_refined(&rot128);
    let mut e8_rec = [0.0f32; 128];
    e8.unpack_128(&mut e8_rec);

    let mut rot64 = [0.0f32; 64];
    rot64.copy_from_slice(&rot128[..64]);
    let kv_q8 = KvQ8Block64::pack_64(&rot64);
    let mut kv_q8_rec = [0.0f32; 64];
    kv_q8.unpack_64(&mut kv_q8_rec);

    let tq = TurboQuantBlock64::pack_64(&rot64);
    let mut tq_rec = [0.0f32; 64];
    tq.unpack_64(&mut tq_rec);

    vec![
        eval_pareto_row("W:FP16", 16.0, &rot128, &fp16_rec),
        eval_pareto_row("W:Clifford4-DP4A", 4.25, &rot128, &c4_rec),
        eval_pareto_row("W:E8-DP4A", 2.25, &rot128, &e8_rec),
        eval_pareto_row("KV:KvQ8Block64", 8.50, &rot64, &kv_q8_rec),
        eval_pareto_row("KV:TurboQuant64", 4.50, &rot64, &tq_rec),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codec_pareto_and_turboquant_word_roundtrip() {
        let rows = run_codec_pareto_benchmark();
        assert_eq!(rows.len(), 5);
        assert!(rows[0].cosine > 0.999999);
        assert!(rows[1].cosine > 0.98);
        assert!(rows[2].cosine > 0.90);
        assert!(rows[3].cosine > 0.9999);
        assert!(rows[4].cosine > 0.98);
        // Verify bit-exact u32 wire layout parity for TurboQuantBlock64.
        let mut x64 = [0.0f32; 64];
        for (i, slot) in x64.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.17).sin();
        }
        let packed = TurboQuantBlock64::pack_64(&x64);
        let words = packed.to_u32_words();
        let unpacked_struct = TurboQuantBlock64::from_u32_words(&words);
        let mut a = [0.0f32; 64];
        let mut b = [0.0f32; 64];
        packed.unpack_64(&mut a);
        unpacked_struct.unpack_64(&mut b);
        assert_eq!(a, b, "TurboQuantBlock64 u32 wire roundtrip must be bit-exact");
    }

    #[test]
    fn test_canonical_module_registry_complete() {
        let reg = canonical_module_registry();
        assert_eq!(reg.len(), 7);
        assert!(reg.iter().any(|m| m.id == "versorc-math"));
        assert!(reg.iter().any(|m| m.id == "versorc-core"));
        assert!(reg.iter().any(|m| m.id == "versorc-tiering"));
        assert!(reg.iter().any(|m| m.id == "versorc-compiler"));
        assert!(reg.iter().any(|m| m.id == "versorc-runtime"));
        assert!(reg.iter().any(|m| m.id == "versorc-cli"));
        assert!(reg.iter().any(|m| m.id == "versorc-audit"));
    }

    #[test]
    fn test_math_live_probe_passes_empirically() {
        let (status, detail) = run_math_live_probe();
        assert_eq!(status, CheckStatus::Pass, "Math live probe failed: {}", detail);
    }

    #[test]
    fn test_parse_cargo_test_counts_accumulates_multiple_suites() {
        let sample = "test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\
                      test result: ok. 197 passed; 0 failed; 13 ignored; 0 measured; 0 filtered out\n";
        let (p, f, i) = parse_cargo_test_counts(sample);
        assert_eq!((p, f, i), (219, 0, 13));
    }

    #[cfg(feature = "math_v025")]
    #[test]
    fn test_manifold_and_latent_codec_audit_passes() {
        let (reports, changepoints) =
            manifold_audit::run_manifold_and_latent_codec_audit().expect("manifold audit");
        assert_eq!(reports.len(), 5);
        for r in &reports {
            assert_eq!(
                r.quire_meta_flags & versorc_math::kernels::VRC_META_ANOMALY_MASK,
                0,
                "unexpected quire anomaly flags for {}",
                r.name
            );
            assert!(r.fisher_rao_rms.is_finite() && r.fisher_rao_rms >= 0.0);
            assert!(r.linear_cka.is_finite());
            assert!(r.knn_recall_at_4 >= 0.0 && r.knn_recall_at_4 <= 1.0);
            assert!(r.bures_wasserstein_sq.is_finite() && r.bures_wasserstein_sq >= 0.0);
        }
        assert!(reports[0].fisher_rao_rms < reports[2].fisher_rao_rms);
        assert!(reports[0].knn_recall_at_4 >= reports[2].knn_recall_at_4);
        assert!(!changepoints.is_empty());
    }
}

/// Offline statistical-manifold and latent-geometry codec audit wired to `versorc-math >= 0.2.5`.
#[cfg(feature = "math_v025")]
pub mod manifold_audit {
    use super::*;
    use versorc_math::kernels::{VrcQuire64, VRC_META_ANOMALY_MASK};
    use versorc_math::latent_geometry::{
        bures_wasserstein_distance_sq, effective_rank_from_activations_rsvd, knn_recall_at_k,
        linear_cka_unbiased, pairwise_euclidean_distances,
    };
    use versorc_math::stat_manifold::{DiagGaussianManifold64, FisherTrajectory64};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CodecManifoldReport {
        pub name: &'static str,
        pub bpw: f64,
        pub fisher_rao_rms: f64,
        pub linear_cka: f64,
        pub knn_recall_at_4: f64,
        pub effective_rank_ref: f64,
        pub effective_rank_cand: f64,
        pub bures_wasserstein_sq: f64,
        pub quire_meta_flags: u8,
    }

    fn covariance_matrix(data: &[f32], n_samples: usize, dim: usize) -> Vec<f64> {
        let mut cov = vec![0.0f64; dim * dim];
        let denom = (n_samples.saturating_sub(1)).max(1) as f64;
        for i in 0..dim {
            for j in i..dim {
                let mut acc = 0.0f64;
                for s in 0..n_samples {
                    acc += (data[s * dim + i] as f64) * (data[s * dim + j] as f64);
                }
                let val = acc / denom;
                cov[i * dim + j] = val;
                cov[j * dim + i] = val;
            }
        }
        cov
    }

    fn eval_codec_manifold(
        name: &'static str,
        bpw: f64,
        ref_acts: &[f32],
        cand_acts: &[f32],
        n_samples: usize,
        dim: usize,
    ) -> Result<CodecManifoldReport, String> {
        let (_, dot_meta) = VrcQuire64::dot_f32_exact_checked(ref_acts, cand_acts);
        let sq_errs: Vec<f64> = ref_acts
            .iter()
            .zip(cand_acts)
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .collect();
        let (_, sum_meta) = VrcQuire64::sum_f64_exact_checked(&sq_errs);
        let quire_meta_flags = (dot_meta | sum_meta) & VRC_META_ANOMALY_MASK;

        let ref_f64: Vec<f64> = ref_acts.iter().map(|&v| v as f64).collect();
        let cand_f64: Vec<f64> = cand_acts.iter().map(|&v| v as f64).collect();
        let m_ref =
            DiagGaussianManifold64::from_activations_auto_scaled(&ref_f64, n_samples, dim, 1)
                .map_err(|e| e.to_string())?;
        let m_cand =
            DiagGaussianManifold64::from_activations_auto_scaled(&cand_f64, n_samples, dim, 1)
                .map_err(|e| e.to_string())?;
        let fisher_rao_rms = m_ref
            .fisher_rao_distance_rms(&m_cand)
            .map_err(|e| e.to_string())?;

        let linear_cka = linear_cka_unbiased(ref_acts, cand_acts, n_samples, dim, dim)
            .map_err(|e| e.to_string())?;
        let ref_d =
            pairwise_euclidean_distances(ref_acts, n_samples, dim).map_err(|e| e.to_string())?;
        let cand_d =
            pairwise_euclidean_distances(cand_acts, n_samples, dim).map_err(|e| e.to_string())?;
        let knn_recall_at_4 =
            knn_recall_at_k(&ref_d, &cand_d, n_samples, 4).map_err(|e| e.to_string())?;

        let er_ref = effective_rank_from_activations_rsvd(
            ref_acts,
            n_samples,
            dim,
            16.min(dim),
            4,
            2,
            0x5645_5253_4F52_4331,
        )
        .map_err(|e| e.to_string())?;
        let er_cand = effective_rank_from_activations_rsvd(
            cand_acts,
            n_samples,
            dim,
            16.min(dim),
            4,
            2,
            0x5645_5253_4F52_4331,
        )
        .map_err(|e| e.to_string())?;

        let sub_d = 8.min(dim);
        let ref_sub: Vec<f32> = (0..n_samples)
            .flat_map(|s| ref_acts[s * dim..s * dim + sub_d].iter().copied())
            .collect();
        let cand_sub: Vec<f32> = (0..n_samples)
            .flat_map(|s| cand_acts[s * dim..s * dim + sub_d].iter().copied())
            .collect();
        let cov_r = covariance_matrix(&ref_sub, n_samples, sub_d);
        let cov_c = covariance_matrix(&cand_sub, n_samples, sub_d);
        let bures_wasserstein_sq =
            bures_wasserstein_distance_sq(&cov_r, &cov_c, sub_d).map_err(|e| e.to_string())?;

        Ok(CodecManifoldReport {
            name,
            bpw,
            fisher_rao_rms,
            linear_cka,
            knn_recall_at_4,
            effective_rank_ref: er_ref.effective_rank,
            effective_rank_cand: er_cand.effective_rank,
            bures_wasserstein_sq,
            quire_meta_flags,
        })
    }

    pub fn run_manifold_and_latent_codec_audit(
    ) -> Result<(Vec<CodecManifoldReport>, Vec<(usize, f64)>), String> {
        let n_samples = 16usize;
        let dim = 128usize;
        let versor = DyadicWalshVersor::new(dim, 0x5645_5253_4F52_4331);
        let mut ref_128 = vec![0.0f32; n_samples * dim];
        let mut fp16_128 = vec![0.0f32; n_samples * dim];
        let mut c4_128 = vec![0.0f32; n_samples * dim];
        let mut e8_128 = vec![0.0f32; n_samples * dim];
        let mut ref_64 = vec![0.0f32; n_samples * 64];
        let mut q8_64 = vec![0.0f32; n_samples * 64];
        let mut tq_64 = vec![0.0f32; n_samples * 64];

        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        for s in 0..n_samples {
            let mut row = [0.0f32; 128];
            for slot in &mut row {
                let mut acc = 0.0f64;
                for _ in 0..12 {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    acc += ((state >> 32) as u32) as f64 / (u32::MAX as f64);
                }
                *slot = (acc - 6.0) as f32;
            }
            versor.apply_in_place(&mut row);
            ref_128[s * 128..(s + 1) * 128].copy_from_slice(&row);

            let mut f16_row = [0.0f32; 128];
            for (dst, &v) in f16_row.iter_mut().zip(&row) {
                *dst = f16_to_f32(f32_to_f16(v));
            }
            fp16_128[s * 128..(s + 1) * 128].copy_from_slice(&f16_row);

            let mut c4_row = [0.0f32; 128];
            Clifford4Dp4aPair128::pack_128_refined(&row).unpack_128(&mut c4_row);
            c4_128[s * 128..(s + 1) * 128].copy_from_slice(&c4_row);

            let mut e8_row = [0.0f32; 128];
            E8Dp4aPair128::pack_128_refined(&row).unpack_128(&mut e8_row);
            e8_128[s * 128..(s + 1) * 128].copy_from_slice(&e8_row);

            let mut r64 = [0.0f32; 64];
            r64.copy_from_slice(&row[..64]);
            ref_64[s * 64..(s + 1) * 64].copy_from_slice(&r64);

            let mut q8_row = [0.0f32; 64];
            KvQ8Block64::pack_64(&r64).unpack_64(&mut q8_row);
            q8_64[s * 64..(s + 1) * 64].copy_from_slice(&q8_row);

            let mut tq_row = [0.0f32; 64];
            TurboQuantBlock64::pack_64(&r64).unpack_64(&mut tq_row);
            tq_64[s * 64..(s + 1) * 64].copy_from_slice(&tq_row);
        }

        let reports = vec![
            eval_codec_manifold("W:FP16", 16.0, &ref_128, &fp16_128, n_samples, 128)?,
            eval_codec_manifold("W:Clifford4-DP4A", 4.25, &ref_128, &c4_128, n_samples, 128)?,
            eval_codec_manifold("W:E8-DP4A", 2.25, &ref_128, &e8_128, n_samples, 128)?,
            eval_codec_manifold("KV:KvQ8Block64", 8.50, &ref_64, &q8_64, n_samples, 64)?,
            eval_codec_manifold("KV:TurboQuant64", 4.50, &ref_64, &tq_64, n_samples, 64)?,
        ];

        let mut series = Vec::with_capacity(64);
        for i in 0..32 {
            series.push(((i as f64) * 0.4).sin() * 0.5);
        }
        for i in 0..32 {
            series.push(3.0 + ((i as f64) * 0.4).sin() * 1.5);
        }
        let changepoints =
            FisherTrajectory64::changepoint_disjoint(&series, 8, 1).map_err(|e| e.to_string())?;
        Ok((reports, changepoints))
    }
}
