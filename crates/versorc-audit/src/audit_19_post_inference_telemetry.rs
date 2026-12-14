// ============================================================================
// AUDIT 19: POST-INFERENCE TELEMETRY, LOG AUDITING & AGENTIC TRUNCATION DETECTOR
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Single record written by the VersorC server immediately post-inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceAuditRecord {
    pub timestamp: String,
    pub endpoint: String,
    pub model: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    #[serde(default)]
    pub cached_prompt_tokens: usize,
    #[serde(default)]
    pub cache_hit_pct: f64,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prefill_duration_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_duration_ms: f64,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub max_gen_budget: usize,
    pub finish_reason: String,
    pub is_truncated: bool,
    pub tools_provided_count: usize,
    pub tool_call_emitted: bool,
    pub tool_name: Option<String>,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub sample_output: String,
}

/// Diagnostic severity level for post-inference findings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticLevel {
    Info,
    Warning,
    Critical,
}

/// Empirical finding extracted from audit records.
#[derive(Debug, Clone)]
pub struct DiagnosticFinding {
    pub level: DiagnosticLevel,
    pub category: &'static str,
    pub message: String,
    pub recommendation: String,
}

/// Aggregated statistical summary of an audit log.
#[derive(Debug, Clone, Default)]
pub struct AuditLogSummary {
    pub total_requests: usize,
    pub streaming_requests: usize,
    pub non_streaming_requests: usize,
    pub truncated_requests: usize,
    pub tool_attempted_requests: usize,
    pub tool_emitted_requests: usize,

    pub mean_prompt_tokens: f64,
    pub max_prompt_tokens: usize,
    pub sum_cached_prompt_tokens: usize,
    pub mean_cache_hit_pct: f64,

    pub mean_completion_tokens: f64,
    pub max_completion_tokens: usize,

    pub mean_prefill_ms: f64,
    pub max_prefill_ms: f64,

    pub mean_decode_tok_s: f64,
    pub min_decode_tok_s: f64,
    pub max_decode_tok_s: f64,

    pub mean_ttft_ms: f64,
}

/// Reads and parses all audit records from a `.jsonl` audit file.
pub fn load_audit_records<P: AsRef<Path>>(path: P) -> Result<Vec<InferenceAuditRecord>, String> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(format!("Audit log file not found: {}", path_ref.display()));
    }

    let file =
        File::open(path_ref).map_err(|e| format!("Cannot open {}: {}", path_ref.display(), e))?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();

    for (line_num, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("Read error at line {}: {}", line_num + 1, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<InferenceAuditRecord>(trimmed) {
            Ok(rec) => records.push(rec),
            Err(e) => {
                eprintln!(
                    "[WARN] Malformed audit record at line {}: {}",
                    line_num + 1,
                    e
                );
            }
        }
    }

    Ok(records)
}

/// Computes summary statistics over a series of audit records.
pub fn compute_audit_summary(records: &[InferenceAuditRecord]) -> AuditLogSummary {
    if records.is_empty() {
        return AuditLogSummary::default();
    }

    let mut summary = AuditLogSummary {
        total_requests: records.len(),
        min_decode_tok_s: f64::MAX,
        ..Default::default()
    };

    let mut sum_prompt_tokens = 0usize;
    let mut sum_cached_prompt_tokens = 0usize;
    let mut sum_cache_hit_pct = 0.0;
    let mut sum_completion_tokens = 0usize;
    let mut sum_prefill_ms = 0.0;
    let mut sum_decode_tok_s = 0.0;
    let mut count_decode_tok_s = 0usize;
    let mut sum_ttft_ms = 0.0;

    for r in records {
        if r.stream {
            summary.streaming_requests += 1;
        } else {
            summary.non_streaming_requests += 1;
        }

        if r.is_truncated {
            summary.truncated_requests += 1;
        }

        if r.tools_provided_count > 0 {
            summary.tool_attempted_requests += 1;
            if r.tool_call_emitted {
                summary.tool_emitted_requests += 1;
            }
        }

        sum_prompt_tokens += r.prompt_tokens;
        sum_cached_prompt_tokens += r.cached_prompt_tokens;
        sum_cache_hit_pct += r.cache_hit_pct;
        if r.prompt_tokens > summary.max_prompt_tokens {
            summary.max_prompt_tokens = r.prompt_tokens;
        }

        sum_completion_tokens += r.completion_tokens;
        if r.completion_tokens > summary.max_completion_tokens {
            summary.max_completion_tokens = r.completion_tokens;
        }

        sum_prefill_ms += r.prefill_duration_ms;
        if r.prefill_duration_ms > summary.max_prefill_ms {
            summary.max_prefill_ms = r.prefill_duration_ms;
        }

        if r.decode_tok_s > 0.0 {
            sum_decode_tok_s += r.decode_tok_s;
            count_decode_tok_s += 1;
            if r.decode_tok_s < summary.min_decode_tok_s {
                summary.min_decode_tok_s = r.decode_tok_s;
            }
            if r.decode_tok_s > summary.max_decode_tok_s {
                summary.max_decode_tok_s = r.decode_tok_s;
            }
        }

        sum_ttft_ms += r.ttft_ms;
    }

    let n = records.len() as f64;
    summary.mean_prompt_tokens = sum_prompt_tokens as f64 / n;
    summary.sum_cached_prompt_tokens = sum_cached_prompt_tokens;
    summary.mean_cache_hit_pct = sum_cache_hit_pct / n;
    summary.mean_completion_tokens = sum_completion_tokens as f64 / n;
    summary.mean_prefill_ms = sum_prefill_ms / n;
    summary.mean_ttft_ms = sum_ttft_ms / n;

    if count_decode_tok_s > 0 {
        summary.mean_decode_tok_s = sum_decode_tok_s / count_decode_tok_s as f64;
    } else {
        summary.min_decode_tok_s = 0.0;
    }

    summary
}

/// Evaluates empirical telemetry and produces automated actionable diagnoses.
pub fn run_diagnostics(records: &[InferenceAuditRecord]) -> Vec<DiagnosticFinding> {
    let mut findings = Vec::new();

    if records.is_empty() {
        return findings;
    }

    let summary = compute_audit_summary(records);

    // 0. Stateful Prefix KV-Cache Efficiency
    if summary.sum_cached_prompt_tokens > 0 {
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Info,
            category: "Stateful Prefix KV-Cache Reuse",
            message: format!(
                "Prefix cache hit rate averaged {:.1}% across turns ({} prompt tokens evaluated directly from hot cache).",
                summary.mean_cache_hit_pct, summary.sum_cached_prompt_tokens
            ),
            recommendation: "Stateful KV prefix caching is active and operating correctly, amortizing prefill cost in multi-turn agent turns.".to_string(),
        });
    }

    // 1. Truncation / Budget Depletion
    if summary.truncated_requests > 0 {
        let pct = (summary.truncated_requests as f64 / summary.total_requests as f64) * 100.0;
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Critical,
            category: "Token Budget / Premature Truncation",
            message: format!(
                "{}/{} requests ({:.1}%) were prematurely truncated by hitting the max token ceiling.",
                summary.truncated_requests, summary.total_requests, pct
            ),
            recommendation: "Ensure client passes 'max_tokens' >= 2048, or raise server fallback budget. Verify server returns finish_reason='length'.".to_string(),
        });
    }

    // 2. Prompt Bloat / Prefill Latency Dominance
    if summary.max_prompt_tokens > 4000 {
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Warning,
            category: "Prompt Bloat / System Prompt Overhead",
            message: format!(
                "Maximum prompt reached {} tokens (prefill latency: {:.1}s). Small models spend >90% of turn time in prefill.",
                summary.max_prompt_tokens, summary.max_prefill_ms / 1000.0
            ),
            recommendation: "Scope agent toolsets using CLI flags (e.g. 'hermes chat -t terminal,file') to reduce schema overhead by >4,000 tokens.".to_string(),
        });
    }

    // 3. Tool Calling Fidelity
    if summary.tool_attempted_requests > 0 && summary.tool_emitted_requests == 0 {
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Warning,
            category: "Agentic Tool Calling Misses",
            message: format!(
                "Tools were supplied in {} requests, but 0 tool calls were successfully triggered by the model.",
                summary.tool_attempted_requests
            ),
            recommendation: "With 1B-active models (e.g. OLMoE), supply at most 2-4 focused tools. Large tool counts dilute instruction following.".to_string(),
        });
    }

    // 4. Decode Throughput Health
    if summary.mean_decode_tok_s >= 60.0 {
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Info,
            category: "Vulkan GDDR6 Compute Performance",
            message: format!(
                "Decode throughput is sustained at {:.2} tok/s in VRAM Hot Arena (RTX 4050).",
                summary.mean_decode_tok_s
            ),
            recommendation:
                "Physical GPU throughput is optimal. Hardware latency is within expected bounds."
                    .to_string(),
        });
    } else if summary.mean_decode_tok_s > 0.0 && summary.mean_decode_tok_s < 30.0 {
        findings.push(DiagnosticFinding {
            level: DiagnosticLevel::Warning,
            category: "Degraded Decode Throughput",
            message: format!(
                "Decode throughput averaged only {:.2} tok/s, indicating cold PCIe paging or CPU fallback.",
                summary.mean_decode_tok_s
            ),
            recommendation: "Verify Vulkan dGPU acceleration is active and models reside in VRAM Hot Arena.".to_string(),
        });
    }

    findings
}

/// Renders a human-readable empirical terminal audit report.
pub fn render_audit_report(records: &[InferenceAuditRecord], tail: Option<usize>) {
    println!("╔══════════════════════════════════════════════════════════════════════════════╗");
    println!("║  VERSORC POST-INFERENCE TELEMETRY & PARAMETER AUDIT REPORT                  ║");
    println!("╚══════════════════════════════════════════════════════════════════════════════╝\n");

    if records.is_empty() {
        println!("[NOTICE] No audit records found in log.");
        return;
    }

    let summary = compute_audit_summary(records);
    let slice = match tail {
        Some(n) if n < records.len() => &records[records.len() - n..],
        _ => records,
    };

    println!("══════════════════════════════════════════════════════════════════════════════");
    println!("  RECENT INFERENCE TURNS (TAIL {})", slice.len());
    println!("══════════════════════════════════════════════════════════════════════════════");
    println!(
        "  {:<8} {:<10} {:>11} {:>6} {:>8} {:>8} {:<8} {:<8}",
        "STREAM", "MODEL", "IN(HIT)", "OUT", "PREFILL", "DECODE", "FINISH", "TOOLS"
    );
    println!("  {:-<74}", "");

    for r in slice {
        let model_short = if r.model.len() > 10 {
            &r.model[..10]
        } else {
            &r.model
        };
        let stream_str = if r.stream { "SSE-yes" } else { "JSON-no" };
        let in_str = if r.cached_prompt_tokens > 0 {
            format!("{}({}%)", r.prompt_tokens, r.cache_hit_pct as u32)
        } else {
            format!("{}", r.prompt_tokens)
        };
        let prefill_str = format!("{:.1}s", r.prefill_duration_ms / 1000.0);
        let decode_str = format!("{:.1} t/s", r.decode_tok_s);
        let finish_str = if r.is_truncated {
            "TRUNCATED"
        } else {
            &r.finish_reason
        };
        let tools_str = if r.tool_call_emitted {
            format!("CALL:{}", r.tool_name.as_deref().unwrap_or("fn"))
        } else if r.tools_provided_count > 0 {
            format!("{}-idle", r.tools_provided_count)
        } else {
            "none".to_string()
        };

        println!(
            "  {:<8} {:<10} {:>11} {:>6} {:>8} {:>8} {:<8} {:<8}",
            stream_str,
            model_short,
            in_str,
            r.completion_tokens,
            prefill_str,
            decode_str,
            finish_str,
            tools_str
        );
        println!("    Output: \"{}\"", r.sample_output);
        println!("  {:-<74}", "");
    }

    println!("\n══════════════════════════════════════════════════════════════════════════════");
    println!("  AGGREGATED STATISTICAL METRICS");
    println!("══════════════════════════════════════════════════════════════════════════════");
    println!(
        "  * Total Requests Audited:       {}",
        summary.total_requests
    );
    println!(
        "  * Streaming vs Non-Streaming:   {} / {}",
        summary.streaming_requests, summary.non_streaming_requests
    );
    println!(
        "  * Prematurely Truncated Turns:  {} ({:.1}%)",
        summary.truncated_requests,
        (summary.truncated_requests as f64 / summary.total_requests as f64) * 100.0
    );
    println!(
        "  * Prompt Tokens (Mean / Max):   {:.1} / {}",
        summary.mean_prompt_tokens, summary.max_prompt_tokens
    );
    println!(
        "  * Prefix KV-Cache Efficiency:   {:.1}% hit avg ({} tokens reused)",
        summary.mean_cache_hit_pct, summary.sum_cached_prompt_tokens
    );
    println!(
        "  * Output Tokens (Mean / Max):   {:.1} / {}",
        summary.mean_completion_tokens, summary.max_completion_tokens
    );
    println!(
        "  * Prefill Latency (Mean / Max): {:.2} ms / {:.2} ms",
        summary.mean_prefill_ms, summary.max_prefill_ms
    );
    println!(
        "  * Time To First Token (Mean):   {:.2} ms",
        summary.mean_ttft_ms
    );
    println!(
        "  * Decode Speed (Mean / Max):    {:.2} tok/s / {:.2} tok/s",
        summary.mean_decode_tok_s, summary.max_decode_tok_s
    );
    println!(
        "  * Tool Invocations Triggered:   {}/{} requests ({:.1}%)",
        summary.tool_emitted_requests,
        summary.tool_attempted_requests,
        if summary.tool_attempted_requests > 0 {
            (summary.tool_emitted_requests as f64 / summary.tool_attempted_requests as f64) * 100.0
        } else {
            0.0
        }
    );
    println!("══════════════════════════════════════════════════════════════════════════════\n");

    let findings = run_diagnostics(records);
    if !findings.is_empty() {
        println!("══════════════════════════════════════════════════════════════════════════════");
        println!("  AUTOMATED DIAGNOSTIC FINDINGS & ROOT CAUSE RESOLUTIONS");
        println!("══════════════════════════════════════════════════════════════════════════════");
        for f in findings {
            let tag = match f.level {
                DiagnosticLevel::Critical => "\x1b[31m[CRITICAL]\x1b[0m",
                DiagnosticLevel::Warning => "\x1b[33m[WARNING]\x1b[0m",
                DiagnosticLevel::Info => "\x1b[32m[INFO]\x1b[0m",
            };
            println!("  {} {}: {}", tag, f.category, f.message);
            println!("     -> Fix: {}\n", f.recommendation);
        }
        println!("══════════════════════════════════════════════════════════════════════════════");
    }
}
