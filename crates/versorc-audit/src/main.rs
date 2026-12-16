// ============================================================================
// VERSORC AUDIT CLI: DIAGNOSTIC BATTERY RUNNER
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use std::env;
use std::path::Path;
use versorc_audit::*;

fn print_banner() {
    println!("\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC AUDIT SUITE v0.0.1 — Empirical Diagnostic & Verification Battery     ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
}

fn print_usage() {
    print_banner();
    println!("Usage: versorc-audit <subcommand> [options]\n");
    println!("Subcommands:");
    println!("  all            Runs the complete 8-audit empirical diagnostic battery");
    println!("  fidelity       Audit 01: Clifford Geometric Fidelity & Compounding Drift");
    println!("  lookahead      Audit 02: Inter-layer Lookahead Predictor & Cache Preloading");
    println!("  zero-alloc     Audit 03: Hardware Counters, Zero-Alloc & Cache Locality");
    println!("  puf-resonance  Audit 04: PUF Centroid Resonance & Goemans-Williamson Friction");
    println!("  bandwidth      Audit 05: Triad Compression, E8 Gosset Lattice & Bus Budget");
    println!("  symbiosis      Audit 06: Symbiotic Interception, Bypass Latency & Breakeven");
    println!(
        "  coherence      Audit 07: Architecture Discovery, KV Isolation & Conversational Battery"
    );
    println!(
        "  harness        Audit 08: Agentic Harness Conformance, ChatML & OpenAI Wire Integrity"
    );
    println!("  throughput     Audit 09: Throughput Frontier & Sub-Millisecond Dispatch Battery");
    println!("  qwen3next      Audit 10: Qwen3-Next 46 GB MoE Multi-Strata & Coherence Battery");
    println!("  tri-attractor  Audit 11: Tri-Attractor Heterogeneous MoE (dGPU+iGPU+CPU) & Knapsack Consolidation");
    println!("  libdis         Audit 12: versorc-libdis Universal 64-Bit P2P, Inline ASM & Organic Bottleneck Battery");
    println!(
        "  moe-dynamics   Audit 13: MoE Dynamic Routing, Expert Permanence & Strata Bottlenecks"
    );
    println!("  vulkan-dense   Audit 14: Vulkan Dense Transformer Primitives (RMSNorm, RoPE, SiLU-Mul) Parity Battery");
    println!(
        "  flash-attn     Audit 15: Vulkan VRAM KV-Cache & FlashAttention SDPA Parity Battery"
    );
    println!("  dense-layer    Audit 16: Vulkan 100% VRAM Dense Attention Block Parity Battery");
    println!("  multi-strata   Audit 17: Multi-Strata MoE Orchestration & Libdis Gateway Integration Battery");
    println!("  endpoint       Audit 18: Real-Time Endpoint Connection & TTFT / Tok/s Monitor");
    println!(
        "  telemetry      Audit 19: Post-Inference Log Telemetry, Truncation & Latency Diagnosis"
    );
    println!("  viability      Audit 20: Competitive Viability Battery (Prefill, Decode, J/tok vs Ollama)");
    println!("  tool-grammar   Audit 22: Tool Grammar & Structured Logit Masking Engine");
    println!("  agent-pathologies Audit 23: Agent Tool Pathologies, Hallucination Recovery & Shell Sanitization");
    println!("  real-eval      Audit 24: 7-Gate Industrial Inference & Coherence Scorecard (MLPerf/NIAH/IFEval/BFCL/pass@1)");
    println!("  silicon-roofline Audit 25: Hard Silicon Roofline (S1-S7 VkQueryPool/BW/Overlap/p99/tok/J) & Harness Bridge (H1-H3)");
    println!("  module-matrix  Audit 26: Module-Associated Unit Test Matrix & Model-Agnostic .vrc Evaluator (--vrc <path> | --all-models)\n");
    println!("Options:");
    println!("  --external     Evaluate an already-running HTTP server (--host/--port) in real-eval");
    println!("  --model <id>   Explicit model ID override when using --external");
    println!("  --out <path>   Output JSON path for real-eval scorecard (default: audit/real_world_eval_latest.json)");
    println!("  --file <path>  Audit log path (default: audit/inference_audit.jsonl)");
    println!("  --tail <N>     Show only the last N requests in telemetry report");
    println!("  --gguf <path>  Path to GGUF model (default: auto-detected in ./models/)");
    println!("  --vrc <path>   Path to .vrc model (default: auto-detected in ./models/)");
    println!("  --host <ip>    Target endpoint host (default: 127.0.0.1)");
    println!("  --port <port>  Target endpoint port (default: 11434)");
    println!("  --watch        Enable continuous live monitor loop");
    println!("  --interval <S> Refresh interval in seconds for live monitor (default: 3)");
    println!("  --layers <N>   Number of layers to audit (default: 4)");
    println!("  --tokens <N>   Number of tokens to audit (default: 50)");
    println!("  --prompts <N>  Number of prompts per domain for moe-dynamics (default: 1)");
    println!(
        "  --domains <N>  Number of cognitive domains to evaluate in moe-dynamics (default: all)"
    );
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|idx| args.get(idx + 1))
        .cloned()
}

fn default_gguf_path() -> Option<String> {
    let candidates = [
        "./models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
        "./models/deepseek-moe-16b-base-q4_k_m.gguf",
        "./models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        "./models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    ];
    for p in &candidates {
        if Path::new(p).exists() {
            return Some(p.to_string());
        }
    }
    None
}

fn default_vrc_path() -> Option<String> {
    let candidates = [
        "./models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
        "./models/deepseek-moe-16b-base-q4_k_m.vrc",
        "./models/granite-3.1-3b-a800m-instruct-clifford3.vrc",
        "./models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
        "./models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc",
        "./models/Qwen2.5-0.5B-Instruct-Q4_K_M.vrc",
    ];
    for p in &candidates {
        if Path::new(p).exists() {
            return Some(p.to_string());
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    let subcmd = args[1].as_str();
    let rest = &args[2..];

    let gguf_path = parse_arg(rest, "--gguf").or_else(default_gguf_path);
    let vrc_path = parse_arg(rest, "--vrc").or_else(default_vrc_path);
    let layers: usize = parse_arg(rest, "--layers")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let tokens: usize = parse_arg(rest, "--tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);

    print_banner();

    match subcmd {
        "all" | "--all" => {
            println!("Executing Full VersorC Empirical Diagnostic Battery...\n");
            match run_full_audit_suite(gguf_path.as_deref(), vrc_path.as_deref()) {
                Ok(rep) => {
                    print_fidelity_report(&rep.fidelity);
                    print_lookahead_report(&rep.lookahead);
                    print_zero_alloc_report(&rep.zero_alloc);
                    print_puf_report(&rep.puf_resonance);
                    print_bandwidth_report(&rep.bandwidth);
                    print_symbiosis_report(&rep.symbiosis);
                    print_coherence_report(&rep.coherence);
                    print_harness_report(&rep.harness);

                    println!("────────────────────────────────────────────────────────────────────────────────");
                    if rep.all_passed {
                        println!("\x1b[32m[PASS] ALL 8 SPECIALIZED AUDIT BOUNDARIES SATISFIED EMPIRICALLY\x1b[0m\n");
                    } else {
                        println!("\x1b[33m[WARN] ONE OR MORE AUDIT BOUNDARIES EXCEEDED TOLERANCE MARGIN\x1b[0m\n");
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] Audit suite execution failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        "fidelity" => {
            match audit_01_fidelity::run_fidelity_audit(gguf_path.as_deref(), layers, tokens) {
                Ok(rep) => print_fidelity_report(&rep),
                Err(e) => eprintln!("\x1b[31m[ERROR] Fidelity audit failed: {}\x1b[0m", e),
            }
        }
        "lookahead" => match audit_02_lookahead::run_lookahead_audit(vrc_path.as_deref(), tokens) {
            Ok(rep) => print_lookahead_report(&rep),
            Err(e) => eprintln!("\x1b[31m[ERROR] Lookahead audit failed: {}\x1b[0m", e),
        },
        "zero-alloc" => match audit_03_zero_alloc::run_zero_alloc_audit(vrc_path.as_deref()) {
            Ok(rep) => print_zero_alloc_report(&rep),
            Err(e) => eprintln!("\x1b[31m[ERROR] Zero-alloc audit failed: {}\x1b[0m", e),
        },
        "puf-resonance" => match audit_04_puf_resonance::run_puf_resonance_audit(tokens * 10) {
            Ok(rep) => print_puf_report(&rep),
            Err(e) => eprintln!("\x1b[31m[ERROR] PUF resonance audit failed: {}\x1b[0m", e),
        },
        "bandwidth" => match audit_05_bandwidth::run_bandwidth_audit(vrc_path.as_deref()) {
            Ok(rep) => print_bandwidth_report(&rep),
            Err(e) => eprintln!("\x1b[31m[ERROR] Bandwidth audit failed: {}\x1b[0m", e),
        },
        "symbiosis" => match audit_06_symbiosis::run_symbiosis_audit(tokens * 10_000) {
            Ok(rep) => print_symbiosis_report(&rep),
            Err(e) => eprintln!("\x1b[31m[ERROR] Symbiosis audit failed: {}\x1b[0m", e),
        },
        "coherence" => {
            match audit_07_architecture_coherence::run_architecture_coherence_audit(
                vrc_path.as_deref(),
                gguf_path.as_deref(),
            ) {
                Ok(rep) => print_coherence_report(&rep),
                Err(e) => eprintln!("\x1b[31m[ERROR] Coherence audit failed: {}\x1b[0m", e),
            }
        }
        "harness" => {
            match audit_08_harness_conformance::run_harness_conformance_audit(
                vrc_path.as_deref(),
                gguf_path.as_deref(),
            ) {
                Ok(rep) => print_harness_report(&rep),
                Err(e) => eprintln!(
                    "\x1b[31m[ERROR] Harness conformance audit failed: {}\x1b[0m",
                    e
                ),
            }
        }
        "throughput" => {
            match audit_09_throughput_frontier::run_throughput_frontier_audit(
                vrc_path.as_deref(),
                gguf_path.as_deref(),
            ) {
                Ok(rep) => print_throughput_frontier_report(&rep),
                Err(e) => eprintln!(
                    "\x1b[31m[ERROR] Throughput frontier audit failed: {}\x1b[0m",
                    e
                ),
            }
        }
        #[cfg(feature = "moe")]
        "qwen3next" | "moe" => {
            let model_arg = parse_arg(rest, "--model").or_else(|| parse_arg(rest, "--gguf"));
            let tok_arg: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(6);
            match audit_10_qwen3next_moe::run_qwen3next_moe_audit(model_arg.as_deref(), tok_arg) {
                Ok(rep) => {
                    audit_10_qwen3next_moe::print_qwen3next_audit_report(&rep);
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] Qwen3-Next MoE audit failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "tri-attractor" | "dop" | "attractors" => {
            match audit_11_tri_attractor_dop::run_audit_11_tri_attractor() {
                Ok(rep) => {
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] Tri-attractor audit failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "vulkan-dense" | "dense" | "primitives" => {
            match audit_14_vulkan_dense_primitives::run_audit_14_vulkan_dense() {
                Ok(rep) => {
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Vulkan dense primitives audit failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "flash-attn" | "sdpa" | "attention" => {
            match audit_15_vulkan_flash_attention::run_audit_15_vulkan_flash_attention() {
                Ok(rep) => {
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Vulkan FlashAttention SDPA audit failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "dense-layer" | "dense-block" => {
            match audit_16_vulkan_dense_layer::run_audit_16_vulkan_dense_layer() {
                Ok(rep) => {
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Vulkan dense layer audit failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "multi-strata" | "strata-moe" => {
            match audit_17_multistrata_moe_orchestration::run_audit_17_multistrata_orchestration() {
                Ok(rep) => {
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Multi-strata MoE audit failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        "libdis" | "distributed" | "vmoe" => match audit_12_libdis_p2p::run_audit_12_libdis() {
            Ok(rep) => {
                if !rep.all_passed {
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("\x1b[31m[ERROR] versorc-libdis audit failed: {}\x1b[0m", e);
                std::process::exit(1);
            }
        },
        #[cfg(feature = "moe")]
        "moe-dynamics" | "dynamics" | "permanence" => {
            let explicit_gguf = parse_arg(rest, "--model").or_else(|| parse_arg(rest, "--gguf"));
            let prompts_per_domain: usize = parse_arg(rest, "--prompts")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let gen_tokens: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2);
            let max_domains: Option<usize> =
                parse_arg(rest, "--domains").and_then(|s| s.parse().ok());
            match audit_13_moe_dynamics::run_moe_dynamics_audit(
                explicit_gguf.as_deref(),
                prompts_per_domain,
                gen_tokens,
                max_domains,
            ) {
                Ok(rep) => {
                    audit_13_moe_dynamics::print_moe_dynamics_report(&rep);
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] MoE dynamics audit failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        "autopsy" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            if let Err(e) = versorc_audit::diagnostic::run_cli("autopsy", &rest) {
                eprintln!("\x1b[31m[ERROR] autopsy: {}\x1b[0m", e);
                std::process::exit(1);
            }
        }
        "profile-dispatch" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            if let Err(e) = versorc_audit::diagnostic::run_cli("profile-dispatch", &rest) {
                eprintln!("\x1b[31m[ERROR] profile-dispatch: {}\x1b[0m", e);
                std::process::exit(1);
            }
        }
        "ceiling" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            if let Err(e) = versorc_audit::diagnostic::run_cli("ceiling", &rest) {
                eprintln!("\x1b[31m[ERROR] ceiling: {}\x1b[0m", e);
                std::process::exit(1);
            }
        }
        "endpoint" | "endpoint-monitor" | "monitor" => {
            let host = parse_arg(rest, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let port: u16 = parse_arg(rest, "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(11434);
            let is_watch = rest.iter().any(|a| a == "--watch" || a == "-w");
            let interval: u64 = parse_arg(rest, "--interval")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3);
            let max_tokens: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(64);

            if is_watch {
                if let Err(e) = audit_18_endpoint_monitor::run_endpoint_live_monitor(
                    &host, port, interval, max_tokens,
                ) {
                    eprintln!("\x1b[31m[ERROR] Live endpoint monitor error: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            } else {
                match audit_18_endpoint_monitor::run_endpoint_audit(&host, port, max_tokens) {
                    Ok(rep) => {
                        if !rep.is_online || !rep.stream_protocol_ok {
                            std::process::exit(1);
                        }
                    }
                    Err(e) => {
                        eprintln!("\x1b[31m[ERROR] Endpoint audit failed: {}\x1b[0m", e);
                        std::process::exit(1);
                    }
                }
            }
        }
        "log" | "telemetry" | "audit-log" => {
            let log_file = parse_arg(rest, "--file")
                .unwrap_or_else(|| "audit/inference_audit.jsonl".to_string());
            let tail: Option<usize> = parse_arg(rest, "--tail").and_then(|s| s.parse().ok());
            match audit_19_post_inference_telemetry::load_audit_records(&log_file) {
                Ok(records) => {
                    audit_19_post_inference_telemetry::render_audit_report(&records, tail);
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Post-inference audit log error: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "viability" | "competitive" | "benchmark" => {
            let vrc = parse_arg(rest, "--vrc").or_else(default_vrc_path);
            let model_path = match vrc {
                Some(p) => p,
                None => {
                    eprintln!("\x1b[31m[ERROR] Viability benchmark requires a valid .vrc model path (--vrc <path>).\x1b[0m");
                    std::process::exit(1);
                }
            };
            let tokens: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(32);
            let config = audit_20_competitive_viability::ViabilityBenchmarkConfig {
                model_path,
                prefill_lengths: vec![16, 64, 256],
                decode_tokens: tokens,
                sample_power: true,
                tool_evaluation: true,
            };
            match audit_20_competitive_viability::run_viability_benchmark(&config) {
                Ok(rep) => {
                    println!(
                        "\x1b[32m[PASS] Competitive Viability Audit Completed Successfully.\x1b[0m"
                    );
                    println!(
                        "  Final Status: {}",
                        if rep.passes_viability_frontier {
                            "\x1b[32mCOMPETITIVE ADVANTAGE CONFIRMED\x1b[0m"
                        } else {
                            "\x1b[33mVIABILITY MARGINAL\x1b[0m"
                        }
                    );
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Viability benchmark execution failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        "tool-grammar" | "grammar" | "audit-22" => {
            match audit_22_tool_grammar_execution::run_tool_grammar_audit() {
                Ok(rep) => {
                    println!("\x1b[38;2;0;225;255m[AUDIT 22: TOOL GRAMMAR & STRUCTURED DECODING ENGINE]\x1b[0m");
                    println!(
                        "  * Gate 1 (Python Literal AST Sanitization):    {}",
                        if rep.gate1_sanitization_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 2 (LLGuidance Logit Grammar Masking):  {}",
                        if rep.gate2_grammar_masking_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 3 (OpenAI SSE Streaming Wire Protocol): {}",
                        if rep.gate3_sse_streaming_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 4 (In-Process Native Tool Execution):   {}",
                        if rep.gate4_execution_loop_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * All Gates Passed: {}",
                        if rep.all_passed {
                            "\x1b[32mYES\x1b[0m"
                        } else {
                            "\x1b[31mNO\x1b[0m"
                        }
                    );
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] Tool grammar audit failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        "agent-pathologies" | "pathologies" | "audit-23" => {
            match audit_23_agent_tool_pathologies::run_agent_pathologies_audit() {
                Ok(rep) => {
                    println!("\x1b[38;2;0;225;255m[AUDIT 23: AGENT TOOL PATHOLOGIES & RECOVERY ENGINE]\x1b[0m");
                    println!(
                        "  * Gate 1 (Heuristic Tool & Parameter Recovery): {}",
                        if rep.gate1_recovery_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 2 (Shell Quote Sanitization & Exit 0):   {}",
                        if rep.gate2_shell_sanitization_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 3 (Zero Empty Response Wire Guarantee):  {}",
                        if rep.gate3_zero_empty_response_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Gate 4 (Historical Log Forensic Analysis):    {}",
                        if rep.gate4_forensic_analysis_passed {
                            "\x1b[32mPASS\x1b[0m"
                        } else {
                            "\x1b[31mFAIL\x1b[0m"
                        }
                    );
                    println!(
                        "  * Requests Analyzed in Forensic Log:            {}",
                        rep.historical_requests_analyzed
                    );
                    println!(
                        "  * Historical Tool Requests:                     {}",
                        rep.historical_tool_requests
                    );
                    println!(
                        "  * Hallucinated Names Detected in History:       {}",
                        rep.historical_hallucinations_detected
                    );
                    println!(
                        "  * All Gates Passed: {}",
                        if rep.all_passed {
                            "\x1b[32mYES\x1b[0m"
                        } else {
                            "\x1b[31mNO\x1b[0m"
                        }
                    );
                    if !rep.all_passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Agent pathologies audit failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        "real-eval" | "e2e-eval" | "audit-24" => {
            let host = parse_arg(rest, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let port: u16 = parse_arg(rest, "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(11434);
            let external_endpoint = rest.iter().any(|a| a == "--external");
            let model_override = parse_arg(rest, "--model");
            let ctx_size: usize = parse_arg(rest, "--ctx")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192);
            let output_json_path = parse_arg(rest, "--out")
                .unwrap_or_else(|| "audit/real_world_eval_latest.json".to_string());
            let gguf = parse_arg(rest, "--gguf");
            let vrc = parse_arg(rest, "--vrc")
                .or_else(|| if gguf.is_some() { None } else { default_vrc_path() });

            let cfg = audit_24_real_world_eval::RealWorldEvalConfig {
                vrc_path: vrc,
                gguf_path: gguf,
                host,
                port,
                external_endpoint,
                model_override,
                ctx_size,
                output_json_path: output_json_path.clone(),
            };
            match audit_24_real_world_eval::run_real_world_eval(&cfg) {
                Ok(rep) => {
                    audit_24_real_world_eval::print_real_world_eval_report(&rep);
                    println!("  * JSON Scorecard Saved: {}", output_json_path);
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Real-world evaluation failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        #[cfg(feature = "moe")]
        "silicon-roofline" | "silicon-bench" | "audit-25" => {
            let vrc = parse_arg(rest, "--vrc")
                .or_else(default_vrc_path)
                .unwrap_or_else(|| "models/granite-3.1-3b-clifford4-dp4a.vrc".to_string());
            let tokens: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(256);
            let ctx_size: usize = parse_arg(rest, "--ctx-size")
                .or_else(|| parse_arg(rest, "--ctx"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096);
            let prompt_tokens: usize = parse_arg(rest, "--prompt-tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let run_contention = !rest.iter().any(|a| a == "--no-contention");
            let dgpu_peak_gbs_override = parse_arg(rest, "--dgpu-peak")
                .and_then(|s| s.parse::<f64>().ok());
            let uma_peak_gbs_override = parse_arg(rest, "--uma-peak")
                .and_then(|s| s.parse::<f64>().ok());
            let out_json = parse_arg(rest, "--out")
                .unwrap_or_else(|| "audit/silicon_roofline_latest.json".to_string());
            if let Some(kv_mode) = parse_arg(rest, "--kv-cache") {
                env::set_var("VERSORC_KV_CACHE", &kv_mode);
            }

            let cfg = audit_25_silicon_roofline::SiliconRooflineConfig {
                vrc_path: std::path::PathBuf::from(vrc),
                tokens,
                ctx_size,
                prompt_tokens,
                run_contention,
                dgpu_peak_gbs_override,
                uma_peak_gbs_override,
                out_json: Some(std::path::PathBuf::from(&out_json)),
            };
            match audit_25_silicon_roofline::run_silicon_roofline_audit(&cfg) {
                Ok(rep) => {
                    audit_25_silicon_roofline::print_silicon_roofline_report(&rep);
                    println!("  * JSON Silicon Report Saved: {}", out_json);
                }
                Err(e) => {
                    eprintln!(
                        "\x1b[31m[ERROR] Silicon roofline benchmark failed: {}\x1b[0m",
                        e
                    );
                    std::process::exit(1);
                }
            }
        }
        "module-matrix" | "modules" | "audit-26" => {
            let all_models = rest.iter().any(|a| a == "--all-models");
            let skip_cargo = rest.iter().any(|a| a == "--skip-cargo-tests");
            let no_smoke = rest.iter().any(|a| a == "--no-runtime-smoke");
            let only_module = parse_arg(rest, "--only");
            let ctx_size: usize = parse_arg(rest, "--ctx-size")
                .or_else(|| parse_arg(rest, "--ctx"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096);
            let smoke_decode_tokens: usize = parse_arg(rest, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(16);
            let out_json = parse_arg(rest, "--out")
                .unwrap_or_else(|| "audit/module_matrix_latest.json".to_string());
            if let Some(kv_mode) = parse_arg(rest, "--kv-cache") {
                env::set_var("VERSORC_KV_CACHE", &kv_mode);
            }
            let vrc_paths = if all_models {
                audit_26_module_matrix::discover_models_in_dir(Path::new("models"))
            } else if let Some(vrc) = parse_arg(rest, "--vrc") {
                vec![std::path::PathBuf::from(vrc)]
            } else {
                default_vrc_path()
                    .map(|p| vec![std::path::PathBuf::from(p)])
                    .unwrap_or_default()
            };
            let cfg = audit_26_module_matrix::ModuleMatrixConfig {
                vrc_paths,
                only_module,
                run_cargo_tests: !skip_cargo,
                run_runtime_smoke: !no_smoke,
                smoke_decode_tokens,
                ctx_size,
                out_json: Some(std::path::PathBuf::from(&out_json)),
            };
            match audit_26_module_matrix::run_module_matrix_audit(&cfg) {
                Ok(rep) => {
                    audit_26_module_matrix::print_module_matrix_report(&rep);
                    println!("  * JSON Module Matrix Saved: {}", out_json);
                    if !rep.overall_pass {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("\x1b[31m[ERROR] Module matrix audit failed: {}\x1b[0m", e);
                    std::process::exit(1);
                }
            }
        }
        "help" | "--help" | "-h" => print_usage(),
        other => {
            eprintln!("\x1b[31m[ERROR] Unknown audit command '{}'\x1b[0m", other);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_fidelity_report(r: &audit_01_fidelity::FidelityAuditReport) {
    println!("\x1b[1m[AUDIT 01] CLIFFORD GEOMETRIC FIDELITY & COMPOUNDING DRIFT\x1b[0m");
    println!(
        "  * Dimensions:                      d_model={}, d_ff={}, layers={}",
        r.d_model, r.d_ff, r.evaluated_layers
    );
    println!(
        "  * Mean Cosine (Naive Sign Input):  {:.4} (loss of input amplitude hierarchy)",
        r.mean_cosine_naive_sign
    );
    println!(
        "  * Mean Cosine (16-Nibble LUT):     {:.4} (preserves continuous input amplitudes in YMM)",
        r.mean_cosine_nibble_lut
    );
    println!(
        "  * Mean Angular Drift:              {:.2}°",
        r.mean_angular_drift_deg
    );
    println!(
        "  * Multi-Layer Trajectory Cosine:   Naive={:.4} vs Protected={:.4}",
        r.multi_layer_trajectory_cosine_naive, r.multi_layer_trajectory_cosine_protected
    );
    println!(
        "  * Kurtosis Reduction:              Raw={:.2} -> Post-IP-RHT={:.2}",
        r.kurtosis_raw, r.kurtosis_ip_rht
    );
    println!(
        "  * Scale Retention (pre-gamma):     {:.4} (post-gamma is 1.0 by construction)",
        r.scale_retention_ratio_raw
    );
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_drift_boundary, r.data_source)
    );
}

fn print_lookahead_report(r: &audit_02_lookahead::LookaheadAuditReport) {
    println!("\x1b[1m[AUDIT 02] INTER-LAYER LOOKAHEAD PREDICTOR & CACHE PRELOADING\x1b[0m");
    println!(
        "  * Topology:                        {} layers, {} cold clusters, k={}",
        r.total_layers, r.cold_clusters_per_layer, r.top_k_budget
    );
    println!(
        "  * Probes Evaluated:                {}",
        r.probes_evaluated
    );
    println!(
        "  * Mean Recall@K:                   {:.2}% (ridge top-k ∩ bitplane top-k)",
        r.mean_recall_at_k * 100.0
    );
    println!(
        "  * Mean Precision@K:                {:.2}%",
        r.mean_precision_at_k * 100.0
    );
    println!(
        "  * Cache Bandwidth Waste Ratio:     {:.2}%",
        r.cache_waste_ratio * 100.0
    );
    println!(
        "  * Ridge/Bitplane Correlation:      {:.4}",
        r.ridge_bitplane_score_correlation
    );
    println!("  * Detail:                          {}", r.status_detail);
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_lookahead_boundary, r.data_source)
    );
}

fn print_zero_alloc_report(r: &audit_03_zero_alloc::ZeroAllocAuditReport) {
    println!("\x1b[1m[AUDIT 03] HARDWARE COUNTERS, ZERO-ALLOC & CACHE LOCALITY\x1b[0m");
    println!(
        "  * Sub-tensors 64B Aligned:         {}/{} ({})",
        r.sub_tensors_aligned_64b,
        r.sub_tensors_audited,
        if r.alignment_drift_detected {
            "\x1b[33mDrift in Cold Payload\x1b[0m"
        } else {
            "\x1b[32mClean\x1b[0m"
        }
    );
    println!(
        "  * Heap Delta per Layer Call:       {} B across {} calls ({})",
        r.heap_bytes_delta_per_layer, r.heap_calls_measured, r.status_detail
    );
    println!(
        "  * Line Utilisation (theoretical):  Strided={:.2}% vs Sequential={:.2}%",
        r.theoretical_strided_line_utilization * 100.0,
        r.theoretical_sequential_line_utilization * 100.0
    );
    println!(
        "  * Measured SAXPY Speedup:          {:.2}x faster in silicon",
        r.measured_speedup_sequential_vs_strided
    );
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_hardware_boundary, r.data_source)
    );
}

fn print_puf_report(r: &audit_04_puf_resonance::PufResonanceAuditReport) {
    println!("\x1b[1m[AUDIT 04] PUF CENTROID RESONANCE & GOEMANS-WILLIAMSON FRICTION\x1b[0m");
    println!("  * Tested Probing Pairs:            {}", r.tested_pairs);
    println!(
        "  * Goemans-Williamson Error:        {:.2} bits deviation from (256/pi)*arccos(x,u)",
        r.goemans_williamson_theoretical_error
    );
    println!(
        "  * Hamming Std Dev (Integer Seed):  {:.2} (uncorrelated binomial noise B(256, 0.5))",
        r.std_dev_hamming_integer_seed
    );
    println!(
        "  * Hamming Std Dev (Centroid):      {:.2} (geometric projection spread)",
        r.std_dev_hamming_geometric_centroid
    );
    println!(
        "  * Bidirectional Resonance Capture: {:.2} bits (|dH - 128| deviation from orthogonality)",
        r.mean_bidirectional_resonance_capture
    );
    println!(
        "  * Spearman Rank Correlation:       r_s = {:.4} (synthetic probe geometry)",
        r.spearman_rank_correlation
    );
    println!("  * Detail:                          {}", r.status_detail);
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_resonance_boundary, r.data_source)
    );
}

fn print_bandwidth_report(r: &audit_05_bandwidth::BandwidthAuditReport) {
    println!("\x1b[1m[AUDIT 05] TRIAD COMPRESSION, E8 GOSSET LATTICE & BUS BUDGET\x1b[0m");
    println!(
        "  * Intermediate Dimension:          d_ff={}, hot={}, cold={}",
        r.d_ff, r.hot_neurons, r.cold_neurons
    );
    println!("  * Cold Payload per Layer:          {:.2} MB (Down weights = {:.1}% in E8 lattice nibbles)", r.total_cold_payload_bytes_per_layer as f32 / (1024.0 * 1024.0), r.down_weights_percentage_of_cold);
    println!(
        "  * Cold Payload with E8 Down:       {:.2} MB (8D blocks in 1 KiB L1d codebook)",
        r.cold_bytes_with_e8_down_per_layer as f32 / (1024.0 * 1024.0)
    );
    println!(
        "  * Compression vs Dense FP32:       Current={:.2}x -> With E8 Down={:.2}x",
        r.compression_vs_dense_current, r.compression_vs_dense_with_e8
    );
    println!(
        "  * DRAM Transferred per Token (20%): Current={:.2} MB -> With E8 Down={:.2} MB",
        r.active_bytes_transferred_per_token_mb, r.active_bytes_transferred_with_e8_mb
    );
    println!("  * Detail:                          {}", r.status_detail);
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_bandwidth_budget, r.data_source)
    );
}

fn print_symbiosis_report(r: &audit_06_symbiosis::SymbiosisAuditReport) {
    println!("\x1b[1m[AUDIT 06] SYMBIOTIC INTERCEPTION & MULTI-SCALE BREAKEVEN PHYSICS\x1b[0m");
    println!(
        "  * Bridge C-ABI Version:            v{}",
        r.bridge_abi_version
    );
    println!(
        "  * Inactive Bypass Latency:         {:.2} ns (single-cycle relaxed atomic load)",
        r.inactive_bypass_latency_ns
    );
    println!(
        "  * Concurrent Scaling (4 threads):  {:.2}x throughput (measured; not a lock-free proof)",
        r.concurrent_throughput_scaling
    );
    println!("  * Breakeven Ratios (analytical):   0.5B={:.2}x | 14B={:.2}x | 32B={:.2}x (routing term assumed {:.1} µs)", r.breakeven_ratio_0_5b, r.breakeven_ratio_14b, r.breakeven_ratio_32b, r.routing_overhead_assumed_us);
    println!("  * Detail:                          {}", r.status_detail);
    println!(
        "  * Data provenance:                 {}",
        r.data_source.label()
    );
    println!(
        "  * Status:                          {}\n",
        versorc_audit::provenance::status_word(r.passed_symbiosis_boundary, r.data_source)
    );
}

fn print_coherence_report(r: &audit_07_architecture_coherence::ArchitectureCoherenceReport) {
    println!("\x1b[1m[AUDIT 07] ARCHITECTURE DISCOVERY & CONVERSATIONAL COHERENCE BATTERY\x1b[0m");
    println!(
        "  * Architecture Topology:           family='{}', L={}, d_model={}, d_ff={}",
        r.architecture, r.total_layers, r.d_model, r.intermediate_size
    );
    println!(
        "  * Attention Config:                n_heads={}, n_kv_heads={}, head_dim={}, theta={:.0}",
        r.n_heads, r.n_kv_heads, r.head_dim, r.rope_theta
    );
    println!(
        "  * Tokenizer Vocab Size:            {} tokens",
        r.vocab_size
    );
    println!(
        "  * KV-Cache Reset Isolation:        {}",
        if r.kv_cache_isolation_verified {
            "\x1b[32mVerified (curr_pos reset to 0)\x1b[0m"
        } else {
            "\x1b[31mFailed (leaking pos)\x1b[0m"
        }
    );
    println!(
        "  * Battery Test 1 ('hola'):         {} tokens -> \"{}\"",
        r.greeting_tokens_generated, r.greeting_text_sample
    );
    println!(
        "  * Math Hallucination Defense:      {}",
        if r.no_math_hallucination {
            "\x1b[32mClean (Zero latex/alpha/beta/boxes)\x1b[0m"
        } else {
            "\x1b[31mHallucinating Math Formulas\x1b[0m"
        }
    );
    println!(
        "  * Greeting Coherence:              {}",
        if r.greeting_coherent {
            "\x1b[32mPassed (Natural Spanish response)\x1b[0m"
        } else {
            "\x1b[31mFailed\x1b[0m"
        }
    );
    println!(
        "  * Battery Test 2 ('Rust function'): {} tokens -> \"{}\"",
        r.code_tokens_generated,
        r.code_text_sample.lines().next().unwrap_or("")
    );
    println!(
        "  * Code Generation Coherence:       {}",
        if r.code_coherent {
            "\x1b[32mPassed (Valid Rust code syntax)\x1b[0m"
        } else {
            "\x1b[31mFailed\x1b[0m"
        }
    );
    println!(
        "  * Status:                          {}\n",
        if r.passed_coherence_boundary {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        }
    );
}

fn print_harness_report(r: &audit_08_harness_conformance::HarnessConformanceReport) {
    println!("\x1b[1m[AUDIT 08] FULL PIPELINE DEBUGGING BATTERY & AGENTIC WIRE INTEGRITY\x1b[0m");
    println!(
        "  * Target Model:                    {} ({})",
        r.model_name, r.architecture
    );
    println!(
        "  * Geometry:                        L={}, d_model={}, d_ff={}, vocab={}",
        r.total_layers, r.d_model, r.intermediate_size, r.vocab_size
    );
    println!(
        "  * Attention Heads:                 n_heads={}, n_kv={}, head_dim={}, theta={:.0}",
        r.n_heads, r.n_kv_heads, r.head_dim, r.rope_theta
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────");
    println!(
        "  [STAGE 1] Header & Architecture:   {} ({})",
        if r.stage_1_arch_valid {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_1_details
    );
    println!(
        "  [STAGE 2] Quantization & Bounds:   {} ({})",
        if r.stage_2_quant_valid {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_2_details
    );
    println!(
        "  [STAGE 3] Silicon Acceleration:    {} ({})",
        if r.stage_3_vulkan_active {
            "\x1b[32mVULKAN 1.3\x1b[0m"
        } else {
            "\x1b[33mHOST AVX2\x1b[0m"
        },
        r.stage_3_details
    );
    println!(
        "  [STAGE 4] KV-Cache Reset Bound:    {} ({})",
        if r.stage_4_kv_isolation_verified {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_4_details
    );
    println!(
        "  [STAGE 5] Prefill Profiling:       \x1b[36mINFO\x1b[0m ({})",
        r.stage_5_details
    );
    println!(
        "  [STAGE 6] Autoregressive Decode:   \x1b[36mINFO\x1b[0m ({})",
        r.stage_6_details
    );
    println!(
        "  [STAGE 7] ChatML & OpenAI SSE:     {} (ChatML={} | SSE={})",
        if r.stage_7_chatml_valid && r.stage_7_sse_valid {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        if r.stage_7_chatml_valid {
            "Valid"
        } else {
            "Invalid"
        },
        if r.stage_7_sse_valid {
            "Compliant"
        } else {
            "Non-compliant"
        }
    );
    println!(
        "  [STAGE 8] Harness DB Integrity:    {} ({})",
        if r.stage_8_db_fk_clean {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_8_details
    );
    println!(
        "  [STAGE 9] Agent Port Resilience:   {} ({})",
        if r.stage_9_agent_resilience {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_9_details
    );
    println!(
        "  [STAGE 10] Companion Integrity:    {} ({})",
        if r.stage_10_companion_valid {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        },
        r.stage_10_details
    );
    println!("  ──────────────────────────────────────────────────────────────────────────────");
    println!(
        "  * Overall Pipeline Status:         {}\n",
        if r.status {
            "\x1b[32mPASS (All 10 Pipeline Stages Certified)\x1b[0m"
        } else {
            "\x1b[31mFAIL (Pipeline Boundary Exceeded)\x1b[0m"
        }
    );
}

fn print_throughput_frontier_report(r: &audit_09_throughput_frontier::ThroughputFrontierReport) {
    println!("\x1b[1m[AUDIT 09] THROUGHPUT FRONTIER & SUB-MILLISECOND DISPATCH BATTERY\x1b[0m");
    println!(
        "  * Target Model:                    {} (L={}, d_model={})",
        r.target_model, r.total_layers, r.d_model
    );
    println!(
        "  * Silicon Device:                  {} (Acceleration: {})",
        r.hardware_device,
        if r.is_gpu_accelerated {
            "\x1b[32mACTIVE GPU\x1b[0m"
        } else {
            "\x1b[33mHOST CPU\x1b[0m"
        }
    );
    println!(
        "  * FFN Latency per Layer:           {:.1} µs (Sustained FFN: {:.1} tokens/s)",
        r.ffn_latency_per_layer_us, r.ffn_throughput_tok_s
    );
    println!(
        "  * End-to-End Decode Throughput:    {:.1} tokens/s",
        r.e2e_throughput_tok_s
    );
    println!("  * Persistent Certification Log:    {}", r.log_file_path);
    println!("  ──────────────────────────────────────────────────────────────────────────────");
    for s in &r.stages {
        let pass_tag = if s.passed {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        };
        let bw_str = if s.bandwidth_gbs > 0.0 {
            format!(" | Bandwidth: {:.2} GB/s", s.bandwidth_gbs)
        } else {
            String::new()
        };
        println!(
            "  [{}] {} (Latency: {:.2} ms{})",
            pass_tag,
            s.name,
            s.latency_us / 1000.0,
            bw_str
        );
        println!("       Details: {}", s.details);
    }
    println!("  ──────────────────────────────────────────────────────────────────────────────");
    println!(
        "  * Overall Throughput Status:       {}\n",
        if r.all_passed {
            "\x1b[32mPASS (All Frontier Boundaries Satisfied)\x1b[0m"
        } else {
            "\x1b[31mFAIL (Thresholds Exceeded)\x1b[0m"
        }
    );
}
