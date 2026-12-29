// ============================================================================
// VERSORC-AI CLI: UNIFIED COMMAND-LINE INTERFACE FOR VERSORC
// License: Apache-2.0
// ============================================================================

use std::env;
use std::time::Instant;

use crate::compiler::{VrcCompiler, VrcCompilerOptions};
use crate::core::vrc::VrcMmapModel;
use crate::runtime::VrcRuntimeEngine;

pub mod agent;
pub mod chat;
pub mod chat_template;
pub mod compiler;
pub mod core;
pub mod dop_tui;
pub mod hardware_telemetry;
pub mod harness;
pub mod hub;
pub mod model_meta;
pub mod resolver;
pub mod runtime;
pub mod serve;
pub mod sys;
pub mod tiering;

pub use crate::hub::resolve_or_pull_model as resolve_model;

pub fn print_banner() {
    println!("\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!(
        "\x1b[38;2;0;225;255m║  VERSORC-MOE CLI v{:<6} — Multi-Tier Vulkan 1.3 MoE Inference Engine         ║\x1b[0m",
        env!("CARGO_PKG_VERSION")
    );
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
}

pub fn print_usage() {
    print_banner();
    println!("Usage: versorc-moe <subcommand> [options]");
    println!("       versorc-moe <subcommand> --help | versorc-moe help <subcommand>\n");
    println!("Core 4-Mode Workflow (auto-resolves local models or pulls .vrc from Hugging Face):");
    println!("  run        <model|alias|hf:owner/repo/file> [--chat | --tui | --hermes | --serve]");
    println!("             Aliases: granite-1b | granite-3b | olmoe-7b | qwen3-30b  (or direct: `versorc-moe granite-3b --tui`)");
    println!("             --chat (default)            Interactive terminal chat REPL");
    println!("             --tui                       Full-screen 64B DOP-TUI + live Silicon Roofline HUD");
    println!("             --hermes [--server-only]    1-command 64K TurboQuant64 server + Hermes launch + auto VRAM cleanup");
    println!("             --serve [-p 11434]          Headless OpenAI, Anthropic & Ollama HTTP server\n");
    println!("  pull       Download a GGUF from Hugging Face Hub (with resume) and crystallize to .vrc v6");
    println!("             <alias|hf:owner/repo/file.gguf|https://...>  Target model (--list to show curated aliases)");
    println!("             --no-compile                Download only without compiling to .vrc");
    println!("             --prune-gguf                Remove source .gguf after successful .vrc compilation");
    println!("             --dir <path>                Override destination store (default: ~/.local/share/versorc/models)\n");
    println!("  compile    Crystallize a GGUF model into a standalone 64B/4KB-aligned .vrc v6 container");
    println!("             <input.gguf> | -i <path>    Input GGUF model file (positional or -i/--input)");
    println!("             -o, --output <path.vrc>     Output .vrc container path (default: <input-stem>.vrc)");
    println!("             --codec <mode>              Primary codec: clifford4-dp4a (default, 4.25 bpw), asym64 (4.50 bpw),");
    println!("                                         clifford3 (4.00 bpw), clifford3-g64 (3.25 bpw), e8-dp4a (2.25 bpw)");
    println!("             --cold-codec <mode>         Secondary codec for cold strata (auto-enabled when MoE overflows VRAM)");
    println!("             --cold-from-layer <N>       First MoE layer quantized with --cold-codec (auto-computed if omitted)");
    println!("             --versor-seed <u64>         PRNG seed for Dyadic Walsh-Hadamard versor (dec or 0x...)");
    println!("             --profile <name>            Hardware profile: dgpu-laptop, unified-uma, datacenter-hbm");
    println!("             --vram-budget <size>        VRAM budget for tier solver (e.g. 4GB, 4096MB)");
    println!("             --max-layers <N>            Limit compilation to the first N layers\n");
    println!("  tui        Launch full-screen 64B-aligned DOP Terminal UI");
    println!("             <model> | -m <tag|path>     Model tag or .vrc/.gguf path (default: auto-detected)");
    println!("             -g, --gguf <path.gguf>      Optional companion GGUF for legacy .vrc containers");
    println!("             -c, --ctx-size <N>          Max context length (default: 4096; aliases: --ctx, --max-ctx)");
    println!("             --kv-cache <mode>           VRAM KV-cache codec: q8 (default, -47% VRAM), f16, turboquant (-72% VRAM)");
    println!("             -d, --dram-budget <size>    Host DRAM working arena budget (e.g. 6GB, 8GB)");
    println!("             -dp, --dram-pct <N>         Host DRAM budget as percentage of available RAM");
    println!("             -mt, --max-tokens <N>       Max output tokens per turn (default: 2048)");
    println!("             -w, --wide                  Start in full-width response viewport (toggle via /wide)");
    println!("             -nt, --no-telemetry         Disable live hardware telemetry polling");
    println!("             -ti, --telemetry-interval <sec>  Telemetry interval in seconds (default: 4.0, range: 1.0-10.0)");
    println!("             --bench-tokens <N>          Run headless token throughput benchmark in TUI harness");
    println!("             -b, --bench | --render-bench  Run 64B differential terminal render benchmark\n");
    println!("  serve      Start OpenAI, Anthropic & Ollama compatible HTTP/1.1 inference server");
    println!("             <model> | -m <tag|path>     Model tag or .vrc/.gguf path");
    println!("             -g, --gguf <path.gguf>      Optional companion GGUF for legacy .vrc containers");
    println!("             -H, --host <addr>           Bind address (default: 127.0.0.1)");
    println!("             -p, --port <port>           Listening TCP port (default: 11434)");
    println!("             -c, --ctx-size <N>          Max context length (default: 4096)");
    println!("             --kv-cache <mode>           VRAM KV-cache codec: q8 (default), f16, turboquant");
    println!("             --allow-implicit-tool-mutations");
    println!("                                         Opt-in markdown-to-write_file recovery and path dedup\n");
    println!("  harness    Configure & verify external coding harnesses (Claude Code, OpenCode, Hermes, Cline, Aider, Continue)");
    println!("             list                        List supported harnesses and protocol mappings");
    println!("             config <target> [-p <port>] [-m <model>]  Print drop-in harness configuration");
    println!("             verify [-p <port>]          Run live multi-protocol verification against running server\n");
    println!("  chat       Interactive in-terminal conversation REPL (zero HTTP overhead, multi-turn KV reuse)");
    println!("             <model> | -m <tag|path>     Model tag or .vrc/.gguf path");
    println!("             -c, --ctx-size <N>          Max context length (default: 4096)");
    println!("             --kv-cache <mode>           VRAM KV-cache codec: q8 (default), f16, turboquant");
    println!("             --max-tokens <N>            Max generated tokens per turn (default: 1024)");
    println!("             --no-think                  Direct answers without reasoning block on Qwen3 (toggle via /think)\n");
    println!("  agent      In-process agentic coding CLI (direct tool execution without HTTP)");
    println!("             -m, --model <tag|path>      Model tag or path");
    println!("             -g, --gguf <path.gguf>      Optional companion GGUF");
    println!("             -t, --task <prompt>         Single-shot task prompt");
    println!("             -p, --port <port>           Background compatibility bridge port (default: 11434)");
    println!("             --no-server                 Disable background compatibility server\n");
    println!("Diagnostics & Utilities:");
    println!("  models     List discovered models across local, XDG, Hugging Face, and Ollama stores");
    println!("  discover   Probe CPU SIMD ISA, Vulkan 1.3 GPUs (dGPU/iGPU), subgroup widths, and thermal sensors");
    println!("  inspect    Inspect headers, tensor formats, and strata layout of a .vrc container (-m <path.vrc>)");
    println!("  bench      Measure forward latency and throughput (-m <path.vrc> [-t 50] [-d cpu|igpu|dgpu|auto])");
    println!("  profile    Per-layer microsecond latency breakdown (-m <path.vrc> [-t 10] [-d cpu|igpu|dgpu|auto])");
    println!("  thermal    Query live silicon temperature sensors and thermal governor state");
    println!("  audit      Delegate to versorc-audit (e.g. 'audit silicon-roofline', 'audit module-matrix')");
    println!("  session    Launch split terminal workspace with server + client hooks (-m <tag> [-p 11434])");
    println!("  worker     Remote P2P worker daemon (requires external distributed transport build)");
    println!("  version    Print CLI and C-ABI bridge version\n");
    println!("Examples:");
    println!("  versorc-moe run granite-3b");
    println!("  versorc-moe run granite-3b --tui");
    println!("  versorc-moe run qwen3-30b  --hermes");
    println!("  versorc-moe run qwen3-30b  --serve --port 11434");
    println!("  versorc-moe run olmoe-7b   --chat");
    println!("  versorc-moe discover");
    println!("  versorc-moe compile model.gguf");
    println!("  versorc-moe harness verify --port 11434");
}

fn print_subcommand_help(subcmd: &str) -> bool {
    match subcmd {
        "run" => {
            println!("Usage: versorc-moe run <model|alias|hf:owner/repo/file> [--chat | --tui | --hermes | --serve] [options]\n");
            println!("One-command launcher: resolves local .vrc/.gguf models, pulls missing models from");
            println!("Hugging Face Hub, auto-crystallizes GGUF -> .vrc v6, and launches one of 4 modes:\n");
            println!("  --chat (default)            Interactive terminal REPL");
            println!("  --tui                       Full-screen DOP-TUI with live Silicon Roofline HUD");
            println!("  --hermes [--server-only]    64K TurboQuant64 server + auto-configured Hermes launch + auto VRAM cleanup");
            println!("  --serve [-p 11434]          Headless OpenAI / Anthropic / Ollama HTTP server\n");
            println!("Curated aliases: granite-1b | granite-3b | olmoe-7b (4K Chat/TUI) | qwen3-30b  (see 'versorc-moe pull --list')\n");
            println!("Examples:");
            println!("  versorc-moe run granite-3b");
            println!("  versorc-moe run granite-3b --tui");
            println!("  versorc-moe run granite-3b --hermes");
            println!("  versorc-moe run qwen3-30b  --hermes");
            println!("  versorc-moe run qwen3-30b  --no-think");
            println!("  versorc-moe run qwen3-30b  --serve --port 11434");
            true
        }
        "pull" => {
            println!("Usage: versorc-moe pull <alias|hf:owner/repo/file.gguf|https://...> [options]\n");
            println!("Downloads a GGUF model with HTTP resume into ~/.local/share/versorc/models and");
            println!("crystallizes it into a standalone .vrc v6 container using smart hardware defaults.\n");
            println!("Options:");
            println!("  --list, -l           Show curated MoE model aliases and Hugging Face sources");
            println!("  --no-compile         Download raw GGUF without compiling to .vrc");
            println!("  --prune-gguf         Delete source GGUF after successful .vrc compilation");
            println!("  --force              Re-download and re-compile even if already cached");
            println!("  --dir, -d <path>     Override destination store directory\n");
            println!("Set HF_TOKEN in the environment to access gated Hugging Face repositories.");
            true
        }
        "compile" => {
            println!("Usage: versorc-moe compile <input.gguf> [-o <output.vrc>] [options]\n");
            println!("Crystallizes a GGUF checkpoint into a standalone 64B/4096B page-aligned .vrc v6 container.");
            println!("Defaults: --autonomous --codec clifford4-dp4a + automatic Mixed Strata E8-DP4A cold tail when MoE overflows dGPU VRAM.\n");
            println!("Options:");
            println!("  -i, --input <path.gguf>       Source GGUF model file (also accepted positionally)");
            println!("  -o, --output <path.vrc>       Destination .vrc container path (default: <input>.vrc)");
            println!("  --codec <mode>                Primary weight codec: clifford4-dp4a (default), asym64,");
            println!("                                clifford3, clifford3-g64, or e8-dp4a (2.25 bpw Gosset lattice)");
            println!("  --cold-codec <mode>           Secondary codec for cold MoE strata (auto-selected on overflow)");
            println!("  --cold-from-layer <N>         First MoE layer index using --cold-codec");
            println!("  --versor-seed <u64>           Seed for Dyadic Walsh-Hadamard versor (decimal or 0x...)");
            println!("  --profile <name>              Hardware profile: dgpu-laptop | unified-uma | datacenter-hbm");
            println!("  --vram-budget <size>          VRAM budget hint (e.g. 4GB, 4096MB)");
            println!("  --max-layers <N>              Compile only the first N layers\n");
            println!("Examples:");
            println!("  versorc-moe compile model.gguf");
            println!("  versorc-moe compile model.gguf -o model-mixed.vrc --cold-codec e8-dp4a --cold-from-layer 10");
            true
        }
        "serve" => {
            println!("Usage: versorc-moe serve [<model.vrc|tag>] [options]\n");
            println!("Starts a pure-Rust HTTP/1.1 server exposing OpenAI (/v1/chat/completions),");
            println!("Anthropic (/v1/messages), and Ollama (/api/chat, /api/generate, /api/tags) endpoints.\n");
            println!("Options:");
            println!("  -m, --model <tag|path>        Model tag or .vrc/.gguf path (also accepted positionally)");
            println!("  -g, --gguf <path.gguf>        Companion GGUF for legacy non-autonomous .vrc");
            println!("  -H, --host <addr>             Bind IP address (default: 127.0.0.1)");
            println!("  -p, --port <port>             Listening TCP port (default: 11434)");
            println!("  -c, --ctx-size <N>            Maximum KV context length (default: 4096; 65536 with --hermes)");
            println!("  --hermes, --agent             Agentic preset: real 65536-token TurboQuant64 KV window");
            println!("  --kv-cache <mode>             VRAM KV-cache codec: q8 | turboquant (auto >=16K) | f16");
            println!("  --allow-implicit-tool-mutations");
            println!("                                Enable opt-in markdown-to-write_file recovery and path dedup");
            true
        }
        "tui" => {
            println!("Usage: versorc-moe tui [<model.vrc|tag>] [options]\n");
            println!("Launches the 64-byte cache-aligned DOP Terminal UI with live silicon telemetry.\n");
            println!("Options:");
            println!("  -m, --model <tag|path>        Model tag or .vrc/.gguf path (auto-detected if omitted)");
            println!("  -g, --gguf <path.gguf>        Companion GGUF for legacy .vrc");
            println!("  -c, --ctx-size <N>            Max context length (default: 4096)");
            println!("  --kv-cache <mode>             VRAM KV-cache codec: q8 (default) | f16 | turboquant");
            println!("  -d, --dram-budget <size>      Host DRAM working arena budget (e.g. 6GB)");
            println!("  -dp, --dram-pct <N>           Host DRAM budget percentage of available RAM");
            println!("  -mt, --max-tokens <N>         Maximum generated tokens per turn (default: 2048)");
            println!("  -w, --wide                    Start in 100%-width viewport mode");
            println!("  -nt, --no-telemetry           Disable live hardware telemetry polling");
            println!("  -ti, --telemetry-interval <s> Telemetry poll interval in seconds (1.0-10.0, default: 4.0)");
            println!("  --bench-tokens <N>            Run headless inference token benchmark");
            println!("  -b, --bench | --render-bench  Run 64B differential render benchmark");
            true
        }
        "chat" => {
            println!("Usage: versorc-moe chat [<model.vrc|tag>] [options]\n");
            println!("Starts an interactive zero-HTTP terminal REPL directly over the local runtime with");
            println!("multi-turn KV prefix reuse, live multi-tier strata telemetry, and UTF-8 streaming.\n");
            println!("Options:");
            println!("  -m, --model <tag|path>        Model tag or .vrc/.gguf path (also accepted positionally)");
            println!("  -c, --ctx-size <N>            Max context length (default: 4096)");
            println!("  --kv-cache <mode>             VRAM KV-cache codec: q8 (default) | f16 | turboquant");
            println!("  --max-tokens <N>              Max generated tokens per turn (default: 1024)");
            println!("  --no-think                    Direct answers on Qwen3 without <think> block (toggle via /think)");
            true
        }
        "agent" => {
            println!("Usage: versorc-moe agent [-m <model.vrc|tag>] [-t <prompt>] [-p <port>] [--no-server]\n");
            println!("Runs the in-process agentic coding CLI with native tool execution.");
            true
        }
        "models" | "list" => {
            println!("Usage: versorc-moe models\n");
            println!("Lists all .vrc and .gguf models discovered in local, XDG, Hugging Face, and Ollama directories.");
            true
        }
        "discover" => {
            println!("Usage: versorc-moe discover\n");
            println!("Reports CPU SIMD capabilities, Vulkan 1.3 GPUs (dGPU/iGPU), subgroup sizes, and silicon temperature.");
            true
        }
        "inspect" => {
            println!("Usage: versorc-moe inspect -m <path.vrc>\n");
            println!("Displays .vrc container header metadata, tensor codecs, and 64B/4096B section layout.");
            true
        }
        "bench" => {
            println!("Usage: versorc-moe bench -m <path.vrc> [-t <tokens>] [-d cpu|igpu|dgpu|auto]\n");
            println!("Benchmarks token generation latency and throughput on the selected execution target.");
            true
        }
        "profile" => {
            println!("Usage: versorc-moe profile -m <path.vrc> [-t <tokens>] [-d cpu|igpu|dgpu|auto]\n");
            println!("Prints per-layer microsecond timing breakdown across attention, routing, and MoE stages.");
            true
        }
        "thermal" => {
            println!("Usage: versorc-moe thermal\n");
            println!("Queries Linux sysfs/NVML thermal sensors and displays current thermal governor headroom.");
            true
        }
        "session" => {
            println!("Usage: versorc-moe session [-m <model>] [-p <port>]\n");
            println!("Launches a split terminal workspace connecting the local inference server and coding client.");
            true
        }
        "audit" => {
            println!("Usage: versorc-moe audit [audit-subcommand] [options]\n");
            println!("Delegates to the versorc-audit empirical verification binary.");
            println!("Examples:");
            println!("  versorc-moe audit silicon-roofline --vrc model.vrc --kv-cache q8 --ctx-size 4096");
            println!("  versorc-moe audit module-matrix --vrc model.vrc --skip-cargo-tests");
            println!("Run 'versorc-audit --help' for the complete list of verification stages.");
            true
        }
        "version" => {
            println!("Usage: versorc-moe version\n\nPrints CLI and C-ABI bridge versions.");
            true
        }
        _ => false,
    }
}

fn parse_byte_size(s: &str) -> Option<usize> {
    let lower = s.to_lowercase();
    if lower.ends_with("gb") {
        let val: f64 = lower.trim_end_matches("gb").trim().parse().ok()?;
        Some((val * 1024.0 * 1024.0 * 1024.0) as usize)
    } else if lower.ends_with("mb") {
        let val: f64 = lower.trim_end_matches("mb").trim().parse().ok()?;
        Some((val * 1024.0 * 1024.0) as usize)
    } else {
        lower.parse().ok()
    }
}

fn handle_discover() {
    print_banner();
    println!("\x1b[1m[Versorc AI Hardware & Silicon Discovery]\x1b[0m\n");
    let dispatcher = crate::core::hal::simd::SimdKernelDispatcher::detect();
    println!(
        "  * CPU SIMD Engine:          {} ({:?})",
        dispatcher.isa_name(),
        dispatcher.architecture()
    );
    let mut gov = crate::sys::ThermalHardwareGovernor::new();
    let telem = gov.sample_telemetry();
    println!(
        "  * Silicon Temp:             {:.1} °C (Thermal Headroom: {:.1} °C)",
        telem.cpu_temp_c, telem.thermal_headroom_c
    );
    let vk_available =
        crate::core::hal::vulkan::VulkanMemoryHostImporter::is_vulkan_driver_available();
    println!("  * Vulkan Driver Available:  {}", vk_available);
    let devices = crate::core::hal::vulkan::VulkanMemoryHostImporter::enumerate_devices();
    println!("  * Vulkan Accelerators:      {} detected", devices.len());
    for dev in &devices {
        println!(
            "    - [#{}] {} ({}) - {:?} | Subgroup: {} | HostMem: {}",
            dev.device_index,
            dev.name,
            dev.vendor_name,
            dev.device_type,
            dev.native_subgroup_size,
            dev.supports_external_memory_host
        );
    }
    println!("\n  * Execution Readiness:      AVX2 integer kernels (VPMADDUBSW/VPMADDWD) | Vulkan loader operational\n");
}

fn auto_detect_mixed_cold_override(
    input_path: &str,
    hot_codec: crate::compiler::VrcCodecMode,
) -> Option<(usize, crate::compiler::VrcCodecMode)> {
    if hot_codec != crate::compiler::VrcCodecMode::Clifford4Dp4a {
        return None;
    }
    let gguf = crate::core::gguf::GgufMmapTensorReader::open(input_path).ok()?;
    let arch = gguf.get_string("general.architecture").unwrap_or("llama");
    let n_layers = gguf
        .get_u32_meta(&format!("{}.block_count", arch))
        .or_else(|| gguf.get_u32_meta("llama.block_count"))? as usize;
    let n_experts = gguf
        .get_u32_meta(&format!("{}.expert_count", arch))
        .unwrap_or(0) as usize;
    if n_experts == 0 || n_layers < 2 {
        return None;
    }
    let d_model = gguf
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .or_else(|| gguf.get_u32_meta("llama.embedding_length"))? as usize;
    let d_ff_exp = gguf
        .get_u32_meta(&format!("{}.expert_feed_forward_length", arch))
        .or_else(|| gguf.get_u32_meta(&format!("{}.feed_forward_length", arch)))
        .unwrap_or(d_model as u32) as usize;

    let d_pad = d_model.div_ceil(128) * 128;
    let ff_pad = d_ff_exp.div_ceil(128) * 128;
    let exp_c4_bytes = ((2 * d_ff_exp * (d_pad / 128)) + (d_model * (ff_pad / 128))) * 68;
    let layer_c4_bytes = exp_c4_bytes * n_experts;
    let total_exp_c4_bytes = layer_c4_bytes * n_layers;

    let gpu_vram = crate::tiering::probe_discrete_gpu_vram(0.75)
        .ok()
        .map(|p| p.tier0_budget_bytes as usize)?;
    // Reserve ~900 MiB for dense attention projections, LM head, Q8 KV-cache, and scratchpads.
    let vram_for_experts = gpu_vram.saturating_sub(900 * 1024 * 1024);
    if total_exp_c4_bytes <= vram_for_experts || layer_c4_bytes == 0 {
        return None;
    }
    let hot_layers = (vram_for_experts / layer_c4_bytes).clamp(1, n_layers - 1);
    println!(
        "\x1b[36m[AUTO-STRATA] MoE experts ({:.2} GiB C4) exceed dGPU VRAM budget ({:.2} GiB) -> Mixed Strata: hot C4 L0..{}, cold E8-DP4A (2.25 bpw) L{}..{}\x1b[0m",
        total_exp_c4_bytes as f64 / 1_073_741_824.0,
        vram_for_experts as f64 / 1_073_741_824.0,
        hot_layers,
        hot_layers,
        n_layers
    );
    Some((hot_layers, crate::compiler::VrcCodecMode::E8Dp4a))
}

fn handle_compile(args: &[String]) -> Result<(), String> {
    let input = args
        .iter()
        .position(|a| a == "--input" || a == "-i")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .or_else(|| args.first().filter(|a| !a.starts_with('-')).map(|s| s.as_str()));

    let output = args
        .iter()
        .position(|a| a == "--output" || a == "-o")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let has_hot_ratio = args.iter().any(|a| a == "--hot-ratio");
    let hot_ratio: f32 = args
        .iter()
        .position(|a| a == "--hot-ratio")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);

    if has_hot_ratio && !(0.0..=1.0).contains(&hot_ratio) {
        return Err(format!("--hot-ratio {} must be within [0.0, 1.0]", hot_ratio));
    }

    let profile_name = args
        .iter()
        .position(|a| a == "--profile")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let vram_budget_str = args
        .iter()
        .position(|a| a == "--vram-budget")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let vram_budget_bytes = vram_budget_str.and_then(parse_byte_size);

    let max_layers: Option<usize> = args
        .iter()
        .position(|a| a == "--max-layers")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok());

    let input_path = input.ok_or_else(|| {
        "Missing input GGUF model. Usage: versorc-moe compile <model.gguf> [-o output.vrc]".to_string()
    })?;

    let default_output = if input_path.ends_with(".gguf") {
        input_path.replace(".gguf", ".vrc")
    } else {
        format!("{}.vrc", input_path)
    };
    let output_path = output.unwrap_or(&default_output);

    let explicit_legacy = args.iter().any(|a| a == "--legacy-v4")
        || has_hot_ratio
        || profile_name.is_some()
        || vram_budget_str.is_some()
        || max_layers.is_some();
    let explicit_autonomous = args.iter().any(|a| a == "--autonomous" || a == "--v6");
    if explicit_autonomous && explicit_legacy {
        return Err("Cannot mix --autonomous v6 flags with v4 stratum options (--hot-ratio, --profile, --vram-budget, --max-layers)".to_string());
    }
    let autonomous = explicit_autonomous || !explicit_legacy;

    let codec_arg = args
        .iter()
        .position(|a| a == "--codec")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.to_ascii_lowercase());

    let parsed_codec = if args.iter().any(|a| a == "--e8-dp4a" || a == "--e8")
        || matches!(codec_arg.as_deref(), Some("e8-dp4a" | "e8"))
    {
        crate::compiler::VrcCodecMode::E8Dp4a
    } else if args.iter().any(|a| a == "--clifford4-dp4a" || a == "--c4-dp4a")
        || matches!(
            codec_arg.as_deref(),
            Some("clifford4-dp4a" | "clifford4" | "c4-dp4a" | "dp4a")
        )
    {
        crate::compiler::VrcCodecMode::Clifford4Dp4a
    } else if args.iter().any(|a| a == "--clifford3-g64" || a == "--c3-g64")
        || matches!(
            codec_arg.as_deref(),
            Some("clifford3-g64" | "c3-g64" | "g64")
        )
    {
        crate::compiler::VrcCodecMode::Clifford3G64
    } else if args
        .iter()
        .any(|a| a == "--clifford3" || a == "--3bit" || a == "clifford3")
        || matches!(codec_arg.as_deref(), Some("clifford3" | "3bit"))
    {
        crate::compiler::VrcCodecMode::Clifford3
    } else if matches!(codec_arg.as_deref(), Some("asym64")) {
        crate::compiler::VrcCodecMode::Asym64
    } else if autonomous {
        crate::compiler::VrcCodecMode::Clifford4Dp4a
    } else {
        crate::compiler::VrcCodecMode::Asym64
    };

    let cold_codec_arg = args
        .iter()
        .position(|a| a == "--cold-codec")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.to_ascii_lowercase());
    let cold_from_layer: usize = args
        .iter()
        .position(|a| a == "--cold-from-layer")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let no_auto_strata = args.iter().any(|a| a == "--no-auto-strata");
    let cold_override = match cold_codec_arg.as_deref() {
        Some("e8-dp4a" | "e8") => Some((cold_from_layer, crate::compiler::VrcCodecMode::E8Dp4a)),
        Some("clifford3-g64" | "c3-g64" | "g64") => {
            Some((cold_from_layer, crate::compiler::VrcCodecMode::Clifford3G64))
        }
        Some("clifford4-dp4a" | "clifford4") => {
            Some((cold_from_layer, crate::compiler::VrcCodecMode::Clifford4Dp4a))
        }
        Some("none") => None,
        _ if autonomous && !no_auto_strata && codec_arg.is_none() => {
            auto_detect_mixed_cold_override(input_path, parsed_codec)
        }
        _ => None,
    };

    let versor_seed: u64 = args
        .iter()
        .position(|a| a == "--versor-seed")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).ok()
            } else {
                trimmed.parse::<u64>().ok()
            }
        })
        .unwrap_or(crate::core::vrc::VRC_CLIFFORD3_DEFAULT_SEED);

    if autonomous {
        match parsed_codec {
            crate::compiler::VrcCodecMode::E8Dp4a => {
                println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with Gosset E8-DP4A (2.25 bpw, seed=0x{:016X}, DOP Zero-Copy)...\x1b[0m", versor_seed);
            }
            crate::compiler::VrcCodecMode::Clifford4Dp4a => {
                println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with Clifford4-Sym-DP4A (4.25 bpw, seed=0x{:016X}, DOP Zero-Copy)...\x1b[0m", versor_seed);
            }
            crate::compiler::VrcCodecMode::Clifford3G64 => {
                println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with Clifford3-G64 (3.25 bpw, seed=0x{:016X}, DOP Zero-Copy)...\x1b[0m", versor_seed);
            }
            crate::compiler::VrcCodecMode::Clifford3 => {
                println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with Clifford 3-Bit Codec (4.00 bpw, seed=0x{:016X}, DOP Zero-Copy)...\x1b[0m", versor_seed);
            }
            crate::compiler::VrcCodecMode::Asym64 => {
                println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with VrcAsym64 Codec (4.50 bpw, DOP Zero-Copy)...\x1b[0m");
            }
        }
        VrcCompiler::compile_autonomous_with_mixed_codecs(
            input_path,
            output_path,
            parsed_codec,
            cold_override,
            Some(versor_seed),
        )
        .map_err(|e| format!("Autonomous compilation failed: {}", e))?;
        return Ok(());
    }

    let mut opts = VrcCompilerOptions {
        hot_ratio,
        max_layers,
        vram_budget_bytes,
        ..Default::default()
    };

    if let Some(prof) = profile_name {
        if let Some(topo) =
            crate::compiler::HardwareMemoryTopology::from_profile_name(prof, vram_budget_bytes)
        {
            opts.hardware_topology = Some(topo);
        } else {
            return Err(format!(
                "Unknown profile '{}'. Options: dgpu-laptop, unified-uma, datacenter-hbm",
                prof
            ));
        }
    } else if let Some(budget) = vram_budget_bytes {
        opts.hardware_topology =
            Some(crate::compiler::HardwareMemoryTopology::dgpu_laptop_profile(budget));
    }

    VrcCompiler::compile_from_gguf(input_path, output_path, &opts)
        .map_err(|e| format!("Compilation failed: {}", e))?;
    Ok(())
}

fn resolve_execution_target(
    engine: &VrcRuntimeEngine,
    requested: crate::runtime::DeviceTarget,
) -> crate::sys::ExecutionTarget {
    let on_gpu = engine.int4_gpu_active() || engine.vulkan_executor.is_some();
    if !on_gpu {
        return crate::sys::ExecutionTarget::CpuAvx2;
    }
    if let Some(name) = engine.active_gpu_name() {
        let lower = name.to_ascii_lowercase();
        if lower.contains("amd")
            || lower.contains("radeon")
            || lower.contains("radv")
            || lower.contains("rembrandt")
            || lower.contains("intel")
            || lower.contains("integrated")
        {
            return crate::sys::ExecutionTarget::AmdIgpu;
        }
        if lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("rtx")
            || lower.contains("gtx")
        {
            return crate::sys::ExecutionTarget::NvidiaDgpu;
        }
    }
    match requested {
        crate::runtime::DeviceTarget::Igpu => crate::sys::ExecutionTarget::AmdIgpu,
        crate::runtime::DeviceTarget::Cpu => crate::sys::ExecutionTarget::CpuAvx2,
        _ => crate::sys::ExecutionTarget::NvidiaDgpu,
    }
}

fn handle_inspect(args: &[String]) -> Result<(), String> {
    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .or_else(|| {
            args.iter()
                .find(|a| !a.starts_with('-'))
                .map(|s| s.as_str())
        });

    let (path_buf, companion) = resolver::ModelResolver::resolve_vrc_and_gguf(model_path)?;
    let path = path_buf.to_string_lossy().to_string();

    if path.ends_with(".gguf") {
        let reader = crate::core::gguf::GgufMmapTensorReader::open(&path)
            .map_err(|e| format!("Failed to open GGUF model: {}", e))?;
        let arch = crate::runtime::ModelArchitecture::from_gguf(&reader);
        println!(
            "\x1b[32m[OK] Successfully mapped GGUF model:\x1b[0m {}",
            path
        );
        println!("  Architecture:          {:?}", arch);
        println!("  Version:               {}", reader.version);
        println!("  Alignment:             {} B", reader.alignment);
        println!("  Total Tensors:         {}", reader.tensors.len());
        if let Some(bc) = reader.get_block_count() {
            println!("  Block Count (Layers):  {}", bc);
        }
        if let Some(dim) = reader.get_embedding_length() {
            println!("  Embedding Dim (d_model): {}", dim);
        }
        if let Some(ffn) = reader.get_feed_forward_length() {
            println!("  FFN Hidden Dim (d_ff): {}", ffn);
        }
        if let Some(fai) = reader.get_u32_meta("qwen35.full_attention_interval") {
            println!("  Full Attention Interv: {}", fai);
        }
        return Ok(());
    }

    if let Ok(m6) = crate::core::vrc::VrcAutonomousModel::open(&path) {
        let h = &m6.header;
        let tok = &m6.tokenizer_header;
        let gt = &m6.global_tensors;
        let fmt_name = |f: u32| -> &'static str {
            match f {
                crate::core::vrc::VRC_TENSOR_FORMAT_FP16 => "FP16 (16.0 bpw)",
                crate::core::vrc::VRC_TENSOR_FORMAT_ASYM64 => "VrcAsym64 (4.50 bpw)",
                crate::core::vrc::VRC_TENSOR_FORMAT_CLIFFORD3 => "Clifford3 (4.00 bpw)",
                crate::core::vrc::VRC_TENSOR_FORMAT_CLIFFORD3_G64 => "Clifford3-G64 (3.25 bpw)",
                crate::core::vrc::VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => "Clifford4-Sym-DP4A (4.25 bpw)",
                crate::core::vrc::VRC_TENSOR_FORMAT_E8_DP4A => "Gosset E8-DP4A (2.25 bpw)",
                _ => "Unknown",
            }
        };
        println!(
            "\x1b[32m[OK] Successfully mapped Autonomous .vrc v6 container:\x1b[0m {}",
            path
        );
        println!(
            "  Magic:                 {:?}",
            std::str::from_utf8(&h.magic).unwrap_or("????")
        );
        println!(
            "  Version:               {} (Autonomous DOP Container)",
            h.version
        );
        println!("  Active Codec:          {}", h.codec_display_name());
        if h.is_clifford_rotated() {
            println!(
                "  Versor Seed:           0x{:016X}",
                gt.resolved_versor_seed()
            );
        }
        println!(
            "  Global Formats:        embd={}, output={} (tied={})",
            fmt_name(gt.embd_format),
            fmt_name(gt.output_format),
            gt.output_weight_offset == gt.token_embd_offset
        );
        println!(
            "  Total File Size:       {:.2} MB ({:.2} GB)",
            h.total_file_bytes as f64 / 1_048_576.0,
            h.total_file_bytes as f64 / 1_073_741_824.0
        );
        println!(
            "  Architecture:          Layers={}, d_model={}, n_heads={} (KV={}), head_dim={}",
            h.n_layers, h.d_model, h.n_heads, h.n_kv_heads, h.head_dim
        );
        println!(
            "  FFN Dimensions:        Dense={}, MoE Expert Dim={}",
            h.ffn_hidden_dim, h.moe_expert_dim
        );
        println!(
            "  MoE Topology:          {} routed experts (top-{} active), {} shared experts",
            h.n_experts, h.n_experts_active, h.n_shared_experts
        );
        println!(
            "  RoPE Base / Norm Eps:  freq_base={:.1}, rms_eps={:e}",
            h.rope_freq_base, h.rms_norm_eps
        );
        println!(
            "  Tokenizer:             {} tokens, {} BPE merges, {} bytes pool",
            tok.vocab_size, tok.n_merges, tok.string_pool_bytes
        );
        println!(
            "  Section Offsets:       tok=0x{:X}, global=0x{:X}, layers=0x{:X}, moe=0x{:X}",
            h.tokenizer_offset, h.global_tensors_offset, h.layer_table_offset, h.moe_strata_offset
        );
        println!(
            "  Container Autonomy:    100% Zero Companion GGUF Required (DMA 4096B Page-Aligned)"
        );
        return Ok(());
    }

    match VrcMmapModel::open(&path) {
        Ok(m) => {
            let h = m.header();
            println!(
                "\x1b[32m[OK] Successfully mapped .vrc container:\x1b[0m {}",
                path
            );
            println!(
                "  Magic:                 {:?}",
                std::str::from_utf8(&h.magic).unwrap_or("????")
            );
            println!("  Version:               {}", h.version);
            println!("  d_model:               {}", h.d_model);
            println!("  intermediate_size:     {}", h.intermediate_size);
            println!("  Total Layers:          {}", h.total_layers);
            println!("  Hot Ratio (VRAM):      {:.1}%", h.hot_ratio * 100.0);
            println!("  IIR Lambda:            {:.2}", h.iir_lambda);
            println!("  Cluster Size:          {}", h.cluster_size);
            println!("  Quant Mode:            {}", h.quant_mode);
            println!(
                "  Layer Table Offset:    {} B (align 64: {})",
                h.layer_table_offset,
                h.layer_table_offset % 64 == 0
            );
            println!(
                "  Data Payload Offset:   {} B (align 64: {})",
                h.data_payload_offset,
                h.data_payload_offset % 64 == 0
            );

            if let Some(comp_path) = companion {
                if let Ok(reader) =
                    crate::core::gguf::GgufMmapTensorReader::open(&comp_path.to_string_lossy())
                {
                    let arch = crate::runtime::ModelArchitecture::from_gguf(&reader);
                    println!("  Architecture Family:   {:?}", arch);
                    if let Some(fai) = reader.get_u32_meta("qwen35.full_attention_interval") {
                        println!("  Hybrid Sequence Mode:  Full Attention every {} layers (Gated DeltaNet SSM interleaved)", fai);
                    }
                }
            }

            if m.is_moe() {
                println!("  Architecture:          Mixture of Experts (VRC v5 MoE)");
                println!("  Expert Codec:          VrcAsym64 (4.50 bpw, 36 bytes/block, 4096B page-aligned)");
                println!("\n  MoE Layer Index Inspection (First 5 layers):");
                let display_count = m.total_layers().min(5);
                for l in 0..display_count {
                    if let Some(lh) = m.moe_layer_header(l) {
                        let exp0_str = if let Some(e0) = m.moe_expert_entry(l, 0) {
                            format!(
                                "e0_payload={} B, align_4096={}",
                                e0.cold_payload_bytes,
                                e0.cold_payload_offset % 4096 == 0
                            )
                        } else {
                            "leading_dense=true".to_string()
                        };
                        println!("    Layer {:>2}: n_experts={}, top_k={}, d_ff_exp={}, router_bytes={} B, shexp_bytes={} B, {}",
                            l, lh.n_experts, lh.top_k, lh.d_ff_exp,
                            lh.router_bytes, lh.shexp_bytes, exp0_str);
                    }
                }
            } else {
                println!("\n  Layer Index Inspection (First 5 layers):");
                let display_count = m.total_layers().min(5);
                for l in 0..display_count {
                    if let Some(entry) = m.layer_entry(l) {
                        println!("    Layer {:>2}: hot_neurons={}, cold_clusters={}, hot_bytes={} B, ridge_bytes={} B, cold_bytes={} B",
                            entry.layer_idx, entry.hot_neurons_count, entry.cold_clusters_count,
                            entry.hot_block_bytes, entry.w_ridge_bytes, entry.cold_payload_bytes);
                    }
                }
            }
            Ok(())
        }
        Err(e) => Err(format!("Failed to open .vrc model: {}", e)),
    }
}

fn handle_bench(args: &[String]) -> Result<(), String> {
    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let tokens: usize = args
        .iter()
        .position(|a| a == "--tokens" || a == "-t")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);

    let device_arg = args
        .iter()
        .position(|a| a == "--device" || a == "-d")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .unwrap_or("cpu");

    let mut gov = crate::sys::ThermalHardwareGovernor::new();
    let _initial_telemetry = gov.sample_telemetry();

    let (path_buf, _) = resolver::ModelResolver::resolve_vrc_and_gguf(model_path)?;
    let path = path_buf.to_string_lossy().to_string();

    if let Ok(_m) = crate::core::vrc::VrcAutonomousModel::open(&path) {
        let mut model =
            crate::runtime::deepseek::DeepSeekModel::open_autonomous(&path, 512, true)
                .map_err(|e| format!("Failed to open autonomous .vrc v6 model: {}", e))?;
        println!("── Benchmarking Autonomous .vrc v6 Model: {} ──", path);
        let mut latencies = Vec::new();
        let _ = model.forward(1, 0);
        for pos in 1..=tokens {
            let t0 = std::time::Instant::now();
            let _ = model.forward(100 + pos as u32, pos);
            latencies.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        latencies.sort_by(f64::total_cmp);
        let median_ms = latencies[latencies.len() / 2];
        println!("  Tokens evaluated: {}", tokens);
        println!("  Median forward latency: {:.2} ms/tok", median_ms);
        println!("  Throughput: {:.1} tokens/sec", 1000.0 / median_ms);
        return Ok(());
    }

    if let Ok(m) = VrcMmapModel::open(&path) {
        if m.is_moe() {
            bench_moe_vrc(&m, tokens, gov);
            return Ok(());
        }
    }

    let mut engine = VrcRuntimeEngine::open(&path)
        .map_err(|e| format!("Failed to open engine: {}", e))?;

    let device_target = crate::runtime::DeviceTarget::from_str(device_arg)?;
    engine
        .set_device_target(device_target)
        .map_err(|e| format!("Failed to bind device target: {}", e))?;
    let target = resolve_execution_target(&engine, device_target);

    match engine.active_gpu_name() {
        Some(name) => println!(
            "  \x1b[32m[GPU] Active device:\x1b[0m {} ({})",
            name,
            if engine.int4_gpu_active() {
                "INT4 hot stratum"
            } else {
                "FP16 hot stratum"
            }
        ),
        None => println!("  \x1b[33m[CPU] Active device:\x1b[0m AVX2 fallback"),
    }

    let d_model = engine.d_model();
    let total_layers = engine.total_layers();
    println!(
        "\x1b[32m[OK] Engine loaded: L={}, d_model={}. Benchmarking {} tokens on {}...\x1b[0m",
        total_layers, d_model, tokens, target
    );

    // Unit-norm activation vector S^{d-1} reflecting real post-RMSNorm state distribution
    let mut activation_input = vec![0.0f32; d_model];
    let inv_sqrt = 1.0f32 / (d_model as f32).sqrt();
    for (idx, val) in activation_input.iter_mut().enumerate() {
        *val = (((idx * 17 + 1) % 31) as f32 / 15.5 - 1.0) * inv_sqrt;
    }
    let mut layer_output = vec![0.0f32; d_model];

    let t_start = Instant::now();
    for i in 0..tokens {
        if i % 32 == 0 {
            gov.touch_keep_alive();
        }
        #[allow(clippy::needless_range_loop)]
        for l in 0..total_layers {
            let _ = engine.forward_layer(l, &activation_input, &mut layer_output);
        }
    }
    let elapsed = t_start.elapsed();
    let total_forward_calls = tokens * total_layers;
    let us_per_layer = elapsed.as_micros() as f64 / total_forward_calls as f64;
    let tok_per_sec = tokens as f64 / elapsed.as_secs_f64();
    let final_telemetry = gov.sample_telemetry();

    println!("  * Execution Target:    {}", target);
    println!(
        "  * Total Time:          {:.3} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    println!("  * Latency per Layer:   {:.2} µs", us_per_layer);
    println!(
        "  * Throughput:          {:.1} tokens/sec (full model FFN)",
        tok_per_sec
    );
    println!(
        "  * Thermal Telemetry:   CPU {:.1} °C | Headroom: {:.1} °C | Cross-Risk: {}",
        final_telemetry.cpu_temp_c,
        final_telemetry.thermal_headroom_c,
        final_telemetry.cross_throttling_risk
    );
    Ok(())
}

fn handle_profile(args: &[String]) -> Result<(), String> {
    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let tokens: usize = args
        .iter()
        .position(|a| a == "--tokens" || a == "-t")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let device_arg = args
        .iter()
        .position(|a| a == "--device" || a == "-d")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .unwrap_or("cpu");

    let mut gov = crate::sys::ThermalHardwareGovernor::new();
    let _initial_telemetry = gov.sample_telemetry();

    let (path_buf, _) = resolver::ModelResolver::resolve_vrc_and_gguf(model_path)?;
    let path = path_buf.to_string_lossy().to_string();

    if let Ok(_m) = crate::core::vrc::VrcAutonomousModel::open(&path) {
        let mut model =
            crate::runtime::deepseek::DeepSeekModel::open_autonomous(&path, 512, true)
                .map_err(|e| format!("Failed to open autonomous .vrc v6 model: {}", e))?;
        println!("── Benchmarking Autonomous .vrc v6 Model: {} ──", path);
        let mut latencies = Vec::new();
        let _ = model.forward(1, 0);
        for pos in 1..=tokens {
            let t0 = std::time::Instant::now();
            let _ = model.forward(100 + pos as u32, pos);
            latencies.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        latencies.sort_by(f64::total_cmp);
        let median_ms = latencies[latencies.len() / 2];
        println!("  Tokens evaluated: {}", tokens);
        println!("  Median forward latency: {:.2} ms/tok", median_ms);
        println!("  Throughput: {:.1} tokens/sec", 1000.0 / median_ms);
        return Ok(());
    }

    if let Ok(m) = VrcMmapModel::open(&path) {
        if m.is_moe() {
            profile_moe_vrc(&m, tokens, gov);
            return Ok(());
        }
    }

    let mut engine = VrcRuntimeEngine::open(&path)
        .map_err(|e| format!("Failed to open engine: {}", e))?;

    let target = match device_arg.to_lowercase().as_str() {
        "cpu" => {
            let _ = engine.set_vulkan_preference(None);
            crate::sys::ExecutionTarget::CpuAvx2
        }
        "igpu" => {
            engine
                .set_vulkan_preference(Some(false))
                .map_err(|e| format!("Failed to bind iGPU Vulkan pipeline: {}", e))?;
            crate::sys::ExecutionTarget::AmdIgpu
        }
        "dgpu" => {
            engine
                .set_vulkan_preference(Some(true))
                .map_err(|e| format!("Failed to bind dGPU Vulkan pipeline: {}", e))?;
            crate::sys::ExecutionTarget::NvidiaDgpu
        }
        "auto" => resolve_execution_target(&engine, crate::runtime::DeviceTarget::Auto),
        other => {
            return Err(format!(
                "Unknown device target '{}'. Valid options: cpu, igpu, dgpu, auto",
                other
            ));
        }
    };

    if let Some(ref vk) = engine.vulkan_executor {
        println!(
            "  \x1b[32m* Active Vulkan GPU:\x1b[0m {} (Wave{})",
            vk.device_name, vk.subgroup_size
        );
    }

    let d_model = engine.d_model();
    let total_layers = engine.total_layers();
    println!(
        "\x1b[32m[OK] Engine loaded: L={}, d_model={}. Profiling on {} ({} tokens)...\x1b[0m\n",
        total_layers, d_model, target, tokens
    );

    let mut activation_input = vec![0.0f32; d_model];
    let inv_sqrt = 1.0f32 / (d_model as f32).sqrt();
    for (idx, val) in activation_input.iter_mut().enumerate() {
        *val = (((idx * 17 + 1) % 31) as f32 / 15.5 - 1.0) * inv_sqrt;
    }
    let mut layer_output = vec![0.0f32; d_model];

    let mut layer_breakdowns = vec![crate::runtime::LayerTimingBreakdown::default(); total_layers];

    // Warm-up pass
    for l in 0..total_layers {
        let _ = engine.forward_layer(l, &activation_input, &mut layer_output);
    }

    for _ in 0..tokens {
        for (l, acc) in layer_breakdowns.iter_mut().enumerate().take(total_layers) {
            if let Ok(b) = engine.forward_layer_profiled(l, &activation_input, &mut layer_output) {
                acc.ridge_score_us += b.ridge_score_us;
                acc.lookahead_prefetch_us += b.lookahead_prefetch_us;
                acc.hot_projection_us += b.hot_projection_us;
                acc.cold_projection_us += b.cold_projection_us;
                acc.total_us += b.total_us;
            }
        }
    }

    println!(
        "+-------+--------------+---------------+--------------+---------------+--------------+"
    );
    println!(
        "| Layer | W_ridge (µs) | Lookahead(µs) | Hot Proj(µs) | Cold Proj(µs) |  Total (µs)  |"
    );
    println!(
        "+-------+--------------+---------------+--------------+---------------+--------------+"
    );

    let mut sum_r = 0.0;
    let mut sum_la = 0.0;
    let mut sum_hot = 0.0;
    let mut sum_cold = 0.0;
    let mut sum_total = 0.0;

    for (l, b) in layer_breakdowns.iter().enumerate().take(total_layers) {
        let r = b.ridge_score_us / tokens as f64;
        let la = b.lookahead_prefetch_us / tokens as f64;
        let hot = b.hot_projection_us / tokens as f64;
        let cold = b.cold_projection_us / tokens as f64;
        let tot = b.total_us / tokens as f64;

        sum_r += r;
        sum_la += la;
        sum_hot += hot;
        sum_cold += cold;
        sum_total += tot;

        println!(
            "| {:>5} | {:>12.2} | {:>13.2} | {:>12.2} | {:>13.2} | {:>12.2} |",
            l, r, la, hot, cold, tot
        );
    }
    println!(
        "+-------+--------------+---------------+--------------+---------------+--------------+"
    );
    let mean_r = sum_r / total_layers as f64;
    let mean_la = sum_la / total_layers as f64;
    let mean_hot = sum_hot / total_layers as f64;
    let mean_cold = sum_cold / total_layers as f64;
    let mean_total = sum_total / total_layers as f64;
    println!(
        "|  MEAN | {:>12.2} | {:>13.2} | {:>12.2} | {:>13.2} | {:>12.2} |",
        mean_r, mean_la, mean_hot, mean_cold, mean_total
    );
    println!(
        "+-------+--------------+---------------+--------------+---------------+--------------+"
    );

    let tok_per_sec = 1_000_000.0 / sum_total;
    let final_telemetry = gov.sample_telemetry();
    println!(
        "\n  * Effective Full FFN Pass Latency: {:.2} ms",
        sum_total / 1000.0
    );
    println!(
        "  * Sustained FFN Inference Speed:   {:.1} tokens/sec",
        tok_per_sec
    );
    println!(
        "  * Thermal Telemetry:               CPU {:.1} °C | Headroom: {:.1} °C | Target: {}\n",
        final_telemetry.cpu_temp_c, final_telemetry.thermal_headroom_c, target
    );
    Ok(())
}

fn bench_moe_vrc(m: &VrcMmapModel, tokens: usize, mut gov: crate::sys::ThermalHardwareGovernor) {
    let total_layers = m.total_layers();
    let d_model = m.header().d_model as usize;
    println!("\x1b[32m[OK] MoE Engine loaded: L={}, d_model={}. Benchmarking {} tokens on CPU AVX2...\x1b[0m",
        total_layers, d_model, tokens);

    let mut activation_input = vec![0.0f32; d_model];
    let inv_sqrt = 1.0f32 / (d_model as f32).sqrt();
    for (idx, val) in activation_input.iter_mut().enumerate() {
        *val = (((idx * 17 + 1) % 31) as f32 / 15.5 - 1.0) * inv_sqrt;
    }
    let mut layer_output = vec![0.0f32; d_model];

    let t_start = Instant::now();
    for i in 0..tokens {
        if i % 32 == 0 {
            gov.touch_keep_alive();
        }
        #[allow(clippy::needless_range_loop)]
        for l in 0..total_layers {
            if let Some(layer) = m.moe_layer_header(l) {
                let h_sums = crate::core::gguf::block_sums(&activation_input);
                if layer.n_experts == 0 {
                    if let Some(shexp) = m.moe_shexp_bytes(l) {
                        let n_ff = layer.d_ff_exp as usize;
                        let g_stride = (d_model / 64) * 36;
                        let g_len = n_ff * g_stride;
                        let u_len = g_len;
                        let d_stride = (n_ff / 64) * 36;
                        let d_len = d_model * d_stride;
                        if shexp.len() >= g_len + u_len + d_len {
                            let mut gate = vec![0.0f32; n_ff];
                            let mut up = vec![0.0f32; n_ff];
                            crate::core::gguf::matvec_asym64(
                                &shexp[0..g_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut gate,
                            );
                            crate::core::gguf::matvec_asym64(
                                &shexp[g_len..g_len + u_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut up,
                            );
                            let mut act = vec![0.0f32; n_ff];
                            for idx in 0..n_ff {
                                let g = gate[idx];
                                act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                            }
                            let act_sums = crate::core::gguf::block_sums(&act);
                            layer_output.fill(0.0);
                            crate::core::gguf::matvec_asym64(
                                &shexp[g_len + u_len..g_len + u_len + d_len],
                                d_model,
                                n_ff,
                                &act,
                                &act_sums,
                                &mut layer_output,
                            );
                        }
                    }
                } else {
                    let n_exp = layer.n_experts as usize;
                    let k = layer.top_k as usize;
                    let selected = if let Some(r_bytes) = m.moe_router_bytes(l) {
                        if !r_bytes.is_empty() {
                            let router: &[f32] = unsafe {
                                std::slice::from_raw_parts(
                                    r_bytes.as_ptr() as *const f32,
                                    n_exp * d_model,
                                )
                            };
                            crate::runtime::deepseek::route_topk_raw(
                                router,
                                n_exp,
                                d_model,
                                &activation_input,
                                k,
                            )
                            .unwrap_or_default()
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    };

                    if let Some(shexp) = m.moe_shexp_bytes(l) {
                        if !shexp.is_empty() {
                            let n_ff = layer.d_ff_exp as usize;
                            let g_stride = (d_model / 64) * 36;
                            let g_len = n_ff * g_stride;
                            let u_len = g_len;
                            let d_stride = (n_ff / 64) * 36;
                            let d_len = d_model * d_stride;
                            if shexp.len() >= g_len + u_len + d_len {
                                let mut gate = vec![0.0f32; n_ff];
                                let mut up = vec![0.0f32; n_ff];
                                crate::core::gguf::matvec_asym64(
                                    &shexp[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                crate::core::gguf::matvec_asym64(
                                    &shexp[g_len..g_len + u_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut up,
                                );
                                let mut act = vec![0.0f32; n_ff];
                                for idx in 0..n_ff {
                                    let g = gate[idx];
                                    act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                                }
                                let act_sums = crate::core::gguf::block_sums(&act);
                                layer_output.fill(0.0);
                                crate::core::gguf::matvec_asym64(
                                    &shexp[g_len + u_len..g_len + u_len + d_len],
                                    d_model,
                                    n_ff,
                                    &act,
                                    &act_sums,
                                    &mut layer_output,
                                );
                            }
                        }
                    }

                    let n_ff = layer.d_ff_exp as usize;
                    for (exp, w) in selected {
                        if let Some(e_entry) = m.moe_expert_entry(l, exp) {
                            if let Some(e_bytes) = m.moe_expert_bytes(l, exp) {
                                let g_len = e_entry.gate_bytes as usize;
                                let u_len = e_entry.up_bytes as usize;
                                let d_len = e_entry.down_bytes as usize;
                                let mut gate = vec![0.0f32; n_ff];
                                let mut up = vec![0.0f32; n_ff];
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[g_len..g_len + u_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut up,
                                );
                                let mut act = vec![0.0f32; n_ff];
                                for idx in 0..n_ff {
                                    let g = gate[idx];
                                    act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                                }
                                let act_sums = crate::core::gguf::block_sums(&act);
                                let mut exp_out = vec![0.0f32; d_model];
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[g_len + u_len..g_len + u_len + d_len],
                                    d_model,
                                    n_ff,
                                    &act,
                                    &act_sums,
                                    &mut exp_out,
                                );
                                for idx in 0..d_model {
                                    layer_output[idx] += w * exp_out[idx];
                                }
                            }
                        }
                    }
                }
                for idx in 0..d_model {
                    activation_input[idx] += layer_output[idx];
                }
            }
        }
    }
    let elapsed = t_start.elapsed();
    let total_forward_calls = tokens * total_layers;
    let us_per_layer = elapsed.as_micros() as f64 / total_forward_calls as f64;
    let tok_per_sec = tokens as f64 / elapsed.as_secs_f64();
    let final_telemetry = gov.sample_telemetry();

    println!("  * Execution Target:    CPU AVX2 + Rayon (VrcAsym64 Fused)");
    println!(
        "  * Total Time:          {:.3} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "  * Latency per Layer:   {:.2} µs (Real MoE FFN compute)",
        us_per_layer
    );
    println!(
        "  * Throughput:          {:.1} tokens/sec (full model MoE FFN)",
        tok_per_sec
    );
    println!(
        "  * Thermal Telemetry:   CPU {:.1} °C | Headroom: {:.1} °C",
        final_telemetry.cpu_temp_c, final_telemetry.thermal_headroom_c
    );
}

#[derive(Default, Clone)]
struct MoeLayerProfile {
    router_us: f64,
    shexp_us: f64,
    routed_us: f64,
    total_us: f64,
}

fn profile_moe_vrc(m: &VrcMmapModel, tokens: usize, mut gov: crate::sys::ThermalHardwareGovernor) {
    let total_layers = m.total_layers();
    let d_model = m.header().d_model as usize;
    println!("\x1b[32m[OK] MoE Engine loaded: L={}, d_model={}. Profiling on CPU AVX2 ({} tokens)...\x1b[0m\n",
        total_layers, d_model, tokens);

    let mut activation_input = vec![0.0f32; d_model];
    let inv_sqrt = 1.0f32 / (d_model as f32).sqrt();
    for (idx, val) in activation_input.iter_mut().enumerate() {
        *val = (((idx * 17 + 1) % 31) as f32 / 15.5 - 1.0) * inv_sqrt;
    }
    let mut layer_output = vec![0.0f32; d_model];
    let mut breakdowns = vec![MoeLayerProfile::default(); total_layers];

    for _ in 0..tokens {
        #[allow(clippy::needless_range_loop)]
        for l in 0..total_layers {
            if let Some(layer) = m.moe_layer_header(l) {
                let h_sums = crate::core::gguf::block_sums(&activation_input);
                let t_layer_start = Instant::now();
                if layer.n_experts == 0 {
                    // Dense FFN layer
                    let t_shexp_start = Instant::now();
                    if let Some(shexp) = m.moe_shexp_bytes(l) {
                        let n_ff = layer.d_ff_exp as usize;
                        let g_stride = (d_model / 64) * 36;
                        let g_len = n_ff * g_stride;
                        let u_len = g_len;
                        let d_stride = (n_ff / 64) * 36;
                        let d_len = d_model * d_stride;
                        if shexp.len() >= g_len + u_len + d_len {
                            let mut gate = vec![0.0f32; n_ff];
                            let mut up = vec![0.0f32; n_ff];
                            crate::core::gguf::matvec_asym64(
                                &shexp[0..g_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut gate,
                            );
                            crate::core::gguf::matvec_asym64(
                                &shexp[g_len..g_len + u_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut up,
                            );
                            let mut act = vec![0.0f32; n_ff];
                            for idx in 0..n_ff {
                                let g = gate[idx];
                                act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                            }
                            let act_sums = crate::core::gguf::block_sums(&act);
                            layer_output.fill(0.0);
                            crate::core::gguf::matvec_asym64(
                                &shexp[g_len + u_len..g_len + u_len + d_len],
                                d_model,
                                n_ff,
                                &act,
                                &act_sums,
                                &mut layer_output,
                            );
                        }
                    }
                    let shexp_el = t_shexp_start.elapsed().as_secs_f64() * 1_000_000.0;
                    breakdowns[l].shexp_us += shexp_el;
                    breakdowns[l].total_us += t_layer_start.elapsed().as_secs_f64() * 1_000_000.0;
                } else {
                    let n_exp = layer.n_experts as usize;
                    let k = layer.top_k as usize;
                    let t_r_start = Instant::now();
                    let selected = if let Some(r_bytes) = m.moe_router_bytes(l) {
                        if !r_bytes.is_empty() {
                            let router: &[f32] = unsafe {
                                std::slice::from_raw_parts(
                                    r_bytes.as_ptr() as *const f32,
                                    n_exp * d_model,
                                )
                            };
                            crate::runtime::deepseek::route_topk_raw(
                                router,
                                n_exp,
                                d_model,
                                &activation_input,
                                k,
                            )
                            .unwrap_or_default()
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    };
                    let r_el = t_r_start.elapsed().as_secs_f64() * 1_000_000.0;
                    breakdowns[l].router_us += r_el;

                    let t_sh_start = Instant::now();
                    if let Some(shexp) = m.moe_shexp_bytes(l) {
                        if !shexp.is_empty() {
                            let n_ff = layer.d_ff_exp as usize;
                            let g_stride = (d_model / 64) * 36;
                            let g_len = n_ff * g_stride;
                            let u_len = g_len;
                            let d_stride = (n_ff / 64) * 36;
                            let d_len = d_model * d_stride;
                            if shexp.len() >= g_len + u_len + d_len {
                                let mut gate = vec![0.0f32; n_ff];
                                let mut up = vec![0.0f32; n_ff];
                                crate::core::gguf::matvec_asym64(
                                    &shexp[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                crate::core::gguf::matvec_asym64(
                                    &shexp[g_len..g_len + u_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut up,
                                );
                                let mut act = vec![0.0f32; n_ff];
                                for idx in 0..n_ff {
                                    let g = gate[idx];
                                    act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                                }
                                let act_sums = crate::core::gguf::block_sums(&act);
                                layer_output.fill(0.0);
                                crate::core::gguf::matvec_asym64(
                                    &shexp[g_len + u_len..g_len + u_len + d_len],
                                    d_model,
                                    n_ff,
                                    &act,
                                    &act_sums,
                                    &mut layer_output,
                                );
                            }
                        }
                    }
                    let sh_el = t_sh_start.elapsed().as_secs_f64() * 1_000_000.0;
                    breakdowns[l].shexp_us += sh_el;

                    let t_rt_start = Instant::now();
                    let n_ff = layer.d_ff_exp as usize;
                    for (exp, w) in selected {
                        if let Some(e_entry) = m.moe_expert_entry(l, exp) {
                            if let Some(e_bytes) = m.moe_expert_bytes(l, exp) {
                                let g_len = e_entry.gate_bytes as usize;
                                let u_len = e_entry.up_bytes as usize;
                                let d_len = e_entry.down_bytes as usize;
                                let mut gate = vec![0.0f32; n_ff];
                                let mut up = vec![0.0f32; n_ff];
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[g_len..g_len + u_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut up,
                                );
                                let mut act = vec![0.0f32; n_ff];
                                for idx in 0..n_ff {
                                    let g = gate[idx];
                                    act[idx] = (g / (1.0 + (-g).exp())) * up[idx];
                                }
                                let act_sums = crate::core::gguf::block_sums(&act);
                                let mut exp_out = vec![0.0f32; d_model];
                                crate::core::gguf::matvec_asym64(
                                    &e_bytes[g_len + u_len..g_len + u_len + d_len],
                                    d_model,
                                    n_ff,
                                    &act,
                                    &act_sums,
                                    &mut exp_out,
                                );
                                for idx in 0..d_model {
                                    layer_output[idx] += w * exp_out[idx];
                                }
                            }
                        }
                    }
                    let rt_el = t_rt_start.elapsed().as_secs_f64() * 1_000_000.0;
                    breakdowns[l].routed_us += rt_el;
                    breakdowns[l].total_us += t_layer_start.elapsed().as_secs_f64() * 1_000_000.0;
                }
                for idx in 0..d_model {
                    activation_input[idx] += layer_output[idx];
                }
            }
        }
    }

    println!("+-------+--------------+---------------+-------------------+----------------+");
    println!("| Layer |  Router (µs) | Shared Exp(µs)| Routed Top-K (µs) | Total FFN (µs) |");
    println!("+-------+--------------+---------------+-------------------+----------------+");

    let mut sum_r = 0.0;
    let mut sum_sh = 0.0;
    let mut sum_rt = 0.0;
    let mut sum_tot = 0.0;

    for (l, b) in breakdowns.iter().enumerate().take(total_layers) {
        let r = b.router_us / tokens as f64;
        let sh = b.shexp_us / tokens as f64;
        let rt = b.routed_us / tokens as f64;
        let tot = b.total_us / tokens as f64;

        sum_r += r;
        sum_sh += sh;
        sum_rt += rt;
        sum_tot += tot;

        println!(
            "| {:>5} | {:>12.2} | {:>13.2} | {:>17.2} | {:>14.2} |",
            l, r, sh, rt, tot
        );
    }
    println!("+-------+--------------+---------------+-------------------+----------------+");
    let mean_r = sum_r / total_layers as f64;
    let mean_sh = sum_sh / total_layers as f64;
    let mean_rt = sum_rt / total_layers as f64;
    let mean_tot = sum_tot / total_layers as f64;
    println!(
        "|  MEAN | {:>12.2} | {:>13.2} | {:>17.2} | {:>14.2} |",
        mean_r, mean_sh, mean_rt, mean_tot
    );
    println!("+-------+--------------+---------------+-------------------+----------------+");

    let tok_per_sec = 1_000_000.0 / sum_tot;
    let final_telemetry = gov.sample_telemetry();
    println!(
        "\n  * Effective Full MoE FFN Pass Latency: {:.2} ms",
        sum_tot / 1000.0
    );
    println!(
        "  * Sustained MoE FFN Inference Speed:   {:.1} tokens/sec",
        tok_per_sec
    );
    println!("  * Thermal Telemetry:                   CPU {:.1} °C | Headroom: {:.1} °C | Target: CPU AVX2 + Rayon\n",
        final_telemetry.cpu_temp_c, final_telemetry.thermal_headroom_c);
}

fn handle_thermal() {
    print_banner();
    let mut gov = crate::sys::ThermalHardwareGovernor::new();
    println!("{}\n", gov.format_telemetry_report());
}

fn handle_models() {
    print_banner();
    println!("[Versorc AI Algorithmic Model Store Discovery]\n");
    let models = resolver::ModelResolver::scan_all_models();
    if models.is_empty() {
        println!("No models found in scanned stores.");
        println!("Checked stores:");
        for (p, label) in resolver::ModelResolver::search_directories() {
            println!("  - {}: {}", label, p.display());
        }
        return;
    }

    println!(
        "{:<45} {:<15} {:>10}  {:<25}",
        "MODEL NAME", "FORMAT", "SIZE", "STORE LOCATION"
    );
    println!("{:-<45} {:-<15} {:-<10}  {:-<25}", "", "", "", "");
    for m in &models {
        let fmt_str = match m.format {
            resolver::ModelFormat::Vrc => "\x1b[32m.vrc (Fast)\x1b[0m",
            resolver::ModelFormat::Gguf => "\x1b[36m.gguf\x1b[0m",
            resolver::ModelFormat::Unknown(ref u) => u.as_str(),
        };
        let size_str = format_bytes(m.size_bytes);
        println!(
            "{:<45} {:<24} {:>10}  {:<25}",
            m.name, fmt_str, size_str, m.store_source
        );
    }
    println!(
        "\nAlgorithmic Resolution: You can run, bench, or serve any model without absolute paths:"
    );
    println!("  versorc-moe chat --model Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf");
    println!("  versorc-moe serve --model Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf");
    println!("  versorc-moe audit --model Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf\n");
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn handle_session(args: &[String]) {
    let model = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .unwrap_or("qwen2.5-coder-1.5b");

    let port = args
        .iter()
        .position(|a| a == "--port" || a == "-p")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .unwrap_or("11434");

    println!("\x1b[32m[INIT] Launching VersorC Contiguous Workspace Session with Hooks...\x1b[0m");
    let status = std::process::Command::new("bash")
        .arg("./run_terminal_session.sh")
        .arg(model)
        .arg(port)
        .status();

    if let Err(e) = status {
        eprintln!(
            "\x1b[31m[ERROR] Failed to execute session orchestrator: {}\x1b[0m",
            e
        );
    }
}

fn handle_worker(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: versorc-moe worker --model <path.gguf|.vrc> [--bind <addr:port>]");
        println!();
        println!("Options:");
        println!("  --model, -m <path>        Path to MoE GGUF or autonomous .vrc v6 model");
        println!("  --bind,  -b <addr:port>   TCP listen address (default: 0.0.0.0:8089)");
        println!("  --help,  -h               Show this help message");
        println!();
        println!("Note: Standalone builds run single-node multi-tier execution (dGPU + iGPU + CPU + NVMe).");
        println!("      Multi-node P2P worker transport requires an external distributed transport backend.");
        return Ok(());
    }
    Err(
        "Remote P2P worker transport is unavailable in single-node standalone builds. Use 'versorc-moe serve' or 'versorc-moe tui' for local multi-tier inference."
            .to_string(),
    )
}

fn handle_audit(args: &[String]) -> Result<(), String> {
    let current_exe = std::env::current_exe().ok();
    let audit_bin = current_exe
        .as_ref()
        .and_then(|p| p.parent())
        .map(|dir| dir.join("versorc-audit"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| std::path::PathBuf::from("versorc-audit"));

    let mut cmd = std::process::Command::new(audit_bin);
    if args.is_empty() {
        cmd.arg("qwen3next");
    } else {
        cmd.args(args);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to execute versorc-audit: {}", e))?;
    if !status.success() {
        return Err(format!(
            "versorc-audit exited with status {}",
            status.code().unwrap_or(1)
        ));
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    // Enforce hardware safety limits (max 8 threads, SCHED_BATCH, nice+10) to prevent thermal runaway
    let _safe_workers = crate::tiering::init_hardware_safety_global_pool(None);

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    let subcmd = args[1].as_str();
    let sub_args = &args[2..];

    if subcmd == "help" {
        if let Some(target) = sub_args.first() {
            if print_subcommand_help(target) {
                return Ok(());
            }
        }
        print_usage();
        return Ok(());
    }

    if matches!(subcmd, "--help" | "-h") {
        print_usage();
        return Ok(());
    }

    if subcmd != "harness"
        && subcmd != "worker"
        && subcmd != "agent"
        && sub_args.iter().any(|a| a == "--help" || a == "-h")
        && print_subcommand_help(subcmd)
    {
        return Ok(());
    }

    match subcmd {
        "pull" => hub::handle_pull(sub_args),
        "run" => hub::handle_run(sub_args),
        "worker" => handle_worker(sub_args),
        "models" | "list" => {
            handle_models();
            Ok(())
        }
        "discover" => {
            handle_discover();
            Ok(())
        }
        "compile" => handle_compile(sub_args),
        "inspect" => handle_inspect(sub_args),
        "bench" => handle_bench(sub_args),
        "profile" => handle_profile(sub_args),
        "agent" => agent::handle_agent(sub_args),
        "tui" => {
            dop_tui::handle_tui(sub_args);
            Ok(())
        }
        "chat" => chat::handle_chat(sub_args),
        "serve" => serve::handle_serve(sub_args),
        "harness" => harness::handle_harness(sub_args),
        "audit" => handle_audit(sub_args),
        "session" => {
            handle_session(sub_args);
            Ok(())
        }
        "thermal" => {
            handle_thermal();
            Ok(())
        }
        "version" => {
            println!("versorc-moe v{}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other if hub::is_curated_alias(other) => hub::handle_run(&args[1..]),
        other => {
            print_usage();
            Err(format!("Unknown subcommand '{}'", other))
        }
    }
}
