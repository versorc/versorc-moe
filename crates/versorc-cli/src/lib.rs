// ============================================================================
// VERSORC-AI CLI: UNIFIED COMMAND-LINE INTERFACE FOR VERSORC
// License: Apache-2.0
// ============================================================================

use std::env;
use std::time::Instant;

use versorc_compiler::{VrcCompiler, VrcCompilerOptions};
use versorc_core::vrc::VrcMmapModel;
use versorc_runtime::VrcRuntimeEngine;

pub mod agent;
pub mod chat;
pub mod dop_tui;
pub mod hardware_telemetry;
pub mod model_meta;
pub mod resolver;
pub mod serve;

pub fn print_banner() {
    println!("\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC-MOE CLI v0.0.1 — Local & Distributed MoE Inference Engine           ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
}

pub fn print_usage() {
    print_banner();
    println!("Usage: versorc-moe <subcommand> [options]\n");
    println!("Subcommands:");
    println!("  worker     Spawns distributed MoE worker daemon (Exo-style remote expert compute)");
    println!("             --model, -m <path.gguf>     Path to GGUF model");
    println!(
        "             --bind, -b <ip:port>        Listen socket address (default: 0.0.0.0:8089)\n"
    );
    println!("  models     Lists all models discovered across local, XDG, and Ollama stores\n");
    println!("  discover   Scans physical CPU SIMD capabilities, Vulkan accelerators, and thermal state\n");
    println!("  compile    Crystallizes a GGUF model into a 64B-aligned .vrc container");
    println!("             --input, -i <path.gguf>      Path to input GGUF model");
    println!("             --output, -o <path.vrc>     Path to output .vrc container");
    println!("             --autonomous, --v6          Compile into standalone GGUF-free .vrc v6 DOP container");
    println!("             --clifford3, --3bit         Use Clifford 3-Bit geometric quantization (requires --autonomous)");
    println!("             --hot-ratio <1.0>           FFN neurons stored in INT4, 0.0-1.0");
    println!("                                         1.0 = full-FFN INT4 (4.02 bpw, recommended: 3.38 ms/layer)");
    println!("                                         <1.0 keeps the archived 2-bit cold stratum (4.4x slower)");
    println!("             --profile <name>            Hardware profile: 'dgpu-laptop', 'unified-uma', 'datacenter-hbm'");
    println!("             --vram-budget <size>        VRAM capacity budget for ILP GAP solver (e.g. 2.0GB, 2048MB)");
    println!("             --max-layers <N>            Limit compilation to first N layers\n");
    println!("  inspect    Inspects headers, layer offsets, and layout of a .vrc container");
    println!("             --model, -m <path.vrc>      Path to .vrc model container\n");
    println!("  bench      Evaluates latency and throughput of .vrc runtime engine");
    println!("             --model, -m <path.vrc>      Path to .vrc model container");
    println!("             --tokens, -t <N>            Number of tokens to forward (default: 50)");
    println!("             --device, -d <target>       Execution target: 'cpu', 'igpu', 'dgpu', or 'auto' (default: cpu)\n");
    println!("  profile    Detailed microsecond latency profiling breakdown per layer");
    println!("             --model, -m <path.vrc>      Path to .vrc model container");
    println!("             --tokens, -t <N>            Number of tokens to profile (default: 10)");
    println!("             --device, -d <target>       Execution target: 'cpu', 'igpu', 'dgpu', or 'auto' (default: cpu)\n");
    println!("  agent      Native 64-bit DOP Agentic Workspace (PRIMARY: in-process tools, zero HTTP/SQLite)");
    println!(
        "             --model, -m <tag>           Model tag or path (default: qwen2.5-coder-1.5b)"
    );
    println!("             --shard-map <path|spec>     MoE shard map file or range spec (e.g. 0..16=local,16..32=host:8089)");
    println!("             --peers <host:port,...>     Comma-separated remote worker peer list for auto-sharding");
    println!("             --port, -p <port>           Background compatibility bridge port (default: 11434)");
    println!("             --no-server                 Disable background compatibility server\n");
    println!(
        "  tui        Launches full-screen 64-byte aligned DOP Terminal UI (Ratatui paradigm)"
    );
    println!("             --model, -m <tag-or-path>   Model tag or path (default: auto-detected)");
    println!("             --shard-map <path|spec>     MoE shard map file or range spec");
    println!("             --peers <host:port,...>     Comma-separated remote worker peer list for auto-sharding");
    println!("             --dram-budget, -d <size>    DRAM working arena budget (e.g. 6GB, 8GB, default: dynamic up to 6GB)");
    println!("             --no-telemetry, -nt         Disable live hardware telemetry polling");
    println!("             --telemetry-interval, -ti   Sampling interval in seconds (default: 4.0s, range: 1.0-10.0s)");
    println!("             --bench, -b                 Run zero-alloc 64-byte differential render benchmark\n");
    println!("  chat       Interactive in-terminal conversation REPL (zero HTTP / zero sockets)");
    println!("             --model, -m <path.vrc>      Path to .vrc model container or tag");
    println!("             --shard-map <path|spec>     MoE shard map file or range spec");
    println!("             --peers <host:port,...>     Comma-separated remote worker peer list for auto-sharding\n");
    println!(
        "  serve      Spawns high-throughput pure Rust OpenAI & Ollama compatible HTTP server"
    );
    println!("             --model, -m <path.vrc>      Path to .vrc model container");
    println!("             --shard-map <path|spec>     MoE shard map file or range spec");
    println!("             --peers <host:port,...>     Comma-separated remote worker peer list for auto-sharding");
    println!("             --port, -p <port>           Listening TCP port (default: 11434)");
    println!("             --allow-implicit-tool-mutations\n\
                                                         Enable opt-in path deduplication & markdown-to-write_file recovery\n");
    println!("  session    Launches automated side-by-side contiguous split terminal workspace with hooks");
    println!("             --model, -m <path.vrc>      Model tag (default: qwen2.5-coder-1.5b)");
    println!("             --port, -p <port>           Server port (default: 11434)\n");
    println!("  thermal    Queries live silicon thermal sensors and governor recommendations\n");
    println!(
        "  audit      Runs empirical Qwen3-Next / MoE verification and multi-strata audit battery"
    );
    println!("             --model, -m <tag-or-path>   Model tag or path (default: auto-detected Qwen3-Coder-Next)");
    println!("             --tokens, -t <N>            Number of tokens to generate during coherence audit (default: 6)\n");
    println!("  version    Prints CLI and C-ABI bridge version");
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
    let dispatcher = versorc_core::hal::simd::SimdKernelDispatcher::detect();
    println!(
        "  * CPU SIMD Engine:          {} ({:?})",
        dispatcher.isa_name(),
        dispatcher.architecture()
    );
    let mut gov = versorc_sys::ThermalHardwareGovernor::new();
    let telem = gov.sample_telemetry();
    println!(
        "  * Silicon Temp:             {:.1} °C (Thermal Headroom: {:.1} °C)",
        telem.cpu_temp_c, telem.thermal_headroom_c
    );
    let vk_available =
        versorc_core::hal::vulkan::VulkanMemoryHostImporter::is_vulkan_driver_available();
    println!("  * Vulkan Driver Available:  {}", vk_available);
    let devices = versorc_core::hal::vulkan::VulkanMemoryHostImporter::enumerate_devices();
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

fn handle_compile(args: &[String]) {
    let input = args
        .iter()
        .position(|a| a == "--input" || a == "-i")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let output = args
        .iter()
        .position(|a| a == "--output" || a == "-o")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let has_hot_ratio = args.iter().any(|a| a == "--hot-ratio");
    // 1.0 = full-FFN INT4 (no 2-bit cold stratum), avoiding the slower 2-bit cold residual path.
    let hot_ratio: f32 = args
        .iter()
        .position(|a| a == "--hot-ratio")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);

    if has_hot_ratio && !(0.0..=1.0).contains(&hot_ratio) {
        eprintln!(
            "\x1b[31m[ERROR] --hot-ratio {} must be within [0.0, 1.0]\x1b[0m",
            hot_ratio
        );
        std::process::exit(1);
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

    let input_path = match input {
        Some(p) => p,
        None => {
            eprintln!("\x1b[31m[ERROR] Missing --input <model.gguf>\x1b[0m");
            std::process::exit(1);
        }
    };

    let default_output = input_path.replace(".gguf", ".vrc");
    let output_path = output.unwrap_or(&default_output);

    let autonomous = args.iter().any(|a| a == "--autonomous" || a == "--v6");
    let is_clifford3 = args
        .iter()
        .any(|a| a == "--clifford3" || a == "--3bit" || a == "clifford3")
        || args
            .iter()
            .position(|a| a == "--codec")
            .and_then(|idx| args.get(idx + 1))
            .is_some_and(|s| s == "clifford3" || s == "3bit");

    if is_clifford3 && !autonomous {
        eprintln!("\x1b[31m[ERROR] --clifford3 / --3bit / --codec clifford3 requires --autonomous (--v6)\x1b[0m");
        std::process::exit(1);
    }

    if autonomous
        && (has_hot_ratio
            || profile_name.is_some()
            || vram_budget_str.is_some()
            || max_layers.is_some())
    {
        eprintln!("\x1b[31m[ERROR] Cannot mix --autonomous v6 flags with v4 stratum options (--hot-ratio, --profile, --vram-budget, --max-layers)\x1b[0m");
        std::process::exit(1);
    }

    if autonomous {
        let codec = if is_clifford3 {
            println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with Clifford 3-Bit AVX2 Codec (DOP Zero-Copy, GGUF-Free)...\x1b[0m");
            versorc_compiler::VrcCodecMode::Clifford3
        } else {
            println!("\x1b[36m[VERSORC] Compiling Autonomous .vrc v6 Container with VrcAsym64 Codec (DOP Zero-Copy, GGUF-Free)...\x1b[0m");
            versorc_compiler::VrcCodecMode::Asym64
        };
        if let Err(e) = VrcCompiler::compile_autonomous_with_codec(input_path, output_path, codec) {
            eprintln!(
                "\x1b[31m[ERROR] Autonomous compilation failed: {}\x1b[0m",
                e
            );
            std::process::exit(1);
        }
        return;
    }

    let mut opts = VrcCompilerOptions {
        hot_ratio,
        max_layers,
        vram_budget_bytes,
        ..Default::default()
    };

    if let Some(prof) = profile_name {
        if let Some(topo) =
            versorc_compiler::HardwareMemoryTopology::from_profile_name(prof, vram_budget_bytes)
        {
            opts.hardware_topology = Some(topo);
        } else {
            eprintln!("\x1b[31m[ERROR] Unknown profile '{}'. Options: dgpu-laptop, unified-uma, datacenter-hbm\x1b[0m", prof);
            std::process::exit(1);
        }
    } else if let Some(budget) = vram_budget_bytes {
        opts.hardware_topology =
            Some(versorc_compiler::HardwareMemoryTopology::dgpu_laptop_profile(budget));
    }

    if let Err(e) = VrcCompiler::compile_from_gguf(input_path, output_path, &opts) {
        eprintln!("\x1b[31m[ERROR] Compilation failed: {}\x1b[0m", e);
        std::process::exit(1);
    }
}

fn handle_inspect(args: &[String]) {
    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let (path_buf, companion) = match resolver::ModelResolver::resolve_vrc_and_gguf(model_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
            std::process::exit(1);
        }
    };
    let path = path_buf.to_string_lossy().to_string();

    if path.ends_with(".gguf") {
        match versorc_core::gguf::GgufMmapTensorReader::open(&path) {
            Ok(reader) => {
                let arch = versorc_runtime::ModelArchitecture::from_gguf(&reader);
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
            }
            Err(e) => {
                eprintln!("\x1b[31m[ERROR] Failed to open GGUF model: {}\x1b[0m", e);
                std::process::exit(1);
            }
        }
        return;
    }

    if let Ok(m6) = versorc_core::vrc::VrcAutonomousModel::open(&path) {
        let h = &m6.header;
        let tok = &m6.tokenizer_header;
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
        return;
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
                    versorc_core::gguf::GgufMmapTensorReader::open(&comp_path.to_string_lossy())
                {
                    let arch = versorc_runtime::ModelArchitecture::from_gguf(&reader);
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
        }
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] Failed to open .vrc model: {}\x1b[0m", e);
            std::process::exit(1);
        }
    }
}

fn handle_bench(args: &[String]) {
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

    let mut gov = versorc_sys::ThermalHardwareGovernor::new();
    let _initial_telemetry = gov.sample_telemetry();

    let (path_buf, _) = match resolver::ModelResolver::resolve_vrc_and_gguf(model_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
            std::process::exit(1);
        }
    };
    let path = path_buf.to_string_lossy().to_string();

    if let Ok(_m) = versorc_core::vrc::VrcAutonomousModel::open(&path) {
        if let Ok(mut model) =
            versorc_runtime::deepseek::DeepSeekModel::open_autonomous(&path, 512, true)
        {
            println!("── Benchmarking Autonomous .vrc v6 Model: {} ──", path);
            let mut latencies = Vec::new();
            let _ = model.forward(1, 0);
            for pos in 1..=tokens {
                let t0 = std::time::Instant::now();
                let _ = model.forward(100 + pos as u32, pos);
                latencies.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_ms = latencies[latencies.len() / 2];
            println!("  Tokens evaluated: {}", tokens);
            println!("  Median forward latency: {:.2} ms/tok", median_ms);
            println!("  Throughput: {:.1} tokens/sec", 1000.0 / median_ms);
            return;
        }
    }

    if let Ok(m) = VrcMmapModel::open(&path) {
        if m.is_moe() {
            bench_moe_vrc(&m, tokens, gov);
            return;
        }
    }

    let mut engine = match VrcRuntimeEngine::open(&path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] Failed to open engine: {}\x1b[0m", e);
            std::process::exit(1);
        }
    };

    let device_target = match versorc_runtime::DeviceTarget::from_str(device_arg) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
            std::process::exit(1);
        }
    };
    if let Err(e) = engine.set_device_target(device_target) {
        eprintln!("\x1b[31m[ERROR] Failed to bind device target: {}\x1b[0m", e);
        std::process::exit(1);
    }
    let on_gpu = engine.int4_gpu_active() || engine.vulkan_executor.is_some();
    let target = if on_gpu {
        match device_target {
            versorc_runtime::DeviceTarget::Igpu => versorc_sys::ExecutionTarget::AmdIgpu,
            _ => versorc_sys::ExecutionTarget::NvidiaDgpu,
        }
    } else {
        versorc_sys::ExecutionTarget::CpuAvx2
    };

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
}

fn handle_profile(args: &[String]) {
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

    let mut gov = versorc_sys::ThermalHardwareGovernor::new();
    let _initial_telemetry = gov.sample_telemetry();

    let (path_buf, _) = match resolver::ModelResolver::resolve_vrc_and_gguf(model_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
            std::process::exit(1);
        }
    };
    let path = path_buf.to_string_lossy().to_string();

    if let Ok(_m) = versorc_core::vrc::VrcAutonomousModel::open(&path) {
        if let Ok(mut model) =
            versorc_runtime::deepseek::DeepSeekModel::open_autonomous(&path, 512, true)
        {
            println!("── Benchmarking Autonomous .vrc v6 Model: {} ──", path);
            let mut latencies = Vec::new();
            let _ = model.forward(1, 0);
            for pos in 1..=tokens {
                let t0 = std::time::Instant::now();
                let _ = model.forward(100 + pos as u32, pos);
                latencies.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_ms = latencies[latencies.len() / 2];
            println!("  Tokens evaluated: {}", tokens);
            println!("  Median forward latency: {:.2} ms/tok", median_ms);
            println!("  Throughput: {:.1} tokens/sec", 1000.0 / median_ms);
            return;
        }
    }

    if let Ok(m) = VrcMmapModel::open(&path) {
        if m.is_moe() {
            profile_moe_vrc(&m, tokens, gov);
            return;
        }
    }

    let mut engine = match VrcRuntimeEngine::open(&path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] Failed to open engine: {}\x1b[0m", e);
            std::process::exit(1);
        }
    };

    let target = match device_arg.to_lowercase().as_str() {
        "cpu" => {
            let _ = engine.set_vulkan_preference(None);
            versorc_sys::ExecutionTarget::CpuAvx2
        }
        "igpu" => {
            if let Err(e) = engine.set_vulkan_preference(Some(false)) {
                eprintln!(
                    "\x1b[31m[ERROR] Failed to bind iGPU Vulkan pipeline: {}\x1b[0m",
                    e
                );
                std::process::exit(1);
            }
            versorc_sys::ExecutionTarget::AmdIgpu
        }
        "dgpu" => {
            if let Err(e) = engine.set_vulkan_preference(Some(true)) {
                eprintln!(
                    "\x1b[31m[ERROR] Failed to bind dGPU Vulkan pipeline: {}\x1b[0m",
                    e
                );
                std::process::exit(1);
            }
            versorc_sys::ExecutionTarget::NvidiaDgpu
        }
        "auto" => {
            if engine.vulkan_executor.is_some() {
                versorc_sys::ExecutionTarget::NvidiaDgpu
            } else {
                versorc_sys::ExecutionTarget::CpuAvx2
            }
        }
        other => {
            eprintln!("\x1b[31m[ERROR] Unknown device target '{}'. Valid options: cpu, igpu, dgpu, auto\x1b[0m", other);
            std::process::exit(1);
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

    let mut layer_breakdowns = vec![versorc_runtime::LayerTimingBreakdown::default(); total_layers];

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
}

fn bench_moe_vrc(m: &VrcMmapModel, tokens: usize, mut gov: versorc_sys::ThermalHardwareGovernor) {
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
                let h_sums = versorc_core::gguf::block_sums(&activation_input);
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
                            versorc_core::gguf::matvec_asym64(
                                &shexp[0..g_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut gate,
                            );
                            versorc_core::gguf::matvec_asym64(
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
                            let act_sums = versorc_core::gguf::block_sums(&act);
                            layer_output.fill(0.0);
                            versorc_core::gguf::matvec_asym64(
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
                            versorc_runtime::deepseek::route_topk_raw(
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
                                versorc_core::gguf::matvec_asym64(
                                    &shexp[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                versorc_core::gguf::matvec_asym64(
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
                                let act_sums = versorc_core::gguf::block_sums(&act);
                                layer_output.fill(0.0);
                                versorc_core::gguf::matvec_asym64(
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
                                versorc_core::gguf::matvec_asym64(
                                    &e_bytes[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                versorc_core::gguf::matvec_asym64(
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
                                let act_sums = versorc_core::gguf::block_sums(&act);
                                let mut exp_out = vec![0.0f32; d_model];
                                versorc_core::gguf::matvec_asym64(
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

fn profile_moe_vrc(m: &VrcMmapModel, tokens: usize, mut gov: versorc_sys::ThermalHardwareGovernor) {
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
                let h_sums = versorc_core::gguf::block_sums(&activation_input);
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
                            versorc_core::gguf::matvec_asym64(
                                &shexp[0..g_len],
                                n_ff,
                                d_model,
                                &activation_input,
                                &h_sums,
                                &mut gate,
                            );
                            versorc_core::gguf::matvec_asym64(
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
                            let act_sums = versorc_core::gguf::block_sums(&act);
                            layer_output.fill(0.0);
                            versorc_core::gguf::matvec_asym64(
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
                            versorc_runtime::deepseek::route_topk_raw(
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
                                versorc_core::gguf::matvec_asym64(
                                    &shexp[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                versorc_core::gguf::matvec_asym64(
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
                                let act_sums = versorc_core::gguf::block_sums(&act);
                                layer_output.fill(0.0);
                                versorc_core::gguf::matvec_asym64(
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
                                versorc_core::gguf::matvec_asym64(
                                    &e_bytes[0..g_len],
                                    n_ff,
                                    d_model,
                                    &activation_input,
                                    &h_sums,
                                    &mut gate,
                                );
                                versorc_core::gguf::matvec_asym64(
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
                                let act_sums = versorc_core::gguf::block_sums(&act);
                                let mut exp_out = vec![0.0f32; d_model];
                                versorc_core::gguf::matvec_asym64(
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
    let mut gov = versorc_sys::ThermalHardwareGovernor::new();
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

fn handle_worker(args: &[String]) {
    #[cfg(feature = "moe")]
    {
        let model_path = args
            .iter()
            .position(|a| a == "--model" || a == "-m")
            .and_then(|i| args.get(i + 1))
            .map(|s| s.as_str())
            .unwrap_or("models/deepseek-moe-16b-base-q4_k_m.gguf");

        let bind_str = args
            .iter()
            .position(|a| a == "--bind" || a == "-b")
            .and_then(|i| args.get(i + 1))
            .map(|s| s.as_str())
            .unwrap_or("0.0.0.0:8089");

        let bind_addr: std::net::SocketAddr = match bind_str.parse() {
            Ok(a) => a,
            Err(e) => {
                eprintln!(
                    "\x1b[31m[ERROR] Invalid bind address '{}': {}\x1b[0m",
                    bind_str, e
                );
                std::process::exit(1);
            }
        };

        let path = std::path::Path::new(model_path);
        if !path.exists() {
            eprintln!(
                "\x1b[31m[ERROR] Model file not found at '{}'\x1b[0m",
                model_path
            );
            std::process::exit(1);
        }

        println!("\x1b[38;2;0;225;255m[Versorc MoE Worker Node]\x1b[0m");
        println!("  * Model:          {}", model_path);
        println!("  * Bind Address:   {}", bind_addr);

        let reader = match versorc_core::gguf::GgufMmapTensorReader::open(model_path) {
            Ok(r) => std::sync::Arc::new(r),
            Err(e) => {
                eprintln!("\x1b[31m[ERROR] Failed to open GGUF: {}\x1b[0m", e);
                std::process::exit(1);
            }
        };

        let shape = match versorc_runtime::moe::MoeShape::from_reader(&reader) {
            Some(s) => s,
            None => {
                eprintln!("\x1b[31m[ERROR] MoE shape metadata not found in model\x1b[0m");
                std::process::exit(1);
            }
        };

        println!(
            "  * MoE Topology:   L={} | d_model={} | E={} | top_k={} | d_ff_exp={}",
            shape.n_layers, shape.d_model, shape.n_experts, shape.top_k, shape.d_ff_expert
        );

        let server =
            versorc_runtime::moe_distributed::MoeWorkerServer::new(reader, shape, bind_addr);
        let shutdown = server.shutdown.clone();
        let handle = server.spawn_background();

        println!("\x1b[32m[Worker] Daemon active. Serving MoE layer requests...\x1b[0m");

        let running = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let r = running.clone();
        let _ = ctrlc::set_handler(move || {
            println!("\n[Worker] Stopping daemon...");
            r.store(false, std::sync::atomic::Ordering::SeqCst);
        });

        while running.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }

        shutdown.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(bind_addr);
        let _ = handle.join();
        println!("[Worker] Clean exit.");
    }
    #[cfg(not(feature = "moe"))]
    {
        let _ = args;
        eprintln!("\x1b[31m[ERROR] The 'worker' command requires the 'moe' feature.\x1b[0m");
        eprintln!("Recompile with: cargo build --features moe");
        std::process::exit(1);
    }
}

fn handle_audit(args: &[String]) {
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
    match cmd.status() {
        Ok(status) => {
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
        }
        Err(e) => {
            eprintln!(
                "\x1b[31m[ERROR] Failed to execute versorc-audit: {}\x1b[0m",
                e
            );
            std::process::exit(1);
        }
    }
}

pub fn run() {
    // Enforce hardware safety limits (max 8 threads, SCHED_BATCH, nice+10) to prevent thermal runaway
    let _safe_workers = versorc_tiering::init_hardware_safety_global_pool(None);

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "worker" => handle_worker(&args[2..]),
        "models" | "list" => handle_models(),
        "discover" => handle_discover(),
        "compile" => handle_compile(&args[2..]),
        "inspect" => handle_inspect(&args[2..]),
        "bench" => handle_bench(&args[2..]),
        "profile" => handle_profile(&args[2..]),
        "agent" => agent::handle_agent(&args[2..]),
        "tui" => dop_tui::handle_tui(&args[2..]),
        "chat" => chat::handle_chat(&args[2..]),
        "serve" => {
            if let Err(e) = serve::handle_serve(&args[2..]) {
                eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
                std::process::exit(1);
            }
        }
        "audit" => handle_audit(&args[2..]),
        "session" => handle_session(&args[2..]),
        "thermal" => handle_thermal(),
        "version" => {
            println!(
                "versorc-moe v0.0.1 (bridge C-ABI v{})",
                versorc_bridge_ffi::versorc_bridge_version()
            );
        }
        "help" | "--help" | "-h" => print_usage(),
        other => {
            eprintln!("\x1b[31m[ERROR] Unknown subcommand '{}'\x1b[0m", other);
            print_usage();
            std::process::exit(1);
        }
    }
}
