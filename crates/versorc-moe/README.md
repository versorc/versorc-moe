```text
┌───────────────────────────────────────────────────────┐
│                                                       │
│                 ▁▁▁▁             ▁▁▁▁                 │
│                ╲    ╲          ╱    ╱                 │
│                 ╲    ╲        ╱    ╱                  │
│                  ╲    ╲      ╱    ╱                   │
│                   ╲    ╲    ╱    ╱                    │
│                    ╲    ╲  ╱    ╱                     │
│                     ╲▁▁▁▁╲╱    ╱                      │
│                          ╱    ╱                       │
│                         ╱▁▁▁▁╱                        │
│                                                       │
│              ·  V e r s o r C - M o E  ·              │
│                                                       │
└───────────────────────────────────────────────────────┘
```

# VERSORC-MOE: Portable Vulkan 1.3 Mixture-of-Experts Engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-moe/blob/main/LICENSE)
[![Crates.io](https://img.shields.io/crates/v/versorc-moe.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-moe)
[![Crates.io Downloads](https://img.shields.io/crates/d/versorc-moe.svg?color=orange&label=crates.io%20downloads)](https://crates.io/crates/versorc-moe)
[![PyPI](https://img.shields.io/pypi/v/versorc-moe.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-moe/)
[![Documentation](https://img.shields.io/docsrs/versorc-moe.svg?color=green&label=docs.rs)](https://docs.rs/versorc-moe)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263134.svg)](https://doi.org/10.5281/zenodo.25263134)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-moe?color=brightgreen&label=release)](https://github.com/versorc/versorc-moe/releases)
[![Rust](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Compute](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2-red.svg)](https://github.com/versorc/versorc-moe)
[![Math](https://img.shields.io/badge/Math-versorc--math%20v0.2.1-purple.svg)](https://crates.io/crates/versorc-math)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

**VersorC MoE** is a pure-Rust, portable **Vulkan 1.3** inference engine and library built for **Mixture-of-Experts (MoE)** language models on consumer and workstation hardware. It combines geometric-algebra weight and KV-cache compression ([`versorc-math`](https://crates.io/crates/versorc-math)) with four-tier heterogeneous memory stratification (**discrete GPU VRAM**, **integrated GPU UMA & zero-copy GTT**, **host DDR5 staging**, and **Linux `io_uring` NVMe**), an ahead-of-time streaming `.gguf` → `.vrc v6` compiler, a 64-byte cache-aligned terminal UI (`DOP-TUI`), and a multi-protocol HTTP server (**OpenAI**, **Anthropic**, **Ollama**).

- **Full repository, architecture & empirical audits:** [GitHub (`versorc/versorc-moe`)](https://github.com/versorc/versorc-moe)
- **Python bindings & workflows:** [PyPI (`versorc-moe`)](https://pypi.org/project/versorc-moe/) · [`crates/versorc-py/README.md`](https://github.com/versorc/versorc-moe/blob/main/crates/versorc-py/README.md)
- **Pre-compiled `.vrc v6` models & checksums:** [huggingface.co/VersorC](https://huggingface.co/VersorC) · [`SHA256SUMS.txt`](https://github.com/versorc/versorc-moe/blob/main/SHA256SUMS.txt)

---

## Installation & Feature Flags

```bash
# Install the CLI binary
cargo install versorc-moe

# Add as a Rust library dependency
cargo add versorc-moe
```

```toml
[dependencies]
versorc-moe = "0.1.1"
```

| Feature | Default | Purpose |
| :--- | :---: | :--- |
| `moe` | **on** | Enables MoE decode paths (`deepseek`, `qwen3next`, `moe`, `moe_distributed`) |
| `avx2` | **on** | Enables x86_64 AVX2 SIMD dispatch with scalar fallback |
| `math_v025` | off | Opt-in manifold / latent-geometry sensitivity scoring (`versorc-math >= 0.2.5`) |
| `experimental_sparsity` | off | Archived research flag (dynamic sparsity gating; disabled by default) |
| `experimental_collapse` | off | Archived research flag (sparse read coalescer; disabled by default) |

**Platform support:** Linux `x86_64` / `aarch64` with a Vulkan 1.3 driver (NVIDIA, AMD RADV, Intel ANV) and Rust `1.87+`. Windows and macOS (MoltenVK) are planned.

---

## Verified Silicon Performance (`v0.1.1`)

Measured on a consumer laptop (AMD Ryzen 7 6800H · NVIDIA GeForce RTX 4050 Laptop 6 GB · AMD Radeon 680M UMA · 16 GB DDR5 · Ubuntu Linux · Vulkan 1.3):

| Alias | Model (Total / Active) | `.vrc` Size | Chat / TUI Decode | 19-Tool Hermes (`64K TQ64`) |
| :--- | :--- | :---: | :---: | :--- |
| **`granite-1b`** | [IBM Granite-3.1-1B-A400M](https://huggingface.co/VersorC/granite-3.1-1b-a400m-instruct-VRC) (`1.3B / 400M`) | `777 MB` | **`276.8–280.8 tok/s`** | `128K` RoPE — Chat/TUI, lean Hermes & worker role *(19-tool default saturates 400M)* |
| **`granite-3b`** | [IBM Granite-3.1-3B-A800M](https://huggingface.co/VersorC/granite-3.1-3b-a800m-instruct-VRC) (`3.3B / 800M`) | `1.8 GB` | **`184.5–207.9 tok/s`** | **`10.5–15.1 s`** cold TTFT · `89.4–121.6 tok/s` · `write_file` |
| **`olmoe-7b`** | [AllenAI OLMoE-1B-7B](https://huggingface.co/VersorC/OLMoE-1B-7B-0924-Instruct-VRC) (`6.9B / 1.3B`) | `3.6 GB` | **`170.5–175.4 tok/s`** | 4K native RoPE (`theta=10000`) — Chat / TUI only |
| **`qwen3-30b`** | [Qwen3-30B-A3B](https://huggingface.co/VersorC/Qwen3-30B-A3B-VRC) (`30.5B / 3.3B`) | `10.24 GiB` | **`36.6–38.0 tok/s`** | **`44.2–48.5 s`** cold TTFT · `27.9 tok/s` decode · `write_file` |

---

## CLI Workflow Reference (`versorc-moe`)

### Four Canonical Modes

```bash
versorc-moe run granite-3b                  # Interactive terminal chat (default)
versorc-moe run qwen3-30b  --tui            # Full-screen 64B DOP-TUI + live Silicon Roofline HUD
versorc-moe run qwen3-30b  --hermes         # 1-command 64K TurboQuant64 server + Hermes + auto VRAM cleanup
versorc-moe run qwen3-30b  --serve -p 11434 # Headless OpenAI / Anthropic / Ollama HTTP server
```

### Complete Subcommand Table

| Subcommand | Purpose & Key Flags |
| :--- | :--- |
| `run <alias\|hf:...\|path>` | Auto-resolves or pulls `.vrc v6` and launches `--chat` (default), `--tui`, `--hermes [--server-only]`, or `--serve [-p 11434]` (`--no-think`, `--ctx-size`). |
| `pull <alias\|hf:...\|url>` | Downloads from Hugging Face Hub with HTTP resume, verifies LFS `(size, oid)` / SHA-256, and compiles to `.vrc v6` (`--list`, `--no-compile`, `--prune-gguf`, `--verify`, `--dir`). |
| `compile <input.gguf>` | Streaming low-RAM `.gguf` → `.vrc v6` compiler (`-o`, `--codec clifford4-dp4a\|asym64\|clifford3\|clifford3-g64\|e8-dp4a`, `--cold-codec`, `--cold-from-layer`, `--versor-seed`). |
| `chat` | Zero-HTTP interactive REPL with multi-turn KV prefix reuse (`-m`, `-c`, `--kv-cache q8\|f16\|turboquant`, `--max-tokens`, `--no-think`). |
| `tui` | Full-screen 64B differential terminal UI + live Roofline HUD (`-m`, `-c`, `--kv-cache`, `-d`, `-dp`, `-mt`, `-w`, `-nt`, `-ti`, `--bench-tokens`, `--render-bench`). |
| `serve` | Pure-Rust HTTP/1.1 multi-protocol server (`-m`, `-H`, `-p`, `-c`, `--hermes`, `--kv-cache`, `--allow-implicit-tool-mutations`). |
| `agent` | In-process agentic coding CLI with native tool execution (`-m`, `-t`, `-p`, `--no-server`). |
| `harness` | External coding harness manager: `list`, `config <target> [-p <port>] [-m <model>]`, `verify [-p <port>]`. |
| `models` | Scans local, XDG, Hugging Face, and Ollama stores for `.vrc` and `.gguf` files. |
| `discover` | Probes live CPU SIMD ISA, Vulkan 1.3 GPUs (dGPU/iGPU), subgroup sizes, and thermal sensors. |
| `inspect` | Inspects `.vrc` header metadata, codecs, and 64B/4096B section layout (`-m <path.vrc>`). |
| `bench` / `profile` | Measures forward latency / throughput and per-layer breakdown (`-m`, `-t`, `-d cpu\|igpu\|dgpu\|auto`). |
| `thermal` / `audit` | Reads live silicon thermal sensors / delegates to `versorc-audit` (`silicon-roofline`, `module-matrix`, etc.). |
| `session` / `worker` / `version` | Split terminal workspace / standalone P2P stub notice / CLI version. |

---

## Rust Library API Reference

All canonical subsystems are re-exported directly from the single `versorc_moe` crate root:

| Module / Re-export | Key Public Items | Responsibility |
| :--- | :--- | :--- |
| `versorc_moe::resolve_model` | `resolve_model(spec, prune_gguf)` | Alias of `hub::resolve_or_pull_model`. |
| `versorc_moe::hub` | `CURATED_MODELS`, `is_curated_alias`, `parse_remote_spec`, `pull_and_prepare`, `pull_and_prepare_with_verify`, `handle_pull`, `handle_run` | Curated catalog, Hugging Face Hub downloader, integrity verification, and 4-mode launcher. |
| `versorc_moe::resolver` | `ModelResolver::{user_models_dir, search_directories, scan_all_models, resolve_vrc_and_gguf}`, `DiscoveredModel`, `ModelFormat` | Local/XDG/HF/Ollama model store discovery. |
| `versorc_moe::serve` | `InferenceBackend`, `load_configured_backend`, `load_configured_backend_with_dram`, `load_configured_backend_with_dram_and_ctx`, `format_chat_prompt`, `format_chat_prompt_with_tools`, `handle_serve`, `spawn_server_daemon`, `handle_connection`, `extract_tool_call_validated`, `probe_vrc_rope_freq_base` | Unified dense/MoE engine backend, prompt formatting, tool-call validation, and HTTP server. |
| `versorc_moe::chat_template` | `render_chat_prompt_minijinja`, `resolve_effective_chat_template`, `tools_to_jinja_values`, `tools_to_jinja_values_with_options`, `parse_native_assistant_tool_calls`, `safe_stream_prefix_len` | Native `minijinja` ChatML/Qwen3/Granite/OLMoE template & tool rendering. |
| `versorc_moe::runtime` | `DeviceTarget`, `VrcRuntimeEngine`, `VersorCTokenizer`, `Utf8StreamDecoder`, `SamplingParams`, `sample_token`, `GrammarEngine`, `KvCache`, `events::EngineEvent`, `stream::{ThinkStreamParser, StreamEvent, FinishReason, InferenceTimings, compute_effective_max_gen}` | Execution backends, tokenizers, sampling, structured grammars, observability events, and `<think>` stream parsing. |
| `versorc_moe::compiler` | `VrcAutonomousCompiler::{compile, compile_with_codec, compile_with_codec_and_seed, compile_with_mixed_codecs}`, `VrcCodecMode`, `solve_multitier_gap`, `solve_optimal_tiering`, `AnalyticRidgeSolver` | Streaming `.gguf` → `.vrc v6` AOT compiler and multi-tier memory solver. |
| `versorc_moe::core::vrc` | `VrcAutonomousModel::{open, verify_expert_crc32}`, `VrcHeader`, `VrcError` | Memory-mapped `.vrc v6` reader, strict bounds/BLAKE3 checks, and per-expert CRC32 verification. |
| `versorc_moe::core::hal` | `simd::SimdKernelDispatcher::{detect, global, architecture, isa_name}`, `vulkan::VulkanMemoryHostImporter::{is_vulkan_driver_available, enumerate_devices}` | Safe CPU SIMD and `ash`-only Vulkan 1.3 hardware discovery. |
| `versorc_moe::hardware_telemetry` | `detect_simd_capabilities`, `ComputeEngines::probe`, `HardwareTelemetrySampler::{new, with_config, sample}` | Live host memory, CPU topology, GPU clocks/power/utilization telemetry. |
| `versorc_moe::harness` | `detect_live_model`, `hermes_cli_available`, `configure_hermes`, `handle_harness` | Coding harness configuration and live verification (`Hermes`, `Claude Code`, `OpenCode`, `Cline`, `Aider`, `Continue`). |
| `versorc_moe::tiering` | `DualGpuVulkanContext`, `GpuDeviceContext`, `probe_vulkan_topology`, `probe_discrete_gpu_vram`, `probe_uma_zero_copy_capabilities` | Multi-tier VRAM / iGPU UMA+GTT / DDR5 / `io_uring` NVMe orchestration. |
| `versorc_moe::dop_tui` / `agent` / `chat` | Terminal UI, in-process agent loop, and REPL entry points | Front-end interactive runners over the same runtime backend. |

---

## Rust Usage Recipes

### 1. Resolve, Pull & Integrity-Verify a Model

```rust
use std::path::Path;
use versorc_moe::hub::pull_and_prepare_with_verify;
use versorc_moe::resolve_model;

fn main() -> Result<(), String> {
    // Resolves locally or downloads pre-compiled .vrc v6 from Hugging Face Hub
    let model_path = resolve_model("granite-3b", false)?;
    println!("Ready: {}", model_path.display());

    // Pull with explicit integrity verification (LFS OID + SHA-256 + VRC6 header)
    let verified = pull_and_prepare_with_verify(
        "qwen3-30b",
        Some(Path::new("/tmp/versorc-models")),
        false, // no_compile
        false, // prune_gguf
        false, // force
        true,  // verify
        &[],
    )?;
    println!("Verified: {}", verified.display());
    Ok(())
}
```

### 2. In-Process Chat & Token Streaming

```rust
use versorc_moe::runtime::sampler::SamplingParams;
use versorc_moe::runtime::stream::{compute_effective_max_gen, ThinkStreamParser};
use versorc_moe::runtime::tokenizer::Utf8StreamDecoder;
use versorc_moe::runtime::DeviceTarget;
use versorc_moe::serve::{
    format_chat_prompt, load_configured_backend_with_dram_and_ctx, ChatMessage,
};

fn main() -> Result<(), String> {
    let model_path = versorc_moe::resolve_model("granite-3b", false)?;
    let model_str = model_path.to_string_lossy().to_string();

    let (backend, tokenizer, model_name) = load_configured_backend_with_dram_and_ctx(
        Some(&model_str),
        None,
        None,
        None,
        4096,
    )?;
    let active_device = backend.configure_device_target(DeviceTarget::Auto)?;
    println!("Loaded {model_name} on {active_device} (is_moe={})", backend.is_moe());

    let msgs = vec![
        ChatMessage::text("system", "Be concise."),
        ChatMessage::text("user", "Explain Clifford rotors in two sentences."),
    ];
    let prompt = format_chat_prompt(&tokenizer, &model_name, &msgs, None);
    let tokens = tokenizer.encode(&prompt);
    let max_gen = compute_effective_max_gen(Some(256), 256, backend.max_ctx(), tokens.len());

    backend.reset_cache();
    let start_pos = backend.prefill(&tokens)?;
    let params = SamplingParams::new(0.7, 0.9, 1.0); // neutral repetition penalty
    let mut curr = *tokens.last().expect("non-empty prompt");
    let mut utf8 = Utf8StreamDecoder::new();
    let mut think = ThinkStreamParser::new();

    for step in 0..max_gen {
        let next = backend.step_generate(curr, start_pos + step, &params, 0.42)?;
        if tokenizer.eos_id == Some(next) {
            break;
        }
        let chunk = utf8.push_token(&tokenizer, next);
        let (_reasoning, content) = think.push(&chunk);
        print!("{content}");
        curr = next;
    }
    let (_rt, ct) = think.finish();
    print!("{ct}{}", utf8.flush_lossy());
    if let Some(summary) = backend.silicon_strata_summary() {
        println!("\n{summary}");
    }
    Ok(())
}
```

### 3. Compile `.gguf` → `.vrc v6` (Single or Mixed `C4 + E8` Codecs)

```rust
use versorc_moe::compiler::{VrcAutonomousCompiler, VrcCodecMode};

fn main() -> Result<(), String> {
    // Full Clifford4-DP4A (4.25 bpw) container
    VrcAutonomousCompiler::compile_with_codec(
        "model.gguf",
        "model-c4.vrc",
        VrcCodecMode::Clifford4Dp4a,
    )?;

    // Mixed Strata: hot layers [0..15) in Clifford4-DP4A, cold tail [15..L) in E8-DP4A (2.25 bpw)
    VrcAutonomousCompiler::compile_with_mixed_codecs(
        "model.gguf",
        "model-mixed-c4-e8.vrc",
        VrcCodecMode::Clifford4Dp4a,
        Some((15, VrcCodecMode::E8Dp4a)),
        None, // default deterministic Dyadic Walsh-Hadamard seed
    )
}
```

### 4. Inspect & Verify `.vrc v6` Integrity Directly

```rust
use versorc_moe::core::vrc::VrcAutonomousModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = VrcAutonomousModel::open("model-mixed-c4-e8.vrc")?;
    // Verify CRC32 checksum of layer 0, expert 0 in flight
    model.verify_expert_crc32(0, 0)?;
    Ok(())
}
```

### 5. Hardware Discovery & Live Telemetry Sampling

```rust
use versorc_moe::core::hal::simd::SimdKernelDispatcher;
use versorc_moe::core::hal::vulkan::VulkanMemoryHostImporter;
use versorc_moe::hardware_telemetry::HardwareTelemetrySampler;

fn main() {
    let simd = SimdKernelDispatcher::detect();
    println!("CPU: {:?} ({})", simd.architecture(), simd.isa_name());
    println!("Vulkan available: {}", VulkanMemoryHostImporter::is_vulkan_driver_available());
    for dev in VulkanMemoryHostImporter::enumerate_devices() {
        println!(
            "  GPU {}: {} ({:?}, subgroup={})",
            dev.device_index, dev.name, dev.device_type, dev.native_subgroup_size
        );
    }
    let mut sampler = HardwareTelemetrySampler::new();
    let (_mem, _cpu, _engines) = sampler.sample();
}
```

### 6. Launch the Multi-Protocol HTTP Server or Coding Harnesses

```rust
use versorc_moe::harness::handle_harness;
use versorc_moe::serve::handle_serve;

fn main() -> Result<(), String> {
    // Print drop-in configuration for an external coding harness
    handle_harness(&["config".into(), "claude-code".into(), "--port".into(), "11434".into()])?;

    // Start blocking OpenAI / Anthropic / Ollama HTTP server
    handle_serve(&["granite-3b".into(), "--port".into(), "11434".into()])
}
```

Exposed HTTP routes: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /api/chat`, `POST /api/generate`, `GET /api/tags`, `POST /api/show`, `GET /api/version`, `GET /props` (`/v1/props`).

---

## Architecture & Packaging Notes

- **Single consolidated crate:** `versorc-moe` embeds all `73` validated Vulkan 1.3 SPIR-V compute shaders (`manifest.sha256` + `common_subgroup.glsl` + `spirv-val`) in a `~1.1 MiB` compressed `.crate` archive.
- **Single Vulkan loader (`ash`):** Zero raw `libc::dlopen("libvulkan.so.1")` calls; disk-backed `VkPipelineCache` under `$XDG_CACHE_HOME/versorc/vk_pipelines/`.
- **Optional `math_v025` feature:** Enables `compiler::tiering_solver::{LayerGeometricSensitivity, score_layer_sensitivity_manifold}` once `versorc-math >= 0.2.5` is selected.
- **Deprecation roadmap:** See [`PRE_RELEASE_LIBRARY_AUDIT.md`](https://github.com/versorc/versorc-moe/blob/main/explanations/08_reports_and_audits/PRE_RELEASE_LIBRARY_AUDIT.md) for the strict four-tier audit separating canonical core APIs from legacy compatibility modules.

---

## License & Citation

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-moe/blob/main/LICENSE) ([`NOTICE`](https://github.com/versorc/versorc-moe/blob/main/NOTICE)).  
Citation metadata: [`CITATION.cff`](https://github.com/versorc/versorc-moe/blob/main/CITATION.cff) (`DOI: 10.5281/zenodo.25263134`).
