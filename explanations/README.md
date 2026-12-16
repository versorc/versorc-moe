# VersorC MoE Architectural & Mathematical Documentation

Technical documentation for **VersorC MoE (`v0.1.0`)**: a pure-Rust, portable Vulkan 1.3 Mixture-of-Experts inference engine with geometric-algebra compression ([`versorc-math v0.2.1`](https://github.com/versorc/versorc-math)) and four-tier heterogeneous memory stratification.

> **Architectural Evolution.** VersorC MoE evolved across three major milestones:
> 1. **Dense INT4 Milestone (`v4` Container):** Asymmetric INT4 FFN (`VrcAsym64`, 4.50 bpw; 4.02 bpw effective) with in-register AVX2 micro-kernels and IP-RHT rotation on Qwen2.5-Coder-1.5B.
> 2. **Single-Submit MoE VRAM & Multi-Strata Milestone (`v6` Container):** Native VRAM single-submit Vulkan graph execution (`VramFullModelPipeline`), hardware-fused MoE SPIR-V compute kernels, QK-Norm calibration, and four-tier `PhysicalTierStore` (VRAM -> iGPU UMA/GTT -> Host DDR5 -> NVMe `io_uring`).
> 3. **Geometric-Algebra DP4A & 64K Agentic Milestone (`v0.1.0`):** Hardware integer dot-product (`SPV_KHR_integer_dot_product`) kernels for `Clifford4-Sym-DP4A` (`4.25 bpw`) and Conway–Sloane `E8-DP4A` (`2.25 bpw` Gosset lattice) paired with `DyadicWalshVersor` FWHT rotations (`versorc-math v0.2.1`), `KvQ8` (`8.50 bpw`) / `TurboQuant64` (`4.50 bpw`, real `65,536`-token context), dual-GPU zero-copy UMA+GTT co-execution, and multi-slot LRU KV prefix caching.
>
> Early research prototypes—such as the 2-bit `DualRotor` path (`0.7936` cosine) and the legacy 1 KiB E8 LUT codebook (`0.694` cosine)—were audited empirically and superseded (`archive_legacy`). See `08_reports_and_audits/ACS_L1_EMPIRICAL_AUDIT.md`.

This documentation is organized across twelve conceptual chapters plus formal audit records:

---

## Conceptual Taxonomy & Documentation Map

```
explanations/
├── README.md                                  # Architectural Master Map (This Document)
│
├── 01_foundations/                            # Algebraic Geometry & Mathematical Foundations
│   ├── 01_geometric_algebra_and_clifford.md   # Clifford Multivectors, DualRotor (2-bit), IP-RHT & FWHT
│   ├── 02_hyperbolic_poincare_embeddings.md   # Poincaré Conformal Ball, Geodesic Distances, BCSR Coalescence
│   ├── 03_puf_nco_hardware_signatures.md      # Physical Unclonable Functions, NCO Phase Dynamics, ARX Hashing
│   └── 04_clifford_rope_and_context_scaling.md# Cl-RoPE Spinor Rotations, NTK-Aware & YaRN Geodesic Scaling
│
├── 02_quantization_and_encoding/              # Compression, Codebook Quantization & Decompression
│   ├── 01_gosset_e8_lattice_quantization.md   # Gosset E8 Lattice, Conway-Sloane Projection, 4-bit Nibbles
│   ├── 02_maddness_lut_gemm_acceleration.md   # MADDNESS LUT GEMM, AVX2 VPSHUFB Vectorization, 0-MACs
│   └── 03_quip_covariance_trace_restitution.md# QuIP# Inter-Layer Covariance Trace Calibration (gamma_l)
│
├── 03_sparse_routing_and_clustering/          # Dynamic Routing, Clustering & Manifold Selection
│   ├── 01_closed_form_ridge_routing.md        # Tikhonov Ridge Regression, Cholesky LL^T Factorization
│   ├── 02_lsh_hyperbolic_routing.md           # Angular Locality-Sensitive Hashing (LSH), Balanced |c|=256
│   ├── 03_lookahead_and_access_coalescence.md # Markov/IIR Lookahead Predictor, Cache Prefetching, NT Streaming
│   ├── 04_kv_cache_sparsity_and_compression.md# 2-Bit Clifford Bivector Quantization, Heavy-Hitter Oracles (H2O)
│   └── 05_mixture_of_experts_double_sparsity.md# MoE Double Sparsity (Structural Router + Neuronal E8), 3D Tensors
│
├── 04_memory_and_hardware_topology/           # Memory Hierarchy, Tiering & Hardware Abstraction
│   ├── 01_universal_memory_matrix.md          # 4-Tier Memory Tuple (C_t, B_t, L_t): HBM, GDDR, UMA, DDR5, CXL
│   ├── 02_powerinfer_ilp_tiering_solver.md    # Knapsack ILP / GAP Solver, Dynamic Impact I_{i,l}, 13.93x Cold
│   ├── 03_non_destructive_workgroups.md       # Disjoint PCIe, Symbiotic Triad, Coherent UMA (P_cross = infinity)
│   └── 04_elastic_vmm_and_cache_topology.md   # Elastic Virtual Memory, Deferred mmap, 2 MB Transparent HugePages
│
├── 05_heterogeneous_runtime_and_execution/    # Runtime Orchestration, Shaders & Engine
│   ├── 01_vulkan_compute_and_spirv_shaders.md # Cross-Platform Vulkan SPIR-V Compute, 128B Push Constants
│   ├── 02_async_gpu_cpu_execution_bridge.md   # Dual-Stratum Overlapped Execution, Lock-Free Atomic Sync
│   ├── 03_thermal_governor_and_safeguards.md  # Hardware Governor, Sysfs/NVML Telemetry, 1.2 ns Atomic Monitor
│   ├── 04_llamacpp_symbiotic_interception.md  # FFI Hooking, ggml_compute_forward Graph Substitution, Fallback
│   ├── 05_speculative_tree_decoding.md        # SIMD E8 Candidate Tree Generation, Batched GPU Verification
│   ├── 06_dynamic_autotuning_feedback_loop.md # Closed-Loop Telemetry Ingestion, Dynamic Theta & Lambda PID Control
│   └── 07_local_agent_harnesses_and_symbiosis.md# Local Agent Harnesses (Cline, Aider, Goose), Ollama/llama.cpp Symbiosis
│
├── 06_container_and_binary_specification/     # File Container Specification & AOT
│   └── 01_canonical_vrc_container_format.md   # 64-Byte Aligned Deterministic .vrc Specification, Layer Tables
│
├── 07_verification_and_auditing/              # Empirical Verification, Benchmarking & Proofs
│   ├── README.md                              # Audit Index & Hard Silicon/Harness KPI Threshold Registry (S1–S7, H1–H3)
│   ├── 01_layerwise_cosine_fidelity.md        # Layer-by-Layer Cosine Similarity (>0.985), Bounded Angular Drift
│   ├── 02_hardware_counters_and_zero_alloc.md # Zero Heap Allocations in Hot Loop, L1d/L2 Hit Rates (>98.2%)
│   ├── 03_comprehensive_bandwidth_and_triad.md# Measured Interconnect Bandwidth, Breakeven Speedup (254 tok/s)
│   └── 04_silicon_roofline_and_harness_kpi_thresholds.md # Audit 25: VkQueryPool Roofline, Overlap %, Tail p99, tok/J & Harness Bridge
│
└── 08_reports_and_audits/                     # Formal Engineering Audits, Profiling & Homologation Records
    ├── CODEBASE_SILICON_AUDIT.md              # Hardware Vectorization & Silicon Utilization Audit
    ├── DIAGNOSTIC_LATENCY_AND_MOE_SPEC.md     # Latency Decomposition & MoE Routing Specification
    ├── DISPATCH_PROFILER_REPORT.md            # Vulkan & CPU Dispatch Profiler Analysis
    ├── HOMOLOGATION.md                        # Model & Architectural Homologation Matrix
    ├── INT4_PIVOT_REPORT.md                   # Native INT4 SPIR-V Hot Stratum Migration
    ├── MOE_FOUNDATION_REPORT.md               # Sparse Mixture-of-Experts Foundation
    ├── PYO3_BINDINGS_REPORT.md                # Python PyO3 C-Extension Bindings
    ├── SINGLE_SUBMIT_FEASIBILITY.md           # Single-Submit GPU Batching Analysis
    └── VULKAN_INT4_REPORT.md                  # Vulkan INT4 Bug Isolation & Pre-Recording Pipeline
│
├── 09_aot_compiler_and_moe_tiering_unification/# AOT Compiler & Tri-Attractor MoE Tiering Fusion
│   └── 09_aot_compiler_and_moe_tiering_unification.md # Unified Spec, Single-Extent 4096B & Parity Proofs
│
├── 10_vulkan_vram_moe_pipeline_and_quality_alignment/ # Release v0.0.1: Full VRAM Graph & Parity
│   └── 01_full_vram_pipeline_and_quality_alignment.md # 100% VRAM Single-Submit, Fused MoE, FP16 KV-Cache & QK-Norm
│
├── 11_portable_vulkan_compute_and_viability/  # Portable Vulkan 1.3 Heterogeneous Compute & Viability
│   └── 01_portable_vulkan_compute_and_viability.md # 9-Stage Viability Battery, Roofline & MoE Sparsity
│
├── 12_universal_model_generalization/         # Universal Model Generalization & Runtime Invariants
│   └── 01_dynamic_geometry_and_runtime_invariants.md # Modulo-64 Rule, Dynamic Scaling & VRC6 Invariants
│
└── updates/                                   # Roadmap Updates, Engineering Changelog & Empirical Benchmarks
    ├── README.md                              # Master Roadmap Updates Index
    ├── 01_phase1_hygiene_cli_and_audit_fixes.md # Phase 1: CLI Hygiene, Real Device Telemetry & Audit 20 Strictness
    ├── 02_phase2_vulkan_batched_prefill.md    # Phase 2: Vulkan 1.3 Batched Prefill (Tiled GEMM + Causal SDPA)
    ├── 02b_forensic_coherence_audit_and_fixes.md # 4-Way Forensic Coherence Audit & Root-Cause Fixes (Granite & OLMoE)
    ├── 03_hermes_systemd_service_and_clifford3_gpu_analysis.md # Hermes systemd Service, Clifford3 GPU Analysis & Launch Guide
    └── 04_phase4_clifford3_algebraic_gpu_acceleration_and_hermes_audit.md # Clifford3 Algebraic GPU Acceleration (102.4 tok/s) & Hermes E2E Tool Loop Audit
```

---

## Architecture at a Glance

VersorC implements two distinct high-performance paths:
1. **Dense INT4 Path:** Evaluates feed-forward network layers packed in symmetric INT4 (`VrcAsym64`, 4.02 bpw) with randomized Hadamard rotation (IP-RHT) directly in registers via AVX2 integer FMA (`VPMADDUBSW`/`VPMADDWD`) or Vulkan SPIR-V compute shaders.
2. **MoE Multi-Strata & VRAM Graph Path (v6 Container):** Executes sparse Mixture-of-Experts models (OLMoE-1B-7B, DeepSeek-MoE 16B, Qwen3-Next 46 GB) using:
   - Dedicated GPU VRAM for the full forward pass (`VramFullModelPipeline`), issuing 1 command submission (`vkQueueSubmit`) per token with zero CPU ping-pong.
   - Hardware-fused SPIR-V compute kernels for Top-$K$ router softmax, SwiGLU Gate/Up projection, and down-projection accumulation.
   - Half-precision IEEE 754 FP16 packed KV cache (`kv_cache_store_f16.comp`, `attention_sdpa_f16.comp`), saving 50% memory bandwidth and 1.0 GB host RSS.
   - Physical tier store (`PhysicalTierStore`) orchestrating large MoE weights across VRAM (Hot), pinned host DRAM (Warm), in-memory LZ4 ZRAM (Cool), and NVMe Direct I/O via Linux `io_uring` and `MADV_WILLNEED` lookahead prefetching.

---

## Chapter status (verified against the shipped build)

| Chapter | Status |
|---|---|
| `02_quantization/01_gosset_e8_lattice_quantization.md` | Archived — the "E8" codebook is a 7-bit hypercube sign code and is not used by the INT4 encoder |
| `02_quantization/02_maddness_lut_gemm_acceleration.md` | Corrected — integer MACs, not multiplication-free |
| `03_routing/01_closed_form_ridge_routing.md` | Retired — recall 0.264 vs 0.20 chance |
| `03_routing/02_lsh_hyperbolic_routing.md` | Retired — dead code, removed |
| `03_routing/03_lookahead_and_access_coalescence.md` | Archived — coalescer in `core/archive_legacy`, feature-gated |
| `03_routing/04_kv_cache_sparsity_and_compression.md` | **Updated (v0.0.1)** — FP16 IEEE 754 packed KV cache implemented in Vulkan (`kv_cache_store_f16.comp` and `attention_sdpa_f16.comp`), halving memory bandwidth and saving 1 GB host RSS |
| `03_routing/05_mixture_of_experts_double_sparsity.md` | **Current (v6)** — Full MoE execution implemented and verified: fused Vulkan SPIR-V kernels (`moe_router_topk.comp`, `moe_gate_up_batched.comp`, `moe_down_batched.comp`) for OLMoE (66.8 tok/s) and multi-strata `PhysicalTierStore` routing for 46 GB Qwen3-Next (Top-10 of 512 routed experts) |
| `05_runtime/02_async_gpu_cpu_execution_bridge.md` | Unwired — orchestration is 1.7 % of token time |
| `05_runtime/04_llamacpp_symbiotic_interception.md` | Archived — C++ bridge was never compiled |
| `05_runtime/05_speculative_tree_decoding.md` | Not implemented |
| `05_runtime/06_dynamic_autotuning_feedback_loop.md` | Not implemented |
| `01_foundations/01_geometric_algebra_and_clifford.md` | **Split Status** — `DualRotor` 2-bit path archived (`archive_legacy`); `Clifford3` (`DyadicWalshVersor` FWHT + 3-bit Lloyd-Max via `versorc-math v0.1.2`) active on AVX2 and Vulkan 1.3 (`dyadic_fwht.comp`, `clifford3_gemv.comp`) |
| `01_foundations/03_puf_nco_hardware_signatures.md` | Corrected — deterministic ARX hash, no silicon entropy |
| `06_container/01_canonical_vrc_container_format.md` | **Current** — v4 container format (64-byte hot-block header, 4.02 bpw) |
| `07_verification/*` | **Current** — drives the audit suite |
| `09_aot_compiler_and_moe_tiering_unification/*` | **Current** — v6 autonomous `.vrc` container, AOT compiler, zero-GGUF execution |
| `10_vulkan_vram_moe_pipeline_and_quality_alignment/*` | **Current** — Release v0.0.1: 100% VRAM single-submit graph, fused MoE, calibrated QK-Norm (66.8 tok/s) |
| `11_portable_vulkan_compute_and_viability/*` | **Current (`v0.1.0`)** — 9-stage viability battery, unified Vulkan 1.3 / SPIR-V heterogeneous execution (NVIDIA dGPU + AMD Radeon iGPU), MoE roofline & energy metrics |
| `12_universal_model_generalization/*` | **Current (`v0.1.0`)** — Modulo-64 silicon alignment, dynamic VRC6 hyperparameter serialization (`embedding_scale`, `residual_scale`, `attention_scale`, `logit_scale`), bounded context budgeting, and structured tool-call normalization |

---

## Engineering Issues Resolved & Active Roadmap (`v0.1 → v0.2`)

This tracker summarizes the concrete technical failures encountered during development, how each was diagnosed and resolved, and the known limitations targeted for `v0.2`:

### Resolved Engineering Issues (`v0.1.0`)

| Area | Symptom / Failure Observed | Root Cause & Verified Resolution | Reference |
| :--- | :--- | :--- | :--- |
| **Low-Bit E8 Quantization** | Legacy 1 KiB E8 LUT collapsed coherence (`cos = 0.694`) | Replaced by true Conway–Sloane $D_8 + \frac{1}{2}\mathbf{1}$ **`E8-DP4A`** (`2.25 bpw`, zero-LUT HW `dotPacked4x8`, `cos = 0.9660`) | [`08_reports_and_audits/ACS_L1_EMPIRICAL_AUDIT.md`](08_reports_and_audits/ACS_L1_EMPIRICAL_AUDIT.md) |
| **Non-Standard MoE Scaling** | Granite 3.1 MoE emitted garbled tokens when serialized to `.vrc` | Embedded `embedding_scale`, `residual_scale`, `attention_scale`, `logit_scale` into VRC6 header (`Invariant B`) | [`12_universal_model_generalization/01_dynamic_geometry_and_runtime_invariants.md`](12_universal_model_generalization/01_dynamic_geometry_and_runtime_invariants.md) |
| **64K Agent Context in 6 GB VRAM** | Agent harnesses (Hermes v0.23.4) enforce `>= 64,000` ctx; `Q8` KV exceeded VRAM | Added real `65,536`-token **`TurboQuant64`** (`4.50 bpw`, `1.125 GiB` Granite-3B / `1.69 GiB` Qwen3-30B) + `/v1/models`, `/props`, `/api/show` real `n_ctx` advertisement | [`07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md`](07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md) |
| **Qwen3 Multi-Turn Template Deadlock** | Server hung on Turn 2 of Qwen3 conversations containing `</think>` | Added Python string/map methods (`.split()`, `.lstrip()`, etc.) to `minijinja` + released `template_pool()` `MutexGuard` before any fallback | `crates/versorc-cli/src/chat_template.rs` |
| **Sidecar KV Cache Thrashing** | Background 258-token title probes wiped 13.7K agent KV prefixes | Multi-slot LRU host-DRAM KV prefix pool preserves and restores `99.3%` (`13,678/13,768`) prefix state across sidecar calls | `crates/versorc-runtime/src/deepseek.rs` |
| **Vulkan ABI Stack Overwrite** | Release `SIGSEGV` in `vkGetPhysicalDeviceProperties` on NVIDIA | Fixed `VkPhysicalDeviceProperties` alignment & size (`812 B → 824 B`) with compile-time `const assert!` | `crates/versorc-core/src/hal/vulkan.rs` |
| **Portable x86_64 AVX2 Alignment** | `SIGSEGV` under portable builds without `-C target-cpu=x86-64-v3` | Replaced aligned `_mm256_load_si256` with unaligned `_mm256_loadu_si256` | `crates/versorc-core/src/math/lut_gemm_avx2.rs` |

### Open Engineering Challenges & `v0.2` Roadmap

| Priority | Known Limitation in `v0.1.0` | Planned Engineering Direction (`v0.2`) |
| :--- | :--- | :--- |
| **P1** | Long-context (`13K–64K`) `TurboQuant64` decode drops from `28 tok/s` to `10.7–11.9 tok/s` and cold 12K prefill takes `~215 s` due to per-tile inverse FWHT on $K$ | Exploit FWHT orthogonality ($\langle Hq, Hk \rangle = \langle q, k \rangle$): rotate $Q$ once and compute dot products directly in the Hadamard domain to cut long-context attention cost ~2× |
| **P2** | On 6 GB dGPU at 64K `Qwen3-30B`, ~183 `Clifford4` experts overflow Tier-0 into Tier-2 DDR5 because Tier-1 iGPU currently binds a single cold codec (`E8-DP4A`) | Support mixed-codec (`C4 + E8`) cold arenas on Tier-1 iGPU UMA+GTT |
| **P3** | Linux-only (`x86_64` / `aarch64`) in `v0.1.0` (`io_uring`, `sysfs`, Linux VMM calls) | Abstract platform HAL for Windows (`x86_64`) and macOS (MoltenVK / Metal) |
| **P4** | Distribution via GitHub Releases + Hugging Face + Zenodo (`v0.1.0`) | Publish `versorc-math` + workspace crates to `crates.io` and enable automated PyPI Trusted Publishing for `versorc-moe` |

---

## Measured State of the Shipped Engine (`v0.1.0`)

All figures measured on a consumer laptop (AMD Ryzen 7 6800H · NVIDIA RTX 4050 Laptop 6 GB · AMD Radeon 680M iGPU · 16 GB DDR5 · Ubuntu Linux · Vulkan 1.3):

- **Granite-3.1-1B-A400M** *(100% VRAM, `Q8` 4K):* **`235.0–325.3 tok/s`** decode · **`1,491.0 tok/s`** prefill · `0` `majflt`
- **Granite-3.1-3B-A800M** *(100% VRAM, `Q8` 4K / `TQ64` 64K):* **`164.2–198.9 tok/s`** decode · **`777.5 tok/s`** prefill · `2.91 GiB` VRAM at real `65,536` ctx (`0.73 s` Turn-2 KV hit at 17.4K)
- **OLMoE-1B-7B** *(100% VRAM, `C4-DP4A` / `Mixed C4+E8`, `Q8` 4K):* **`164.9–174.0 tok/s`** decode · **`648.3–675.5 tok/s`** prefill · `2.78–3.6 GB` VRAM
- **Qwen3-30B-A3B** *(Dual-GPU Strata `C4+E8`, 4K `Q8` & 64K `TQ64`):* **`29.3–31.6 tok/s`** decode (`163.2 tok/s` prefill) at 4K; **`27.0–28.3 tok/s`** (`10.7–11.9 tok/s` at 13.7K ctx, `99.3%` KV cache reuse across sidecars, `5.12 GiB` VRAM + `4,864` iGPU UMA/GTT + `183` DDR5) at real `65,536` ctx
- **Portable Vulkan 1.3 & Multi-Protocol Agent Server:** Single pure-Rust binary serving OpenAI (`/v1/chat/completions`, `/v1/models`), Anthropic (`/v1/messages`), and Ollama (`/api/chat`, `/api/show`), plus native Python bindings (`import versorc_moe`, verified at `161.6 tok/s` @ 64K).
