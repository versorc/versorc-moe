# VersorC MoE Architectural & Mathematical Documentation

Welcome to the technical documentation of **VersorC MoE: Distributed Post-Tensor Mixture-of-Experts Engine & Universal Hardware Acceleration Layer (v0.0.1)**.

> **Reading note & Architectural Evolution.** This repository has evolved across three core milestones:
> 1. **Dense INT4 Milestone (v4 Container):** Symmetric/asymmetric INT4 FFN (`VrcAsym64`, 36 B / 64 weights = 4.50 bpw; 4.02 bpw effective container with hot/cold split) with in-register AVX2 micro-kernels and IP-RHT rotation on Qwen2.5-Coder-1.5B.
> 2. **MoE Single-Submit VRAM & Multi-Strata Milestone (v6 Container / Release v0.0.1):** Native VRAM single-submit Vulkan graph execution (`VramFullModelPipeline`), hardware-fused MoE SPIR-V compute kernels, IEEE 754 FP16 KV-Cache, and architectural QK-Norm calibration for OLMoE-1B-7B, plus multi-strata `PhysicalTierStore` (VRAM -> DRAM -> ZRAM LZ4 -> NVMe Direct I/O via `io_uring`) for larger sparse models.
> 3. **Clifford3 Geometric Milestone (`.vrc` v6 `--clifford3` + Vulkan 1.3 SPIR-V):** Uses [`00_versorc-math`](../../00_versorc-math) (`versorc-math v0.1.2`) `DyadicWalshVersor` FWHT rotations and 3-bit Lloyd-Max `Clifford3BitCacheLine64` blocks (64 B / 128 weights = 4.00 bpw, `-11.11%` byte footprint vs. `VrcAsym64`) executed on AVX2 and Vulkan 1.3 SPIR-V (`dyadic_fwht.comp`, `clifford3_gemv.comp` in `VulkanTriAttractorPipeline` and `VramFusedMoePipeline`).
>
> Early prototypes such as the 2-bit `DualRotor` value path (`0.7936` cosine) were benchmarked and superseded (`archive_legacy`). See `08_reports_and_audits/` and `crates/versorc-audit/tests/audit_vrc_clifford3_e2e.rs`.

This documentation is structured conceptually and modularly across seven core architectural domains:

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
├── 11_cross_vendor_vulkan_and_competitive_viability_battery/ # Cross-Vendor Vulkan 1.3 & Viability
│   └── 01_competitive_viability_and_cross_vendor_vulkan.md # 9-Stage Viability Battery, Zero CUDA, Roofline & Sparsity
│
├── 12_universal_model_generalization_and_zero_mock_mandate/ # Universal Generalization & Physical Verification
│   └── 01_generalization_and_zero_mock_architecture.md # Modulo-64 Silicon Rule, Dynamic Scaling Hyperparameters & VRC6 Specs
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
| `11_cross_vendor_vulkan_and_competitive_viability_battery/*` | **Current** — Release v0.0.1: 9-stage competitive viability battery, 100% vendor-agnostic Vulkan 1.3 / SPIR-V execution (NVIDIA dGPU + AMD Radeon iGPU), 85.4 tok/s sustained decode (361.3 GB/s equivalent dense bandwidth), 5.02x Turn-2 prefix cache reuse, 0.705 J/tok (5,109 tok/Wh) |
| `12_universal_model_generalization_and_zero_mock_mandate/*` | **Current** — Universal Generalization & Physical Silicon Verification: Modulo-64 silicon rule, dynamic hyperparameter serialization in VRC6 headers (`embedding_scale`, `residual_scale`, `attention_scale`, `logit_scale`), generalized context budgeting, zero placeholder fallbacks |

---

## Measured state of the shipped engine

- **Dense INT4 Path:** 3.38 ms/FFN layer, 10.5 tok/s (FFN) / ~7.3 tok/s (E2E), cosine 0.9766, 4.02 bpw on Qwen2.5-Coder-1.5B.
- **MoE Vulkan Graph Path:** 85.4 tok/s sustained decode throughput (361.3 GB/s equivalent dense bandwidth), 11.62 ms median inter-token latency (9.8% jitter), 0 major page faults during decode, 5.02x Turn-2 KV-cache prefix speedup on OLMoE-1B-7B-0924.
- **Cross-Vendor Portability:** 100% vendor-agnostic Vulkan 1.3 + Khronos SPIR-V execution concurrently verified on NVIDIA RTX 4050 Laptop GPU (Wave32, ReBAR) and AMD Radeon 680M iGPU (Wave64, UMA Zero-Copy) with zero proprietary CUDA runtime dependencies (`cudart=false`).
- **Universal Agent Server:** Zero-C++ pure Rust HTTP server fully interoperable with OpenAI SSE streaming, Tool / Function Calling extraction, and Ollama NDJSON APIs.
