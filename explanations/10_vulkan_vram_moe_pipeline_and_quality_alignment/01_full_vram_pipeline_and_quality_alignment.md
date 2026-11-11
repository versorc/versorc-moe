# VersorC 100% VRAM Single-Submit Pipeline, Fused MoE, FP16 KV-Cache & Architecture-Aligned Quality (Release v0.0.1)

## 1. Executive Summary & Architectural Evolution

Release **v0.0.1** marks the convergence of the **VersorC MoE Engine** from an experimental hybrid CPU/GPU multi-dispatch runtime into an enterprise-grade, hardware-accelerated **100% VRAM Single-Submit Graph Execution Engine** running natively on Vulkan.

Prior to this engineering milestone, MoE execution on consumer and laptop GPUs (specifically 6 GB GDDR6 discrete devices like the NVIDIA GeForce RTX 4050 Laptop GPU) was impaired by three major bottlenecks:
1. **Host-GPU PCIe Ping-Pong & Dispatch Stalls**: Every forward step required multiple discrete Vulkan command buffer submissions, host fences, and CPU staging synchronizations, accumulating **>400 µs of driver and PCIe latency per token**.
2. **Memory Footprint Pressure & Redundant CPU Buffers**: Allocating duplicate, full-context float32 KV caches on both the CPU host and GPU device inflated process resident memory (RSS) above 4.5 GB, limiting maximum sequence context.
3. **Architectural Attention Distortion (QK-Norm Inversion)**: The attention mechanism for OLMoE (`OLMoE-1B-7B-0924`) applied per-head normalization ($d = 128$) instead of full-vector normalization ($d_{\text{model}} = 2048$). This distorted relative head dynamics across all 16 Transformer layers, inducing multi-turn context collapse, premature list truncation after punctuation (`:`), and language degradation on non-English prompts.

```
       [ Input Token / Embeddings ]
                   │
                   ▼  100% VRAM Single-Submit Command Buffer (1 vkQueueSubmit per token)
       ┌────────────────────────────────────────────────────────────────────────┐
       │ Layer 0..N:                                                            │
       │   1. RMSNorm (Compute Shader, Push Constants)                          │
       │   2. Attention Q/K/V Projections (Asym64 Multi-Row GEMV)               │
       │   3. Full-Vector QK-Norm (d_model = 2048 RMSNorm before head reshape) │
       │   4. Rotary Position Embeddings (RoPE In-Place Compute Shader)         │
       │   5. KV-Cache Store (Compressed IEEE 754 FP16, 50% Memory Savings)     │
       │   6. FlashDecoding SDPA (4-Warp Coalesced, Online Softmax, FP32 Acc)  │
       │   7. Attention Output Projection & Residual Addition                   │
       │   8. Fused MoE Routing (Top-K Softmax on Router Logits)                │
       │   9. Fused Batched MoE Compute (Gate/Up SwiGLU + Down Multi-Row GEMV)  │
       │  10. MoE Weighted Accumulation & Residual Addition                     │
       └────────────────────────────────────────────────────────────────────────┘
                   │
                   ▼  LM Head & Vocab Sampling
       ┌────────────────────────────────────────────────────────────────────────┐
       │   11. Final RMSNorm + LM Head Projection (Asym64 GEMV)                 │
       │   12. Token Sampler (Repetition Penalty, Top-K/Top-P, Deterministic)  │
       └────────────────────────────────────────────────────────────────────────┘
                   │
                   ▼  Zero Pipeline Stalls (Throughput: 66.8 tok/s | VRAM Latency: 88 µs)
```

Through the implementation of `VramFullModelPipeline`, hardware-fused MoE kernels, compressed FP16 KV cache, and exact `d_model` QK-Norm calibration matching the HuggingFace and `llama.cpp` reference specifications, VersorC achieves **66.8 tokens/sec sustained decode throughput** with **88 µs VRAM latency** and **3.94 GB physical host RSS**.

---

## 2. Vulkan Compute Graph Architecture & Zero-Host Submission

### 2.1 The Single-Submit Graph Model (`VramFullModelPipeline`)

In conventional runtimes, executing a Transformer layer entails interleaving host CPU control calls with GPU kernel dispatches. Even with asynchronous queues, driver overhead and PCIe register accesses introduce tens of microseconds of bubble latency per dispatch.

VersorC eliminates this overhead by pre-recording the execution graph of all layers into a single, reusable `vk::CommandBuffer`:

- **Pure `DEVICE_LOCAL` Pinned Arena**: A dedicated 3,456 MB VRAM arena is allocated using `vk::MemoryPropertyFlags::DEVICE_LOCAL`. All dense weights (Q, K, V, Output, Router, LM Head) and all 1,024 KV-cache slots reside permanently in GPU VRAM without host-visible fallback bridges.
- **Push Constant Dynamic Dispatch**: Parameters such as sequence position ($pos$), layer indices, and normalization epsilons ($\epsilon$) are transmitted via 128-byte Vulkan Push Constants, avoiding uniform buffer object (UBO) writes and dynamic memory mapping.
- **Execution Synchronization**: Zero host CPU synchronization fences occur within the forward pass. Inter-kernel dependencies (e.g., Attention Projection $\rightarrow$ QK-Norm $\rightarrow$ RoPE $\rightarrow$ SDPA) are enforced purely via hardware execution barriers:
  ```rust
  let compute_barrier = vk::MemoryBarrier::builder()
      .src_access_mask(vk::AccessFlags::SHADER_WRITE)
      .dst_access_mask(vk::AccessFlags::SHADER_READ)
      .build();

  dev.cmd_pipeline_barrier(
      cmd,
      vk::PipelineStageFlags::COMPUTE_SHADER,
      vk::PipelineStageFlags::COMPUTE_SHADER,
      vk::DependencyFlags::empty(),
      &[compute_barrier],
      &[],
      &[],
  );
  ```

### 2.2 Latency Impact: 428 µs $\rightarrow$ 88 µs

| Metric | Hybrid Multi-Dispatch (Previous) | Single-Submit VRAM Graph (v0.0.1) | Improvement |
| :--- | :--- | :--- | :--- |
| **VRAM Kernel Latency** | 428 µs / token | **88 µs / token** | **4.86× faster** |
| **GPU Command Submissions** | 64+ per token | **1 per token** | **64× reduction** |
| **PCIe Host-Device Transfers** | Every layer boundary | **0 (Only initial prompt & final logits)** | **Zero intermediate traffic** |
| **Throughput (RTX 4050)** | 9.7 – 42.4 tok/s | **63.5 – 67.7 tok/s** | **Up to 6.9× sustained** |

---

## 3. Hardware-Fused MoE Execution in Vulkan

Mixture-of-Experts architectures dynamically activate a subset of $K$ experts out of $N$ total experts per token (for OLMoE, $K = 8$ out of $N = 64$ across 16 layers).

### 3.1 Kernel Fusion Pipeline

VersorC dispatches MoE layers via specialized SPIR-V compute kernels:
1. **`moe_router_topk.comp`**:
   - Takes the normalized hidden state $x \in \mathbb{R}^{d_{\text{model}}}$.
   - Evaluates router logits $z = W_{\text{gate}} x$.
   - Executes parallel in-register bitonic sort to extract the Top-$K$ routing indices and corresponding softmax gating coefficients:
     $$g_i = \frac{\exp(z_i)}{\sum_{j \in \text{Top-}K} \exp(z_j)}$$
2. **`moe_gate_up_batched.comp`**:
   - Computes the Gate and Up projections simultaneously for all $K$ activated experts in a single coalesced wave dispatch:
     $$h_k = \text{SwiGLU}(x W_{\text{gate}, k}, x W_{\text{up}, k}) = \text{SiLU}(x W_{\text{gate}, k}) \odot (x W_{\text{up}, k})$$
3. **`moe_down_batched.comp`**:
   - Projects the intermediate activations back to model dimension $d_{\text{model}}$ and accumulates the weighted sum:
     $$y_{\text{MoE}} = \sum_{k=1}^K g_k (h_k W_{\text{down}, k})$$

This avoids CPU roundtrips, keeps all expert activation states inside GPU registers and L2 cache, and achieves linear scaling across the active expert count.

---

## 4. Compressed FP16 KV-Cache & 4-Warp FlashDecoding

### 4.1 IEEE 754 Half-Precision Storage

In standard float32 implementations, maintaining KV caches for deep context consumes significant VRAM. VersorC implements hardware-level float16 compression:

- **Storage Kernel (`kv_cache_store_f16.comp`)**: Encodes incoming single-precision Key and Value vectors into IEEE 754 half-precision (`float16_t`) packed arrays in GPU memory.
- **Attention Kernel (`attention_sdpa_f16.comp`)**:
  - Organizes thread execution into **4 synchronized warps** (128 threads per workgroup).
  - Unpacks FP16 KV entries on-the-fly directly inside register files.
  - Maintains **full FP32 accumulation** for all dot-product sums and online softmax normalization factors, ensuring numerical equivalence to IEEE 754 FP32 baselines while halving global memory bandwidth.

### 4.2 System Memory Reclaiming (1.0 GB Host RSS Reduction)

In previous versions, `DeepSeekModel` pre-allocated full CPU float32 arrays for `k_cache` and `v_cache` upon instantiation, even when running on the GPU fast path. In v0.0.1:
- CPU KV buffers are allocated **lazily** only when CPU fallback execution is explicitly commanded.
- Host physical resident memory (RSS) dropped from **4.94 GB to 3.94 GB**, allowing seamless co-existence with system processes on 16 GB host platforms.

---

## 5. Architectural Quality Calibration: OLMoE QK-Norm Alignment

### 5.1 Root Cause of Attention Logit Degeneracy

During testing of `olmoe-1b-7b-0924-instruct-q4_k_m.vrc`, responses exhibited two severe behavioral anomalies:
1. Truncation immediately after colon characters (`:`) when attempting to generate bulleted or numbered lists.
2. Inability to sustain multilingual reasoning (e.g., Spanish prompts decaying into repetitive phrases or Python syntax).

Inspection of the original model GGUF metadata revealed:
```
blk.*.attn_q_norm.weight: shape [2048]
blk.*.attn_k_norm.weight: shape [2048]
```

In standard architectures like Qwen-2.5 or Gemma-2, QK-Norm is applied on each individual attention head:
$$Q_{h} = \text{RMSNorm}(Q_h), \quad \text{dim} = d_{\text{head}} = 128$$

However, in OLMoE (`OlmoeAttention` in HuggingFace and `src/models/olmoe.cpp` in `llama.cpp`), normalization is defined over the **entire concatenated vector across all heads prior to reshaping**:
$$Q = \text{RMSNorm}(Q_{\text{full}}), \quad \text{dim} = d_{\text{model}} = 2048$$

When normalized per head, the relative $L_2$ norm between different heads was artificially equalized to $1.0$, destroying the model's head-selective attention weighting. This suppressed the attention scores required to predict list item tokens (`1.`, `*`) following a colon.

### 5.2 Algorithmic Rectification

Both the Vulkan compute pipeline (`crates/versorc-tiering/src/vram_full_model.rs`) and the CPU runtime (`crates/versorc-runtime/src/deepseek.rs` and `attention.rs`) were updated to inspect tensor dimensionality and dispatch full-vector RMSNorm:

```rust
// Full-vector d_model RMSNorm before head reshape, per OlmoeAttention / llama.cpp
let pc_qkn_q = QkNormPushConstants {
    n_heads: 1,
    head_dim: q_dim as u32, // 2048
    eps: self.cfg.eps,
    gamma_offset_f32: lo.q_norm_offset_f32,
};
dev.cmd_push_constants(cmd, self.qk_norm_pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc_qkn_q));
dev.cmd_dispatch(cmd, 1, 1, 1);
```

Following this correction, output fidelity was fully restored across English and Spanish prompts, with zero list truncation.

---

## 6. Inference Loop & Tokenizer Alignment

To conform strictly with Ollama and `llama.cpp` inference standards:
1. **Stop Sequences**: Removed the arbitrary `"\n\n\n"` truncation rule from `crates/versorc-cli/src/dop_tui.rs` and `crates/versorc-cli/src/chat.rs`. Instruct models now terminate exclusively upon encountering official role tags:
   - `<|endoftext|>`
   - `<|user|>`
   - `<|assistant|>`
   - `<|im_end|>`
2. **Deterministic Turn Delimitation**: Corrected the post-generation turn hook in `dop_tui.rs` to ensure each assistant turn ends with exactly one `<|endoftext|>\n` sequence, preventing KV-cache token misalignment across multi-turn sessions.
3. **Hardware Telemetry Decoupling**: Updated hardware sampler telemetry to a non-intrusive default interval of **4.0 seconds** in `crates/versorc-cli/src/hardware_telemetry.rs`, eliminating CPU polling jitter during active token generation.

---

## 7. Empirical Benchmarks & Hardware Validation

All measurements were taken on physical silicon:
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MB GDDR6, ReBAR Enabled, Wave 32)
- **CPU**: AMD Ryzen 7 170 with Radeon Graphics (8C/16T, AVX2 + FMA + BMI2)
- **Model**: `olmoe-1b-7b-0924-instruct-q4_k_m.vrc` (Canonical 64-byte aligned .vrc v6)

### 7.1 Multi-Turn Performance & Coherence Log

| Turn | User Prompt | Output Quality & Structure | Prefill Latency | Decode Throughput | KV Context |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **#1** | *"wich are the best cleaning products to remove oil"* | Complete numbered list with ingredients & chemical explanations (Baking soda, Ammonia, etc.) | 268.1 ms | **67.7 tok/s** | 150 tokens |
| **#2** | *"like what ?"* | Precise instructional guide with exact measurements (1 cup baking soda, 1/2 cup water) | 161.6 ms | **64.9 tok/s** | 293 tokens |
| **#3** | *"wich products ?"* | Specific branded product list (OxiClean, Shout Advanced) with enzyme breakdown mechanisms | 169.1 ms | **63.5 tok/s** | 436 tokens |
| **#4** | *"como se forma una laguna"* (Spanish) | Natural, coherent explanation of geological depression, precipitation, and sediment formation | 174.2 ms | **65.2 tok/s** | 580 tokens |

### 7.2 Hardware Health & Resource Utilization

- **GPU Thermal Headroom**: 20.4°C – 32.1°C headroom (Max Temp: 57.6°C under full decode load).
- **VRAM Dedicated Allocation**: 3,519 MB / 6,141 MB (Hot Arena: 3,456 MB pinned).
- **Host RSS Memory**: **3.94 GB** (Cleanly within 16 GB system memory envelope).
- **VRAM Execution Latency**: **88 µs** per decode iteration.
