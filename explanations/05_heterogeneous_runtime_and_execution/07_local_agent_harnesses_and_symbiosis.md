# Local Agent Harnesses, Symbiotic Interception & Abliterated Models

## 1. Flagship Model Selection for Local Software Engineering

To demonstrate VersorC's **13.93x asymmetric compression** and its ability to bypass the GPU memory wall on 6 GB–8 GB consumer hardware (e.g., NVIDIA GeForce RTX 4050 Laptop), candidate models must satisfy three criteria:
1. **Uncensored/Abliterated Weights**: Freedom from moralizing refusal refusals during systems engineering, kernel development, reverse engineering, and security research.
2. **Dense SwiGLU Architecture**: Native compatibility with VersorC's 2D GGUF parser (`blk.L.ffn_gate`, `blk.L.ffn_up`, `blk.L.ffn_down`) requiring zero compiler modifications.
3. **High Coding Benchmark Accuracy**: Proven capability on HumanEval, SWE-Bench, and multi-file agentic refactoring.

### 1.1. Candidate Evaluation Matrix (October 2026)

| Candidate Model | Parameter Topology | Code Benchmark | Baseline GGUF (Q4_K_M) | VersorC Hybrid Allocation (.vrc) |
| :--- | :--- | :--- | :--- | :--- |
| **`huihui-ai/Qwen2.5-Coder-14B-Instruct-abliterated`**<br>*(Recommended Flagship for Demo)* | **14.7B Dense**<br>(48 Layers SwiGLU,<br>$d_{\text{model}}=5120$, $d_{\text{ff}}=13824$) | **89.6% HumanEval**<br>(Outperforms original GPT-4; native FIM & Tool Calling) | **~9.5 GB**<br>Exceeds 6 GB VRAM; spills to host RAM via PCIe, dropping Ollama throughput to $\sim 6\text{ tok/s}$. | **~2.1 GB Hot (Tier 0 VRAM)**<br>**~1.25 GB Cold (Tier 2 DRAM)**<br>Fits completely in 6 GB VRAM with 3.9 GB headroom for OS and desktop display. |
| **`huihui-ai/Huihui-Qwen3.8-27B-abliterated`** | **27B Dense**<br>(Selective ablation in layers 18–51) | Top-1 Dense Generalist & Code in October 2026 | **~16.5 GB**<br>Cannot run on 6 GB–12 GB GPUs without catastrophic PCIe offloading. | **~3.8 GB Hot (Tier 0 VRAM)**<br>**~2.4 GB Cold (Tier 2 DRAM)**<br>Runs smoothly inside an 8 GB–16 GB laptop ecosystem. |
| **`huihui-ai/Qwen3-Coder-30B-A3B-Instruct-abliterated`** | **30.5B MoE**<br>(3.3B active per token,<br>64 experts, Top-4) | State-of-the-art SWE-Bench Agentic | **~19.0 GB**<br>Massive disk and memory footprint despite low active compute. | Requires MoE 3D tensor extraction (`ffn_*_exps`) in `versorc-compiler`. |

### 1.2. Tactical Verdict for Immediate Launch

The immediate flagship choice is **`Qwen2.5-Coder-14B-Instruct-abliterated`**:
- **Zero Compiler Changes Required**: Employs standard 2D SwiGLU matrices processed natively by `VrcCompiler`.
- **Immediate Value Proposition**: A 14.7B state-of-the-art coding model that normally chokes an entry-level developer laptop in Ollama runs at wire speed within VersorC's dual-stratum container.

---

## 2. Forensic Audit: Symbiotic Integration with Ollama & llama.cpp

### 2.1. The Graph Interception Wall in ggml / Ollama

Ollama packages its own C++ runner derived from `llama.cpp`. When loading a model, it constructs an immutable computation graph (`ggml_cgraph`):

$$\mathbf{h}_1 = \text{SiLU}(\mathbf{x} \mathbf{W}_{\text{gate}}^T) \odot (\mathbf{x} \mathbf{W}_{\text{up}}^T)$$
$$\mathbf{y} = \mathbf{h}_1 \mathbf{W}_{\text{down}}^T$$

Compiling `crates/versorc-bridge-ffi` produces a standalone shared object (`libversorc_bridge_ffi.so`), but the host engine will continue executing its standard GEMM kernels unless explicitly redirected.

There are two distinct architectural pathways to establish runtime symbiosis:

```
Ruta A: Dynamic Library Interception
[ Ollama / llama.cpp Binary ]
          │
          ▼  (LD_PRELOAD=libversorc_bridge_ffi.so)
[ Hook: ggml_backend_graph_compute() ]
          │
          ├── Layer is Attention / Norm ──► Pass-through to native GGML
          └── Layer is SwiGLU FFN ────────► Intercept pointers & dispatch VrcRuntimeEngine

Ruta B: Native Universal API Server
[ Agent Harness: Cline / Aider / Goose ]
          │  HTTP POST /v1/chat/completions (Port 11434)
          ▼
[ versorc-cli serve (Rust HTTP Server) ]
          │
          ├── Tokenizer + Attention + KV-Cache ──► llama-cpp-2 FFI (20% of weights)
          └── 48 SwiGLU FFN Layers ──────────────► VrcRuntimeEngine via .vrc (80% of weights)
```

#### Route A: Zero-Invasive `LD_PRELOAD` Hook
- Injects a dynamic symbol interposition hook over `ggml_backend_graph_compute` or `ggml_graph_compute_with_ctx`.
- When the hook encounters nodes matching the layer dimensions $(d_{\text{model}}, d_{\text{ff}})$, it redirects the source and destination pointers directly to `versorc_context_forward_ffn` and marks the GGML nodes as completed.
- **Advantage**: Requires zero changes to the user's Ollama installation.

#### Route B: Clean Universal Server (`versorc-cli serve`)
- Runs a high-performance HTTP server in Rust exposing both OpenAI-compatible (`/v1/chat/completions`) and Ollama-compatible (`/api/generate`, `/api/chat`) endpoints.
- Evaluates Attention, RoPE, and KV-cache via a lightweight llama.cpp embedding context, while routing all 48 SwiGLU FFN layers (which constitute ~80% of total model weights) to `VrcRuntimeEngine`.
- **Advantage**: Immune to internal ABI breakages between Ollama and llama.cpp releases.

---

## 3. The Complete Transformer Loop

Benchmarking FFN layers in isolation (`forward_layer`) validates computational throughput. However, serving interactive agentic prompts requires executing the complete Transformer execution pipeline:

```
[ Input Prompt Tokens ]
          │
          ▼
1. Token Embedding Table Lookup: x_0 = Embedding[token_id]
          │
          ▼
2. Input Layer Normalization: x_norm = RMSNorm(x_l)
          │
          ▼
3. Grouped-Query Attention (GQA) with Cl-RoPE & Dynamic KV-Cache
          │
          ▼
4. Residual Sum: x_mid = x_l + Attention(x_norm)
          │
          ▼
5. Post-Attention Normalization: x_ffn_norm = RMSNorm(x_mid)
          │
          ▼
6. VersorC Dual-Stratum FFN Engine: y_ffn = VrcRuntimeEngine::forward_layer(l, x_ffn_norm)
          │
          ▼
7. Residual Sum: x_{l+1} = x_mid + y_ffn
          │  (Repeated across L=48 layers)
          ▼
8. Final RMSNorm + LM Head Projection: logits = LM_Head(RMSNorm(x_L))
          │
          ▼
9. Grammar-Constrained JSON Sampler ──► Output Token (Next token / Tool Call)
```

By retaining the lightweight Attention, Normalization, and KV-Cache steps within the host engine and offloading the heavy FFN blocks to `VrcRuntimeEngine`, VersorC achieves full end-to-end inference while preserving grammar-constrained decoding.

---

## 4. Connection to Open-Source Agent Harnesses

Modern developer tooling for autonomous coding relies on two standardized protocols: the **OpenAI Chat Completions API** and the **Model Context Protocol (MCP)**.

| Agent Harness | Core Role in Development (2026) | Protocol Requirements | VersorC Integration Strategy |
| :--- | :--- | :--- | :--- |
| **Cline / Roo Code**<br>*(VS Code / JetBrains)* | Autonomous coding agent with Plan/Act modes, multi-file workspace editing, and terminal execution. | OpenAI-compatible endpoint (`/v1/chat/completions`) or native Ollama API (`:11434`). | Configure Base URL to `http://localhost:11434/v1` exposed by `versorc-cli serve`. |
| **OpenCode & Aider**<br>*(Terminal CLI Agents)* | Terminal-based Git-aware refactoring agents preferred by systems engineers. | Unified diff / search-and-replace syntax over local OpenAI endpoint. | Export `OPENAI_API_BASE=http://localhost:11434/v1` in terminal session. |
| **Goose (Block) & OpenHands** | Autonomous agents with native support for +70 MCP tool extensions and sandboxed execution. | Strict JSON schema tool calling (`tools: [...]`) with low Time-To-First-Token (TTFT). | `versorc-cli serve` enforces JSON grammar sampling to prevent malformed MCP tool invocations. |
| **Continue.dev** | Inline code completion (Tab-autocomplete) within IDEs. | Fill-In-The-Middle (FIM) endpoint with `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>`. | Expose `/v1/completions` routing prefix/suffix tokens directly to the abliterated model's FIM tokens. |

---

## 5. Tactical Demo Launch Checklist

To deliver a live demonstration where an agent in VS Code (Cline) or terminal (Aider) refactors code at full speed on an RTX 4050 laptop:

1. **Model Packaging**:
   - Download `Qwen2.5-Coder-14B-Instruct-abliterated.Q4_K_M.gguf`.
   - Compile FFN layers to `.vrc`:
     ```bash
     target/release/versorc-cli compile \
       -i models/Qwen2.5-Coder-14B-Instruct-abliterated.Q4_K_M.gguf \
       -o models/Qwen2.5-Coder-14B-Instruct-abliterated.vrc \
       --profile dgpu-laptop \
       --vram-budget 2147483648
     ```
2. **Symbiotic Service Launch**:
   - Start the universal endpoint:
     ```bash
     target/release/versorc-cli serve --port 11434 --model models/Qwen2.5-Coder-14B-Instruct-abliterated.vrc
     ```
3. **Agent Binding**:
   - In Cline or Aider settings, specify `http://localhost:11434/v1` as the model endpoint.
4. **Empirical Telemetry Verification**:
   - Execute an agentic multi-file refactoring prompt.
   - Run `versorc-cli monitor` in parallel to verify:
     - GPU VRAM consumption is pinned at $\le 2.5\text{ GB}$.
     - Host DDR5 transfers are minimized via $E_8$ decompression.
     - Token generation sustains $> 35\text{ tokens/sec}$ on laptop hardware.
     - Generated code compiles cleanly with 0 syntax regressions (verified by QuIP# trace calibration $\gamma_l^*$).
