# Llama.cpp Symbiotic Graph Interception and FFI Bridge

> **STATUS — ARCHIVED — never compiled.** `llama_bridge.cpp` had no `build.rs`, no `cc` invocation and no vendored `llama.h`; it moved to `archive_legacy/versorc-bridge-cpp/`.


## 1. Non-Invasive Graph Hooking Architecture

Rather than replacing or re-implementing entire transformer runtimes, VersorC acts as a symbiotic accelerator that intercepts standard ggml/llama.cpp computation graphs at runtime:

```
[llama.cpp / Ollama Engine]
           │
           ▼
[ggml_graph_compute()]
           │
           ├─ (Attention / Norm / Embedding) ──> Native llama.cpp CPU/CUDA path
           │
           └─ (SwiGLU FFN Layer) ──────────────> [VersorC Symbiotic Interceptor]
                                                         │
                                                         ├─ Hot Stratum ──> Vulkan SPIR-V (VRAM)
                                                         └─ Cold Stratum ─> AVX2 E8 Lattice (Host)
```

### 1.1. Zero-Allocation Graph Substitution

The hook intercepts the FFN subgraph:
1. `ffn_gate`: $x W_{\text{gate}}$
2. `ffn_up`: $x W_{\text{up}}$
3. `ffn_down`: $(\text{SiLU}(g) \odot u) W_{\text{down}}$

Instead of executing three consecutive dense matrix multiplications, the VersorC hook intercepts the intermediate pointer to $x$, dispatches the dual-stratum pipeline, and writes the output directly into the residual accumulator buffer of `ffn_down`.

### 1.2. Fallback Guarantees

If the input context sequence length exceeds the single-token prefill window ($B > 1$) or if a required device encounters an out-of-memory condition:
- The hook safely returns `GGML_STATUS_FALLBACK`.
- The native llama.cpp computation graph proceeds unchanged without process termination or output corruption.
