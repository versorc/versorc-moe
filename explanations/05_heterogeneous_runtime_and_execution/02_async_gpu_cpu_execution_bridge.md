# Asynchronous GPU-CPU Execution Bridge and Concurrency

> **STATUS — UNWIRED — feature-gated.** `AsyncExecutionCoordinator` is referenced only by an audit test; the engine submits and waits on a fence per layer. Orchestration measures 1.7 % of token time, so the split buys nothing measurable today.


## 1. Dual-Stratum Execution Timeline

VersorC splits each transformer SwiGLU layer into two disjoint mathematical domains executed concurrently across heterogeneous silicon:

```
Timeline for Token t, Layer l:
Time: 0 µs ---------------- 50 µs ---------------- 150 µs ---------------- 200 µs
GPU:  [-- DMA x (3.5 KB) --][==== Hot Stratum (Vulkan SPIR-V) ====]-- Complete --
CPU:  [-- W_ridge Route --][======== Cold Stratum (AVX2 VPSHUFB) ========]-- Complete --
Sync:                                                                     [Add Y_hot + Y_cold]
```

### 1.1. Overlapping Memory and Compute

1. **GPU Dispatch:** The CPU copies the 3.5 KiB activation vector $x$ to the GPU input buffer and immediately submits the compute command buffer asynchronously.
2. **Concurrent CPU Execution:** While the GPU evaluates the hot neurons in VRAM, the host CPU evaluates the $W_{\text{ridge}}$ routing matrix, selects the top-$k$ cold clusters, and computes $E_8$ lattice lookups in L1d/L2 caches.
3. **Reduction:** Both devices write to separate destination buffers. When both complete, the host adds the two vectors:
   $$y_{\text{final}} = y_{\text{hot}} + y_{\text{cold}}$$
   taking less than $1.2\text{ }\mu\text{s}$ for $d_{\text{model}} = 4096$.

---

## 2. Lock-Free Synchronization via Atomic Flags

To coordinate execution between CPU worker threads and GPU Vulkan queues without mutex locks or kernel context switches:
- The `AsyncExecutionCoordinator` uses atomic integers (`AtomicU32`, `AtomicBool`) with `Ordering::Acquire` and `Ordering::Release`.
- Thread wait states use low-latency CPU pause primitives (`std::hint::spin_loop()` issuing `_mm_pause`), preventing thread sleep transitions and preserving microarchitectural branch prediction state.
