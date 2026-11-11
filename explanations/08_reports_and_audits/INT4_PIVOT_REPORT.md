# Pivot to 100 % INT4 — Execution Report

**Branch:** `main` · uncommitted · **Suite:** `cargo test --workspace` → **168 passed, 0 failed, 6 ignored, exit 0**
**Release build:** `cargo build --release --workspace` → **0 errors, 0 warnings**

---

## 1. Measured outcome

| Metric | Before (3.18 bpw, 2-bit cold) | After (4.02 bpw, 100 % INT4) | Δ |
|---|---:|---:|---:|
| Container | 460,126,528 B | 581,075,776 B | +26.3 % |
| FFN layer, CPU (`bench`) | 19,406 µs | **3,753 µs** | **5.17×** |
| FFN layer, GPU (`bench`) | 20,555 µs | **3,436 µs** | **5.98×** |
| FFN layer, autopsy roll-up | 14,291 µs (CPU) / 15,375 (GPU) | **3,274 µs** | **4.37×** |
| Throughput, CPU | 1.8 tok/s | **9.5 tok/s** | 5.3× |
| Throughput, GPU | 1.7 tok/s | **10.4 tok/s** | 6.1× |
| Chat end-to-end | 1.6 tok/s | **7.3 tok/s**, coherent | 4.6× |
| Cold stratum share of layer | 96 % | **0.0 %** | — |

Container geometry after the pivot:

```
hot_ratio       : 100.0 %
layer 0         : hot_neurons=8960  cold_clusters=0  hot_bytes=20,751,424 B  ridge_bytes=0  cold_bytes=64 B
```

---

## 2. Task 2 — Compiler and runtime now 100 % INT4

**Compiler** (`crates/versorc-compiler/src/vrc_compiler.rs`)
- `MAX_HOT_RATIO` 0.25 → **1.0**.
- At `--hot-ratio 1.0` the tiering solver emits `n_hot = d_ff`, `n_cold = 0`, `ridge = 0 B`, and a 64-byte cold header only. Gamma calibration falls through to the `1.0` branch because `cold_hat_sq ≈ 0`, which is correct when there is no cold stratum.
- IP-RHT retained: `VRC_ROTATION_SEED` still rotates activations at runtime and weights AOT; measured cost 2.8 µs/layer.

**Runtime** (`crates/versorc-runtime/src/engine.rs`)
- One projection path: `VulkanInt4Executor::execute_layer` writes the whole FFN into `scratchpad.hot_out`, accumulated into `output` in a single pass; the AVX2 `VPMADDUBSW` kernel takes over with `--device cpu`.
- The split loop is gone in practice: `t_cold_gate_up`, `t_cold_silu_mul`, `t_cold_down` all measure **0.0 µs** because the cold payload has no neurons.

**Vulkan** (`hot_stratum_int4.comp`) — workgroup counts were already derived from `n_hot` (`ceil(n_hot/64)` for pass 0, `d_model/64` for pass 1), and the per-layer SSBO now carries the full 20.75 MB block with no truncation. Verified twice: the standalone ceiling (`n_hot = 8960`) and this production container.

### Autopsy on the new container

```
$ ./target/release/versorc-audit autopsy --vrc models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc --device igpu --iters 5

t_ip_rht (rotation)          2.8 us    0.1%
t_act_quant (INT8 blocks)    2.3 us    0.1%
t_router                     0.1 us    0.0%     <- ridge removed, ARX idle
t_hot_gpu (INT4 dispatch) 3267.4 us   99.8%
  . copy_in                  0.1 us    0.0%
  . submit+wait           3246.6 us   99.2%
  . copy_out+accum          20.5 us    0.6%
t_cold_gate_up               0.0 us    0.0%
t_cold_silu_mul              0.0 us    0.0%
t_cold_down                  0.0 us    0.0%
----------------------------------------------
measured layer total      3273.4 us  100.0%
```

The layer is now a single GPU dispatch. The remaining 99.2 % is `vkQueueSubmit` + fence wait — next leverage point is batching or double-buffering, not codec work.

---

## 3. Task 1 — Non-destructive archival

Nothing deleted. `crates/versorc-core/src/archive_legacy/mod.rs` is the authoritative registry: every retired subsystem with status, surviving location, re-enable path and the measurement that retired it. Two tests assert the registry stays complete and renders.

| Subsystem | Status | Re-enable |
|---|---|---|
| 2-bit cold bitplane decoder (`unpack_2bit_row`, `u2_dot_blocks*`, DC correction, per-64-block scales) | Active, unused by the default container | compile with `--hot-ratio < 1.0` |
| Ridge / ARX dynamic sparsity gate | **Gated** behind `experimental_sparsity` | `--features experimental_sparsity` |
| Clifford DualRotor (1-bit XOR+POPCNT value path) | Legacy | research binary only |
| "E8" sign codebook | Legacy (audit Stage 3 still asserts its contents) | — |
| `W_ridge` tiering solver | Active for legacy containers only | `--hot-ratio < 1.0` |

- `versorc-runtime` now declares `[features] default = ["experimental_sparsity"]`, so today's build is unchanged. With the feature **off**, `set_sparse_gate` returns an explicit error naming the archived feature — no silent no-op.
- Legacy tests marked `#[ignore = "legacy research artifact"]`: `quant::test_2bit_block_scale_preserves_row_norm`, `clifford::test_clifford_binarization_and_identity`.
- The previous 460 MB container is preserved at `models/archive/Qwen2.5-Coder-1.5B-Instruct-2bit.vrc`, and the 0.5B container still runs the archived path unmodified: **5,781 µs/layer, 7.2 tok/s** — proof the cold decoder is intact, not broken by the pivot.

---

## 4. Task 3 — MoE and PyO3 foundation

- `VrcMoeLayerHeader` (`vrc/mod.rs:105`) and `VrcExpertEntry` (`:122`) remain exported, 64-byte aligned, size-asserted — untouched.
- GGUF reader keeps generic `GgufTensorInfo { n_dims, dims: Vec<u64> }`, so 3-D `ffn_*_exps` tensors continue to parse.
- `versorc_runtime::api` added: a documented, FFI-free surface (`VrcRuntimeEngine`, `DeviceTarget`/`Device`, `SubStageProfile`, `LayerTimingBreakdown`) with no raw pointers or Vulkan handles, written as the exact shape a `versorc-py` PyO3 crate would bind.

---

## 5. Verification

```
cargo build --release --workspace      -> Finished, 0 errors, 0 warnings
cargo test --workspace                 -> 168 passed, 0 failed, 6 ignored, EXIT=0
autopsy (igpu, iters 5)                -> 3273.4 us/layer, cold = 0.0 us
bench cpu                              -> 3752.9 us/layer, 9.5 tok/s
bench igpu                             -> 3436.3 us/layer, 10.4 tok/s
chat "def add(a, b):" --device igpu    -> coherent Python, 7.3 tok/s, 145 tokens
```

## 6. Caveats

1. **The GPU is still not faster than the CPU here** (3,436 vs 3,753 µs — 8 %, inside the noise of a 1.66 ms dispatch overhead). The win came from the codec, not the accelerator.
2. **Fidelity**: the ceiling measured layer-0 cosine 0.9741 at 4.02 bpw. Full-stack cosine for the new 28-layer container has **not** been re-measured; the audit's Stage 5 will report it, and the 0.5B remains on the old 3.18 bpw path (min layer 0.7924).
3. **Size**: +26 % over the 3.18 bpw build. Still 45 % below the 5.17 bpw Q5_0 GGUF it came from.
4. `--device` default is still `Cpu`; the GPU must be selected explicitly because its margin is not yet established.
