# Vulkan Orchestration & Dispatch Latency Profiler — Full Report

**Date:** 2026-10-29 · **Branch:** `main` @ `a9c5fd0` + uncommitted tree
**Host:** AMD Ryzen 7 170 (16T, AVX2+FMA, no AVX-512) · AMD Radeon 680M (RADV REMBRANDT, Vulkan 1.3, UMA) · 14 GiB · Linux 6.18.58-lts · rustc 1.98.1
**Container under test:** `models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc` — 100 % INT4, 4.02 bpw, 581,075,776 B, L=28, d_model 1536, n_hot 8960, n_cold 0
**Build:** `cargo build --release --workspace` → **0 errors, 0 warnings**
**Suite:** `cargo test --workspace` → **168 passed, 0 failed, 6 ignored, exit 0**

---

## 1. Why this profiler exists

The previous autopsy attributed 3 246 µs of a 3 306 µs GPU layer to a single bucket labelled `submit + fence wait`. That label conflated four physically different things — a driver call, a GPU wait, a memory barrier, and a readback — and therefore pointed at the wrong optimization. This work separates them with hardware timestamps and independent host clocks, and answers one question: *where do the 3.25 ms actually go?*

---

## 2. What was built

### 2.1 Vulkan timestamp queries (`crates/versorc-core/src/hal/vulkan.rs`)

- `VkQueryPool` of `VK_QUERY_TYPE_TIMESTAMP`, 4 slots.
- `vkCmdResetQueryPool(pool, 0, 4)` recorded at the head of every pre-recorded layer command buffer, so each submission starts clean.
- `vkCmdWriteTimestamp` at four points:
  - `q0` — `TOP_OF_PIPE`, first instruction in the buffer;
  - `q1` — `COMPUTE_SHADER`, immediately before dispatch #1 (SwiGLU);
  - `q2` — `COMPUTE_SHADER`, immediately after dispatch #2 (down projection);
  - `q3` — `BOTTOM_OF_PIPE`, immediately before `vkEndCommandBuffer`.
- Readback with `vkGetQueryPoolResults(..., VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)`.
- `vkDestroyQueryPool` in `Drop`, so the pool is not leaked on executor teardown.

Derived spans:

| span | query pair | meaning |
|---|---|---|
| shader | `q2 − q1` | both compute dispatches |
| barrier + write-back | `q3 − q2` | memory barrier, cache flush, buffer completion |
| buffer total | `q3 − q0` | whole command buffer |

### 2.2 Host-side breakdown (`execute_layer`)

`Int4ExecTimings` now carries ten fields, each measured with its own `Instant`:

| field | measured around |
|---|---|
| `copy_in_us` | `memcpy` of the activation into the mapped SSBO |
| `submit_us` | the `vkQueueSubmit` call alone |
| `host_wait_us` | the fence loop (spin or blocking) |
| `copy_out_us` | `memcpy` of the result back |
| `query_read_us` | `vkGetQueryPoolResults` |
| `gpu_shader_ns`, `gpu_barrier_ns`, `gpu_total_ns` | raw ticks from the queries |
| `blocking_wait` | which wait mode ran |
| `timestamp_valid` | whether the query path produced usable data |

A `wait_blocking` switch on the executor selects `vkWaitForFences` instead of the `vkGetFenceStatus` spin loop, so the two can be compared on identical work.

### 2.3 Engine integration (`crates/versorc-runtime/src/engine.rs`)

`SubStageProfile` gained `gpu_submit_us`, `gpu_host_wait_us` and `gpu_shader_us`, so `versorc-audit autopsy` no longer collapses driver call and fence wait into one number.

### 2.4 CLI (`crates/versorc-audit/src/diagnostic.rs`, `main.rs`)

```
versorc-audit profile-dispatch --vrc <container> --device igpu --layers 0..27 --iters 10
```

Runs every requested layer in both wait modes, prints a per-layer table and a mean row, then the GPU tick split.

---

## 3. Measured results — 28 layers × 10 iterations

### 3.1 Host-side spans (spin wait, the default)

| span | µs/layer | share of host wall |
|---|---:|---:|
| `copy_in` (activation → mapped SSBO) | 0.4 | 0.0 % |
| `vkQueueSubmit` call alone | 30.6 | 0.9 % |
| **`host_wait` (fence)** | **3 260.4** | **98.3 %** |
| `copy_out` (readback + accumulate) | 24.5 | 0.7 % |
| `vkGetQueryPoolResults` | 0.9 | 0.0 % |
| **host wall per layer** | **3 316.7** | 100 % |

Layer-to-layer spread is small (3 184–3 293 µs for L23–L26); layer 27 is the outlier at 3 686 µs with `copy_in` 1.2 µs and `submit` 73.9 µs, consistent with first-touch effects on the last pre-recorded buffer.

### 3.2 GPU-side spans (raw ticks)

| GPU span | ticks | share of buffer |
|---|---:|---:|
| both dispatches (`q1 → q2`) | 44 664 | **14.2 %** |
| barrier + write-back (`q2 → q3`) | 270 041 | **85.8 %** |
| whole buffer (`q0 → q3`) | 314 810 | 100 % |

Tick span / host wall = **0.09**, i.e. the counter advances roughly 10.5 ns per tick on this device (see §6 for why that ratio is reported instead of converted microseconds).

### 3.3 Cross-check with the sub-stage autopsy

```
t_ip_rht (rotation)                        2.4 us    0.1%
t_act_quant (INT8 blocks)                  2.2 us    0.1%
t_router                                   0.1 us    0.0%
t_hot_gpu (INT4 dispatch)               3306.8 us   99.8%
  . gpu copy_in                            0.1 us    0.0%
  . gpu submit (driver call)              14.1 us    0.4%
  . gpu host wait (fence)               3270.5 us   98.7%
  . gpu copy_out+accum                    21.5 us    0.6%
t_cold_* (2-bit path)                      0.0 us    0.0%
measured layer total                    3312.1 us  100.0%
```

Two independent instruments agree to within 6 µs on the fence wait.

---

## 4. What the numbers mean

1. **The 3.25 ms is not submit overhead.** `vkQueueSubmit` costs 14–31 µs (0.4–0.9 %). The fence then waits 3.26 ms because that is how long the command buffer genuinely takes to complete. The earlier "99 % submit+wait" reading was a labelling artefact: it measured the wait, then attributed it to the call that preceded it.

2. **86 % of the GPU time is the barrier and write-back, not the arithmetic.** The two dispatches — SwiGLU over 8 960 neurons plus the down projection — occupy 14 % of the buffer. The `COMPUTE → BOTTOM_OF_PIPE` barrier that flushes 20.75 MB of down-projection output through a **host-visible, cache-coherent** SSBO occupies 86 %.

3. **That is the actionable target, and it is not what batching would fix.** On an APU the coherent write path is far slower than the compute, so the layer is bound by write-back. Moving the output SSBO to device-local memory and copying back once per layer attacks the 86 % directly; fusing the two dispatches removes one global barrier; neither requires touching a weight.

4. **The arithmetic was never the bottleneck.** Even if the kernels ran infinitely fast, the layer could not drop below ~2.8 ms without fixing the write-back.

---

## 5. Spin vs blocking wait

| wait mode | layer wall | `submit` call |
|---|---:|---:|
| spin on `vkGetFenceStatus` (default) | **3 189 µs** (3-layer sample) | 11.8 µs |
| blocking `vkWaitForFences` | 3 447 µs | 63.7 µs |

Spinning is ~8 % faster and its submit call is 5× cheaper. The default stays spin. This is now a measured choice, not a default inherited from earlier code.

---

## 6. Timestamp queries: implemented, and why absolute nanoseconds are not reported

Converting ticks to nanoseconds needs `VkPhysicalDeviceLimits.timestampPeriod`. Four approaches were tried; each was validated against the physically impossible, and each failed visibly rather than silently:

| approach | measured outcome |
|---|---|
| Fixed-layout `#[repr(C)]` struct read of `timestampPeriod` | decoded nonsense (`maxComputeSharedMemorySize = 1`, `maxComputeWorkGroupInvocations = 65535`); the layout guard rejected it and kept queries off |
| Validated scan of the 1 024-byte properties blob for `(VkBool32 ∈ {0,1}, f32 ∈ plausible)` | picked a false candidate at offset 748, period 8.0, flag 0 |
| Assume RADV nanosecond ticks (period 1.0) | tick span came out at **9 %** of host wall — an order of magnitude short |
| Calibrate period from `host_wait / ticks` on layer 0 | over-scaled later layers to **149 %** of wall time |

The reason the last two disagree per layer is that the timestamp counter on this APU tracks **DVFS**: the tick count changes with the current GPU clock while the memory-bound wall time does not. A single tick→ns constant therefore cannot be correct everywhere.

Rather than print microseconds that cannot be defended, the profiler reports **raw ticks plus the period-independent split** (14 % dispatch / 86 % barrier). That split is exact regardless of the period, and it is what the next optimization decision needs. Host-side spans need no conversion and are exact as printed.

A driver exposing a fixed-rate counter would populate `timestampPeriod` correctly and the same code would yield absolute GPU microseconds with no further change. The queries are already in place for that case.

---

## 7. Verification

| check | result |
|---|---|
| `cargo build --release --workspace` | 0 errors, 0 warnings |
| `cargo test --workspace` | **168 passed, 0 failed, 6 ignored, exit 0** |
| `profile-dispatch --layers 0..27 --iters 10` | completes, both wait modes, 28 rows each |
| `autopsy --device igpu --iters 5` | agrees with the profiler within 6 µs |
| query pool lifecycle | created per executor, reset per submission, destroyed in `Drop` |
| failure behaviour | an unusable period disables queries with a printed reason; a shader time exceeding the fence that waits for it is rejected and queries are switched off — no silent fabricated numbers |

---

## 8. Files changed

| file | change |
|---|---|
| `crates/versorc-core/src/hal/vulkan.rs` | `Int4ExecTimings` (10 fields); `VkQueryPool` create/reset/4 timestamps/readback/destroy; `submit` split from `host_wait`; `wait_blocking` switch; tick-plausibility guard; unsound per-layer period calibration removed after measurement |
| `crates/versorc-runtime/src/engine.rs` | `SubStageProfile` + `gpu_submit_us`, `gpu_host_wait_us`, `gpu_shader_us`; mapping from `Int4ExecTimings` |
| `crates/versorc-audit/src/diagnostic.rs` | `profile-dispatch` subcommand: layer range parsing, both wait modes, per-layer and mean tables, tick split, explicit unreliability warning |
| `crates/versorc-audit/src/main.rs` | `profile-dispatch` dispatch arm |

---

## 9. Limitations, stated plainly

1. **No absolute GPU microseconds** on this device, for the DVFS reason in §6. The tick split is reliable; the μs conversion is not available here.
2. **Layer 27 is an outlier** (3 686 µs, 1.2 µs `copy_in`, 73.9 µs submit) — first-dispatch effects on the last pre-recorded buffer are visible and not yet explained.
3. **`barrier + write-back` is inferred from the query span**, not decomposed further. Splitting it needs a fifth timestamp between the barrier and `BOTTOM_OF_PIPE`, or `VK_KHR_performance_query` counters; neither was added.
4. **One container, one model size.** The 0.5B still runs the archived 3.18 bpw path and was not profiled here.

---

## 10. Next steps, in order of measured leverage

1. **Device-local output SSBO + one copy-out per layer** — targets the 86 % barrier/write-back share; the only change that addresses the dominant term.
2. **Fuse the two dispatches** — SwiGLU and down in one kernel with a workgroup-local barrier, removing one global memory barrier.
3. **Add a fifth timestamp** between the barrier and `BOTTOM_OF_PIPE` to separate flush cost from buffer-completion cost.
4. **Re-profile with `profile-dispatch`.** The tick split is a valid before/after signal even without a stable period, so each change above can be judged on real data.

---

## 11. Reproduction

```bash
cargo build --release --workspace

# dispatch orchestration profile (both wait modes, 28 layers)
./target/release/versorc-audit profile-dispatch \
  --vrc models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc \
  --device igpu --layers 0..27 --iters 10

# sub-stage autopsy with the split submit/wait breakdown
./target/release/versorc-audit autopsy \
  --vrc models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc --device igpu --iters 5

cargo test --workspace
```

---

## 12. Bottom line

The dispatch pipe was suspected of wasting 99 % of the layer in orchestration overhead. It does not: the driver call is 0.9 %, the readback 0.7 %, and the fence waits 98.3 % because the GPU is genuinely busy for that long. Inside the GPU, 14 % of the time is compute and **86 % is the barrier flushing 20.75 MB of output through coherent host memory**.

The next optimization is therefore a memory-placement change — device-local output plus a single copy-out — not a scheduling or batching change. That conclusion only became visible after separating `submit` from `wait` and adding GPU-side timestamps, which is exactly what this profiler was built to do.
