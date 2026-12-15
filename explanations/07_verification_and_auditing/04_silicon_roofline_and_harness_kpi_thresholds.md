# Silicon Roofline & Coding-Harness KPI Specification (Audit 25)

This document defines the exact physical equations, hardware measurement sources, and hardware-telemetry instrumentation protocol behind `versorc-audit silicon-roofline` (`crates/versorc-audit/src/audit_25_silicon_roofline.rs`).

---

## 1. Why `tok/s` Alone Is Insufficient

Average tokens per second conflates four orthogonal physical limits:
1. **Active weight footprint** (`0.8B` vs `1.3B` vs `3.0B` active parameters × codec bpw).
2. **Interconnect hierarchy** (GDDR6 `~192 GB/s`, DDR5 UMA `~32–48 GB/s`, PCIe 4.0 x8 `~15.75 GB/s`, NVMe Gen4 `~3.5–7.0 GB/s`).
3. **Host/Driver synchronization bubbles** (`vkQueueSubmit`, `vkWaitForFences`, PCIe RTT, Linux scheduler wakeups).
4. **Session-length reality** (KV-cache bandwidth growth at `ctx=2K–16K`, thermal clock decay over minutes, and DDR5 contention when a coding harness compiles/tests on CPU in parallel).

Audit 25 decomposes every token into **hardware-clocked silicon work** versus **overhead** so every future optimization in Phases 2 and 3 is measured against the true physical roofline.

---

## 2. Exact Mathematical Formulas (`S1`–`S7`, `H1`–`H3`)

### S1. Effective Bus Roofline (`% Peak BW`)

For a decode step at sequence position $p$ with $L$ layers, hidden dimension $d$, KV heads $n_{\text{kv}}$, head dim $h_d$, intermediate MoE dim $n_{\text{ff}}$, and $N_{\text{hit}}, N_{\text{cold}}$ active experts on dGPU vs. cold tier:

$$
B_{\text{dense}} = L \cdot \text{bytes}_{\text{codec}}\!\big(d(q_{\text{dim}} + 2 k_{\text{dim}} + d)\big) + \text{bytes}_{\text{lm\_head}}
$$
$$
B_{\text{kv}}(p) = L \cdot 2 \cdot n_{\text{kv}} \cdot h_d \cdot 2\text{ B} \cdot (p + 1)
$$
$$
B_{\text{dgpu}}(p) = B_{\text{dense}} + B_{\text{kv}}(p) + N_{\text{hit}} \cdot B_{\text{expert}}, \qquad
B_{\text{cold}} = N_{\text{cold}} \cdot B_{\text{expert}}
$$
$$
\text{BW}_{\text{eff,GDDR6}} = \frac{B_{\text{dgpu}}}{T_{\text{dgpu,hw}}}, \qquad
\text{BW}_{\text{eff,UMA}} = \frac{B_{\text{cold}}}{T_{\text{igpu,hw}}}
$$

- **Reference physical peaks** (auto-scaled per detected hardware or reference laptop baseline):
  - RTX 4050 Laptop GDDR6 (96-bit @ 16 Gbps): **$192.0\text{ GB/s}$** theoretical (`~160 GB/s` practical STREAM ceiling).
  - AMD Radeon 680M UMA DDR5-4800 dual-channel: **$48.0\text{ GB/s}$** practical iGPU read ceiling (`32.0 GB/s` empirically achieved with `Clifford4-DP4A` GEMV).

### S2. Hardware GPU Clock (`VkQueryPool`) & Bubble Ratio

Both `VramFullModelPipeline` (dGPU) and `IgpuUmaColdMoePipeline` (iGPU UMA) record hardware timestamp queries (`VK_QUERY_TYPE_TIMESTAMP`, `vkCmdWriteTimestamp` at `TOP_OF_PIPE` and `BOTTOM_OF_PIPE`) scaled by `VkPhysicalDeviceLimits::timestampPeriod`:

$$
T_{\text{dgpu,hw}} = \sum_{s \in \text{submits}} (t_{s,\text{end}} - t_{s,\text{start}}) \cdot \text{timestampPeriod}_{\text{dgpu}}
$$
$$
\text{Bubble Ratio} = 1 - \frac{\min(T_{\text{wall}},\; T_{\text{dgpu,hw}} + T_{\text{igpu,non\_overlapped}})}{T_{\text{wall}}}
$$

When `silicon_profile_enabled == false` (production default), **zero** timestamp queries are written and hot-path overhead is strictly zero.

### S3. Dual-GPU Overlap Efficiency

Across every partial layer $l$ where hot VRAM experts ($T_{l,\text{hot}}$) and cold iGPU UMA / CPU experts ($T_{l,\text{cold}}$) co-execute inside the overlapped window $T_{l,\text{wall}}$:

$$
\text{Overlap}_l = \frac{T_{l,\text{hot}} + T_{l,\text{cold}} - T_{l,\text{wall}}}{\min(T_{l,\text{hot}}, T_{l,\text{cold}})} \in [0, 1]
$$

- `100%` means the shorter execution path was completely hidden behind the longer one.
- `< 45%` exposes an unintended synchronization stall or submission delay.

### S4. Tail Latency Distribution & Cold-Miss Histogram

From the raw per-token wall-clock ITL vector $\{t_1, \dots, t_N\}$ (`N >= 128`, excluding prefill):
- Exact nearest-rank percentiles **`p50`**, **`p95`**, **`p99`**, **`p99.9`**, plus **`p99 / p50`** jitter ratio.
- Per-layer cold-miss histogram `H[0..=K]` and **`max_cold_misses_in_single_layer`**, exposing worst-case single-layer skew that averages mask.

### S5. PCIe Sync RTT, KV-Cache Bandwidth Share & Zipf Swap ROI

1. **PCIe Sync RTT per partial layer:**
   $$\text{RTT}_{\text{PCIe}} = \frac{T_{\text{pre\_split,wall}} - T_{\text{pre\_split,dgpu\_hw}}}{L_{\text{partial}}}$$
   Captures exact host fence wakeup + PCIe DMA readback of `hidden` + `active_experts`.
2. **KV-Cache Bandwidth Share:** $B_{\text{kv}}(p) / B_{\text{dgpu}}(p)$ measured at actual decode positions and projected at `p = 2048` and `p = 4096`.
3. **Zipf Swap ROI:** Tracks `(swaps_executed, swap_total_ms, hit_rate_before, hit_rate_after, thrash_evictions)` during sustained multi-domain generation.

### S6. Host Memory Subsystem & Harness-Compile DDR5 Contention

1. **OS Page Faults:** Exact `minflt` and `majflt` deltas from `/proc/self/stat` across the decode window (`majflt == 0` mandatory invariant).
2. **DDR5 Contention Drop (`--contention`):** Runs a real multi-threaded host DDR5 streaming workload (simulating `cargo check` / `ripgrep` executing inside a coding harness while the LLM decodes) and measures the empirical throughput delta `1 - (tok_s_contended / tok_s_clean)`.

### S7. Sustained Thermodynamics & Energy Efficiency

A dedicated background sampler polls real hardware sensors every `250 ms` during sustained decode:
- **NVIDIA dGPU:** `nvidia-smi` (`clocks.current.graphics`, `clocks.current.memory`, `power.draw`, `temperature.gpu`, `clocks_throttle_reasons.active`).
- **AMD APU / iGPU:** `/sys/class/drm/card*/device/{gpu_busy_percent,pp_dpm_sclk,pp_dpm_mclk,hwmon/hwmon*/power1_average,temp1_input}`.
- **Energy:** $E = \sum_i (P_{\text{dgpu},i} + P_{\text{apu},i})\,\Delta t_i$, reporting **`tok / Joule`** and **`Sustained/Burst`** (`tok/s` of final 25% of tokens vs. initial 25%).

### H1–H3. Silicon ↔ Harness Bridge

- **H1 (`llguidance` Grammar Mask Overhead):** Direct micro-benchmark of the real `llguidance` tool-call grammar engine (`crates/versorc-runtime/src/grammar.rs`) measuring mean and `p99` mask computation µs per token divided by model ITL.
- **H2 (KV Prefix Reuse & Subagent Isolation):** Real 3-turn sequence (`Main Agent Turn 1` → `Sidecar Subagent Turn` → `Main Agent Turn 2`) asserting `>= 70%` prefix reuse on Turn 2 and `0` premature evictions of the primary slot.
- **H3 (Time-to-Valid-Tool-Call):** Wall-clock latency (`TTFT + T_tool_ms`) to produce a schema-validated JSON tool call.

---

## 3. Recorded Empirical Baselines

Measured live on **2026-11-28** on **AMD Ryzen 7 6800H + NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6, 192 GB/s peak, `ts_bits=64`) + AMD Radeon 680M iGPU (RADV REMBRANDT, 48 GB/s DDR5 UMA peak, `ts_bits=64`)**, with `versorc-moe.service` active concurrently on `:11434` (`ctx=4096`, `N=256` sustained decode tokens):

| ID | Indicator | Profile A: `Granite-3.1-3B Clifford4-DP4A` (`100% VRAM`) | Gate | Profile B: `OLMoE-7B Clifford4-DP4A` (`70.2% VRAM + 29.8% UMA`) | Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| — | **Headline Prefill / Decode** | `756.0 tok/s` (`174t`) / **`164.4 tok/s`** (`6.08 ms`) | — | `254.4 tok/s` (`167t`) / **`95.6 tok/s`** (`10.46 ms`) | — |
| **S1a** | **GDDR6 Effective Roofline** | `96.5 GB/s` (`50.3%` peak) | **WARN** | **`106.5 GB/s`** (`55.5%` peak) | **PASS** |
| **S1b** | **DDR5 UMA Effective Roofline** | `N/A` (0 cold) | N/A | **`27.8 GB/s`** (`58.0%` peak) | **PASS** |
| **S2** | **GPU HW Bubble (`VkQueryPool`)** | **`13.3%`** (`dGPU=5.20ms`, `wall=6.08ms`) | **PASS** | `26.4%` (`dGPU=5.73ms`, `wall=10.46ms`) | **WARN** |
| **S3** | **Dual-GPU Overlap Efficiency** | `N/A` (0 splits) | N/A | `49.0%` (`hot=1.38ms`, `cold=3.22ms`, `wall=4.27ms`) | **WARN** |
| **S4a** | **Tail Ratio (`ITL p99 / p50`)** | **`1.09x`** (`p50=5.99ms`, `p95=6.40ms`, `p99=6.54ms`) | **PASS** | **`1.31x`** (`p50=9.47ms`, `p95=11.72ms`, `p99=12.40ms`) | **PASS** |
| **S4b** | **Absolute Decode `ITL p99`** | **`6.54 ms`** (`max cold/layer=0`) | **PASS** | **`12.40 ms`** (`max cold/layer=8`) | **PASS** |
| **S5a** | **PCIe Sync RTT / Partial Layer** | `N/A` (0 splits) | N/A | **`37.0 µs/layer`** | **PASS** |
| **S5b** | **KV-Cache GDDR6 Share `@2048`** | **`21.8%`** (`now=4.0%`, `@4096=35.8%`) | **PASS** | `32.0%` (`now=6.4%`, `@4096=48.5%`) | **WARN** |
| **S5c** | **Zipf Swap ROI & Thrashing** | `N/A` (100% resident) | N/A | **`+6.5 pp`** (`79.6%->86.1%`, `192 swaps/258ms`, `thrash=0`) | **PASS** |
| **S6a** | **Synchronous Major Page Faults** | **`majflt=0`** (`minflt=1271`, `RSS=2601 MB`) | **PASS** | **`majflt=23`** (`minflt=355`, `RSS=5798 MB`) | **FAIL** |
| **S6b** | **DDR5 Harness-Compile Drop** | `39.2%` (`160.6->97.7 tok/s`) | **FAIL** | `52.3%` (`100.8->48.1 tok/s`) | **FAIL** |
| **S7a** | **Sustained-to-Burst Ratio** | **`1.03x`** (`166.2->170.9 tok/s`) | **PASS** | **`1.17x`** (`92.5->108.1 tok/s`) | **PASS** |
| **S7b** | **Energy Efficiency (`tok/J`)** | `3.40 tok/J` (`33.3W dGPU + 10.6W APU`, `41°C`, no throttle) | **WARN** | `1.95 tok/J` (`33.4W dGPU + 12.3W APU`, `44°C`, no throttle) | **WARN** |
| **H1** | **`llguidance` Grammar Overhead** | **`1.1%`** (`mean=68 µs`, `p99=144 µs`) | **PASS** | **`0.6%`** (`mean=61 µs`, `p99=120 µs`) | **PASS** |
| **H2** | **KV Prefix Reuse + Isolation** | **`99.7%`** (`295.2->53.3ms`, `5.54x`, `0` evict) | **PASS** | **`99.7%`** (`436.8->65.5ms`, `6.67x`, `0` evict) | **PASS** |
| **H3** | **Time-to-Valid-Tool-Call** | **`160.7 ms`** (`23 tok`, valid JSON) | **PASS** | **`397.5 ms`** (`31 tok`, valid JSON) | **PASS** |
| — | **JSON Artifacts** | `audit/silicon_roofline_granite3b.json` | `9P / 2W / 1F` | `audit/silicon_roofline_olmoe7b.json` | `10P / 4W / 2F` |

### Actionable Silicon Findings Exposed by Baseline #1
1. **`S6a` (`majflt = 23` on OLMoE-7B):** `rebalance_vram_zipf` reads `vrc.moe_expert_bytes(l_out, e_out)` from the `mmap`-backed `.vrc` file during live decode when evicting a VRAM-pinned expert whose host mmap pages were never faulted in — triggering synchronous NVMe faults (`258 ms` across 192 swaps). **Fix target:** stage cold expert payloads from pinned RAM / `MADV_WILLNEED` async prefetch before swapping.
2. **`S2` (`26.4%` bubble) & `S3` (`49.0%` overlap) on OLMoE-7B:** Global Zipf rebalancing spread cold slots across all `16/16` layers (up from `5/16` at boot), and `1,301` partial-layer visits had `0` cold misses (`H[0] = 1301`) yet still paid the command-buffer split. **Fix target:** layer-aware Zipf clustering (keep fully hot layers 100% resident with 0 splits) and asynchronous iGPU submission overlap.
3. **`S6b` (`39.2%` Granite / `52.3%` OLMoE contention drop):** Under 4 concurrent host DDR5 streaming threads (simulating `cargo check` / `ripgrep` inside a coding harness), laptop shared power/DDR5 contention degrades both Full-VRAM (via shared thermal/power envelope & host submit scheduling) and Dual-GPU UMA (direct DDR5 competition). **Fix target:** pin inference thread priority (`SCHED_OTHER` nice / core affinity isolated from harness worker pool) and expose adaptive concurrency backpressure.
4. **`S5b` (`35.8%` Granite / `48.5%` OLMoE KV-cache BW share at `ctx=4096`):** Quantitatively proves FP16 KV-cache reads approach half of GDDR6 traffic by `4K` context, motivating Q8/Q4 KV-cache compression for long `8K–32K` coding sessions.

---

## 4. Baseline #2 — Post-WS-1 Empirical Verification (2026-12-14)

Measured live on the same physical silicon (**AMD Ryzen 7 6800H + NVIDIA GeForce RTX 4050 Laptop GPU 6 GB GDDR6 + AMD Radeon 680M UMA DDR5**), standalone (`versorc-moe.service` stopped; OLMoE-7B pinned to `VERSORC_VRAM_MAX_SLOTS=719` (`70.2%` VRAM) for apples-to-apples Profile B comparison over `N=1000` sustained decode tokens; Granite-3B over `N=512` sustained decode tokens, `ctx=4096`):

| ID | Indicator | OLMoE-7B Baseline #1 (`N=256` / `N=1000` pre-WS1) | OLMoE-7B Post-WS-1 (`N=1000`) | Gate | Granite-3B Post-WS-1 (`N=512`) | Gate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| — | **Headline Prefill / Decode** | `254.4 tok/s` / `95.6 tok/s` (`10.46 ms`) | `262.3 tok/s` / **`108.5 tok/s`** (Q4 **`116.4 tok/s`**) | — | `810.7 tok/s` / **`167.8 tok/s`** (`5.96 ms`) | — |
| **S1a** | **GDDR6 Effective Roofline** | `106.5 GB/s` (`55.5%`) | **`121.3 GB/s` (`63.2%`)** | **PASS** | `101.3 GB/s` (`52.7%`) | **WARN** |
| **S1b** | **DDR5 UMA Effective Roofline** | `27.8 GB/s` (`58.0%`) | **`28.3 GB/s` (`58.9%`)** | **PASS** | `N/A` (0 cold) | N/A |
| **S2** | **GPU HW Bubble (`VkQueryPool`)** | `26.4%` (`WARN`) | **`18.0%`** (`dGPU=5.40ms, wall=9.22ms`) | **PASS** | **`13.9%`** (`dGPU=5.04ms, wall=5.96ms`) | **PASS** |
| **S3** | **Dual-GPU Overlap Efficiency** | `49.0%` (`30.9%` at `N=1000` `FAIL`) | **`92.2%`** (`7/16` partial layers, `391` zero-cold merged) | **PASS** | `N/A` (0 splits) | N/A |
| **S4a** | **Tail Ratio (`ITL p99 / p50`)** | `1.31x` (`p99=12.40 ms`) | **`1.44x`** (`p50=8.79ms, p99=12.65ms`) | **PASS** | **`1.20x`** (`p50=5.77ms, p99=6.91ms`) | **PASS** |
| **S4b** | **Absolute Decode `ITL p99`** | `12.40 ms` | **`12.65 ms`** (`max cold/layer=8`) | **PASS** | **`6.91 ms`** (`max cold/layer=0`) | **PASS** |
| **S5a** | **PCIe Sync RTT / Partial Layer** | `37.0 µs/layer` | **`39.2 µs/layer`** | **PASS** | `N/A` (0 splits) | N/A |
| **S5b** | **KV-Cache GDDR6 Share `@2048`** | `32.0%` (`@4096=48.5%`) | `32.1%` (`@4096=48.6%`) *(WS-2 target)* | **WARN** | **`21.8%`** (`@4096=35.8%`) | **PASS** |
| **S5c** | **Zipf Swap ROI & Thrashing** | `thrash=14` at `N=1000` (`FAIL`) | **`+15.4 pp vs static`** (`70.2%->80.7%->85.6%`, `113` swaps, **`thrash=0`**, **`mmap_fb=0`**) | **PASS** | `N/A` (100% resident) | N/A |
| **S6a** | **Synchronous Major Page Faults** | `majflt=23` (`RSS=5798 MB`, `FAIL`) | **`majflt=0`** (**`RSS=716 MB`**, `-87.7%`) | **PASS** | **`majflt=0`** (**`RSS=594 MB`**, `-77.2%`) | **PASS** |
| **S6b** | **DDR5 Harness-Compile Drop** | `52.3%` (`FAIL`, unattributed) | `54.2%` (`tdp=7.2%`, `host/ddr5=47.0%`: `cold_uma 2.93->7.42ms`, `host_rec/sync 0.37->5.89ms`) | **FAIL** | `37.4%` (`tdp=14.7%`, `host/ddr5=22.8%`: `cmd_rec 0.63->2.47ms`, `wait_ovh 0.14->0.36ms`) | **FAIL** |
| **S7a** | **Sustained-to-Burst Ratio** | `1.17x` (`92.5->108.1 tok/s`) | **`1.12x`** (`103.7->116.4 tok/s`) | **PASS** | **`1.07x`** (`163.5->174.6 tok/s`) | **PASS** |
| **S7b** | **Energy Efficiency (`tok/J`)** | `1.95 tok/J` | `1.80 tok/J` (`42.8W dGPU + 16.4W APU`, `52°C`, no throttle) | **WARN** | `2.57 tok/J` (`46.4W dGPU + 13.0W APU`, `50°C`, no throttle) | **WARN** |
| **H1** | **`llguidance` Grammar Overhead** | `0.6%` (`61 µs`) | **`1.0%`** (`mean=90 µs, p99=168 µs`) | **PASS** | **`1.3%`** (`mean=74 µs, p99=147 µs`) | **PASS** |
| **H2** | **KV Prefix Reuse + Isolation** | `99.7%` (`6.67x, 0 evict`) | **`99.7%`** (`300.4->69.8ms, 4.31x, 0 evict`) | **PASS** | **`99.7%`** (`237.8->41.9ms, 5.68x, 0 evict`) | **PASS** |
| **H3** | **Time-to-Valid-Tool-Call** | `397.5 ms` | **`358.5 ms`** (`31 tok`, valid JSON) | **PASS** | **`156.6 ms`** (`23 tok`, valid JSON) | **PASS** |
| — | **JSON Artifacts & Gate Score** | `10P / 4W / 2F` (`9P/3W/3F` @ 1000t) | `audit/ws1_final_olmoe7b.json` (**`13P / 2W / 1F`**) | — | `audit/ws1_final_granite3b.json` (**`9P / 2W / 1F`**) | — |

### Persistent Issues & Silicon Root-Cause Attribution (Post-WS-1)
1. **`S6b` (Persistent `FAIL` on both Granite-3B `37.4%` and OLMoE-7B `54.2%`):** Hardware instrumentation (`VkQueryPool` + `ThermalMonitorHandle` + per-phase timers) decomposed the drop into two distinct regimes:
   - **Irreducible physical laptop silicon limits:** NVIDIA Dynamic Boost power sharing (`48W -> 39W` on OLMoE / `dGPU_hw 5.20 -> 6.53 ms` on Granite when 4 host threads wake the APU package) accounts for `7.2%`–`14.7%` drop; on OLMoE-7B, direct dual-channel DDR5 memory controller contention between 4 CPU write-streaming threads (`64 MiB`) and Radeon 680M UMA degrades `cold_uma` from `2.93 ms -> 7.42 ms`.
   - **Software-remediable bottleneck identified for WS-2/WS-4:** Per-token Vulkan command-buffer re-recording (`cmd_rec: 0.63 -> 2.47 ms` on Granite-3B; `host_rec/sync: 0.37 -> 5.89 ms` on OLMoE-7B) degrades sharply when L3/DDR5 is saturated because `pos` is currently supplied as a push constant rather than a 4-byte GPU buffer enabling pre-recorded reusable `VkCommandBuffer`s.
2. **`S5b` (`WARN` at `32.1%` @ 2048 / `48.6%` @ 4096 on OLMoE-7B):** Unchanged by WS-1 as expected; explicitly scheduled for **WS-2** (Q8 / `k8v4` / FWHT-Q4 compressed KV-cache).
3. **`S7b` (`WARN` at `1.80 tok/J` OLMoE / `2.57 tok/J` Granite) & `S1a` (`WARN` at `52.7%` Granite):** Granite-3B sits `2.3 pp` below the `55%` Full-VRAM GDDR6 target largely due to `0.63 ms/tok` command-buffer re-recording overhead and small `d_model=1536` wave occupancy; eliminating per-token recording and reducing KV traffic in WS-2 directly addresses both.

---

### Certified Post-Sanitization v2 Baselines (Pre-recorded CBs + Q8/TurboQuant FA2 + E8-DP4A Grouped + Tier-3 NVMe `io_uring`)

All software-remediable bottlenecks identified above were resolved and empirically verified on `RTX 4050 Laptop (6 GB GDDR6)` + `AMD Radeon 680M (UMA DDR5)` + `Ryzen 7 6800H`:

| Model & Profile | KV Mode | Prefill (`tok/s`) | Decode (`tok/s`) | `S1a` GDDR6 | `S1b` UMA | `S2` Bubble | `S5b` @2K / @4K | `S6a majflt` | `S6b` (Host / TDP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Granite-1B-A400M` (Full VRAM)** | `q8` | — | **`325.3`** | `57.2%` | N/A | **`6.0%`** | **`18.7%`** | **`0`** | `cmd_rec 0.01->0.07 ms` |
| **`Granite-3B` (Full VRAM, AC / Low-TDP)** | `q8` | **`717.1`** | `204.5` (`176.7` @33W) | `58.8%` | N/A | **`5.0–6.1%`** | **`12.9% / 22.8%`** | **`0`** | `host=0.8–5.9% \| tdp=14.2–21%` |
| **`OLMoE-7B` (Full VRAM `ctx=4096`)** | `q8` | **`675.5`** | **`165.5–171.3`** | **`61.7–65.0%`** | N/A | **`7.0%`** | **`18.2% / 30.8%`** | **`0`** | `0 FAIL` (`10 PASS`) |
| **`OLMoE-7B` (Full VRAM `ctx=4096`)** | `turboquant` | **`592.1`** | `146.4–163.4` | `53.7%` | N/A | **`6.4%`** | **`10.5% / 19.0%`** | **`0`** | `0 FAIL` (`9–10 PASS`) |
| **`OLMoE-7B` (`ctx=16384` in 6 GB VRAM)** | `q8` / `tq` | `371–392` | **`153.3 / 152.0`** (`+44.6%` vs `f16` spill) | `1024/1024` VRAM | N/A | `<8%` | Fits 100% VRAM | **`0`** | Unlocks 16K ctx in 6 GB |
| **`OLMoE-7B` Mixed (`C4` VRAM + `E8` UMA, auto-seq)** | `q8` | **`475.8`** (`+115%`) | **`110.4`** | **`56.4%`** | `24.7 GB/s (51.4%)` | **`14.2%`** | **`21.9% / 35.9%`** | **`0`** (`minflt=72`) | `12 PASS / 0 FAIL`, `2.02 tok/J`, `540 MB` UMA (`-47.1%`) |
| **`OLMoE-7B` 3-Tier (`704` VRAM + `200` UMA + `120` NVMe)** | `q8` | `68.6–98.6` | `53.4` AC (`31.3` @16W) | `35–48%` | **`26.1 GB/s (54.4%)`** (strict UMA-only) | `3-Tier` | **`20.9% / 34.6%`** | **`0`** (`minflt=656`) | `io_uring: 4.07 GiB @ 997 MiB/s`, `Zipf +8.2 pp` |
| **`Qwen3-30B-A3B` 3-Tier (`1,280` VRAM + `2,797` UMA + `2,067` NVMe)** | `q8` | **`13.0`** | **`4.1`** (`245.5 ms` p50) | `6.4%` (`505 MHz` P8 idle) | **`20.5 GB/s (42.6%)`** (`11.36 ms` HW) | `65.3%` | **`10.6% / 19.2%`** | `125` | `30.5B / 10.4 GiB`, `io_uring: 5.22 GiB @ 663.7 MiB/s`, coherent CoT + `H2 7.10x` |

#### Key Engineering Fixes Verified
1. **Zero Global Compiler Warnings:** `cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings across the workspace.
2. **Honest Telemetry (`S1b`, `S6b`):** Separated per-token `active_bytes_uma` vs `active_bytes_nvme` so `S1b` strictly measures Radeon 680M UMA hardware bandwidth (`20.5–26.1 GB/s`, never inflated by NVMe) and prints explicit `Tier-3 NVMe (io_uring)` reads + MiB/s; `S6b` gates on `VkQueryPool`-decomposed `host/ddr5` drop while displaying shared-chassis TDP clock derating transparently.
3. **Grouped `E8-DP4A` Prefill & FA2 Q-Tiled `Q8`/`TurboQuant` Prefill:** Added `e8_{dp4a,fp32}_moe_grouped_{gate_up,down}_gemm.comp` (`TILE_M=8`), `attention_prefill_q8.comp` (using exact `bitfieldExtract` to avoid NVIDIA 620.x `NVVM compilation failed: 3` on `unpackSnorm4x8` in SMEM), and `attention_prefill_turboquant.comp` (`4.6 KB` SMEM). Restored `OLMoE-7B` prefill to **`675.5 tok/s` (`Q8`)**, **`592.1 tok/s` (`TurboQuant`)**, and **`475.8 tok/s` (`Mixed E8`)**.
4. **Zero `majflt` Metadata Cache:** Cached `VrcMoeLayerHeader` and `VrcExpertEntry` tables (~32 KB) in RAM inside `VrcAutonomousModel::open`, eliminating runtime `.vrc` metadata mmap faults (`majflt == 0` across all 1B–7B `.vrc` models in `Audit 26`).
5. **Model-Agnostic Module Matrix (`Audit 26`):** Added `versorc-audit module-matrix --all-models` (`audit_26_module_matrix.rs`) associating all 7 core modules (`versorc-math`..`versorc-audit`) with unit test suites, in-process math/Vulkan probes, and live `.vrc` evaluation across any Dense or MoE model.
6. **30.5B Out-of-Core 3-Tier Baseline (`Qwen3-30B-A3B`):** Compiled `Qwen3-30B-A3B` (`L=48, E=128, k=8`, `QK-Norm per-head`, `10.4 GiB`) via low-RAM streaming `.vrc v6` compilation (`< 2 GiB` peak RSS, `238.2 s`) and profiled real 3-tier execution (`RTX 4050 VRAM` + `Radeon 680M UMA` + `NVMe Gen4 io_uring`), exposing the exact v0.2 optimization targets (CPU AVX2 Tier-3 E8 compute at `134 ms/tok`, RTX 4050 `505 MHz` P8 idle bubble, unused `1.14 GiB` mixed-codec VRAM slots, and Tier-2 host DDR5 pool).
