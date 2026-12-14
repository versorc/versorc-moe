# Verification & Auditing Index — Hard Silicon & Harness KPIs

This index is the **normative reference** for empirical verification in **VersorC-MoE**. Every performance claim, quantization codec, memory-tiering optimization, and coding-harness integration MUST be evaluated against the objective, hardware-measured thresholds defined here—**zero synthetic mocks, zero average-only vanity metrics**.

---

## 1. Document Map (`explanations/07_verification_and_auditing/`)

| Document | Scope | Executable Audit(s) |
| :--- | :--- | :--- |
| **[README.md](./README.md)** *(this index)* | Master threshold registry (`S1`–`S7` Hard Silicon + `H1`–`H3` Harness Bridge) and audit suite directory | `versorc-audit silicon-roofline` |
| **[01_layerwise_cosine_fidelity.md](./01_layerwise_cosine_fidelity.md)** | Layer-by-layer cosine similarity (`> 0.985`), bounded angular drift, KL divergence | `audit_01_fidelity`, `audit_v7_codec_kl_divergence` |
| **[02_hardware_counters_and_zero_alloc.md](./02_hardware_counters_and_zero_alloc.md)** | Zero hot-loop heap allocations, CPU L1/L2/DTLB counters | `audit_03_zero_alloc` |
| **[03_comprehensive_bandwidth_and_triad.md](./03_comprehensive_bandwidth_and_triad.md)** | Interconnect bandwidth budgets (GDDR6 / DDR5 / PCIe) | `audit_05_bandwidth`, `bench_ddr5_igpu_vs_avx2` |
| **[04_silicon_roofline_and_harness_kpi_thresholds.md](./04_silicon_roofline_and_harness_kpi_thresholds.md)** | Full mathematical formulas, Vulkan `VkQueryPool` methodology, thermal/power telemetry, and empirical baselines | `audit_25_silicon_roofline` |

---

## 2. Objective Threshold Registry — Hard Silicon KPIs (`S1`–`S7`)

Thresholds are stratified by **execution profile** so modest GPUs, RAM/iGPU overflow, and NVMe SSD tiering are judged against their true physical roofline rather than unfair dense-datacenter assumptions:

- **Profile A (Full VRAM):** 100% of active weights resident in discrete GPU VRAM (e.g., `Granite-3.1-3B` on RTX 4050 6 GB).
- **Profile B (Dual-GPU Strata v2 Overflow):** Hot experts in dGPU VRAM + cold experts co-executed on iGPU UMA DDR5 (e.g., `OLMoE-7B` or `DeepSeek-MoE-16B` on 6 GB dGPU + 16 GB DDR5).
- **Profile C (Extreme Overflow / Modest Silicon):** Solo-iGPU, `<= 25%` VRAM, or Tier-3 NVMe SSD streaming (Phase 2 target).

| ID | Indicator | Exact Measurement | Profile A (Full VRAM) PASS / WARN | Profile B (Dual-GPU Strata v2) PASS / WARN | Profile C (Extreme / NVMe) PASS / WARN | FAIL Condition |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S1a** | **GDDR6 Effective Roofline (`% Peak`)** | `Bytes_dGPU_per_tok / T_dgpu_hw / Peak_GDDR6` | `>= 55%` / `40–55%` | `>= 45%` / `30–45%` | `>= 35%` / `20–35%` | `< WARN` |
| **S1b** | **DDR5 UMA Effective Roofline (`% Peak`)** | `Bytes_cold_per_tok / T_igpu_hw / Peak_DDR5_UMA` | `N/A` | `>= 55%` (`>= 20 GB/s`) / `40–55%` | `>= 50%` / `35–50%` | `< WARN` |
| **S2** | **GPU Hardware Bubble Ratio** | `1 - (T_gpu_hw_active / ITL_wall)` via `VkQueryPool` | `<= 15%` / `15–25%` | `<= 25%` / `25–38%` | `<= 35%` / `35–50%` | `> WARN` |
| **S3** | **Dual-GPU Overlap Efficiency** | `(T_dgpu_hot + T_cold - T_overlap_wall) / min(T_dgpu_hot, T_cold)` | `N/A` | `>= 65%` / `45–65%` | `>= 55%` / `35–55%` | `< WARN` |
| **S4a** | **Tail Latency Ratio (`ITL p99 / p50`)** | Empirical token-by-token ITL distribution (`N >= 128`) | `<= 1.25x` / `1.25–1.50x` | `<= 1.50x` / `1.50–2.00x` | `<= 2.25x` / `2.25–3.00x` | `> WARN` |
| **S4b** | **Absolute Decode `ITL p99`** | 99th percentile inter-token latency (ms) | `<= 10.0 ms` / `10–15 ms` | `<= 18.0 ms` / `18–28 ms` | `<= 55.0 ms` / `55–85 ms` | `> WARN` |
| **S5a** | **PCIe Activation Sync RTT / Partial Layer** | `(T_pre_wall - T_pre_hw) / n_partial_layers` (µs) | `N/A` (`0` splits) | `<= 120 µs` / `120–250 µs` | `<= 200 µs` / `200–350 µs` | `> WARN` |
| **S5b** | **KV-Cache GDDR6 Bandwidth Share @ `ctx=2048`** | `KV_read_bytes / Total_dGPU_bytes` at `pos=2048` | `<= 25%` / `25–40%` | `<= 30%` / `30–45%` | `<= 35%` / `35–50%` | `> WARN` |
| **S5c** | **Zipf Swap ROI & Thrashing** | `Delta_VRAM_HitRate` after rebalance & `thrash_evictions` | `N/A` | `>= +5 pp` & `0` thrash | `>= +8 pp` & `<= 2` thrash | Negative ROI or thrash spike |
| **S6a** | **Synchronous Major Page Faults (`majflt`)** | `/proc/self/stat` delta during decode loop | `0` | `0` | `0` (async prefetch only) | `> 0` |
| **S6b** | **DDR5 Harness-Compile Contention Drop** | `1 - (tok_s_under_host_stream / tok_s_clean)` | `<= 5%` / `5–10%` | `<= 20%` / `20–35%` | `<= 30%` / `30–45%` | `> WARN` |
| **S7a** | **Sustained-to-Burst Ratio** | `tok_s(last 25%) / tok_s(first 25%)` over sustained run | `>= 0.92` / `0.85–0.92` | `>= 0.88` / `0.80–0.88` | `>= 0.85` / `0.75–0.85` | `< WARN` |
| **S7b** | **Silicon Energy Efficiency (`tok / Joule`)** | `tokens / integral((P_dgpu + P_apu) dt)` | `>= 4.0 tok/J` / `2.5–4.0` | `>= 2.0 tok/J` / `1.2–2.0` | `>= 0.8 tok/J` / `0.4–0.8` | `< WARN` |

---

## 3. Objective Threshold Registry — Silicon ↔ Harness Bridge KPIs (`H1`–`H3`)

These indicators link raw hardware efficiency directly to **coding-harness meta-architectures** (Claude Code, OpenCode, Hermes, Cline, Aider, Continue):

| ID | Indicator | Exact Measurement | PASS | WARN | FAIL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | **Grammar Mask CPU Overhead (`llguidance`)** | `mean_mask_us / mean_ITL_us` on JSON tool schema | `<= 8%` (`<= 500 µs/tok`) | `8–15%` | `> 15%` |
| **H2** | **Multi-Turn KV Prefix Reuse & Subagent Isolation** | `cached_prompt_tokens / total_prompt_tokens` on Turn 2+ with interleaved sidecar | `>= 70%` reuse & `0` primary evictions | `50–70%` reuse | `< 50%` or primary slot evicted |
| **H3** | **Time-to-Valid-Tool-Call (`TTFT + T_tool_ms`)** | End-to-end wall ms to valid schema-checked tool call | `<= 450 ms` (Profile A) / `<= 750 ms` (Profile B) | `<= 900 ms` / `<= 1400 ms` | Invalid JSON or `> WARN` |

---

## 4. Executable Audit Suite Catalog (`crates/versorc-audit`)

| Audit | Subcommand | Primary Domain |
| :--- | :--- | :--- |
| `audit_01`–`06` | `fidelity`, `lookahead`, `zero-alloc`, `puf-resonance`, `bandwidth`, `symbiosis` | Mathematical invariants, zero-alloc, interconnect budgets |
| `audit_07`–`09` | `coherence`, `harness`, `throughput` | KV isolation, OpenAI wire integrity, sub-ms dispatch |
| `audit_10`–`17` | `qwen3next`, `tri-attractor`, `libdis`, `moe-dynamics`, `vulkan-dense`, `flash-attn`, `dense-layer`, `multi-strata` | MoE tiering, Vulkan 1.3 SPIR-V parity (`cos >= 0.9999`) |
| `audit_18`–`20` | `endpoint`, `telemetry`, `viability` | Endpoint TTFT/tok/s monitor, competitive viability vs Ollama |
| `audit_22`–`24` | `tool-grammar`, `agent-pathologies`, `real-eval` | `llguidance` tool loop, agent pathology guards, 7-gate industrial scorecard |
| **`audit_25`** | **`silicon-roofline`** | **All 10 objective indicators (`S1`–`S7` + `H1`–`H3`) with Vulkan `VkQueryPool`, Linux thermal/power, DDR5 contention, and JSON regression artifact (`audit/silicon_roofline_latest.json`)** |

---

## 5. Standard Execution Commands

```bash
# Profile A: Full-VRAM Silicon Roofline + Harness Bridge (against live :11434 or standalone)
./target/release/versorc-audit silicon-roofline \
  --vrc models/granite-3.1-3b-clifford4-dp4a.vrc \
  --tokens 256 --ctx-size 4096 --contention \
  --out audit/silicon_roofline_granite3b.json

# Profile B: Dual-GPU Strata v2 Overflow (RTX 4050 VRAM + Radeon 680M UMA DDR5)
./target/release/versorc-audit silicon-roofline \
  --vrc models/olmoe-1b-7b-clifford4-dp4a.vrc \
  --tokens 256 --ctx-size 4096 --contention \
  --out audit/silicon_roofline_olmoe7b.json
```
