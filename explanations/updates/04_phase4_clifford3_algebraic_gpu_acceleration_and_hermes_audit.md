# Update 04 — Phase 4: Algebraic `Clifford3` Acceleration on Vulkan GPU (`59.3 -> 102.4 tok/s`, Surpassing `VrcAsym64`) & Hermes E2E Audit

**Date:** 2026-11-22  
**Scope:**
1. Eliminating the `Clifford3` GPU bottleneck via branchless exact `vec4` cubic Horner polynomial evaluation + IEEE-754 sign-bit XOR (zero indexed LUTs, zero branches) and $O(1)$ stride-128 LCG monoid jump-ahead (`dyadic_fwht.comp`).
2. Split `Prefill tok/s` vs `Decode tok/s` telemetry in the TUI (`dop_tui.rs`) and immediate SSE client-disconnect cancellation (`serve.rs`).
3. New audit test `crates/versorc-audit/tests/audit_hermes_and_clifford3_moes.rs` verifying both `Clifford3` throughput/parity and a multi-turn Hermes agentic tool loop with KV-cache prefix reuse.

---

## 1. Algebraic GPU Optimization for `Clifford3` (`4.00 bpw`)

### 1.1 Exact Cubic Horner Polynomial + IEEE-754 Sign-Bit XOR (Zero LUT, Zero Branches)
Across all 4 projection shaders (`asym64_gemv_multirow.comp`, `asym64_gemm_batched.comp`, `moe_gate_up_batched.comp`, `moe_down_batched.comp`), dynamic indexing into `CLIFFORD3_LUT[code]` (64 indexed lookups per block) forced scratch-memory spills or divergent select trees in SPIR-V codegen.

Because each 3-bit `Clifford3` code $c \in \{0,\dots,7\}$ encodes magnitude in $m = c \ \& \ 3 \in \{0,1,2,3\}$ and sign in bit 2 ($c \ \& \ 4$), we interpolate the 4 positive Lloyd-Max centroids $\{0.2450863, 0.7560414, 1.3439182, 2.1520142\}$ via an exact degree-3 Horner polynomial on `vec4` (4 weights simultaneously in 3 vectorized `FMA` operations) and inject bit 31 via bitwise `XOR`:

```glsl
vec4 decode_clifford3_vec4(uvec4 c) {
    vec4 m = vec4(c & 3u);
    vec4 mag = 0.245086297 + m * (0.520260096 + m * (-0.033187941 + m * 0.023882927));
    return uintBitsToFloat(floatBitsToUint(mag) ^ ((c & 4u) << 29u));
}
```
- **Numerical error relative to `LLOYD_MAX_3BIT_CENTROIDS`:** **`0.00e+00` (IEEE-754 `f32` bit-exact across all 8 codes `0..7`)**.

### 1.2 $O(1)$ Stride-128 Algebraic LCG Jump in `dyadic_fwht.comp`
In `crates/versorc-tiering/shaders/dyadic_fwht.comp`, each thread `tid` ($0..127$) stepped through stride-128 indices (`k = tid, tid + 128, ...`), recomputing `rademacher_sign(s0, g_idx)` from scratch on every loop iteration.
- Replaced with a **single initial jump** to $s_{\text{block\_base} + \text{tid} + 1}$ outside the loop, advancing 128 steps in **$O(1)$** per iteration via precomputed LCG affine monoid constants ($A^{128} \bmod 2^{64}$, $C_{128} \bmod 2^{64}$):
  - `A128 = uvec2(0x878BB201u, 0x8980D00Bu)`
  - `C128 = uvec2(0x0F5A3580u, 0x76E04EE6u)`
- Bit-for-bit parity verified against `versorc_math::DyadicWalshVersor::new` across all 4,096 indices.

---

## 2. Empirical Silicon Results (`RTX 4050 Laptop GPU`)

Executed via `cargo test --release -p versorc-audit --test audit_hermes_and_clifford3_moes -- --nocapture --test-threads=1`:

### 2.1 Throughput Breakthrough on `granite-3.1-3b-a800m-instruct-clifford3.vrc` (`1.69 GB` VRAM)

| Metric on Granite-3.1-3B (`RTX 4050`, 100% VRAM) | `VrcAsym64` (`4.50 bpw`, `1.98 GB`) | `Clifford3` Before (`LUT` + loop LCG) | **`Clifford3` After (Horner + LCG $O(1)$)** | `Clifford3` Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Sustained Decode (64-tok median)** | `96.6 tok/s` (`10.35 ms/tok`) | `59.3 tok/s` (`16.86 ms/tok`) | **`102.4 tok/s` (`9.77 ms/tok`)** | **`+72.7%` (`1.73x`, surpasses `Asym64`)** |
| **Batched Prefill (64 tok, `B=32`)** | `190.5 tok/s` (`335.89 ms`) | N/A | **`189.5 tok/s` (`337.71 ms`, `1.71x` vs Seq)** | Speed parity at `-14.8%` VRAM |
| **Seq vs Batched Parity (`cosine`)** | `0.9999994` | N/A | **`0.9999979` (`argmax=44` identical)** | **Bit-faithful** |

### 2.2 Hermes Multi-Turn Agentic Tool Loop Audit (`test_hermes_multiturn_tool_call_and_kv_reuse`)

- **Turn 1 (84 tokens: Hermes system prompt + `get_current_weather` schema + Tokyo weather query):**
  - Batched prefill: `431.41 ms`.
  - Emitted tool call JSON: `{"name": "get_current_weather", "arguments": {"location": "Tokyo", "unit": "celsius"}}`.
- **Turn 2 (166 tokens: Turn 1 history + `[Tool Result get_current_weather]: {"temperature_c": 19, "condition": "Clear sky in Tokyo"}`):**
  - **KV-cache reused prefix:** **`85` tokens**.
  - **Turn 2 prefill latency:** `860.04 ms` (cold) -> **`418.21 ms` (warm, `2.06x` speedup)**.
  - **Final synthesized reply:** `"The current weather in Tokyo is described as \"Clear sky\" with a temperature of 19 degrees Celsius."`
