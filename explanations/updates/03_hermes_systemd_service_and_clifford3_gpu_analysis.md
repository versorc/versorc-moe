# Update 03 — Persistent OpenAI Service for Agent Harnesses, `Clifford3` (`versorc-math` vs Vulkan) Analysis & Launch Guide

**Date:** 2026-11-22  
**Scope:**
1. Zero-touch integration with external agent harnesses (such as Hermes Agent) via a `systemd --user` service (`services/versorc.service`) and autonomous `VRC6` priority resolution in `serve.rs`.
2. Root-cause hardware analysis of why `Clifford3` is `4.46x` faster than `VrcAsym64` on CPU AVX2 (`00_versorc-math`) yet `-38.6%` slower in the initial Vulkan GPU baseline (`59.3` vs `96.6 tok/s`).
3. Release readiness across all three ecosystem repositories (`00_versorc-math`, `03_versorc-libdis`, `02_versorc-moe`).

---

## 1. Automated Harness Integration (`systemd --user` Service)

### 1.1 Autonomous `VRC6` Priority Resolution in `crates/versorc-cli/src/serve.rs`
- External clients configured with `provider: "custom"` and `base_url: "http://localhost:11434/v1"` frequently request standard model tags such as `granite-3.1-3b-a800m-instruct-Q4_K_M`.
- When legacy `VRC\0` (v4/v5) containers coexist in `models/` alongside autonomous `VRC6` containers (`granite-3.1-3b-a800m-instruct-autonomous.vrc`), selecting by tag previously risked binding a legacy partial container.
- `load_configured_backend_with_dram_and_ctx` in `crates/versorc-cli/src/serve.rs` was updated so tag resolution always prioritizes valid autonomous `VRC6` containers (`VrcAutonomousModel::open(&m.path).is_ok()`).

### 1.2 Persistent User Daemon
- Using the repository unit template in `services/versorc.service`, the user daemon runs persistently on port `11434` (`Restart=on-failure`).
- Verified live HTTP response (`POST http://localhost:11434/v1/chat/completions`):
  ```json
  {"id":"chatcmpl-versorc","object":"chat.completion","model":"granite-3.1-3b-a800m-instruct-autonomous","choices":[{"index":0,"message":{"role":"assistant","content":"The color of a sunset varies depending on the time of day and location, but generally, it's associated with warm hues such as oranges,"},"finish_reason":"length"}],"usage":{"prompt_tokens":57,"completion_tokens":32,"total_tokens":89}}
  ```

---

## 2. Why Baseline `Clifford3` Was Faster on CPU AVX2 (`00_versorc-math`) Than on Vulkan GPU (`59.3` vs `96.6 tok/s`)

Auditing `00_versorc-math/src/kernels/clifford_3bit_avx2.rs` and `00_versorc-math/src/versor/dyadic.rs` against `crates/versorc-tiering/shaders/dyadic_fwht.comp` and `vram_full_model.rs` identified **three hardware architectural causes**:

1. **Per-thread 64-bit LCG Rademacher recomputation inside the GPU shader (`dyadic_fwht.comp`):**
   - On **CPU (`00_versorc-math/src/versor/dyadic.rs:50-63`)**, `DyadicWalshVersor::new` precomputes `sign_xor_masks: Vec<u32>` (`0x0000_0000` or `0x8000_0000`) once at construction time; inference applies a single-cycle vector `XOR`.
   - In the initial **GPU (`dyadic_fwht.comp`)** implementation, `rademacher_sign(s0, g_idx)` recomputed the 64-bit LCG PRNG **from scratch in every thread, layer, and token** via binary exponentiation (`while (rem > 0u)`) emulated in 32-bit SPIR-V (`umulExtended` + `uaddCarry`), adding ~120-150 integer ALU instructions and intra-warp branch divergence before starting the FWHT butterfly.
2. **129 separate Vulkan dispatches and 129 extra VRAM barriers per token (`vram_full_model.rs`):**
   - `VrcAsym64` performs zero runtime activation rotations (`0` FWHT dispatches).
   - `Clifford3` dispatches **4 separate `dyadic_fwht.comp` passes + 4 global `vkCmdPipelineBarrier` barriers per layer** (before QKV, before O, before MoE Gate/Up, and before MoE Down across `top_k * n_ff = 8 * 512`), plus 1 before LM Head = **129 dispatches and 129 activation roundtrips to VRAM per token**. That memory traffic exceeded the `~300 MB` bandwidth reduction gained from `4.50 -> 4.00 bpw`.
3. **YMM register `vpermps` (CPU) vs indexed GLSL `CLIFFORD3_LUT` array (GPU):**
   - On **CPU AVX2 (`clifford_3bit_avx2.rs:49,55`)**, `_mm256_permutevar8x32_ps(table, idx)` (`vpermps`) resolves 8 Lloyd-Max centroid lookups in **1 cycle directly in YMM registers**, outperforming `VrcAsym64` (`285.8 us` vs `1,274.7 us` = **`4.46x` faster on CPU**).
   - On **GPU GLSL**, indexed `CLIFFORD3_LUT[code]` performed 16 dynamically indexed array reads per thread, whereas `VrcAsym64` unpacked 4-bit nibbles with bit-shifts and direct `float(nibble)` conversion in 1 ALU instruction.
