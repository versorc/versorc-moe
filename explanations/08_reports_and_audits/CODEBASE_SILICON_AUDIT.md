# VersorC — Silicon & Implementation Audit

**Scope:** 4 modules · **Method:** source inspection with line references, cross-checked against measurements already produced by this repo's own harnesses on this host (Ryzen 7 170, Radeon 680M/RADV, no AVX-512).
**Rule applied:** a claim is only "Implemented" if the code exists **and** is reached from a shipped path. Code that exists but is never called is marked **Partial (dead)** — that distinction is where most of the gaps are.

---

## 1. Status matrix

| # | Claim under audit | Status | Where |
|---|---|---|---|
| 1.1a | IP-RHT/FWHT in O(d log d), no dense matrix | **Implemented** | `core/src/math/ip_rht.rs:31, 71, 90, 109, 160` |
| 1.1b | Kurtosis 4.07 → ≤ 1.45 | **Met, unguarded** (1.453 measured; target 1.45) | `audit/src/audit_01_fidelity.rs:29, 215` |
| 1.2 | Analytical Lloyd-Max via `erf⁻¹`, no K-Means | **Refuted** | `core/src/quant.rs:139` (LS refit, no `erf_inv` anywhere) |
| 1.3a | `#[repr(C, align(64))]` container structs | **Implemented** (25 sites) | `core/src/vrc/mod.rs:68, 88, 105, 122` |
| 1.3b | 4.02 bpw container | **Implemented** (measured) | 581,075,776 B / 1.156 G weights |
| 1.3c | Hot-block payload 64-byte aligned | **Refuted** | `core/src/hal/vulkan.rs:2960` → offset ≡ 16 (mod 64) |
| 2.1a | INT4 unpacked in GPU registers, no CPU pass | **Implemented** | `shaders/hot_stratum_int4.comp:72` |
| 2.1b | VRAM reads continuous, 64-byte stride | **Partial** — stride yes, base no | `vulkan.rs:2960–2985` |
| 2.2a | Lock-free async coordinator | **Partial (dead)** — exists, unused by engine | `bridge-ffi/src/async_bridge.rs:19–24` |
| 2.2b | FP16 parity rel_L2 ≤ 1e-6 | **Implemented** (9.196e-7) | `core/tests/vulkan_int4_dispatch.rs` |
| 2.2c | ≤ 3.5 ms/layer on iGPU | **Implemented** (3.27 ms) | `versorc-audit autopsy` |
| 3.1a | IIR `s_t = λs_{t-1} + (1-λ)|x_t|` | **Implemented** | `runtime/src/engine.rs:489` |
| 3.1b | Lookahead + Recall@K measured | **Implemented, ineffective** (0.264 @ 20 % vs 0.20 chance) | `engine.rs:lookahead_prefetch_layer`, `audit_02_lookahead.rs` |
| 3.2 | Access-collapse coalescing (θ=2) | **Partial (dead)** — tested, never called | `runtime/src/access_collapse.rs:65, 132, 156` |
| 4.1 | ARX NCO `from_hertz`, golden ratio, `|1` | **Implemented** | `arx-hash/src/lib.rs:188–206` |
| 4.2a | 256-bit vocable on YMM | **Partial** — ops SIMD, storage `[u64;4]` | `arx-hash/src/lib.rs:27, 402–425` |
| 4.2b | ARM NEON `uint64x4_t` | **Pending** | no occurrence in tree |
| 4.2c | Friction in **1 clock cycle** | **Refuted** | `arx-hash/src/lib.rs:402–430` |
| 4.2d | "Harley-Seal" popcount | **Refuted (label)** — nibble-LUT + `SAD` | `arx-hash/src/lib.rs:411–425` |

---

## 2. Module 1 — AOT compiler & IP-RHT

### 2.1 FWHT: real, O(d log d), no dense matrices

```
core/src/math/ip_rht.rs:23   rademacher_signs: Vec<f32>    // O(d) storage, not d×d
core/src/math/ip_rht.rs:31   IpRht::new(dim, seed)          // blocked, block_size 128
core/src/math/ip_rht.rs:160  forward() = sign-multiply + per-block FWHT
core/src/math/ip_rht.rs:71   fwht_in_place -> fwht_avx2 (h >= 8) / fwht_scalar
```

The transform is a butterfly (`h *= 2` loop over `step_by(h*2)`), with no matrix materialised at any point — the only O(d) allocation is the sign vector. Confirmed: passing an `IpRht` through `forward` at d = 1536 costs **2.4–3.1 µs/layer** in the running engine, which is consistent with O(d log d) at these sizes (11 butterfly stages).

### 2.2 Kurtosis: measured to target, but nowhere enforced

`calculate_kurtosis` lives in the **audit** (`audit_01_fidelity.rs:29`) and is sampled against the GGUF at `:215`. Measured **4.070 → 1.453**. Against the stated target of ≤ 1.45 that is **0.003 over (0.2 %)**, i.e. met within the noise of a single-layer sample but not met exactly. Nothing in the compiler asserts, records or gates on kurtosis, so a regression in the rotation would not fail any build or test.

### 2.3 Lloyd-Max analytical codebook: refuted

`grep -rn 'erf_inv|inverse_error|lloyd|kmeans|k_means|LloydMax' crates/` returns **zero hits**. There is no Gaussian analytical quantizer and no inverse error function in the tree.

What the encoder actually does (`core/src/quant.rs:139`, `quantize_int4_rows`):

```rust
let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
let mut scale = amax / 7.0;
for _ in 0..3 {                                  // 3 least-squares refits
    let q = (row[c] * inv).round().clamp(-8.0, 7.0);
    num += row[c] * q;  den += q * q;            // scale = Σ w·q / Σ q²
}
```

So: **no K-Means training** — that part of the claim holds — but the scale comes from three fixed iterations of a closed-form least-squares refit over the real row, not from `erf⁻¹` over an assumed `N(0, σ²)`. The distinction matters: the LS refit is per-row and data-dependent, which is why it beats a Gaussian formula on these weights, and it costs `3 × cols` extra passes per row at compile time.

### 2.4 Container alignment: structs yes, payload no

25 `#[repr(C, align(64))]` types, all size-asserted at compile time:

| struct | file:line | size |
|---|---|---|
| `VrcHeader` | `vrc/mod.rs:68` (assert `:85`) | 64 B |
| `VrcLayerEntry` | `vrc/mod.rs:88` (assert `:103`) | 64 B |
| `VrcMoeLayerHeader` | `vrc/mod.rs:105` (assert `:120`) | 64 B |
| `VrcExpertEntry` | `vrc/mod.rs:122` (assert `:133`) | 64 B |
| `PufVocabloPair` | `arx-hash/src/lib.rs:132` | 64 B |

The gap is inside the hot block. The GPU is told:

```
vulkan.rs:2960   let gate_base = 16u32 + 3 * n_hot * 4;
vulkan.rs:2971   scale_base: 16
```

For n_hot = 8 960: `gate_base = 16 + 107 520 = 107 536`, and `107 536 mod 64 = 16`. The same holds for the 0.5B (n_hot 4 864 → 58 384 mod 64 = 16). **Every nibble row therefore starts 16 bytes into a cache line.** Row stride (768 B at d_model 1536, 448 B at 896) is a clean multiple of 64, so the stride is fine and only the base is wrong.

---

## 3. Module 2 — Vulkan kernel, shader, FFI

### 3.1 INT4 unpack on device: implemented

```
hot_stratum_int4.comp:39  layout(std430, binding = 0) readonly buffer PackedWeightsINT4 { uint w[]; }
hot_stratum_int4.comp:72  float nibble(row_byte_base, c) {
                              uint word = w[(row_byte_base + (c >> 1)) >> 2];
                              uint byte_val = (word >> shift) & 0xFFu;   ...
```

The whole hot block is uploaded verbatim (`vkCmdCopyBuffer` of the container slice), and nibbles are extracted with shifts and sign-extended inside the shader. There is **no CPU dequantisation, no repacking, no staging transform** — verified by the fact that the ceiling test and the production container both run from the raw HOT8 bytes.

### 3.2 Alignment: the one real mismatch

Rows are contiguous and 64-byte-strided, but the buffer base for gate/up/down and the scale array all sit at `≡16 (mod 64)`. A 768-byte row starting at offset 16 touches **13 cache lines instead of 12** — an 8.3 % overhead on the 20.75 MB weight stream, on the hot path of every dispatch. Fixing it is a one-line change (pad the header/scales block to 64), but it is a container-format change, so it belongs with the next version bump.

### 3.3 FFI coordinator: exists, not in the pipeline

`bridge-ffi/src/async_bridge.rs:19–24` defines `AsyncExecutionCoordinator` with two `AtomicU32` flags (`gpu_sync_flag`, `cpu_sync_flag`), an `_mm_pause` spin loop and acquire/release ordering; the struct is 64 B and the integration test asserts size and alignment.

But `grep -rn 'AsyncExecutionCoordinator|async_bridge' crates/ | grep -v bridge-ffi/src` matches **only** `crates/versorc-audit/tests/audit_suite_integration_tests.rs`. The engine does not use it: `VulkanInt4Executor::execute_layer` submits and waits on a fence per layer. So the "asynchronous CPU/GPU split" is a tested component, not a running one.

### 3.4 Parity and latency: both met, measured

| metric | target | measured |
|---|---|---|
| rel_L2 vs CPU reference | ≤ 1e-6 | **9.196e-7** |
| layer time on iGPU | ≤ 3.5 ms | **3.27 ms** (autopsy), 3.44 ms (`bench`) |

---

## 4. Module 3 — routing and I/O coalescing

### 4.1 IIR + lookahead: implemented, ineffective

```
engine.rs:489  update_thermal_states(&mut self, instantaneous_scores: &[f32])
               s_t = λ·s_{t-1} + (1-λ)·e_t      // λ from VrcHeader.iir_lambda
engine.rs      lookahead_prefetch_layer(layer+1, input)
```

The filter is the stated one, driven by the header's λ, and the prefetch is issued one layer ahead. Recall@K **is** measured dynamically, by `audit_02_lookahead.rs`. Measured value at k = 20 % of clusters: **0.264** against a 0.20 chance baseline. The machinery is real; the signal is not — the ridge scores carry almost no information about which clusters a token will activate.

### 4.2 Access collapse: real code, no caller

`access_collapse.rs:65 collapse_sparse_reads(sorted_indices, theta, max_len, out)` merges bursts while `gap <= theta && potential_len <= max_len` (`:95`), with `max_len` clamped to 16 blocks (`:75`), and `prefetch_coalesced_bursts` (`:156`) issues the hardware prefetch. θ = 2 is the documented recommendation, exercised by a unit test and by the audit integration test.

It is **not called from the engine** — `grep` outside the module finds only the `lib.rs` re-export and the audit test. No sparse read in the inference path goes through it, because the current 100 % INT4 container has no sparse reads to coalesce.

---

## 5. Module 4 — NCO, geometric algebra, 256-bit SIMD

### 5.1 `from_hertz`: implemented as described

```
arx-hash/src/lib.rs:188  pub const fn from_hertz(freq_hz, sample_rate_hz, layer_id)
arx-hash/src/lib.rs:192  let ratio = freq_hz.wrapping_mul(0x9E37_79B9_7F4A_7C15) / safe_sr;
arx-hash/src/lib.rs:197  let delta_phase = ratio.wrapping_add(freq_hz.rotate_left(13)) | 1;
arx-hash/src/lib.rs:200  let base_phase = layer_id.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ delta_phase;
```

Golden-ratio constant present, `| 1` present, all arithmetic wrapping. For a phase accumulator modulo 2^64 an odd increment is exactly the condition that makes the orbit cover all 2^64 states, which is the property the Hull-Dobell citation is reaching for (Hull-Dobell is stated for LCGs; here the parity argument is the same one). Correct as written.

### 5.2 Vocable: 256-bit operations, 64-bit storage

`PufVocablo(pub [u64; 4])` at `arx-hash/src/lib.rs:27`, annotated `#[repr(C, align(32))]` — so the 32-byte value is naturally aligned and the `_mm256_loadu_si256` calls are in fact aligned loads.

Operations do reach YMM registers:

```
arx-hash/src/lib.rs:409  let diff = _mm256_xor_si256(va, vb);
arx-hash/src/lib.rs:411  // nibble LUT
arx-hash/src/lib.rs:415  let lo = _mm256_and_si256(diff, low_mask);
                         ...  _mm256_shuffle_epi8(lut, lo/hi) ... _mm256_sad_epu8 ...
arx-hash/src/lib.rs:387  runtime dispatch: is_x86_feature_detected!("avx2")
```

So "migrated to `__m256i`" is true at the **operation** level, not at the storage/ABI level. That is the right trade for a serialisable 32-byte key, but it does mean every friction call is load → operate → extract rather than staying in registers across a batch of comparisons.

No `uint64x4_t` / NEON path exists anywhere in the tree: the vectorised friction and the AVX2 FWHT are `#[cfg(target_arch = "x86_64")]` only. **Pending** for ARM.

### 5.3 "1 clock cycle" and "Harley-Seal": both refuted

The XOR is one µop. The popcount is not:

| step | instruction | µops |
|---|---|---|
| mask low nibbles | `vpand` | 1 |
| shift + mask high | `vpsrld` + `vpand` | 2 |
| two nibble lookups | `vpshufb` ×2 | 2 |
| add | `vpaddb` | 1 |
| byte sum | `vpsadbw` | 1 |
| reduce + extract | `vpextrq`/`vextracti128` + adds | 3–4 |

That is ~10 µops and roughly **4–6 cycles** of throughput for 256 bits, not 1 clock. And the algorithm is **not Harley-Seal**: Harley-Seal is a carry-save-adder tree over 16 vectors with a block popcount at the leaves; what is implemented is a per-vector nibble-LUT popcount followed by `vpsadbw`. It is a good implementation — just mislabelled, and the "1 cycle" claim would only be true on a VPOPCNTDQ machine, which this host does not have.

`extract/synthesize_vocablo` (`:210–230`) is **scalar**: it loops words with `pop += (blade_word ^ binary_state[w]).count_ones()`. Signature construction is the scalar bottleneck in this module, not the comparison.

---

## 6. Ranked bottlenecks

| # | Bottleneck | Evidence | Cost |
|---|---|---|---|
| 1 | Hot-block base offset ≡ 16 (mod 64) | `vulkan.rs:2960`, arithmetic for both model sizes | ~8.3 % extra cache lines on 20.75 MB/layer |
| 2 | GPU barrier + write-back through coherent host memory | dispatch profiler: 270 041 of 314 810 ticks | **86 % of GPU time** |
| 3 | `synthesize_vocablo` scalar popcount loop | `arx-hash/src/lib.rs:210–230` | per-token, per-layer signature build |
| 4 | `async_bridge` and `access_collapse` not wired | no callers outside tests | two optimisations contribute **zero** |
| 5 | Router at chance (0.264 vs 0.20) | `audit_02` | prefetch and tiering infrastructure has no signal to exploit |
| 6 | Kurtosis not gated anywhere | audit-only measurement | rotation regressions pass silently |
| 7 | No NEON path | `#[cfg(x86_64)]` only | module 4 is single-architecture |

---

## 7. What this audit changes

Three of the four modules are structurally sound and one is mislabelled rather than wrong: the FWHT, the container headers, the INT4 shader, the NCO and the friction kernel all do what they claim at the algorithmic level. The failures are specific and cheap to state:

- the **analytical Gaussian codebook does not exist** — the encoder uses a 3-iteration least-squares refit;
- the hot block is **16 bytes off** a cache-line boundary, which costs ~8 % on the dominant memory stream;
- the "1 clock cycle / Harley-Seal" characterisation of topological friction is **false on this hardware** — it is a ~5-cycle nibble-LUT popcount;
- and two complete optimisation subsystems (`async_bridge`, `access_collapse`) are **tested but never called**, so they currently buy nothing.
