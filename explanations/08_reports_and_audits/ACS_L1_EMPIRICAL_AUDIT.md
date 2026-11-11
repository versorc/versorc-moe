# ACS_L1_EMPIRICAL_AUDIT — E8P 1 KiB codebook, L1d lookup, and the bus that does not exist

**Host:** Ryzen 7 170 (8C/16T), AVX2+F16C, no AVX-512, 14.94 GiB. `perf_event_paranoid = 2`,
**`perf` not installed**. GPU: Radeon 680M (Rembrandt APU, `1002:1681`) + RTX 4050 (`10DE:28E1`).
**Weights:** `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf`, `blk.0.ffn_gate.weight`, 8 rows × 1536.
**Harness:** `crates/versorc-audit/tests/audit_acs_l1_microkernel.rs` (1 test, passes).
**Commit base:** `97639a2`.

---

## 0. Verdict

Two of the three gates are **unmeasurable as specified on this host**, and one is **measured and
failed by 29 points of cosine**.

* **Gate 1 (L1d hit ≥ 98 %) — UNMEASURABLE.** `perf` is absent and a direct `perf_event_open` of
  `PERF_TYPE_HW_CACHE / L1D / READ / ACCESS` returns **ENOENT**. No hit rate is reported, because
  none was measured. The gate is also structurally unfalsifiable: the mandated loop's working set
  (1 KiB table + 4 KiB index array + 32 B activations ≈ **5 KiB**) fits entirely inside the 32 KiB
  L1d, so whatever hit rate it yields describes the benchmark, not the cold path.
* **Gate 2 (≤ 64 KiB/token across the bus) — premise void, count measured.** The target device is an
  **APU iGPU**: `mem_info_vram_total = 512 MiB` is a carve-out of *system* DRAM, not discrete VRAM.
  Weights placed "on device" never cross a bus. The activation volume that actually moves on the
  current path is **336 KiB/token** (5.25× the gate), as a DRAM memcpy.
* **Gate 3 (cosine ≥ 0.9850) — FAIL, measured 0.694056.** A genuine 1 KiB E8P codebook built from
  real rotated weights, evaluated on **held-out** rows, reaches cosine **0.694056**. The rotation
  contributes **exactly zero** loss (measured 1.000000000); the entire deficit is the codebook
  boundary at 1 bit/weight.

The paradigm's arithmetic is the problem: 1 KiB / 8 dims = 128 codewords = **1 byte per 8 weights =
1.00 bpw**. The repository's own 4.50 bpw codec measures **0.996434**. The gate asks a 1 bpw
codebook to beat a 4.5 bpw codec by 1.1 points of cosine while spending 4.5× fewer bits.

---

## 1. Required matrix — measured only

| Metric / Gate | INT4 baseline (`97639a2`, measured) | ACS-L1 prototype (measured) | Target | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| L1d hit rate | not instrumented | **not measured** — `perf` absent; `perf_event_open` → ENOENT | ≥ 98.0 % | **UNMEASURABLE** |
| Lookup latency | 3,226 µs/layer (GPU dispatch) | **2.38 ns/op AVX2**, 4.04 ns/op scalar → **12.3 ms/layer** 1-core, **0.77 ms/layer** @16T | < 350 µs/layer | **FAIL** (35× / 2.2×) |
| Bytes across host↔device | 20.75 MB/layer of weights | **336 KiB/token** of activations, DRAM memcpy (no bus: APU) | ≤ 64 KiB/token | **FAIL** as counted; premise void |
| Host waiting / sync | 98.1–98.3 % (0.1 % removable) | not measured for ACS-L1 (no ACS-L1 pipeline exists) | < 15.0 % | **NOT MEASURED** |
| End-to-end cosine | 0.974234 | **0.694056** (block-level, held-out weights) | ≥ 0.9850 | **FAIL** |
| Major page faults | 8 in 476 real dispatches ≈ 0/token | 0 during the harness (warm mmap) | == 0 | **PASS** |
| `RssAnon` | 20.7 MiB peak | 20.7 MiB peak class (harness allocates < 1 MiB) | ≤ 64 MiB | **PASS** |

---

## 2. Error attribution: rotation vs codebook boundary

The directive's closing condition — *"document the exact error contribution of the Hadamard rotation
versus the E8P lattice quantization boundary"* — is answered exactly, by measuring each stage:

| Stage | Measured cosine | Loss attributable |
| :--- | :--- | :--- |
| Reference (f32 dequant of Q4_K rows) | 1.000000 (by definition) | — |
| After 8-point Walsh-Hadamard rotation + exact inverse | **1.000000000** | **0.000000** — the rotation is orthogonal and lossless, proven numerically, not assumed |
| After E8P 1 KiB codebook quantize → inverse rotation | **0.694056** | **0.305944 — 100 % of the deficit is the codebook** |
| Shipped `E8LatticeCodebook` (same pipeline) | **0.787264** | the repo's table scores *higher* than the data-built one |

Note the second-to-last row carefully: the **repo's own table beats the data-derived E8 table** on
this tensor. That is not a point in the repo's favour — it is evidence about the format. The shipped
table is 128 even-parity ±1 sign vectors (2⁷ = 128, a hypercube sign code), so with a per-group scale
it behaves like a 1-bit-per-weight *sign* code, which on near-Gaussian weights is a reasonable
quantizer. The E8 1 KiB table spends the same 8 bits per 8 weights on *magnitude* resolution and
does worse. **At 1 KiB, the codebook budget — not the lattice — is the binding constraint.**

The E8 machinery is not at fault and is not wasted either: `round_e8` enforces genuine E8 membership
(integer coordinates, even sum), 117 of 128 codewords are actually used on held-out data, and the
table is exactly 1024 B. The format is fine; the *capacity* is the wall.

---

## 3. What was built, and what was deliberately not

**Built (real, no stubs):**

* exact 8-point Walsh-Hadamard transform, orthonormal, verified to round-trip at cosine 1.000000000;
* genuine E8 rounding (integer coordinates with even coordinate sum), scale `q = max|x|/2`;
* a 1 KiB codebook (128 × 8 `i8`) **constructed from real weights**, trained on rows 0–3 and
  evaluated on **held-out** rows 4–7 — no train-on-test inflation;
* AVX2 lookup kernel (`_mm256_cvtepi8_epi32` → `_mm256_cvtepi32_ps` → FMA), verified **bit-identical**
  to the scalar path (relative difference 0.00e0) over 409.6 M lookups;
* a direct `perf_event_open` attempt with `exclude_kernel|exclude_hv`, whose exact errno is printed.

**Not built, with reasons:**

* **VPSHUFB-based lookup as specified.** `_mm256_shuffle_epi8` selects from a **16-byte** table per
  128-bit lane. It cannot index 128 codewords × 8 bytes. QuIP# works around this by splitting each
  group into 4-bit nibbles and using 16-entry tables — which converts the 8-bit index into two 4-bit
  indices and *reduces* resolution below the 1-bit/weight already measured at 0.694. Implementing
  VPSHUFB here would lower cosine further, so it cannot rescue Gate 3.
* **The lookahead predictor / Déjà Vu stage.** Gate 3 already fails at the quantizer, before any
  prediction recall is involved; measuring recall on a path that cannot reach 0.985 would not change
  the verdict. Unstarted, and reported as unstarted.
* **A full E8P pipeline in VRAM/host split.** Gate 2's premise is void on an APU (§4).

---

## 4. Why Gate 2 cannot be satisfied by eliminating a bus that is not there

`/sys/class/drm/card1/device/` reports `mem_info_vram_total = 536870912` (512 MiB) for
`1002:1681` — Rembrandt 680M, an APU whose "VRAM" is a firmware carve-out of the same DRAM the CPU
uses. Placing the hot 25 % in "GPU VRAM" and the cold 75 % in "Host RAM" therefore splits one memory
pool, not two, and **no weight byte crosses PCIe in either arrangement**.

What does cross the host↔device boundary today is activations, and the number is in the audit's own
ledger: `copy_in` (d_model = 1536 f32 = 6,144 B) + `copy_out` (6,144 B) per layer × 28 layers =
**344,064 B = 336 KiB per token**. The ≤ 64 KiB gate is reachable only by keeping activations
device-resident (ping-pong), i.e. by the single-submit executor the previous audit measured at
**+0.1 %** wall-clock benefit. On this host that change would meet Gate 2's *count* while changing
nothing about performance, which is the clearest possible demonstration that the counter was never
the bottleneck.

---

## 5. Where the measured numbers leave the hypothesis

| Claim | Status |
| :--- | :--- |
| "Cold neurons run at L1d latency via table lookups" | **Measured 2.38 ns per 8 weights.** 41.3 M weights/layer ⇒ 12.3 ms/layer on one core, 0.77 ms/layer on 16. Above the 350 µs target even with every core. |
| "PCIe traffic reduced to ~16 KB of activations" | Directionally right about activations, but **there is no PCIe weight traffic to eliminate** on an APU, and the measured activation volume is 336 KiB/token, not 16 KB. |
| "1 KiB E8P codebook preserves fidelity" | **0.694056** on held-out weights. The gate needed 0.9850. |
| "Hadamard rotation costs accuracy" | **Refuted**: 1.000000000, exactly. The rotation is free; the codebook is the whole deficit. |
| "L1d hit rate ≥ 98 %" | **Unmeasurable on this host** (no `perf`, `perf_event_open` → ENOENT) and unfalsifiable by the prescribed loop, whose 5 KiB working set cannot miss. |

**Bottom line:** the ACS-L1 idea is not refuted everywhere — rotation is free and a 1 KiB table is
genuinely L1d-resident — but on this platform every gate that can be measured fails, and the two that
carry the paradigm's weight (L1d hit rate, bus elimination) cannot be measured here at all because the
instrument does not exist and the bus does not exist. The binding constraint is codebook capacity:
8 bits per 8 weights cannot reach 0.985 cosine when the repo's own 4.5 bpw codec stops at 0.9964.
