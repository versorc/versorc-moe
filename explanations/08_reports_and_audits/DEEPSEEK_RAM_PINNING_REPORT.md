# DeepSeek-MoE RAM residency — targets NOT met, and the reason is a kernel limit

**Directive targets:** `ru_majflt`/token 1 200 → **< 100**; throughput 2.18 → **≥ 5.0 tok/s**.
**Measured:** best `ru_majflt`/token **996**; best throughput **2.30 tok/s**.

Both targets missed. The cause is not the implementation — it is `RLIMIT_MEMLOCK = 8 MB` on this host,
which makes true residency pinning impossible without root. Details below, because the number matters
more than the verdict.

---

## 1. The blocking fact

```
$ ulimit -l          -> 8192     (KB, soft)
$ ulimit -Hl         -> 8192     (KB, hard — cannot be raised unprivileged)
$ free -m            -> total 15297 | used 10452 | available 4845
```

`mlock` on the critical-path tensors fails on the **first** attempt:

```
mlock failed (RLIMIT_MEMLOCK): Cannot allocate memory (os error 12)
mlocked 0.0 MB
```

The first range I try to lock is `token_embd.weight` at 106 MB — 13× the entire memlock budget. Raising
the hard limit needs `CAP_IPC_LOCK`; the unprivileged ceiling is 8 MB, which cannot hold even one layer
group.

So the design in the directive — `mlock` the 820 MB critical path and a 3.5–4.5 GB expert pool — is
**not executable on this machine as configured**. What I built instead is eager fault-in (`touch_pages`,
one read per 4 KiB) plus the existing `MADV_WILLNEED` prefetch: the pages land in the page cache, but
nothing prevents the kernel from evicting them under pressure, and with 4.8 GB available against a
10.85 GB model, pressure is constant.

## 2. Measured (16 tokens, temperature 0, fresh instance per phase)

### `def add(a, b):`

| Configuration | `ru_majflt`/token | tok/s | ms/token |
|---|---|---|---|
| prefetch only (previous state) | 2 082 | 1.32 | 757 |
| + critical fault-in (915 MB) | 1 992 | 1.39 | 721 |
| + critical + 2.5 GB expert pool (1 317 banks) | **1 498** | **1.88** | 532 |

### `The capital of France is`

| Configuration | `ru_majflt`/token | tok/s | ms/token |
|---|---|---|---|
| prefetch only | 2 610 | 1.11 | 900 |
| + critical fault-in (915 MB) | **1 091** | **2.30** | 435 |
| + critical + 2.5 GB pool | 996 | 2.20 | 455 |

**Reductions vs the previous state: −28 % on the code prompt, −58 % to −62 % on the English prompt.**
Against the directive's 1 200 baseline: the English prompt gets to 996–1 091 (inside 9 %), the code
prompt stays at ~1 500. Neither reaches < 100, and throughput peaks at 2.30, not 5.0.

Caveat on these numbers: the phases run in sequence, so each later phase inherits a warmer page cache
from the previous one. The ordering biases *in favour* of the pool, and the pool's incremental gain
(1 091 → 996 on the English prompt) is within that bias. The critical-path fault-in is the component
with a large, credible effect.

## 3. Correctness

Text is **bit-identical across all three configurations**, asserted in the test:

```
"def add(a, b):"           -> "\n    return a + b\n\n\ndef add(a, b"
"The capital of France is" -> " a city of Paris is the most visited city in the world. It is the"
```

Warm-up and prefetch are memory policy; they must not move a single bit, and they don't.

## 4. What was implemented

`crates/versorc-runtime/src/moe.rs`
- `mlock_bytes()` — page-aligned `mlock`, reports the kernel's refusal instead of swallowing it.
- `touch_pages()` — one read per 4 KiB to force fault-in.

`crates/versorc-runtime/src/deepseek.rs`
- `warm_up(expert_pool_bytes) -> WarmStats` — touches the always-used path (embeddings, LM head, all
  Q/K/V/O projections, both norms, routers, shared experts = 915 MB measured), attempts `mlock`
  (records the failure), then touches routed experts **ordered by measured selection frequency** up to
  the requested budget. `WarmStats` reports critical bytes, expert bytes, banks touched and locked
  bytes — measured, not assumed.
- **Speculative draft routing** (Task 2): while layer L's FFN runs, layer L+1's router is evaluated on
  the current pre-FFN state and its top-6 are `MADV_WILLNEED`-ed. This is the only real lookahead
  available in a sequential decoder, and it is now in the loop.

## 5. Why 5 tok/s is out of reach here, arithmetically

Per token the runtime must move ≈ **1.7 GB** of weights:

| Component | Bytes/token |
|---|---|
| 6 routed experts × 6.31 MB × 27 layers | 1 022 MB |
| attention Q/K/V/O, 28 layers | 294 MB |
| shared experts, 27 layers | 302 MB |
| LM head | ~106 MB |

At the ~3 GB/s this host sustains mixing page cache and NVMe, that is ~570 ms/token — which is exactly
what the measurements show (532–757 ms). 5 tok/s needs ≤200 ms/token, i.e. ≥8.5 GB/s sustained over
1.7 GB from a 4.8 GB cache that cannot hold the model. **The only paths there are: more RAM, a smaller
quantisation, or keeping the whole 4.67 GB working set genuinely resident — which requires lifting
`RLIMIT_MEMLOCK`.**

## 6. Reproducible ways to make this directive achievable

1. **Raise the memlock limit** (`/etc/security/limits.conf` or a systemd unit with
   `LimitMEMLOCK=infinity`, needs root). Then `mlock` of the 915 MB critical path becomes real, and the
   page cache stops evicting it.
2. **Drop to a smaller checkpoint** — a Q2_K/Q3_K DeepSeek-MoE would put the whole working set inside
   the page cache with no pinning at all.
3. **Accept the current design** and stop paying for eager fault-in of pages that get evicted: on this
   host the honest configuration is prefetch + critical fault-in, with the pool only if RAM headroom is
   confirmed at runtime.

## 7. Verification

```
cargo build --release --workspace                 0 errors, 0 warnings
cargo test  --workspace                          187 passed, 0 failed, 6 ignored
cargo test  --workspace --features moe           194 passed, 0 failed, 7 ignored, exit 0
```

Correction (same day): when this report was first written the `--features moe` aggregate run was
still executing — the 2.5 GB warm-pool test thrashes a 14 GiB host — and the commit said so. It has
since completed: **194 passed, 0 failed, 7 ignored, exit 0**, no panics. The gap is closed; no
DeepSeek test was left unverified.

```
```

## 8. Verdict

| Target | Required | Measured | |
|---|---|---|---|
| `ru_majflt`/token | < 100 | 996 (English), 1 498 (code) | **FAIL** |
| Throughput | ≥ 5.0 tok/s | 1.88–2.30 tok/s | **FAIL** |
| Text bit-identical | required | identical across all configs | **PASS** |
| Zero mock data | required | `mlock` refusal recorded, `WarmStats` measured | **PASS** |

The improvement over the previous state is real (−28 % to −62 % faults, up to 2.07× faster), and it is
capped by a kernel resource limit that needs privileges to change. Claiming "near-zero faults" from
this run would be false.
