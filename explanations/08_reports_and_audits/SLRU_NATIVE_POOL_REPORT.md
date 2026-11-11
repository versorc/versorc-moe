# SLRU native expert pool — wired, measured, and the gating regressed

**Directive:** abandon the Q4_K transcode, manage a pool of *native* expert views (6.31 MB each) with
the SLRU arbiter, and evaluate resident experts without disk hints.
**Result:** the arbiter now drives residency and reports a real hit rate, but gating `MADV_WILLNEED`
on logical residency **regressed** both major faults and throughput — and the measurement shows why.

---

## What was wired

`deepseek.rs` now calls `PlacementEngine::plan_and_record` **before** evaluating each MoE layer, so the
arbiter's `PrefetchPlan { hits, fetch }` is available at decision time, and records `pool_hits` /
`pool_fetches` per activation with a `pool_hit_rate()` accessor.

Two configurations were measured on the same prompts, same weights, 16 tokens, fresh instance each:

| Config | What it does |
|---|---|
| **gated** (this directive's spec) | WILLNEED only `plan.fetch`; resident experts get no hint |
| **blanket** (previous behaviour) | WILLNEED all six selected experts every layer |

## Measured

| Prompt | Config | logical hit rate | majflt/token | tok/s | ms/token |
|---|---|---|---|---|---|
| def add(a, b): | gated | **75.7 %** (2 943 / 945) | 4 729 | 0.57 | 1 756 |
| def add(a, b): | blanket | — | ~2 687 | ~1.0 | ~1 000 |
| capital of France | gated | **65.9 %** (2 350 / 1 214) | 4 935 | 0.50 | 2 002 |
| capital of France | blanket | — | ~2 610 | ~1.1 | ~900 |

Text is **bit-identical** in both configurations (`\n    return a + b`, ` a city of Paris…`) — the hint
policy cannot change arithmetic, and doesn't.

## The finding: logical residency is not physical residency

The SLRU arbiter's "resident" tier is a *policy* decision ("this expert was selected often, so I will
keep a slot for it"). On this host — 14 GiB RAM, 10.85 GB model, `RLIMIT_MEMLOCK = 8 MB` — there is no
mechanism pinning those bytes in RAM, so the kernel evicts them under pressure regardless of what the
arbiter thinks. Gating the disk hint on logical residency therefore **suppressed the very hint that was
preventing the fault**, and the numbers show it: 4 729 vs ~2 687 majflt/token, 0.57 vs ~1.0 tok/s.

This is the same root cause as the earlier RAM-pinning failure, stated the other way around: **any
"resident pool" on this hardware is a naming convention, not a physical guarantee**, because nothing
here can hold 10.85 GB in 14 GiB.

## Shipped state

The gating is reverted to the blanket hint (the measured-good path). The arbiter wiring, the
`pool_hits`/`pool_fetches` telemetry and `pool_hit_rate()` are kept — they measure the *logical*
working set, which remains useful for the placement decision even though it must not gate I/O hints.

## Verdict

| Criterion | Result |
|---|---|
| SLRU residency wired to dispatch | done, measured |
| Real cache hit rate | **75.7 % / 65.9 %** (16 tokens, cold start) |
| `ru_majflt`/token reduced vs baseline | **NO — regressed** (4 729 vs ~2 687) |
| tok/s improved | **NO — regressed** (0.57 vs ~1.0) |
| Text bit-identical | **YES** |
| Zero-transcode pool (no padding/error) | **YES** — native views, 6.31 MB/expert, ~396 experts in 2.5 GB |

The directive's central mechanism does not survive contact with the memory physics of this host. The
pool exists and the arbiter manages it; the only thing that reliably lowers faults here is hinting
*everything* the decoder is about to touch, which is the blanket path that is now restored.

No dead Q4_K encoder remains (removed in the previous commit); the tree builds clean with 0 warnings.
