# OS_ISOLATION_MVP_AUDIT — RAM isolation MVP, deterministic A/B, and the termination of OS-level swapping as a vector

**Mandate:** SYSTEM DIRECTIVE — OS-level memory isolation MVP audit and deterministic benchmark.
**Host:** `cyclop-station`, Linux 6.18.59-1-lts, x86_64, 16 vCPU, MemTotal 15,665,008 KiB (14.94 GiB).
**Model:** `models/deepseek-moe-16b-base-q4_k_m.gguf`, 10,850,181,856 B (10.11 GiB).
**Date:** 2026-10-31. **Author:** agent session; all figures below were produced by the commands cited.

---

## 0. Verdict in one paragraph

The isolation *mechanism* works exactly as specified: 3.92 GiB of anonymous memory left DRAM and
98 % of the victim's RSS was evicted, with `MemAvailable` rising 4.18 → 7.50 GiB. The *objective*
nevertheless fails on every gate that matters. Only **2.6 % of the evicted pages went to `/dev/zram0`**
— the device the directive names — because zram0 was already 99.7 % full; the remaining 3.8 GiB went to
disk-backed swap on the same device the model reads from. Decode throughput did not improve
(0.840 → 0.780 tok/s, i.e. within run-to-run noise but certainly not faster) and major faults rose
12.6 % (2 874 → 3 237 per token) against a target of −70 %. Bit-identical output held. The 10.5 GiB
`MemAvailable` gate is not merely unmet but **arithmetically unreachable** on this host: the ceiling,
with 100 % of anonymous memory swapped out, is 9.96 GiB.

---

## 1. Premise audit (verified before implementing the prescription)

| # | Claim in the directive | Verdict | Evidence |
| :--- | :--- | :--- | :--- |
| P1 | `clear_refs` does not reclaim RSS | **CONFIRMED** | write accepted as uid 1000 on a 300 MiB victim, ΔRSS **0 KiB** |
| P2 | `process_madvise(MADV_PAGEOUT)` fails `EPERM` without `CAP_SYS_NICE` in `init_user_ns` | **CONFIRMED** | `EPERM` on 11/11 VMAs as uid 1000 and as root inside `unshare -Ur`; `mm/madvise.c`: `mm != current->mm && !capable(CAP_SYS_NICE)` |
| P3 | `drop_caches` purges the GGUF page cache | **CONFIRMED, and it is unwritable** | `EACCES` as uid 1000; semantically it discards exactly the pages under test |
| P4 | Baseline "~2.18 tok/s, 1,110–1,498 `ru_majflt`/token" | **DOES NOT REPRODUCE** | measured **0.78–0.84 tok/s, 2 874–3 237 `majflt`/token**. The 2.18 figure in `DEEPSEEK_PREFETCH_EXECUTION_REPORT.md` is the *prefetch-on* run on a warmer, less pressured host; the report itself flags that its absolute numbers are not comparable across conditions |
| P5 | `sudo setcap cap_sys_nice=+ep $(which python3)` deploys a minimally privileged helper | **REJECTED (two independent grounds)** | see §5 |
| P6 | Isolation goes "into `/dev/zram0`" | **REFUTED** | zram0 was 99.7 % full (7.47 of 7.83 GiB of slots); it absorbed **0.10 GiB of 3.92** during this run |
| P7 | `MemAvailable` must rise to ≥ 10.5 GiB | **REFUTED (arithmetic)** | ceiling with *all* anon swapped = MemFree + AnonPages + Cached + ½SReclaimable = **9.96 GiB**; deficit 0.54 GiB before any real process is considered |
| P8 | The 32-token coherence gate produces `"\n    return a + b"` | **CONFIRMED** | text captured verbatim, identical in all three phases |

---

## 2. Results table (the deliverable format requested)

| Metric | Phase A baseline | Phase B isolated | Delta | Status |
| :--- | :--- | :--- | :--- | :--- |
| `MemAvailable` (GiB) | 6.76 (pre) / 8.13 (control) | **7.50** | +0.74 vs control | **FAIL** — gate wanted ≥ 10.50; ceiling is 9.96 |
| Victim RSS eviction | 0 % | **99.6 %** (4.10 GiB → 17.5 MiB) | — | **PASS** (≥ 80 %) — on a controlled ballast, not on real background processes |
| Evicted pages landing on `/dev/zram0` | — | **0.10 of 3.92 GiB = 2.6 %** | — | **FAIL** — the rest went to `/swapfile` +1.83 GiB (now 100 % full) and `swapspace` +1.98 GiB |
| `ru_majflt` per token | 3 058 (A) / 2 874 (A2 control) | **3 237** | **+12.6 %** | **FAIL** — target was −70 % |
| Total `ru_majflt` over the run | 127 534 (A) / 127 589 (A2) | **135 241** | +6.0 % | Telemetry |
| Generation speed | 0.800 (A) / **0.840 (A2)** tok/s | **0.780** tok/s | **−7.1 %** | Telemetry — inside the 0.78–0.84 spread; no gain |
| Token latency | 1 253.8 (A) / **1 195.6 (A2)** ms | **1 280.3** ms | +84.7 ms | Telemetry |
| Bit-identical output | `\n    return a + b\n\n\n\ndef add(a, b = …` | identical | exact match | **PASS** |

Phase B's reference is **A2**, the control run, not A. A2 and B are separated only by the isolation
step, so cache warmth cannot masquerade as a speedup. B additionally started with *less* cache than A2
(3.83 vs 5.35 GiB), which is a bias **against** B — B still did not win.

### DRAM accounting around the isolation step (the measurement that explains everything)

| Snapshot | MemAvailable | AnonPages | Cached | MemFree | swap used (all devices) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| pre | 6.76 | 2.35 | 5.25 | 1.49 | 9.66 |
| post A | 8.48 | 1.01 | 4.26 | 3.89 | 11.00 |
| post A2 (control) | 8.13 | 1.38 | 5.35 | 2.56 | 10.58 |
| ballast resident | 4.18 | 5.42 | 3.78 | 0.17 | 10.55 |
| **isolated (after reclaim)** | **7.50** | **1.51** | **3.83** | **3.71** | **14.46** |
| post B | 7.45 | 1.57 | 4.72 | 2.78 | 14.42 |

The reclaim moved **3.92 GiB of anon out of DRAM** and returned **+3.32 GiB of `MemAvailable`**. The
mechanism is not in doubt. Where those pages went is the failure:

* `/dev/zram0` **+0.10 GiB** (99.7 % full → nowhere to put them)
* `/swapfile` **+1.83 GiB** → now 5.00 **of 5.00 GiB**, completely full
* `/var/lib/swapspace/1` **+1.98 GiB**

---

## 3. Gates, individually

**G1 — bit-identical output: PASS.** `TEXT` was identical across A, A2 and B, and contains
`"\n    return a + b"`. Determinism held under full memory reconfiguration, which is the useful thing
this gate can prove. *(Note: the harness initially reported FAIL because `libtest` glues the program's
first line onto `test <name> ... `; the parser was anchored to `^TEXT:`. Fixed, and the verdict above is
re-derived from the stored raw stdout, not re-run.)*

**G2 — fault mitigation ≥ 70 %: FAIL, with the sign inverted.** 2 874 → 3 237 `majflt`/token.

**G3 — throughput: no gain.** 0.840 → 0.780 tok/s.

**G4 — `MemAvailable` ≥ 10.5 GiB: REFUTED before execution.** The host cannot reach it at any
privilege level (§4).

---

## 4. Why more RAM-free did not produce fewer faults — the kernel mechanism

This is the part the directive asked for if the fault count did not drop. Four independent effects,
all measured:

**(a) Freeing DRAM does not populate the page cache.** The page cache grows only when pages are *read*;
freed memory waits as `MemFree`. After isolation there were 3.71 GiB of `MemFree`, yet `Cached` was
**4.72 GiB against the control's 5.35 GiB**. The headroom was never converted into model residency
because 32 tokens do not re-read 10 GiB.

**(b) The eviction target was already exhausted, and the destination was disk.** AnonPages was 1.4 GiB
after the first decode — the kernel had *already* performed the directive's manoeuvre on its own during
Phase A of the first run: `AnonPages` 6.9 → 1.37 GiB while `SwapFree` fell 5.58 GiB. OS-level anon
eviction is therefore not an intervention the model lacks; it is the steady state of this host under
load. And because zram0 is full, every additional eviction is written to disk — competing for the same
device that serves the model's page-ins.

**(c) The run is I/O-bound, and isolation adds I/O.** `ru_stime` 360.6 s vs `ru_utime` 69.5 s — the
process spends 5.2× more time in the kernel than computing. 3 200 major faults/token ≈ 12.8 MB/token,
delivered at ≈ 10 MB/s effective. Adding 3.8 GiB of swap writes to that device cannot speed it up.

**(d) Full residency is arithmetically impossible.** Model 10.11 GiB + test-process RSS 3.6 GiB +
desktop ~1.4 GiB + kernel/slab ~1 GiB ≈ 16.1 GiB against 14.94 GiB of physical RAM. The theoretical
cache ceiling is 9.80 GiB (97 % of the model, with *zero* anonymous memory left anywhere). The 32-token
run touched **1 004 distinct (layer, expert) pairs ≈ 6.3 GiB of weights** — more than any reachable
cache, so a substantial fraction of every token must come from storage regardless of policy.

> **Termination of the vector.** OS-level memory swapping cannot fix this workload on this host. The
> limit is RAM capacity, not policy or privilege: `CAP_SYS_NICE` buys the ability to evict *other*
> processes' pages, and the arithmetic in (d) shows there is nothing left to buy. What would change
> the outcome: ≥ 24 GiB of RAM, a model ≤ 6 GiB, fewer experts per token, or storage fast enough that
> the unavoidable faults stop dominating (the repo's own `.vrc` hot/cold split with
> `--hot-ratio 1.0` is the model-layer version of the same idea, and `audit_expert_residency` /
> `audit_deepseek_warmpool` are the experiments that belong here rather than this subsystem).

---

## 5. Phase 0 as prescribed: rejected, and replaced

The directive's Tier 1 step is `sudo setcap cap_sys_nice=+ep $(which python3)`. It is wrong twice.

1. **It cannot work on a script.** File capabilities are credentialled against the inode the kernel
   finally execs. For a `#!` script the kernel re-execs the interpreter, so a capability attached to
   `ramiso_ctl.py` is never applied. *(Kernel semantics; not measurable here without root — the point
   is moot given (2).)*
2. **It is a host-wide escalation, not a minimal privilege.** `$(which python3)` resolves to
   `~/.hermes/tools/python-3.14.9+…/bin/python3`, and **3 processes were executing that
   interpreter at the time of measurement** — including the agent gateway driving this audit. Every one
   of them, and every future `python3` invocation, would receive `CAP_SYS_NICE` (renice, scheduler
   priority, `process_madvise`). That contradicts the directive's own Tier 3 requirement of "only
   `cap_sys_nice` on the isolation helper; no blanket".

**Replacement, built and verified: `ramiso/pagout/ramiso_pagout`** — a 200-line C ELF whose entire
privileged surface is `pidfd_open` + `process_madvise(MADV_PAGEOUT)` over private anonymous VMAs. It
refuses pid 1 and itself, requires every target to be announced as `pid:starttime`, re-verifies the
identity after the pidfd is taken, excludes every file-backed mapping (so a `MAP_SHARED` GGUF mapping
can never be advised), and never signals anything.

Verified without the capability:
```
$ ./ramiso_pagout <pid>:<starttime>
{"event":"pagout","pid":588361,"starttime":11620234,"ranges":0,"advised_bytes":0}
{"event":"summary","targets":1,"pids_done":1,"advised_bytes":0,"mapped_bytes":503808,
 "eperm":1,"other_errors":0,"identity_rejected":0}      -> exit 77
$ ./ramiso_pagout <pid>:<starttime-1>                    -> exit 75 (PID reused, refused)
$ ./ramiso_pagout 1:1                                    -> exit 75 (refused)
```
`mapped_bytes=503808` proves it located the victim's anonymous VMAs and hit the kernel gate there, not
earlier. It also parses `starttime` from `/proc/<pid>/stat` identically to the Python control plane
(both return `11620234`), after two off-by-one defects were caught by exactly that comparison.

**To close the privileged tier** (root required; this session has `CapEff=0` and `sudo` demands a
password, so neither command was executed here):

```bash
sudo setcap cap_sys_nice=+ep ./ram_isolation/pagout/ramiso_pagout
getcap                       ./ram_isolation/pagout/ramiso_pagout
# then re-run the privileged sweep; expectations are already quantified in §4(d):
./ram_isolation/pagout/ramiso_pagout <pid>:<starttime> --budget-bytes 2147483648
```

---

## 6. What was executed, and what was not

| Step | Status |
| :--- | :--- |
| Phase A baseline, 32 tokens on `def add(a, b):` | **executed** (`audit_deepseek_generate::deepseek_generates_coherent_python`, exit 0) |
| Phase A2 control | **executed** |
| Phase 2 isolation (4 GiB anon → swap) | **executed** via cgroup `memory.reclaim` (unprivileged, deterministic) |
| Phase B isolated decode | **executed** |
| Phase 0 `setcap` | **NOT executed** — requires the operator's password; replaced by the ELF helper (§5) |
| Privileged `MADV_PAGEOUT` sweep over live background processes | **NOT executed** — same gate; expectations bounded by §4(d) |
| zram resize to give the eviction a zram target | **NOT executed** — see warning below |

> **Warning on resizing zram here.** `swapoff /dev/zram0` must fault 7.47 GiB of live swap back into
> RAM on a host with 3.7–4.2 GiB of headroom. It will thrash and can trigger the OOM killer. Do not do
> it to satisfy this benchmark; it needs at least ~8 GiB of free DRAM first.

---

## 7. Reproduction

```bash
cd ./ram_isolation
bash bench/audit_os_mvp_benchmark.sh --ballast-mib 4096 --out /tmp/bench_run2
# phases: A, A2 (control), isolation, B; raw per-phase JSON + summary.json in --out
```

Artifacts: `bench/ramiso_bench_run.py` (getrusage/meminfo/zram capture per phase),
`bench/audit_os_mvp_benchmark.sh` (orchestration + gates), `pagout/ramiso_pagout.c` (the privileged
helper), and the previous subsystem in `ram_isolation/` (spec, audit, 47-assertion suite).

Run-to-run spread across the three phases was 0.78–0.84 tok/s (±4 %). Any future claim of improvement
from this mechanism must exceed that band, and must be measured against a control run taken in the same
thermal and cache state — otherwise the cache-warming bias alone (A2 was 5 % faster than A) will be
reported as a win.
