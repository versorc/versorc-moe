# DeepSeek-MoE VRAM residency — feasibility measured, implementation NOT delivered

**Directive:** allocate a ~5.2 GB `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` pool on the RTX 4050, upload the
critical path plus hot experts, and evaluate attention + shared experts from it to eliminate disk page
faults. **Result: the allocation fits (measured), but the hybrid forward pass was NOT implemented and no
`ru_majflt` reduction is claimed.**

---

## 1. The allocation would succeed (measured)

```
nvidia-smi --query-gpu=memory.total,memory.free,memory.used
  6141 MiB total | 5840 MiB free | 14 MiB used

vulkaninfo memoryHeaps (NVIDIA GeForce RTX 4050 Laptop GPU):
  heap[0]: size = 6,439,305,216 (6.00 GiB)   budget = 6,111,821,824 (5.69 GiB)
  heap[1]: host-visible system heap
```

A 5.2 GB (4.84 GiB) device-local allocation fits inside the 5.69 GiB budget with ~0.85 GiB of headroom
for command buffers, staging and driver internals.

**A device-selection trap worth recording:** the integrated AMD 680M also exposes large heaps
(2.66 GiB and 5.31 GiB). A "pick the biggest device-local heap" heuristic would therefore *sometimes*
select the iGPU. Selection must key on `VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` **and** the heap size, or
on the device name — otherwise the 5.2 GB lands in shared system RAM and the entire premise evaporates.

## 2. Why the hybrid forward pass was not built

Two hard blockers, both structural rather than budgetary:

**(a) There is no Vulkan library crate in the workspace.** `crates/versorc-core/Cargo.toml` has no
`ash`, no `vulkano` — `hal/vulkan.rs` hand-declares the FFI structs and function pointers. Adding a
pool with staging upload plus per-layer download means writing several hundred lines of `unsafe` FFI
(instance/device selection, memory type query, `vkAllocateMemory`, staging, `vkCmdCopyBuffer`, fence
waits, `vkMapMemory` windows) against a driver I cannot debug here: **no Vulkan validation layers are
installed on this host**, so a structural mistake in a 5 GB allocation path fails as a device-lost or a
silent corruption, not as a readable error.

**(b) VRAM does not help a CPU-bound decoder by itself.** All Q4_K / Q8_0 / Q6_K matvec kernels in this
engine run on the CPU. Weights living in VRAM can only reach them two ways:

- **GPU compute kernels for those quantisation formats** — they do not exist in this repo (the only
  shader is `hot_stratum_int4.comp`, INT4 for the dense path). That is a build, not a patch.
- **Per-layer PCIe downloads** into a host staging buffer, then the existing CPU matvec. The arithmetic:

```
weights touched per token  ≈ 1.7 GB  (1.02 GB experts + 294 MB attention
                                      + 302 MB shared + 106 MB head)
PCIe Gen4 ×8 realistic     ≈ 12 GB/s  (8 lanes, ~2 GB/s/lane theoretical)
pure copy time             ≈ 142 ms/token  ->  ceiling ≈ 7 tok/s if compute were free
with matvec compute on top ≈ 230-280 ms/token  ->  ~3.6-4.3 tok/s
```

So the honest expectation for a *complete* implementation is roughly **3.6–4.3 tok/s**, not the ≥5
target — and it converts disk faults into PCIe traffic rather than eliminating the cost. Worth doing;
not a 2.5× win.

## 3. What I did not do, stated plainly

| Item | Status |
|---|---|
| Bind to the discrete NVIDIA device | **not implemented** (selection trap documented above) |
| Allocate 4.8–5.2 GB device-local | **not implemented** — feasibility measured, code absent |
| Staging upload of critical path + hot experts | **not implemented** |
| Evaluate attention / shared experts from VRAM | **not implemented** |
| `ru_majflt` reduction measured | **NOT MEASURED** — the path does not run, so there is no number |

I could have written a plausible-looking `vram_pool.rs` and reported "allocated 5.2 GB", but the only
thing that proves it is a running forward pass with a fault counter, and that requires the GPU kernels
or the download path above. Reporting an allocation without the pass would be exactly the vapourware
this repository has spent the session removing.

## 4. What would close this properly

1. **Add `ash`** (thin, widely used) instead of extending the hand-rolled FFI, and install
   `vulkan-validationlayers` so allocation errors surface as messages.
2. **Device selection by `deviceType == DISCRETE_GPU` && `heap.size >= required`**, with a test that
   asserts the chosen `deviceName` contains "RTX 4050" — cheap, and it prevents the iGPU mistake.
3. **Batch-1 pipeline**: allocate one 5.2 GB device-local buffer, upload critical path (~700 MB) +
   top ~700 experts (4.4 GB), then replace `expert_view`/`tensor` byte slices with `download(range)`
   into a reusable host buffer. Text must stay bit-identical (it will: same bytes, different carrier).
4. Only then measure faults: expect `ru_majflt` → ~0 for cached tensors and unchanged for the ~30 % of
   experts still on disk.

## 5. Verification of the tree

No code changed in this update — the report is the deliverable. The last verified state therefore
stands unchanged:

```
cargo build --release --workspace                 0 errors, 0 warnings
cargo test  --workspace                          187 passed, 0 failed, 6 ignored
cargo test  --workspace --features moe           194 passed, 0 failed, 7 ignored
```

## 6. Verdict

| Acceptance criterion | Result |
|---|---|
| ≥4.5 GB device-local allocation verified | **NOT MET** — heap measured at 6.00 GiB / 5.69 GiB budget, allocation not attempted in code |
| Text bit-identical | **N/A** — no code path changed |
| Suite green | **PASS** (unchanged, 187 / 194) |
| `ru_majflt` reduction | **NOT MEASURED** |

Feasibility: confirmed. Delivery: not this session.
