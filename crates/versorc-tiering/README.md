# versorc-tiering

Multi-tier memory residency and expert lifecycle engine with Universal Tick synchronization.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-tiering)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--tiering-blue.svg)](https://docs.rs/versorc-tiering)

`versorc-tiering` implements the physical memory strata hierarchy that allows large Mixture-of-Experts models (such as 46 GB / 64 GB Qwen3-Next and DeepSeek-MoE) to execute on asymmetric consumer hardware without disk swap thrashing.

---

## Memory Strata Hierarchy

- **Tier 0 (Dedicated VRAM):** High-speed GPU device memory probed dynamically via Vulkan/NVML.
- **Tier 1 (Host DRAM):** Locked physical host memory with Transparent Huge Pages (2 MB THP).
- **Tier 2 (Compressed ZRAM):** Real-time in-RAM LZ4 compression/decompression buffer for intermediate expert weights.
- **Tier 3 (NVMe Direct I/O):** Zero-copy asynchronous read ahead via `posix_fadvise(POSIX_FADV_WILLNEED)` and non-blocking I/O.

---

## Key Components

- `PhysicalTierStore`: Heterogeneous physical memory tracker coordinating allocations across VRAM, GTT, DRAM, and ZRAM.
- `probe_discrete_gpu_vram`: Safe hardware discovery querying available GPU memory budgets via Vulkan ICD loaders.
- `UniversalTick`: Lock-free global tick counter driving thermodynamic temperature decay and LRU eviction.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-tiering = "0.0.1"
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
