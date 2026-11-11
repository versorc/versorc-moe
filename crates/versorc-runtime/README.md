# versorc-runtime

Quad-Attractor heterogeneous MoE runtime and sparse inference coordinator.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-runtime)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--runtime-blue.svg)](https://docs.rs/versorc-runtime)

`versorc-runtime` orchestrates the forward pass of sparse Mixture-of-Experts architectures across asymmetric hardware:
- **Quad-Attractor Dispatch:** Knapsack-balanced dynamic distribution across Dedicated Accelerators (Attractor 0), Unified Memory Accelerators (Attractor 1), Multicore CPU SIMD cores (Attractor 2), and P2P Network Mesh (Attractor 3).
- **Supported Architectures:** Out-of-the-box evaluation of 46 GB / 64 GB Qwen3-Coder-Next and DeepSeek-MoE 16B/236B.
- **L+1 Early-Draft Lookahead Prefetch:** Non-blocking prefetching of next-layer expert weights overlapping host computation with memory-mapped disk I/O.
- **Dense/Sparse KV Cache:** Compact rotating key-value cache with FP16 and INT8 storage options.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-runtime = "0.0.1"
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
