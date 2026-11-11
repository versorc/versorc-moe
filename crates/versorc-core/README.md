# versorc-core

Core micro-kernels, zero-copy memory-mapped file readers, and SIMD hardware abstraction layer for VersorC MoE.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-core)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--core-blue.svg)](https://docs.rs/versorc-core)

`versorc-core` provides the foundational microarchitectural primitives of `versorc-moe`:
- **Dual INT4 Micro-Kernels:** Seamless support for Format A (`.vrc` 1-cycle sign-extended LUT) and Format B (Standard GGML `Q4_K_M` BlockQ4K).
- **Asym64 Dot Product:** Handcrafted AVX2/FMA vector kernel evaluating packed 4-bit nibbles directly in 256-bit registers with zero intermediate F32 decompression buffers.
- **Elastic Virtual Memory Management (VMM):** 64-byte aligned, huge-page aware memory allocators (`VirtualMemoryProvider`) adhering to strict W^X security rules.
- **Zero-Copy GGUF & VRC Deserializer:** Memory-mapped parser reading tensor metadata and shapes directly from file bytes without heap copies.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-core = "0.0.1"
```

---

## Features

- `default = ["avx2"]`: Enables AVX2/FMA hardware-accelerated SIMD kernels.
- `moe`: Enables Mixture-of-Experts routing extensions and cluster allocation pools.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
