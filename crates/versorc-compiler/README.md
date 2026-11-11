# versorc-compiler

Ahead-Of-Time (AOT) Model Compiler and Container Crystallizer for VersorC MoE.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-compiler)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--compiler-blue.svg)](https://docs.rs/versorc-compiler)

`versorc-compiler` converts standard HuggingFace GGUF model files into 64-byte CPU cache-line aligned `.vrc` containers:
- **Zero-Copy Crystallization:** Aligns tensor data and metadata strictly to 64-byte boundaries, enabling single-instruction vector loads and eliminating unaligned memory penalties.
- **Hardware ILP Knapsack Budget Solver:** Computes pre-calculated partitioning of dense attention layers vs sparse MoE feed-forward blocks according to target memory envelopes.
- **Multithreaded Quantization & Conversion:** Utilizes Rayon for parallel parameter layout restructuring.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-compiler = "0.0.1"
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
