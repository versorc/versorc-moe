# versorc-arx-hash

Deterministic Add-Rotate-XOR (ARX) hash function and Kanerva register indexing for parameter routing.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-arx-hash)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--arx-hash-blue.svg)](https://docs.rs/versorc-arx-hash)

`versorc-arx-hash` implements an ultra-fast, zero-entropy deterministic hashing engine based on ARX-NCO operations:
- **Zero Silicon Entropy:** Purely deterministic bit permutation and rotation without hardware RNG dependencies.
- **Kanerva Register Mapping:** Enables constant-time projection of high-dimensional embedding spaces into sparse sparse-neuron and expert buckets.
- **Cache-Line Friendly:** Optimized for 64-byte aligned lookups with minimal cache miss penalty.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-arx-hash = "0.0.1"
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
