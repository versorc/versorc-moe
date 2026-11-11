# versorc-bridge-ffi

C-ABI bridge and FFI interface for integrating VersorC MoE with external languages and runtimes.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-bridge-ffi)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--bridge-ffi-blue.svg)](https://docs.rs/versorc-bridge-ffi)

`versorc-bridge-ffi` exposes stable C-compatible function symbols (`extern "C"`) allowing C, C++, Python, Go, and mobile runtimes to link directly against the VersorC execution engine:
- `versorc_version()`: Returns semantic version string.
- Zero-copy tensor submission and memory-mapped inference handles.
- Error code reporting adhering to standard POSIX errno conventions.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-bridge-ffi = "0.0.1"
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
