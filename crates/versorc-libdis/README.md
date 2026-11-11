# versorc-libdis

Standalone Universal 64-bit P2P Distributed Compute & MoE Wire Engine.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-libdis)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--libdis-blue.svg)](https://docs.rs/versorc-libdis)

`versorc-libdis` is an ultra-low latency, zero-copy wire engine and peer-to-peer distributed coordinator designed for sparse Mixture-of-Experts (MoE) dispatch, remote parameter streaming, and distributed tensor reduction.

Originally developed as the Attractor 3 (Remote Mesh) subsystem of `versorc-moe`, it is fully decoupled as an independent, commercial-grade crate with zero dependencies on other `versorc-*` crates.

---

## Key Architectural Capabilities

- **Zero-Copy VMOE Protocol Frame:** 64-byte aligned network frames with Blake3 token fingerprinting, variable payload headers, and sub-microsecond serialization.
- **Persistent Socket Pool:** Lock-free, non-blocking TCP socket pool with automatic connection reuse, sub-millisecond heartbeat polling, and organic bottleneck detection.
- **Inline SIMD Assembly Kernels:** AVX2/FMA fused reduction kernels factoring scaling factors directly out of the dot-product loop:
  $$\sum_{i} (d \cdot q_i + m) x_i = d \sum_{i} q_i x_i + m \sum_{i} x_i$$
- **Canonical Determinism:** Pre-reduction canonical sorting eliminating IEEE-754 floating-point non-associativity drift across heterogeneous network nodes.
- **Zero Heap Allocations in Hot Path:** Pipelined buffer recycling and pre-allocated circular rings.

---

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
versorc-libdis = "0.0.1"
```

---

## Quickstart

### Starting a Worker Node

```rust
use versorc_libdis::protocol::{VmoeFrame, VmoeCommand};
use std::net::TcpListener;

fn main() -> std::io::Result<()> {
    let listener = TcpListener::bind("0.0.0.0:8089")?;
    println!("versorc-libdis worker listening on port 8089");

    for stream in listener.incoming() {
        let mut stream = stream?;
        // Process zero-copy VMOE frames
    }
    Ok(())
}
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
