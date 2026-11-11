# Canonical 64-Byte Aligned `.vrc` Container Binary Specification

## 1. Specification Overview

The `.vrc` (VersorC) binary format is a deterministic Ahead-Of-Time (AOT) container designed for zero-copy memory-mapped (`mmap`) inference. Every table, matrix, and payload segment is strictly aligned to **64-byte boundaries** to match the cache line width of modern x86-64 and ARM processors.

---

## 2. File Header Layout (Offset `0x00`–`0x3F`, 64 Bytes)

```text
Offset  Size  Type      Field Name           Description
----------------------------------------------------------------------------------------
0x00    4     [u8; 4]   magic                ASCII "VRC0" (0x56, 0x52, 0x43, 0x30)
0x04    4     u32       version              Format version (1)
0x08    4     u32       total_layers         Total transformer layers (L)
0x0C    4     u32       d_model              Hidden dimension size (e.g., 896, 4096)
0x10    4     u32       d_ff                 Intermediate FFN dimension (e.g., 4864, 14336)
0x14    4     u32       cluster_size         Neuron cardinality per cluster (|c| = 256)
0x18    4     f32       hot_ratio            Nominal hot neuron ratio (e.g., 0.15)
0x1C    4     f32       iir_lambda           Lookahead IIR forgetting factor (e.g., 0.85)
0x20    4     u32       quant_strategy       Quantization type (0=DualRotor, 1=Clifford)
0x24    8     u64       reserved             Reserved for future expansion (zeroed)
0x2C    36    [u8; 36]  padding              Pad to exact 64-byte boundary
----------------------------------------------------------------------------------------
Total Header Size: 64 Bytes
```

---

## 3. Layer Table Descriptors

Immediately following the file header at offset `0x40`, an array of `total_layers` descriptors defines the layout of each layer:

```text
Field Name            Type   Size   Description
----------------------------------------------------------------------------------------
hot_block_offset      u64    8 B    Absolute byte offset to dense FP32 hot stratum
hot_block_len         u64    8 B    Length of hot block payload in bytes
ridge_matrix_offset   u64    8 B    Absolute byte offset to W_ridge + bias matrix
ridge_matrix_len      u64    8 B    Length of ridge payload in bytes
cluster_table_offset  u64    8 B    Absolute byte offset to cluster permutation & PUF
cluster_table_len     u64    8 B    Length of cluster table payload in bytes
cold_payload_offset   u64    8 B    Absolute byte offset to E8 + DualRotor cold weights
cold_payload_len      u64    8 B    Length of cold compressed payload in bytes
calibrated_gamma_l    f32    4 B    QuIP# analytical layer restitution factor
padding               [u8;28]28 B   Pad descriptor to exact 64-byte boundary
----------------------------------------------------------------------------------------
Total Descriptor Size per Layer: 64 Bytes
```

---

## 4. Cold Payload Sub-Segment Layout

Inside `cold_payload`, sub-buffers are arranged contiguously with 64-byte alignment:
1. **Cold Payload Header (64 bytes):** Contains exact neuron and cluster counts, scaling factors, and offsets.
2. **Gate Bitplane 0 & Bitplane 1:** Binarized sign and magnitude bits.
3. **Up Bitplane 0 & Bitplane 1:** Binarized sign and magnitude bits.
4. **Row Scales ($\alpha$):** IEEE 754 float array of row-wise scaling norms.
5. **Down $E_8$ Nibble Table:** Conway-Sloane projected 4-bit nibbles (0.5 bytes/dim).
6. **Down Scales ($s_{\text{down}}$):** Per-neuron scaling scalars for down projection.
