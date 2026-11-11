# Elastic Virtual Memory Manager (VMM) and Cache Hierarchy

## 1. Virtual Address Space Reservation without Physical RAM Allocation

To support models with up to 70B parameters on systems with 16–32 GB of physical DRAM, VersorC implements an **Elastic Virtual Memory Arena**:
$$V_{\text{arena}} \subset [0, 2^{48}-1]$$

### 1.1. Deferred Memory Reservation
- System call: `mmap(ptr, capacity, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)`.
- **Silicon Effect:** The Linux kernel allocates red-black tree descriptors (`vm_area_struct`) without committing physical 4 KB DRAM pages. Zero physical memory is consumed until explicitly touched.

### 1.2. Dynamic Expansion under $W \oplus X$
As active clusters are required:
- Requests are aligned to 4096-byte boundaries.
- Pages are committed via `mprotect(base + offset, len, PROT_READ | PROT_WRITE)`.
- Strictly enforces Write XOR Execute ($W \oplus X$), preventing executable pages from being writable.

---

## 2. Transparent HugePages (2 MB) and TLB Miss Eradication

The Translation Lookaside Buffer (TLB) on modern x86-64 CPUs has limited capacity:
- L1 Data TLB (DTLB): 64–72 entries.
- L2 Unified TLB (STLB): 1,536–3,072 entries.

With standard 4 KB pages, mapping a 1 GB tensor buffer requires 262,144 page table entries, causing constant TLB misses and multi-level page table walks over the DDR5 memory bus.

### 2.1. The 512x TLB Coverage Multiplier
By issuing `libc::madvise(base, capacity, libc::MADV_HUGEPAGE)`:
- The Linux kernel coalesces 512 base 4 KB pages into single 2 MB Transparent HugePages.
- A single TLB entry now covers an entire 2 MB contiguous block.
- TLB addressable reach increases by **512x**, reducing TLB miss stalls during GEMM inner loops to near zero.
