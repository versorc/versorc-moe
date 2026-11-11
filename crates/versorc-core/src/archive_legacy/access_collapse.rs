// ============================================================================
// VERSORC-RUNTIME: ACCESS COLLAPSE AND SPARSE BURST COALESCENCE
// License: Apache-2.0
// ============================================================================

//! Coalesces sparse, non-contiguous 64-byte memory requests into contiguous
//! DDR5 / PCIe hardware bursts. Absorbs inter-neuron gaps of <= theta blocks,
//! slashing memory command scheduling latency and bus turnaround overhead.

/// Descriptor for a contiguous hardware memory burst.
/// Packed into 8 bytes (8 descriptors fit per 64-byte cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBurstRange {
    /// Starting 64-byte block index in memory
    pub block_start: u32,
    /// Number of contiguous 64-byte blocks in this burst (1 to 16)
    pub block_count: u16,
    /// Bitmask of requested active blocks within this burst (bit 0 = block_start)
    pub valid_mask: u16,
}

impl Default for MemoryBurstRange {
    fn default() -> Self {
        Self {
            block_start: 0,
            block_count: 0,
            valid_mask: 0,
        }
    }
}

/// 64-byte aligned buffer holding up to 64 collapsed burst descriptors.
/// Fits completely within L1d cache (512 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct CoalescedBurstBuffer {
    pub bursts: [MemoryBurstRange; 64],
    pub burst_count: usize,
    pub total_blocks_requested: usize,
    pub total_blocks_burst: usize,
}

impl Default for CoalescedBurstBuffer {
    fn default() -> Self {
        Self {
            bursts: [MemoryBurstRange::default(); 64],
            burst_count: 0,
            total_blocks_requested: 0,
            total_blocks_burst: 0,
        }
    }
}

/// Coalesces a sorted list of 64-byte block indices into continuous hardware burst ranges.
///
/// # Arguments
/// * `sorted_indices` - Slice of monotonically increasing block indices.
/// * `theta` - Maximum gap between consecutive blocks to absorb (recommended: 1 to 3).
/// * `max_burst_len` - Maximum contiguous blocks per burst (clamped to 16 to fit `u16` bitmask).
/// * `out_bursts` - Pre-allocated output slice to avoid heap allocations.
///
/// # Returns
/// Total number of consolidated bursts written to `out_bursts`.
pub fn collapse_sparse_reads(
    sorted_indices: &[u32],
    theta: u32,
    max_burst_len: usize,
    out_bursts: &mut [MemoryBurstRange],
) -> usize {
    if sorted_indices.is_empty() {
        return 0;
    }

    let max_len = (max_burst_len.min(16) as u32).max(1);
    let mut burst_idx = 0;

    let mut current_start = sorted_indices[0];
    let mut current_end = current_start;
    let mut current_mask = 1u16;

    for &idx in &sorted_indices[1..] {
        if idx <= current_end {
            // Duplicate index, ensure bit is marked
            let bit_offset = (idx - current_start) as u16;
            if bit_offset < 16 {
                current_mask |= 1u16 << bit_offset;
            }
            continue;
        }

        let gap = idx - current_end - 1;
        let potential_len = idx - current_start + 1;

        if gap <= theta && potential_len <= max_len {
            // Absorb gap into current burst
            let bit_offset = (idx - current_start) as u16;
            current_mask |= 1u16 << bit_offset;
            current_end = idx;
        } else {
            // Commit completed burst
            if burst_idx < out_bursts.len() {
                out_bursts[burst_idx] = MemoryBurstRange {
                    block_start: current_start,
                    block_count: (current_end - current_start + 1) as u16,
                    valid_mask: current_mask,
                };
                burst_idx += 1;
            }

            // Begin new burst
            current_start = idx;
            current_end = idx;
            current_mask = 1u16;
        }
    }

    // Flush final burst
    if burst_idx < out_bursts.len() {
        out_bursts[burst_idx] = MemoryBurstRange {
            block_start: current_start,
            block_count: (current_end - current_start + 1) as u16,
            valid_mask: current_mask,
        };
        burst_idx += 1;
    }

    burst_idx
}

/// Helper that coalesces indices directly into a 64-byte aligned `CoalescedBurstBuffer`.
pub fn coalesce_sparse_reads_into_buffer(
    sorted_indices: &[u32],
    theta: u32,
) -> CoalescedBurstBuffer {
    let mut buffer = CoalescedBurstBuffer::default();
    buffer.total_blocks_requested = sorted_indices.len();
    
    let count = collapse_sparse_reads(sorted_indices, theta, 16, &mut buffer.bursts);
    buffer.burst_count = count;

    let mut total_burst_blocks = 0;
    for i in 0..count {
        total_burst_blocks += buffer.bursts[i].block_count as usize;
    }
    buffer.total_blocks_burst = total_burst_blocks;

    buffer
}

/// Issues hardware prefetch instructions for coalesced bursts.
///
/// # Safety
/// `base_ptr` must be valid for indexing `(burst.block_start + burst.block_count) * 64`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn prefetch_coalesced_bursts(
    base_ptr: *const u8,
    bursts: &[MemoryBurstRange],
    block_stride_bytes: usize,
) {
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};

    for burst in bursts {
        let burst_addr = base_ptr.add(burst.block_start as usize * block_stride_bytes);
        // Prefetch first 64-byte line of the burst
        _mm_prefetch(burst_addr as *const i8, _MM_HINT_T1);

        // If burst covers multiple 64-byte lines, prefetch remaining lines
        for b in 1..burst.block_count {
            let line_addr = burst_addr.add(b as usize * 64);
            _mm_prefetch(line_addr as *const i8, _MM_HINT_T1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_burst_range_packing() {
        assert_eq!(std::mem::size_of::<MemoryBurstRange>(), 8);
        assert_eq!(std::mem::size_of::<CoalescedBurstBuffer>() % 64, 0);
        assert_eq!(std::mem::align_of::<CoalescedBurstBuffer>(), 64);
    }

    #[test]
    fn test_collapse_sparse_reads_empty() {
        let mut bursts = [MemoryBurstRange::default(); 16];
        let count = collapse_sparse_reads(&[], 2, 16, &mut bursts);
        assert_eq!(count, 0);
    }

    #[test]
    fn test_collapse_sparse_reads_contiguous() {
        let indices = [10, 11, 12, 13];
        let mut bursts = [MemoryBurstRange::default(); 16];
        let count = collapse_sparse_reads(&indices, 0, 16, &mut bursts);

        assert_eq!(count, 1);
        assert_eq!(bursts[0].block_start, 10);
        assert_eq!(bursts[0].block_count, 4);
        assert_eq!(bursts[0].valid_mask, 0b1111);
    }

    #[test]
    fn test_collapse_sparse_reads_gap_absorption() {
        // Blocks 10, 12, 13 with gap of 1 (block 11) between 10 and 12
        let indices = [10, 12, 13];
        let mut bursts = [MemoryBurstRange::default(); 16];
        
        // With theta = 0, cannot absorb gap of 1 -> 2 bursts
        let count_t0 = collapse_sparse_reads(&indices, 0, 16, &mut bursts);
        assert_eq!(count_t0, 2);
        assert_eq!(bursts[0].block_start, 10);
        assert_eq!(bursts[0].block_count, 1);
        assert_eq!(bursts[1].block_start, 12);
        assert_eq!(bursts[1].block_count, 2);

        // With theta = 1, absorbs block 11 -> 1 burst
        let count_t1 = collapse_sparse_reads(&indices, 1, 16, &mut bursts);
        assert_eq!(count_t1, 1);
        assert_eq!(bursts[0].block_start, 10);
        assert_eq!(bursts[0].block_count, 4); // blocks 10, 11, 12, 13
        assert_eq!(bursts[0].valid_mask, 0b1101); // bit 0 (10), bit 2 (12), bit 3 (13)
    }

    #[test]
    fn test_collapse_sparse_reads_max_len_split() {
        // 20 contiguous blocks: 0..20
        let indices: Vec<u32> = (0..20).collect();
        let mut bursts = [MemoryBurstRange::default(); 16];
        let count = collapse_sparse_reads(&indices, 1, 16, &mut bursts);

        assert_eq!(count, 2);
        assert_eq!(bursts[0].block_start, 0);
        assert_eq!(bursts[0].block_count, 16);
        assert_eq!(bursts[1].block_start, 16);
        assert_eq!(bursts[1].block_count, 4);
    }

    #[test]
    fn test_coalesced_burst_buffer_efficiency() {
        let indices = [2, 4, 5, 8, 10, 11, 14]; // 7 requested blocks
        let buffer = coalesce_sparse_reads_into_buffer(&indices, 2); // theta = 2

        assert_eq!(buffer.total_blocks_requested, 7);
        // With theta = 2:
        // 2, 4, 5 -> gap between 2 and 4 is 1 (block 3) <= 2 -> [2..6] (count 4)
        // 8, 10, 11 -> gap between 5 and 8 is 2 (blocks 6, 7) <= 2 -> continues to [2..12] (count 10)
        // 14 -> gap between 11 and 14 is 2 (blocks 12, 13) <= 2 -> continues to [2..15] (count 13)
        // All 7 indices collapse into 1 single burst range of 13 blocks!
        assert_eq!(buffer.burst_count, 1);
        assert_eq!(buffer.bursts[0].block_start, 2);
        assert_eq!(buffer.bursts[0].block_count, 13);
    }
}
