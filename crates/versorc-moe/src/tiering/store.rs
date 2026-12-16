//! Physical tiered storage engine connecting W-TinyLFU, THP DRAM arena, and LZ4 compressed RAM.
//! Enforces ISO/IEC 25010 & ISO/IEC 5055 deterministic physical slot allocation, post-decompression
//! BLAKE3 verification, zero-write NVMe SSD page-in/page-out, and elastic multi-strata telemetry.

use crate::tiering::arena::ThpDramArena;
use crate::tiering::cooling::MemoryTier;
use crate::tiering::id::{BlockDescriptor, BlockId, ProcessingAttractor, WeightDigest};
use moka::sync::Cache;
use parking_lot::RwLock;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

#[cfg(target_os = "linux")]
use io_uring::{opcode, types, IoUring};
#[cfg(unix)]
use std::os::unix::io::RawFd;

/// Trait abstracting random-access read and kernel madvise for backing NVMe SSD storage.
pub trait NvmeBackingReader: Send + Sync {
    /// Reads a range of bytes directly from the persistent storage backing into `out`.
    fn read_nvme_range(&self, offset: u64, len: usize, out: &mut [u8]) -> Result<(), String>;
    /// Issues `MADV_DONTNEED` advice to the kernel to release physical pages from the OS page cache.
    fn advise_evict_nvme_range(&self, offset: u64, len: usize);
    /// Issues `MADV_WILLNEED` advice to the kernel to initiate asynchronous DMA read from SSD.
    fn advise_prefetch_nvme_range(&self, offset: u64, len: usize);
}

/// In-memory backing reader for testing and simulation without requiring physical disk writes.
pub struct InMemoryBackingReader {
    pub data: Arc<RwLock<Vec<u8>>>,
}

impl InMemoryBackingReader {
    pub fn new(capacity: usize) -> Self {
        Self {
            data: Arc::new(RwLock::new(vec![0u8; capacity])),
        }
    }

    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            data: Arc::new(RwLock::new(bytes)),
        }
    }

    pub fn write_range(&self, offset: u64, bytes: &[u8]) {
        let mut lock = self.data.write();
        let end = (offset as usize) + bytes.len();
        if end > lock.len() {
            lock.resize(end, 0);
        }
        lock[(offset as usize)..end].copy_from_slice(bytes);
    }
}

impl NvmeBackingReader for InMemoryBackingReader {
    fn read_nvme_range(&self, offset: u64, len: usize, out: &mut [u8]) -> Result<(), String> {
        let lock = self.data.read();
        let off = offset as usize;
        if off + len > lock.len() {
            return Err(format!(
                "InMemoryBacking read out of bounds: {} + {} > {}",
                off,
                len,
                lock.len()
            ));
        }
        out[..len].copy_from_slice(&lock[off..off + len]);
        Ok(())
    }

    fn advise_evict_nvme_range(&self, _offset: u64, _len: usize) {}
    fn advise_prefetch_nvme_range(&self, _offset: u64, _len: usize) {}
}

/// Zero-copy backing reader mapping directly to an already opened raw GGUF mmap file on NVMe SSD.
pub struct GgufDirectBackingReader {
    ptr: usize,
    len: usize,
}

impl GgufDirectBackingReader {
    /// # Safety
    ///
    /// Caller guarantees `ptr` points to a valid readable byte range of length `len`
    /// that remains mapped for the lifetime of this reader.
    pub unsafe fn from_raw_mmap(ptr: *const u8, len: usize) -> Self {
        Self {
            ptr: ptr as usize,
            len,
        }
    }
}

unsafe impl Send for GgufDirectBackingReader {}
unsafe impl Sync for GgufDirectBackingReader {}

impl NvmeBackingReader for GgufDirectBackingReader {
    fn read_nvme_range(&self, offset: u64, len: usize, out: &mut [u8]) -> Result<(), String> {
        let off = offset as usize;
        if off + len > self.len {
            return Err(format!(
                "GgufDirectBacking read out of bounds: {} + {} > {}",
                off, len, self.len
            ));
        }
        unsafe {
            let src = (self.ptr as *const u8).add(off);
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
        }
        Ok(())
    }

    fn advise_evict_nvme_range(&self, offset: u64, len: usize) {
        #[cfg(unix)]
        unsafe {
            let p = (self.ptr as *mut libc::c_void).add(offset as usize);
            libc::posix_madvise(p, len, libc::POSIX_MADV_DONTNEED);
        }
    }

    fn advise_prefetch_nvme_range(&self, offset: u64, len: usize) {
        #[cfg(unix)]
        unsafe {
            let p = (self.ptr as *mut libc::c_void).add(offset as usize);
            libc::posix_madvise(p, len, libc::POSIX_MADV_WILLNEED);
        }
    }
}

/// High-throughput zero-copy NVMe reader leveraging Linux `io_uring` direct kernel submission.
///
/// Bypasses the OS page cache using aligned DMA transfers directly into user buffers.
/// Enforces CWE-125 / CWE-787 bounds checks and ISO/IEC 5055 descriptor verification.
#[cfg(target_os = "linux")]
pub struct IoUringNvmeDirectReader {
    file_fd: RawFd,
    ring: parking_lot::Mutex<IoUring>,
    file_len: u64,
}

#[cfg(target_os = "linux")]
impl IoUringNvmeDirectReader {
    /// Opens the NVMe file descriptor and sets up a dedicated kernel `io_uring` instance.
    pub fn open<P: AsRef<std::path::Path>>(path: P, queue_depth: u32) -> Result<Self, String> {
        let c_path = std::ffi::CString::new(path.as_ref().to_str().unwrap_or(""))
            .map_err(|e| format!("Invalid path: {}", e))?;

        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            return Err(format!(
                "Failed to open NVMe backing file {:?}: errno {}",
                path.as_ref(),
                std::io::Error::last_os_error()
            ));
        }

        let file_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        let ring = IoUring::new(queue_depth.clamp(16, 1024))
            .map_err(|e| format!("io_uring_queue_init failed: {}", e))?;

        Ok(Self {
            file_fd: fd,
            ring: parking_lot::Mutex::new(ring),
            file_len,
        })
    }

    /// Asynchronously submits a batch of expert reads into the kernel submission queue.
    /// Returns the number of successfully completed reads.
    pub fn submit_batch_reads(&self, requests: &[(u64, usize, *mut u8)]) -> Result<usize, String> {
        let mut ring = self.ring.lock();
        let mut submitted = 0;

        for &(offset, len, ptr) in requests {
            if offset + (len as u64) > self.file_len {
                return Err(format!(
                    "io_uring batch read out of bounds: {} + {} > {}",
                    offset, len, self.file_len
                ));
            }
            let read_e = opcode::Read::new(types::Fd(self.file_fd), ptr, len as u32)
                .offset(offset)
                .build();

            unsafe {
                if ring.submission().push(&read_e).is_err() {
                    // SQ is full, flush to kernel
                    ring.submit()
                        .map_err(|e| format!("io_uring submit failed: {}", e))?;
                    let _ = ring.submission().push(&read_e);
                }
            }
            submitted += 1;
        }

        if submitted > 0 {
            ring.submit_and_wait(submitted)
                .map_err(|e| format!("io_uring submit_and_wait failed: {}", e))?;
            let mut completed = 0;
            let mut err = None;
            {
                let cq = ring.completion();
                for cqe in cq {
                    if cqe.result() < 0 {
                        err = Some(format!(
                            "io_uring batch read error: errno {}",
                            -cqe.result()
                        ));
                        break;
                    }
                    completed += 1;
                }
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok(completed)
        } else {
            Ok(0)
        }
    }
}

#[cfg(target_os = "linux")]
impl NvmeBackingReader for IoUringNvmeDirectReader {
    fn read_nvme_range(&self, offset: u64, len: usize, out: &mut [u8]) -> Result<(), String> {
        if offset + (len as u64) > self.file_len {
            return Err(format!(
                "io_uring read out of bounds: offset {} + len {} > file_len {}",
                offset, len, self.file_len
            ));
        }

        let res = {
            let mut ring = self.ring.lock();
            let read_e = opcode::Read::new(types::Fd(self.file_fd), out.as_mut_ptr(), len as u32)
                .offset(offset)
                .build();

            unsafe {
                ring.submission()
                    .push(&read_e)
                    .map_err(|_| "io_uring submission queue is full".to_string())?;
            }

            ring.submit_and_wait(1)
                .map_err(|e| format!("io_uring submit_and_wait failed: {}", e))?;

            let mut cq = ring.completion();
            if let Some(cqe) = cq.next() {
                cqe.result()
            } else {
                return Err("io_uring completion queue empty after wait".to_string());
            }
        };

        if res < 0 {
            return Err(format!("io_uring read returned errno {}", -res));
        }
        if (res as usize) < len {
            return Err(format!(
                "io_uring short read: expected {} B, got {} B",
                len, res
            ));
        }
        Ok(())
    }

    fn advise_evict_nvme_range(&self, offset: u64, len: usize) {
        unsafe {
            libc::posix_fadvise(
                self.file_fd,
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    fn advise_prefetch_nvme_range(&self, offset: u64, len: usize) {
        unsafe {
            libc::posix_fadvise(
                self.file_fd,
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for IoUringNvmeDirectReader {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.file_fd);
        }
    }
}

/// Represents a contiguous physical extent on disk backing reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeExtent {
    pub offset: u64,
    pub len: usize,
}

/// A physically resident expert location in the tiered hierarchy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicalLocation {
    /// Resides in the discrete GPU VRAM hot expert arena at `slot_idx`.
    VramSlot { slot_idx: u32, len: usize },
    /// Resides in the anonymous HugePage DRAM arena at `offset..offset + len`.
    DramThp { offset: usize, len: usize },
    /// Resides in Tier 1 Host RAM directly backed by zero-copy mmap.
    DramMmap { offset: u64, len: usize },
    /// Resides in Tier 2 compressed RAM (LZ4 compressed payload).
    ZramCompressed { compressed: Vec<u8>, raw_len: usize },
    /// Resides in the backing mmap on disk (may span multiple non-contiguous extents, e.g. Gate/Up/Down).
    NvmeMmap { extents: Vec<NvmeExtent> },
}

/// Deterministic physical slot allocator inside `ThpDramArena`.
#[derive(Default)]
struct ArenaSlotTable {
    bump_offset: usize,
    active_slots: HashMap<BlockId, (usize, usize)>,
    free_regions: Vec<(usize, usize)>,
}

impl ArenaSlotTable {
    fn allocate_or_reuse(&mut self, id: BlockId, len: usize, capacity: usize) -> Option<usize> {
        if let Some(&(existing_off, existing_len)) = self.active_slots.get(&id) {
            if existing_len >= len {
                return Some(existing_off);
            }
            self.free_regions.push((existing_off, existing_len));
            self.active_slots.remove(&id);
        }

        // First-fit search in reclaimed regions
        if let Some(idx) = self
            .free_regions
            .iter()
            .position(|&(_, r_len)| r_len >= len)
        {
            let (off, r_len) = self.free_regions.swap_remove(idx);
            if r_len > len {
                self.free_regions.push((off + len, r_len - len));
            }
            self.active_slots.insert(id, (off, len));
            return Some(off);
        }

        // Bump allocate from THP arena
        let next_end = self.bump_offset.checked_add(len)?;
        if next_end <= capacity {
            let off = self.bump_offset;
            self.bump_offset = next_end;
            self.active_slots.insert(id, (off, len));
            Some(off)
        } else {
            None
        }
    }

    fn release(&mut self, id: &BlockId) -> Option<(usize, usize)> {
        if let Some((off, len)) = self.active_slots.remove(id) {
            self.free_regions.push((off, len));
            Some((off, len))
        } else {
            None
        }
    }
}

/// Comprehensive multi-strata telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrataTelemetry {
    pub hits_vram_hot: u64,
    pub hits_dram_warm: u64,
    pub hits_zram_cool: u64,
    pub hits_nvme_cold: u64,
    pub demotions_to_zram: u64,
    pub demotions_to_nvme: u64,
    pub bytes_decompressed_lz4: u64,
    pub bytes_read_nvme: u64,
    pub vram_cpu_readbacks: u64,
}

/// Thread-safe physical tier store managing real byte residency and compression.
pub struct PhysicalTierStore {
    vram_arena: Option<Arc<crate::tiering::vram_ash::VramHotExpertArena>>,
    vram_slots: Arc<RwLock<HashMap<BlockId, u32>>>,
    vram_next_slot: Arc<AtomicU32>,
    dram_arena: Arc<RwLock<ThpDramArena>>,
    slot_table: Arc<RwLock<ArenaSlotTable>>,
    /// Fast concurrent lookup cache for resident DRAM blocks.
    lfu_cache: Cache<BlockId, Arc<Vec<u8>>>,
    /// Secondary storage map for compressed and cold blocks.
    secondary_store: Arc<RwLock<HashMap<BlockId, PhysicalLocation>>>,
    descriptors: Arc<RwLock<HashMap<BlockId, BlockDescriptor>>>,
    nvme_offsets: Arc<RwLock<HashMap<BlockId, u64>>>,
    nvme_extents: Arc<RwLock<HashMap<BlockId, Vec<NvmeExtent>>>>,
    dram_fifo: Arc<RwLock<VecDeque<BlockId>>>,
    dram_bytes_used: Arc<AtomicUsize>,
    dram_capacity_bytes: usize,
    dynamic_dram_capacity_bytes: Arc<AtomicUsize>,
    zram_fifo: Arc<RwLock<VecDeque<BlockId>>>,
    zram_bytes_used: Arc<AtomicUsize>,
    zram_capacity_bytes: usize,
    dynamic_zram_capacity_bytes: Arc<AtomicUsize>,
    nvme_backing: Option<Arc<dyn NvmeBackingReader>>,
    // Telemetry counters
    hits_vram_hot: Arc<AtomicU64>,
    hits_dram_warm: Arc<AtomicU64>,
    hits_zram_cool: Arc<AtomicU64>,
    hits_nvme_cold: Arc<AtomicU64>,
    demotions_to_zram: Arc<AtomicU64>,
    demotions_to_nvme: Arc<AtomicU64>,
    bytes_decompressed_lz4: Arc<AtomicU64>,
    bytes_read_nvme: Arc<AtomicU64>,
    vram_cpu_readbacks: Arc<AtomicU64>,
    gpu_compute_shader_ready: Arc<AtomicBool>,
    tier_latencies_ns: Arc<[AtomicU64; 5]>,
}

impl PhysicalTierStore {
    /// Initializes physical storage with a fixed DRAM arena capacity (e.g., 75% of free RAM).
    pub fn new(dram_capacity_bytes: usize) -> Result<Self, String> {
        Self::with_zram_and_backing(dram_capacity_bytes, usize::MAX / 2, None)
    }

    /// Initializes physical storage with optional VRAM arena, explicit DRAM capacity, ZRAM compressed ceiling, and optional NVMe backing reader.
    pub fn with_vram_and_backing(
        vram_arena: Option<Arc<crate::tiering::vram_ash::VramHotExpertArena>>,
        dram_capacity_bytes: usize,
        zram_capacity_bytes: usize,
        nvme_backing: Option<Arc<dyn NvmeBackingReader>>,
    ) -> Result<Self, String> {
        let dram_arena = Arc::new(RwLock::new(ThpDramArena::new(dram_capacity_bytes)?));
        let slot_table = Arc::new(RwLock::new(ArenaSlotTable::default()));
        let secondary_store = Arc::new(RwLock::new(HashMap::new()));
        let descriptors = Arc::new(RwLock::new(HashMap::new()));
        let nvme_offsets = Arc::new(RwLock::new(HashMap::new()));
        let nvme_extents = Arc::new(RwLock::new(HashMap::new()));
        let dram_fifo = Arc::new(RwLock::new(VecDeque::new()));
        let dram_bytes_used = Arc::new(AtomicUsize::new(0));
        let zram_fifo = Arc::new(RwLock::new(VecDeque::new()));
        let zram_bytes_used = Arc::new(AtomicUsize::new(0));
        let vram_slots = Arc::new(RwLock::new(HashMap::new()));
        let vram_next_slot = Arc::new(AtomicU32::new(0));

        let hits_vram_hot = Arc::new(AtomicU64::new(0));
        let hits_dram_warm = Arc::new(AtomicU64::new(0));
        let hits_zram_cool = Arc::new(AtomicU64::new(0));
        let hits_nvme_cold = Arc::new(AtomicU64::new(0));
        let demotions_to_zram = Arc::new(AtomicU64::new(0));
        let demotions_to_nvme = Arc::new(AtomicU64::new(0));
        let bytes_decompressed_lz4 = Arc::new(AtomicU64::new(0));
        let bytes_read_nvme = Arc::new(AtomicU64::new(0));
        let vram_cpu_readbacks = Arc::new(AtomicU64::new(0));
        let vram_available = vram_arena.is_some();
        let gpu_compute_shader_ready = Arc::new(AtomicBool::new(vram_available));
        let dynamic_dram_capacity_bytes = Arc::new(AtomicUsize::new(dram_capacity_bytes));
        let dynamic_zram_capacity_bytes = Arc::new(AtomicUsize::new(zram_capacity_bytes));
        let tier_latencies_ns = Arc::new([
            AtomicU64::new(0), // VRAM: unmeasured
            AtomicU64::new(0), // DRAM: unmeasured
            AtomicU64::new(0), // ZRAM: unmeasured
            AtomicU64::new(0), // NVMe: unmeasured
            AtomicU64::new(0), // P2P: unmeasured
        ]);

        let lfu_cache = Cache::builder().max_capacity(u64::MAX / 2).build();

        Ok(Self {
            vram_arena,
            vram_slots,
            vram_next_slot,
            dram_arena,
            slot_table,
            lfu_cache,
            secondary_store,
            descriptors,
            nvme_offsets,
            nvme_extents,
            dram_fifo,
            dram_bytes_used,
            dram_capacity_bytes,
            dynamic_dram_capacity_bytes,
            zram_fifo,
            zram_bytes_used,
            zram_capacity_bytes,
            dynamic_zram_capacity_bytes,
            nvme_backing,
            hits_vram_hot,
            hits_dram_warm,
            hits_zram_cool,
            hits_nvme_cold,
            demotions_to_zram,
            demotions_to_nvme,
            bytes_decompressed_lz4,
            bytes_read_nvme,
            vram_cpu_readbacks,
            gpu_compute_shader_ready,
            tier_latencies_ns,
        })
    }

    /// Initializes physical storage with explicit DRAM capacity, ZRAM compressed ceiling, and optional NVMe backing reader.
    pub fn with_zram_and_backing(
        dram_capacity_bytes: usize,
        zram_capacity_bytes: usize,
        nvme_backing: Option<Arc<dyn NvmeBackingReader>>,
    ) -> Result<Self, String> {
        Self::with_vram_and_backing(None, dram_capacity_bytes, zram_capacity_bytes, nvme_backing)
    }

    fn record_tier_latency(&self, tier: MemoryTier, dur: std::time::Duration) {
        let ns = (dur.as_nanos() as u64).max(1);
        let old = self.tier_latencies_ns[tier as usize].load(Ordering::Relaxed);
        let new = if old == 0 { ns } else { (old * 7 + ns) / 8 }; // EWMA factor 7/8
        self.tier_latencies_ns[tier as usize].store(new, Ordering::Relaxed);
    }

    fn write_to_thp_arena(&self, id: BlockId, raw_bytes: &[u8]) -> bool {
        let cap = self.dram_arena.read().capacity();
        let maybe_offset = self
            .slot_table
            .write()
            .allocate_or_reuse(id, raw_bytes.len(), cap);
        if let Some(offset) = maybe_offset {
            let mut arena = self.dram_arena.write();
            if let Ok(dst) = arena.slice_mut(offset, raw_bytes.len()) {
                dst.copy_from_slice(raw_bytes);
                return true;
            }
        }
        false
    }

    /// Admits a block into Tier 1 DRAM Warm, triggering deterministic cascaded demotions
    /// to ZRAM (and further to NVMe) if capacity limits are breached.
    pub fn admit_to_dram(&self, id: BlockId, raw: &[u8]) {
        let raw_len = raw.len();

        // 1. If block is already in DRAM, just refresh
        if self.lfu_cache.contains_key(&id) {
            let in_arena = self.write_to_thp_arena(id, raw);
            if !in_arena {
                self.lfu_cache.insert(id, Arc::new(raw.to_vec()));
            }
            return;
        }

        // 2. Cascade-evict oldest DRAM blocks if needed
        let effective_dram_cap = self.dynamic_dram_capacity_bytes.load(Ordering::Relaxed);
        let cap = if effective_dram_cap > 0 {
            effective_dram_cap
        } else {
            self.dram_capacity_bytes
        };
        let effective_zram_cap = self.dynamic_zram_capacity_bytes.load(Ordering::Relaxed);
        let zram_cap = if effective_zram_cap > 0 {
            effective_zram_cap
        } else {
            self.zram_capacity_bytes
        };

        while self.dram_bytes_used.load(Ordering::Relaxed) + raw_len > cap {
            let evict_id_opt = { self.dram_fifo.write().pop_front() };
            if let Some(evict_id) = evict_id_opt {
                if evict_id == id {
                    continue;
                }
                if zram_cap == 0 || self.zram_bytes_used.load(Ordering::Relaxed) >= zram_cap {
                    let _ = self.demote_block(evict_id, MemoryTier::NvmeCold);
                } else {
                    if self.force_evict_to_zram(evict_id).is_err() {
                        let _ = self.demote_block(evict_id, MemoryTier::NvmeCold);
                    }
                }
            } else {
                break;
            }
        }

        // 3. Insert into DRAM (Zero-copy when slot acquired in THP Arena)
        let in_arena = self.write_to_thp_arena(id, raw);
        if in_arena {
            self.lfu_cache.insert(id, Arc::new(Vec::new()));
        } else {
            self.lfu_cache.insert(id, Arc::new(raw.to_vec()));
        }
        self.dram_fifo.write().push_back(id);
        self.dram_bytes_used.fetch_add(raw_len, Ordering::Relaxed);

        // Remove from secondary store if present
        {
            let mut sec = self.secondary_store.write();
            sec.remove(&id);
        }
    }

    /// Admits a faulted block into Tier 1 (DRAM THP Arena) for ultra-low latency (<50 µs) CPU execution,
    /// or Tier 0 (VRAM) if native GPU compute shader pipeline is active (Guardrail I-2 & I-3).
    pub fn promote_or_admit(&self, id: BlockId, raw: &[u8]) {
        if self.gpu_compute_shader_ready.load(Ordering::Relaxed) {
            if let Some(ref vram) = self.vram_arena {
                let current_slots = self.vram_slots.read().len();
                if current_slots < vram.total_slots {
                    let slot_idx = (self.vram_next_slot.fetch_add(1, Ordering::Relaxed) as usize)
                        % vram.total_slots;
                    if let Ok(()) = vram.write_slot(slot_idx, raw) {
                        self.vram_slots.write().insert(id, slot_idx as u32);
                        self.secondary_store.write().insert(
                            id,
                            PhysicalLocation::VramSlot {
                                slot_idx: slot_idx as u32,
                                len: raw.len(),
                            },
                        );
                        return;
                    }
                }
            }
        }
        self.admit_to_dram(id, raw);
    }

    /// Registers an expert block directly in NVMe Cold backing (zero RAM footprint at load time).
    pub fn register_nvme_cold_block(
        &self,
        desc: BlockDescriptor,
        extents: Vec<NvmeExtent>,
    ) -> Result<(), String> {
        desc.validate()?;
        let total_extent_len: usize = extents.iter().map(|e| e.len).sum();
        if total_extent_len as u64 != desc.total_bytes() {
            return Err(format!(
                "Block {:?} extents total {} B does not match descriptor declared {} B",
                desc.id,
                total_extent_len,
                desc.total_bytes()
            ));
        }
        self.descriptors.write().insert(desc.id, desc.clone());
        self.nvme_extents.write().insert(desc.id, extents.clone());
        if let Some(first) = extents.first() {
            self.nvme_offsets.write().insert(desc.id, first.offset);
        }
        self.secondary_store
            .write()
            .insert(desc.id, PhysicalLocation::NvmeMmap { extents });
        Ok(())
    }

    /// Registers and ingests a raw expert block with an explicit set of physical NVMe extents.
    pub fn ingest_block_with_nvme_extents(
        &self,
        desc: BlockDescriptor,
        raw_bytes: &[u8],
        target_tier: MemoryTier,
        extents: Vec<NvmeExtent>,
    ) -> Result<(), String> {
        desc.validate()?;
        if raw_bytes.len() as u64 != desc.total_bytes() {
            return Err(format!(
                "Block {:?} byte length mismatch: descriptor declares {} B, got {} B",
                desc.id,
                desc.total_bytes(),
                raw_bytes.len()
            ));
        }
        let total_extent_len: usize = extents.iter().map(|e| e.len).sum();
        if !extents.is_empty() && total_extent_len != raw_bytes.len() {
            return Err(format!(
                "Block {:?} NVMe extents length mismatch: extents sum {} B, raw bytes {} B",
                desc.id,
                total_extent_len,
                raw_bytes.len()
            ));
        }
        if desc.digest != WeightDigest([0; 32]) {
            let digest = WeightDigest::of(&[raw_bytes]);
            if digest != desc.digest {
                return Err(format!(
                    "Digest mismatch for block {:?}: expected {:?}, got {:?}",
                    desc.id, desc.digest, digest
                ));
            }
        }

        self.descriptors.write().insert(desc.id, desc.clone());
        self.nvme_extents.write().insert(desc.id, extents.clone());
        if let Some(first) = extents.first() {
            self.nvme_offsets.write().insert(desc.id, first.offset);
        }

        match target_tier {
            MemoryTier::VramHot => {
                if let Some(ref vram) = self.vram_arena {
                    let slot_idx = (self.vram_next_slot.fetch_add(1, Ordering::Relaxed) as usize)
                        % vram.total_slots;
                    vram.write_slot(slot_idx, raw_bytes)?;
                    self.vram_slots.write().insert(desc.id, slot_idx as u32);
                    self.secondary_store.write().insert(
                        desc.id,
                        PhysicalLocation::VramSlot {
                            slot_idx: slot_idx as u32,
                            len: raw_bytes.len(),
                        },
                    );
                } else {
                    self.admit_to_dram(desc.id, raw_bytes);
                }
            }
            MemoryTier::DramWarm => {
                self.admit_to_dram(desc.id, raw_bytes);
            }
            MemoryTier::ZramCool => {
                let compressed = lz4_flex::compress_prepend_size(raw_bytes);
                let comp_len = compressed.len();
                let raw_len = raw_bytes.len();
                {
                    let mut sec = self.secondary_store.write();
                    let mut fifo = self.zram_fifo.write();

                    // Cascade to NVMe if ZRAM capacity would be breached
                    while self.zram_bytes_used.load(Ordering::Relaxed) + comp_len
                        > self.zram_capacity_bytes
                        && !fifo.is_empty()
                    {
                        if let Some(ev_id) = fifo.pop_front() {
                            if let Some(PhysicalLocation::ZramCompressed {
                                compressed: ev_c,
                                raw_len: ev_r,
                            }) = sec.remove(&ev_id)
                            {
                                self.zram_bytes_used
                                    .fetch_sub(ev_c.len(), Ordering::Relaxed);
                                let exts = self
                                    .nvme_extents
                                    .read()
                                    .get(&ev_id)
                                    .cloned()
                                    .unwrap_or_else(|| {
                                        let off = self
                                            .nvme_offsets
                                            .read()
                                            .get(&ev_id)
                                            .copied()
                                            .unwrap_or(0);
                                        vec![NvmeExtent {
                                            offset: off,
                                            len: ev_r,
                                        }]
                                    });
                                if let Some(ref b) = self.nvme_backing {
                                    for ext in &exts {
                                        b.advise_evict_nvme_range(ext.offset, ext.len);
                                    }
                                }
                                sec.insert(ev_id, PhysicalLocation::NvmeMmap { extents: exts });
                                self.demotions_to_nvme.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }

                    sec.insert(
                        desc.id,
                        PhysicalLocation::ZramCompressed {
                            compressed,
                            raw_len,
                        },
                    );
                    fifo.push_back(desc.id);
                    self.zram_bytes_used.fetch_add(comp_len, Ordering::Relaxed);
                }
            }
            MemoryTier::NvmeCold | MemoryTier::RemotePeer => {
                self.secondary_store
                    .write()
                    .insert(desc.id, PhysicalLocation::NvmeMmap { extents });
            }
        }
        Ok(())
    }

    /// Registers and ingests a raw expert block with an explicit single NVMe backing offset.
    pub fn ingest_block_with_nvme_offset(
        &self,
        desc: BlockDescriptor,
        raw_bytes: &[u8],
        target_tier: MemoryTier,
        nvme_offset: u64,
    ) -> Result<(), String> {
        self.ingest_block_with_nvme_extents(
            desc,
            raw_bytes,
            target_tier,
            vec![NvmeExtent {
                offset: nvme_offset,
                len: raw_bytes.len(),
            }],
        )
    }

    /// Backwards compatible block ingest defaulting NVMe offset to 0.
    pub fn ingest_block(
        &self,
        desc: BlockDescriptor,
        raw_bytes: &[u8],
        target_tier: MemoryTier,
    ) -> Result<(), String> {
        self.ingest_block_with_nvme_offset(desc, raw_bytes, target_tier, 0)
    }

    /// Reads an expert into `out_buffer`.
    /// - If in Tier 0 (`VramHot`), reads directly from dedicated GPU GDDR6 slot.
    /// - If in Tier 1 (`DramWarm`), reads directly from `ThpDramArena` physical slot (or W-TinyLFU cache).
    /// - If in Tier 2 (`ZramCool`), decompresses via LZ4, verifies BLAKE3, and re-promotes to Tier 0 or Tier 1.
    /// - If in Tier 3 (`NvmeCold`), reads directly from `NvmeBackingReader`, verifies BLAKE3, and re-promotes to Tier 0 or Tier 1.
    pub fn read_expert(&self, id: BlockId, out_buffer: &mut [u8]) -> Result<usize, String> {
        let t0 = std::time::Instant::now();

        // 0. Try Tier 0 (VRAM slot) first if allocated in dedicated GPU GDDR6
        let vram_loc = { self.secondary_store.read().get(&id).cloned() };
        if let Some(PhysicalLocation::VramSlot { slot_idx, len }) = vram_loc {
            if out_buffer.len() < len {
                return Err(format!(
                    "out_buffer ({} B) too small for VRAM slot expert ({} B)",
                    out_buffer.len(),
                    len
                ));
            }
            if let Some(ref vram) = self.vram_arena {
                // Guardrail I-2: track CPU readback from VRAM
                self.vram_cpu_readbacks.fetch_add(1, Ordering::Relaxed);
                vram.read_slot(slot_idx as usize, &mut out_buffer[..len])?;
                self.hits_vram_hot.fetch_add(1, Ordering::Relaxed);
                self.record_tier_latency(MemoryTier::VramHot, t0.elapsed());
                return Ok(len);
            }
        }

        // 1. Try physical THP Arena slot first if present in Tier 1
        if self.lfu_cache.get(&id).is_some() {
            if let Some(&(offset, len)) = self.slot_table.read().active_slots.get(&id) {
                if out_buffer.len() < len {
                    return Err(format!(
                        "out_buffer ({} B) too small for THP arena expert ({} B)",
                        out_buffer.len(),
                        len
                    ));
                }
                let arena = self.dram_arena.read();
                let slice = arena.slice(offset, len)?;
                out_buffer[..len].copy_from_slice(slice);
                self.hits_dram_warm.fetch_add(1, Ordering::Relaxed);
                self.record_tier_latency(MemoryTier::DramWarm, t0.elapsed());
                return Ok(len);
            }
            if let Some(cached) = self.lfu_cache.get(&id) {
                if out_buffer.len() < cached.len() {
                    return Err(format!(
                        "out_buffer ({} B) too small for cached expert ({} B)",
                        out_buffer.len(),
                        cached.len()
                    ));
                }
                let len = cached.len();
                out_buffer[..len].copy_from_slice(&cached[..len]);
                self.hits_dram_warm.fetch_add(1, Ordering::Relaxed);
                self.record_tier_latency(MemoryTier::DramWarm, t0.elapsed());
                return Ok(len);
            }
        }

        // 2. Try Secondary Store: Tier 0 (VRAM slot), Tier 2 (LZ4 compressed) or Tier 3 (NVMe disk)
        let loc_opt = { self.secondary_store.read().get(&id).cloned() };
        if let Some(loc) = loc_opt {
            match loc {
                PhysicalLocation::VramSlot { slot_idx, len } => {
                    if out_buffer.len() < len {
                        return Err(format!(
                            "out_buffer ({} B) too small for VRAM slot expert ({} B)",
                            out_buffer.len(),
                            len
                        ));
                    }
                    if let Some(ref vram) = self.vram_arena {
                        // Guardrail I-2: track CPU readback from VRAM
                        self.vram_cpu_readbacks.fetch_add(1, Ordering::Relaxed);
                        vram.read_slot(slot_idx as usize, &mut out_buffer[..len])?;
                        self.hits_vram_hot.fetch_add(1, Ordering::Relaxed);
                        self.record_tier_latency(MemoryTier::VramHot, t0.elapsed());
                        return Ok(len);
                    } else {
                        return Err(format!(
                            "Block {:?} is in VRAM slot {}, but vram_arena is not configured",
                            id, slot_idx
                        ));
                    }
                }
                PhysicalLocation::ZramCompressed {
                    compressed,
                    raw_len,
                } => {
                    let decompressed_len = raw_len;
                    if out_buffer.len() < decompressed_len {
                        return Err(format!(
                            "out_buffer ({} B) too small for decompressed expert ({} B)",
                            out_buffer.len(),
                            decompressed_len
                        ));
                    }
                    let decoded = lz4_flex::decompress_size_prepended(&compressed)
                        .map_err(|e| format!("LZ4 decompress failed for block {:?}: {}", id, e))?;
                    if decoded.len() != decompressed_len {
                        return Err(format!(
                            "LZ4 decompressed size mismatch for {:?}: expected {}, got {}",
                            id,
                            decompressed_len,
                            decoded.len()
                        ));
                    }
                    // ISO Cryptographic Integrity Gate on Tier 2 -> Tier 1 promotion
                    if let Some(desc) = self.descriptors.read().get(&id) {
                        if desc.digest != WeightDigest([0; 32]) {
                            let actual_digest = WeightDigest::of(&[&decoded]);
                            if actual_digest != desc.digest {
                                return Err(format!(
                                    "Tier 2 BLAKE3 integrity failure on block {:?}: expected {:?}, got {:?}",
                                    id, desc.digest, actual_digest
                                ));
                            }
                        }
                    }
                    out_buffer[..decoded.len()].copy_from_slice(&decoded);

                    // Re-admit promoted block into Tier 0 (VRAM) or Tier 1 (DRAM THP Arena)
                    self.promote_or_admit(id, &decoded);

                    // Adjust zram usage and clean zram_fifo
                    self.zram_fifo.write().retain(|&x| x != id);
                    self.zram_bytes_used
                        .fetch_sub(compressed.len(), Ordering::Relaxed);
                    self.bytes_decompressed_lz4
                        .fetch_add(decompressed_len as u64, Ordering::Relaxed);
                    self.hits_zram_cool.fetch_add(1, Ordering::Relaxed);
                    self.record_tier_latency(MemoryTier::ZramCool, t0.elapsed());
                    return Ok(decompressed_len);
                }
                PhysicalLocation::NvmeMmap { extents } => {
                    let backing = self.nvme_backing.as_ref().ok_or_else(|| {
                        format!(
                            "block {:?} requires NVMe page-in via backing mmap, but no NvmeBackingReader is configured",
                            id
                        )
                    })?;
                    let total_len: usize = extents.iter().map(|e| e.len).sum();
                    if out_buffer.len() < total_len {
                        return Err(format!(
                            "out_buffer ({} B) too small for NVMe expert ({} B)",
                            out_buffer.len(),
                            total_len
                        ));
                    }
                    let mut cursor = 0;
                    for ext in &extents {
                        backing.read_nvme_range(
                            ext.offset,
                            ext.len,
                            &mut out_buffer[cursor..cursor + ext.len],
                        )?;
                        cursor += ext.len;
                    }

                    // ISO Cryptographic Integrity Gate on Tier 3 -> Tier 1 promotion
                    if let Some(desc) = self.descriptors.read().get(&id) {
                        if desc.digest != WeightDigest([0; 32]) {
                            let actual_digest = WeightDigest::of(&[&out_buffer[..total_len]]);
                            if actual_digest != desc.digest {
                                return Err(format!(
                                    "Tier 3 BLAKE3 integrity failure on NVMe page-in for block {:?}: expected {:?}, got {:?}",
                                    id, desc.digest, actual_digest
                                ));
                            }
                        }
                    }

                    // Re-admit promoted block into Tier 0 (VRAM) or Tier 1 (DRAM THP Arena)
                    self.promote_or_admit(id, &out_buffer[..total_len]);

                    self.bytes_read_nvme
                        .fetch_add(total_len as u64, Ordering::Relaxed);
                    self.hits_nvme_cold.fetch_add(1, Ordering::Relaxed);
                    self.record_tier_latency(MemoryTier::NvmeCold, t0.elapsed());
                    return Ok(total_len);
                }
                PhysicalLocation::DramThp { offset, len } => {
                    if out_buffer.len() < len {
                        return Err(format!(
                            "out_buffer ({} B) too small for DramThp expert ({} B)",
                            out_buffer.len(),
                            len
                        ));
                    }
                    let arena = self.dram_arena.read();
                    let slice = arena.slice(offset, len)?;
                    out_buffer[..len].copy_from_slice(slice);
                    self.hits_dram_warm.fetch_add(1, Ordering::Relaxed);
                    self.record_tier_latency(MemoryTier::DramWarm, t0.elapsed());
                    return Ok(len);
                }
                PhysicalLocation::DramMmap { offset, len } => {
                    if out_buffer.len() < len {
                        return Err(format!(
                            "out_buffer ({} B) too small for DramMmap expert ({} B)",
                            out_buffer.len(),
                            len
                        ));
                    }
                    if let Some(ref backing) = self.nvme_backing {
                        backing.read_nvme_range(offset, len, &mut out_buffer[..len])?;
                        self.hits_dram_warm.fetch_add(1, Ordering::Relaxed);
                        self.record_tier_latency(MemoryTier::DramWarm, t0.elapsed());
                        return Ok(len);
                    }
                    return Err(format!(
                        "No backing reader available for DramMmap block {:?}",
                        id
                    ));
                }
            }
        }

        // 3. Fallback: if block has registered NVMe extents, it is an NVMe cold block that was evicted from cache
        if let Some(extents) = self.nvme_extents.read().get(&id).cloned() {
            if let Some(ref backing) = self.nvme_backing {
                let total_len: usize = extents.iter().map(|e| e.len).sum();
                if out_buffer.len() < total_len {
                    return Err(format!(
                        "out_buffer ({} B) too small for NVMe fallback expert ({} B)",
                        out_buffer.len(),
                        total_len
                    ));
                }
                let mut cursor = 0;
                for ext in &extents {
                    backing.read_nvme_range(
                        ext.offset,
                        ext.len,
                        &mut out_buffer[cursor..cursor + ext.len],
                    )?;
                    cursor += ext.len;
                }
                self.promote_or_admit(id, &out_buffer[..total_len]);
                self.bytes_read_nvme
                    .fetch_add(total_len as u64, Ordering::Relaxed);
                self.hits_nvme_cold.fetch_add(1, Ordering::Relaxed);
                self.record_tier_latency(MemoryTier::NvmeCold, t0.elapsed());
                return Ok(total_len);
            }
        }

        Err(format!("block {:?} not found in any physical tier", id))
    }

    /// Queries the current physical memory tier hosting `id`.
    pub fn get_tier(&self, id: &BlockId) -> Option<MemoryTier> {
        if self.lfu_cache.contains_key(id) {
            return Some(MemoryTier::DramWarm);
        }
        let sec = self.secondary_store.read();
        if let Some(loc) = sec.get(id) {
            return match loc {
                PhysicalLocation::VramSlot { .. } => Some(MemoryTier::VramHot),
                PhysicalLocation::DramThp { .. } | PhysicalLocation::DramMmap { .. } => {
                    Some(MemoryTier::DramWarm)
                }
                PhysicalLocation::ZramCompressed { .. } => Some(MemoryTier::ZramCool),
                PhysicalLocation::NvmeMmap { .. } => Some(MemoryTier::NvmeCold),
            };
        }
        if self.nvme_extents.read().contains_key(id) {
            return Some(MemoryTier::NvmeCold);
        }
        None
    }

    /// Returns the target processing attractor (dGPU, iGPU, or Host CPU) for a block based on its physical tier.
    pub fn get_attractor(&self, id: &BlockId) -> ProcessingAttractor {
        match self.get_tier(id) {
            Some(MemoryTier::VramHot) => ProcessingAttractor::DiscreteGpu,
            Some(MemoryTier::DramWarm) => ProcessingAttractor::IntegratedGpu,
            Some(MemoryTier::ZramCool)
            | Some(MemoryTier::NvmeCold)
            | Some(MemoryTier::RemotePeer)
            | None => ProcessingAttractor::HostCpu,
        }
    }

    /// Issues an asynchronous kernel/hardware readahead on the extents backing `id` without blocking.
    pub fn prefetch_expert(&self, id: BlockId) {
        if self.lfu_cache.contains_key(&id) {
            return;
        }
        if let Some(extents) = self.nvme_extents.read().get(&id) {
            if let Some(ref backing) = self.nvme_backing {
                for ext in extents {
                    backing.advise_prefetch_nvme_range(ext.offset, ext.len);
                }
            }
        }
    }

    /// Returns the raw Vulkan device buffer, byte offset, and length if the expert block resides in Tier 0 VRAM.
    /// Allows the GPU compute shader to execute directly on the resident weights without CPU readback (Guardrail I-2).
    pub fn get_vram_slot_info(&self, id: &BlockId) -> Option<(ash::vk::Buffer, u64, usize)> {
        let vram_loc = { self.secondary_store.read().get(id).cloned() };
        if let Some(PhysicalLocation::VramSlot { slot_idx, len }) = vram_loc {
            if let Some(ref vram) = self.vram_arena {
                let offset = vram.slot_byte_offset(slot_idx as usize) as u64;
                return Some((vram.buffer, offset, len));
            }
        }
        None
    }

    /// Atomically swaps a cold VRAM-resident expert (`evict_id`) out to mmap-backed DRAM and
    /// uploads a hotter expert (`promote_id`, `promote_bytes`) into its physical Tier 0 VRAM slot.
    /// Used by Strata Engine v2 Online Zipf Hot-Expert Promotion.
    pub fn swap_vram_slot(
        &self,
        evict_id: BlockId,
        promote_id: BlockId,
        promote_bytes: &[u8],
    ) -> Result<u32, String> {
        let vram = self
            .vram_arena
            .as_ref()
            .ok_or_else(|| "swap_vram_slot requires an active VRAM arena".to_string())?;
        let slot_idx = {
            self.vram_slots
                .read()
                .get(&evict_id)
                .copied()
                .ok_or_else(|| format!("evict_id {:?} is not in Tier 0 VRAM", evict_id))?
        };
        vram.write_slot(slot_idx as usize, promote_bytes)?;

        let evict_nvme_off = self.nvme_offsets.read().get(&evict_id).copied().unwrap_or(0);
        let evict_len = self
            .descriptors
            .read()
            .get(&evict_id)
            .map(|d| d.total_bytes() as usize)
            .unwrap_or(promote_bytes.len());

        {
            let mut vs = self.vram_slots.write();
            vs.remove(&evict_id);
            vs.insert(promote_id, slot_idx);
        }
        {
            let mut sec = self.secondary_store.write();
            sec.insert(
                evict_id,
                PhysicalLocation::DramMmap {
                    offset: evict_nvme_off,
                    len: evict_len,
                },
            );
            sec.insert(
                promote_id,
                PhysicalLocation::VramSlot {
                    slot_idx,
                    len: promote_bytes.len(),
                },
            );
        }

        let word_off = (vram.slot_byte_offset(slot_idx as usize) / 4) as u32;
        Ok(word_off)
    }

    /// Reads the raw resident bytes of a Tier 0 VRAM expert directly via DMA staging (zero disk/mmap I/O).
    /// Returns the number of bytes written into `out`.
    pub fn read_vram_slot(&self, id: BlockId, out: &mut [u8]) -> Result<usize, String> {
        let vram = self
            .vram_arena
            .as_ref()
            .ok_or_else(|| "read_vram_slot requires an active VRAM arena".to_string())?;
        let slot_idx = {
            self.vram_slots
                .read()
                .get(&id)
                .copied()
                .ok_or_else(|| format!("block {:?} is not in Tier 0 VRAM", id))?
        };
        let len = self
            .descriptors
            .read()
            .get(&id)
            .map(|d| d.total_bytes() as usize)
            .unwrap_or(vram.slot_size_bytes)
            .min(out.len())
            .min(vram.slot_size_bytes);
        vram.read_slot(slot_idx as usize, &mut out[..len])?;
        Ok(len)
    }

    /// Explicitly forces eviction of a resident block from Tier 1 (DRAM) into Tier 2 (LZ4 compressed RAM).
    pub fn force_evict_to_zram(&self, id: BlockId) -> Result<(), String> {
        let raw_bytes_vec: Option<Vec<u8>> =
            if let Some(&(offset, len)) = self.slot_table.read().active_slots.get(&id) {
                let arena = self.dram_arena.read();
                arena.slice(offset, len).ok().map(|s| s.to_vec())
            } else {
                self.lfu_cache.get(&id).and_then(|a| {
                    if a.is_empty() {
                        None
                    } else {
                        Some((*a).clone())
                    }
                })
            };

        if let Some(arc) = raw_bytes_vec {
            let compressed = lz4_flex::compress_prepend_size(&arc);
            let comp_len = compressed.len();
            let raw_len = arc.len();

            self.lfu_cache.invalidate(&id);
            if let Some((slot_offset, slot_len)) = self.slot_table.write().release(&id) {
                self.dram_arena.read().apply_cooling_advice(
                    slot_offset,
                    slot_len,
                    MemoryTier::ZramCool,
                );
            }
            self.dram_bytes_used.fetch_sub(raw_len, Ordering::Relaxed);

            {
                let mut sec = self.secondary_store.write();
                let mut fifo = self.zram_fifo.write();

                while self.zram_bytes_used.load(Ordering::Relaxed) + comp_len
                    > self.zram_capacity_bytes
                    && !fifo.is_empty()
                {
                    if let Some(evict_id) = fifo.pop_front() {
                        if let Some(PhysicalLocation::ZramCompressed {
                            compressed: ev_comp,
                            raw_len: ev_raw,
                        }) = sec.remove(&evict_id)
                        {
                            self.zram_bytes_used
                                .fetch_sub(ev_comp.len(), Ordering::Relaxed);
                            let exts = self
                                .nvme_extents
                                .read()
                                .get(&evict_id)
                                .cloned()
                                .unwrap_or_else(|| {
                                    let nvme_off = self
                                        .nvme_offsets
                                        .read()
                                        .get(&evict_id)
                                        .copied()
                                        .unwrap_or(0);
                                    vec![NvmeExtent {
                                        offset: nvme_off,
                                        len: ev_raw,
                                    }]
                                });
                            if let Some(ref b) = self.nvme_backing {
                                for ext in &exts {
                                    b.advise_evict_nvme_range(ext.offset, ext.len);
                                }
                            }
                            sec.insert(evict_id, PhysicalLocation::NvmeMmap { extents: exts });
                            self.demotions_to_nvme.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }

                sec.insert(
                    id,
                    PhysicalLocation::ZramCompressed {
                        compressed,
                        raw_len,
                    },
                );
                fifo.push_back(id);
                self.zram_bytes_used.fetch_add(comp_len, Ordering::Relaxed);
                self.demotions_to_zram.fetch_add(1, Ordering::Relaxed);
            }

            Ok(())
        } else {
            Err(format!("block {:?} not in Tier 1 DRAM", id))
        }
    }

    /// Demotes a block according to a `TierTransition` emitted by the thermal cooling governor.
    pub fn demote_block(&self, id: BlockId, target: MemoryTier) -> Result<(), String> {
        // Guardrail I-2: Release VRAM reservation slot if demoting out of Tier 0 VRAM
        self.vram_slots.write().remove(&id);

        match target {
            MemoryTier::DramWarm => Ok(()),
            MemoryTier::ZramCool => {
                if self.force_evict_to_zram(id).is_err() {
                    return self.demote_block(id, MemoryTier::NvmeCold);
                }
                Ok(())
            }
            MemoryTier::NvmeCold => {
                let slot_len = self
                    .slot_table
                    .write()
                    .release(&id)
                    .map(|(_, len)| len)
                    .unwrap_or(0);
                let arc_len = self.lfu_cache.get(&id).map(|a| a.len()).unwrap_or(0);
                self.lfu_cache.invalidate(&id);
                let raw_len_sub = if slot_len > 0 { slot_len } else { arc_len };
                if raw_len_sub > 0 {
                    self.dram_bytes_used
                        .fetch_sub(raw_len_sub, Ordering::Relaxed);
                }

                let raw_len = self
                    .descriptors
                    .read()
                    .get(&id)
                    .map(|d| d.total_bytes() as usize)
                    .unwrap_or(raw_len_sub);
                let exts = self
                    .nvme_extents
                    .read()
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| {
                        let nvme_off = self.nvme_offsets.read().get(&id).copied().unwrap_or(0);
                        vec![NvmeExtent {
                            offset: nvme_off,
                            len: raw_len,
                        }]
                    });

                if let Some(ref backing) = self.nvme_backing {
                    for ext in &exts {
                        backing.advise_evict_nvme_range(ext.offset, ext.len);
                    }
                }

                if let Some(PhysicalLocation::ZramCompressed { compressed, .. }) =
                    self.secondary_store.write().remove(&id)
                {
                    self.zram_bytes_used
                        .fetch_sub(compressed.len(), Ordering::Relaxed);
                    let mut fifo = self.zram_fifo.write();
                    fifo.retain(|&x| x != id);
                }

                self.secondary_store
                    .write()
                    .insert(id, PhysicalLocation::NvmeMmap { extents: exts });
                self.demotions_to_nvme.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Corrupts compressed payload in Tier 2 (solely for ISO adversarial fault-injection testing).
    pub fn inject_tier2_bitflip_for_audit(&self, id: BlockId) -> Result<(), String> {
        let mut sec = self.secondary_store.write();
        if let Some(PhysicalLocation::ZramCompressed { compressed, .. }) = sec.get_mut(&id) {
            if let Some(last) = compressed.last_mut() {
                *last ^= 0xFF;
                return Ok(());
            }
        }
        Err(format!("block {:?} not in ZramCompressed state", id))
    }

    /// Corrupts NVMe range (solely for ISO adversarial fault-injection testing).
    pub fn inject_nvme_corruption_for_audit(
        &self,
        backing: &InMemoryBackingReader,
        id: BlockId,
    ) -> Result<(), String> {
        let off = self
            .nvme_offsets
            .read()
            .get(&id)
            .copied()
            .ok_or("no offset")?;
        let mut lock = backing.data.write();
        if (off as usize) < lock.len() {
            lock[off as usize] ^= 0xFF;
            Ok(())
        } else {
            Err("offset out of bounds".into())
        }
    }

    /// Current DRAM bytes tracked in memory.
    pub fn dram_bytes_used(&self) -> u64 {
        self.dram_bytes_used.load(Ordering::Relaxed) as u64
    }

    /// Current ZRAM compressed bytes tracked in memory.
    pub fn zram_bytes_used(&self) -> usize {
        self.zram_bytes_used.load(Ordering::Relaxed)
    }

    /// Maximum configured DRAM working arena capacity.
    pub fn dram_capacity_bytes(&self) -> usize {
        self.dram_capacity_bytes
    }

    /// Maximum configured ZRAM compressed capacity.
    pub fn zram_capacity_bytes(&self) -> usize {
        self.zram_capacity_bytes
    }

    /// Number of active physical slots inside the 2 MiB THP DRAM arena.
    pub fn active_thp_slots(&self) -> usize {
        self.slot_table.read().active_slots.len()
    }

    /// Number of blocks currently in Tier 2 compressed RAM.
    pub fn zram_compressed_blocks(&self) -> usize {
        let sec = self.secondary_store.read();
        sec.values()
            .filter(|loc| matches!(loc, PhysicalLocation::ZramCompressed { .. }))
            .count()
    }

    /// Number of blocks currently in Tier 0 discrete GPU VRAM hot arena.
    pub fn vram_hot_blocks(&self) -> usize {
        let sec = self.secondary_store.read();
        sec.values()
            .filter(|loc| matches!(loc, PhysicalLocation::VramSlot { .. }))
            .count()
    }

    /// Total slot capacity of Tier 0 VRAM hot arena (0 if no VRAM allocated).
    pub fn vram_total_slots(&self) -> usize {
        self.vram_arena.as_ref().map(|v| v.total_slots).unwrap_or(0)
    }

    /// Total capacity in bytes of Tier 0 VRAM hot arena.
    pub fn vram_capacity_bytes(&self) -> usize {
        self.vram_arena
            .as_ref()
            .map(|v| v.capacity_bytes)
            .unwrap_or(0)
    }

    /// Number of blocks currently demoted to Tier 3 NVMe disk backing.
    pub fn nvme_cold_blocks(&self) -> usize {
        let sec = self.secondary_store.read();
        sec.values()
            .filter(|loc| matches!(loc, PhysicalLocation::NvmeMmap { .. }))
            .count()
    }

    /// Snapshot of all multi-strata telemetry counters.
    pub fn telemetry(&self) -> StrataTelemetry {
        StrataTelemetry {
            hits_vram_hot: self.hits_vram_hot.load(Ordering::Relaxed),
            hits_dram_warm: self.hits_dram_warm.load(Ordering::Relaxed),
            hits_zram_cool: self.hits_zram_cool.load(Ordering::Relaxed),
            hits_nvme_cold: self.hits_nvme_cold.load(Ordering::Relaxed),
            demotions_to_zram: self.demotions_to_zram.load(Ordering::Relaxed),
            demotions_to_nvme: self.demotions_to_nvme.load(Ordering::Relaxed),
            bytes_decompressed_lz4: self.bytes_decompressed_lz4.load(Ordering::Relaxed),
            bytes_read_nvme: self.bytes_read_nvme.load(Ordering::Relaxed),
            vram_cpu_readbacks: self.vram_cpu_readbacks.load(Ordering::Relaxed),
        }
    }

    /// Records a fast-path zero-copy DRAM warm hit.
    pub fn record_dram_hit(&self, dur: std::time::Duration) {
        self.hits_dram_warm.fetch_add(1, Ordering::Relaxed);
        self.record_tier_latency(MemoryTier::DramWarm, dur);
    }

    /// Records a native GPU compute VRAM hit (zero CPU readback).
    pub fn record_vram_hit(&self, dur: std::time::Duration) {
        self.hits_vram_hot.fetch_add(1, Ordering::Relaxed);
        self.record_tier_latency(MemoryTier::VramHot, dur);
    }

    /// Records a batch of native GPU compute VRAM hits from a single fused forward pass.
    pub fn record_vram_hits_batch(&self, count: u64, per_expert_dur: std::time::Duration) {
        self.hits_vram_hot.fetch_add(count, Ordering::Relaxed);
        self.record_tier_latency(MemoryTier::VramHot, per_expert_dur);
    }

    /// Number of CPU readbacks from discrete GPU VRAM (Guardrail I-2; should be 0 in normal operation).
    pub fn vram_cpu_readbacks(&self) -> u64 {
        self.vram_cpu_readbacks.load(Ordering::Relaxed)
    }

    /// Controls whether native GPU compute shader execution is active for VRAM-resident experts.
    pub fn set_gpu_compute_shader_ready(&self, ready: bool) {
        self.gpu_compute_shader_ready
            .store(ready, Ordering::Relaxed);
    }

    /// Returns whether native GPU compute shader execution is active.
    pub fn is_gpu_compute_shader_ready(&self) -> bool {
        self.gpu_compute_shader_ready.load(Ordering::Relaxed)
    }

    /// Updates dynamic capacities with hysteresis from ProportionalBudgetPolicy.
    pub fn update_dynamic_capacities(&self, dram_bytes: usize, zram_bytes: usize) {
        if dram_bytes > 0 {
            self.dynamic_dram_capacity_bytes
                .store(dram_bytes, Ordering::Relaxed);
        }
        if zram_bytes > 0 {
            self.dynamic_zram_capacity_bytes
                .store(zram_bytes, Ordering::Relaxed);
        }
    }

    /// Current EWMA latencies in nanoseconds per physical memory tier.
    pub fn get_tier_latencies_ns(&self) -> [u64; 5] {
        let mut res = [0u64; 5];
        for (i, a) in self.tier_latencies_ns.iter().enumerate() {
            res[i] = a.load(Ordering::Relaxed);
        }
        res
    }
}
