// ============================================================================
// VERSORC SYSTEMS: ATOMIC NEURON RESIDENCE TABLE (LOCK-FREE SHM)
// Out-of-band hardware coordination table between versorc and inference backends.
// ============================================================================

use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const SHM_RESIDENCE_PATH: &str = "/versorc_residence_v1";

pub const RESIDENCE_MAGIC: u32 = 0x4E525354; // "NRST" (Versorc State Table)
pub const RESIDENCE_VERSION: u32 = 1;

pub const MAX_LAYERS: usize = 80;
pub const MAX_NEURONS_PER_LAYER: usize = 32768;

pub const NEURON_STATE_HOST_RAM: u32 = 0;       // Evaluated by Host CPU AVX2 SIMD in RAM
pub const NEURON_STATE_DMA_IN_FLIGHT: u32 = 1;   // In asynchronous PCIe DMA transit
pub const NEURON_STATE_VRAM_RESIDENT: u32 = 2;   // Resident in GPU GDDR6 VRAM (Vulkan Compute)
pub const NEURON_STATE_DORMANT: u32 = 3;         // Prescinded / dormant in current context

pub const MAX_DOORBELL_MISS_CLUSTERS: usize = 64;

#[repr(C, align(64))]
pub struct ResidenceTableHeader {
    pub magic: u32,
    pub version: u32,
    pub num_layers: u32,
    pub d_ffn: u32,
    pub active_domain_id: u32,
    pub reserved: u32,
    pub active_vram_count: AtomicU32,
    pub active_ram_count: AtomicU32,
    pub active_dormant_count: AtomicU32,
    pub _pad0: u32,
    pub generation_step: AtomicU64,
    pub last_updated_epoch_ns: AtomicU64,
    pub _cacheline_pad: u64, // Pad metadata to exactly 64 bytes

    // --- STRATA SINGULARITY: 64-BYTE CACHE LINE ALIGNED DOORBELL PROTOCOL ---
    // Cache line boundary at byte 64: zero False Sharing with metadata!
    pub doorbell_seq: AtomicU64,
    pub doorbell_ack_seq: AtomicU64,
    pub doorbell_layer: AtomicU32,
    pub doorbell_miss_count: AtomicU32,
    pub doorbell_miss_clusters: [AtomicU32; MAX_DOORBELL_MISS_CLUSTERS],
    pub _doorbell_pad: [u8; 40], // Pad header to exactly 384 bytes
}

const _: () = assert!(std::mem::size_of::<ResidenceTableHeader>() == 384);
const _: () = assert!(std::mem::align_of::<ResidenceTableHeader>() == 64);

#[repr(C, align(64))]
pub struct SharedResidenceTable {
    pub header: ResidenceTableHeader,
    pub states: [[AtomicU32; MAX_NEURONS_PER_LAYER]; MAX_LAYERS],
}

const _: () = assert!(std::mem::size_of::<SharedResidenceTable>() == 10486144);

pub struct NeuronResidenceManager {
    table_ptr: *mut SharedResidenceTable,
    shm_size: usize,
    #[allow(dead_code)]
    shm_name: CString,
    pub is_owner: bool,
}

unsafe impl Send for NeuronResidenceManager {}
unsafe impl Sync for NeuronResidenceManager {}

impl NeuronResidenceManager {
    pub fn create_or_attach(path: Option<&str>, num_layers: usize, d_ffn: usize) -> Result<Self, String> {
        let name_str = path.unwrap_or(SHM_RESIDENCE_PATH);
        let shm_name = CString::new(name_str).map_err(|e| e.to_string())?;
        let shm_size = std::mem::size_of::<SharedResidenceTable>();

        unsafe {
            // Try connecting as client first if already exists
            let mut fd = libc::shm_open(shm_name.as_ptr(), libc::O_RDWR, 0o660);
            let mut is_owner = false;

            if fd >= 0 {
                let mut stat_buf: libc::stat = std::mem::zeroed();
                if libc::fstat(fd, &mut stat_buf) == 0 && stat_buf.st_size as usize != shm_size {
                    // Stale SHM segment with different struct size: unlink and recreate
                    libc::close(fd);
                    libc::shm_unlink(shm_name.as_ptr());
                    fd = -1;
                }
            }

            if fd < 0 {
                // Create new
                fd = libc::shm_open(
                    shm_name.as_ptr(),
                    libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                    0o660,
                );
                if fd < 0 {
                    // Try open without O_EXCL in case race condition
                    fd = libc::shm_open(shm_name.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o660);
                    if fd < 0 {
                        return Err(format!("shm_open failed for {}: errno {}", name_str, *libc::__errno_location()));
                    }
                } else {
                    is_owner = true;
                }

                if libc::ftruncate(fd, shm_size as libc::off_t) != 0 {
                    libc::close(fd);
                    return Err("ftruncate failed on residence shm".to_string());
                }
            }

            let mmap_ptr = libc::mmap(
                ptr::null_mut(),
                shm_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );

            libc::close(fd);

            if mmap_ptr == libc::MAP_FAILED {
                return Err("mmap failed for residence table".to_string());
            }

            let table_ptr = mmap_ptr as *mut SharedResidenceTable;

            if is_owner {
                ptr::write_bytes(table_ptr as *mut u8, 0, shm_size);
                let header = &mut (*table_ptr).header;
                header.magic = RESIDENCE_MAGIC;
                header.version = RESIDENCE_VERSION;
                header.num_layers = num_layers.min(MAX_LAYERS) as u32;
                header.d_ffn = d_ffn.min(MAX_NEURONS_PER_LAYER) as u32;
                header.active_domain_id = 0;
                header.reserved = 0;
                header.active_vram_count.store(0, Ordering::SeqCst);
                header.active_ram_count.store(0, Ordering::SeqCst);
                header.active_dormant_count.store(0, Ordering::SeqCst);
                header.generation_step.store(0, Ordering::SeqCst);
                header.last_updated_epoch_ns.store(0, Ordering::SeqCst);
            }

            Ok(Self {
                table_ptr,
                shm_size,
                shm_name,
                is_owner,
            })
        }
    }

    pub fn get_dimensions(&self) -> (usize, usize) {
        if self.table_ptr.is_null() {
            return (0, 0);
        }
        unsafe {
            let h = &(*self.table_ptr).header;
            (h.num_layers as usize, h.d_ffn as usize)
        }
    }

    #[inline]
    pub fn get_state(&self, layer: usize, neuron: usize) -> u32 {
        if layer >= MAX_LAYERS || neuron >= MAX_NEURONS_PER_LAYER {
            return NEURON_STATE_HOST_RAM;
        }
        unsafe {
            (*self.table_ptr).states[layer][neuron].load(Ordering::Relaxed)
        }
    }

    #[inline]
    pub fn set_state(&self, layer: usize, neuron: usize, state: u32) {
        if layer >= MAX_LAYERS || neuron >= MAX_NEURONS_PER_LAYER {
            return;
        }
        unsafe {
            (*self.table_ptr).states[layer][neuron].store(state, Ordering::Relaxed);
        }
    }

    pub const QUANTUM_CLUSTER_SIZE: usize = 256;

    /// Bulk updates residence states for 256-neuron quantum clusters
    pub fn bulk_update_clusters(
        &self,
        layer: usize,
        vram_clusters: &[usize],
        dormant_clusters: &[usize],
        total_clusters: usize,
        d_ffn: usize,
    ) {
        if layer >= MAX_LAYERS {
            return;
        }

        let max_clusters = MAX_NEURONS_PER_LAYER / Self::QUANTUM_CLUSTER_SIZE;
        let c_limit = total_clusters.min(max_clusters);

        let mut vram_mask = vec![false; c_limit];
        for &c in vram_clusters {
            if c < c_limit {
                vram_mask[c] = true;
            }
        }

        let mut dormant_mask = vec![false; c_limit];
        for &c in dormant_clusters {
            if c < c_limit && !vram_mask[c] {
                dormant_mask[c] = true;
            }
        }

        let mut count_vram = 0u32;
        let mut count_ram = 0u32;
        let mut count_dormant = 0u32;

        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for c in 0..c_limit {
                let start_n = c * Self::QUANTUM_CLUSTER_SIZE;
                let end_n = (start_n + Self::QUANTUM_CLUSTER_SIZE).min(d_ffn).min(MAX_NEURONS_PER_LAYER);
                let cluster_state = if vram_mask[c] {
                    count_vram += (end_n - start_n) as u32;
                    NEURON_STATE_VRAM_RESIDENT
                } else if dormant_mask[c] {
                    count_dormant += (end_n - start_n) as u32;
                    NEURON_STATE_DORMANT
                } else {
                    count_ram += (end_n - start_n) as u32;
                    NEURON_STATE_HOST_RAM
                };

                for n in start_n..end_n {
                    row[n].store(cluster_state, Ordering::Relaxed);
                }
            }

            let header = &(*self.table_ptr).header;
            header.active_vram_count.store(count_vram, Ordering::Relaxed);
            header.active_ram_count.store(count_ram, Ordering::Relaxed);
            header.active_dormant_count.store(count_dormant, Ordering::Relaxed);
            header.last_updated_epoch_ns.store(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64,
                Ordering::Release,
            );
        }
    }

    /// Resets all neurons and clusters across all layers to host RAM state (0),
    /// ensuring zero dormant/skipped clusters for pure dense baseline runs.
    pub fn reset_all_to_host(&self) {
        unsafe {
            for layer in 0..MAX_LAYERS {
                let row = &(*self.table_ptr).states[layer];
                for n in 0..MAX_NEURONS_PER_LAYER {
                    row[n].store(NEURON_STATE_HOST_RAM, Ordering::Relaxed);
                }
            }
            let header = &(*self.table_ptr).header;
            header.active_vram_count.store(0, Ordering::Relaxed);
            header.active_ram_count.store(0, Ordering::Relaxed);
            header.active_dormant_count.store(0, Ordering::Relaxed);
            header.last_updated_epoch_ns.store(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64,
                Ordering::Release,
            );
        }
    }

    /// Queries cluster-level partition for a layer
    pub fn get_cluster_partition(&self, layer: usize, total_clusters: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        if layer >= MAX_LAYERS {
            return (Vec::new(), Vec::new(), Vec::new());
        }

        let max_clusters = MAX_NEURONS_PER_LAYER / Self::QUANTUM_CLUSTER_SIZE;
        let c_limit = total_clusters.min(max_clusters);

        let mut vram = Vec::with_capacity(c_limit / 4);
        let mut ram = Vec::with_capacity(c_limit);
        let mut dormant = Vec::with_capacity(c_limit / 4);

        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for c in 0..c_limit {
                let first_neuron = c * Self::QUANTUM_CLUSTER_SIZE;
                match row[first_neuron].load(Ordering::Relaxed) {
                    NEURON_STATE_VRAM_RESIDENT => vram.push(c),
                    NEURON_STATE_DORMANT => dormant.push(c),
                    _ => ram.push(c),
                }
            }
        }

        (vram, ram, dormant)
    }

    pub fn bulk_update_layer(
        &self,
        layer: usize,
        vram_hot: &[usize],
        dormant: &[usize],
        total_neurons: usize,
    ) {
        if layer >= MAX_LAYERS {
            return;
        }

        let n_limit = total_neurons.min(MAX_NEURONS_PER_LAYER);
        let mut vram_mask = vec![false; n_limit];
        for &idx in vram_hot {
            if idx < n_limit {
                vram_mask[idx] = true;
            }
        }

        let mut dormant_mask = vec![false; n_limit];
        for &idx in dormant {
            if idx < n_limit && !vram_mask[idx] {
                dormant_mask[idx] = true;
            }
        }

        let mut count_vram = 0u32;
        let mut count_ram = 0u32;
        let mut count_dormant = 0u32;

        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for i in 0..n_limit {
                let new_state = if vram_mask[i] {
                    count_vram += 1;
                    NEURON_STATE_VRAM_RESIDENT
                } else if dormant_mask[i] {
                    count_dormant += 1;
                    NEURON_STATE_DORMANT
                } else {
                    count_ram += 1;
                    NEURON_STATE_HOST_RAM
                };
                row[i].store(new_state, Ordering::Relaxed);
            }

            let header = &(*self.table_ptr).header;
            header.active_vram_count.store(count_vram, Ordering::Relaxed);
            header.active_ram_count.store(count_ram, Ordering::Relaxed);
            header.active_dormant_count.store(count_dormant, Ordering::Relaxed);
            header.last_updated_epoch_ns.store(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64,
                Ordering::Release,
            );
        }
    }

    pub fn get_layer_partition(&self, layer: usize, total_neurons: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        if layer >= MAX_LAYERS {
            return (Vec::new(), Vec::new(), Vec::new());
        }

        let n_limit = total_neurons.min(MAX_NEURONS_PER_LAYER);
        let mut vram = Vec::with_capacity(n_limit / 4);
        let mut ram = Vec::with_capacity(n_limit);
        let mut dormant = Vec::with_capacity(n_limit / 4);

        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for i in 0..n_limit {
                match row[i].load(Ordering::Relaxed) {
                    NEURON_STATE_VRAM_RESIDENT => vram.push(i),
                    NEURON_STATE_DORMANT => dormant.push(i),
                    _ => ram.push(i),
                }
            }
        }

        (vram, ram, dormant)
    }

    #[inline]
    pub fn as_raw_ptr(&self) -> *mut SharedResidenceTable {
        self.table_ptr
    }

    /// Marks target lookahead layer neurons that need VRAM as in-flight (NEURON_STATE_DMA_IN_FLIGHT = 1)
    pub fn prefetch_lookahead_layer(
        &self,
        current_layer: usize,
        lookahead_offset: usize,
        total_layers: usize,
        target_vram_indices: &[usize],
    ) -> usize {
        let max_l = total_layers.min(MAX_LAYERS);
        if max_l == 0 {
            return 0;
        }
        let target_layer = (current_layer + lookahead_offset) % max_l;
        let mut in_flight_count = 0;
        unsafe {
            let row = &(*self.table_ptr).states[target_layer];
            for &idx in target_vram_indices {
                if idx < MAX_NEURONS_PER_LAYER {
                    let prev = row[idx].load(Ordering::Relaxed);
                    if prev == NEURON_STATE_HOST_RAM {
                        row[idx].store(NEURON_STATE_DMA_IN_FLIGHT, Ordering::Relaxed);
                        in_flight_count += 1;
                    }
                }
            }
        }
        in_flight_count
    }

    /// Commits in-flight neurons to VRAM resident (NEURON_STATE_VRAM_RESIDENT = 2)
    pub fn commit_prefetched_layer(&self, layer: usize, vram_indices: &[usize]) {
        if layer >= MAX_LAYERS {
            return;
        }
        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for &idx in vram_indices {
                if idx < MAX_NEURONS_PER_LAYER {
                    row[idx].store(NEURON_STATE_VRAM_RESIDENT, Ordering::Relaxed);
                }
            }
        }
    }

    /// Demotes unpinned VRAM neurons from completed layer back to RAM (NEURON_STATE_HOST_RAM = 0)
    pub fn demote_layer_after_execution(
        &self,
        layer: usize,
        keep_pinned_vram: &[usize],
        total_neurons: usize,
    ) {
        if layer >= MAX_LAYERS {
            return;
        }
        let n_limit = total_neurons.min(MAX_NEURONS_PER_LAYER);
        let mut keep_mask = vec![false; n_limit];
        for &idx in keep_pinned_vram {
            if idx < n_limit {
                keep_mask[idx] = true;
            }
        }
        unsafe {
            let row = &(*self.table_ptr).states[layer];
            for i in 0..n_limit {
                if !keep_mask[i] && row[i].load(Ordering::Relaxed) == NEURON_STATE_VRAM_RESIDENT {
                    row[i].store(NEURON_STATE_HOST_RAM, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn set_active_domain(&self, domain_id: u32) {
        unsafe {
            (*self.table_ptr).header.active_domain_id = domain_id;
        }
    }

    pub fn increment_generation_step(&self) -> u64 {
        unsafe {
            (*self.table_ptr).header.generation_step.fetch_add(1, Ordering::SeqCst)
        }
    }

    // ========================================================================
    // STRATA SINGULARITY: DOORBELL PROTOCOL (LOCK-FREE GPU-TO-HOST CPU RING)
    // ========================================================================

    /// Strata Doorbell Ring: Publishes cache-miss cluster IDs for a given layer
    /// and atomically increments doorbell_seq so host CPU workers can compute them immediately in RAM.
    pub fn ring_doorbell(&self, layer: u32, miss_clusters: &[u32]) -> u64 {
        if self.table_ptr.is_null() {
            return 0;
        }
        unsafe {
            let h = &(*self.table_ptr).header;
            let count = miss_clusters.len().min(MAX_DOORBELL_MISS_CLUSTERS);
            for i in 0..count {
                h.doorbell_miss_clusters[i].store(miss_clusters[i], Ordering::Relaxed);
            }
            h.doorbell_miss_count.store(count as u32, Ordering::Relaxed);
            h.doorbell_layer.store(layer, Ordering::Relaxed);
            // Monotonic increment with Release ordering ensures all payload is visible to CPU
            h.doorbell_seq.fetch_add(1, Ordering::Release) + 1
        }
    }

    /// Strata Doorbell Poll: Polls if a new doorbell has been rung since `last_seen_seq`.
    /// Returns Some((layer, miss_cluster_ids, current_seq)) or None.
    pub fn poll_doorbell(&self, last_seen_seq: u64) -> Option<(u32, Vec<u32>, u64)> {
        if self.table_ptr.is_null() {
            return None;
        }
        unsafe {
            let h = &(*self.table_ptr).header;
            let current_seq = h.doorbell_seq.load(Ordering::Acquire);
            if current_seq > last_seen_seq {
                let layer = h.doorbell_layer.load(Ordering::Relaxed);
                let count = (h.doorbell_miss_count.load(Ordering::Relaxed) as usize).min(MAX_DOORBELL_MISS_CLUSTERS);
                let mut misses = Vec::with_capacity(count);
                for i in 0..count {
                    misses.push(h.doorbell_miss_clusters[i].load(Ordering::Relaxed));
                }
                Some((layer, misses, current_seq))
            } else {
                None
            }
        }
    }

    /// Strata Doorbell Ack: Host CPU acknowledges completion of miss computation.
    pub fn ack_doorbell(&self, seq: u64) {
        if !self.table_ptr.is_null() {
            unsafe {
                let h = &(*self.table_ptr).header;
                h.doorbell_ack_seq.store(seq, Ordering::Release);
            }
        }
    }

    /// Checks if a doorbell sequence has been acknowledged by CPU workers.
    pub fn is_doorbell_acked(&self, seq: u64) -> bool {
        if self.table_ptr.is_null() {
            return false;
        }
        unsafe {
            let h = &(*self.table_ptr).header;
            h.doorbell_ack_seq.load(Ordering::Acquire) >= seq
        }
    }

    /// Waits for a doorbell sequence with 3-phase thermal backoff
    /// (_mm_pause -> yield -> sleep) dropping CPU power to ~2W during GPU Attention.
    pub fn wait_for_doorbell_thermally_safe(&self, last_seen_seq: u64) -> Option<(u32, Vec<u32>, u64)> {
        let mut spins = 0u32;
        loop {
            if let Some(res) = self.poll_doorbell(last_seen_seq) {
                return Some(res);
            }
            if spins < 1000 {
                std::hint::spin_loop();
            } else if spins < 5000 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            spins = spins.saturating_add(1);
        }
    }
}

/// Coordinates layer l -> l+2 lookahead prefetching pipeline
pub struct LookaheadPrefetchOrchestrator {
    pub lookahead_offset: usize, // e.g. 2 for l -> l+2
    pub total_layers: usize,
    pub d_ffn: usize,
}

impl LookaheadPrefetchOrchestrator {
    pub fn new(lookahead_offset: usize, total_layers: usize, d_ffn: usize) -> Self {
        Self {
            lookahead_offset: lookahead_offset.max(1),
            total_layers: total_layers.min(MAX_LAYERS),
            d_ffn: d_ffn.min(MAX_NEURONS_PER_LAYER),
        }
    }

    /// Called at start of evaluating layer l: triggers DMA in-flight state for layer l + lookahead_offset
    pub fn on_layer_begin(
        &self,
        current_layer: usize,
        predicted_target_vram: &[usize],
        residence_mgr: &NeuronResidenceManager,
    ) -> usize {
        residence_mgr.prefetch_lookahead_layer(
            current_layer,
            self.lookahead_offset,
            self.total_layers,
            predicted_target_vram,
        )
    }

    /// Called when layer l is ready to execute: commits any in-flight neurons to VRAM resident
    pub fn on_layer_ready(&self, current_layer: usize, target_vram: &[usize], residence_mgr: &NeuronResidenceManager) {
        residence_mgr.commit_prefetched_layer(current_layer, target_vram);
    }

    /// Called after layer l completes: releases unpinned transient neurons
    pub fn on_layer_complete(&self, current_layer: usize, pinned_vram: &[usize], residence_mgr: &NeuronResidenceManager) {
        residence_mgr.demote_layer_after_execution(current_layer, pinned_vram, self.d_ffn);
    }
}

impl Drop for NeuronResidenceManager {
    fn drop(&mut self) {
        if !self.table_ptr.is_null() {
            unsafe {
                libc::munmap(self.table_ptr as *mut libc::c_void, self.shm_size);
            }
        }
    }
}

// C-ABI functions for zero-overhead linkage with versorc-hook and C/C++ runtimes
#[no_mangle]
pub unsafe extern "C" fn versorc_residence_get_state(table_ptr: *const SharedResidenceTable, layer: u32, neuron: u32) -> u32 {
    if table_ptr.is_null() || layer as usize >= MAX_LAYERS || neuron as usize >= MAX_NEURONS_PER_LAYER {
        return NEURON_STATE_HOST_RAM;
    }
    (*table_ptr).states[layer as usize][neuron as usize].load(Ordering::Relaxed)
}

#[no_mangle]
pub unsafe extern "C" fn versorc_residence_set_state(table_ptr: *mut SharedResidenceTable, layer: u32, neuron: u32, state: u32) {
    if !table_ptr.is_null() && (layer as usize) < MAX_LAYERS && (neuron as usize) < MAX_NEURONS_PER_LAYER {
        (*table_ptr).states[layer as usize][neuron as usize].store(state, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neuron_residence_shm_lifecycle() {
        let test_name = "/versorc_test_residence";
        let manager = NeuronResidenceManager::create_or_attach(Some(test_name), 32, 4096)
            .expect("Must create test SHM table");

        assert_eq!(manager.get_state(0, 42), NEURON_STATE_HOST_RAM);
        manager.set_state(0, 42, NEURON_STATE_VRAM_RESIDENT);
        assert_eq!(manager.get_state(0, 42), NEURON_STATE_VRAM_RESIDENT);

        let vram_hot = vec![1, 2, 3, 10, 20];
        let dormant = vec![100, 101, 102];
        manager.bulk_update_layer(0, &vram_hot, &dormant, 200);

        assert_eq!(manager.get_state(0, 1), NEURON_STATE_VRAM_RESIDENT);
        assert_eq!(manager.get_state(0, 100), NEURON_STATE_DORMANT);
        assert_eq!(manager.get_state(0, 50), NEURON_STATE_HOST_RAM);

        let (v, r, d) = manager.get_layer_partition(0, 200);
        assert_eq!(v.len(), 5);
        assert_eq!(d.len(), 3);
        assert_eq!(r.len(), 200 - 8);

        unsafe {
            let c_name = CString::new(test_name).unwrap();
            libc::shm_unlink(c_name.as_ptr());
        }
    }

    #[test]
    fn test_lookahead_prefetch_lifecycle() {
        let test_name = "/versorc_test_lookahead";
        let manager = NeuronResidenceManager::create_or_attach(Some(test_name), 4, 1024)
            .expect("Must create test SHM table");

        let orchestrator = LookaheadPrefetchOrchestrator::new(2, 4, 1024);
        let predicted_layer2 = vec![10, 11, 12];

        // Layer 0 starts -> prefetches layer 0 + 2 = 2
        let in_flight = orchestrator.on_layer_begin(0, &predicted_layer2, &manager);
        assert_eq!(in_flight, 3);
        assert_eq!(manager.get_state(2, 10), NEURON_STATE_DMA_IN_FLIGHT);

        // Layer 2 is ready -> commits in-flight to VRAM
        orchestrator.on_layer_ready(2, &predicted_layer2, &manager);
        assert_eq!(manager.get_state(2, 10), NEURON_STATE_VRAM_RESIDENT);

        // Layer 2 finishes -> releases unpinned (keep only neuron 10)
        orchestrator.on_layer_complete(2, &[10], &manager);
        assert_eq!(manager.get_state(2, 10), NEURON_STATE_VRAM_RESIDENT);
        assert_eq!(manager.get_state(2, 11), NEURON_STATE_HOST_RAM);

        unsafe {
            let c_name = CString::new(test_name).unwrap();
            libc::shm_unlink(c_name.as_ptr());
        }
    }

    #[test]
    fn test_strata_doorbell_protocol() {
        let test_name = "/versorc_test_doorbell";
        let manager = NeuronResidenceManager::create_or_attach(Some(test_name), 4, 1024)
            .expect("Must create test SHM table");

        // Initial state: no doorbell
        assert_eq!(manager.poll_doorbell(0), None);

        // GPU rings doorbell for Layer 2 with miss cluster IDs [10, 15, 23]
        let miss_clusters = vec![10, 15, 23];
        let seq = manager.ring_doorbell(2, &miss_clusters);
        assert_eq!(seq, 1);

        // CPU polls doorbell with last_seen_seq = 0
        let polled = manager.poll_doorbell(0);
        assert!(polled.is_some());
        let (layer, polled_misses, current_seq) = polled.unwrap();
        assert_eq!(layer, 2);
        assert_eq!(polled_misses, miss_clusters);
        assert_eq!(current_seq, 1);

        // CPU confirms processing
        assert!(!manager.is_doorbell_acked(seq));
        manager.ack_doorbell(seq);
        assert!(manager.is_doorbell_acked(seq));

        // Subsequent poll with current_seq returns None (no new event)
        assert_eq!(manager.poll_doorbell(seq), None);

        unsafe {
            let c_name = CString::new(test_name).unwrap();
            libc::shm_unlink(c_name.as_ptr());
        }
    }
}

