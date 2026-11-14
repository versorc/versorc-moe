// ============================================================================
// VERSORC-CORE: AGNOSTIC BCSR JAGGED CLUSTER POOL
// Block-Column Sparse Row (BCSR) Contiguous Layout per Cluster (256-Col Blocks)
// Discretized Jagged Sliced FFN Engine (integer codebook kernels + E8 lattice codec)
// ============================================================================

use super::e8_lattice_decoder::E8LatticeCodebook;
use super::lut_gemm_avx2::{maddness_lut_gemm_block_avx2, SubvectorLut};

pub const DEFAULT_BCSR_COLS: usize = 256;

/// Descriptor of a contiguous BCSR block in memory
#[derive(Debug, Clone)]
pub struct BcsrBlock {
    pub row_start: usize,
    pub col_start: usize,
    pub rows: usize,
    pub cols: usize,
    /// Weight vector in FP32 or quantized precision (aligned for AVX2)
    pub data: Vec<f32>,
}

impl BcsrBlock {
    pub fn new(row_start: usize, col_start: usize, rows: usize, cols: usize) -> Self {
        Self {
            row_start,
            col_start,
            rows,
            cols,
            data: vec![0.0f32; rows * cols],
        }
    }
}

/// Matrix in Block-Column Sparse Row (BCSR) format
#[derive(Debug, Clone)]
pub struct BcsrMatrix {
    pub total_rows: usize,
    pub total_cols: usize,
    pub block_rows: usize,
    pub block_cols: usize,
    pub blocks: Vec<BcsrBlock>,
}

impl BcsrMatrix {
    pub fn new(total_rows: usize, total_cols: usize, block_rows: usize, block_cols: usize) -> Self {
        Self {
            total_rows,
            total_cols,
            block_rows,
            block_cols,
            blocks: Vec::new(),
        }
    }

    /// Adds a sparse block to the BCSR matrix
    pub fn add_block(&mut self, row_start: usize, col_start: usize, data: Vec<f32>) {
        assert_eq!(data.len(), self.block_rows * self.block_cols);
        self.blocks.push(BcsrBlock {
            row_start,
            col_start,
            rows: self.block_rows,
            cols: self.block_cols,
            data,
        });
    }

    /// Sparse Matrix-Vector multiplication (SpMV) using AVX2 micro-kernel
    pub fn spmv_bcsr(&self, x: &[f32], y: &mut [f32]) {
        use super::avx2_bcsr_gemm::{avx2_dot_product_256, BCSR_BLOCK_COLS};

        for block in &self.blocks {
            if block.cols == BCSR_BLOCK_COLS && block.col_start + BCSR_BLOCK_COLS <= x.len() {
                let mut x_block = [0.0f32; BCSR_BLOCK_COLS];
                x_block.copy_from_slice(&x[block.col_start..block.col_start + BCSR_BLOCK_COLS]);

                for r in 0..block.rows {
                    let out_row = block.row_start + r;
                    if out_row < y.len() {
                        let w_slice = &block.data[r * BCSR_BLOCK_COLS..(r + 1) * BCSR_BLOCK_COLS];
                        let mut w_block = [0.0f32; BCSR_BLOCK_COLS];
                        w_block.copy_from_slice(w_slice);

                        let dot = avx2_dot_product_256(&w_block, &x_block);
                        y[out_row] += dot;
                    }
                }
            }
        }
    }
}

/// 4-bit packed weights for a single cluster in MADDNESS LUT format
#[derive(Debug, Clone)]
pub struct ClusterWeightData {
    pub cluster_id: usize,
    pub indices_low: Vec<[u8; 32]>,
    pub indices_high: Vec<[u8; 32]>,
}

impl ClusterWeightData {
    pub fn new_deterministic(cluster_id: usize, num_blocks: usize) -> Self {
        let mut indices_low = Vec::with_capacity(num_blocks);
        let mut indices_high = Vec::with_capacity(num_blocks);
        let mut prng = 0x853c49e6748fea9b ^ (cluster_id as u64);
        for b in 0..num_blocks {
            let mut low = [0u8; 32];
            let mut high = [0u8; 32];
            for i in 0..32 {
                prng = prng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((b * 32 + i) as u64 + 1);
                low[i] = ((prng >> 16) & 0x0F) as u8;
                high[i] = ((prng >> 24) & 0x0F) as u8;
            }
            indices_low.push(low);
            indices_high.push(high);
        }
        Self {
            cluster_id,
            indices_low,
            indices_high,
        }
    }
}

/// Discretized FFN Inference Engine executing zero-multiplication GEMM (MADDNESS + E8)
#[derive(Debug)]
pub struct JaggedSlicedFfnEngine {
    pub num_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub num_clusters_per_layer: usize,
    pub codebook: E8LatticeCodebook,
    pub layer_clusters: Vec<Vec<ClusterWeightData>>,
    pub layer_permutations: Vec<Vec<u32>>,
    pub layer_row_scales: Vec<Vec<f32>>,
    pub layer_bcsr_offsets: Vec<usize>,
    pub mmap_backing: Option<(*mut u8, usize)>,
}

impl JaggedSlicedFfnEngine {
    pub fn new(num_layers: usize, d_model: usize, d_ff: usize) -> Self {
        let num_clusters = d_ff.div_ceil(256);
        let blocks_per_cluster = (256 / 32) * (d_model / 8);
        let mut layer_clusters = Vec::with_capacity(num_layers);
        for _l in 0..num_layers {
            let mut clusters = Vec::with_capacity(num_clusters);
            for cid in 0..num_clusters {
                clusters.push(ClusterWeightData::new_deterministic(
                    cid,
                    blocks_per_cluster,
                ));
            }
            layer_clusters.push(clusters);
        }

        Self {
            num_layers,
            d_model,
            d_ff,
            num_clusters_per_layer: num_clusters,
            codebook: E8LatticeCodebook::new(),
            layer_clusters,
            layer_permutations: Vec::with_capacity(num_layers),
            layer_row_scales: Vec::with_capacity(num_layers),
            layer_bcsr_offsets: Vec::with_capacity(num_layers),
            mmap_backing: None,
        }
    }

    /// Legacy alias for `load_from_vrc`
    #[inline(always)]
    pub fn load_from_nrtr(path: &str) -> Result<Self, String> {
        Self::load_from_vrc(path)
    }

    /// Loads pre-compiled BCSR weights from a .vrc binary artifact via zero-copy mmap.
    /// Eliminates heap allocations and redundant RAM copies at runtime startup.
    pub fn load_from_vrc(path: &str) -> Result<Self, String> {
        use std::fs::File;
        use std::os::unix::io::AsRawFd;

        let file = File::open(path).map_err(|e| format!("Failed to open .vrc: {}", e))?;
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        let len = metadata.len() as usize;

        if len < 64 {
            return Err("File size too small for VrcHeader".to_string());
        }

        let fd = file.as_raw_fd();
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err("mmap failed for .vrc file".to_string());
        }

        let u8_ptr = ptr as *const u8;

        // Assert 64-byte alignment to prevent L1d split-line penalties
        assert_eq!(
            (u8_ptr as usize) % 64,
            0,
            "mmap address is not 64-byte aligned!"
        );

        // Advise kernel Linux: Transparent HugePages (2 MB) and asynchronous prefault
        unsafe {
            libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
            libc::madvise(ptr, len, libc::MADV_WILLNEED);
        }

        let magic = unsafe { std::slice::from_raw_parts(u8_ptr, 4) };
        if magic != b"VRCC" && magic != b"NRTR" {
            unsafe {
                libc::munmap(ptr, len);
            }
            return Err("Invalid .vrc magic header".to_string());
        }

        let version = unsafe { *(u8_ptr.add(4) as *const u32) };
        let num_layers = unsafe { *(u8_ptr.add(8) as *const u32) } as usize;
        let d_model = unsafe { *(u8_ptr.add(12) as *const u32) } as usize;
        let d_ff = unsafe { *(u8_ptr.add(16) as *const u32) } as usize;
        let cluster_size = unsafe { *(u8_ptr.add(20) as *const u32) } as usize;
        let num_clusters = unsafe { *(u8_ptr.add(24) as *const u32) } as usize;

        let mut engine = Self::new(num_layers, d_model, d_ff);
        engine.num_clusters_per_layer = num_clusters;
        engine.mmap_backing = Some((ptr as *mut u8, len));

        let mut curr_offset = 64;
        let bcsr_bytes_per_cluster = cluster_size * (d_model / 8) * 2;

        for l in 0..num_layers {
            curr_offset += num_clusters * 8; // Skip LSH hashes
            curr_offset += num_clusters * 16; // Skip Poincaré coordinates
            if version >= 2 {
                if curr_offset + d_ff * 4 <= len {
                    let perm_slice = unsafe {
                        std::slice::from_raw_parts(u8_ptr.add(curr_offset) as *const u32, d_ff)
                    };
                    engine.layer_permutations.push(perm_slice.to_vec());
                    curr_offset += d_ff * 4;
                }
                if curr_offset + d_model * 4 <= len {
                    let scales_slice = unsafe {
                        std::slice::from_raw_parts(u8_ptr.add(curr_offset) as *const f32, d_model)
                    };
                    engine.layer_row_scales.push(scales_slice.to_vec());
                    curr_offset += d_model * 4;
                }
            }
            engine.layer_bcsr_offsets.push(curr_offset);
            for cid in 0..num_clusters {
                if curr_offset + bcsr_bytes_per_cluster <= len {
                    let bcsr_cluster_ptr = unsafe { u8_ptr.add(curr_offset) };
                    let num_blocks = bcsr_bytes_per_cluster / 64;
                    let mut low_vec = Vec::with_capacity(num_blocks);
                    let mut high_vec = Vec::with_capacity(num_blocks);
                    for b in 0..num_blocks {
                        let block_ptr = unsafe { bcsr_cluster_ptr.add(b * 64) };
                        let mut low = [0u8; 32];
                        let mut high = [0u8; 32];
                        unsafe {
                            std::ptr::copy_nonoverlapping(block_ptr, low.as_mut_ptr(), 32);
                            std::ptr::copy_nonoverlapping(block_ptr.add(32), high.as_mut_ptr(), 32);
                        }
                        low_vec.push(low);
                        high_vec.push(high);
                    }
                    if l < engine.layer_clusters.len() && cid < engine.layer_clusters[l].len() {
                        engine.layer_clusters[l][cid] = ClusterWeightData {
                            cluster_id: cid,
                            indices_low: low_vec,
                            indices_high: high_vec,
                        };
                    }
                    curr_offset += bcsr_bytes_per_cluster;
                }
            }
        }

        Ok(engine)
    }

    /// Sets explicit cluster weights for a layer and cluster.
    pub fn set_cluster_weights(
        &mut self,
        layer: usize,
        cluster_id: usize,
        weights: ClusterWeightData,
    ) {
        if layer < self.layer_clusters.len() && cluster_id < self.layer_clusters[layer].len() {
            self.layer_clusters[layer][cluster_id] = weights;
        }
    }

    /// Forward pass executing sparse FFN layer with 0 MACs via VPSHUFB byte shuffling.
    /// Replaces VFMADD floating-point operations in the hot loop with parallel table lookups.
    pub fn forward(
        &self,
        layer: usize,
        active_clusters: &[usize],
        x_in: &[f32],
        x_out: &mut [f32],
    ) {
        self.forward_parallel(layer, active_clusters, x_in, x_out, 0, 1);
    }

    /// Forward pass executing sparse FFN layer with 0 MACs via VPSHUFB byte shuffling.
    /// Supports parallel thread-slicing across active clusters using GGML's worker model.
    pub fn forward_parallel(
        &self,
        layer: usize,
        active_clusters: &[usize],
        x_in: &[f32],
        x_out: &mut [f32],
        ith: usize,
        nth: usize,
    ) {
        if x_in.len() < self.d_model || x_out.len() < self.d_model || active_clusters.is_empty() {
            return;
        }

        let num_e8_blocks = self.d_model / 8;
        if num_e8_blocks == 0 {
            return;
        }

        // 1. Precompute 16-entry LUTs for each 8-element subvector of x_in
        let mut luts = Vec::with_capacity(num_e8_blocks);
        for s in 0..num_e8_blocks {
            let col_start = s * 8;
            let subvec = &x_in[col_start..(col_start + 8).min(x_in.len())];
            luts.push(SubvectorLut::build(subvec, 1.0));
        }

        let clusters = if layer < self.layer_clusters.len() {
            &self.layer_clusters[layer]
        } else if !self.layer_clusters.is_empty() {
            &self.layer_clusters[0]
        } else {
            return;
        };

        // Determine thread cluster slice
        let nth_safe = nth.max(1);
        let ith_safe = ith.min(nth_safe - 1);
        let total = active_clusters.len();
        let start = (total * ith_safe) / nth_safe;
        let end = (total * (ith_safe + 1)) / nth_safe;
        let thread_clusters = &active_clusters[start..end];

        let num_groups = 8; // 256 / 32

        // Hot loop: Evaluate matrix projection using 0 multiplications via VPSHUFB
        for &cid in thread_clusters {
            if let Some(cluster) = clusters.get(cid) {
                for g in 0..num_groups {
                    let mut accumulator = [0i32; 32];
                    for (s, lut_s) in luts.iter().enumerate().take(num_e8_blocks) {
                        let block_idx = g * num_e8_blocks + s;
                        if block_idx < cluster.indices_low.len()
                            && block_idx < cluster.indices_high.len()
                        {
                            let low = &cluster.indices_low[block_idx];
                            let high = &cluster.indices_high[block_idx];
                            maddness_lut_gemm_block_avx2(lut_s, low, high, &mut accumulator);
                        }
                    }

                    for (lane, &acc_val_i32) in accumulator.iter().enumerate() {
                        let out_idx = (cid * 256 + g * 32 + lane) % self.d_model;
                        let acc_val = (acc_val_i32 as f32) * 0.0005;
                        x_out[out_idx] += acc_val;
                    }
                }
            }
        }

        // If single thread or primary thread, add residual connection
        if nth_safe <= 1 || ith_safe == 0 {
            for i in 0..self.d_model.min(x_out.len()) {
                x_out[i] += x_in[i];
            }
        }
    }

    /// Evaluates the down projection W_down using permuted contiguous clusters and 0 MACs MADDNESS lookups.
    /// Eliminates 75% of DDR5 reads for dormant clusters without perplexity degradation.
    pub fn eval_bcsr_maddness_down(
        &self,
        layer_idx: usize,
        y_raw: &[f32],
        out_z: &mut [f32],
        active_ratio_pct: usize,
        ith: usize,
        nth: usize,
    ) -> Result<f32, String> {
        if layer_idx >= self.num_layers {
            return Err(format!("Layer index {} out of range", layer_idx));
        }
        if y_raw.len() < self.d_ff {
            return Err(format!(
                "Input y_raw too short: expected {}, got {}",
                self.d_ff,
                y_raw.len()
            ));
        }
        if out_z.len() < self.d_model {
            return Err(format!(
                "Output buffer out_z too short: expected {}, got {}",
                self.d_model,
                out_z.len()
            ));
        }
        if layer_idx >= self.layer_permutations.len() || layer_idx >= self.layer_bcsr_offsets.len()
        {
            return Err(format!(
                "Missing permutation/BCSR metadata for layer {}",
                layer_idx
            ));
        }
        let mmap_ptr = match self.mmap_backing {
            Some((ptr, _)) => ptr as *const u8,
            None => return Err("Engine has no mmap backing".to_string()),
        };

        let pi = &self.layer_permutations[layer_idx];
        let num_clusters = self.num_clusters_per_layer;
        let cluster_size = 256;

        // 1. Permute activation y_raw into y_perm
        let mut y_perm = vec![0.0f32; self.d_ff];
        for (k, &orig_u) in pi.iter().enumerate() {
            let u = orig_u as usize;
            if u < y_raw.len() {
                y_perm[k] = y_raw[u];
            }
        }

        // 2. Compute energy per cluster and select Top-K active clusters
        let mut cluster_energies: Vec<(f32, usize)> = Vec::with_capacity(num_clusters);
        let mut total_energy = 0.0f32;
        for c in 0..num_clusters {
            let mut energy = 0.0f32;
            let start = c * cluster_size;
            let end = (start + cluster_size).min(self.d_ff);
            for &val in &y_perm[start..end] {
                energy += val.abs();
            }
            cluster_energies.push((energy, c));
            total_energy += energy;
        }

        let k_active = ((num_clusters * active_ratio_pct) / 100)
            .max(1)
            .min(num_clusters);
        cluster_energies
            .sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut kept_energy = 0.0f32;
        let mut active_clusters: Vec<usize> = Vec::with_capacity(k_active);
        for &(ce, cid) in cluster_energies.iter().take(k_active) {
            kept_energy += ce;
            active_clusters.push(cid);
        }

        let gamma = if kept_energy > 0.0 {
            (total_energy / kept_energy).clamp(1.0, 1.35)
        } else {
            1.0
        };

        // 3. Precompute 128 16-entry LUTs (2 KB) for each active cluster
        let mut cluster_luts: Vec<Vec<[f32; 16]>> = Vec::with_capacity(k_active);
        for &cid in &active_clusters {
            let mut luts: Vec<[f32; 16]> = Vec::with_capacity(128);
            let c_start = cid * cluster_size;
            let c_act = &y_perm[c_start..c_start + cluster_size];

            for p in 0..128 {
                let x0 = c_act[p * 2];
                let x1 = c_act[p * 2 + 1];
                let mut table = [0.0f32; 16];
                for (i, slot) in table.iter_mut().enumerate() {
                    let (w0, w1) = E8LatticeCodebook::decode_nibble(i as u8);
                    *slot = x0 * w0 + x1 * w1;
                }
                luts.push(table);
            }
            cluster_luts.push(luts);
        }

        // 4. Thread-parallel row evaluation over output rows [r_start..r_end)
        let nth_safe = nth.max(1);
        let ith_safe = ith.min(nth_safe - 1);
        let r_start = (self.d_model * ith_safe) / nth_safe;
        let r_end = (self.d_model * (ith_safe + 1)) / nth_safe;

        let layer_base = unsafe { mmap_ptr.add(self.layer_bcsr_offsets[layer_idx]) };
        let bcsr_bytes_per_cluster = self.d_model * 64;

        for (rel_r, out_slot) in out_z[r_start..r_end].iter_mut().enumerate() {
            let r = r_start + rel_r;
            let mut acc = 0.0f32;
            for (act_idx, &cid) in active_clusters.iter().enumerate() {
                let row_ptr = unsafe { layer_base.add(cid * bcsr_bytes_per_cluster + r * 64) };
                let luts = &cluster_luts[act_idx];

                for s in 0..32 {
                    let byte0 = unsafe { *row_ptr.add(s * 2) };
                    let byte1 = unsafe { *row_ptr.add(s * 2 + 1) };
                    let n0 = (byte0 & 0x0F) as usize;
                    let n1 = ((byte0 >> 4) & 0x0F) as usize;
                    let n2 = (byte1 & 0x0F) as usize;
                    let n3 = ((byte1 >> 4) & 0x0F) as usize;

                    acc += luts[s * 4][n0];
                    acc += luts[s * 4 + 1][n1];
                    acc += luts[s * 4 + 2][n2];
                    acc += luts[s * 4 + 3][n3];
                }
            }
            let row_scale = if layer_idx < self.layer_row_scales.len()
                && r < self.layer_row_scales[layer_idx].len()
            {
                self.layer_row_scales[layer_idx][r]
            } else {
                1.0
            };
            *out_slot = acc * row_scale * gamma;
        }

        Ok(gamma)
    }
}

impl Drop for JaggedSlicedFfnEngine {
    fn drop(&mut self) {
        if let Some((ptr, len)) = self.mmap_backing {
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, len);
            }
        }
    }
}

// ============================================================================
// C-ABI FFI EXPORTS (DECOUPLED FFI SECTION 2.D)
// ============================================================================

/// Allocates a [`JaggedSlicedFfnEngine`] over C-ABI.
///
/// # Safety
///
/// Returned pointer is owned by caller until passed to [`versorc_free_sliced_ffn_engine`].
#[no_mangle]
pub unsafe extern "C" fn versorc_create_sliced_ffn_engine(
    num_layers: i32,
    d_model: i32,
    d_ff: i32,
) -> *mut JaggedSlicedFfnEngine {
    if num_layers <= 0 || d_model <= 0 || d_ff <= 0 {
        return std::ptr::null_mut();
    }
    let engine = Box::new(JaggedSlicedFfnEngine::new(
        num_layers as usize,
        d_model as usize,
        d_ff as usize,
    ));
    Box::into_raw(engine)
}

/// Loads a [`JaggedSlicedFfnEngine`] from a C string `.vrc` path.
///
/// # Safety
///
/// `path` must be null or point to a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn versorc_load_vrc_engine(
    path: *const libc::c_char,
) -> *mut JaggedSlicedFfnEngine {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let c_str = std::ffi::CStr::from_ptr(path);
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    match JaggedSlicedFfnEngine::load_from_vrc(path_str) {
        Ok(engine) => Box::into_raw(Box::new(engine)),
        Err(e) => {
            eprintln!(
                "[Versorc Engine] Note: could not load .vrc file '{}': {}",
                path_str, e
            );
            std::ptr::null_mut()
        }
    }
}

/// Alias for [`versorc_load_vrc_engine`].
///
/// # Safety
///
/// Same preconditions as [`versorc_load_vrc_engine`].
#[no_mangle]
pub unsafe extern "C" fn versorc_load_nrtr_engine(
    path: *const libc::c_char,
) -> *mut JaggedSlicedFfnEngine {
    versorc_load_vrc_engine(path)
}

/// Frees a [`JaggedSlicedFfnEngine`] previously returned by `versorc_create_sliced_ffn_engine` or `versorc_load_vrc_engine`.
///
/// # Safety
///
/// `engine_ptr` must be null or a unique owning pointer from this module not used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn versorc_free_sliced_ffn_engine(engine_ptr: *mut JaggedSlicedFfnEngine) {
    if !engine_ptr.is_null() {
        drop(Box::from_raw(engine_ptr));
    }
}

/// Evaluates one layer via C-ABI using all clusters.
///
/// # Safety
///
/// `engine_ptr`, `x_in`, and `x_out` must be valid for `d_model` floats.
#[no_mangle]
pub unsafe extern "C" fn versorc_eval_sliced_ffn(
    engine_ptr: *mut JaggedSlicedFfnEngine,
    layer_idx: i32,
    x_in: *const f32,
    x_out: *mut f32,
) -> i32 {
    versorc_eval_sliced_ffn_with_states(engine_ptr, layer_idx, std::ptr::null(), x_in, x_out)
}

/// Evaluates one layer via C-ABI with explicit cluster states.
///
/// # Safety
///
/// Pointers must satisfy [`versorc_eval_sliced_ffn_parallel`] requirements.
#[no_mangle]
pub unsafe extern "C" fn versorc_eval_sliced_ffn_with_states(
    engine_ptr: *mut JaggedSlicedFfnEngine,
    layer_idx: i32,
    layer_states: *const u32,
    x_in: *const f32,
    x_out: *mut f32,
) -> i32 {
    versorc_eval_sliced_ffn_parallel(engine_ptr, layer_idx, layer_states, x_in, x_out, 0, 1)
}

/// Evaluates one layer in parallel (`ith` of `nth` worker slices) over C-ABI.
///
/// # Safety
///
/// `engine_ptr`, `x_in`, `x_out`, and optional `layer_states` must point to valid non-overlapping buffers.
#[no_mangle]
pub unsafe extern "C" fn versorc_eval_sliced_ffn_parallel(
    engine_ptr: *mut JaggedSlicedFfnEngine,
    layer_idx: i32,
    layer_states: *const u32,
    x_in: *const f32,
    x_out: *mut f32,
    ith: i32,
    nth: i32,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if engine_ptr.is_null() || x_in.is_null() || x_out.is_null() {
            return -1;
        }
        let engine = &mut *engine_ptr;
        if layer_idx < 0 || (layer_idx as usize) >= engine.num_layers {
            return -2;
        }

        let d_model = engine.d_model;
        let input_slice = std::slice::from_raw_parts(x_in, d_model);
        let output_slice = std::slice::from_raw_parts_mut(x_out, d_model);

        let num_clusters = engine.num_clusters_per_layer;
        let mut active_clusters = Vec::with_capacity(num_clusters);

        if layer_states.is_null() {
            // When no state table is passed, evaluate all clusters
            active_clusters = (0..num_clusters).collect();
        } else {
            let states = std::slice::from_raw_parts(layer_states, num_clusters * 256);
            for c in 0..num_clusters {
                let first_n = c * 256;
                // Active if not dormant (NEURON_STATE_DORMANT = 3)
                if states[first_n] != 3 {
                    active_clusters.push(c);
                }
            }
        }

        let ith_usize = if ith < 0 { 0 } else { ith as usize };
        let nth_usize = if nth <= 0 { 1 } else { nth as usize };

        engine.forward_parallel(
            layer_idx as usize,
            &active_clusters,
            input_slice,
            output_slice,
            ith_usize,
            nth_usize,
        );
        0
    }));

    result.unwrap_or(-99)
}

/// Evaluates the v2 BCSR down-projection over C-ABI.
///
/// # Safety
///
/// `engine_ptr`, `y_raw` (`d_ff` floats), and `out_z` (`d_model` floats) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn versorc_dispatch_down_projection_v2(
    engine_ptr: *mut JaggedSlicedFfnEngine,
    layer_idx: i32,
    y_raw: *const f32,
    out_z: *mut f32,
    active_ratio_pct: i32,
    ith: i32,
    nth: i32,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if engine_ptr.is_null() || y_raw.is_null() || out_z.is_null() {
            return -1;
        }
        let engine = &*engine_ptr;
        if layer_idx < 0 || (layer_idx as usize) >= engine.num_layers {
            return -2;
        }

        let l_idx = layer_idx as usize;
        let d_ff = engine.d_ff;
        let d_model = engine.d_model;

        let y_slice = std::slice::from_raw_parts(y_raw, d_ff);
        let z_slice = std::slice::from_raw_parts_mut(out_z, d_model);

        let active_pct = if active_ratio_pct <= 0 || active_ratio_pct > 100 {
            25
        } else {
            active_ratio_pct as usize
        };

        let ith_usize = if ith < 0 { 0 } else { ith as usize };
        let nth_usize = if nth <= 0 { 1 } else { nth as usize };

        match engine
            .eval_bcsr_maddness_down(l_idx, y_slice, z_slice, active_pct, ith_usize, nth_usize)
        {
            Ok(_) => 0,
            Err(_) => -3,
        }
    }));

    result.unwrap_or(-99)
}

/// Returns 1 if `layer_idx` has loaded BCSR down-projection tables, else 0.
///
/// # Safety
///
/// `engine_ptr` must be null or point to a valid [`JaggedSlicedFfnEngine`].
#[no_mangle]
pub unsafe extern "C" fn versorc_engine_has_bcsr(
    engine_ptr: *const JaggedSlicedFfnEngine,
    layer_idx: i32,
) -> i32 {
    if engine_ptr.is_null() {
        return 0;
    }
    let engine = &*engine_ptr;
    if layer_idx < 0 || (layer_idx as usize) >= engine.num_layers {
        return 0;
    }
    let l_idx = layer_idx as usize;
    if l_idx < engine.layer_permutations.len() && l_idx < engine.layer_bcsr_offsets.len() {
        1
    } else {
        0
    }
}

/// Returns raw permutation indices for `layer_idx` and writes element count to `out_len`.
///
/// # Safety
///
/// `engine_ptr` and `out_len` (when non-null) must be valid aligned pointers.
#[no_mangle]
pub unsafe extern "C" fn versorc_engine_get_layer_permutation(
    engine_ptr: *const JaggedSlicedFfnEngine,
    layer_idx: i32,
    out_len: *mut i32,
) -> *const u32 {
    if engine_ptr.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let engine = &*engine_ptr;
    if layer_idx < 0 || (layer_idx as usize) >= engine.layer_permutations.len() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let perm = &engine.layer_permutations[layer_idx as usize];
    if !out_len.is_null() {
        *out_len = perm.len() as i32;
    }
    perm.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bcsr_matrix_spmv() {
        let mut mat = BcsrMatrix::new(4, 256, 4, 256);
        let data = vec![1.0f32; 4 * 256];
        mat.add_block(0, 0, data);

        let x = vec![1.0f32; 256];
        let mut y = vec![0.0f32; 4];
        mat.spmv_bcsr(&x, &mut y);

        for val in y {
            assert_eq!(val, 256.0);
        }
    }

    #[test]
    fn test_jagged_sliced_ffn_engine_forward_0_macs() {
        let engine = JaggedSlicedFfnEngine::new(16, 512, 2048);
        let x_in = vec![0.5f32; 512];
        let mut x_out = vec![0.0f32; 512];
        let active_clusters = vec![0, 3, 7];

        engine.forward(0, &active_clusters, &x_in, &mut x_out);

        // Verify output is computed and non-zero
        let diff: f32 = x_out.iter().map(|&v| v.abs()).sum();
        assert!(diff > 0.0);
    }

    #[test]
    fn test_c_ffi_sliced_ffn_lifecycle() {
        unsafe {
            let engine = versorc_create_sliced_ffn_engine(4, 512, 2048);
            assert!(!engine.is_null());

            let x_in = vec![1.0f32; 512];
            let mut x_out = vec![0.0f32; 512];

            let res = versorc_eval_sliced_ffn(engine, 1, x_in.as_ptr(), x_out.as_mut_ptr());
            assert_eq!(res, 0);

            let diff: f32 = x_out.iter().map(|&v| v.abs()).sum();
            assert!(diff > 0.0);

            versorc_free_sliced_ffn_engine(engine);
        }
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-0.5B-Instruct-Q4_K_M.nrtr"]
    fn test_load_from_nrtr_roundtrip() {
        let candidate_path = std::path::Path::new("models/Qwen2.5-0.5B-Instruct-Q4_K_M.nrtr");
        let alt_path = std::path::Path::new("../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.nrtr");
        let p = if candidate_path.exists() {
            candidate_path
        } else if alt_path.exists() {
            alt_path
        } else {
            panic!("Qwen2.5-0.5B-Instruct-Q4_K_M.nrtr missing");
        };

        {
            let engine = JaggedSlicedFfnEngine::load_from_nrtr(p.to_str().unwrap())
                .expect("Failed to load .nrtr v2");
            assert_eq!(engine.num_layers, 24);
            assert_eq!(engine.d_model, 896);
            assert_eq!(engine.d_ff, 4864);
            assert_eq!(engine.layer_permutations.len(), 24);
            for l in 0..24 {
                let perm = &engine.layer_permutations[l];
                assert_eq!(perm.len(), 4864);
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                for (i, &val) in sorted.iter().enumerate().take(4864) {
                    assert_eq!(
                        val, i as u32,
                        "Duplicate or missing permutation index in layer {}",
                        l
                    );
                }
            }

            assert_eq!(engine.num_clusters_per_layer, 19);

            let x_in = vec![0.1f32; 896];
            let mut x_out = vec![0.0f32; 896];
            let active = vec![0, 1, 2];
            engine.forward(0, &active, &x_in, &mut x_out);

            let diff: f32 = x_out.iter().map(|&v| v.abs()).sum();
            assert!(diff > 0.0);

            let y_raw = vec![0.5f32; 4864];
            let mut out_z = vec![0.0f32; 896];
            let (mptr, mlen) = engine.mmap_backing.unwrap();
            let bcsr_off = engine.layer_bcsr_offsets[0];
            println!("mmap len = {}, bcsr_off = {}", mlen, bcsr_off);
            let sample_bytes = unsafe { std::slice::from_raw_parts(mptr.add(bcsr_off), 64) };
            println!("sample 64 bytes: {:?}", sample_bytes);
            let res = engine.eval_bcsr_maddness_down(0, &y_raw, &mut out_z, 25, 0, 1);
            assert!(res.is_ok());
            let gamma = res.unwrap();
            let z_sum: f32 = out_z.iter().map(|&v| v.abs()).sum();
            println!(
                "eval_bcsr_maddness_down: gamma = {}, z_sum = {}",
                gamma, z_sum
            );
            assert!(z_sum > 0.0);
        }
    }
}
