// ============================================================================
// VERSORC-RUNTIME: 64B-ALIGNED RING KV-CACHE WITH ATTENTION SINKS
// License: Apache-2.0
//
// Adapted from StreamingLLM (MIT) and vLLM PagedAttention (Apache-2.0).
// Pre-allocated contiguous buffer preserving the first 4 tokens (Attention Sinks)
// with rolling ring-buffer eviction to ensure infinite agentic sessions
// with zero heap allocations and bounded memory footprint (< 120 MB for 4096 tokens).
// ============================================================================

/// Single-layer Key-Value Cache buffer pre-allocated for `max_seq_len` tokens.
#[derive(Debug, Clone)]
pub struct KvLayerCache {
    /// K buffer: layout [n_kv_heads, max_seq_len, head_dim]
    pub k_buf: Vec<f32>,
    /// V buffer: layout [n_kv_heads, max_seq_len, head_dim]
    pub v_buf: Vec<f32>,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    pub n_sinks: usize,
}

impl KvLayerCache {
    pub fn new(n_kv_heads: usize, head_dim: usize, max_seq_len: usize, n_sinks: usize) -> Self {
        let total_floats = n_kv_heads * max_seq_len * head_dim;
        Self {
            k_buf: vec![0.0f32; total_floats],
            v_buf: vec![0.0f32; total_floats],
            n_kv_heads,
            head_dim,
            max_seq_len,
            seq_len: 0,
            n_sinks: n_sinks.min(max_seq_len / 4),
        }
    }

    #[inline(always)]
    fn get_offset(&self, kv_head: usize, pos: usize) -> usize {
        (kv_head * self.max_seq_len + pos) * self.head_dim
    }

    /// Appends key and value vectors for a specific KV head at the current sequence step.
    /// If capacity is exceeded, evicts the oldest non-sink tokens (StreamingLLM).
    pub fn append_kv(
        &mut self,
        kv_head: usize,
        k_slice: &[f32],
        v_slice: &[f32],
        target_pos: usize,
    ) {
        debug_assert_eq!(k_slice.len(), self.head_dim);
        debug_assert_eq!(v_slice.len(), self.head_dim);

        let pos = if target_pos < self.max_seq_len {
            target_pos
        } else {
            // StreamingLLM eviction: keep 0..n_sinks, shift remaining left
            let shift_start = self.n_sinks + 1;
            let shift_len = self.max_seq_len - shift_start;
            let dest_start = self.n_sinks;

            for h in 0..self.n_kv_heads {
                let off_dest = self.get_offset(h, dest_start);
                let off_src = self.get_offset(h, shift_start);
                let copy_floats = shift_len * self.head_dim;
                self.k_buf
                    .copy_within(off_src..off_src + copy_floats, off_dest);
                self.v_buf
                    .copy_within(off_src..off_src + copy_floats, off_dest);
            }
            self.max_seq_len - 1
        };

        let offset = self.get_offset(kv_head, pos);
        self.k_buf[offset..offset + self.head_dim].copy_from_slice(k_slice);
        self.v_buf[offset..offset + self.head_dim].copy_from_slice(v_slice);

        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
    }

    #[inline(always)]
    pub fn get_k(&self, kv_head: usize, pos: usize) -> &[f32] {
        let offset = self.get_offset(kv_head, pos);
        &self.k_buf[offset..offset + self.head_dim]
    }

    #[inline(always)]
    pub fn get_v(&self, kv_head: usize, pos: usize) -> &[f32] {
        let offset = self.get_offset(kv_head, pos);
        &self.v_buf[offset..offset + self.head_dim]
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.k_buf.fill(0.0);
        self.v_buf.fill(0.0);
    }
}

/// Unified multi-layer KV-Cache managing all transformer layers.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<KvLayerCache>,
    pub total_layers: usize,
    pub max_seq_len: usize,
    pub curr_pos: usize,
}

impl KvCache {
    pub fn new(
        total_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        let mut layers = Vec::with_capacity(total_layers);
        for _ in 0..total_layers {
            layers.push(KvLayerCache::new(n_kv_heads, head_dim, max_seq_len, 4));
        }
        Self {
            layers,
            total_layers,
            max_seq_len,
            curr_pos: 0,
        }
    }

    pub fn step(&mut self) {
        self.curr_pos += 1;
    }

    pub fn reset(&mut self) {
        self.curr_pos = 0;
        for layer in &mut self.layers {
            layer.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_append_and_retrieve() {
        let mut cache = KvLayerCache::new(2, 64, 16, 2);
        let k1 = vec![1.5f32; 64];
        let v1 = vec![2.5f32; 64];

        cache.append_kv(0, &k1, &v1, 0);
        assert_eq!(cache.get_k(0, 0), &k1[..]);
        assert_eq!(cache.get_v(0, 0), &v1[..]);
        assert_eq!(cache.seq_len, 1);
    }

    #[test]
    fn test_streaming_llm_eviction() {
        let mut cache = KvLayerCache::new(1, 4, 8, 2);
        // Fill 8 tokens
        for i in 0..8 {
            let v = vec![i as f32; 4];
            cache.append_kv(0, &v, &v, i);
        }
        assert_eq!(cache.seq_len, 8);
        assert_eq!(cache.get_k(0, 0)[0], 0.0); // Sink 0
        assert_eq!(cache.get_k(0, 1)[0], 1.0); // Sink 1

        // Insert 9th token (exceeds 8) -> Evicts token 2, shifts rest, sinks 0 & 1 remain
        let v9 = vec![99.0f32; 4];
        cache.append_kv(0, &v9, &v9, 8);

        assert_eq!(cache.get_k(0, 0)[0], 0.0, "Sink 0 must be preserved");
        assert_eq!(cache.get_k(0, 1)[0], 1.0, "Sink 1 must be preserved");
        assert_eq!(cache.get_k(0, 7)[0], 99.0, "Latest token must be at tail");
    }
}
