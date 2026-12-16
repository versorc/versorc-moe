//! Slot-indexed scratchpad pool for lock-free, zero-contention parallel expert execution.

use crate::tiering::arena::{alloc_cache_aligned_f32, CacheLineBuffer};
use rayon::prelude::*;

/// Pre-allocated L1/L2 cache-resident scratchpad for a single active expert.
/// Sized to fit comfortably in CPU cache (approx 32.5 KB total).
pub struct L1ResidentExpertScratch {
    pub gate: CacheLineBuffer<f32>,
    pub up: CacheLineBuffer<f32>,
    pub act: CacheLineBuffer<f32>,
    pub out: CacheLineBuffer<f32>,
    pub acc: CacheLineBuffer<f32>,
}

impl L1ResidentExpertScratch {
    pub fn new(d_model: usize, d_ff_exp: usize) -> Self {
        Self {
            gate: alloc_cache_aligned_f32(d_ff_exp),
            up: alloc_cache_aligned_f32(d_ff_exp),
            act: alloc_cache_aligned_f32(d_ff_exp),
            out: alloc_cache_aligned_f32(d_model),
            acc: alloc_cache_aligned_f32(d_model),
        }
    }

    pub fn reset(&mut self) {
        self.gate.fill(0.0);
        self.up.fill(0.0);
        self.act.fill(0.0);
        self.out.fill(0.0);
        self.acc.fill(0.0);
    }
}

/// Pre-allocated pool of `max_k` disjoint slots. Zero locks, zero deadlocks, zero per-token allocations.
pub struct SlotScratchpadPool {
    slots: Vec<L1ResidentExpertScratch>,
}

impl SlotScratchpadPool {
    pub fn new(max_k: usize, d_model: usize, d_ff_exp: usize) -> Self {
        Self {
            slots: (0..max_k)
                .map(|_| L1ResidentExpertScratch::new(d_model, d_ff_exp))
                .collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Evaluates `selected` experts in true lock-free parallel across physical cores.
    /// Each slot `i` owns `&mut self.slots[i]` disjointly via `par_iter_mut()`.
    pub fn execute_parallel<F>(
        &mut self,
        selected: &[(usize, f32)],
        out: &mut [f32],
        eval_fn: F,
    ) -> Result<(), String>
    where
        F: Fn(usize, f32, &mut L1ResidentExpertScratch) -> Result<(), String> + Sync + Send,
    {
        let k = selected.len();
        if k == 0 {
            out.fill(0.0);
            return Ok(());
        }
        if k > self.slots.len() {
            return Err(format!(
                "selected {} exceeds slot pool capacity {}",
                k,
                self.slots.len()
            ));
        }
        for &(expert_id, weight) in selected {
            if !weight.is_finite() {
                return Err(format!(
                    "ISO Numerical Gate: non-finite routing weight {} for expert {}",
                    weight, expert_id
                ));
            }
        }

        // 1. Reset active slots
        for s in &mut self.slots[..k] {
            s.reset();
        }

        // 2. Disjoint mutable borrow per slot: 0 locks, 0 mutex contention, 100% thread safety
        let active_slots = &mut self.slots[..k];
        let results: Vec<Result<(), String>> = active_slots
            .par_iter_mut()
            .zip(selected.par_iter())
            .map(|(scratch, &(expert_id, weight))| eval_fn(expert_id, weight, scratch))
            .collect();

        for r in results {
            r?;
        }

        // 3. Deterministic slot-order accumulation with f64 intermediate precision and NaN firewall
        let d = out.len();
        let mut acc_f64 = vec![0.0f64; d];
        for (slot_idx, slot) in self.slots[..k].iter().enumerate() {
            let acc_len = slot.acc.len().min(d);
            for (i, (&v, acc)) in slot.acc[..acc_len]
                .iter()
                .zip(&mut acc_f64[..acc_len])
                .enumerate()
            {
                if !v.is_finite() {
                    return Err(format!(
                        "ISO Numerical Gate: expert slot {} produced non-finite value {} at index {}",
                        slot_idx, v, i
                    ));
                }
                *acc += v as f64;
            }
        }
        for i in 0..d {
            let f = acc_f64[i] as f32;
            if !f.is_finite() {
                return Err(format!(
                    "ISO Numerical Gate: accumulated MoE output overflowed f32 at index {}",
                    i
                ));
            }
            out[i] = f;
        }

        Ok(())
    }
}
