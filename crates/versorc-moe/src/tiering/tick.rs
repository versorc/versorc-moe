//! Universal Tick synchronization coordinator and stage sinks.

use crate::tiering::cooling::MemoryTier;
use crate::tiering::id::{BlockDescriptor, BlockId};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchTicket(pub u64);

#[derive(Debug)]
pub enum TierError {
    BudgetExceeded {
        tier: MemoryTier,
        requested: u64,
        available: u64,
    },
    DigestMismatch {
        id: BlockId,
    },
    DeviceFault(String),
    NumericalFault(String),
    PeerTimeout {
        peer: BackendId,
        elapsed: Duration,
    },
}

/// Unified contract for all tier computational backends.
pub trait TierBackend: Send + Sync {
    fn id(&self) -> BackendId;
    fn tier(&self) -> MemoryTier;
    fn load_verified(&mut self, desc: &BlockDescriptor, raw: &[u8]) -> Result<(), TierError>;
    fn evict(&mut self, id: BlockId) -> Result<(), TierError>;
    fn prefetch_async(&self, ids: &[BlockId]);
    fn submit_batch(
        &self,
        x: &[f32],
        items: &[(BlockId, f32)],
    ) -> Result<DispatchTicket, TierError>;
    fn wait_and_accumulate(&self, ticket: DispatchTicket, out: &mut [f32])
        -> Result<(), TierError>;

    /// Waits for completion bounded by an ISO 26262 watchdog deadline.
    fn wait_and_accumulate_deadline(
        &self,
        ticket: DispatchTicket,
        out: &mut [f32],
        _deadline: Duration,
    ) -> Result<(), TierError> {
        self.wait_and_accumulate(ticket, out)
    }
}

/// Telemetry emitted at the conclusion of every Universal Tick.
#[derive(Debug, Clone)]
pub struct UniversalTickMetrics {
    pub tick_index: u64,
    pub stage_id: u16,
    pub pacing_tier: MemoryTier,
    pub elapsed: Duration,
    pub tier_participations: [u16; 5],
}

/// Architecture-agnostic sink for LLM tokens, SSM states, or Diffusion steps.
pub trait UniversalStageSink {
    fn on_stage_tick(&mut self, _stage: u16, _hidden: &[f32], _metrics: &UniversalTickMetrics) {}
    fn on_sequence_step(&mut self, final_state: &[f32], total_step_time: Duration);
}

/// Default in-memory sink for testing and inspection.
#[derive(Default)]
pub struct InMemoryStageSink {
    pub last_stage: u16,
    pub stage_ticks: Vec<(u16, UniversalTickMetrics)>,
    pub final_states: Vec<Vec<f32>>,
}

impl UniversalStageSink for InMemoryStageSink {
    fn on_stage_tick(&mut self, stage: u16, _hidden: &[f32], metrics: &UniversalTickMetrics) {
        self.last_stage = stage;
        self.stage_ticks.push((stage, metrics.clone()));
    }

    fn on_sequence_step(&mut self, final_state: &[f32], _total_step_time: Duration) {
        self.final_states.push(final_state.to_vec());
    }
}

pub struct UniversalTickCoordinator {
    tick_counter: u64,
    backends: BTreeMap<BackendId, Box<dyn TierBackend>>,
    scratch_buffers: Vec<Vec<f32>>,
    pub horizon: Option<crate::tiering::compiler_router::DynamicTickHorizon>,
    pub watchdog_multiplier: f64,
}

impl UniversalTickCoordinator {
    pub fn new(backends: BTreeMap<BackendId, Box<dyn TierBackend>>, d_model: usize) -> Self {
        let n = backends.len().max(1);
        Self {
            tick_counter: 0,
            backends,
            scratch_buffers: (0..n).map(|_| vec![0.0f32; d_model]).collect(),
            horizon: None,
            watchdog_multiplier: 2.0, // Default 2x stage latency cutoff
        }
    }

    pub fn with_horizon(mut self, horizon: crate::tiering::compiler_router::DynamicTickHorizon) -> Self {
        self.horizon = Some(horizon);
        self
    }

    pub fn with_watchdog_multiplier(mut self, multiplier: f64) -> Self {
        self.watchdog_multiplier = multiplier.max(1.0);
        self
    }

    pub fn tick_counter(&self) -> u64 {
        self.tick_counter
    }

    pub fn execute_universal_tick(
        &mut self,
        stage_id: u16,
        x: &[f32],
        routed: &[(BlockId, f32, BackendId)],
        lookahead_next_stage: &[(BackendId, Vec<BlockId>)],
        out: &mut [f32],
        sink: &mut dyn UniversalStageSink,
    ) -> Result<UniversalTickMetrics, TierError> {
        let t0 = Instant::now();
        self.tick_counter += 1;

        // ISO Numerical Sanitization Gate (Input)
        if x.iter().any(|v| !v.is_finite()) {
            return Err(TierError::NumericalFault(
                "non-finite value detected in input vector x".into(),
            ));
        }

        // Ensure we have enough scratch buffers if backends changed
        if self.scratch_buffers.len() < self.backends.len() {
            let d_model = out.len();
            while self.scratch_buffers.len() < self.backends.len() {
                self.scratch_buffers.push(vec![0.0f32; d_model]);
            }
        }

        // 1. Group active units by BackendId (BTreeMap ensures deterministic reduction order)
        let mut by_backend: BTreeMap<BackendId, Vec<(BlockId, f32)>> = BTreeMap::new();
        let mut tier_counts = [0u16; 5];
        let mut pacing_tier = MemoryTier::VramHot;

        for &(block_id, weight, bid) in routed {
            if !weight.is_finite() {
                return Err(TierError::NumericalFault(format!(
                    "non-finite routing weight {} for block {:?}",
                    weight, block_id
                )));
            }
            let backend = self
                .backends
                .get(&bid)
                .ok_or_else(|| TierError::DeviceFault(format!("unregistered backend {:?}", bid)))?;
            let t = backend.tier();
            if t > pacing_tier {
                pacing_tier = t;
            }
            tier_counts[t as usize] += 1;
            by_backend.entry(bid).or_default().push((block_id, weight));
        }

        // Compute ISO 26262 watchdog stage deadline if dynamic horizon is configured
        let stage_deadline = if let Some(ref h) = self.horizon {
            let active_tiers: Vec<MemoryTier> = by_backend
                .keys()
                .map(|bid| self.backends[bid].tier())
                .collect();
            let (_, base_target) = h.stage_tick_target(&active_tiers);
            Some(base_target.mul_f64(self.watchdog_multiplier))
        } else {
            None
        };

        // 2. Non-blocking dispatch across all participating tiers
        let mut tickets = Vec::with_capacity(by_backend.len());
        for (&bid, items) in &by_backend {
            let ticket = self.backends[&bid].submit_batch(x, items)?;
            tickets.push((bid, ticket));
        }

        // 3. Cascade Lookahead: while compute units run, prefetch asynchronously for L+1/L+2
        for (bid, prefetch_ids) in lookahead_next_stage {
            if let Some(b) = self.backends.get(bid) {
                b.prefetch_async(prefetch_ids);
            }
        }

        // 4. Universal Tick Barrier: wait, validate finite outputs, and accumulate with f64 precision
        let mut acc_f64 = vec![0.0f64; out.len()];
        for (idx, (bid, ticket)) in tickets.into_iter().enumerate() {
            let scratch = &mut self.scratch_buffers[idx];
            scratch.fill(0.0);
            if let Some(deadline) = stage_deadline {
                self.backends[&bid].wait_and_accumulate_deadline(ticket, scratch, deadline)?;
            } else {
                self.backends[&bid].wait_and_accumulate(ticket, scratch)?;
            }
            for (dst, &src) in acc_f64.iter_mut().zip(scratch.iter()) {
                if !src.is_finite() {
                    return Err(TierError::NumericalFault(format!(
                        "backend {:?} emitted non-finite value {}",
                        bid, src
                    )));
                }
                *dst += src as f64;
            }
        }
        for (dst, &val) in out.iter_mut().zip(acc_f64.iter()) {
            let f = val as f32;
            if !f.is_finite() {
                return Err(TierError::NumericalFault(
                    "accumulated stage output overflowed f32".into(),
                ));
            }
            *dst = f;
        }

        let metrics = UniversalTickMetrics {
            tick_index: self.tick_counter,
            stage_id,
            pacing_tier,
            elapsed: t0.elapsed(),
            tier_participations: tier_counts,
        };
        sink.on_stage_tick(stage_id, out, &metrics);
        Ok(metrics)
    }
}
