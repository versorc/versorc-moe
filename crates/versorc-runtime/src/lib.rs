// ============================================================================
// VERSORC-RUNTIME: DYNAMIC EXECUTION ENGINE
// License: Apache-2.0
// ============================================================================

//! `versorc-runtime` provides the Quad-Attractor heterogeneous execution engine
//! (dGPU + iGPU + CPU + versorc-libdis Remote Mesh), sparse Top-K MoE routing,
//! Qwen3-Next 46GB / DeepSeek-MoE forward loops, KV-cache, and token generation.

pub mod architecture;
pub mod attention;
pub mod engine;
pub mod expert_placement;
pub mod expert_tier;
/// Native MoE execution from a GGUF mmap (behind `moe`).
#[cfg(feature = "moe")]
pub mod moe;
/// Distributed and parallel MoE sharding execution (behind `moe`).
#[cfg(feature = "moe")]
pub mod moe_distributed;
/// `arch = "deepseek"` decode path (behind `moe`).
#[cfg(feature = "moe")]
pub mod deepseek;
/// `arch = "qwen3next"` decode path (behind `moe`).
#[cfg(feature = "moe")]
pub mod qwen3next;
#[cfg(feature = "moe")]
pub use moe_distributed::{
    GgufShardKernel, MoeWorkerServer, ParallelDistributedMoEDispatcher, VrcInt4ShardKernel,
};
pub mod kv_cache;
pub mod mamba;
pub mod nco_router;
pub mod tokenizer;
pub mod sampler;
pub mod grammar;
pub mod transformer;

pub use architecture::{
    ArchitectureBuilder, LayerRuntimeState, LayerSequenceOperator, ModelArchitecture,
};
pub use attention::{GqaAttentionLayer, GqaConfig, RoPeTable};
pub use expert_tier::{ExpertMetadata, ExpertRegistry, ExpertTier};
pub use engine::{unpack_int4_row, DeviceTarget, LayerTimingBreakdown, VrcRuntimeEngine, VrcRuntimeLayer};
pub use kv_cache::{KvCache, KvLayerCache};
pub use mamba::{MambaConfig, MambaLayerState, MambaSsmLayer};
pub use nco_router::PufNcoRouter;
pub use tokenizer::VersorCTokenizer;
pub use sampler::{sample_greedy, sample_top_p, sample_token, sample_token_constrained, FastRng, SamplingParams};
pub use grammar::{GrammarConstraint, GrammarEngine};
pub use transformer::{rms_norm, VersorCTransformer};

/// # Stable surface for the planned `versorc-py` (PyO3) crate
///
/// Everything here is owned data plus `&str`/`&[f32]` arguments: no raw
/// pointers, no Vulkan handles, no lifetime gymnastics. A PyO3 wrapper can bind
/// these directly with `#[pyclass]` / `#[pymethods]` without reaching into
/// `versorc_core::hal` or the memmap internals.
///
/// ```ignore
/// use versorc_runtime::api::{Engine, Device, LayerProfile};
/// let mut engine = Engine::open("model.vrc")?;   // -> Result<Engine, String>
/// engine.set_device(Device::Igpu)?;              // Cpu | Igpu | Dgpu | Auto
/// let y = engine.forward_layer(0, &x)?;          // Vec<f32> out, no raw ptr
/// let p: LayerProfile = engine.profile();        // Copy struct of f64 fields
/// ```
///
/// MoE readiness: `VrcMoeLayerHeader` / `VrcExpertEntry` stay exported from
/// `versorc_core::vrc`, and the GGUF reader keeps generic `n_dims`/`dims[]` so
/// 3-D `ffn_*_exps` tensors load without touching this surface.
pub mod api {
    pub use crate::engine::{DeviceTarget, LayerTimingBreakdown, SubStageProfile};
    pub use crate::{VrcRuntimeEngine, VrcRuntimeLayer};

    /// Python-facing alias: `Device::Igpu` etc.
    pub type Device = DeviceTarget;
}
