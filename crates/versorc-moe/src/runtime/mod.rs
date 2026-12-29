// ============================================================================
// VERSORC-RUNTIME: DYNAMIC EXECUTION ENGINE
// License: Apache-2.0
// ============================================================================

//! `versorc-runtime` provides the heterogeneous multi-tier execution engine
//! (Vulkan 1.3 dGPU + iGPU UMA + CPU SIMD + NVMe `io_uring`), sparse Top-K MoE
//! routing, quantized KV-cache, and token generation.

pub mod architecture;
pub mod attention;
/// `arch = "deepseek"` decode path (behind `moe`).
#[cfg(feature = "moe")]
pub mod deepseek;
pub mod engine;
pub mod events;
pub mod expert_placement;
pub mod expert_tier;
/// Native MoE execution from a GGUF mmap (behind `moe`).
#[cfg(feature = "moe")]
pub mod moe;
/// Distributed and parallel MoE sharding execution (behind `moe`).
#[cfg(feature = "moe")]
pub mod moe_distributed;
/// `arch = "qwen3next"` decode path (behind `moe`).
#[cfg(feature = "moe")]
pub mod qwen3next;
#[cfg(feature = "moe")]
pub use moe_distributed::{
    GgufShardKernel, MoeWorkerServer, ParallelDistributedMoEDispatcher, VrcInt4ShardKernel,
};
pub mod grammar;
pub mod kv_cache;
pub mod mamba;
pub mod sampler;
pub mod stream;
pub mod tokenizer;
pub mod transformer;

pub use architecture::{
    ArchitectureBuilder, LayerRuntimeState, LayerSequenceOperator, ModelArchitecture,
};
pub use attention::{GqaAttentionLayer, GqaConfig, RoPeTable};
pub use engine::{
    unpack_int4_row, DeviceTarget, LayerTimingBreakdown, VrcRuntimeEngine, VrcRuntimeLayer,
};
pub use events::{EngineEvent, EngineEventSink};
pub use stream::{
    compute_effective_max_gen, FinishReason, InferenceTimings, StreamEvent, ThinkStreamParser,
};
pub use expert_tier::{ExpertMetadata, ExpertRegistry, ExpertTier};
pub use grammar::{GrammarConstraint, GrammarEngine};
pub use kv_cache::{KvCache, KvLayerCache};
pub use mamba::{MambaConfig, MambaLayerState, MambaSsmLayer};
pub use sampler::{
    sample_greedy, sample_token, sample_token_constrained, sample_top_p, FastRng, SamplingParams,
};
pub use tokenizer::{Utf8StreamDecoder, VersorCTokenizer};
pub use transformer::{rms_norm, VersorCTransformer};

/// # Stable surface for the planned `versorc-py` (PyO3) crate
///
/// Everything here is owned data plus `&str`/`&[f32]` arguments: no raw
/// pointers, no Vulkan handles, no lifetime gymnastics. A PyO3 wrapper can bind
/// these directly with `#[pyclass]` / `#[pymethods]` without reaching into
/// `crate::core::hal` or the memmap internals.
///
/// ```ignore
/// use crate::runtime::api::{Engine, Device, LayerProfile};
/// let mut engine = Engine::open("model.vrc")?;   // -> Result<Engine, String>
/// engine.set_device(Device::Igpu)?;              // Cpu | Igpu | Dgpu | Auto
/// let y = engine.forward_layer(0, &x)?;          // Vec<f32> out, no raw ptr
/// let p: LayerProfile = engine.profile();        // Copy struct of f64 fields
/// ```
///
/// MoE readiness: `VrcMoeLayerHeader` / `VrcExpertEntry` stay exported from
/// `crate::core::vrc`, and the GGUF reader keeps generic `n_dims`/`dims[]` so
/// 3-D `ffn_*_exps` tensors load without touching this surface.
pub mod api {
    pub use crate::runtime::engine::{DeviceTarget, LayerTimingBreakdown, SubStageProfile};
    pub use crate::runtime::{VrcRuntimeEngine, VrcRuntimeLayer};

    /// Python-facing alias: `Device::Igpu` etc.
    pub type Device = DeviceTarget;
}
