// ============================================================================
// VERSORC-CORE: GRAPH TOPOLOGY & ARCHITECTURE DESCRIPTOR
// Agnostic representation of transformer message-passing graphs
// ============================================================================

pub mod model_descriptor;
pub mod simhash_profiler;
pub mod balanced_cluster_partitioner;

pub use model_descriptor::{
    AttentionTopology, LayerExecutionTier, ModelGraphDescriptor, NonLinearActivation,
};
pub use simhash_profiler::{
    SimHash256, StreamingSimHashLayer, SIMHASH_BITS, SIMHASH_U64_WORDS,
};
pub use balanced_cluster_partitioner::{
    BalancedPartitionResult, BalancedPartitioner, CLUSTER_SIZE,
};
