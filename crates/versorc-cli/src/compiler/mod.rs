// ============================================================================
// VERSORC-COMPILER: AOT COMPILER AND SILICON MANIFOLD SEGMENTER
// License: Apache-2.0
// ============================================================================

//! `versorc-compiler` performs Ahead-Of-Time (AOT) container crystallization
//! from standard GGUF weights into 64-byte cache-line aligned `.vrc` files,
//! applying symmetric INT4 quantization and ILP knapsack VRAM tiering optimization.

pub mod autonomous_compiler;
pub mod ridge;
pub mod tiering_solver;
pub mod vrc_compiler;

pub use autonomous_compiler::{VrcAutonomousCompiler, VrcCodecMode};
pub use ridge::{solve_cholesky_ridge, AnalyticRidgeSolver};
pub use tiering_solver::{
    compute_dynamic_activation_impact, solve_multitier_gap, solve_optimal_tiering,
    HardwareMemoryTopology, MemoryTierDescriptor, NeuronTieringProfile, TieringSolution,
};
pub use vrc_compiler::{VrcCompiler, VrcCompilerOptions};
