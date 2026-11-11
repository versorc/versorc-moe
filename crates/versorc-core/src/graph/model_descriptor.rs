// ============================================================================
// VERSORC-CORE: MODEL GRAPH DESCRIPTOR
// Invariant mathematical representation of LLM layers across LLaMA, Qwen, DeepSeek
// ============================================================================

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonLinearActivation {
    SwiGLU,
    GeGLU,
    SquaredReLU,
    GELU,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionTopology {
    MHA, // Multi-Head Attention
    GQA, // Grouped-Query Attention
    MLA, // Multi-Head Latent Attention (DeepSeek)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerExecutionTier {
    Tier1HotCore,   // 100% densa (VRAM o GEMM denso host)
    Tier2WarmStrata, // 50% superbloques activos (BCSR)
    Tier3ColdValley, // 20-25% superbloques activos (BCSR + E8/MADDNESS)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraphDescriptor {
    pub architecture_name: String,
    pub total_layers: usize,
    pub d_model: usize,
    pub d_expansion: usize, // d_ff en densos o d_expert en MoE
    pub num_experts: Option<usize>,
    pub active_experts_per_token: Option<usize>,
    pub activation_fn: NonLinearActivation,
    pub attention_type: AttentionTopology,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_norm_eps: f32,
}

impl ModelGraphDescriptor {
    pub fn from_gguf_metadata(
        arch: &str,
        n_layer: usize,
        n_embd: usize,
        n_ff: usize,
        n_expert: Option<usize>,
        n_expert_used: Option<usize>,
        act_type: &str,
    ) -> Self {
        let activation_fn = match act_type.to_lowercase().as_str() {
            "gelu" => NonLinearActivation::GELU,
            "relu2" | "squared_relu" => NonLinearActivation::SquaredReLU,
            "geglu" => NonLinearActivation::GeGLU,
            _ => NonLinearActivation::SwiGLU, // Por defecto en LLaMA / Qwen / Mistral
        };

        Self {
            architecture_name: arch.to_string(),
            total_layers: n_layer,
            d_model: n_embd,
            d_expansion: n_ff,
            num_experts: n_expert,
            active_experts_per_token: n_expert_used,
            activation_fn,
            attention_type: AttentionTopology::GQA,
            vocab_size: 152064,
            context_length: 32768,
            rms_norm_eps: 1e-6,
        }
    }

    #[inline(always)]
    pub fn total_clusters_per_layer(&self, cluster_size: usize) -> usize {
        (self.d_expansion + cluster_size - 1) / cluster_size
    }
}
