// ============================================================================
// VERSORC-RUNTIME: MODULAR ARCHITECTURE REGISTRY & SEQUENCE DISPATCHER
// License: Apache-2.0
//
// Provides unified abstractions for diverse neural network architectures:
// - Dense Multi-Head Attention (Llama, Mistral)
// - Grouped-Query Attention (Qwen2, Qwen2.5)
// - Hybrid SSM / Gated DeltaNet + Gated Attention (Qwen3.5, Qwen3.6)
// ============================================================================

use crate::runtime::attention::{GqaAttentionLayer, GqaConfig, RoPeTable};
use crate::runtime::mamba::{MambaConfig, MambaLayerState, MambaSsmLayer};
use std::sync::Arc;
use crate::core::GgufMmapTensorReader;

/// Supported neural network architecture families.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArchitecture {
    Llama,
    Qwen2,
    Qwen35,
    Mistral,
    DeepSeek,
    Unknown(String),
}

impl ModelArchitecture {
    /// Detects model architecture from companion GGUF metadata or name.
    pub fn from_gguf(reader: &GgufMmapTensorReader) -> Self {
        if let Some(arch_name) = reader.get_architecture() {
            let lower = arch_name.to_lowercase();
            if lower.contains("qwen35") || lower.contains("qwen3.5") {
                return ModelArchitecture::Qwen35;
            } else if lower.contains("qwen2") {
                return ModelArchitecture::Qwen2;
            } else if lower.contains("llama") {
                return ModelArchitecture::Llama;
            } else if lower.contains("mistral") {
                return ModelArchitecture::Mistral;
            } else if lower.contains("deepseek") {
                return ModelArchitecture::DeepSeek;
            }
            return ModelArchitecture::Unknown(arch_name);
        }

        // Fallback: check tensor signatures
        if reader.tensors.contains_key("blk.0.ssm_conv1d.weight") {
            ModelArchitecture::Qwen35
        } else if reader.tensors.contains_key("blk.0.attn_q.weight") {
            ModelArchitecture::Qwen2
        } else {
            ModelArchitecture::Llama
        }
    }

    pub fn is_hybrid_ssm(&self) -> bool {
        matches!(self, ModelArchitecture::Qwen35)
    }

    pub fn name(&self) -> &str {
        match self {
            ModelArchitecture::Llama => "llama",
            ModelArchitecture::Qwen2 => "qwen2",
            ModelArchitecture::Qwen35 => "qwen35",
            ModelArchitecture::Mistral => "mistral",
            ModelArchitecture::DeepSeek => "deepseek",
            ModelArchitecture::Unknown(s) => s.as_str(),
        }
    }
}

/// Dynamic Sequence Operator per Transformer / Hybrid Layer.
pub enum LayerSequenceOperator {
    Attention(GqaAttentionLayer),
    MambaSsm(MambaSsmLayer),
}

/// Runtime recurrent state per layer.
pub enum LayerRuntimeState {
    Attention,
    MambaSsm(MambaLayerState),
}

/// Factory and configuration builder for multi-architecture dispatch.
pub struct ArchitectureBuilder;

impl ArchitectureBuilder {
    /// Builds the sequence operators and initial states for all layers of the model.
    pub fn build_layers(
        arch: &ModelArchitecture,
        total_layers: usize,
        d_model: usize,
        reader: &Arc<GgufMmapTensorReader>,
        max_seq_len: usize,
    ) -> (
        Vec<LayerSequenceOperator>,
        Vec<LayerRuntimeState>,
        Option<RoPeTable>,
    ) {
        let mut operators = Vec::with_capacity(total_layers);
        let mut states = Vec::with_capacity(total_layers);

        match arch {
            ModelArchitecture::Qwen35 => {
                let full_attention_interval = reader
                    .get_u32_meta("qwen35.full_attention_interval")
                    .unwrap_or(4) as usize;

                let n_heads = reader
                    .get_u32_meta("qwen35.attention.head_count")
                    .unwrap_or(16) as usize;
                let n_kv_heads = reader
                    .get_u32_meta("qwen35.attention.head_count_kv")
                    .unwrap_or(4) as usize;
                let key_len = reader
                    .get_u32_meta("qwen35.attention.key_length")
                    .unwrap_or(256) as usize;
                let rope_theta = reader
                    .get_f32_meta("qwen35.rope.freq_base")
                    .unwrap_or(10_000_000.0);
                let rope_dim = reader
                    .get_u32_meta("qwen35.rope.dimension_count")
                    .unwrap_or(64) as usize;

                let conv_kernel =
                    reader.get_u32_meta("qwen35.ssm.conv_kernel").unwrap_or(4) as usize;
                let group_count =
                    reader.get_u32_meta("qwen35.ssm.group_count").unwrap_or(16) as usize;
                let inner_size =
                    reader.get_u32_meta("qwen35.ssm.inner_size").unwrap_or(4096) as usize;
                let state_size =
                    reader.get_u32_meta("qwen35.ssm.state_size").unwrap_or(128) as usize;
                let time_step_rank = reader
                    .get_u32_meta("qwen35.ssm.time_step_rank")
                    .unwrap_or(32) as usize;

                let gqa_config = GqaConfig {
                    d_model,
                    n_heads,
                    n_kv_heads,
                    head_dim: key_len,
                    rope_theta,
                    max_seq_len,
                };

                let mamba_config = MambaConfig {
                    d_model,
                    d_inner: inner_size,
                    d_state: state_size,
                    d_conv: conv_kernel,
                    n_groups: group_count,
                    num_v_heads: inner_size / state_size.max(1),
                    d_t_rank: time_step_rank,
                    qkv_dim: group_count * state_size * 2 + inner_size,
                };

                // RoPE table with rope_dim rotation slice
                let rope = RoPeTable::new(rope_dim, max_seq_len, rope_theta);

                for l in 0..total_layers {
                    if (l + 1) % full_attention_interval == 0 {
                        // Gated Full Attention Layer
                        operators.push(LayerSequenceOperator::Attention(GqaAttentionLayer::new(
                            l,
                            gqa_config.clone(),
                        )));
                        states.push(LayerRuntimeState::Attention);
                    } else {
                        // Mamba-2 / Gated DeltaNet SSM Layer
                        operators.push(LayerSequenceOperator::MambaSsm(MambaSsmLayer::new(
                            l,
                            mamba_config.clone(),
                        )));
                        states.push(LayerRuntimeState::MambaSsm(MambaLayerState::new(
                            &mamba_config,
                        )));
                    }
                }

                (operators, states, Some(rope))
            }
            _ => {
                // Standard Uniform GQA / MHA Transformer (Llama, Qwen2, Mistral)
                let arch_prefix = match arch {
                    ModelArchitecture::Qwen2 => "qwen2",
                    ModelArchitecture::Mistral => "mistral",
                    _ => "llama",
                };

                let n_heads = reader
                    .get_u32_meta(&format!("{}.attention.head_count", arch_prefix))
                    .unwrap_or(12) as usize;
                let n_kv_heads = reader
                    .get_u32_meta(&format!("{}.attention.head_count_kv", arch_prefix))
                    .unwrap_or(2) as usize;
                let head_dim = d_model / n_heads.max(1);
                let rope_theta = reader
                    .get_f32_meta(&format!("{}.rope.freq_base", arch_prefix))
                    .unwrap_or(1_000_000.0);

                let gqa_config = GqaConfig {
                    d_model,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_theta,
                    max_seq_len,
                };

                let rope = RoPeTable::new(head_dim, max_seq_len, rope_theta);

                for l in 0..total_layers {
                    operators.push(LayerSequenceOperator::Attention(GqaAttentionLayer::new(
                        l,
                        gqa_config.clone(),
                    )));
                    states.push(LayerRuntimeState::Attention);
                }

                (operators, states, Some(rope))
            }
        }
    }
}
