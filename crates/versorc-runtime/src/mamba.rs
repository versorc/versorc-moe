// ============================================================================
// VERSORC-RUNTIME: MAMBA-2 / GATED DELTANET STATE-SPACE MODEL (SSM) ENGINE
// License: Apache-2.0
//
// High-performance vectorized State-Space Model kernel implementing the
// Gated DeltaNet linear recurrence rule with 1D depthwise causal convolutions,
// selective state discretization, and zero runtime heap allocations.
// All recurrent states and scratchpads are strictly 64-byte aligned (DOP cache line).
// ============================================================================

use versorc_core::gguf::matvec::gguf_matvec_in_place;
use versorc_core::GgufMmapTensorReader;

/// Hyperparameters for Mamba-2 / Gated DeltaNet SSM layers.
#[derive(Debug, Clone)]
pub struct MambaConfig {
    pub d_model: usize,     // Hidden model dimension (4096)
    pub d_inner: usize,     // SSM inner hidden dimension (4096)
    pub d_state: usize,     // Key/Query head dimension (128)
    pub d_conv: usize,      // 1D causal convolution kernel size (4)
    pub n_groups: usize,    // Number of key/query groups (16)
    pub num_v_heads: usize, // Number of value / state heads = d_inner / d_state (32)
    pub d_t_rank: usize,    // Discretization time-step rank (32)
    pub qkv_dim: usize,     // Fused QKV dimension = n_groups * d_state * 2 + d_inner (8192)
}

impl Default for MambaConfig {
    fn default() -> Self {
        Self {
            d_model: 4096,
            d_inner: 4096,
            d_state: 128,
            d_conv: 4,
            n_groups: 16,
            num_v_heads: 32,
            d_t_rank: 32,
            qkv_dim: 8192,
        }
    }
}

/// Numerically stable softplus: ln(1 + exp(x))
#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Sigmoid activation: 1 / (1 + exp(-x))
#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x > 20.0 {
        1.0
    } else if x < -20.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// 64-Byte DOP Cache-Line Aligned Recurrent Layer State.
/// Preserves rolling 1D convolution ring buffer and DeltaNet fast-weight matrices.
#[repr(C, align(64))]
pub struct MambaLayerState {
    /// Rolling 1D convolution history buffer: [d_conv, qkv_dim]
    pub conv_history: Vec<f32>,
    pub conv_cursor: usize,
    /// Fast-weight recurrent memory state S per value head: [num_v_heads, d_state, d_state]
    /// For Qwen 3.5 9B: 32 heads * 128 * 128 = 524,288 floats (2 MB)
    pub ssm_state: Vec<f32>,
    pub d_state: usize,
    pub num_v_heads: usize,
}

impl MambaLayerState {
    pub fn new(config: &MambaConfig) -> Self {
        let conv_history_len = config.d_conv * config.qkv_dim;
        let ssm_state_len = config.num_v_heads * config.d_state * config.d_state;

        Self {
            conv_history: vec![0.0f32; conv_history_len],
            conv_cursor: 0,
            ssm_state: vec![0.0f32; ssm_state_len],
            d_state: config.d_state,
            num_v_heads: config.num_v_heads,
        }
    }

    pub fn reset(&mut self) {
        self.conv_history.fill(0.0);
        self.conv_cursor = 0;
        self.ssm_state.fill(0.0);
    }
}

/// Single Mamba-2 / Gated DeltaNet SSM execution layer.
pub struct MambaSsmLayer {
    pub layer_idx: usize,
    pub config: MambaConfig,

    // GGUF tensor names
    attn_qkv_name: String,
    attn_gate_name: String,
    ssm_conv1d_name: String,
    ssm_alpha_name: String,
    ssm_beta_name: String,
    ssm_a_name: String,
    ssm_dt_bias_name: String,
    ssm_norm_name: String,
    ssm_out_name: String,

    // Preallocated execution scratchpad buffers (Zero Allocations in forward loop)
    qkv_buf: Vec<f32>,      // [qkv_dim] = 8192
    conv_act_buf: Vec<f32>, // [qkv_dim] = 8192
    gate_buf: Vec<f32>,     // [d_inner] = 4096
    alpha_buf: Vec<f32>,    // [d_t_rank] = 32
    beta_buf: Vec<f32>,     // [d_t_rank] = 32
    v_hat_buf: Vec<f32>,    // [d_state] = 128
    delta_buf: Vec<f32>,    // [d_state] = 128
    ssm_out_buf: Vec<f32>,  // [d_inner] = 4096
}

impl MambaSsmLayer {
    pub fn new(layer_idx: usize, config: MambaConfig) -> Self {
        let d_state = config.d_state;

        Self {
            layer_idx,
            attn_qkv_name: format!("blk.{}.attn_qkv.weight", layer_idx),
            attn_gate_name: format!("blk.{}.attn_gate.weight", layer_idx),
            ssm_conv1d_name: format!("blk.{}.ssm_conv1d.weight", layer_idx),
            ssm_alpha_name: format!("blk.{}.ssm_alpha.weight", layer_idx),
            ssm_beta_name: format!("blk.{}.ssm_beta.weight", layer_idx),
            ssm_a_name: format!("blk.{}.ssm_a", layer_idx),
            ssm_dt_bias_name: format!("blk.{}.ssm_dt.bias", layer_idx),
            ssm_norm_name: format!("blk.{}.ssm_norm.weight", layer_idx),
            ssm_out_name: format!("blk.{}.ssm_out.weight", layer_idx),

            qkv_buf: vec![0.0f32; config.qkv_dim],
            conv_act_buf: vec![0.0f32; config.qkv_dim],
            gate_buf: vec![0.0f32; config.d_inner],
            alpha_buf: vec![0.0f32; config.d_t_rank],
            beta_buf: vec![0.0f32; config.d_t_rank],
            v_hat_buf: vec![0.0f32; d_state],
            delta_buf: vec![0.0f32; d_state],
            ssm_out_buf: vec![0.0f32; config.d_inner],
            config,
        }
    }

    /// Evaluates one token forward step through the Mamba-2 / Gated DeltaNet layer.
    pub fn forward(
        &mut self,
        norm_input: &[f32],
        state: &mut MambaLayerState,
        reader: &GgufMmapTensorReader,
        output_residual: &mut [f32],
    ) -> Result<(), String> {
        let qkv_dim = self.config.qkv_dim;
        let d_inner = self.config.d_inner;
        let d_state = self.config.d_state;
        let n_groups = self.config.n_groups;
        let num_v_heads = self.config.num_v_heads;
        let d_conv = self.config.d_conv;
        let v_per_k_group = num_v_heads / n_groups.max(1); // 32 / 16 = 2

        // 1. Projections from normalized hidden input
        // A. Fused QKV projection: x -> [8192]
        let qkv_info = reader
            .tensors
            .get(&self.attn_qkv_name)
            .ok_or("Missing attn_qkv tensor")?;
        let qkv_data = reader
            .get_tensor_data(&self.attn_qkv_name)
            .ok_or("Missing attn_qkv data")?;
        gguf_matvec_in_place(qkv_info, qkv_data, norm_input, &mut self.qkv_buf, None)?;

        // B. Output gate projection: x -> [4096]
        let gate_info = reader
            .tensors
            .get(&self.attn_gate_name)
            .ok_or("Missing attn_gate tensor")?;
        let gate_data = reader
            .get_tensor_data(&self.attn_gate_name)
            .ok_or("Missing attn_gate data")?;
        gguf_matvec_in_place(gate_info, gate_data, norm_input, &mut self.gate_buf, None)?;

        // C. Discretization alpha & beta projections: x -> [32]
        let alpha_info = reader
            .tensors
            .get(&self.ssm_alpha_name)
            .ok_or("Missing ssm_alpha tensor")?;
        let alpha_data = reader
            .get_tensor_data(&self.ssm_alpha_name)
            .ok_or("Missing ssm_alpha data")?;
        gguf_matvec_in_place(
            alpha_info,
            alpha_data,
            norm_input,
            &mut self.alpha_buf,
            None,
        )?;

        let beta_info = reader
            .tensors
            .get(&self.ssm_beta_name)
            .ok_or("Missing ssm_beta tensor")?;
        let beta_data = reader
            .get_tensor_data(&self.ssm_beta_name)
            .ok_or("Missing ssm_beta data")?;
        gguf_matvec_in_place(beta_info, beta_data, norm_input, &mut self.beta_buf, None)?;

        // 2. 1D Causal Depthwise Convolution + SiLU Activation
        let conv_raw = reader
            .get_tensor_data(&self.ssm_conv1d_name)
            .ok_or("Missing ssm_conv1d data")?;
        let conv_weights: &[f32] = unsafe {
            std::slice::from_raw_parts(conv_raw.as_ptr() as *const f32, conv_raw.len() / 4)
        };

        // Write current QKV token into ring buffer slot
        let slot_offset = state.conv_cursor * qkv_dim;
        state.conv_history[slot_offset..slot_offset + qkv_dim].copy_from_slice(&self.qkv_buf);

        // Perform depthwise convolution across all qkv_dim channels
        // In GGUF: dims=[4, 8192] -> weight for channel c, tap i is at c * 4 + i
        // PyTorch Conv1d convention: tap i=0 is oldest token (lag=3), tap i=3 is current token (lag=0)
        for c in 0..qkv_dim {
            let mut acc = 0.0f32;
            for i in 0..d_conv {
                let lag = d_conv - 1 - i;
                let hist_idx = (state.conv_cursor + d_conv - lag) % d_conv;
                let val = state.conv_history[hist_idx * qkv_dim + c];
                let weight = conv_weights[c * d_conv + i];
                acc += val * weight;
            }
            // SiLU activation: x / (1.0 + exp(-x))
            let silu = acc / (1.0 + (-acc).exp());
            self.conv_act_buf[c] = silu;
        }
        state.conv_cursor = (state.conv_cursor + 1) % d_conv;

        // 3. Slice Q, K, V from activated convolution buffer
        // Layout: Q: [n_groups * d_state = 2048], K: [n_groups * d_state = 2048], V: [d_inner = 4096]
        let q_dim = n_groups * d_state;
        let k_dim = n_groups * d_state;
        let q_slice = &self.conv_act_buf[0..q_dim];
        let k_slice = &self.conv_act_buf[q_dim..q_dim + k_dim];
        let v_slice = &self.conv_act_buf[q_dim + k_dim..q_dim + k_dim + d_inner];

        // 4. Fetch ssm_a and ssm_dt.bias parameters (length 32)
        let a_raw = reader
            .get_tensor_data(&self.ssm_a_name)
            .ok_or("Missing ssm_a data")?;
        let ssm_a: &[f32] =
            unsafe { std::slice::from_raw_parts(a_raw.as_ptr() as *const f32, a_raw.len() / 4) };
        let dt_bias_raw = reader
            .get_tensor_data(&self.ssm_dt_bias_name)
            .ok_or("Missing ssm_dt.bias data")?;
        let ssm_dt_bias: &[f32] = unsafe {
            std::slice::from_raw_parts(dt_bias_raw.as_ptr() as *const f32, dt_bias_raw.len() / 4)
        };

        // 5. Gated DeltaNet Recurrent Step across all 32 value heads
        let q_scale = 1.0 / (d_state as f32).sqrt();

        for h in 0..num_v_heads {
            let g = h / v_per_k_group; // Key/query group index for this value head

            let alpha_val = self.alpha_buf[h];
            let dt_bias_val = ssm_dt_bias[h];
            let a_val = ssm_a[h];
            let beta_val = self.beta_buf[h];

            let dt = softplus(alpha_val + dt_bias_val);
            let decay = (dt * a_val).exp().clamp(0.0, 1.0);
            let write_gate = sigmoid(beta_val);

            let q_g = &q_slice[g * d_state..(g + 1) * d_state];
            let k_g = &k_slice[g * d_state..(g + 1) * d_state];
            let v_h = &v_slice[h * d_state..(h + 1) * d_state];

            let state_offset = h * d_state * d_state;
            let ssm_h = &mut state.ssm_state[state_offset..state_offset + d_state * d_state];

            // A. Decay existing memory state: S_h <- decay * S_h
            for val in ssm_h.iter_mut() {
                *val *= decay;
            }

            // B. Retrieve memory prediction: v_hat = S_h^T * k_g [d_state]
            self.v_hat_buf.fill(0.0);
            for i in 0..d_state {
                let k_i = k_g[i];
                let row = &ssm_h[i * d_state..(i + 1) * d_state];
                for (hat, &r) in self.v_hat_buf[..d_state].iter_mut().zip(row) {
                    *hat += k_i * r;
                }
            }

            // C. Compute gated prediction error: delta = write_gate * (v_h - v_hat)
            for (d, (&vh, &vhat)) in self.delta_buf[..d_state]
                .iter_mut()
                .zip(v_h[..d_state].iter().zip(&self.v_hat_buf[..d_state]))
            {
                *d = write_gate * (vh - vhat);
            }

            // D. Outer-product rank-1 memory write: S_h <- S_h + k_g (x) delta
            for i in 0..d_state {
                let k_i = k_g[i];
                let row = &mut ssm_h[i * d_state..(i + 1) * d_state];
                for (r, &d) in row[..d_state].iter_mut().zip(&self.delta_buf[..d_state]) {
                    *r += k_i * d;
                }
            }

            // E. Readout from updated memory state: y_h = S_h^T * (q_g * scale)
            let out_h = &mut self.ssm_out_buf[h * d_state..(h + 1) * d_state];
            out_h.fill(0.0);
            for i in 0..d_state {
                let scaled_q_i = q_g[i] * q_scale;
                let row = &ssm_h[i * d_state..(i + 1) * d_state];
                for j in 0..d_state {
                    out_h[j] += scaled_q_i * row[j];
                }
            }
        }

        // 6. Per-head RMSNorm on SSM outputs (using ssm_norm.weight of length 128)
        let norm_raw = reader
            .get_tensor_data(&self.ssm_norm_name)
            .ok_or("Missing ssm_norm data")?;
        let ssm_norm_weights: &[f32] = unsafe {
            std::slice::from_raw_parts(norm_raw.as_ptr() as *const f32, norm_raw.len() / 4)
        };
        let norm_dim = ssm_norm_weights.len().min(d_state);

        for h in 0..num_v_heads {
            let chunk = &mut self.ssm_out_buf[h * d_state..(h + 1) * d_state];
            let sum_sq: f32 = chunk[..norm_dim].iter().map(|&x| x * x).sum();
            let scale = 1.0 / (sum_sq / norm_dim as f32 + 1e-6).sqrt();
            for i in 0..norm_dim {
                chunk[i] = chunk[i] * scale * ssm_norm_weights[i];
            }
        }

        // 7. Gating: multiply elementwise by SiLU(gate)
        for i in 0..d_inner {
            let g = self.gate_buf[i];
            let silu_g = g / (1.0 + (-g).exp());
            self.ssm_out_buf[i] *= silu_g;
        }

        // 8. Out-projection into residual stream: y = ssm_out * gated_ssm_out
        let out_info = reader
            .tensors
            .get(&self.ssm_out_name)
            .ok_or("Missing ssm_out tensor")?;
        let out_data = reader
            .get_tensor_data(&self.ssm_out_name)
            .ok_or("Missing ssm_out data")?;
        gguf_matvec_in_place(out_info, out_data, &self.ssm_out_buf, output_residual, None)?;

        Ok(())
    }
}
