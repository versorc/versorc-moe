// ============================================================================
// versorc_moe — PyO3 Python bindings for the VersorC MoE & Dense v6 runtimes.
//
// Exposes `VrcEngine` over the same code paths the CLI uses:
// `versorc_moe::serve::load_configured_backend_with_dram_and_ctx` performs
// container + GGUF resolution, tokenizer construction and backend assembly,
// and `versorc_moe::serve::format_chat_prompt` formats ChatML/Granite/OLMoE
// chat turns identically to `versorc serve` and `versorc chat`.
//
// Physical execution guarantee: every call drives the real engine. There are no stubs,
// canned strings and no silent fallbacks — errors surface as Python exceptions.
// ============================================================================

use std::collections::HashMap;
use std::time::Instant;

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use ::versorc_moe::serve::{
    format_chat_prompt, load_configured_backend_with_dram_and_ctx, ChatMessage, InferenceBackend,
};
use ::versorc_moe::runtime::sampler::SamplingParams;
use ::versorc_moe::runtime::tokenizer::{Utf8StreamDecoder, VersorCTokenizer};
use ::versorc_moe::runtime::DeviceTarget;

/// Fixed RNG input used by the deterministic sampler path. The engine's sampler
/// takes a `[0,1)` draw per token; a constant keeps Python runs reproducible so a
/// failing test is a real regression and not sampling noise.
const DETERMINISTIC_RNG: f32 = 0.42;

#[pyclass(module = "versorc_moe")]
pub struct VrcEngine {
    backend: InferenceBackend,
    tokenizer: VersorCTokenizer,
    model_name: String,
    device: String,
    /// Dense/MoE topology resolved from backend metadata or companion GGUF.
    config: ::versorc_moe::runtime::transformer::TransformerConfig,
    // metrics of the most recent generation
    last_tokens: usize,
    last_seconds: f64,
    last_prompt_tokens: usize,
    total_tokens: usize,
}

#[pymethods]
impl VrcEngine {
    /// Load a `.vrc` container (Dense INT4 or MoE v6 autonomous) or `.gguf`.
    /// Defaults to automatic multi-tier GPU execution (`device="auto"`), `ctx_size=4096`,
    /// and `kv_cache="auto"` (`"q8"` below 16K, `"turboquant"` at `>= 16384` tokens).
    #[new]
    #[pyo3(signature = (model_path, device = "auto", gguf_path = None, ctx_size = 4096, kv_cache = "auto"))]
    fn new(
        model_path: &str,
        device: &str,
        gguf_path: Option<&str>,
        ctx_size: usize,
        kv_cache: &str,
    ) -> PyResult<Self> {
        if !std::path::Path::new(model_path).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "model not found: {}",
                model_path
            )));
        }
        if ctx_size < 128 {
            return Err(PyValueError::new_err("ctx_size must be >= 128"));
        }
        let target = DeviceTarget::from_str(device).map_err(PyValueError::new_err)?;
        let kv_norm = kv_cache.trim().to_ascii_lowercase();
        let resolved_kv = match kv_norm.as_str() {
            "auto" | "" => {
                if ctx_size >= 16_384 {
                    "turboquant"
                } else {
                    "q8"
                }
            }
            "q8" | "q8_0" => "q8",
            "f16" | "fp16" => "f16",
            "turboquant" | "tq" | "tq4" => "turboquant",
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported kv_cache '{}' (expected 'auto', 'q8', 'f16', or 'turboquant')",
                    other
                )));
            }
        };
        std::env::set_var("VERSORC_KV_CACHE", resolved_kv);

        let (backend, tokenizer, model_name) = load_configured_backend_with_dram_and_ctx(
            Some(model_path),
            gguf_path,
            None,
            None,
            ctx_size,
        )
        .map_err(PyRuntimeError::new_err)?;

        // Device selection is explicit for Dense; GPU targets error instead of silently downgrading.
        let resolved = backend
            .configure_device_target(target)
            .map_err(PyRuntimeError::new_err)?;

        let config = backend.resolved_transformer_config(model_path);

        Ok(Self {
            backend,
            tokenizer,
            model_name,
            device: resolved,
            config,
            last_tokens: 0,
            last_seconds: 0.0,
            last_prompt_tokens: 0,
            total_tokens: 0,
        })
    }

    /// Autoregressive completion of `prompt`. Returns the generated text only.
    #[pyo3(signature = (prompt, max_tokens = 128, temperature = 0.7, top_p = 0.9))]
    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> PyResult<String> {
        if prompt.trim().is_empty() {
            return Err(PyValueError::new_err("prompt is empty"));
        }
        if !(0.0..=2.0).contains(&temperature) {
            return Err(PyValueError::new_err("temperature must be within [0, 2]"));
        }
        self.run(prompt, max_tokens, temperature, top_p)
            .map_err(PyRuntimeError::new_err)
    }

    /// Chat completion. Accepts OpenAI-style messages:
    /// `[{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]`.
    #[pyo3(signature = (messages, max_tokens = 256, temperature = 0.7, no_think = false))]
    fn chat(
        &mut self,
        messages: Vec<HashMap<String, String>>,
        max_tokens: usize,
        temperature: f32,
        no_think: bool,
    ) -> PyResult<String> {
        if messages.is_empty() {
            return Err(PyValueError::new_err("messages is empty"));
        }
        let mut chat_msgs = Vec::with_capacity(messages.len());
        let mut saw_user = false;
        for m in &messages {
            let role = m
                .get("role")
                .ok_or_else(|| PyValueError::new_err("message missing 'role'"))?;
            let content = m
                .get("content")
                .ok_or_else(|| PyValueError::new_err("message missing 'content'"))?;
            match role.as_str() {
                "system" | "user" | "assistant" => {}
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported role '{}' (system|user|assistant)",
                        other
                    )))
                }
            }
            if role == "user" {
                saw_user = true;
            }
            chat_msgs.push(ChatMessage::text(role.clone(), content.clone()));
        }
        if !saw_user {
            return Err(PyValueError::new_err("messages contain no user turn"));
        }
        let mut prompt = format_chat_prompt(&self.tokenizer, &self.model_name, &chat_msgs, None);
        if no_think
            && self.model_name.to_ascii_lowercase().contains("qwen3")
            && !prompt.ends_with("</think>\n\n")
        {
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        self.run(&prompt, max_tokens, temperature, 0.9)
            .map_err(PyRuntimeError::new_err)
    }

    /// Execution metrics of the last generation plus resolved device & MoE telemetry.
    fn get_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("model", &self.model_name)?;
        d.set_item("device", &self.device)?;
        d.set_item("last_tokens", self.last_tokens)?;
        d.set_item("last_seconds", self.last_seconds)?;
        d.set_item(
            "tokens_per_second",
            if self.last_seconds > 0.0 {
                self.last_tokens as f64 / self.last_seconds
            } else {
                0.0
            },
        )?;
        d.set_item("last_prompt_tokens", self.last_prompt_tokens)?;
        d.set_item("total_tokens", self.total_tokens)?;
        d.set_item("vocab_size", self.tokenizer.vocab_size())?;
        d.set_item("max_ctx", self.backend.max_ctx())?;
        d.set_item("is_moe", self.backend.is_moe() || self.config.is_moe())?;

        if let Some(((qkv, core, out), sp)) = self.backend.dense_metrics_snapshot() {
            d.set_item("t_attn_qkv_us", qkv)?;
            d.set_item("t_attn_core_us", core)?;
            d.set_item("t_attn_out_us", out)?;
            d.set_item("t_lm_head_us", sp.lm_head_us)?;
            d.set_item("t_embed_us", sp.embed_us)?;
            d.set_item("t_sampler_us", sp.sampler_us)?;
            d.set_item("t_head_copy_us", sp.head_copy_us)?;
            d.set_item("t_rms_pre_attn_us", sp.rms_pre_attn_us)?;
            d.set_item("t_rms_pre_ffn_us", sp.rms_pre_ffn_us)?;
            d.set_item("t_residual_us", sp.residual_us)?;
            d.set_item("stage_tokens", sp.tokens)?;
            d.set_item("head_weights_bytes", sp.head_weights_bytes)?;
            d.set_item("head_tensor_type", sp.head_tensor_type)?;
        } else {
            d.set_item("t_attn_qkv_us", 0u64)?;
            d.set_item("t_attn_core_us", 0u64)?;
            d.set_item("t_attn_out_us", 0u64)?;
            d.set_item("t_lm_head_us", 0u64)?;
            d.set_item("t_embed_us", 0u64)?;
            d.set_item("t_sampler_us", 0u64)?;
            d.set_item("t_head_copy_us", 0u64)?;
            d.set_item("t_rms_pre_attn_us", 0u64)?;
            d.set_item("t_rms_pre_ffn_us", 0u64)?;
            d.set_item("t_residual_us", 0u64)?;
            d.set_item("stage_tokens", 0u64)?;
            d.set_item("head_weights_bytes", 0u64)?;
            d.set_item("head_tensor_type", 0u32)?;
            let tel = self.backend.telemetry();
            d.set_item("hits_vram_hot", tel.hits_vram_hot)?;
            d.set_item("hits_dram_warm", tel.hits_dram_warm)?;
            d.set_item("hits_zram_cool", tel.hits_zram_cool)?;
            d.set_item("hits_nvme_cold", tel.hits_nvme_cold)?;
            if let Some(hw) = self.backend.silicon_strata_summary() {
                d.set_item("strata_summary", hw)?;
            }
        }

        d.set_item("n_experts", self.config.n_experts)?;
        d.set_item("expert_used", self.config.expert_used)?;
        d.set_item("expert_shared", self.config.expert_shared)?;
        d.set_item("d_ff_expert", self.config.d_ff_expert)?;
        Ok(d)
    }

    /// Clear the KV cache (new conversation).
    fn reset(&mut self) {
        self.backend.reset_cache();
    }

    fn __repr__(&self) -> String {
        format!(
            "VrcEngine(model='{}', device='{}', vocab={}, is_moe={})",
            self.model_name,
            self.device,
            self.tokenizer.vocab_size(),
            self.backend.is_moe(),
        )
    }
}

impl VrcEngine {
    fn run(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<String, String> {
        let params = SamplingParams::new(temperature, top_p, 1.1);

        let prompt_tokens = self.tokenizer.encode(prompt);
        if prompt_tokens.len() < 2 {
            return Err(format!(
                "prompt tokenised to {} token(s); at least 2 are required",
                prompt_tokens.len()
            ));
        }

        self.backend.reset_cache();
        let start_pos = self.backend.prefill(&prompt_tokens)?;
        self.last_prompt_tokens = start_pos;

        let mut curr = *prompt_tokens.last().expect("checked non-empty");
        let mut out = String::with_capacity(max_tokens * 4);
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut emitted = 0usize;
        let t0 = Instant::now();

        for step in 0..max_tokens {
            let next =
                self.backend
                    .step_generate(curr, start_pos + step, &params, DETERMINISTIC_RNG)?;
            let raw_piece = self.tokenizer.decode(&[next]);
            let eos = self.tokenizer.eos_id.map(|e| e == next).unwrap_or(false)
                || raw_piece.contains("<|im_end|>")
                || raw_piece.contains("<|endoftext|>")
                || raw_piece.contains("<|end_of_text|>")
                || raw_piece.contains("<|start_of_role|>")
                || raw_piece.contains("<|eot_id|>");
            if eos {
                break;
            }
            let piece = utf8_dec.push_token(&self.tokenizer, next);
            out.push_str(&piece);
            emitted += 1;
            curr = next;
        }
        out.push_str(&utf8_dec.flush_lossy());

        self.last_seconds = t0.elapsed().as_secs_f64();
        self.last_tokens = emitted;
        self.total_tokens += emitted;
        Ok(out)
    }
}

#[pymodule]
fn versorc_moe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VrcEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SUPPORTED_DEVICES", vec!["cpu", "igpu", "dgpu", "auto"])?;
    Ok(())
}
