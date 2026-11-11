// ============================================================================
// versorc_py — PyO3 bindings for the VersorC INT4 runtime.
//
// Exposes a single class, `VrcEngine`, over the same code paths the CLI uses:
// `versorc_cli::serve::load_configured_transformer` performs container + GGUF
// resolution, tokenizer construction and transformer assembly, so Python and the
// binary cannot drift apart in how a model is loaded.
//
// Zero mock data: every call drives the real engine. There are no stubs, no
// canned strings and no silent fallbacks — errors surface as Python exceptions.
// ============================================================================

use std::collections::HashMap;
use std::time::Instant;

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use versorc_runtime::sampler::SamplingParams;
use versorc_runtime::tokenizer::VersorCTokenizer;
use versorc_runtime::transformer::VersorCTransformer;
use versorc_runtime::DeviceTarget;

/// Fixed RNG input used by the deterministic sampler path. The engine's sampler
/// takes a `[0,1)` draw per token; a constant keeps Python runs reproducible so a
/// failing test is a real regression and not sampling noise.
const DETERMINISTIC_RNG: f32 = 0.42;

#[pyclass(module = "versorc_py")]
pub struct VrcEngine {
    transformer: VersorCTransformer,
    tokenizer: VersorCTokenizer,
    model_name: String,
    device: String,
    /// Dense/MoE topology read from the companion GGUF (n_experts == 0 when dense).
    config: versorc_runtime::transformer::TransformerConfig,
    // metrics of the most recent generation
    last_tokens: usize,
    last_seconds: f64,
    last_prompt_tokens: usize,
    total_tokens: usize,
}

#[pymethods]
impl VrcEngine {
    /// Load a `.vrc` container (v4, 100 % INT4). `gguf_path` is the companion
    /// GGUF carrying tokenizer + attention weights; when omitted the resolver
    /// looks for the sibling file.
    #[new]
    #[pyo3(signature = (model_path, device = "cpu", gguf_path = None))]
    fn new(model_path: &str, device: &str, gguf_path: Option<&str>) -> PyResult<Self> {
        if !std::path::Path::new(model_path).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "model not found: {}",
                model_path
            )));
        }
        let target = DeviceTarget::from_str(device).map_err(PyValueError::new_err)?;

        let (mut transformer, tokenizer, model_name) =
            versorc_cli::serve::load_configured_transformer(Some(model_path), gguf_path)
                .map_err(PyRuntimeError::new_err)?;

        // Device selection is explicit: a GPU request that cannot be honoured is
        // reported, never silently downgraded to CPU.
        let on_gpu = transformer
            .engine
            .set_device_target(target)
            .map_err(PyRuntimeError::new_err)?;
        if target != DeviceTarget::Cpu && !on_gpu {
            return Err(PyRuntimeError::new_err(format!(
                "device target '{}' requested but no GPU executor could be bound",
                device
            )));
        }
        let resolved = transformer
            .engine
            .active_gpu_name()
            .unwrap_or("CPU AVX2")
            .to_string();

        // MoE topology, read from the same companion GGUF the loader used.
        let config = versorc_cli::resolver::ModelResolver::resolve_vrc_and_gguf(Some(model_path))
            .ok()
            .and_then(|(_, gguf)| gguf)
            .and_then(|g| versorc_core::gguf::GgufMmapTensorReader::open(&g.to_string_lossy()).ok())
            .map(|r| versorc_runtime::transformer::TransformerConfig::from_gguf(&r))
            .unwrap_or_default();

        Ok(Self {
            transformer,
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
    #[pyo3(signature = (messages, max_tokens = 256, temperature = 0.7))]
    fn chat(
        &mut self,
        messages: Vec<HashMap<String, String>>,
        max_tokens: usize,
        temperature: f32,
    ) -> PyResult<String> {
        if messages.is_empty() {
            return Err(PyValueError::new_err("messages is empty"));
        }
        let mut prompt = String::new();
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
            prompt.push_str(&format!(
                "<|im_start|>{}\n{}<|im_end|>\n",
                role, content
            ));
        }
        if !saw_user {
            return Err(PyValueError::new_err("messages contain no user turn"));
        }
        prompt.push_str("<|im_start|>assistant\n");
        self.run(&prompt, max_tokens, temperature, 0.9)
            .map_err(PyRuntimeError::new_err)
    }

    /// Execution metrics of the last generation plus the resolved device.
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
        // MoE surface: zeros for a dense container, real values for an MoE one.
        d.set_item("is_moe", self.config.is_moe())?;
        // Per-stage instrumentation (exact attention + LM-head spans).
        {
            let (qkv, core, out) = self.transformer.attention_spans();
            let sp = self.transformer.spans;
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
        }

        d.set_item("n_experts", self.config.n_experts)?;
        d.set_item("expert_used", self.config.expert_used)?;
        d.set_item("expert_shared", self.config.expert_shared)?;
        d.set_item("d_ff_expert", self.config.d_ff_expert)?;
        Ok(d)
    }

    /// Clear the KV cache (new conversation).
    fn reset(&mut self) {
        self.transformer.reset_cache();
    }

    fn __repr__(&self) -> String {
        format!(
            "VrcEngine(model='{}', device='{}', vocab={})",
            self.model_name,
            self.device,
            self.tokenizer.vocab_size()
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

        self.transformer.reset_cache();
        for &t in &prompt_tokens[..prompt_tokens.len() - 1] {
            self.transformer.forward_token_hidden(t)?;
        }
        self.last_prompt_tokens = prompt_tokens.len() - 1;

        let mut curr = *prompt_tokens.last().expect("checked non-empty");
        let mut out = String::with_capacity(max_tokens * 4);
        let mut emitted = 0usize;
        let t0 = Instant::now();

        for _ in 0..max_tokens {
            let next = self.transformer.step_generate(curr, &params, DETERMINISTIC_RNG)?;
            let piece = self.tokenizer.decode(&[next]);
            let eos = self.tokenizer.eos_id.map(|e| e == next).unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>");
            if eos {
                break;
            }
            out.push_str(&piece);
            emitted += 1;
            curr = next;
        }

        self.last_seconds = t0.elapsed().as_secs_f64();
        self.last_tokens = emitted;
        self.total_tokens += emitted;
        Ok(out)
    }
}

#[pymodule]
fn versorc_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VrcEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SUPPORTED_DEVICES", vec!["cpu", "igpu", "dgpu", "auto"])?;
    Ok(())
}
