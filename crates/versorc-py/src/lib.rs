// ============================================================================
// versorc_moe — PyO3 Python bindings for the VersorC MoE & Dense v6 runtimes.
//
// Exposes `VrcEngine` and the 4 canonical entry points (`chat`, `tui`, `hermes`,
// `serve`) over the exact same Rust/Vulkan code paths used by `versorc-moe`:
// - Curated alias & Hub resolution (`granite-1b`, `granite-3b`, `olmoe-7b`,
//   `qwen3-30b`, `hf:<owner>/<repo>/<file>`, or local `.vrc`/`.gguf` paths)
// - Multi-tier Vulkan 1.3 MoE inference (dGPU VRAM + iGPU UMA/GTT + DDR5 + NVMe)
// - Native `minijinja` ChatML, Qwen3, IBM Granite, and OLMoE chat formatting
//
// Physical execution guarantee: every call drives the real engine or hardware
// probe. There are no stubs, mock responses, or silent fallbacks.
// ============================================================================

use std::collections::HashMap;
use std::time::Instant;

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use ::versorc_moe::runtime::sampler::SamplingParams;
use ::versorc_moe::runtime::tokenizer::{Utf8StreamDecoder, VersorCTokenizer};
use ::versorc_moe::runtime::DeviceTarget;
use ::versorc_moe::serve::{
    format_chat_prompt, load_configured_backend_with_dram_and_ctx, ChatMessage, InferenceBackend,
};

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
    // Metrics of the most recent generation
    last_tokens: usize,
    last_seconds: f64,
    last_prompt_tokens: usize,
    total_tokens: usize,
}

#[pymethods]
impl VrcEngine {
    /// Load a curated alias (`"granite-1b"`, `"granite-3b"`, `"olmoe-7b"`, `"qwen3-30b"`),
    /// `hf:<owner>/<repo>/<file>`, or local `.vrc`/`.gguf` path.
    ///
    /// Defaults to automatic multi-tier GPU execution (`device="auto"`), `ctx_size=4096`,
    /// and `kv_cache="auto"` (`"q8"` below 16K, `"turboquant"` at `>= 16384` tokens).
    #[new]
    #[pyo3(signature = (model_path = "granite-3b", device = "auto", gguf_path = None, ctx_size = 4096, kv_cache = "auto"))]
    fn new(
        model_path: &str,
        device: &str,
        gguf_path: Option<&str>,
        ctx_size: usize,
        kv_cache: &str,
    ) -> PyResult<Self> {
        let resolved_path_buf = if std::path::Path::new(model_path).exists() {
            std::path::PathBuf::from(model_path)
        } else if ::versorc_moe::hub::is_curated_alias(model_path)
            || model_path.starts_with("hf:")
            || model_path.starts_with("HF:")
            || model_path.starts_with("https://")
            || model_path.starts_with("http://")
        {
            ::versorc_moe::hub::resolve_or_pull_model(model_path, false)
                .map_err(PyRuntimeError::new_err)?
        } else {
            return Err(PyFileNotFoundError::new_err(format!(
                "model not found: {} (pass a curated alias like 'granite-3b' / 'qwen3-30b', 'hf:owner/repo/file', or an existing .vrc/.gguf path)",
                model_path
            )));
        };
        let resolved_model_str = resolved_path_buf.to_string_lossy().to_string();
        let model_path = resolved_model_str.as_str();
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

        // Device selection is explicit; GPU targets error instead of silently downgrading.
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

    #[getter]
    fn model_name(&self) -> &str {
        &self.model_name
    }

    #[getter]
    fn device(&self) -> &str {
        &self.device
    }

    #[getter]
    fn max_ctx(&self) -> usize {
        self.backend.max_ctx()
    }

    #[getter]
    fn is_moe(&self) -> bool {
        self.backend.is_moe() || self.config.is_moe()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Raw autoregressive completion of `prompt`. Returns generated text only.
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
        if !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
            return Err(PyValueError::new_err("top_p must be within (0, 1]"));
        }
        self.run_generation(prompt, max_tokens, temperature, top_p)
            .map_err(PyRuntimeError::new_err)
    }

    /// Single-turn chat helper. Wraps `prompt` as a `user` message using the model's native chat template.
    #[pyo3(signature = (prompt, max_tokens = 256, temperature = 0.7, top_p = 0.9, no_think = false))]
    fn ask(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        no_think: bool,
    ) -> PyResult<String> {
        if prompt.trim().is_empty() {
            return Err(PyValueError::new_err("prompt is empty"));
        }
        let msgs = vec![ChatMessage::text("user", prompt)];
        self.run_chat_messages(&msgs, max_tokens, temperature, top_p, no_think)
    }

    /// Chat completion. Accepts either a plain `str` user prompt OR OpenAI-style messages:
    /// `[{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]`.
    #[pyo3(signature = (messages, max_tokens = 256, temperature = 0.7, top_p = 0.9, no_think = false))]
    fn chat(
        &mut self,
        messages: &Bound<'_, PyAny>,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        no_think: bool,
    ) -> PyResult<String> {
        if let Ok(single_prompt) = messages.extract::<String>() {
            return self.ask(&single_prompt, max_tokens, temperature, top_p, no_think);
        }

        let raw_msgs: Vec<HashMap<String, String>> = messages.extract().map_err(|_| {
            PyValueError::new_err(
                "messages must be a string prompt or a list of {'role', 'content'} dicts",
            )
        })?;
        if raw_msgs.is_empty() {
            return Err(PyValueError::new_err("messages is empty"));
        }

        let mut chat_msgs = Vec::with_capacity(raw_msgs.len());
        let mut saw_user = false;
        for m in &raw_msgs {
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
        self.run_chat_messages(&chat_msgs, max_tokens, temperature, top_p, no_think)
    }

    /// Execution metrics of the last generation plus resolved device & MoE strata telemetry.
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

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_value = None, _traceback = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.backend.reset_cache();
        false
    }

    fn __repr__(&self) -> String {
        format!(
            "VrcEngine(model='{}', device='{}', ctx={}, vocab={}, is_moe={})",
            self.model_name,
            self.device,
            self.backend.max_ctx(),
            self.tokenizer.vocab_size(),
            self.backend.is_moe(),
        )
    }
}

impl VrcEngine {
    fn run_chat_messages(
        &mut self,
        chat_msgs: &[ChatMessage],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        no_think: bool,
    ) -> PyResult<String> {
        if !(0.0..=2.0).contains(&temperature) {
            return Err(PyValueError::new_err("temperature must be within [0, 2]"));
        }
        if !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
            return Err(PyValueError::new_err("top_p must be within (0, 1]"));
        }
        let mut prompt = format_chat_prompt(&self.tokenizer, &self.model_name, chat_msgs, None);
        if no_think
            && self.model_name.to_ascii_lowercase().contains("qwen3")
            && !prompt.ends_with("</think>\n\n")
        {
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        self.run_generation(&prompt, max_tokens, temperature, top_p)
            .map_err(PyRuntimeError::new_err)
    }

    fn run_generation(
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

/// Probes live host CPU SIMD ISA and physical Vulkan 1.3 GPUs (dGPU/iGPU) without mock data.
#[pyfunction]
fn discover<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let dispatcher = ::versorc_moe::core::hal::simd::SimdKernelDispatcher::detect();
    d.set_item("cpu_simd", dispatcher.isa_name())?;
    d.set_item("cpu_arch", format!("{:?}", dispatcher.architecture()))?;
    let vk_avail =
        ::versorc_moe::core::hal::vulkan::VulkanMemoryHostImporter::is_vulkan_driver_available();
    d.set_item("vulkan_available", vk_avail)?;

    let devs_list = PyList::empty(py);
    for dev in ::versorc_moe::core::hal::vulkan::VulkanMemoryHostImporter::enumerate_devices() {
        let item = PyDict::new(py);
        item.set_item("index", dev.device_index)?;
        item.set_item("name", dev.name)?;
        item.set_item("vendor", dev.vendor_name)?;
        item.set_item("device_type", format!("{:?}", dev.device_type))?;
        item.set_item("subgroup_size", dev.native_subgroup_size)?;
        item.set_item("external_memory_host", dev.supports_external_memory_host)?;
        devs_list.append(item)?;
    }
    d.set_item("devices", devs_list)?;
    Ok(d)
}

/// Returns the curated VersorC model catalog (`granite-1b`, `granite-3b`, `olmoe-7b`, `qwen3-30b`).
#[pyfunction]
fn list_models<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(::versorc_moe::hub::CURATED_MODELS.len());
    for m in ::versorc_moe::hub::CURATED_MODELS {
        let d = PyDict::new(py);
        d.set_item("alias", m.alias)?;
        d.set_item("repo_id", m.repo_id)?;
        d.set_item("filename", m.filename)?;
        d.set_item("description", m.description)?;
        let (hermes_rope_ok, hermes_compatible, hermes_profile_tier) = match m.alias {
            "granite-3b" | "qwen3-30b" => (true, true, "full-19tools"),
            "granite-1b" => (true, false, "lean-only"),
            _ => (false, false, "unsupported-4k"),
        };
        d.set_item("hermes_rope_ok", hermes_rope_ok)?;
        d.set_item("hermes_compatible", hermes_compatible)?;
        d.set_item("hermes_profile_tier", hermes_profile_tier)?;
        out.push(d);
    }
    Ok(out)
}

/// Resolves a curated alias, `hf:<owner>/<repo>/<file>`, or local path into a ready `.vrc` path
/// (downloading pre-compiled `.vrc` containers from Hugging Face Hub if absent).
#[pyfunction]
fn resolve_model(spec: &str) -> PyResult<String> {
    ::versorc_moe::hub::resolve_or_pull_model(spec, false)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(PyRuntimeError::new_err)
}

/// Launches one of the 4 canonical interactive/server modes (`chat`, `tui`, `hermes`, `serve`)
/// directly from Python using the exact same Rust runtime entry point as `versorc-moe run`.
#[pyfunction]
#[pyo3(signature = (model = "granite-3b", mode = "chat", port = 11434, ctx_size = None, no_think = false, server_only = false))]
fn run(
    model: &str,
    mode: &str,
    port: u16,
    ctx_size: Option<usize>,
    no_think: bool,
    server_only: bool,
) -> PyResult<()> {
    let mut args = vec![model.to_string()];
    match mode.trim().to_ascii_lowercase().as_str() {
        "chat" => args.push("--chat".to_string()),
        "tui" => args.push("--tui".to_string()),
        "hermes" => {
            args.push("--hermes".to_string());
            args.push("--port".to_string());
            args.push(port.to_string());
            if server_only {
                args.push("--server-only".to_string());
            }
        }
        "serve" => {
            args.push("--serve".to_string());
            args.push("--port".to_string());
            args.push(port.to_string());
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported mode '{}' (expected 'chat', 'tui', 'hermes', or 'serve')",
                other
            )));
        }
    }
    if let Some(ctx) = ctx_size {
        args.push("--ctx-size".to_string());
        args.push(ctx.to_string());
    }
    if no_think {
        args.push("--no-think".to_string());
    }
    ::versorc_moe::hub::handle_run(&args).map_err(PyRuntimeError::new_err)
}

/// Launches interactive terminal chat for `model` (curated alias, `hf:` spec, or local `.vrc`/`.gguf`).
#[pyfunction]
#[pyo3(signature = (model = "granite-3b", ctx_size = None, no_think = false))]
fn chat(model: &str, ctx_size: Option<usize>, no_think: bool) -> PyResult<()> {
    run(model, "chat", 11434, ctx_size, no_think, false)
}

/// Launches the full-screen 64B DOP-TUI with live Silicon Roofline HUD for `model`.
#[pyfunction]
#[pyo3(signature = (model = "granite-3b", ctx_size = None))]
fn tui(model: &str, ctx_size: Option<usize>) -> PyResult<()> {
    run(model, "tui", 11434, ctx_size, false, false)
}

/// Launches a 1-command 64K TurboQuant64 Hermes Agent session (with automatic VRAM release on exit).
#[pyfunction]
#[pyo3(signature = (model = "granite-3b", port = 11434, server_only = false))]
fn hermes(model: &str, port: u16, server_only: bool) -> PyResult<()> {
    run(model, "hermes", port, None, false, server_only)
}

/// Starts the headless OpenAI / Anthropic / Ollama HTTP inference server.
#[pyfunction]
#[pyo3(signature = (model = "granite-3b", port = 11434, ctx_size = None, hermes = false))]
fn serve(model: &str, port: u16, ctx_size: Option<usize>, hermes: bool) -> PyResult<()> {
    if hermes {
        run(model, "hermes", port, ctx_size, false, true)
    } else {
        run(model, "serve", port, ctx_size, false, false)
    }
}

#[pymodule]
fn versorc_moe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VrcEngine>()?;
    m.add_function(wrap_pyfunction!(discover, m)?)?;
    m.add_function(wrap_pyfunction!(list_models, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_model, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(chat, m)?)?;
    m.add_function(wrap_pyfunction!(tui, m)?)?;
    m.add_function(wrap_pyfunction!(hermes, m)?)?;
    m.add_function(wrap_pyfunction!(serve, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SUPPORTED_DEVICES", vec!["cpu", "igpu", "dgpu", "auto"])?;
    m.add("SUPPORTED_MODES", vec!["chat", "tui", "hermes", "serve"])?;
    m.add(
        "CURATED_MODELS",
        vec!["granite-1b", "granite-3b", "olmoe-7b", "qwen3-30b"],
    )?;
    Ok(())
}
