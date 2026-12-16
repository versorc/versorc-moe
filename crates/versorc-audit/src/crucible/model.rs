// ============================================================================
// VERSORC-AUDIT: SILICON CRUCIBLE — model loading and real activation capture
// License: Apache-2.0
//
// Uses the production GGUF loader and the production attention/RMSNorm code.
// Nothing here re-implements a kernel: weights are dequantized with
// `dequantize_tensor_chunk_into`, activations are produced by
// `GqaAttentionLayer::forward` + `rms_norm` from versorc-runtime.
// ============================================================================

use std::io::Read;
use std::path::{Path, PathBuf};

use versorc_moe::core::gguf::dequant::dequantize_tensor_chunk_into;
use versorc_moe::core::gguf::reader::{GgufMetadataValue, GgufMmapTensorReader};
use versorc_moe::runtime::{
    rms_norm, GqaAttentionLayer, GqaConfig, KvCache, RoPeTable, VersorCTokenizer,
};

/// Fixed prompt corpus for activation capture. Deliberately mixed code + prose so
/// the captured FFN inputs are not a single distribution.
/// Kept byte-identical for every run: changing it invalidates the input cache hash.
const CORPUS: &str = concat!(
    "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n",
    "fn sub(a: i32, b: i32) -> i32 {\n    a - b\n}\n\n",
    "The capital of France is Paris, and the capital of Spain is Madrid. ",
    "A transformer block applies attention, then a feed-forward network with a ",
    "gated linear unit: silu(gate(x)) * up(x), projected back by down. ",
    "In a systems context, the memory hierarchy dominates: L1 is about 32 KiB, ",
    "L2 is 512 KiB to 1 MiB per core, and DRAM bandwidth is the binding limit ",
    "for any operator whose weights do not fit in cache. Quantization trades ",
    "precision for bytes read, and the Pareto frontier is the set of points ",
    "where no other point is simultaneously smaller, more accurate and faster. ",
    "def multiply(a, b):\n    return a * b\n\n",
    "def divide(a, b):\n    if b == 0:\n        raise ValueError('division by zero')\n    return a / b\n\n",
    "Rust ownership means each value has exactly one owner at a time; borrowing ",
    "lets other code read the value without taking ownership, and the borrow ",
    "checker enforces that no mutable reference coexists with any other ",
    "reference to the same value. This eliminates data races at compile time. ",
    "SELECT name, sum(amount) FROM orders GROUP BY name ORDER BY sum(amount) DESC;\n\n",
    "The E8 lattice is the densest sphere packing in eight dimensions, which ",
    "makes it a good codebook for vector quantization: for a fixed number of ",
    "bits per eight weights it minimises the mean squared error. ",
    "struct Point { x: f32, y: f32 }\n\nimpl Point {\n    fn len(&self) -> f32 {\n        (self.x * self.x + self.y * self.y).sqrt()\n    }\n}\n\n",
    "Measurement without a baseline is anecdote. Report cycles, not seconds, ",
    "and report the distribution, not the mean alone, because a single outlier ",
    "can move a mean by an order of magnitude. ",
    "async fn fetch(url: &str) -> Result<String, Error> {\n    let body = client.get(url).await?.text().await?;\n    Ok(body)\n}\n\n",
    "A Pareto front is computed by discarding every point for which some other ",
    "point is at least as good on every axis and strictly better on one. "
);

/// Where the captured inputs came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    /// Real forward pass through the real model.
    ModelForward,
    /// ChaCha8 fill — always flagged loudly in the report.
    Synthetic,
}

impl CaptureSource {
    pub fn label(self) -> &'static str {
        match self {
            CaptureSource::ModelForward => "REAL (model forward pass)",
            CaptureSource::Synthetic => "SYNTHETIC INPUTS (seed 0xC0FFEE) — NOT model activations",
        }
    }
}

/// Architecture parameters, read from GGUF metadata with shape-based fallbacks.
#[derive(Debug, Clone)]
pub struct Cfg {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub target_layer: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// True when any field had to be inferred from tensor shapes.
    pub inferred: bool,
}

pub struct Model {
    pub reader: GgufMmapTensorReader,
    pub cfg: Cfg,
    pub path: String,
}

impl Model {
    pub fn open(path: &str, target_layer: usize) -> Result<Self, String> {
        let reader = GgufMmapTensorReader::open(path)
            .map_err(|e| format!("cannot open GGUF '{}': {}", path, e))?;

        let mut inferred = false;
        let meta_u64 = |key: &str| -> Option<u64> {
            match reader.metadata.get(key) {
                Some(GgufMetadataValue::Uint32(v)) => Some(*v as u64),
                Some(GgufMetadataValue::Uint64(v)) => Some(*v),
                Some(GgufMetadataValue::Int32(v)) if *v >= 0 => Some(*v as u64),
                Some(GgufMetadataValue::Int64(v)) if *v >= 0 => Some(*v as u64),
                Some(GgufMetadataValue::Uint8(v)) => Some(*v as u64),
                _ => None,
            }
        };
        let meta_f32 = |key: &str| -> Option<f32> {
            match reader.metadata.get(key) {
                Some(GgufMetadataValue::Float32(v)) => Some(*v),
                Some(GgufMetadataValue::Float64(v)) => Some(*v as f32),
                _ => None,
            }
        };

        let dims_of = |name: &str| -> Result<(usize, usize), String> {
            let t = reader
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor '{}'", name))?;
            if t.dims.len() < 2 {
                return Err(format!("tensor '{}' is not 2-D: {:?}", name, t.dims));
            }
            Ok((t.dims[0] as usize, t.dims[1] as usize))
        };

        // gate/up are [d_model, d_ff] in ggml order (ne0 = input features).
        let (shape_d, shape_ff) = dims_of(&format!("blk.{}.ffn_gate.weight", target_layer))?;
        let (q_in, q_out) = dims_of(&format!("blk.{}.attn_q.weight", target_layer))?;
        let (_, k_out) = dims_of(&format!("blk.{}.attn_k.weight", target_layer))?;

        let d_model = meta_u64("qwen2.embedding_length")
            .or_else(|| meta_u64("llama.embedding_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                inferred = true;
                shape_d.max(q_in)
            });

        let d_ff = meta_u64("qwen2.feed_forward_length")
            .or_else(|| meta_u64("llama.feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                inferred = true;
                shape_ff
            });

        let n_heads = meta_u64("qwen2.attention.head_count")
            .or_else(|| meta_u64("llama.attention.head_count"))
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                inferred = true;
                // Qwen2.5 uses head_dim 64; if q_out/64 is integral use it.
                if q_out % 64 == 0 {
                    q_out / 64
                } else {
                    q_out / 128
                }
            });

        let n_kv_heads = meta_u64("qwen2.attention.head_count_kv")
            .or_else(|| meta_u64("llama.attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                inferred = true;
                let hd = q_out / n_heads.max(1);
                (k_out / hd.max(1)).max(1)
            });

        let head_dim = if n_heads > 0 && q_out % n_heads == 0 {
            q_out / n_heads
        } else {
            inferred = true;
            64
        };

        let n_layers = meta_u64("qwen2.block_count")
            .or_else(|| meta_u64("llama.block_count"))
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                inferred = true;
                let mut n = 0;
                while reader
                    .tensors
                    .contains_key(&format!("blk.{}.ffn_gate.weight", n))
                {
                    n += 1;
                }
                n
            });

        let rope_theta = meta_f32("qwen2.rope.freq_base")
            .or_else(|| meta_f32("llama.rope.freq_base"))
            .unwrap_or(1_000_000.0);
        let eps = meta_f32("qwen2.attention.layer_norm_rms_epsilon")
            .or_else(|| meta_f32("llama.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);

        if target_layer >= n_layers {
            return Err(format!(
                "target layer {} is outside the model ({} layers)",
                target_layer, n_layers
            ));
        }

        Ok(Self {
            reader,
            cfg: Cfg {
                d_model,
                d_ff,
                n_heads,
                n_kv_heads,
                head_dim,
                n_layers,
                target_layer,
                rope_theta,
                eps,
                inferred,
            },
            path: path.to_string(),
        })
    }

    /// Dequantizes a 2-D tensor to row-major f32 `[rows][cols]`.
    pub fn matrix(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self
            .reader
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let n: usize = info.dims.iter().map(|d| *d as usize).product();
        let raw = self
            .reader
            .get_tensor_data(name)
            .ok_or_else(|| format!("no data for tensor '{}'", name))?;
        let mut out = vec![0.0f32; n];
        dequantize_tensor_chunk_into(info.tensor_type, raw, n, &mut out)
            .map_err(|e| format!("dequantize '{}': {}", name, e))?;
        Ok(out)
    }

    /// Norm weight vector (1-D tensor).
    pub fn vector(&self, name: &str) -> Result<Vec<f32>, String> {
        self.matrix(name)
    }

    /// Runs the real model over the fixed corpus and captures post-RMSNorm FFN
    /// inputs at `target_layer`. Deterministic: single-threaded, fixed order.
    pub fn capture_inputs(&self, want: usize) -> Result<(Vec<Vec<f32>>, CaptureSource), String> {
        let cfg = &self.cfg;
        let tok = match VersorCTokenizer::from_gguf_reader(&self.reader) {
            Some(t) => t,
            None => return Err("tokenizer unavailable from GGUF".to_string()),
        };
        let ids = tok.encode(CORPUS);
        if ids.is_empty() {
            return Err("corpus tokenized to zero tokens".to_string());
        }
        let seq = want.min(ids.len());

        let embd = self.matrix("token_embd.weight")?;
        let vocab = self.reader.tensors["token_embd.weight"].dims[1] as usize;

        let rope = RoPeTable::new(cfg.head_dim, seq + 8, cfg.rope_theta);
        let mut kv = KvCache::new(cfg.target_layer + 1, cfg.n_kv_heads, cfg.head_dim, seq + 8);

        let mut layers: Vec<GqaAttentionLayer> = (0..=cfg.target_layer)
            .map(|l| {
                GqaAttentionLayer::new(
                    l,
                    GqaConfig {
                        d_model: cfg.d_model,
                        n_heads: cfg.n_heads,
                        n_kv_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        rope_theta: cfg.rope_theta,
                        max_seq_len: seq + 8,
                    },
                )
            })
            .collect();

        let mut attn_norm_w = Vec::with_capacity(cfg.target_layer + 1);
        let mut ffn_norm_w = Vec::with_capacity(cfg.target_layer + 1);
        for l in 0..=cfg.target_layer {
            attn_norm_w.push(self.vector(&format!("blk.{}.attn_norm.weight", l))?);
            ffn_norm_w.push(self.vector(&format!("blk.{}.ffn_norm.weight", l))?);
        }

        // Dense f32 FFN matvecs for the layers we pass through (not measured here).
        let mut gate_w: Vec<Vec<f32>> = Vec::new();
        let mut up_w: Vec<Vec<f32>> = Vec::new();
        let mut down_w: Vec<Vec<f32>> = Vec::new();
        for l in 0..cfg.target_layer {
            gate_w.push(self.matrix(&format!("blk.{}.ffn_gate.weight", l))?);
            up_w.push(self.matrix(&format!("blk.{}.ffn_up.weight", l))?);
            down_w.push(self.matrix(&format!("blk.{}.ffn_down.weight", l))?);
        }

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let mut hid = vec![0.0f32; d];
        let mut norm = vec![0.0f32; d];
        let mut attn = vec![0.0f32; d];
        let mut gate = vec![0.0f32; d_ff];
        let mut up = vec![0.0f32; d_ff];
        let mut act = vec![0.0f32; d_ff];

        let mut out: Vec<Vec<f32>> = Vec::with_capacity(seq);
        for (pos, &id) in ids.iter().enumerate() {
            let tid = id as usize;
            if tid >= vocab {
                return Err(format!("token id {} outside vocabulary {}", tid, vocab));
            }
            hid.copy_from_slice(&embd[tid * d..(tid + 1) * d]);

            for l in 0..cfg.target_layer {
                rms_norm(&hid, &attn_norm_w[l], cfg.eps, &mut norm);
                attn.iter_mut().for_each(|v| *v = 0.0);
                layers[l].forward(
                    &norm,
                    pos,
                    &rope,
                    &mut kv.layers[l],
                    &self.reader,
                    &mut attn,
                )?;
                for i in 0..d {
                    hid[i] += attn[i];
                }
                rms_norm(&hid, &ffn_norm_w[l], cfg.eps, &mut norm);

                // Dense f32 FFN so the residual stream stays on the real manifold.
                for i in 0..d_ff {
                    let row = &gate_w[l][i * d..(i + 1) * d];
                    let mut acc = 0.0f32;
                    for j in 0..d {
                        acc += row[j] * norm[j];
                    }
                    gate[i] = acc;
                }
                for i in 0..d_ff {
                    let row = &up_w[l][i * d..(i + 1) * d];
                    let mut acc = 0.0f32;
                    for j in 0..d {
                        acc += row[j] * norm[j];
                    }
                    up[i] = acc;
                }
                for i in 0..d_ff {
                    let g = gate[i];
                    act[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                for j in 0..d {
                    let mut acc = 0.0f32;
                    for i in 0..d_ff {
                        acc += down_w[l][j * d_ff + i] * act[i];
                    }
                    hid[j] += acc;
                }
            }

            // Capture point: the post-RMSNorm input the target layer sees.
            rms_norm(&hid, &attn_norm_w[cfg.target_layer], cfg.eps, &mut norm);
            attn.iter_mut().for_each(|v| *v = 0.0);
            layers[cfg.target_layer].forward(
                &norm,
                pos,
                &rope,
                &mut kv.layers[cfg.target_layer],
                &self.reader,
                &mut attn,
            )?;
            for i in 0..d {
                hid[i] += attn[i];
            }
            rms_norm(&hid, &ffn_norm_w[cfg.target_layer], cfg.eps, &mut norm);
            out.push(norm.clone());
        }

        Ok((out, CaptureSource::ModelForward))
    }
}

/// FNV-1a over the cached byte payload — stable across runs and hosts.
pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub const INPUT_CACHE_MAGIC: u32 = 0x4352_5543; // "CRUC"

/// Loads captured inputs from the cache, verifying shape and content hash.
pub fn load_cached_inputs(dir: &Path, n: usize, d: usize) -> Option<Vec<Vec<f32>>> {
    let path = dir.join("inputs.bin");
    let mut f = std::fs::File::open(&path).ok()?;
    let mut head = [0u8; 32];
    f.read_exact(&mut head).ok()?;
    let magic = u32::from_le_bytes(head[0..4].try_into().ok()?);
    let cn = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
    let cd = u32::from_le_bytes(head[8..12].try_into().ok()?) as usize;
    let stored_hash = u64::from_le_bytes(head[16..24].try_into().ok()?);
    if magic != INPUT_CACHE_MAGIC || cn != n || cd != d {
        return None;
    }
    let mut body = Vec::with_capacity(n * d * 4);
    f.read_to_end(&mut body).ok()?;
    if body.len() != n * d * 4 {
        return None;
    }
    if content_hash(&body) != stored_hash {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for chunk in body.chunks_exact(d * 4) {
        let mut v = Vec::with_capacity(d);
        for c in chunk.as_chunks::<4>().0 {
            v.push(f32::from_le_bytes(*c));
        }
        out.push(v);
    }
    Some(out)
}

/// Writes the input cache with a content hash header.
pub fn store_cached_inputs(dir: &Path, inputs: &[Vec<f32>]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let n = inputs.len();
    let d = inputs.first().map(|v| v.len()).unwrap_or(0);
    let mut body = Vec::with_capacity(n * d * 4);
    for v in inputs {
        for &x in v {
            body.extend_from_slice(&x.to_le_bytes());
        }
    }
    let hash = content_hash(&body);
    let mut out = Vec::with_capacity(32 + body.len());
    out.extend_from_slice(&INPUT_CACHE_MAGIC.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(d as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&hash.to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&body);
    std::fs::write(dir.join("inputs.bin"), out)
}

/// ChaCha8 fill used only when the real capture is impossible. Never silent:
/// the caller must surface `CaptureSource::Synthetic` in the report.
pub fn synthetic_inputs(n: usize, d: usize) -> Vec<Vec<f32>> {
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(super::SYNTHETIC_INPUT_SEED);
    (0..n)
        .map(|_| (0..d).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect())
        .collect()
}

/// Default artefact directory: `<workspace>/target/crucible`.
pub fn artefact_dir() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop(); // crate dir -> workspace
    p.pop();
    p.push("target");
    p.push("crucible");
    p
}
