// ============================================================================
// VERSORC-AUDIT: BATCHED VULKAN PREFILL NUMERICAL PARITY & THROUGHPUT BENCHMARK
// License: Apache-2.0
//
// Empirical hardware verification comparing:
//   1. Sequential token-by-token prefill (`forward_with_logits` loop, M = 1)
//   2. Batched Vulkan GEMM prefill (`prefill_at` -> `forward_prefill_chunk`, TILE_M = 8)
//
// Tests both VrcAsym64 (4.50 bpw) and Clifford3 (4.00 bpw) on physical Vulkan GPU
// silicon, asserting exact argmax parity, cosine similarity >= 0.9999, and measuring
// real hardware prefill speedup across 16, 32, and 64 token prompts.
// ============================================================================

use std::path::Path;
use std::time::Instant;
use versorc_core::gguf::{f32_to_f16_bits, quantize_asym64_refined};
use versorc_core::vrc::{
    VrcAutonomousDenseLayerPayload, VrcAutonomousHeader, VrcAutonomousWriter, VrcBpeMergeEntry,
    VrcGlobalTensorsHeader, VrcMoeExpertPayload, VrcMoeLayerPayload, VrcTokenizerHeader,
    VRC_AUTONOMOUS_ARCH_GRANITEMOE, VRC_CLIFFORD3_DEFAULT_SEED, VRC_EXPERT_FORMAT_ASYM64,
    VRC_EXPERT_FORMAT_CLIFFORD3, VRC_EXPERT_FORMAT_CLIFFORD3_G64,
    VRC_EXPERT_FORMAT_CLIFFORD4_DP4A, VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT,
    VRC_FLAG_AUTONOMOUS_ARCH_SHIFT, VRC_FLAG_AUTONOMOUS_CLIFFORD3,
    VRC_FLAG_AUTONOMOUS_CLIFFORD3_G64, VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A,
    VRC_FLAG_AUTONOMOUS_MOE, VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT,
    VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB, VRC_FLAG_AUTONOMOUS_QK_NORM,
    VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD, VRC_FLAG_AUTONOMOUS_ROPE_NEOX, VRC_MAGIC_V6,
    VRC_TENSOR_FORMAT_ASYM64, VRC_TENSOR_FORMAT_CLIFFORD3, VRC_TENSOR_FORMAT_CLIFFORD3_G64,
    VRC_TENSOR_FORMAT_CLIFFORD4_DP4A, VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
};
use versorc_math::quantization::{
    Clifford3BitCacheLine64, Clifford3G64Pair128, Clifford4Dp4aPair128,
};
use versorc_math::versor::DyadicWalshVersor;
use versorc_runtime::deepseek::DeepSeekModel;

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

fn argmax(logits: &[f32]) -> (usize, f32) {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
}

fn det_weights(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let mut state = seed ^ 0x9E3779B97F4A7C15;
    for v in out.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((state >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        *v = u * scale;
    }
    out
}

fn encode_matrix_fmt(weights: &[f32], rows: usize, cols: usize, fmt: u32, seed: u64) -> Vec<u8> {
    if fmt == VRC_TENSOR_FORMAT_ASYM64 {
        let mut packed = Vec::new();
        for row in weights.chunks_exact(cols) {
            packed.extend_from_slice(&quantize_asym64_refined(row, 2).expect("asym64 quant"));
        }
        return packed;
    }
    let padded_cols = cols.div_ceil(128) * 128;
    let versor = DyadicWalshVersor::new(padded_cols, seed);
    let mut row_buf = vec![0.0f32; padded_cols];
    match fmt {
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => {
            let mut pairs = Vec::with_capacity(rows * (padded_cols / 128));
            for row in weights.chunks_exact(cols) {
                row_buf[..cols].copy_from_slice(row);
                if padded_cols > cols {
                    row_buf[cols..].fill(0.0);
                }
                versor.apply_in_place(&mut row_buf);
                for blk in row_buf.chunks_exact(128) {
                    let arr: &[f32; 128] = blk.try_into().unwrap();
                    pairs.push(Clifford3G64Pair128::pack_128_refined(arr));
                }
            }
            Clifford3G64Pair128::slice_to_le_bytes(&pairs)
        }
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => {
            let mut pairs = Vec::with_capacity(rows * (padded_cols / 128));
            for row in weights.chunks_exact(cols) {
                row_buf[..cols].copy_from_slice(row);
                if padded_cols > cols {
                    row_buf[cols..].fill(0.0);
                }
                versor.apply_in_place(&mut row_buf);
                for blk in row_buf.chunks_exact(128) {
                    let arr: &[f32; 128] = blk.try_into().unwrap();
                    pairs.push(Clifford4Dp4aPair128::pack_128_refined(arr));
                }
            }
            Clifford4Dp4aPair128::slice_to_le_bytes(&pairs)
        }
        _ => {
            let mut lines = Vec::with_capacity(rows * (padded_cols / 128));
            for row in weights.chunks_exact(cols) {
                row_buf[..cols].copy_from_slice(row);
                if padded_cols > cols {
                    row_buf[cols..].fill(0.0);
                }
                versor.apply_in_place(&mut row_buf);
                for blk in row_buf.chunks_exact(128) {
                    let arr: &[f32; 128] = blk.try_into().unwrap();
                    lines.push(Clifford3BitCacheLine64::pack_128_refined(arr));
                }
            }
            Clifford3BitCacheLine64::slice_as_bytes(&lines).to_vec()
        }
    }
}

fn build_real_vrc6_fixture(path: &Path, clifford3: bool) {
    let fmt = if clifford3 {
        VRC_TENSOR_FORMAT_CLIFFORD3
    } else {
        VRC_TENSOR_FORMAT_ASYM64
    };
    build_real_vrc6_fixture_fmt(path, fmt);
}

fn build_real_vrc6_fixture_fmt(path: &Path, tensor_fmt: u32) {
    let n_layers = 4usize;
    let d_model = 1536usize;
    let n_heads = 24usize;
    let n_kv_heads = 8usize;
    let head_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let n_experts = 16usize;
    let top_k = 4usize;
    let n_ff = 512usize;
    let vocab_size = 512usize;
    let seed = VRC_CLIFFORD3_DEFAULT_SEED;

    let mut flags = VRC_FLAG_AUTONOMOUS_MOE
        | VRC_FLAG_AUTONOMOUS_ROPE_NEOX
        | VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT
        | VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB
        | VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT
        | (VRC_AUTONOMOUS_ARCH_GRANITEMOE << VRC_FLAG_AUTONOMOUS_ARCH_SHIFT);
    match tensor_fmt {
        VRC_TENSOR_FORMAT_CLIFFORD3 => flags |= VRC_FLAG_AUTONOMOUS_CLIFFORD3,
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => flags |= VRC_FLAG_AUTONOMOUS_CLIFFORD3_G64,
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => flags |= VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A,
        _ => {}
    }

    let header = VrcAutonomousHeader {
        magic: VRC_MAGIC_V6,
        version: VRC_VERSION_6,
        flags,
        n_layers: n_layers as u32,
        d_model: d_model as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_hidden_dim: n_ff as u32,
        moe_expert_dim: n_ff as u32,
        n_experts: n_experts as u32,
        n_experts_active: top_k as u32,
        n_shared_experts: 0,
        vocab_size: vocab_size as u32,
        header_blake3_prefix: 0,
        rope_freq_base: 10_000_000.0,
        rms_norm_eps: 1e-6,
        tokenizer_offset: 0,
        global_tensors_offset: 0,
        layer_table_offset: 0,
        moe_strata_offset: 0,
        total_file_bytes: 0,
        embedding_scale: 1.0,
        residual_scale: 1.0,
        attention_scale: 0.0,
        logit_scale: 1.0,
    };

    let mut offsets = Vec::with_capacity(vocab_size + 1);
    let mut pool = Vec::new();
    let mut scores = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        offsets.push(pool.len() as u32);
        let tok = format!("t{}", i);
        pool.extend_from_slice(tok.as_bytes());
        scores.push(0.0f32);
    }
    offsets.push(pool.len() as u32);

    let tok_header = VrcTokenizerHeader {
        string_pool_bytes: pool.len() as u64,
        string_offsets_offset: 0,
        string_pool_offset: 0,
        merges_table_offset: 0,
        token_scores_offset: 0,
        vocab_size: vocab_size as u32,
        n_merges: 0,
        bos_token_id: 1,
        eos_token_id: 2,
        pad_token_id: 0,
        tokenizer_type: 0,
    };

    let expert_fmt = match tensor_fmt {
        VRC_TENSOR_FORMAT_CLIFFORD3 => VRC_EXPERT_FORMAT_CLIFFORD3,
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => VRC_EXPERT_FORMAT_CLIFFORD3_G64,
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => VRC_EXPERT_FORMAT_CLIFFORD4_DP4A,
        _ => VRC_EXPERT_FORMAT_ASYM64,
    };

    let global_tensors = VrcGlobalTensorsHeader {
        token_embd_offset: 0,
        token_embd_bytes: 0,
        output_norm_offset: 0,
        output_norm_bytes: 0,
        output_weight_offset: 0,
        output_weight_bytes: 0,
        embd_format: VRC_TENSOR_FORMAT_FP16,
        output_format: tensor_fmt,
        versor_seed: seed,
    };

    let emb_f32 = det_weights(vocab_size, d_model, 101, 0.25);
    let mut emb_fp16 = Vec::with_capacity(vocab_size * d_model * 2);
    for &v in &emb_f32 {
        emb_fp16.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    let out_norm = vec![1.0f32; d_model];
    let lm_head_f32 = det_weights(vocab_size, d_model, 202, 0.05);
    let lm_head_bytes = encode_matrix_fmt(&lm_head_f32, vocab_size, d_model, tensor_fmt, seed);

    let mut dense = Vec::with_capacity(n_layers);
    let mut moe = Vec::with_capacity(n_layers);

    for l in 0..n_layers {
        let s = (l as u64 + 1) * 1000;
        let wq = encode_matrix_fmt(&det_weights(q_dim, d_model, s + 1, 0.04), q_dim, d_model, tensor_fmt, seed);
        let wk = encode_matrix_fmt(&det_weights(kv_dim, d_model, s + 2, 0.04), kv_dim, d_model, tensor_fmt, seed);
        let wv = encode_matrix_fmt(&det_weights(kv_dim, d_model, s + 3, 0.04), kv_dim, d_model, tensor_fmt, seed);
        let wo = encode_matrix_fmt(&det_weights(d_model, q_dim, s + 4, 0.04), d_model, q_dim, tensor_fmt, seed);

        dense.push(VrcAutonomousDenseLayerPayload {
            layer_idx: l as u32,
            attn_norm: vec![1.0f32; d_model],
            attn_q: wq,
            attn_k: wk,
            attn_v: wv,
            attn_out: wo,
            ffn_norm: vec![1.0f32; d_model],
            qk_norm: Vec::new(),
            format_flags: tensor_fmt,
        });

        let router_f32 = det_weights(n_experts, d_model, s + 5, 0.1);
        let router_bytes: Vec<u8> = router_f32
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let es = s + 100 + (e as u64) * 10;
            experts.push(VrcMoeExpertPayload {
                expert_idx: e as u32,
                gate_asym64: encode_matrix_fmt(&det_weights(n_ff, d_model, es + 1, 0.04), n_ff, d_model, tensor_fmt, seed),
                up_asym64: encode_matrix_fmt(&det_weights(n_ff, d_model, es + 2, 0.04), n_ff, d_model, tensor_fmt, seed),
                down_asym64: encode_matrix_fmt(&det_weights(d_model, n_ff, es + 3, 0.04), d_model, n_ff, tensor_fmt, seed),
                format_type: expert_fmt,
            });
        }

        moe.push(VrcMoeLayerPayload {
            layer_idx: l as u32,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            d_ff_exp: n_ff as u32,
            router_weights: router_bytes,
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts,
        });
    }

    let merges: Vec<VrcBpeMergeEntry> = Vec::new();
    VrcAutonomousWriter::write_to_file(
        path,
        header,
        tok_header,
        &offsets,
        &pool,
        &merges,
        &scores,
        global_tensors,
        &emb_fp16,
        &out_norm,
        &lm_head_bytes,
        &dense,
        Some(&moe),
    )
    .expect("Failed to write VRC6 test container");
}

fn run_parity_and_bench_on_model(vrc_path: &str, label: &str, require_vram: bool) {
    println!("\n======================================================================");
    println!("  AUDIT: BATCHED VULKAN PREFILL PARITY & SPEEDUP ({})", label);
    println!("  Model: {}", vrc_path);
    println!("======================================================================");

    let mut model = DeepSeekModel::open_autonomous(vrc_path, 512, true)
        .expect("Failed to open autonomous .vrc model");

    if model.full_model_pipeline.is_none() {
        if require_vram {
            panic!("Expected 100% VRAM full_model_pipeline to be active for {}", label);
        } else {
            eprintln!(
                "[SKIP] {} did not fit 100% in free VRAM right now; skipping full-model check.",
                label
            );
            return;
        }
    }

    let vocab = model
        .full_model_pipeline
        .as_ref()
        .map(|p| p.cfg.vocab_size)
        .unwrap_or(512)
        .max(64) as u32;
    let prompt_64: Vec<u32> = (0..64u32).map(|i| 1 + ((i * 37) % (vocab - 1))).collect();
    let probe_token: u32 = 42 % vocab;

    // Warmup
    model.forward_with_logits(1, 0, false).expect("warmup");
    model.reset_cache();

    // 1. Sequential baseline (M = 1)
    let t_seq = Instant::now();
    for (pos, &tok) in prompt_64.iter().enumerate() {
        model
            .forward_with_logits(tok, pos, false)
            .expect("seq prefill step");
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;
    let seq_tok_s = (prompt_64.len() as f64) / (seq_ms / 1e3);

    model
        .forward_with_logits(probe_token, prompt_64.len(), true)
        .expect("seq probe logits");
    let seq_logits = model.logits.clone();
    let (seq_top, seq_val) = argmax(&seq_logits);

    // 2. Warmup batched pipeline
    model.reset_cache();
    model.prefill_at(&prompt_64[..16], 0).expect("batch warmup");

    for &len in &[16usize, 32, 64] {
        model.reset_cache();
        let t_b = Instant::now();
        let next_pos = model
            .prefill_at(&prompt_64[..len], 0)
            .expect("batched prefill");
        let b_ms = t_b.elapsed().as_secs_f64() * 1e3;
        assert_eq!(next_pos, len);
        println!(
            "  [Batched Prefill len={:2}] {:7.2} ms => {:7.1} tok/s",
            len,
            b_ms,
            (len as f64) / (b_ms / 1e3)
        );
    }

    // 3. Timed 64-token batched prefill + numerical parity verification
    model.reset_cache();
    let t_batched = Instant::now();
    let next_pos = model
        .prefill_at(&prompt_64, 0)
        .expect("batched prefill 64");
    let batched_ms = t_batched.elapsed().as_secs_f64() * 1e3;
    let batched_tok_s = (prompt_64.len() as f64) / (batched_ms / 1e3);
    assert_eq!(next_pos, prompt_64.len());

    model
        .forward_with_logits(probe_token, prompt_64.len(), true)
        .expect("batched probe logits");
    let batched_logits = model.logits.clone();
    let (batched_top, batched_val) = argmax(&batched_logits);

    let cos = cosine_similarity(&seq_logits, &batched_logits);
    let max_abs_diff = seq_logits
        .iter()
        .zip(batched_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!("----------------------------------------------------------------------");
    println!(
        "  Sequential 64-tok : {:7.2} ms ({:7.1} tok/s) | argmax={} ({:.5})",
        seq_ms, seq_tok_s, seq_top, seq_val
    );
    println!(
        "  Batched    64-tok : {:7.2} ms ({:7.1} tok/s) | argmax={} ({:.5})",
        batched_ms, batched_tok_s, batched_top, batched_val
    );
    println!("  Prefill Speedup   : {:.2}x", batched_tok_s / seq_tok_s);
    println!(
        "  Logit Parity      : cosine={:.7} | max_abs_diff={:.6}",
        cos, max_abs_diff
    );
    println!("======================================================================");

    assert_eq!(
        seq_top, batched_top,
        "[{}] Argmax diverged between sequential ({}) and batched ({}) prefill!",
        label, seq_top, batched_top
    );
    assert!(
        cos >= 0.9999,
        "[{}] Logit cosine similarity {} < 0.9999!",
        label,
        cos
    );
}

#[test]
fn test_batched_prefill_rtx4050_asym64_and_clifford3_parity_and_speedup() {
    let tmp = std::env::temp_dir();
    let asym_path = tmp.join("versorc_batched_prefill_asym64_4l.vrc");
    let c3_path = tmp.join("versorc_batched_prefill_clifford3_4l.vrc");

    build_real_vrc6_fixture(&asym_path, false);
    run_parity_and_bench_on_model(
        asym_path.to_str().unwrap(),
        "VRC6 4L d=1536 VrcAsym64 (4.50 bpw)",
        true,
    );
    let _ = std::fs::remove_file(&asym_path);

    build_real_vrc6_fixture(&c3_path, true);
    run_parity_and_bench_on_model(
        c3_path.to_str().unwrap(),
        "VRC6 4L d=1536 Clifford3 (4.00 bpw)",
        true,
    );
    let _ = std::fs::remove_file(&c3_path);
}

#[test]
fn test_clifford_v7_g64_and_dp4a_cpu_gpu_and_batched_parity() {
    let tmp = std::env::temp_dir();
    for &(fmt, tag, label, min_cpu_gpu_cos) in &[
        (
            VRC_TENSOR_FORMAT_CLIFFORD3_G64,
            "clifford3_g64",
            "VRC6 4L d=1536 Clifford3-G64 (3.25 bpw)",
            0.9999f64,
        ),
        (
            VRC_TENSOR_FORMAT_CLIFFORD4_DP4A,
            "clifford4_dp4a",
            "VRC6 4L d=1536 Clifford4-Sym-DP4A (4.25 bpw)",
            0.9985f64,
        ),
    ] {
        let path = tmp.join(format!("versorc_v7_parity_{}_{}.vrc", tag, std::process::id()));
        build_real_vrc6_fixture_fmt(&path, fmt);

        // 1. CPU vs GPU forward parity check across 4 tokens (covers Q/K/V/O, MoE Gate/Up/Down, LM head)
        let mut gpu_model = DeepSeekModel::open_autonomous(path.to_str().unwrap(), 512, true)
            .expect("open GPU model");
        assert!(
            gpu_model.full_model_pipeline.is_some(),
            "[{}] Expected full_model_pipeline active",
            label
        );
        let mut cpu_model = DeepSeekModel::open_autonomous(path.to_str().unwrap(), 512, false)
            .expect("open CPU model");
        cpu_model.full_model_pipeline = None;
        cpu_model.gpu_pipeline = None;
        cpu_model.fused_moe_pipeline = None;

        for (pos, &tok) in [7u32, 42, 133, 255].iter().enumerate() {
            let need_logits = pos == 3;
            gpu_model.forward_with_logits(tok, pos, need_logits).expect("gpu step");
            cpu_model.forward_with_logits(tok, pos, need_logits).expect("cpu step");
        }
        let cos_cpu_gpu = cosine_similarity(&cpu_model.logits, &gpu_model.logits);
        let (cpu_top, cpu_val) = argmax(&cpu_model.logits);
        let (gpu_top, gpu_val) = argmax(&gpu_model.logits);
        println!(
            "\n  [CPU vs GPU PARITY: {}] cos={:.7} | cpu_top={} ({:.5}) vs gpu_top={} ({:.5})",
            label, cos_cpu_gpu, cpu_top, cpu_val, gpu_top, gpu_val
        );
        assert!(
            cos_cpu_gpu >= min_cpu_gpu_cos,
            "[{}] CPU vs GPU cosine {:.7} < {:.4}",
            label,
            cos_cpu_gpu,
            min_cpu_gpu_cos
        );
        assert_eq!(
            cpu_top, gpu_top,
            "[{}] CPU argmax {} != GPU argmax {}",
            label, cpu_top, gpu_top
        );
        drop(gpu_model);
        drop(cpu_model);

        // 2. Sequential GPU vs Batched GPU prefill parity + real RTX 4050 throughput
        run_parity_and_bench_on_model(path.to_str().unwrap(), label, true);
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn test_batched_vulkan_prefill_real_disk_model_if_vram_available() {
    let vrc_path = std::env::var("VERSORC_BENCH_MODEL").ok().filter(|p| Path::new(p).exists()).or_else(|| {
        [
            "models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
            "../../models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
            "models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
            "../../models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
        ]
        .iter()
        .find(|p| Path::new(p).exists())
        .map(|s| s.to_string())
    });

    if let Some(p) = vrc_path {
        run_parity_and_bench_on_model(&p, "Disk Autonomous VRC6 Model", false);
    }
}

#[test]
fn test_splitk_sdpa_rtx4050_parity_and_multislot_kv_prefix_pool() {
    let tmp = std::env::temp_dir();
    let vrc_path = tmp.join(format!(
        "versorc_splitk_kvpool_4l_{}.vrc",
        std::process::id()
    ));
    build_real_vrc6_fixture(&vrc_path, false);

    let mut model =
        DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 2048, false)
            .expect("open_autonomous 2048");

    if model.full_model_pipeline.is_none() {
        println!("[SKIP] Vulkan full_model_pipeline unavailable; skipping GPU Split-K & VRAM DMA KV pool check.");
        let _ = std::fs::remove_file(&vrc_path);
        return;
    }

    let (d, vocab, n_layers, top_k) = {
        let fp = model.full_model_pipeline.as_ref().unwrap();
        (fp.cfg.d_model, fp.cfg.vocab_size, fp.cfg.n_layers, fp.cfg.top_k)
    };

    let prompt_1536: Vec<u32> = (0..1536u32)
        .map(|i| 1 + ((i.wrapping_mul(41) + 7) % ((vocab as u32) - 1)))
        .collect();
    let probe_token: u32 = 37 % (vocab as u32);

    // Extract FP16 embedding for probe_token directly from autonomous .vrc
    let mut probe_embd = vec![0.0f32; d];
    {
        let vrc = model.vrc_autonomous.as_ref().unwrap();
        let raw_emb = vrc.token_embd_bytes();
        let bpr = d * 2;
        let tid = probe_token as usize;
        versorc_core::gguf::dequantize_tensor_chunk_into(
            1,
            &raw_emb[tid * bpr..(tid + 1) * bpr],
            d,
            &mut probe_embd,
        )
        .expect("dequant probe embd");
    }

    println!("\n======================================================================");
    println!("  SPLIT-K FLASHDECODING SDPA & MULTI-SLOT VRAM KV POOL AUDIT");
    println!("======================================================================");

    // ---- PART A: Split-K FlashDecoding SDPA Parity (pos=512 and pos=1536) ----
    let next_512 = model.prefill_at(&prompt_1536[..512], 0).expect("prefill 512");
    assert_eq!(next_512, 512);

    let mut logits_single = vec![0.0f32; vocab];
    let mut logits_splitk = vec![0.0f32; vocab];
    let mut logits_auto = vec![0.0f32; vocab];
    let mut trace_single = vec![0u32; n_layers * top_k];
    let mut trace_splitk = vec![0u32; n_layers * top_k];
    let mut trace_auto = vec![0u32; n_layers * top_k];

    {
        let fp = model.full_model_pipeline.as_ref().unwrap();
        fp.forward_full_token_with_splitk_override(
            &probe_embd,
            512,
            true,
            &mut logits_single,
            &mut trace_single,
            Some(false),
        )
        .expect("single-pass pos=512");
        fp.forward_full_token_with_splitk_override(
            &probe_embd,
            512,
            true,
            &mut logits_splitk,
            &mut trace_splitk,
            Some(true),
        )
        .expect("split-k pos=512");
    }

    let cos_512 = cosine_similarity(&logits_single, &logits_splitk);
    let max_diff_512 = logits_single
        .iter()
        .zip(logits_splitk.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let (top_s512, _) = argmax(&logits_single);
    let (top_k512, _) = argmax(&logits_splitk);
    println!(
        "  [pos= 512] Split-K vs Single-Pass: cosine={:.7} | max_abs_diff={:.6} | argmax={}=={}",
        cos_512, max_diff_512, top_s512, top_k512
    );
    assert_eq!(top_s512, top_k512, "Split-K argmax diverged at pos=512");
    assert_eq!(trace_single, trace_splitk, "Routed experts diverged at pos=512");
    assert!(cos_512 >= 0.99999, "Split-K cosine at pos=512 too low: {}", cos_512);
    assert!(max_diff_512 < 1e-3, "Split-K max_abs_diff at pos=512 too high: {}", max_diff_512);

    // Extend to pos=1536 and verify parity + measure median decode latency
    let next_1536 = model
        .prefill_at(&prompt_1536[512..1536], 512)
        .expect("prefill 512..1536");
    assert_eq!(next_1536, 1536);

    {
        let fp = model.full_model_pipeline.as_ref().unwrap();
        fp.forward_full_token_with_splitk_override(
            &probe_embd,
            1536,
            true,
            &mut logits_single,
            &mut trace_single,
            Some(false),
        )
        .expect("single-pass pos=1536");
        fp.forward_full_token_with_splitk_override(
            &probe_embd,
            1536,
            true,
            &mut logits_splitk,
            &mut trace_splitk,
            Some(true),
        )
        .expect("split-k pos=1536");
        fp.forward_full_token_with_splitk_override(
            &probe_embd,
            1536,
            true,
            &mut logits_auto,
            &mut trace_auto,
            None,
        )
        .expect("auto-dispatch pos=1536");

        let cos_1536 = cosine_similarity(&logits_single, &logits_splitk);
        let max_diff_1536 = logits_single
            .iter()
            .zip(logits_splitk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let (top_s1536, _) = argmax(&logits_single);
        let (top_k1536, _) = argmax(&logits_splitk);
        let (top_a1536, _) = argmax(&logits_auto);
        println!(
            "  [pos=1536] Split-K vs Single-Pass: cosine={:.7} | max_abs_diff={:.6} | argmax={}=={}=={}",
            cos_1536, max_diff_1536, top_s1536, top_k1536, top_a1536
        );
        assert_eq!(top_s1536, top_k1536, "Split-K argmax diverged at pos=1536");
        assert_eq!(top_s1536, top_a1536, "Auto-Split-K argmax diverged at pos=1536");
        assert!(cos_1536 >= 0.99999, "Split-K cosine at pos=1536 too low: {}", cos_1536);
        assert!(max_diff_1536 < 1e-3, "Split-K max_abs_diff at pos=1536 too high: {}", max_diff_1536);

        // Warmup + timed comparison at pos=1536
        for _ in 0..5 {
            fp.forward_full_token_with_splitk_override(
                &probe_embd,
                1536,
                true,
                &mut logits_single,
                &mut trace_single,
                Some(false),
            )
            .unwrap();
            fp.forward_full_token_with_splitk_override(
                &probe_embd,
                1536,
                true,
                &mut logits_splitk,
                &mut trace_splitk,
                Some(true),
            )
            .unwrap();
        }
        let iters = 25usize;
        let mut t_single_ms = Vec::with_capacity(iters);
        let mut t_splitk_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            fp.forward_full_token_with_splitk_override(
                &probe_embd,
                1536,
                true,
                &mut logits_single,
                &mut trace_single,
                Some(false),
            )
            .unwrap();
            t_single_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            fp.forward_full_token_with_splitk_override(
                &probe_embd,
                1536,
                true,
                &mut logits_splitk,
                &mut trace_splitk,
                Some(true),
            )
            .unwrap();
            t_splitk_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_single_ms.sort_by(|a, b| a.total_cmp(b));
        t_splitk_ms.sort_by(|a, b| a.total_cmp(b));
        let med_single = t_single_ms[iters / 2];
        let med_splitk = t_splitk_ms[iters / 2];
        println!(
            "  [pos=1536] Full-token median: single={:.3} ms vs split-k={:.3} ms (ratio={:.2}x)",
            med_single,
            med_splitk,
            med_single / med_splitk
        );
    }

    // ---- PART B: Multi-Slot VRAM DMA KV Prefix Pool Round-Trip ----
    model.reset_cache();
    let conv_a: Vec<u32> = (0..257u32).map(|i| 2 + (i % 120)).collect();
    let conv_b: Vec<u32> = (0..65u32).map(|i| 200 + (i % 120)).collect();

    let (pos_a, reused_a) = model.prefill_cached(&conv_a).expect("prefill conv_a");
    assert_eq!((pos_a, reused_a), (256, 0));
    model
        .forward_with_logits(conv_a[256], 256, true)
        .expect("probe conv_a");
    let logits_a_ref = model.logits.clone();
    let (top_a_ref, _) = argmax(&logits_a_ref);

    // Interleave divergent sidecar request (conv_b) -> conv_a must snapshot via Vulkan DMA
    let (pos_b, reused_b) = model.prefill_cached(&conv_b).expect("prefill conv_b");
    assert_eq!((pos_b, reused_b), (64, 0));
    let (slots_b, bytes_b, hits_b) = model.kv_prefix_pool_stats();
    assert_eq!(slots_b, 1, "conv_a must be snapshotted in KV prefix pool");
    assert!(bytes_b > 0);
    assert_eq!(hits_b, 0);

    // Return to conv_a -> must restore 256 KV tokens from host DRAM into VRAM via DMA
    let t_restore = Instant::now();
    let (pos_a2, reused_a2) = model.prefill_cached(&conv_a).expect("restore conv_a");
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        (pos_a2, reused_a2),
        (256, 256),
        "conv_a must reuse all 256 tokens from KV prefix pool"
    );
    let (slots_restored, bytes_restored, hits_restored) = model.kv_prefix_pool_stats();
    assert_eq!(slots_restored, 2, "both conv_a and conv_b must reside in KV pool");
    assert_eq!(hits_restored, 1, "expected 1 KV pool DMA restore hit");

    model
        .forward_with_logits(conv_a[256], 256, true)
        .expect("probe restored conv_a");
    let cos_restore = cosine_similarity(&logits_a_ref, &model.logits);
    let max_diff_restore = logits_a_ref
        .iter()
        .zip(model.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let (top_a_restored, _) = argmax(&model.logits);

    println!(
        "  [VRAM KV Pool DMA] 256-tok restore: {:.2} ms | slots={} ({:.2} MiB) | hits={} | cosine={:.7} | max_diff={:.6} | argmax={}=={}",
        restore_ms,
        slots_restored,
        (bytes_restored as f64) / (1024.0 * 1024.0),
        hits_restored,
        cos_restore,
        max_diff_restore,
        top_a_ref,
        top_a_restored
    );
    println!("======================================================================");

    assert_eq!(top_a_ref, top_a_restored, "Restored KV pool argmax diverged");
    assert!(
        cos_restore >= 0.99999 && max_diff_restore < 1e-4,
        "VRAM DMA KV pool restore parity failed: cos={}, max_diff={}",
        cos_restore,
        max_diff_restore
    );

    let _ = std::fs::remove_file(&vrc_path);
}

/// Empirical hardware parity audit for Strata Engine v2 (Partial-VRAM Full GPU Graph):
/// Compares 100%-VRAM vs 50%-VRAM Sequential vs 50%-VRAM Balanced (Colibri Overlap)
/// across BOTH single-token decode AND batched prefill (B=16) for BOTH `VrcAsym64` and
/// `Clifford4-Sym-DP4A`.
#[test]
fn test_strata_v2_partial_vram_parity_asym64_and_clifford4_dp4a() {
    for &(label, fmt) in &[
        ("VrcAsym64", VRC_TENSOR_FORMAT_ASYM64),
        ("Clifford4-DP4A", VRC_TENSOR_FORMAT_CLIFFORD4_DP4A),
    ] {
        let vrc_path = std::env::temp_dir().join(format!(
            "versorc_audit_strata_v2_parity_{}_{}.vrc",
            fmt,
            std::process::id()
        ));
        build_real_vrc6_fixture_fmt(&vrc_path, fmt);
        let path_str = vrc_path.to_str().unwrap();

        let prompt: Vec<u32> = (0..16u32).map(|i| 3 + ((i * 19) % 400)).collect();
        let probe_tok: u32 = 42;

        // 1. 100%-VRAM Reference (64/64 experts)
        std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
        std::env::remove_var("VERSORC_VRAM_PLACEMENT");
        let mut m_full =
            DeepSeekModel::open_autonomous(path_str, 512, false).expect("open 100%-VRAM reference");
        assert!(
            m_full
                .full_model_pipeline
                .as_ref()
                .is_some_and(|p| !p.has_offloaded_experts),
            "[{}] expected 100%-VRAM pipeline for reference",
            label
        );
        // Single-token decode reference (pos 0, 1, 2)
        m_full.forward_with_logits(prompt[0], 0, false).unwrap();
        m_full.forward_with_logits(prompt[1], 1, false).unwrap();
        m_full.forward_with_logits(probe_tok, 2, true).unwrap();
        let ref_decode_logits = m_full.logits.clone();
        let (ref_decode_top, _) = argmax(&ref_decode_logits);

        // Batched prefill (B=16) + probe decode reference
        m_full.reset_cache();
        let pos_full = m_full.prefill_at(&prompt, 0).expect("100%-VRAM prefill");
        assert_eq!(pos_full, prompt.len());
        m_full
            .forward_with_logits(probe_tok, pos_full, true)
            .expect("100%-VRAM post-prefill probe");
        let ref_prefill_logits = m_full.logits.clone();
        let (ref_prefill_top, _) = argmax(&ref_prefill_logits);
        drop(m_full);

        // 2. Partial-VRAM Sequential & Balanced (32/64 = 50% VRAM, 50% DRAM)
        for placement in ["clustered", "sequential", "balanced"] {
            std::env::set_var("VERSORC_VRAM_MAX_SLOTS", "32");
            std::env::set_var("VERSORC_VRAM_PLACEMENT", placement);
            let mut m_part = DeepSeekModel::open_autonomous(path_str, 512, false)
                .expect("open 50%-VRAM Strata v2 model");
            assert!(
                m_part
                    .full_model_pipeline
                    .as_ref()
                    .is_some_and(|p| p.has_offloaded_experts),
                "[{} / {}] expected Partial-VRAM Strata v2 pipeline",
                label,
                placement
            );

            // Decode parity
            m_part.forward_with_logits(prompt[0], 0, false).unwrap();
            m_part.forward_with_logits(prompt[1], 1, false).unwrap();
            m_part.forward_with_logits(probe_tok, 2, true).unwrap();
            let cos_dec = cosine_similarity(&ref_decode_logits, &m_part.logits);
            let (top_dec, _) = argmax(&m_part.logits);

            // Batched prefill parity
            m_part.reset_cache();
            let pos_part = m_part.prefill_at(&prompt, 0).expect("50%-VRAM prefill");
            assert_eq!(pos_part, prompt.len());
            m_part
                .forward_with_logits(probe_tok, pos_part, true)
                .expect("50%-VRAM post-prefill probe");
            let cos_pre = cosine_similarity(&ref_prefill_logits, &m_part.logits);
            let (top_pre, _) = argmax(&m_part.logits);

            // Live Online Zipf Hot-Expert Swap Parity (swaps experts live between RTX 4050 VRAM and Radeon 680M UMA!)
            for l in 0..m_part.cfg.n_layers {
                for e in 0..m_part.cfg.n_experts {
                    // Artificially boost DRAM experts so rebalance_vram_zipf performs real swaps
                    let id = versorc_tiering::BlockId::new(
                        l as u16,
                        e as u16,
                        versorc_tiering::BlockKind::RoutedExpert,
                    );
                    let in_vram = m_part
                        .tier_store
                        .as_ref()
                        .is_some_and(|s| s.get_vram_slot_info(&id).is_some());
                    m_part.zipf_expert_freq[l * m_part.cfg.n_experts + e] = if in_vram { 0 } else { 10 };
                }
            }
            let swaps = m_part.rebalance_vram_zipf();
            assert!(swaps > 0, "[{} / {}] expected live Zipf swaps > 0", label, placement);
            m_part.reset_cache();
            let pos_zipf = m_part.prefill_at(&prompt, 0).expect("post-Zipf prefill");
            m_part
                .forward_with_logits(probe_tok, pos_zipf, true)
                .expect("post-Zipf probe");
            let cos_zipf = cosine_similarity(&ref_prefill_logits, &m_part.logits);
            let (top_zipf, _) = argmax(&m_part.logits);

            println!(
                "[STRATA v2 PARITY | {} | 50% VRAM {}] decode cos={:.7} argmax={}=={} | prefill(B=16) cos={:.7} argmax={}=={} | post-Zipf({} swaps) cos={:.7} argmax={}=={}",
                label, placement, cos_dec, ref_decode_top, top_dec, cos_pre, ref_prefill_top, top_pre, swaps, cos_zipf, ref_prefill_top, top_zipf
            );

            assert_eq!(
                ref_prefill_top, top_zipf,
                "[{} / {}] post-Zipf argmax mismatch",
                label, placement
            );
            assert!(
                cos_zipf >= 0.9999,
                "[{} / {}] post-Zipf cosine {} < 0.9999",
                label,
                placement,
                cos_zipf
            );

            assert_eq!(
                ref_decode_top, top_dec,
                "[{} / {}] decode argmax mismatch",
                label, placement
            );
            assert!(
                cos_dec >= 0.9999,
                "[{} / {}] decode cosine {} < 0.9999",
                label,
                placement,
                cos_dec
            );
            assert_eq!(
                ref_prefill_top, top_pre,
                "[{} / {}] batched prefill argmax mismatch",
                label, placement
            );
            assert!(
                cos_pre >= 0.9999,
                "[{} / {}] batched prefill cosine {} < 0.9999",
                label,
                placement,
                cos_pre
            );
        }

        std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
        std::env::remove_var("VERSORC_VRAM_PLACEMENT");
        let _ = std::fs::remove_file(&vrc_path);
    }
}

fn kl_divergence_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    assert_eq!(p_logits.len(), q_logits.len());
    let max_p = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_p: f64 = p_logits.iter().map(|&v| ((v as f64) - max_p).exp()).sum();
    let sum_q: f64 = q_logits.iter().map(|&v| ((v as f64) - max_q).exp()).sum();
    let log_z_p = max_p + sum_p.ln();
    let log_z_q = max_q + sum_q.ln();
    let mut kl = 0.0f64;
    for (&lp, &lq) in p_logits.iter().zip(q_logits.iter()) {
        let log_p = (lp as f64) - log_z_p;
        let log_q = (lq as f64) - log_z_q;
        let p = log_p.exp();
        if p > 1e-15 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

fn quire_cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let dot = versorc_math::VrcQuire64::dot_f32_exact(a, b);
    let na = versorc_math::VrcQuire64::dot_f32_exact(a, a).sqrt();
    let nb = versorc_math::VrcQuire64::dot_f32_exact(b, b).sqrt();
    if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    }
}

/// Empirical hardware parity & KL-divergence audit for:
///   1. Pre-recorded reusable Full-VRAM VkCommandBuffer (`pos_buf`) vs dynamic recording (`VERSORC_DISABLE_PRERECORD=1`)
///      across BOTH single-pass (`pos < 256`) and Split-K FlashDecoding (`pos >= 256`).
///   2. Compressed VRAM KV-Cache modes (`Q8` 8.50 bpw & `TurboQuant64` 4.50 bpw) vs `FP16` reference
///      on real `Granite-1B-A400M` (`head_dim=64`) and `OLMoE-7B` (`head_dim=128`) models.
#[test]
fn test_prerecord_and_kv_cache_q8_turboquant_parity() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let models = [
        (
            "Granite-1B-A400M (hd=64)",
            root.join("models/granite-3.1-1b-a400m-clifford4-dp4a.vrc"),
        ),
        (
            "OLMoE-7B (hd=128)",
            root.join("models/olmoe-1b-7b-clifford4-dp4a.vrc"),
        ),
    ];

    for (label, model_path) in &models {
        if !model_path.exists() {
            eprintln!("[SKIP] {} not present at {}", label, model_path.display());
            continue;
        }
        let path_str = model_path.to_str().unwrap();
        // Exercise single-pass (pos=32), Split-K transition (pos=268), AND exact num_splits=8 Split-K (pos=1024)!
        let prompt_short: Vec<u32> = (0..32u32).map(|i| 100 + ((i * 37) % 8000)).collect();
        let prompt_long: Vec<u32> = (0..268u32).map(|i| 100 + ((i * 53) % 8000)).collect();
        let prompt_1024: Vec<u32> = (0..1024u32).map(|i| 100 + ((i * 71) % 8000)).collect();
        let probe_tok: u32 = 1024;

        // 1. Reference: FP16 KV + dynamic recording (VERSORC_DISABLE_PRERECORD=1)
        std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
        std::env::set_var("VERSORC_KV_CACHE", "f16");
        std::env::set_var("VERSORC_DISABLE_PRERECORD", "1");
        let (ref_short, ref_splitk, ref_1024) = {
            let mut m =
                DeepSeekModel::open_autonomous(path_str, 1536, false).expect("open fp16 ref");
            let p1 = m.prefill_at(&prompt_short, 0).expect("fp16 ref prefill short");
            m.forward_with_logits(probe_tok, p1, true).expect("fp16 ref short");
            let s_logits = m.logits.clone();

            m.reset_cache();
            let p2 = m.prefill_at(&prompt_long, 0).expect("fp16 ref prefill long");
            m.forward_with_logits(probe_tok, p2, true).expect("fp16 ref splitk");
            let l_logits = m.logits.clone();

            m.reset_cache();
            let p3 = m.prefill_at(&prompt_1024, 0).expect("fp16 ref prefill 1024");
            m.forward_with_logits(probe_tok, p3, true).expect("fp16 ref 1024");
            let k_logits = m.logits.clone();
            (s_logits, l_logits, k_logits)
        };
        let (ref_short_top, _) = argmax(&ref_short);
        let (ref_splitk_top, _) = argmax(&ref_splitk);
        let (ref_1024_top, _) = argmax(&ref_1024);

        // 2. Compare FP16 (prerecord=ON), Q8, and TurboQuant64
        std::env::remove_var("VERSORC_DISABLE_PRERECORD");
        for mode in ["f16", "q8", "turboquant"] {
            std::env::set_var("VERSORC_KV_CACHE", mode);
            let mut m = DeepSeekModel::open_autonomous(path_str, 1536, false)
                .unwrap_or_else(|e| panic!("open {} {}: {}", label, mode, e));
            let p1 = m.prefill_at(&prompt_short, 0).expect("prefill short");
            m.forward_with_logits(probe_tok, p1, true).expect("decode short");
            let s_logits = m.logits.clone();
            let (s_top, _) = argmax(&s_logits);

            m.reset_cache();
            let p2 = m.prefill_at(&prompt_long, 0).expect("prefill long");
            m.forward_with_logits(probe_tok, p2, true).expect("decode splitk");
            let l_logits = m.logits.clone();
            let (l_top, _) = argmax(&l_logits);

            m.reset_cache();
            let p3 = m.prefill_at(&prompt_1024, 0).expect("prefill 1024");
            m.forward_with_logits(probe_tok, p3, true).expect("decode 1024");
            let k_logits = m.logits.clone();
            let (k_top, _) = argmax(&k_logits);

            let cos_s = quire_cosine_similarity(&ref_short, &s_logits);
            let kl_s = kl_divergence_logits(&ref_short, &s_logits);
            let cos_l = quire_cosine_similarity(&ref_splitk, &l_logits);
            let kl_l = kl_divergence_logits(&ref_splitk, &l_logits);
            let cos_k = quire_cosine_similarity(&ref_1024, &k_logits);
            let kl_k = kl_divergence_logits(&ref_1024, &k_logits);

            println!(
                "[KV/PRERECORD PARITY | {} | kv={:<10}]\n  short (pos=32):   cos={:.7} KL={:.6} top={}=={}\n  splitk(pos=268):  cos={:.7} KL={:.6} top={}=={}\n  splitk(pos=1024): cos={:.7} KL={:.6} top={}=={}",
                label, mode,
                cos_s, kl_s, ref_short_top, s_top,
                cos_l, kl_l, ref_splitk_top, l_top,
                cos_k, kl_k, ref_1024_top, k_top
            );

            // Also verify Split-K vs Single-Pass internal self-consistency at pos=1024!
            {
                let mut sp_logits = vec![0.0f32; m.cfg.vocab];
                let mut sp_trace = vec![0u32; m.cfg.n_layers * m.cfg.top_k];
                let d = m.cfg.d_model;
                let mut emb = vec![0.0f32; d];
                if let Some(ref vrc) = m.vrc_autonomous {
                    let raw_emb = vrc.token_embd_bytes();
                    let bpr = d * 2;
                    let tid = probe_tok as usize;
                    versorc_core::gguf::dequantize_tensor_chunk_into(
                        1,
                        &raw_emb[tid * bpr..(tid + 1) * bpr],
                        d,
                        &mut emb,
                    )
                    .expect("dequant probe embd");
                    if m.cfg.embedding_scale != 1.0 {
                        for v in &mut emb {
                            *v *= m.cfg.embedding_scale;
                        }
                    }
                }
                if let Some(ref fp) = m.full_model_pipeline {
                    fp.forward_full_token_with_splitk_override(
                        &emb,
                        p3,
                        true,
                        &mut sp_logits,
                        &mut sp_trace,
                        Some(false),
                    )
                    .expect("single-pass self-consistency");
                    let cos_self = quire_cosine_similarity(&k_logits, &sp_logits);
                    let cos_sp_vs_ref = quire_cosine_similarity(&ref_1024, &sp_logits);
                    let kl_sp_vs_ref = kl_divergence_logits(&ref_1024, &sp_logits);
                    let (sp_top, _) = argmax(&sp_logits);
                    println!(
                        "  [SELF-CHECK {} splitk vs single-pass @ pos=1024]: cos={:.7} | single-pass vs f16_ref: cos={:.7} KL={:.6} top={}=={}",
                        mode, cos_self, cos_sp_vs_ref, kl_sp_vs_ref, ref_1024_top, sp_top
                    );
                }
            }

            if mode == "f16" {
                assert!(cos_s >= 0.999999, "{} f16 prerecord short cos={}", label, cos_s);
                assert!(cos_k >= 0.999999, "{} f16 prerecord 1024 (same 8 splits) cos={}", label, cos_k);
                assert!(cos_l >= 0.998, "{} f16 prerecord 268 (2 vs 8 splits) cos={}", label, cos_l);
                assert_eq!(ref_short_top, s_top, "{} f16 prerecord short top mismatch", label);
                assert_eq!(ref_1024_top, k_top, "{} f16 prerecord 1024 top mismatch", label);
            } else if mode == "q8" {
                assert!(cos_s >= 0.999, "{} q8 short cos={}", label, cos_s);
                assert!(cos_k >= 0.997, "{} q8 1024 cos={}", label, cos_k);
            } else {
                // TurboQuant64 (4.50 bpw, 3.56x compression): report exact cos & KL honestly
                assert!(cos_s >= 0.985, "{} turboquant short cos={}", label, cos_s);
            }
        }
    }
    std::env::remove_var("VERSORC_KV_CACHE");
    std::env::remove_var("VERSORC_DISABLE_PRERECORD");
}

fn build_qwen3_qknorm_fixture(path: &Path, per_head: bool) {
    let n_layers = 2usize;
    let d_model = 512usize;
    let n_heads = 8usize;
    let n_kv_heads = 4usize;
    let head_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let n_experts = 8usize;
    let top_k = 2usize;
    let n_ff = 256usize;
    let vocab_size = 256usize;
    let seed = VRC_CLIFFORD3_DEFAULT_SEED;
    let tensor_fmt = VRC_TENSOR_FORMAT_CLIFFORD4_DP4A;

    let mut flags = VRC_FLAG_AUTONOMOUS_MOE
        | VRC_FLAG_AUTONOMOUS_QK_NORM
        | VRC_FLAG_AUTONOMOUS_ROPE_NEOX
        | VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT
        | VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB
        | VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT
        | (versorc_core::vrc::VRC_AUTONOMOUS_ARCH_QWEN3NEXT << VRC_FLAG_AUTONOMOUS_ARCH_SHIFT)
        | VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A;
    if per_head {
        flags |= VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD;
    }

    let header = VrcAutonomousHeader {
        magic: VRC_MAGIC_V6,
        version: VRC_VERSION_6,
        flags,
        n_layers: n_layers as u32,
        d_model: d_model as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_hidden_dim: n_ff as u32,
        moe_expert_dim: n_ff as u32,
        n_experts: n_experts as u32,
        n_experts_active: top_k as u32,
        n_shared_experts: 0,
        vocab_size: vocab_size as u32,
        header_blake3_prefix: 0,
        rope_freq_base: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tokenizer_offset: 0,
        global_tensors_offset: 0,
        layer_table_offset: 0,
        moe_strata_offset: 0,
        total_file_bytes: 0,
        embedding_scale: 1.0,
        residual_scale: 1.0,
        attention_scale: 0.0,
        logit_scale: 1.0,
    };

    let mut offsets = Vec::with_capacity(vocab_size + 1);
    let mut pool = Vec::new();
    let mut scores = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        offsets.push(pool.len() as u32);
        let tok = format!("q{}", i);
        pool.extend_from_slice(tok.as_bytes());
        scores.push(0.0f32);
    }
    offsets.push(pool.len() as u32);

    let tok_header = VrcTokenizerHeader {
        string_pool_bytes: pool.len() as u64,
        string_offsets_offset: 0,
        string_pool_offset: 0,
        merges_table_offset: 0,
        token_scores_offset: 0,
        vocab_size: vocab_size as u32,
        n_merges: 0,
        bos_token_id: 1,
        eos_token_id: 2,
        pad_token_id: 0,
        tokenizer_type: 0,
    };
    let global_tensors = VrcGlobalTensorsHeader {
        token_embd_offset: 0,
        token_embd_bytes: 0,
        output_norm_offset: 0,
        output_norm_bytes: 0,
        output_weight_offset: 0,
        output_weight_bytes: 0,
        embd_format: VRC_TENSOR_FORMAT_FP16,
        output_format: tensor_fmt,
        versor_seed: seed,
    };

    let zmean = |rows: usize, cols: usize, sd: u64, scale: f32| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        let mut st = sd ^ 0x9E37_79B9_7F4A_7C15;
        for v in out.iter_mut() {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((st >> 32) as u32 as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            *v = u * scale;
        }
        out
    };

    let emb_f32 = zmean(vocab_size, d_model, 301, 0.5);
    let mut emb_fp16 = Vec::with_capacity(vocab_size * d_model * 2);
    for &v in &emb_f32 {
        emb_fp16.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    let out_norm = vec![1.0f32; d_model];
    let lm_head_f32 = zmean(vocab_size, d_model, 402, 0.25);
    let lm_head_bytes = encode_matrix_fmt(&lm_head_f32, vocab_size, d_model, tensor_fmt, seed);

    let mut dense = Vec::with_capacity(n_layers);
    let mut moe = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let s = (l as u64 + 1) * 5000;
        let mut wq_f = zmean(q_dim, d_model, s + 1, 0.15);
        for h in 0..n_heads {
            let mult = if h == 0 { 12.0 } else { 0.1 };
            for r in (h * head_dim)..((h + 1) * head_dim) {
                for c in 0..d_model {
                    wq_f[r * d_model + c] *= mult;
                }
            }
        }
        let mut wk_f = zmean(kv_dim, d_model, s + 2, 0.15);
        for h in 0..n_kv_heads {
            let mult = if h == 0 { 10.0 } else { 0.1 };
            for r in (h * head_dim)..((h + 1) * head_dim) {
                for c in 0..d_model {
                    wk_f[r * d_model + c] *= mult;
                }
            }
        }
        let wq = encode_matrix_fmt(&wq_f, q_dim, d_model, tensor_fmt, seed);
        let wk = encode_matrix_fmt(&wk_f, kv_dim, d_model, tensor_fmt, seed);
        let wv = encode_matrix_fmt(&zmean(kv_dim, d_model, s + 3, 0.35), kv_dim, d_model, tensor_fmt, seed);
        let wo = encode_matrix_fmt(&zmean(d_model, q_dim, s + 4, 0.35), d_model, q_dim, tensor_fmt, seed);

        let qn_hd: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i as f32) * 0.01).collect();
        let kn_hd: Vec<f32> = (0..head_dim).map(|i| 1.2 - (i as f32) * 0.008).collect();
        let mut qk_norm = Vec::with_capacity(q_dim + kv_dim);
        for _ in 0..n_heads {
            qk_norm.extend_from_slice(&qn_hd);
        }
        for _ in 0..n_kv_heads {
            qk_norm.extend_from_slice(&kn_hd);
        }

        dense.push(VrcAutonomousDenseLayerPayload {
            layer_idx: l as u32,
            attn_norm: vec![1.0f32; d_model],
            attn_q: wq,
            attn_k: wk,
            attn_v: wv,
            attn_out: wo,
            ffn_norm: vec![1.0f32; d_model],
            qk_norm,
            format_flags: tensor_fmt,
        });

        let router_f32 = det_weights(n_experts, d_model, s + 5, 0.12);
        let router_bytes: Vec<u8> = router_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let es = s + 100 + (e as u64) * 10;
            experts.push(VrcMoeExpertPayload {
                expert_idx: e as u32,
                gate_asym64: encode_matrix_fmt(&det_weights(n_ff, d_model, es + 1, 0.05), n_ff, d_model, tensor_fmt, seed),
                up_asym64: encode_matrix_fmt(&det_weights(n_ff, d_model, es + 2, 0.05), n_ff, d_model, tensor_fmt, seed),
                down_asym64: encode_matrix_fmt(&det_weights(d_model, n_ff, es + 3, 0.05), d_model, n_ff, tensor_fmt, seed),
                format_type: VRC_EXPERT_FORMAT_CLIFFORD4_DP4A,
            });
        }
        moe.push(VrcMoeLayerPayload {
            layer_idx: l as u32,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            d_ff_exp: n_ff as u32,
            router_weights: router_bytes,
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts,
        });
    }

    VrcAutonomousWriter::write_to_file(
        path,
        header,
        tok_header,
        &offsets,
        &pool,
        &[],
        &scores,
        global_tensors,
        &emb_fp16,
        &out_norm,
        &lm_head_bytes,
        &dense,
        Some(&moe),
    )
    .expect("write Qwen3 QK-Norm fixture");
}

#[test]
fn test_e8_dp4a_tier3_nvme_and_qknorm_per_head_parity() {
    std::env::remove_var("VERSORC_KV_CACHE");
    std::env::remove_var("VERSORC_DISABLE_PRERECORD");
    std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
    std::env::remove_var("VERSORC_MAX_UMA_SLOTS");
    std::env::remove_var("VERSORC_DISABLE_IGPU_OFFLOAD");
    std::env::remove_var("VERSORC_DISABLE_GPU");

    // --- PART 1: Qwen3 Per-Head QK-Norm GPU vs CPU Exact Parity ---
    {
        let p_head = std::env::temp_dir().join(format!("versorc_qkn_per_head_{}.vrc", std::process::id()));
        let p_full = std::env::temp_dir().join(format!("versorc_qkn_full_vec_{}.vrc", std::process::id()));
        build_qwen3_qknorm_fixture(&p_head, true);
        build_qwen3_qknorm_fixture(&p_full, false);
        let prompt = vec![3u32, 17, 42, 99, 121, 7, 13, 55];

        let (gpu_dec, gpu_pre) = {
            let mut m = DeepSeekModel::open_autonomous(p_head.to_str().unwrap(), 128, false)
                .expect("open per-head GPU");
            assert!(m.full_model_pipeline.as_ref().is_some_and(|p| p.cfg.qk_norm_per_head));
            for (i, &t) in prompt.iter().enumerate() {
                m.forward_with_logits(t, i, i + 1 == prompt.len()).unwrap();
            }
            let dec = m.logits.clone();
            m.reset_cache();
            let pos = m.prefill_at(&prompt[..prompt.len() - 1], 0).unwrap();
            m.forward_with_logits(*prompt.last().unwrap(), pos, true).unwrap();
            (dec, m.logits.clone())
        };

        std::env::set_var("VERSORC_DISABLE_GPU", "1");
        let cpu_dec = {
            let mut m = DeepSeekModel::open_autonomous(p_head.to_str().unwrap(), 128, false)
                .expect("open per-head CPU");
            assert!(m.full_model_pipeline.is_none());
            for (i, &t) in prompt.iter().enumerate() {
                m.forward_with_logits(t, i, i + 1 == prompt.len()).unwrap();
            }
            m.logits.clone()
        };
        std::env::remove_var("VERSORC_DISABLE_GPU");

        let gpu_fullvec = {
            let mut m = DeepSeekModel::open_autonomous(p_full.to_str().unwrap(), 128, false)
                .expect("open full-vec GPU");
            assert!(m.full_model_pipeline.as_ref().is_some_and(|p| !p.cfg.qk_norm_per_head));
            for (i, &t) in prompt.iter().enumerate() {
                m.forward_with_logits(t, i, i + 1 == prompt.len()).unwrap();
            }
            m.logits.clone()
        };

        let cos_gpu_cpu = quire_cosine_similarity(&cpu_dec, &gpu_dec);
        let cos_pre_dec = quire_cosine_similarity(&gpu_dec, &gpu_pre);
        let cos_perhead_vs_full = quire_cosine_similarity(&gpu_dec, &gpu_fullvec);
        println!(
            "[QK-NORM PER-HEAD PARITY] GPU vs CPU cos={:.7} | Prefill vs Decode cos={:.7} | Per-Head vs Full-Vec control cos={:.7}",
            cos_gpu_cpu, cos_pre_dec, cos_perhead_vs_full
        );
        assert!(cos_gpu_cpu >= 0.9999, "Qwen3 per-head QK-Norm GPU vs CPU mismatch: {}", cos_gpu_cpu);
        assert!(cos_pre_dec >= 0.9999, "Qwen3 per-head QK-Norm prefill vs decode mismatch: {}", cos_pre_dec);
        assert!(cos_perhead_vs_full < 0.99, "Expected per-head QK-Norm to differ from full-vector (got {})", cos_perhead_vs_full);

        let _ = std::fs::remove_file(&p_head);
        let _ = std::fs::remove_file(&p_full);
    }

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let olmoe_c4 = root.join("models/olmoe-1b-7b-clifford4-dp4a.vrc");
    let olmoe_e8 = root.join("models/olmoe-1b-7b-mixed-c4-e8.vrc");

    if !olmoe_c4.exists() {
        eprintln!("[SKIP] OLMoE-7B models not present");
        return;
    }

    let real_prompt = "Write a concise Rust function `fn fib(n: u32) -> u64` that computes the nth Fibonacci number iteratively:\n```rust\n";

    // --- PART 2: 100%-VRAM Reference vs 3-Tier (704 VRAM + 200 UMA + 120 NVMe io_uring) ---
    let (ref_logits, ref_top, prompt_ids, ref_gen_text) = {
        let mut m = DeepSeekModel::open_autonomous(olmoe_c4.to_str().unwrap(), 1024, false)
            .expect("open OLMoE-7B 100%-VRAM ref");
        let ids = m.tokenizer.encode(real_prompt);
        let pos = m.prefill_at(&ids[..ids.len() - 1], 0).unwrap();
        m.forward_with_logits(*ids.last().unwrap(), pos, true).unwrap();
        let logits = m.logits.clone();
        let (top, _) = argmax(&logits);
        let mut gen_ids = vec![top as u32];
        let mut cur_pos = pos + 1;
        let mut cur_tok = top as u32;
        for _ in 0..31 {
            m.forward_with_logits(cur_tok, cur_pos, true).unwrap();
            let (nxt, _) = argmax(&m.logits);
            gen_ids.push(nxt as u32);
            cur_tok = nxt as u32;
            cur_pos += 1;
        }
        let gen_text = m.tokenizer.decode(&gen_ids);
        (logits, top, ids, gen_text)
    };

    {
        std::env::set_var("VERSORC_VRAM_MAX_SLOTS", "704");
        std::env::set_var("VERSORC_VRAM_PLACEMENT", "sequential");
        std::env::set_var("VERSORC_MAX_UMA_SLOTS", "200");
        let mut m = DeepSeekModel::open_autonomous(olmoe_c4.to_str().unwrap(), 1024, false)
            .expect("open OLMoE-7B 3-Tier");
        let pos = m.prefill_at(&prompt_ids[..prompt_ids.len() - 1], 0).unwrap();
        m.forward_with_logits(*prompt_ids.last().unwrap(), pos, true).unwrap();
        let cos_3tier = quire_cosine_similarity(&ref_logits, &m.logits);
        let (top_3tier, _) = argmax(&m.logits);
        let hw = m.silicon_hardware_summary();
        println!(
            "[3-TIER NVME IO_URING PARITY | OLMoE-7B] 704 VRAM + 200 UMA + 120 NVMe -> cos={:.7} top={}=={} | io_uring reads={} ({:.1} MB)",
            cos_3tier,
            ref_top,
            top_3tier,
            hw.nvme_tier3_reads,
            (hw.nvme_tier3_bytes as f64) / 1_048_576.0
        );
        assert!(hw.nvme_tier3_reads > 0, "Expected Tier-3 NVMe io_uring reads > 0");
        assert!(cos_3tier >= 0.9999, "3-Tier NVMe parity mismatch cos={}", cos_3tier);
        assert_eq!(ref_top, top_3tier, "3-Tier NVMe argmax mismatch");
        std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
        std::env::remove_var("VERSORC_VRAM_PLACEMENT");
        std::env::remove_var("VERSORC_MAX_UMA_SLOTS");
    }

    // --- PART 3: Gosset E8-DP4A (2.25 bpw) iGPU UMA vs CPU Parity + Fidelity vs Clifford4 ---
    if olmoe_e8.exists() {
        std::env::set_var("VERSORC_VRAM_MAX_SLOTS", "704");
        std::env::set_var("VERSORC_VRAM_PLACEMENT", "sequential");

        let (e8_igpu_logits, e8_igpu_top, e8_gen_text) = {
            let mut m = DeepSeekModel::open_autonomous(olmoe_e8.to_str().unwrap(), 1024, false)
                .expect("open OLMoE-7B Mixed E8 iGPU");
            assert!(m.igpu_cold_moe.as_ref().is_some_and(|i| i.cfg.quant_type == 10));
            let pos = m.prefill_at(&prompt_ids[..prompt_ids.len() - 1], 0).unwrap();
            m.forward_with_logits(*prompt_ids.last().unwrap(), pos, true).unwrap();
            let logits = m.logits.clone();
            let (top, _) = argmax(&logits);
            let mut gen_ids = vec![top as u32];
            let mut cur_pos = pos + 1;
            let mut cur_tok = top as u32;
            for _ in 0..31 {
                m.forward_with_logits(cur_tok, cur_pos, true).unwrap();
                let (nxt, _) = argmax(&m.logits);
                gen_ids.push(nxt as u32);
                cur_tok = nxt as u32;
                cur_pos += 1;
            }
            let gen_text = m.tokenizer.decode(&gen_ids);
            (logits, top, gen_text)
        };

        std::env::set_var("VERSORC_DISABLE_IGPU_OFFLOAD", "1");
        let (e8_cpu_logits, e8_cpu_top) = {
            let mut m = DeepSeekModel::open_autonomous(olmoe_e8.to_str().unwrap(), 1024, false)
                .expect("open OLMoE-7B Mixed E8 CPU");
            assert!(m.igpu_cold_moe.is_none());
            let pos = m.prefill_at(&prompt_ids[..prompt_ids.len() - 1], 0).unwrap();
            m.forward_with_logits(*prompt_ids.last().unwrap(), pos, true).unwrap();
            let (top, _) = argmax(&m.logits);
            (m.logits.clone(), top)
        };
        std::env::remove_var("VERSORC_DISABLE_IGPU_OFFLOAD");
        std::env::remove_var("VERSORC_VRAM_MAX_SLOTS");
        std::env::remove_var("VERSORC_VRAM_PLACEMENT");

        let cos_e8_igpu_vs_cpu = quire_cosine_similarity(&e8_cpu_logits, &e8_igpu_logits);
        let cos_e8_vs_c4 = quire_cosine_similarity(&ref_logits, &e8_igpu_logits);
        let kl_e8_vs_c4 = kl_divergence_logits(&ref_logits, &e8_igpu_logits);
        println!(
            "[E8-DP4A PARITY & FIDELITY | OLMoE-7B]\n  Radeon 680M E8-DP4A iGPU vs Ryzen AVX2 CPU: cos={:.7} top={}=={}\n  Mixed (C4 L0..11 + E8 L11..16) vs Homogeneous C4: cos={:.7} KL={:.6} top={}=={}\n  [Clifford4 32-tok output]: {:?}\n  [Mixed E8  32-tok output]: {:?}",
            cos_e8_igpu_vs_cpu, e8_cpu_top, e8_igpu_top,
            cos_e8_vs_c4, kl_e8_vs_c4, ref_top, e8_igpu_top,
            ref_gen_text, e8_gen_text
        );
        assert!(
            cos_e8_igpu_vs_cpu >= 0.999,
            "E8-DP4A iGPU vs CPU parity mismatch cos={}",
            cos_e8_igpu_vs_cpu
        );
        assert_eq!(e8_cpu_top, e8_igpu_top, "E8-DP4A iGPU vs CPU argmax mismatch");
    }
}
