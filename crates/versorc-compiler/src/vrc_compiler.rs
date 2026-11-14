// ============================================================================
// VERSORC-COMPILER: AOT COMPILER FOR .VRC UNIFIED CONTAINER
// License: Apache-2.0
//
// Extracts co-activation graphs, isolates hot_static 15% energy neurons,
// fits closed-form Ridge predictor, and crystallizes 64B-aligned .vrc containers.
// ============================================================================

use std::path::Path;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::ridge::AnalyticRidgeSolver;
use crate::tiering_solver::{
    compute_dynamic_activation_impact, solve_optimal_tiering, NeuronTieringProfile,
};
use versorc_core::gguf::{
    dequantize_tensor_chunk_into, is_expert_tensor, quantize_asym64_refined, GgufMmapTensorReader,
};
use versorc_core::math::ip_rht::IpRht;
use versorc_core::quant::{
    quantize_2bit_rows, quantize_activation_blocks, quantize_int4_rows, saxpy_int4_nibbles,
    u2_dot_blocks_w, unpack_2bit_row,
};
use versorc_core::vrc::{
    align_to_64, VrcColdPayloadHeader, VrcFileWriter, VrcHeader, VrcLayerPayload,
    VrcMoeExpertPayload, VrcMoeLayerPayload, COLD_ENCODING_INT8_2BIT_INT4, HOT_BLOCK_MAGIC,
    HOT_HEADER_BYTES, HOT_LAYOUT_INT4, VRC_EXPERT_FORMAT_ASYM64, VRC_FLAG_MOE, VRC_MAGIC,
    VRC_ROTATION_SEED, VRC_VERSION,
};

#[inline(always)]
fn align_vec_64(buf: &mut Vec<u8>) {
    let aligned = align_to_64(buf.len());
    if aligned > buf.len() {
        buf.resize(aligned, 0u8);
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn u64s_as_bytes(words: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) }
}

fn load_layer_matrix(
    gguf: &GgufMmapTensorReader,
    name: &str,
    rows: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    let info = gguf.tensors.get(name)?;
    let bytes = gguf.get_tensor_data(name)?;
    let mut mat = vec![0.0f32; rows * cols];
    let bytes_per_row = bytes.len() / rows;
    for r in 0..rows {
        let start = r * bytes_per_row;
        let end = start + bytes_per_row;
        let mut row = vec![0.0f32; cols];
        if dequantize_tensor_chunk_into(info.tensor_type, &bytes[start..end], cols, &mut row)
            .is_err()
        {
            return None;
        }
        mat[r * cols..(r + 1) * cols].copy_from_slice(&row);
    }
    Some(mat)
}

/// Compiler options for AOT .vrc crystallization.
#[derive(Debug, Clone)]
pub struct VrcCompilerOptions {
    pub hot_ratio: f32,
    pub iir_lambda: f32,
    pub cluster_size: usize,
    pub max_layers: Option<usize>,
    pub hardware_topology: Option<crate::tiering_solver::HardwareMemoryTopology>,
    pub vram_budget_bytes: Option<usize>,
}

impl Default for VrcCompilerOptions {
    fn default() -> Self {
        Self {
            hot_ratio: 1.0,
            iir_lambda: 0.85,
            cluster_size: 256,
            max_layers: None,
            hardware_topology: None,
            vram_budget_bytes: None,
        }
    }
}

/// AOT crystallizer converting GGUF transformer models into deterministic .vrc containers.
pub struct VrcCompiler;

impl VrcCompiler {
    pub fn compile_autonomous<P: AsRef<Path>, Q: AsRef<Path>>(
        input_gguf: P,
        output_vrc: Q,
    ) -> Result<(), String> {
        crate::autonomous_compiler::VrcAutonomousCompiler::compile(input_gguf, output_vrc)
    }

    pub fn compile_autonomous_with_codec<P: AsRef<Path>, Q: AsRef<Path>>(
        input_gguf: P,
        output_vrc: Q,
        codec_mode: crate::autonomous_compiler::VrcCodecMode,
    ) -> Result<(), String> {
        crate::autonomous_compiler::VrcAutonomousCompiler::compile_with_codec(
            input_gguf, output_vrc, codec_mode,
        )
    }

    pub fn compile_from_gguf<P: AsRef<Path>, Q: AsRef<Path>>(
        input_gguf: P,
        output_vrc: Q,
        options: &VrcCompilerOptions,
    ) -> Result<(), String> {
        let t_start = Instant::now();
        let input_path_str = input_gguf.as_ref().to_string_lossy().to_string();

        println!("-------------------------------------------------------------------------------");
        println!("VERSORC AOT COMPILER: CRYSTALLIZING GGUF TO .VRC UNIFIED CONTAINER");
        println!("Deterministic 64-Byte Aligned Segmented Manifold with Closed-Form Ridge Routing");
        println!("-------------------------------------------------------------------------------");
        println!("  * Input GGUF:       {}", input_path_str);
        println!("  * Output .vrc:      {}", output_vrc.as_ref().display());
        println!(
            "  * Hot VRAM Ratio:   {:.1}% (INT4; ceiling {:.0}%)",
            options.hot_ratio * 100.0,
            Self::MAX_HOT_RATIO * 100.0
        );
        println!("  * IIR Lambda:       {:.2}", options.iir_lambda);
        println!("  * Superblock Size:  |c| = {}", options.cluster_size);

        let gguf = GgufMmapTensorReader::open(&input_path_str)
            .map_err(|e| format!("Failed to open GGUF file {}: {:?}", input_path_str, e))?;

        let (mut total_layers, d_model, d_ff) = gguf.infer_model_architecture();

        for name in gguf.tensors.keys() {
            if let Some(pos) = name.find("blk.") {
                let rest = &name[pos + 4..];
                if let Some(dot) = rest.find('.') {
                    if let Ok(layer_idx) = rest[..dot].parse::<usize>() {
                        total_layers = total_layers.max(layer_idx + 1);
                    }
                }
            }
        }

        let model_full_layers = total_layers;
        if let Some(limit) = options.max_layers {
            total_layers = total_layers.min(limit);
        }

        println!(
            "  * Inferred Arch:    L={} (of {} total in GGUF), d_model={}, d_ff={}",
            total_layers, model_full_layers, d_model, d_ff
        );

        let is_moe = gguf
            .tensors
            .keys()
            .any(|k| is_expert_tensor(k) || k.contains("ffn_gate_inp"));
        if is_moe {
            println!(
                "  * Architecture:     Mixture-of-Experts (MoE Ahead-of-Time Crystallization)"
            );
            return Self::compile_moe_from_gguf(
                &gguf,
                output_vrc,
                total_layers,
                model_full_layers,
                d_model,
                options,
                t_start,
            );
        }

        let num_clusters = d_ff.div_ceil(options.cluster_size);
        if !(0.0..=Self::MAX_HOT_RATIO).contains(&options.hot_ratio) {
            return Err(format!(
                "hot_ratio {} is outside [0.0, {}]: above the ceiling the container stops being \
                 smaller than the source Q4_K_M FFN tensors",
                options.hot_ratio,
                Self::MAX_HOT_RATIO
            ));
        }
        let default_hot_count = (d_ff as f32 * options.hot_ratio).round() as usize;
        let default_cold_count = d_ff - default_hot_count;
        let default_cold_clusters = default_cold_count.div_ceil(options.cluster_size);

        let dynamic_hot_indices: Option<Vec<Vec<usize>>> = if let Some(ref topology) =
            options.hardware_topology
        {
            println!(
                "  * Hardware Topology: {} (Multi-Tier ILP GAP Mode)",
                topology.name
            );
            let n_probes = (d_model / 2).clamp(128, 512);
            let mut rng = ChaCha8Rng::seed_from_u64(0xFEED_FACE_CAFE);
            let mut manifold_probes = Vec::with_capacity(n_probes);
            for _ in 0..n_probes {
                use rand::Rng;
                let mut v = vec![0.0f32; d_model];
                for elem in &mut v {
                    *elem = rng.gen_range(-1.0f32..1.0f32);
                }
                let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
                for elem in &mut v {
                    *elem /= norm;
                }
                manifold_probes.push(v);
            }

            let vram_cost = 12 * d_model;
            let dram_cost = (vram_cost as f32 / 13.93).round() as usize;

            let mut all_profiles = Vec::with_capacity(total_layers * d_ff);
            for l in 0..total_layers {
                let gate_name = format!("blk.{}.ffn_gate.weight", l);
                let up_name = format!("blk.{}.ffn_up.weight", l);
                let down_name = format!("blk.{}.ffn_down.weight", l);
                if let (Some(gate), Some(up), Some(down)) = (
                    load_layer_matrix(&gguf, &gate_name, d_ff, d_model),
                    load_layer_matrix(&gguf, &up_name, d_ff, d_model),
                    load_layer_matrix(&gguf, &down_name, d_model, d_ff),
                ) {
                    for i in 0..d_ff {
                        let g_row = &gate[i * d_model..(i + 1) * d_model];
                        let u_row = &up[i * d_model..(i + 1) * d_model];
                        let mut d_col = vec![0.0f32; d_model];
                        for j in 0..d_model {
                            d_col[j] = down[j * d_ff + i];
                        }
                        let impact = compute_dynamic_activation_impact(
                            d_model,
                            g_row,
                            u_row,
                            &d_col,
                            &manifold_probes,
                        );
                        all_profiles.push(NeuronTieringProfile {
                            neuron_idx: i,
                            layer_idx: l,
                            dynamic_impact: impact,
                            vram_cost_bytes: vram_cost,
                            dram_cost_bytes: dram_cost,
                            efficiency_ratio: impact / vram_cost as f32,
                        });
                    }
                }
            }

            let gpu_tier = topology.tiers.iter().find(|t| t.is_local_to_gpu);
            let raw_vram_budget = gpu_tier.map(|t| t.capacity_bytes).unwrap_or(usize::MAX);
            let effective_vram_budget = if model_full_layers > 0
                && total_layers < model_full_layers
                && raw_vram_budget < usize::MAX / 2
            {
                let scaled = ((raw_vram_budget as f64)
                    * (total_layers as f64 / model_full_layers as f64))
                    .round() as usize;
                println!("  * Proportional VRAM Budget: {} MB scaled to {:.2} MB for {}/{} compiled layers",
                    raw_vram_budget / (1024 * 1024),
                    scaled as f64 / (1024.0 * 1024.0),
                    total_layers,
                    model_full_layers
                );
                scaled
            } else {
                raw_vram_budget
            };

            let solution = solve_optimal_tiering(
                all_profiles,
                effective_vram_budget,
                total_layers,
                d_ff,
                0.05,
            );
            println!("  * ILP GAP Allocation: Allocated VRAM: {:.2} MB across {} hot neurons (mean per layer: {:.1})",
                solution.total_vram_allocated_bytes as f64 / (1024.0 * 1024.0),
                solution.total_hot_neurons,
                solution.total_hot_neurons as f64 / total_layers as f64
            );

            let mut per_layer = Vec::with_capacity(total_layers);
            for l in 0..total_layers {
                let hot: Vec<usize> = solution.hot_neuron_mask[l]
                    .iter()
                    .enumerate()
                    .filter(|(_, &is_h)| is_h)
                    .map(|(idx, _)| idx)
                    .collect();
                per_layer.push(hot);
            }
            Some(per_layer)
        } else {
            println!("  * Partitioning:     hot_neurons={}, cold_neurons={}, cold_clusters={} (uniform static 15%)",
                default_hot_count, default_cold_count, default_cold_clusters);
            None
        };

        println!(
            "  * Crystallizing {} layers in parallel with Rayon...",
            total_layers
        );

        let layer_payloads: Result<Vec<VrcLayerPayload>, String> = (0..total_layers)
            .into_par_iter()
            .map(|l| {
                let custom_hot = dynamic_hot_indices.as_ref().map(|d| d[l].as_slice());
                Self::compile_single_layer(
                    l,
                    total_layers,
                    d_model,
                    d_ff,
                    default_hot_count,
                    default_cold_count,
                    default_cold_clusters,
                    num_clusters,
                    custom_hot,
                    options,
                    &gguf,
                )
            })
            .collect();

        let layer_payloads = layer_payloads?;

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: d_model as u32,
            intermediate_size: d_ff as u32,
            hot_ratio: options.hot_ratio,
            iir_lambda: options.iir_lambda,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: layer_payloads.len() as u32,
            cluster_size: options.cluster_size as u32,
            quant_mode: if options.hot_ratio >= 1.0 { 4 } else { 2 },
            reserved_flags: 0,
            rotation_seed: VRC_ROTATION_SEED,
        };

        VrcFileWriter::write_to_file(output_vrc.as_ref(), header, &layer_payloads)
            .map_err(|e| format!("Failed to write .vrc container: {}", e))?;

        let elapsed = t_start.elapsed();
        println!(
            "\nCrystallization complete in {:.2}s. Output: {}",
            elapsed.as_secs_f64(),
            output_vrc.as_ref().display()
        );

        Ok(())
    }

    /// Ahead-of-Time MoE compiler: crystallizes 3-D GGUF expert banks into contiguous 4096B page-aligned VrcAsym64 blocks.
    pub fn compile_moe_from_gguf<Q: AsRef<Path>>(
        gguf: &GgufMmapTensorReader,
        output_vrc: Q,
        total_layers: usize,
        model_full_layers: usize,
        d_model: usize,
        options: &VrcCompilerOptions,
        t_start: Instant,
    ) -> Result<(), String> {
        let first_expert_name = gguf
            .tensors
            .keys()
            .find(|k| is_expert_tensor(k))
            .ok_or_else(|| "No expert tensors found in GGUF".to_string())?;

        let (in_dims, out_dims, n_experts) = gguf
            .expert_shape(first_expert_name)
            .ok_or_else(|| format!("Invalid expert shape for {}", first_expert_name))?;

        let d_ff_exp = if in_dims == d_model {
            out_dims
        } else {
            in_dims
        };
        let arch = gguf.get_architecture().unwrap_or_default();
        let get_u32_meta = |key: &str| -> Option<usize> {
            gguf.metadata.get(key).and_then(|v| match v {
                versorc_core::GgufMetadataValue::Uint32(u) => Some(*u as usize),
                versorc_core::GgufMetadataValue::Uint64(u) => Some(*u as usize),
                versorc_core::GgufMetadataValue::Int32(i) => Some(*i as usize),
                _ => None,
            })
        };

        let top_k = get_u32_meta(&format!("{}.expert_used_count", arch))
            .or_else(|| get_u32_meta("expert_used_count"))
            .or_else(|| get_u32_meta("olmoe.expert_used_count"))
            .or_else(|| get_u32_meta("deepseek.expert_used_count"))
            .or_else(|| get_u32_meta("deepseek2.expert_used_count"))
            .or_else(|| get_u32_meta("qwen2_moe.expert_used_count"))
            .unwrap_or(if n_experts >= 64 { 6 } else { 2 });

        let norm_topk_prob = gguf
            .metadata
            .get(&format!("{}.norm_topk_prob", arch))
            .or_else(|| gguf.metadata.get("deepseek.norm_topk_prob"))
            .or_else(|| gguf.metadata.get("olmoe.norm_topk_prob"))
            .or_else(|| gguf.metadata.get("norm_topk_prob"))
            .and_then(|v| match v {
                versorc_core::GgufMetadataValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(arch == "olmoe" || true);

        let routing_scale = gguf
            .metadata
            .get(&format!("{}.expert_weights_scale", arch))
            .or_else(|| gguf.metadata.get("deepseek.expert_weights_scale"))
            .or_else(|| gguf.metadata.get("expert_weights_scale"))
            .and_then(|v| match v {
                versorc_core::GgufMetadataValue::Float32(f) => Some(*f),
                _ => None,
            })
            .unwrap_or(1.0f32);

        println!(
            "  * MoE Topology:     n_experts={}, top_k={}, d_ff_exp={} (L={}/{})",
            n_experts, top_k, d_ff_exp, total_layers, model_full_layers
        );
        println!(
            "  * MoE Routing:      norm_topk_prob={}, routing_scale={}",
            norm_topk_prob, routing_scale
        );
        println!("  * Expert Codec:     VrcAsym64 (4.50 bpw, 36 bytes/block, 0 padding)");
        println!(
            "  * Crystallizing {} MoE layers in parallel with Rayon...",
            total_layers
        );

        let moe_layers: Result<Vec<VrcMoeLayerPayload>, String> = (0..total_layers)
            .into_par_iter()
            .map(|l| {
                let gate_name = format!("blk.{}.ffn_gate_exps.weight", l);
                let up_name = format!("blk.{}.ffn_up_exps.weight", l);
                let down_name = format!("blk.{}.ffn_down_exps.weight", l);
                let router_name = format!("blk.{}.ffn_gate_inp.weight", l);

                // Check if this layer has routed experts or is a leading dense layer (e.g. DeepSeek-MoE layer 0)
                let has_exps = gguf.tensors.contains_key(&gate_name);
                if !has_exps {
                    let dg_name = format!("blk.{}.ffn_gate.weight", l);
                    let du_name = format!("blk.{}.ffn_up.weight", l);
                    let dd_name = format!("blk.{}.ffn_down.weight", l);

                    if let (
                        Some(g_info),
                        Some(g_raw),
                        Some(u_info),
                        Some(u_raw),
                        Some(d_info),
                        Some(d_raw),
                    ) = (
                        gguf.tensors.get(&dg_name),
                        gguf.get_tensor_data(&dg_name),
                        gguf.tensors.get(&du_name),
                        gguf.get_tensor_data(&du_name),
                        gguf.tensors.get(&dd_name),
                        gguf.get_tensor_data(&dd_name),
                    ) {
                        let mut g_f32 = vec![0.0f32; (g_info.dims[0] * g_info.dims[1]) as usize];
                        dequantize_tensor_chunk_into(
                            g_info.tensor_type,
                            g_raw,
                            g_f32.len(),
                            &mut g_f32,
                        )?;
                        let g_asym = quantize_asym64_refined(&g_f32, 2)?;

                        let mut u_f32 = vec![0.0f32; (u_info.dims[0] * u_info.dims[1]) as usize];
                        dequantize_tensor_chunk_into(
                            u_info.tensor_type,
                            u_raw,
                            u_f32.len(),
                            &mut u_f32,
                        )?;
                        let u_asym = quantize_asym64_refined(&u_f32, 2)?;

                        let mut d_f32 = vec![0.0f32; (d_info.dims[0] * d_info.dims[1]) as usize];
                        dequantize_tensor_chunk_into(
                            d_info.tensor_type,
                            d_raw,
                            d_f32.len(),
                            &mut d_f32,
                        )?;
                        let d_asym = quantize_asym64_refined(&d_f32, 2)?;

                        let mut p = Vec::with_capacity(g_asym.len() + u_asym.len() + d_asym.len());
                        p.extend_from_slice(&g_asym);
                        p.extend_from_slice(&u_asym);
                        p.extend_from_slice(&d_asym);

                        let d_ff_dense = if g_info.dims.len() > 1 {
                            g_info.dims[1] as u32
                        } else {
                            g_info.dims[0] as u32
                        };

                        return Ok(VrcMoeLayerPayload {
                            layer_idx: l as u32,
                            n_experts: 0,
                            top_k: 0,
                            d_ff_exp: d_ff_dense,
                            router_weights: Vec::new(),
                            shexp_payload: p,
                            routing_scale,
                            norm_topk_prob,
                            experts: Vec::new(),
                        });
                    } else {
                        return Err(format!(
                            "Layer {}: Missing both {} and {}",
                            l, gate_name, dg_name
                        ));
                    }
                }

                // 1. Router weights
                let router_weights = if let (Some(info), Some(raw)) = (
                    gguf.tensors.get(&router_name),
                    gguf.get_tensor_data(&router_name),
                ) {
                    let total_el = (info.dims[0] * info.dims[1]) as usize;
                    let mut r_f32 = vec![0.0f32; total_el];
                    dequantize_tensor_chunk_into(info.tensor_type, raw, total_el, &mut r_f32)?;
                    let r_u8 = unsafe {
                        std::slice::from_raw_parts(r_f32.as_ptr() as *const u8, total_el * 4)
                    };
                    r_u8.to_vec()
                } else {
                    Vec::new()
                };

                // 2. Shared Expert (if present)
                let sg_name = format!("blk.{}.ffn_gate_shexp.weight", l);
                let su_name = format!("blk.{}.ffn_up_shexp.weight", l);
                let sd_name = format!("blk.{}.ffn_down_shexp.weight", l);
                let shexp_payload = if let (
                    Some(g_info),
                    Some(g_raw),
                    Some(u_info),
                    Some(u_raw),
                    Some(d_info),
                    Some(d_raw),
                ) = (
                    gguf.tensors.get(&sg_name),
                    gguf.get_tensor_data(&sg_name),
                    gguf.tensors.get(&su_name),
                    gguf.get_tensor_data(&su_name),
                    gguf.tensors.get(&sd_name),
                    gguf.get_tensor_data(&sd_name),
                ) {
                    let mut g_f32 = vec![0.0f32; (g_info.dims[0] * g_info.dims[1]) as usize];
                    dequantize_tensor_chunk_into(
                        g_info.tensor_type,
                        g_raw,
                        g_f32.len(),
                        &mut g_f32,
                    )?;
                    let g_asym = quantize_asym64_refined(&g_f32, 2)?;

                    let mut u_f32 = vec![0.0f32; (u_info.dims[0] * u_info.dims[1]) as usize];
                    dequantize_tensor_chunk_into(
                        u_info.tensor_type,
                        u_raw,
                        u_f32.len(),
                        &mut u_f32,
                    )?;
                    let u_asym = quantize_asym64_refined(&u_f32, 2)?;

                    let mut d_f32 = vec![0.0f32; (d_info.dims[0] * d_info.dims[1]) as usize];
                    dequantize_tensor_chunk_into(
                        d_info.tensor_type,
                        d_raw,
                        d_f32.len(),
                        &mut d_f32,
                    )?;
                    let d_asym = quantize_asym64_refined(&d_f32, 2)?;

                    let mut p = Vec::with_capacity(g_asym.len() + u_asym.len() + d_asym.len());
                    p.extend_from_slice(&g_asym);
                    p.extend_from_slice(&u_asym);
                    p.extend_from_slice(&d_asym);
                    p
                } else {
                    Vec::new()
                };

                // 3. Experts for this layer
                let mut experts = Vec::with_capacity(n_experts);
                let g_info = gguf
                    .tensors
                    .get(&gate_name)
                    .ok_or_else(|| format!("Missing {}", gate_name))?;
                let u_info = gguf
                    .tensors
                    .get(&up_name)
                    .ok_or_else(|| format!("Missing {}", up_name))?;
                let d_info = gguf
                    .tensors
                    .get(&down_name)
                    .ok_or_else(|| format!("Missing {}", down_name))?;

                let gate_elements = d_model * d_ff_exp;
                let mut g_buf = vec![0.0f32; gate_elements];
                let mut u_buf = vec![0.0f32; gate_elements];
                let mut d_buf = vec![0.0f32; gate_elements];

                for e in 0..n_experts {
                    let (g_raw_all, g_off, g_per) = gguf
                        .expert_slice(&gate_name, e)
                        .ok_or_else(|| format!("Missing expert {} in {}", e, gate_name))?;
                    let g_raw = &g_raw_all[g_off..g_off + g_per];
                    dequantize_tensor_chunk_into(
                        g_info.tensor_type,
                        g_raw,
                        gate_elements,
                        &mut g_buf,
                    )?;
                    let gate_asym64 = quantize_asym64_refined(&g_buf, 2)?;

                    let (u_raw_all, u_off, u_per) = gguf
                        .expert_slice(&up_name, e)
                        .ok_or_else(|| format!("Missing expert {} in {}", e, up_name))?;
                    let u_raw = &u_raw_all[u_off..u_off + u_per];
                    dequantize_tensor_chunk_into(
                        u_info.tensor_type,
                        u_raw,
                        gate_elements,
                        &mut u_buf,
                    )?;
                    let up_asym64 = quantize_asym64_refined(&u_buf, 2)?;

                    let (d_raw_all, d_off, d_per) = gguf
                        .expert_slice(&down_name, e)
                        .ok_or_else(|| format!("Missing expert {} in {}", e, down_name))?;
                    let d_raw = &d_raw_all[d_off..d_off + d_per];
                    dequantize_tensor_chunk_into(
                        d_info.tensor_type,
                        d_raw,
                        gate_elements,
                        &mut d_buf,
                    )?;
                    let down_asym64 = quantize_asym64_refined(&d_buf, 2)?;

                    experts.push(VrcMoeExpertPayload {
                        expert_idx: e as u32,
                        gate_asym64,
                        up_asym64,
                        down_asym64,
                        format_type: VRC_EXPERT_FORMAT_ASYM64,
                    });
                }

                Ok(VrcMoeLayerPayload {
                    layer_idx: l as u32,
                    n_experts: n_experts as u32,
                    top_k: top_k as u32,
                    d_ff_exp: d_ff_exp as u32,
                    router_weights,
                    shexp_payload,
                    routing_scale,
                    norm_topk_prob,
                    experts,
                })
            })
            .collect();

        let moe_layers = moe_layers?;

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: d_model as u32,
            intermediate_size: d_ff_exp as u32,
            hot_ratio: 0.15,
            iir_lambda: options.iir_lambda,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: total_layers as u32,
            cluster_size: 64,
            quant_mode: 5, // VrcAsym64
            reserved_flags: VRC_FLAG_MOE,
            rotation_seed: 0,
        };

        println!("  * Serializing 4096B page-aligned contiguous MoE container to disk...");
        VrcFileWriter::write_moe_to_file(output_vrc.as_ref(), header, &moe_layers)
            .map_err(|e| format!("Failed to write MoE .vrc file: {:?}", e))?;

        let elapsed = t_start.elapsed().as_secs_f64();
        println!("-------------------------------------------------------------------------------");
        println!(
            "SUCCESS: MoE .vrc container crystallized in {:.2} s",
            elapsed
        );
        println!("  * Output artifact:  {}", output_vrc.as_ref().display());
        println!("  * Format:           .vrc v5 MoE (VrcAsym64 4.50 bpw, Direct I/O 4K-aligned)");
        println!("-------------------------------------------------------------------------------");
        Ok(())
    }

    /// Upper bound on the FP16-free hot stratum: above this the container stops
    /// being meaningfully smaller than the source Q4_K_M FFN tensors.
    const MAX_HOT_RATIO: f32 = 1.0;

    #[allow(deprecated, clippy::too_many_arguments)]
    fn compile_single_layer(
        l: usize,
        total_layers: usize,
        d_model: usize,
        d_ff: usize,
        hot_count: usize,
        _default_cold_count: usize,
        _default_cold_clusters: usize,
        num_clusters: usize,
        custom_hot_indices: Option<&[usize]>,
        options: &VrcCompilerOptions,
        gguf: &GgufMmapTensorReader,
    ) -> Result<VrcLayerPayload, String> {
        let gate_name = format!("blk.{}.ffn_gate.weight", l);
        let up_name = format!("blk.{}.ffn_up.weight", l);
        let down_name = format!("blk.{}.ffn_down.weight", l);

        let gate = load_layer_matrix(gguf, &gate_name, d_ff, d_model)
            .ok_or_else(|| format!("Layer {}: missing {}", l, gate_name))?;
        let up = load_layer_matrix(gguf, &up_name, d_ff, d_model)
            .ok_or_else(|| format!("Layer {}: missing {}", l, up_name))?;
        let down = load_layer_matrix(gguf, &down_name, d_model, d_ff)
            .ok_or_else(|| format!("Layer {}: missing {}", l, down_name))?;

        // IP-RHT input rotation: gate/up rows are stored in the rotated basis, and
        // the runtime rotates the layer input with the same isometry. Rotating an
        // orthonormal basis leaves dot products exact while smearing activation
        // outliers across all coordinates, which is what makes 2-bit codes viable.
        let mut gate = gate;
        let mut up = up;
        {
            let rht = IpRht::new(d_model, VRC_ROTATION_SEED);
            let mut rotated = vec![0.0f32; d_model];
            for i in 0..d_ff {
                let span = i * d_model..(i + 1) * d_model;
                rht.forward(&gate[span.clone()], &mut rotated);
                gate[span.clone()].copy_from_slice(&rotated);
                rht.forward(&up[span.clone()], &mut rotated);
                up[span].copy_from_slice(&rotated);
            }
        }

        // 1. Identify hot_static and cold neurons (using custom ILP GAP if provided, or L1 energy fallback)
        let (hot_indices, cold_indices) = if let Some(custom) = custom_hot_indices {
            let mut is_hot = vec![false; d_ff];
            for &idx in custom {
                if idx < d_ff {
                    is_hot[idx] = true;
                }
            }
            let hot: Vec<usize> = custom.to_vec();
            let cold: Vec<usize> = (0..d_ff).filter(|&i| !is_hot[i]).collect();
            (hot, cold)
        } else {
            let mut neuron_energies = Vec::with_capacity(d_ff);
            for i in 0..d_ff {
                let mut e = 0.0f32;
                let g_row = &gate[i * d_model..(i + 1) * d_model];
                let u_row = &up[i * d_model..(i + 1) * d_model];
                for j in 0..d_model {
                    e += g_row[j].abs() + u_row[j].abs() + down[j * d_ff + i].abs();
                }
                neuron_energies.push((i, e));
            }

            neuron_energies
                .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let hot: Vec<usize> = neuron_energies
                .iter()
                .take(hot_count)
                .map(|&(i, _)| i)
                .collect();
            let cold: Vec<usize> = neuron_energies
                .iter()
                .skip(hot_count)
                .map(|&(i, _)| i)
                .collect();
            (hot, cold)
        };

        // 1.1 Balanced Cluster Partitioning: Reorder cold_indices by SimHash centroid affinity
        let cold_indices = if cold_indices.len() > options.cluster_size {
            let mut rng_sim = ChaCha8Rng::seed_from_u64(0x51E_A516_0000 + l as u64);
            let mut hyperplanes = vec![0.0f32; 256 * d_model];
            for hp in hyperplanes.iter_mut() {
                use rand::Rng;
                *hp = if rng_sim.gen_bool(0.5) { 1.0 } else { -1.0 };
            }
            let mut signatures = Vec::with_capacity(cold_indices.len());
            for &c_idx in &cold_indices {
                let g_row = &gate[c_idx * d_model..(c_idx + 1) * d_model];
                let mut sig = versorc_core::graph::simhash_profiler::SimHash256::ZERO;
                for b in 0..256 {
                    let hp_row = &hyperplanes[b * d_model..(b + 1) * d_model];
                    let dot = versorc_core::gguf::matvec::dot_product_f32(g_row, hp_row);
                    if dot > 0.0 {
                        sig.words[b / 64] |= 1u64 << (b % 64);
                    }
                }
                signatures.push(sig);
            }
            let partitioner = versorc_core::graph::balanced_cluster_partitioner::BalancedPartitioner::new_flexible(
                cold_indices.len(),
                options.cluster_size,
            );
            let result = partitioner.partition(&signatures);
            result
                .permutation_indices
                .iter()
                .map(|&p_idx| cold_indices[p_idx])
                .collect()
        } else {
            cold_indices
        };

        let hot_count = hot_indices.len();
        let cold_count = cold_indices.len();
        let cold_clusters = cold_count.div_ceil(options.cluster_size);

        // 2. Hot stratum: symmetric per-row INT8 (8.02 bpw) instead of FP16 (16 bpw).
        //    Layout: [magic u32][n_hot u32][d_model u32][flags u32]
        //            [gate_scales f32 x n_hot][up_scales x n_hot][down_scales x n_hot]
        //            [gate i8 x n_hot*d_model][up i8 ...][down i8 ...]
        // Hot stratum: symmetric per-row INT4 (two weights per byte, f32 row scale).
        // INT8 at this ratio costs 0.80 bpw of the layer budget; INT4 costs 0.41 and
        // keeps the whole container inside the sub-Q4_K bitrate target.
        assert!(
            d_model.is_multiple_of(2),
            "INT4 hot packing requires an even d_model (got {})",
            d_model
        );
        let mut hot_gate = Vec::with_capacity(hot_count * d_model);
        let mut hot_up = Vec::with_capacity(hot_count * d_model);
        let mut hot_down = Vec::with_capacity(hot_count * d_model);
        for &idx in &hot_indices {
            hot_gate.extend_from_slice(&gate[idx * d_model..(idx + 1) * d_model]);
        }
        for &idx in &hot_indices {
            hot_up.extend_from_slice(&up[idx * d_model..(idx + 1) * d_model]);
        }
        for &idx in &hot_indices {
            for j in 0..d_model {
                hot_down.push(down[j * d_ff + idx]);
            }
        }
        let (gate_q, gate_s) = quantize_int4_rows(&hot_gate, hot_count, d_model);
        let (up_q, up_s) = quantize_int4_rows(&hot_up, hot_count, d_model);
        let (down_q, down_s) = quantize_int4_rows(&hot_down, hot_count, d_model);

        let mut hot_block_bytes = Vec::with_capacity(
            HOT_HEADER_BYTES + 3 * hot_count * 4 + 3 * hot_count * (d_model / 2),
        );
        hot_block_bytes.extend_from_slice(&HOT_BLOCK_MAGIC.to_le_bytes());
        hot_block_bytes.extend_from_slice(&(hot_count as u32).to_le_bytes());
        hot_block_bytes.extend_from_slice(&(d_model as u32).to_le_bytes());
        hot_block_bytes.extend_from_slice(&HOT_LAYOUT_INT4.to_le_bytes());
        // 48 reserved bytes: pad the header to one cache line (HOT_HEADER_BYTES = 64)
        hot_block_bytes.extend_from_slice(&[0u8; 48]);
        for s in gate_s.iter().chain(up_s.iter()).chain(down_s.iter()) {
            hot_block_bytes.extend_from_slice(&s.to_le_bytes());
        }
        hot_block_bytes.extend_from_slice(&gate_q);
        hot_block_bytes.extend_from_slice(&up_q);
        hot_block_bytes.extend_from_slice(&down_q);

        // 3. Compute Closed-Form Ridge routing matrix: W_ridge [cold_clusters x d_model] + bias
        // Compact activation subspace calibration: N = clamp(d_model / 2, 256, 512)
        let n_probes = (d_model / 2).clamp(256, 512);
        let mut rng = ChaCha8Rng::seed_from_u64(0xC0DE_BEEF_0000 + l as u64);
        let mut x_probes_vecs: Vec<Vec<f32>> = Vec::with_capacity(n_probes);

        // 3.1. Primary receptive field basis: Normalized rows of W_gate and W_up
        let num_receptive = if cold_count > 0 {
            (n_probes / 2).min(cold_count)
        } else {
            0
        };
        for i in 0..num_receptive {
            let cold_idx = cold_indices[i % cold_count];
            let row_g = &gate[cold_idx * d_model..(cold_idx + 1) * d_model];
            let norm: f32 = row_g.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
            let mut probe = vec![0.0f32; d_model];
            for j in 0..d_model {
                probe[j] = row_g[j] / norm;
            }
            x_probes_vecs.push(probe);
        }

        // 3.2. Subspace mixtures: Linear combinations matching the post-RMSNorm manifold
        while x_probes_vecs.len() < n_probes {
            use rand::Rng;
            let mut probe = vec![0.0f32; d_model];
            if cold_count > 0 {
                let k_mix = rng.gen_range(3..=6).min(cold_count).max(1);
                for _ in 0..k_mix {
                    let rand_neuron = cold_indices[rng.gen_range(0..cold_count)];
                    let coeff = rng.gen_range(-1.0f32..1.0f32);
                    let row_g = &gate[rand_neuron * d_model..(rand_neuron + 1) * d_model];
                    for j in 0..d_model {
                        probe[j] += coeff * row_g[j];
                    }
                }
            } else {
                for elem in &mut probe {
                    *elem = rng.gen_range(-1.0f32..1.0f32);
                }
            }
            // Add tiny isotropic jitter to guarantee strict non-singularity and full rank
            for elem in &mut probe {
                *elem += rng.gen_range(-0.005f32..0.005f32);
            }
            let norm: f32 = probe.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
            for elem in &mut probe {
                *elem /= norm;
            }
            x_probes_vecs.push(probe);
        }

        // Calculate target energies per cold cluster for each probe with vectorized AVX2 dot products
        let mut cluster_shares = Vec::with_capacity(n_probes);
        for x in &x_probes_vecs {
            let mut energies = vec![0.0f32; cold_clusters];
            for (ci, &idx) in cold_indices.iter().enumerate() {
                let c = ci / options.cluster_size;
                if c >= cold_clusters {
                    continue;
                }
                let g_row = &gate[idx * d_model..(idx + 1) * d_model];
                let u_row = &up[idx * d_model..(idx + 1) * d_model];
                let g = versorc_core::gguf::matvec::dot_product_f32(g_row, x);
                let u = versorc_core::gguf::matvec::dot_product_f32(u_row, x);
                energies[c] += (silu(g) * u).abs();
            }
            cluster_shares.push(energies);
        }

        // Solve analytic regularized Ridge via exact Cholesky factorization:
        // W_ridge = (X^T X + lambda I)^{-1} X^T Y
        let (w_ridge_matrix, w_bias) = if cold_clusters > 0 {
            AnalyticRidgeSolver::fit(
                &x_probes_vecs,
                &cluster_shares,
                d_model,
                cold_clusters,
                1e-4,
            )
            .map_err(|e| format!("Layer {} Ridge failure: {}", l, e))?
        } else {
            (Vec::new(), Vec::new())
        };

        let mut w_ridge_floats = Vec::with_capacity(cold_clusters * d_model + cold_clusters);
        w_ridge_floats.extend_from_slice(&w_ridge_matrix);
        w_ridge_floats.extend_from_slice(&w_bias);

        let w_ridge_bytes = unsafe {
            std::slice::from_raw_parts(
                w_ridge_floats.as_ptr() as *const u8,
                w_ridge_floats.len() * std::mem::size_of::<f32>(),
            )
        }
        .to_vec();

        // 4. Cluster table (permutation + geometric centroid PUF signatures)
        let mut cluster_table_u32 = Vec::new();
        for &idx in &cold_indices {
            cluster_table_u32.push(idx as u32);
        }
        let puf = versorc_arx_hash::FrequencyModulatedPuf::from_hertz(
            1000 + l as u64,
            1_000_000,
            l as u64,
        );
        let mut centroid_buf = vec![0.0f32; d_model];
        for c in 0..num_clusters {
            centroid_buf.fill(0.0);
            if c < cold_clusters {
                let c_start = c * options.cluster_size;
                let c_end = (c_start + options.cluster_size).min(cold_count);
                if c_start < c_end {
                    for &orig_idx in &cold_indices[c_start..c_end] {
                        let g_row = &gate[orig_idx * d_model..(orig_idx + 1) * d_model];
                        let u_row = &up[orig_idx * d_model..(orig_idx + 1) * d_model];
                        for j in 0..d_model {
                            centroid_buf[j] += 0.5 * (g_row[j] + u_row[j]);
                        }
                    }
                    let norm: f32 = centroid_buf
                        .iter()
                        .map(|x| x * x)
                        .sum::<f32>()
                        .sqrt()
                        .max(1e-8);
                    for val in &mut centroid_buf {
                        *val /= norm;
                    }
                }
            }
            // Synthesize 256-bit cluster signature directly from geometric centroid vector
            let signature = puf.synthesize_from_f32(&centroid_buf, 0.0);
            for &word in &signature {
                cluster_table_u32.push((word & 0xFFFF_FFFF) as u32);
                cluster_table_u32.push((word >> 32) as u32);
            }
        }
        let cluster_table_bytes = unsafe {
            std::slice::from_raw_parts(
                cluster_table_u32.as_ptr() as *const u8,
                cluster_table_u32.len() * std::mem::size_of::<u32>(),
            )
        }
        .to_vec();

        // 5. Cold stratum: 2-bit gate/up codes and INT4 down nibbles.
        //    Layout matches `COLD_ENCODING_INT8_2BIT_INT4`: codes are stored as two
        //    bitplanes per row, down as 4-bit two's-complement nibbles (2 per byte).
        let words_per_row = d_model.div_ceil(64);
        let down_bytes_per_row = d_model / 2;

        let mut cold_gate_weights = Vec::with_capacity(cold_count * d_model);
        let mut cold_up_weights = Vec::with_capacity(cold_count * d_model);
        let mut cold_down_weights = Vec::with_capacity(cold_count * d_model);

        for &idx in &cold_indices {
            cold_gate_weights.extend_from_slice(&gate[idx * d_model..(idx + 1) * d_model]);
            cold_up_weights.extend_from_slice(&up[idx * d_model..(idx + 1) * d_model]);
            for j in 0..d_model {
                cold_down_weights.push(down[j * d_ff + idx]);
            }
        }

        #[allow(deprecated)]
        let binarized_gate = quantize_2bit_rows(&cold_gate_weights, cold_count, d_model);
        #[allow(deprecated)]
        let binarized_up = quantize_2bit_rows(&cold_up_weights, cold_count, d_model);
        let (cold_down_nibbles, cold_down_scales) =
            quantize_int4_rows(&cold_down_weights, cold_count, d_model);
        debug_assert_eq!(cold_down_nibbles.len(), cold_count * down_bytes_per_row);
        debug_assert_eq!(cold_down_scales.len(), cold_count);

        // 5.1 Tikhonov restitution of the COLD RESIDUAL.
        //     gamma_l* = <Y_cold_ref, Y_cold_hat> / <Y_cold_hat, Y_cold_hat>
        //     where Y_cold_ref uses the exact weights and Y_cold_hat uses the
        //     quantized stratum evaluated through the same INT8 activation path as
        //     the runtime. This restores the amplitude the 2-bit/INT4 codes lose.
        let cal_probes = x_probes_vecs.len().min(8);
        let cal_sample_neurons = cold_count.min(512);
        let mut cold_ref_sq = 0.0f64;
        let mut cold_hat_sq = 0.0f64;
        let mut cold_cross = 0.0f64;

        if cal_sample_neurons > 0 && cold_count > 0 && d_model >= 8 {
            let act_blocks = d_model.div_ceil(32);
            let mut xi = vec![0i8; d_model];
            let mut xs = vec![1.0f32; act_blocks];
            let mut xsum = vec![0i32; act_blocks];
            let mut codes = vec![0u8; d_model];
            let mut y_ref = vec![0.0f32; d_model];
            let mut y_hat = vec![0.0f32; d_model];

            for x in x_probes_vecs.iter().take(cal_probes) {
                let blocks = quantize_activation_blocks(x, &mut xi, &mut xs, &mut xsum);
                y_ref.iter_mut().for_each(|v| *v = 0.0);
                y_hat.iter_mut().for_each(|v| *v = 0.0);

                for s_idx in 0..cal_sample_neurons {
                    let i = (s_idx * cold_count) / cal_sample_neurons;
                    let orig_idx = cold_indices[i];

                    // Exact reference for this neuron (float weights, float activation).
                    let mut g_ref = 0.0f32;
                    let mut u_ref = 0.0f32;
                    let g_row = &gate[orig_idx * d_model..(orig_idx + 1) * d_model];
                    let u_row = &up[orig_idx * d_model..(orig_idx + 1) * d_model];
                    for j in 0..d_model {
                        g_ref += g_row[j] * x[j];
                        u_ref += u_row[j] * x[j];
                    }
                    let act_ref = silu(g_ref) * u_ref;
                    for j in 0..d_model {
                        y_ref[j] += down[j * d_ff + orig_idx] * act_ref;
                    }

                    // Quantized stratum evaluated through the exact runtime path.
                    let w_start = i * words_per_row;
                    let bp0_g = &binarized_gate.bitplane_0[w_start..w_start + words_per_row];
                    let bp1_g = &binarized_gate.bitplane_1[w_start..w_start + words_per_row];
                    let bp0_u = &binarized_up.bitplane_0[w_start..w_start + words_per_row];
                    let bp1_u = &binarized_up.bitplane_1[w_start..w_start + words_per_row];

                    unpack_2bit_row(
                        u64s_as_bytes(bp0_g),
                        u64s_as_bytes(bp1_g),
                        &mut codes,
                        d_model,
                    );
                    let gate_val = u2_dot_blocks_w(
                        &codes,
                        &xi,
                        &xs,
                        &xsum,
                        &binarized_gate.block_scales[i * words_per_row..(i + 1) * words_per_row],
                        d_model,
                        blocks,
                        false,
                    );

                    unpack_2bit_row(
                        u64s_as_bytes(bp0_u),
                        u64s_as_bytes(bp1_u),
                        &mut codes,
                        d_model,
                    );
                    let up_val = u2_dot_blocks_w(
                        &codes,
                        &xi,
                        &xs,
                        &xsum,
                        &binarized_up.block_scales[i * words_per_row..(i + 1) * words_per_row],
                        d_model,
                        blocks,
                        false,
                    );

                    let act_hat = silu(gate_val) * up_val;
                    let alpha = act_hat * cold_down_scales[i];
                    let nib_row =
                        &cold_down_nibbles[i * down_bytes_per_row..(i + 1) * down_bytes_per_row];
                    saxpy_int4_nibbles(alpha, nib_row, &mut y_hat, d_model);
                }

                for j in 0..d_model {
                    let r = y_ref[j] as f64;
                    let v = y_hat[j] as f64;
                    cold_ref_sq += r * r;
                    cold_hat_sq += v * v;
                    cold_cross += r * v;
                }
            }
        }

        // Norm-matching restitution. Cosine is scale invariant, so the scale is chosen
        // to restore the COLD stratum's amplitude (||gamma * Y_hat_cold|| == ||Y_ref_cold||)
        // instead of the least-squares shrinkage factor, which would leave the layer
        // systematically under-scaled by exactly the stratum cosine.
        const MIN_GAMMA: f32 = 0.25;
        const MAX_GAMMA: f32 = 4.0;
        let calibrated_layer_gamma = if cold_hat_sq > 1e-12 && cold_ref_sq > 1e-12 {
            ((cold_ref_sq.sqrt() / cold_hat_sq.sqrt()) as f32).clamp(MIN_GAMMA, MAX_GAMMA)
        } else {
            1.0
        };
        let cold_cosine = if cold_hat_sq > 1e-12 && cold_ref_sq > 1e-12 {
            (cold_cross / (cold_hat_sq.sqrt() * cold_ref_sq.sqrt())) as f32
        } else {
            0.0
        };
        let cold_amplitude_ratio = if cold_ref_sq > 1e-12 && cold_hat_sq > 1e-12 {
            ((calibrated_layer_gamma as f64) * cold_hat_sq.sqrt() / cold_ref_sq.sqrt()) as f32
        } else {
            1.0
        };
        let _ = cold_cosine;

        // Structure strictly 64B aligned cold payload
        let header_len = std::mem::size_of::<VrcColdPayloadHeader>();
        let mut cold_payload = vec![0u8; header_len];
        align_vec_64(&mut cold_payload);

        let gate_bp0_off = cold_payload.len();
        let gate_bp0_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_gate.bitplane_0.as_ptr() as *const u8,
                binarized_gate.bitplane_0.len() * 8,
            )
        };
        cold_payload.extend_from_slice(gate_bp0_slice);
        align_vec_64(&mut cold_payload);

        let gate_bp1_off = cold_payload.len();
        let gate_bp1_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_gate.bitplane_1.as_ptr() as *const u8,
                binarized_gate.bitplane_1.len() * 8,
            )
        };
        cold_payload.extend_from_slice(gate_bp1_slice);
        align_vec_64(&mut cold_payload);

        let up_bp0_off = cold_payload.len();
        let up_bp0_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_up.bitplane_0.as_ptr() as *const u8,
                binarized_up.bitplane_0.len() * 8,
            )
        };
        cold_payload.extend_from_slice(up_bp0_slice);
        align_vec_64(&mut cold_payload);

        let up_bp1_off = cold_payload.len();
        let up_bp1_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_up.bitplane_1.as_ptr() as *const u8,
                binarized_up.bitplane_1.len() * 8,
            )
        };
        cold_payload.extend_from_slice(up_bp1_slice);
        align_vec_64(&mut cold_payload);

        let down_off = cold_payload.len();
        cold_payload.extend_from_slice(&cold_down_nibbles);
        align_vec_64(&mut cold_payload);

        let scales_off = cold_payload.len();
        let gate_scales_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_gate.row_scales.as_ptr() as *const u8,
                binarized_gate.row_scales.len() * 4,
            )
        };
        cold_payload.extend_from_slice(gate_scales_slice);

        let up_scales_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_up.row_scales.as_ptr() as *const u8,
                binarized_up.row_scales.len() * 4,
            )
        };
        cold_payload.extend_from_slice(up_scales_slice);

        let down_scales_slice = unsafe {
            std::slice::from_raw_parts(
                cold_down_scales.as_ptr() as *const u8,
                cold_down_scales.len() * 4,
            )
        };
        cold_payload.extend_from_slice(down_scales_slice);

        // Per-64-weight-block scales for the 2-bit gate/up rows, appended after the
        // row scales (offsets are derivable: 3*n_cold row scales, then
        // n_cold*words_per_row block scales each for gate and up).
        let gate_blk_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_gate.block_scales.as_ptr() as *const u8,
                binarized_gate.block_scales.len() * 4,
            )
        };
        cold_payload.extend_from_slice(gate_blk_slice);
        let up_blk_slice = unsafe {
            std::slice::from_raw_parts(
                binarized_up.block_scales.as_ptr() as *const u8,
                binarized_up.block_scales.len() * 4,
            )
        };
        cold_payload.extend_from_slice(up_blk_slice);
        align_vec_64(&mut cold_payload);

        let cold_header = VrcColdPayloadHeader {
            n_cold: cold_count as u32,
            d_model: d_model as u32,
            words_per_row: words_per_row as u32,
            strategy: COLD_ENCODING_INT8_2BIT_INT4,
            gate_bp0_offset: gate_bp0_off as u32,
            gate_bp1_offset: gate_bp1_off as u32,
            up_bp0_offset: up_bp0_off as u32,
            up_bp1_offset: up_bp1_off as u32,
            down_weights_offset: down_off as u32,
            scales_offset: scales_off as u32,
            gate_gamma: 1.0,
            up_gamma: 1.0,
            down_mode: 1,
            layer_gamma: calibrated_layer_gamma,
            _pad: [0u8; 8],
        };

        let header_bytes = unsafe {
            std::slice::from_raw_parts(
                &cold_header as *const VrcColdPayloadHeader as *const u8,
                header_len,
            )
        };
        cold_payload[..header_len].copy_from_slice(header_bytes);

        let cold_payload_len = cold_payload.len();

        println!(
            "  [Layer {:>2}/{}] Crystallized: hot_block={} B (INT4), ridge={} B, cold_payload={} B (2bit/int4, gamma_l={:.4}, cold_amp={:.3}, cold_cos={:.3})",
            l,
            total_layers - 1,
            hot_block_bytes.len(),
            w_ridge_floats.len() * 4,
            cold_payload_len,
            calibrated_layer_gamma,
            cold_amplitude_ratio,
            cold_cosine
        );

        Ok(VrcLayerPayload {
            layer_idx: l as u32,
            num_clusters: num_clusters as u32,
            hot_neurons_count: hot_count as u32,
            cold_clusters_count: cold_clusters as u32,
            hot_block: hot_block_bytes,
            w_ridge: w_ridge_bytes,
            cluster_table: cluster_table_bytes,
            cold_payload,
        })
    }
}
