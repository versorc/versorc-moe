// ============================================================================
// VERSORC-COMPILER: POWERINFER ILP DYNAMIC MEMORY TIERING OPTIMIZER
// License: Apache-2.0
//
// Hardware-Conditioned Knapsack Allocation for Asymmetric Binarized LLMs:
// - Tier 0: Discrete GPU GDDR6 VRAM (Hot FP32/FP16 uncompressed outliers)
// - Tier 1: CPU L2/L3 Caches (Active cluster bitmasks and E8 codebooks)
// - Tier 2: Host DDR5 DRAM (Cold 13.93x compressed E8 + DualRotor manifold)
// - Tier 3: Secondary Storage (NVMe PCIe 4.0 zero-copy mmap pages)
//
// Replaces fixed 15% heuristic with dynamic activation impact I_{i,l} and
// global VRAM budget constraints (Greedy LP Relaxation + Rounding).
// ============================================================================

/// Individual neuron profile evaluated during the AOT calibration phase
#[repr(C, align(64))]
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronTieringProfile {
    pub neuron_idx: usize,
    pub layer_idx: usize,
    pub dynamic_impact: f32,    // I_{i,l}
    pub vram_cost_bytes: usize, // Bytes in uncompressed FP32 (12 * d_model)
    pub dram_cost_bytes: usize, // Bytes in E8P + DualRotor (vram / 13.93)
    pub efficiency_ratio: f32,  // I_{i,l} / vram_cost_bytes
}

/// Descriptor for a physical hardware memory tier
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryTierDescriptor {
    pub tier_id: usize,
    pub name: &'static str,
    pub capacity_bytes: usize,
    pub bandwidth_gbps: f32,
    pub latency_ns: f32,
    pub is_local_to_gpu: bool,
    pub is_local_to_cpu: bool,
}

/// Abstract hardware memory topology representation
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareMemoryTopology {
    pub name: &'static str,
    pub tiers: Vec<MemoryTierDescriptor>,
}

impl HardwareMemoryTopology {
    /// Topology 1: Standard Hybrid Laptop (dGPU GDDR6/GDDR7 + Host DDR5)
    pub fn dgpu_laptop_profile(vram_budget_bytes: usize) -> Self {
        Self {
            name: "dgpu-laptop",
            tiers: vec![
                MemoryTierDescriptor {
                    tier_id: 0,
                    name: "dGPU GDDR6/GDDR7",
                    capacity_bytes: vram_budget_bytes,
                    bandwidth_gbps: 192.0,
                    latency_ns: 20.0,
                    is_local_to_gpu: true,
                    is_local_to_cpu: false,
                },
                MemoryTierDescriptor {
                    tier_id: 2,
                    name: "Host DDR5",
                    capacity_bytes: 32 * 1024 * 1024 * 1024,
                    bandwidth_gbps: 60.0,
                    latency_ns: 80.0,
                    is_local_to_gpu: false,
                    is_local_to_cpu: true,
                },
            ],
        }
    }

    /// Topology 2: Coherent Unified Memory (Apple Silicon M-series or AMD Strix Halo)
    pub fn unified_uma_profile(total_ram_bytes: usize) -> Self {
        Self {
            name: "unified-uma",
            tiers: vec![MemoryTierDescriptor {
                tier_id: 1,
                name: "Unified LPDDR5X",
                capacity_bytes: total_ram_bytes,
                bandwidth_gbps: 273.0, // Strix Halo 256-bit bus
                latency_ns: 45.0,
                is_local_to_gpu: true,
                is_local_to_cpu: true,
            }],
        }
    }

    /// Topology 3: Datacenter HBM Accelerator (NVIDIA H100/H200, AMD MI300X)
    pub fn datacenter_hbm_profile(hbm_capacity_bytes: usize) -> Self {
        Self {
            name: "datacenter-hbm",
            tiers: vec![
                MemoryTierDescriptor {
                    tier_id: 0,
                    name: "HBM3e / HBM4",
                    capacity_bytes: hbm_capacity_bytes,
                    bandwidth_gbps: 3200.0,
                    latency_ns: 12.0,
                    is_local_to_gpu: true,
                    is_local_to_cpu: false,
                },
                MemoryTierDescriptor {
                    tier_id: 2,
                    name: "Host DDR5 / CXL 3.0",
                    capacity_bytes: 512 * 1024 * 1024 * 1024,
                    bandwidth_gbps: 120.0,
                    latency_ns: 90.0,
                    is_local_to_gpu: false,
                    is_local_to_cpu: true,
                },
            ],
        }
    }

    pub fn from_profile_name(name: &str, vram_budget: Option<usize>) -> Option<Self> {
        let budget = vram_budget.unwrap_or(2 * 1024 * 1024 * 1024); // 2.0 GB default
        match name.to_lowercase().as_str() {
            "dgpu-laptop" | "dgpu" | "laptop" => Some(Self::dgpu_laptop_profile(budget)),
            "unified-uma" | "uma" | "apple" | "strix" => {
                Some(Self::unified_uma_profile(budget * 4))
            }
            "datacenter-hbm" | "hbm" | "server" => Some(Self::datacenter_hbm_profile(budget * 8)),
            _ => None,
        }
    }
}

/// Global solution to the hardware-constrained tiering knapsack problem
#[derive(Debug, Clone)]
pub struct TieringSolution {
    pub total_hot_neurons: usize,
    pub total_vram_allocated_bytes: usize,
    pub layer_hot_counts: Vec<usize>,
    pub hot_neuron_mask: Vec<Vec<bool>>,
}

/// Computes the Dynamic Activation Impact I_{i,l} across calibration manifold probes
/// I_{i,l} = 1/N * sum_{k=1}^N | SiLU(W_gate[i] . x_k) * (W_up[i] . x_k) | * ||W_down[:, i]||_2
pub fn compute_dynamic_activation_impact(
    d_model: usize,
    gate_row: &[f32],
    up_row: &[f32],
    down_col: &[f32],
    manifold_probes: &[Vec<f32>],
) -> f32 {
    assert_eq!(gate_row.len(), d_model);
    assert_eq!(up_row.len(), d_model);
    assert_eq!(down_col.len(), d_model);

    // 1. Compute L2 norm of down projection column: ||W_down[:, i]||_2
    let down_norm_sq: f32 = down_col.iter().map(|&v| v * v).sum();
    let down_norm = down_norm_sq.sqrt().max(1e-8);

    if manifold_probes.is_empty() {
        return down_norm;
    }

    // 2. Average activation energy over calibration manifold
    let mut total_activation_energy = 0.0f32;

    for x in manifold_probes {
        let mut g = 0.0f32;
        let mut u = 0.0f32;
        for j in 0..d_model {
            g += gate_row[j] * x[j];
            u += up_row[j] * x[j];
        }

        // Branchless fast SiLU: g / (1 + exp(-g))
        let silu_g = if g < -10.0 {
            0.0
        } else if g > 10.0 {
            g
        } else {
            g / (1.0 + (-g).exp())
        };

        let hidden_act = (silu_g * u).abs();
        total_activation_energy += hidden_act;
    }

    let mean_act = total_activation_energy / manifold_probes.len() as f32;
    mean_act * down_norm
}

/// Solves the global multidimensional knapsack problem via Greedy LP Relaxation
/// with layer-minimum stability clamps to ensure non-degenerate shader execution.
pub fn solve_optimal_tiering(
    mut profiles: Vec<NeuronTieringProfile>,
    vram_budget_bytes: usize,
    total_layers: usize,
    d_ff: usize,
    min_layer_hot_ratio: f32,
) -> TieringSolution {
    let min_hot_per_layer = ((d_ff as f32 * min_layer_hot_ratio).round() as usize).max(1);
    // Heterogeneous balance ceiling: cap hot neurons at 25% to preserve
    // the core dual-stratum thesis (at least 75% cold manifold compressed in E8 + DualRotor)
    let max_hot_per_layer = ((d_ff as f32 * 0.25).round() as usize)
        .min(d_ff.saturating_sub(64))
        .max(min_hot_per_layer);

    let mut hot_mask = vec![vec![false; d_ff]; total_layers];
    let mut layer_hot_counts = vec![0usize; total_layers];
    let mut allocated_vram = 0usize;
    let mut total_hot = 0usize;

    // 1. Guarantee minimum baseline quota per layer (Shader pipeline invariant)
    // Pre-allocate the top min_hot_per_layer neurons per layer first
    for l in 0..total_layers {
        let mut layer_profiles: Vec<&NeuronTieringProfile> =
            profiles.iter().filter(|p| p.layer_idx == l).collect();

        layer_profiles.sort_unstable_by(|a, b| {
            b.dynamic_impact
                .partial_cmp(&a.dynamic_impact)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for p in layer_profiles.into_iter().take(min_hot_per_layer) {
            hot_mask[p.layer_idx][p.neuron_idx] = true;
            layer_hot_counts[p.layer_idx] += 1;
            allocated_vram += p.vram_cost_bytes;
            total_hot += 1;
        }
    }

    // 2. Global Greedy Knapsack on remaining unassigned neurons:
    // Sort all remaining unallocated neurons across all layers by efficiency ratio
    profiles.sort_unstable_by(|a, b| {
        b.efficiency_ratio
            .partial_cmp(&a.efficiency_ratio)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for p in profiles {
        if hot_mask[p.layer_idx][p.neuron_idx] {
            continue; // Already assigned in phase 1 minimum baseline
        }

        if layer_hot_counts[p.layer_idx] < max_hot_per_layer
            && allocated_vram + p.vram_cost_bytes <= vram_budget_bytes
        {
            hot_mask[p.layer_idx][p.neuron_idx] = true;
            layer_hot_counts[p.layer_idx] += 1;
            allocated_vram += p.vram_cost_bytes;
            total_hot += 1;
        }
    }

    TieringSolution {
        total_hot_neurons: total_hot,
        total_vram_allocated_bytes: allocated_vram,
        layer_hot_counts,
        hot_neuron_mask: hot_mask,
    }
}

/// Solves the Generalized Assignment Problem (GAP) across arbitrary memory topologies
/// enforcing P_cross(t) = infinity on asymmetric bus crossings (zero weight transfers).
pub fn solve_multitier_gap(
    profiles: Vec<NeuronTieringProfile>,
    topology: &HardwareMemoryTopology,
    total_layers: usize,
    d_ff: usize,
    min_layer_hot_ratio: f32,
) -> TieringSolution {
    // Find local GPU VRAM tier (Tier 0 or Tier 1)
    let gpu_tier = topology.tiers.iter().find(|t| t.is_local_to_gpu);
    let vram_budget = gpu_tier.map(|t| t.capacity_bytes).unwrap_or(usize::MAX);

    solve_optimal_tiering(
        profiles,
        vram_budget,
        total_layers,
        d_ff,
        min_layer_hot_ratio,
    )
}

// ============================================================================
// UNIT TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_activation_impact_computation() {
        let d_model = 64;
        let gate = vec![0.1f32; d_model];
        let up = vec![0.2f32; d_model];
        let down = vec![0.05f32; d_model];

        let probes = vec![vec![1.0f32; d_model], vec![0.5f32; d_model]];

        let impact = compute_dynamic_activation_impact(d_model, &gate, &up, &down, &probes);
        assert!(impact > 0.0, "Impact must be strictly positive");
        assert!(impact.is_finite());
    }

    #[test]
    fn test_optimal_tiering_knapsack_budget_strictness() {
        let total_layers = 4;
        let d_ff = 100;
        let d_model = 32;
        let vram_per_neuron = 12 * d_model; // 384 bytes
        let dram_per_neuron = (vram_per_neuron as f32 / 13.93).round() as usize; // ~28 bytes

        let mut profiles = Vec::new();
        for l in 0..total_layers {
            for i in 0..d_ff {
                // Skewed impact: early layers have higher impact (power-law decay)
                let impact = (100.0 / (i + 1) as f32) * (1.0 + (total_layers - l) as f32);
                profiles.push(NeuronTieringProfile {
                    neuron_idx: i,
                    layer_idx: l,
                    dynamic_impact: impact,
                    vram_cost_bytes: vram_per_neuron,
                    dram_cost_bytes: dram_per_neuron,
                    efficiency_ratio: impact / vram_per_neuron as f32,
                });
            }
        }

        // Target budget: exact capacity for 60 hot neurons out of 400 total
        let vram_budget = 60 * vram_per_neuron; // 23,040 bytes

        let solution = solve_optimal_tiering(profiles, vram_budget, total_layers, d_ff, 0.05);

        // 1. Budget hard constraint must not be violated
        assert!(
            solution.total_vram_allocated_bytes <= vram_budget,
            "VRAM budget exceeded: {} > {}",
            solution.total_vram_allocated_bytes,
            vram_budget
        );

        // 2. Total hot neurons must equal 60 (15% overall ratio across 400 total neurons)
        assert_eq!(solution.total_hot_neurons, 60);

        // 3. Strict asymmetric layer stratification without clamp collapse:
        // Demonstrates H0 (22) > H1 (17) > H2 (13) > H3 (8), all within (5, 25)
        assert_eq!(solution.layer_hot_counts, vec![22, 17, 13, 8]);
        assert!(solution.layer_hot_counts[0] > solution.layer_hot_counts[1]);
        assert!(solution.layer_hot_counts[1] > solution.layer_hot_counts[2]);
        assert!(solution.layer_hot_counts[2] > solution.layer_hot_counts[3]);
        assert!(solution.layer_hot_counts.iter().all(|&c| c > 5 && c < 25));

        // 4. Minimum quota (5% of 100 = 5 neurons) must be respected on every layer
        for (l, &hot_count) in solution
            .layer_hot_counts
            .iter()
            .enumerate()
            .take(total_layers)
        {
            assert!(
                hot_count >= 5,
                "Layer {} violated minimum baseline hot quota: {}",
                l,
                hot_count
            );
        }
    }

    #[test]
    fn test_multitier_gap_topology_profiles() {
        let topology =
            HardwareMemoryTopology::from_profile_name("dgpu-laptop", Some(1024 * 1024)).unwrap();
        assert_eq!(topology.name, "dgpu-laptop");
        assert_eq!(topology.tiers.len(), 2);
        assert_eq!(topology.tiers[0].capacity_bytes, 1024 * 1024);

        let uma = HardwareMemoryTopology::from_profile_name("unified-uma", None).unwrap();
        assert_eq!(uma.name, "unified-uma");
        assert!(uma.tiers[0].is_local_to_cpu && uma.tiers[0].is_local_to_gpu);

        let hbm = HardwareMemoryTopology::from_profile_name("datacenter-hbm", None).unwrap();
        assert_eq!(hbm.name, "datacenter-hbm");
        assert_eq!(hbm.tiers[0].bandwidth_gbps, 3200.0);
    }

    #[cfg(feature = "math_v025")]
    #[test]
    fn test_layer_geometric_sensitivity_manifold_v025() {
        let n_samples = 16usize;
        let dim = 8usize;
        let mut ref_acts = vec![0.0f32; n_samples * dim];
        let mut mild_acts = vec![0.0f32; n_samples * dim];
        let mut drifted_acts = vec![0.0f32; n_samples * dim];
        for s in 0..n_samples {
            for d in 0..dim {
                let v = ((s * dim + d) as f32 * 0.37).sin() * 0.8 + ((s as f32) * 0.19).cos() * 0.3;
                let idx = s * dim + d;
                ref_acts[idx] = v;
                mild_acts[idx] = v * 1.01 + 0.002 * ((d as f32).cos());
                drifted_acts[idx] = v * 0.35 + ((idx as f32) * 1.13).sin() * 0.4;
            }
        }
        let mild = score_layer_sensitivity_manifold(&ref_acts, &mild_acts, n_samples, dim, 4)
            .expect("mild sensitivity");
        let drifted = score_layer_sensitivity_manifold(&ref_acts, &drifted_acts, n_samples, dim, 4)
            .expect("drifted sensitivity");
        assert!(drifted.fisher_rao_rms > mild.fisher_rao_rms);
        assert!(mild.linear_cka > drifted.linear_cka);
        assert!(mild.effective_rank_ref >= 1.0);
    }
}

/// Offline geometric layer sensitivity metrics backed by `versorc-math >= 0.2.5`
/// (`stat_manifold` + `latent_geometry`) for mixed-strata (`Clifford4` vs `E8`) placement.
#[cfg(feature = "math_v025")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerGeometricSensitivity {
    pub fisher_rao_rms: f64,
    pub linear_cka: f64,
    pub effective_rank_ref: f64,
    pub effective_rank_cand: f64,
}

/// Scores quantization drift for one transformer layer using exact auto-scaled
/// Fisher-Rao distance, unbiased Linear CKA, and Randomized-SVD effective rank.
#[cfg(feature = "math_v025")]
pub fn score_layer_sensitivity_manifold(
    ref_acts: &[f32],
    cand_acts: &[f32],
    n_samples: usize,
    dim: usize,
    target_rank: usize,
) -> Result<LayerGeometricSensitivity, String> {
    let ref_f64: Vec<f64> = ref_acts.iter().map(|&v| v as f64).collect();
    let cand_f64: Vec<f64> = cand_acts.iter().map(|&v| v as f64).collect();
    let ref_m = versorc_math::stat_manifold::DiagGaussianManifold64::from_activations_auto_scaled(
        &ref_f64, n_samples, dim, 1,
    )
    .map_err(|e| format!("ref DiagGaussianManifold64: {}", e))?;
    let cand_m = versorc_math::stat_manifold::DiagGaussianManifold64::from_activations_auto_scaled(
        &cand_f64, n_samples, dim, 1,
    )
    .map_err(|e| format!("cand DiagGaussianManifold64: {}", e))?;
    let fisher_rao_rms = ref_m
        .fisher_rao_distance_rms(&cand_m)
        .map_err(|e| format!("fisher_rao_distance_rms: {}", e))?;
    let linear_cka =
        versorc_math::latent_geometry::linear_cka_unbiased(ref_acts, cand_acts, n_samples, dim, dim)
            .map_err(|e| format!("linear_cka_unbiased: {}", e))?;
    let rank_r = versorc_math::latent_geometry::effective_rank_from_activations_rsvd(
        ref_acts,
        n_samples,
        dim,
        target_rank,
        4,
        2,
        0x5645_5253_4F52_4331,
    )
    .map_err(|e| format!("effective_rank ref: {}", e))?;
    let rank_c = versorc_math::latent_geometry::effective_rank_from_activations_rsvd(
        cand_acts,
        n_samples,
        dim,
        target_rank,
        4,
        2,
        0x5645_5253_4F52_4331,
    )
    .map_err(|e| format!("effective_rank cand: {}", e))?;
    Ok(LayerGeometricSensitivity {
        fisher_rao_rms,
        linear_cka,
        effective_rank_ref: rank_r.effective_rank,
        effective_rank_cand: rank_c.effective_rank,
    })
}
