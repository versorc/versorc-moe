// [MOCK / RESEARCH ARTIFACT - INACTIVE / NON-PRODUCTION]
// NOTICE: Hyperbolic Poincaré geometry and tree routing research artifact.
// Disconnected from the active Transformer MoE inference engine.
// Preserved for provenance.

#![allow(dead_code, deprecated)]
// ============================================================================
// VERSORC: POINCARÉ NEURON TREE & GEODESIC CONE VRAM ORCHESTRATOR
// Hierarchical Hyperbolic Indexing of Quantum Clusters (C = 256) for Coalesced VRAM Loading
// ============================================================================

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use crate::poincare_geometry::{PoincarePoint, POINCARE_DIM};

pub const DEFAULT_BACKBONE_RADIUS: f32 = 0.20; // Clusters near origin (permanently pinned in VRAM)
pub const QUANTUM_CLUSTER_SIZE: usize = 256;   // Strict GGUF QK_K superblock quantization alignment
pub const POINCARE_CLUSTER_TREE_MAGIC: [u8; 4] = *b"PQCL"; // Poincaré Quantum CLuster Tree V1
pub const POINCARE_CLUSTER_TREE_MAGIC_V2: [u8; 4] = *b"PQC2"; // Poincaré Quantum CLuster Tree V2 (Strata adaptive heat)
pub const POINCARE_TREE_MAGIC: [u8; 4] = *b"POIN";         // Legacy neuron tree

/// Compact record of a Quantum Cluster (256 neurons) in hyperbolic space B^d
#[repr(C, align(16))]
#[derive(Debug, Copy, Clone)]
pub struct NeuronHyperbolicNode {
    pub layer_id: u16,
    pub cluster_idx: u32,
    pub neuron_idx: u32, // Primary neuron index base (cluster_idx * QUANTUM_CLUSTER_SIZE)
    pub coord: PoincarePoint,
    pub is_backbone: bool,
    pub cumulative_activations: u32,
    pub heat: f32,           // Strata-inspired adaptive heat (LFU-decay metric)
    pub last_turn_step: u64, // Generation step of last routing activation
}

impl NeuronHyperbolicNode {
    pub fn new(layer_id: u16, cluster_idx: u32, coord: PoincarePoint) -> Self {
        let is_backbone = coord.norm() <= DEFAULT_BACKBONE_RADIUS;
        let neuron_idx = cluster_idx * (QUANTUM_CLUSTER_SIZE as u32);
        Self {
            layer_id,
            cluster_idx,
            neuron_idx,
            coord,
            is_backbone,
            cumulative_activations: 0,
            heat: 0.0,
            last_turn_step: 0,
        }
    }

    #[inline(always)]
    pub fn neuron_range(&self, d_ff: usize) -> (usize, usize) {
        let start = (self.cluster_idx as usize) * QUANTUM_CLUSTER_SIZE;
        let end = (start + QUANTUM_CLUSTER_SIZE).min(d_ff);
        (start, end)
    }
}

/// Global Tree of Quantum Clusters in Poincaré Ball B^d
pub struct PoincareNeuronTree {
    pub num_layers: usize,
    pub d_ff: usize,
    pub num_clusters_per_layer: usize,
    pub nodes: Vec<NeuronHyperbolicNode>,
}

impl PoincareNeuronTree {
    #[inline(always)]
    pub fn num_clusters_for_d_ff(d_ff: usize) -> usize {
        (d_ff + QUANTUM_CLUSTER_SIZE - 1) / QUANTUM_CLUSTER_SIZE
    }

    #[inline(always)]
    pub fn cluster_to_neuron_range(cluster_idx: usize, d_ff: usize) -> (usize, usize) {
        let start = cluster_idx * QUANTUM_CLUSTER_SIZE;
        let end = (start + QUANTUM_CLUSTER_SIZE).min(d_ff);
        (start, end)
    }

    #[inline(always)]
    pub fn neuron_to_cluster(neuron_idx: usize) -> usize {
        neuron_idx / QUANTUM_CLUSTER_SIZE
    }

    /// Initializes hyperbolic cluster tree by calculating real salience
    /// of model weights from the zero-copy GGUF reader.
    pub fn from_gguf_reader(reader: &crate::gguf_mmap_reader::GgufMmapTensorReader) -> Self {
        let num_layers = reader.get_block_count().unwrap_or(32) as usize;
        let d_ff = reader.get_feed_forward_length().unwrap_or(14336) as usize;
        let num_clusters_per_layer = Self::num_clusters_for_d_ff(d_ff);
        let total_clusters = num_layers * num_clusters_per_layer;
        let mut nodes = Vec::with_capacity(total_clusters);

        for l in 0..num_layers {
            let gate_name = format!("blk.{}.ffn_gate.weight", l);
            let up_name = format!("blk.{}.ffn_up.weight", l);
            let gate_data = reader.get_tensor_data(&gate_name);
            let up_data = reader.get_tensor_data(&up_name);

            // Calculate empirical salience for each cluster
            let mut cluster_saliences: Vec<(f32, usize)> = (0..num_clusters_per_layer)
                .map(|c| {
                    let salience = if let (Some(g), Some(u)) = (gate_data, up_data) {
                        let chunk_size = (g.len() / num_clusters_per_layer).max(1);
                        let start = c * chunk_size;
                        let end = (start + chunk_size).min(g.len());
                        let mut sum_sq = 0.0f32;
                        let step = if end - start > 2048 { (end - start) / 512 } else { 1 };
                        let mut count = 0usize;
                        for i in (start..end).step_by(step) {
                            let g_val = (g[i] as f32) - 128.0;
                            let u_val = (u[i.min(u.len() - 1)] as f32) - 128.0;
                            sum_sq += g_val * g_val + u_val * u_val;
                            count += 1;
                        }
                        (sum_sq / count.max(1) as f32).sqrt()
                    } else {
                        1.0 + ((c * 17 + l * 31) % 97) as f32 * 0.1
                    };

                    (salience, c)
                })
                .collect();

            // Sort by descending salience to identify top 10% clusters as backbone
            cluster_saliences.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let backbone_cutoff = (num_clusters_per_layer / 10).max(1);

            let mut is_backbone_map = vec![false; num_clusters_per_layer];
            for i in 0..backbone_cutoff {
                let cluster_idx = cluster_saliences[i].1;
                is_backbone_map[cluster_idx] = true;
            }

            for c in 0..num_clusters_per_layer {
                let is_root = is_backbone_map[c];
                let radius = if is_root {
                    0.08 + ((c % 5) as f32) * 0.03
                } else {
                    0.45 + ((c % 7) as f32) * 0.06
                };

                let angle = (c as f32 * 0.22) + (l as f32 * 0.13);
                let mut coords = [0.0f32; POINCARE_DIM];
                coords[0] = radius * angle.cos();
                coords[1] = radius * angle.sin();
                if POINCARE_DIM >= 4 {
                    coords[2] = radius * (angle * 0.5).sin();
                    coords[3] = radius * (angle * 0.5).cos();
                }

                let mut node = NeuronHyperbolicNode::new(l as u16, c as u32, PoincarePoint::new(coords));
                node.is_backbone = is_root;
                nodes.push(node);
            }
        }

        Self {
            num_layers,
            d_ff,
            num_clusters_per_layer,
            nodes,
        }
    }

    /// Initializes a cluster tree with deterministic hyperbolic coordinates
    pub fn new(num_layers: usize, d_ff: usize) -> Self {
        Self::new_uniform_uncalibrated(num_layers, d_ff)
    }

    /// Generates uncalibrated uniform topology when GGUF file is unavailable
    pub fn new_uniform_uncalibrated(num_layers: usize, d_ff: usize) -> Self {
        let num_clusters_per_layer = Self::num_clusters_for_d_ff(d_ff);
        let total_clusters = num_layers * num_clusters_per_layer;
        let mut nodes = Vec::with_capacity(total_clusters);

        for l in 0..num_layers {
            for c in 0..num_clusters_per_layer {
                let is_root = (c % 10) == 0;
                let radius = if is_root {
                    0.05 + ((c % 5) as f32) * 0.02
                } else {
                    0.35 + ((c % 7) as f32) * 0.07
                };

                let angle = (c as f32 * 0.1745) + (l as f32 * 0.1);
                let mut coords = [0.0f32; POINCARE_DIM];
                coords[0] = radius * angle.cos();
                coords[1] = radius * angle.sin();
                if POINCARE_DIM >= 4 {
                    coords[2] = radius * (angle * 0.5).sin();
                    coords[3] = radius * (angle * 0.5).cos();
                }

                nodes.push(NeuronHyperbolicNode::new(l as u16, c as u32, PoincarePoint::new(coords)));
            }
        }

        Self {
            num_layers,
            d_ff,
            num_clusters_per_layer,
            nodes,
        }
    }

    #[inline(always)]
    pub fn get_node_index(&self, layer: usize, cluster: usize) -> usize {
        layer * self.num_clusters_per_layer + cluster
    }

    /// Selects the Geodesic Cone for a given layer based on conversation barycenter mu_conv.
    /// Guarantees backbone inclusion and prioritizes hyperbolic affinity up to vram_cluster_budget.
    pub fn select_layer_geodesic_cone(
        &self,
        layer_id: usize,
        mu_conv: &PoincarePoint,
        vram_cluster_budget: usize,
        out_vram_indices: &mut Vec<u32>,
    ) {
        self.select_layer_geodesic_cone_adaptive(layer_id, mu_conv, vram_cluster_budget, 0.0, out_vram_indices);
    }

    /// Strata-inspired adaptive geodesic cone selection:
    /// Combines Poincare hyperbolic distance metric with runtime empirical heat (LFU-decay).
    /// composite_score = dist_key - (heat_weight * normalized_heat)
    pub fn select_layer_geodesic_cone_adaptive(
        &self,
        layer_id: usize,
        mu_conv: &PoincarePoint,
        vram_cluster_budget: usize,
        heat_weight: f32,
        out_vram_indices: &mut Vec<u32>,
    ) {
        out_vram_indices.clear();
        let start_idx = layer_id * self.num_clusters_per_layer;
        let end_idx = start_idx + self.num_clusters_per_layer;
        if end_idx > self.nodes.len() {
            return;
        }

        let layer_nodes = &self.nodes[start_idx..end_idx];

        // 1. Highest priority: Backbone clusters
        let mut candidates = Vec::with_capacity(layer_nodes.len());

        for (local_idx, node) in layer_nodes.iter().enumerate() {
            if node.is_backbone {
                out_vram_indices.push(local_idx as u32);
            } else {
                let dist_key = node.coord.hyperbolic_distance_key(mu_conv);
                let score = if heat_weight > 0.0 {
                    dist_key - (heat_weight * (node.heat / (node.heat + 10.0)))
                } else {
                    dist_key
                };
                candidates.push((score, local_idx as u32));
            }
        }

        // 2. Fill remaining cluster budget with lowest score (nearest + hottest)
        let remaining_budget = vram_cluster_budget.saturating_sub(out_vram_indices.len());
        if remaining_budget > 0 && !candidates.is_empty() {
            let k = remaining_budget.min(candidates.len());
            let _ = candidates.select_nth_unstable_by(k - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            for (_, idx) in &candidates[..k] {
                out_vram_indices.push(*idx);
            }
        }
    }

    /// Strata-inspired Per-Layer Admission Quota Allocation:
    /// Splits total VRAM cluster budget into isolated per-layer allocations,
    /// guaranteeing every layer gets its fair share of VRAM hot slots and preventing early-layer starvation.
    pub fn calculate_per_layer_quotas(&self, total_cluster_budget: usize) -> Vec<usize> {
        if self.num_layers == 0 {
            return Vec::new();
        }
        let base_quota = total_cluster_budget / self.num_layers;
        let remainder = total_cluster_budget % self.num_layers;
        let mut quotas = vec![base_quota; self.num_layers];
        // Distribute remainder across middle layers (statistically higher routing entropy)
        for i in 0..remainder {
            let target_layer = (self.num_layers / 4 + i) % self.num_layers;
            quotas[target_layer] += 1;
        }
        for q in quotas.iter_mut() {
            *q = (*q).min(self.num_clusters_per_layer);
        }
        quotas
    }

    /// Records access to a cluster, incrementing cumulative activations and heat.
    pub fn record_cluster_access(&mut self, layer_id: usize, cluster_idx: usize, current_step: u64) {
        let node_idx = self.get_node_index(layer_id, cluster_idx);
        if node_idx < self.nodes.len() {
            let node = &mut self.nodes[node_idx];
            node.cumulative_activations = node.cumulative_activations.saturating_add(1);
            node.heat += 1.0;
            node.last_turn_step = current_step;
            if node.cumulative_activations > 100 && node.coord.norm() <= DEFAULT_BACKBONE_RADIUS {
                node.is_backbone = true;
            }
        }
    }

    /// Strata LFU-decay: Applies exponential decay to heat across all clusters in the model.
    /// Typically invoked at the boundary of each conversation turn (e.g. decay_factor = 0.95).
    pub fn apply_heat_decay(&mut self, decay_factor: f32) {
        let factor = decay_factor.clamp(0.0, 1.0);
        for node in &mut self.nodes {
            node.heat *= factor;
        }
    }

    /// Real-time update via Riemannian Stochastic Gradient Descent (RSGD).
    /// Pulls active clusters closer to conversation focal point mu_conv and updates backbone state.
    pub fn update_activations_rsgd(
        &mut self,
        layer_id: usize,
        mu_conv: &PoincarePoint,
        real_activations: &[f32],
        act_threshold: f32,
        learning_rate: f32,
    ) {
        let start_idx = layer_id * self.num_clusters_per_layer;
        let end_idx = (start_idx + self.num_clusters_per_layer).min(self.nodes.len());

        for (local_idx, node) in self.nodes[start_idx..end_idx].iter_mut().enumerate() {
            let act = if real_activations.len() >= self.d_ff {
                let start_n = local_idx * QUANTUM_CLUSTER_SIZE;
                let end_n = (start_n + QUANTUM_CLUSTER_SIZE).min(real_activations.len());
                real_activations[start_n..end_n]
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()))
            } else {
                real_activations.get(local_idx).copied().unwrap_or(0.0).abs()
            };

            if act > act_threshold {
                node.cumulative_activations += 1;

                // Euclidean gradient of distance towards mu_conv: grad_E = 2 * (z - mu)
                let mut euclid_grad = [0.0f32; POINCARE_DIM];
                for d in 0..POINCARE_DIM {
                    euclid_grad[d] = 2.0f32 * (node.coord.coords[d] - mu_conv.coords[d]);
                }

                // Adaptive Riemannian RSGD step weighted by cluster activation magnitude
                node.coord.rsgd_step(&euclid_grad, learning_rate * act.min(2.0));

                // If cluster activates persistently across multiple turns and nears the origin, promote to backbone
                if node.cumulative_activations > 100 && node.coord.norm() <= DEFAULT_BACKBONE_RADIUS {
                    node.is_backbone = true;
                }
            }
        }
    }

    /// Saves entire cluster hierarchy to compact binary format with Strata-style adaptive heat
    pub fn save_to_disk<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut file = File::create(path)?;
        file.write_all(&POINCARE_CLUSTER_TREE_MAGIC_V2)?;
        file.write_all(&(self.num_layers as u32).to_le_bytes())?;
        file.write_all(&(self.d_ff as u32).to_le_bytes())?;
        file.write_all(&(self.num_clusters_per_layer as u32).to_le_bytes())?;
        file.write_all(&(POINCARE_DIM as u32).to_le_bytes())?;

        for node in &self.nodes {
            file.write_all(&node.layer_id.to_le_bytes())?;
            file.write_all(&node.cluster_idx.to_le_bytes())?;
            file.write_all(&[if node.is_backbone { 1u8 } else { 0u8 }])?;
            file.write_all(&node.cumulative_activations.to_le_bytes())?;
            file.write_all(&node.heat.to_le_bytes())?;
            file.write_all(&node.last_turn_step.to_le_bytes())?;
            for &c in &node.coord.coords {
                file.write_all(&c.to_le_bytes())?;
            }
        }
        file.flush()?;
        Ok(())
    }

    /// Loads cluster tree from disk (supports both V1 PQCL and V2 PQC2 formats seamlessly)
    pub fn load_from_disk<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        let is_v2 = if magic == POINCARE_CLUSTER_TREE_MAGIC_V2 {
            true
        } else if magic == POINCARE_CLUSTER_TREE_MAGIC {
            false
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Incompatible tree format: expected PQCL (v1) or PQC2 (v2) quantum cluster tree",
            ));
        };

        let mut buf_u32 = [0u8; 4];
        file.read_exact(&mut buf_u32)?;
        let num_layers = u32::from_le_bytes(buf_u32) as usize;

        file.read_exact(&mut buf_u32)?;
        let d_ff = u32::from_le_bytes(buf_u32) as usize;

        file.read_exact(&mut buf_u32)?;
        let num_clusters_per_layer = u32::from_le_bytes(buf_u32) as usize;

        file.read_exact(&mut buf_u32)?;
        let dim = u32::from_le_bytes(buf_u32) as usize;
        if dim != POINCARE_DIM {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Incompatible Poincare dimension"));
        }

        let total = num_layers * num_clusters_per_layer;
        let mut nodes = Vec::with_capacity(total);

        for _ in 0..total {
            let mut buf_u16 = [0u8; 2];
            file.read_exact(&mut buf_u16)?;
            let layer_id = u16::from_le_bytes(buf_u16);

            file.read_exact(&mut buf_u32)?;
            let cluster_idx = u32::from_le_bytes(buf_u32);

            let mut buf_bool = [0u8; 1];
            file.read_exact(&mut buf_bool)?;
            let is_backbone = buf_bool[0] != 0;

            file.read_exact(&mut buf_u32)?;
            let cumulative_activations = u32::from_le_bytes(buf_u32);

            let (heat, last_turn_step) = if is_v2 {
                let mut buf_f32 = [0u8; 4];
                file.read_exact(&mut buf_f32)?;
                let mut buf_u64 = [0u8; 8];
                file.read_exact(&mut buf_u64)?;
                (f32::from_le_bytes(buf_f32), u64::from_le_bytes(buf_u64))
            } else {
                (0.0f32, 0u64)
            };

            let mut coords = [0.0f32; POINCARE_DIM];
            for d in 0..POINCARE_DIM {
                file.read_exact(&mut buf_u32)?;
                coords[d] = f32::from_le_bytes(buf_u32);
            }

            nodes.push(NeuronHyperbolicNode {
                layer_id,
                cluster_idx,
                neuron_idx: cluster_idx * (QUANTUM_CLUSTER_SIZE as u32),
                coord: PoincarePoint::new(coords),
                is_backbone,
                cumulative_activations,
                heat,
                last_turn_step,
            });
        }

        Ok(Self {
            num_layers,
            d_ff,
            num_clusters_per_layer,
            nodes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_geodesic_cone_selection() {
        let tree = PoincareNeuronTree::new(4, 1024); // 4 clusters per layer
        assert_eq!(tree.num_clusters_per_layer, 4);
        let mu_systems = PoincarePoint::new([0.6, 0.2, 0.0, 0.0]);
        let mut selected = Vec::new();

        tree.select_layer_geodesic_cone(0, &mu_systems, 2, &mut selected);

        assert_eq!(selected.len(), 2);
        // Must contain backbone clusters
        let backbone_count = selected.iter().filter(|&&idx| tree.nodes[idx as usize].is_backbone).count();
        assert!(backbone_count > 0, "Must include pinned backbone clusters");
    }

    #[test]
    fn test_tree_disk_serialization() {
        let tree = PoincareNeuronTree::new(2, 512); // 2 clusters per layer
        let temp_path = std::env::temp_dir().join("test_poincare_cluster_tree.bin");

        tree.save_to_disk(&temp_path).expect("Failed to save cluster tree");
        let loaded = PoincareNeuronTree::load_from_disk(&temp_path).expect("Failed to load cluster tree");

        assert_eq!(tree.num_layers, loaded.num_layers);
        assert_eq!(tree.d_ff, loaded.d_ff);
        assert_eq!(tree.num_clusters_per_layer, loaded.num_clusters_per_layer);
        assert_eq!(tree.nodes.len(), loaded.nodes.len());

        let _ = std::fs::remove_file(temp_path);
    }

    #[test]
    fn test_poincare_tree_from_real_weight_norms() {
        let mut stream = Vec::new();
        stream.extend_from_slice(b"GGUF");
        stream.extend_from_slice(&3u32.to_le_bytes());
        stream.extend_from_slice(&2u64.to_le_bytes());
        stream.extend_from_slice(&3u64.to_le_bytes());

        let k1 = "general.architecture";
        stream.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        stream.extend_from_slice(k1.as_bytes());
        stream.extend_from_slice(&8u32.to_le_bytes());
        let v1 = "llama";
        stream.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        stream.extend_from_slice(v1.as_bytes());

        let k2 = "llama.block_count";
        stream.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        stream.extend_from_slice(k2.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes());
        stream.extend_from_slice(&1u32.to_le_bytes());

        let k3 = "llama.feed_forward_length";
        stream.extend_from_slice(&(k3.len() as u64).to_le_bytes());
        stream.extend_from_slice(k3.as_bytes());
        stream.extend_from_slice(&4u32.to_le_bytes());
        stream.extend_from_slice(&512u32.to_le_bytes());

        let t1 = "blk.0.ffn_gate.weight";
        stream.extend_from_slice(&(t1.len() as u64).to_le_bytes());
        stream.extend_from_slice(t1.as_bytes());
        stream.extend_from_slice(&2u32.to_le_bytes());
        stream.extend_from_slice(&16u64.to_le_bytes());
        stream.extend_from_slice(&512u64.to_le_bytes());
        stream.extend_from_slice(&0u32.to_le_bytes());
        stream.extend_from_slice(&0u64.to_le_bytes());

        let t2 = "blk.0.ffn_up.weight";
        stream.extend_from_slice(&(t2.len() as u64).to_le_bytes());
        stream.extend_from_slice(t2.as_bytes());
        stream.extend_from_slice(&2u32.to_le_bytes());
        stream.extend_from_slice(&16u64.to_le_bytes());
        stream.extend_from_slice(&512u64.to_le_bytes());
        stream.extend_from_slice(&0u32.to_le_bytes());
        stream.extend_from_slice(&512u64.to_le_bytes());

        let hlen = stream.len();
        let aligned = ((hlen + 31) / 32) * 32;
        stream.resize(aligned, 0);

        let mut data_c0 = vec![128u8; 256];
        let mut data_c1 = vec![250u8; 256];

        stream.append(&mut data_c0.clone());
        stream.append(&mut data_c1.clone());
        stream.append(&mut data_c0);
        stream.append(&mut data_c1);

        let reader = crate::gguf_mmap_reader::GgufMmapTensorReader::from_bytes(&stream).expect("Must parse GGUF");
        let tree = PoincareNeuronTree::from_gguf_reader(&reader);

        assert_eq!(tree.num_layers, 1);
        assert_eq!(tree.d_ff, 512);
        assert_eq!(tree.num_clusters_per_layer, 2);

        assert!(tree.nodes[1].is_backbone, "Cluster 1 with high real norm must be backbone");
        assert!(!tree.nodes[0].is_backbone, "Cluster 0 with low real norm must not be backbone");
    }

    #[test]
    fn test_adaptive_heat_tracking_and_decay() {
        let mut tree = PoincareNeuronTree::new(2, 512); // 2 clusters per layer
        assert_eq!(tree.num_clusters_per_layer, 2);

        // Cluster (0, 1) receives 5 accesses
        for _ in 0..5 {
            tree.record_cluster_access(0, 1, 10);
        }
        let node_idx = tree.get_node_index(0, 1);
        assert_eq!(tree.nodes[node_idx].heat, 5.0);
        assert_eq!(tree.nodes[node_idx].last_turn_step, 10);

        // Aplicar decaimiento LFU (0.8)
        tree.apply_heat_decay(0.8);
        assert!((tree.nodes[node_idx].heat - 4.0).abs() < 1e-5);

        // Adaptive selection test
        let mut cone = Vec::new();
        let mu = PoincarePoint::origin();
        tree.select_layer_geodesic_cone_adaptive(0, &mu, 1, 2.0, &mut cone);
        assert_eq!(cone.len(), 1);
    }

    #[test]
    fn test_per_layer_quota_allocation() {
        let tree = PoincareNeuronTree::new(4, 1024); // 4 clusters per layer, 4 layers = 16 total
        let quotas = tree.calculate_per_layer_quotas(10);
        assert_eq!(quotas.len(), 4);
        let total_allocated: usize = quotas.iter().sum();
        assert_eq!(total_allocated, 10);
        // Each layer must receive at least 2 slots
        for &q in &quotas {
            assert!(q >= 2);
            assert!(q <= 4);
        }
    }

    #[test]
    fn test_save_and_load_v2_cluster_tree() {
        let mut tree = PoincareNeuronTree::new(2, 512);
        tree.record_cluster_access(1, 0, 42);
        tree.record_cluster_access(1, 0, 42);

        let temp_path = std::env::temp_dir().join(format!("test_v2_tree_{}.bin", std::process::id()));
        tree.save_to_disk(&temp_path).expect("Failed to save V2 cluster tree");

        let loaded = PoincareNeuronTree::load_from_disk(&temp_path).expect("Failed to load V2 cluster tree");
        assert_eq!(loaded.num_layers, 2);
        assert_eq!(loaded.d_ff, 512);

        let idx = loaded.get_node_index(1, 0);
        assert_eq!(loaded.nodes[idx].heat, 2.0);
        assert_eq!(loaded.nodes[idx].last_turn_step, 42);

        let _ = std::fs::remove_file(temp_path);
    }
}

