// [MOCK / RESEARCH ARTIFACT - INACTIVE / NON-PRODUCTION]
// NOTICE: Hyperbolic Poincaré geometry and tree routing research artifact.
// Disconnected from the active Transformer MoE inference engine.
// Preserved for provenance.

#![allow(dead_code, deprecated)]
// ============================================================================
// VERSORC: POINCARÉ BALL HYPERBOLIC GEOMETRY ENGINE (B^d)
// Conformal Hyperbolic Algebra for Hierarchical Neuron Steering
// Metrics, Möbius Gyrovector Addition, Einstein Midpoint, and RSGD
// ============================================================================

pub const POINCARE_DIM: usize = 4; // 4D provides sufficient capacity for deep hierarchies
pub const EPSILON_BOUNDARY: f32 = 1e-5;
pub const MAX_NORM_SQ: f32 = (1.0 - EPSILON_BOUNDARY) * (1.0 - EPSILON_BOUNDARY);

/// Point in Poincaré Ball B^d (Curvature c = -1)
#[repr(C, align(16))]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PoincarePoint {
    pub coords: [f32; POINCARE_DIM],
}

impl Default for PoincarePoint {
    #[inline(always)]
    fn default() -> Self {
        Self::origin()
    }
}

impl PoincarePoint {
    #[inline(always)]
    pub fn new(coords: [f32; POINCARE_DIM]) -> Self {
        let mut pt = Self { coords };
        pt.project_to_ball();
        pt
    }

    #[inline(always)]
    pub fn origin() -> Self {
        Self { coords: [0.0f32; POINCARE_DIM] }
    }

    #[inline(always)]
    pub fn norm_sq(&self) -> f32 {
        let mut sum = 0.0f32;
        for &x in &self.coords {
            sum += x * x;
        }
        sum
    }

    #[inline(always)]
    pub fn norm(&self) -> f32 {
        self.norm_sq().sqrt()
    }

    /// Ensures point resides strictly inside the open ball ||z|| < 1
    #[inline(always)]
    pub fn project_to_ball(&mut self) {
        let n_sq = self.norm_sq();
        if n_sq >= MAX_NORM_SQ {
            let n = n_sq.sqrt();
            let scale = (1.0 - EPSILON_BOUNDARY) / n.max(1e-7);
            for x in &mut self.coords {
                *x *= scale;
            }
        }
    }

    /// Conformal factor of Riemannian metric: lambda_x = 2 / (1 - ||x||^2)
    #[inline(always)]
    pub fn lambda(&self) -> f32 {
        let n_sq = self.norm_sq().min(MAX_NORM_SQ);
        2.0f32 / (1.0f32 - n_sq)
    }

    /// Fast monotonic key for ranking hyperbolic distance to `other` without transcendental functions (no sqrt/ln/arcosh).
    /// Strictly preserves ranking order for fixed target `other`.
    #[inline(always)]
    pub fn hyperbolic_distance_key(&self, other: &Self) -> f32 {
        let mut diff_sq = 0.0f32;
        for i in 0..POINCARE_DIM {
            let d = self.coords[i] - other.coords[i];
            diff_sq += d * d;
        }
        let u_sq = self.norm_sq().min(MAX_NORM_SQ);
        diff_sq / (1.0f32 - u_sq).max(1e-7)
    }

    /// Geodesic hyperbolic distance:
    /// d_B(u, v) = arcosh(1 + 2 * ||u - v||^2 / ((1 - ||u||^2) * (1 - ||v||^2)))
    #[inline(always)]
    pub fn distance(&self, other: &Self) -> f32 {
        let mut diff_sq = 0.0f32;
        for i in 0..POINCARE_DIM {
            let d = self.coords[i] - other.coords[i];
            diff_sq += d * d;
        }

        let u_sq = self.norm_sq().min(MAX_NORM_SQ);
        let v_sq = other.norm_sq().min(MAX_NORM_SQ);

        let denom = (1.0f32 - u_sq) * (1.0f32 - v_sq);
        let delta = 1.0f32 + (2.0f32 * diff_sq) / denom.max(1e-9);

        // arcosh(x) = ln(x + sqrt(x^2 - 1))
        let delta_clamped = delta.max(1.0f32);
        (delta_clamped + (delta_clamped * delta_clamped - 1.0f32).sqrt()).ln()
    }


    /// Mobius gyrovector addition u (+) v:
    /// u \oplus v = \frac{(1 + 2<u, v> + ||v||^2) u + (1 - ||u||^2) v}{1 + 2<u, v> + ||u||^2 ||v||^2}
    pub fn mobius_add(&self, other: &Self) -> Self {
        let mut dot = 0.0f32;
        for i in 0..POINCARE_DIM {
            dot += self.coords[i] * other.coords[i];
        }

        let u_sq = self.norm_sq();
        let v_sq = other.norm_sq();

        let denom = 1.0f32 + 2.0f32 * dot + u_sq * v_sq;
        let c_u = 1.0f32 + 2.0f32 * dot + v_sq;
        let c_v = 1.0f32 - u_sq;

        let mut res = [0.0f32; POINCARE_DIM];
        for i in 0..POINCARE_DIM {
            res[i] = (c_u * self.coords[i] + c_v * other.coords[i]) / denom.max(1e-8);
        }

        Self::new(res)
    }

    /// Conversion from Poincaré to Klein Model (where geodesics are Euclidean straight lines)
    /// k = 2 * u / (1 + ||u||^2)
    #[inline(always)]
    pub fn to_klein(&self) -> [f32; POINCARE_DIM] {
        let u_sq = self.norm_sq();
        let factor = 2.0f32 / (1.0f32 + u_sq);
        let mut k = [0.0f32; POINCARE_DIM];
        for i in 0..POINCARE_DIM {
            k[i] = self.coords[i] * factor;
        }
        k
    }

    /// Conversion from Klein back to Poincaré Ball
    /// u = k / (1 + sqrt(1 - ||k||^2))
    #[inline(always)]
    pub fn from_klein(k: &[f32; POINCARE_DIM]) -> Self {
        let mut k_sq = 0.0f32;
        for &x in k {
            k_sq += x * x;
        }
        let k_sq_clamped = k_sq.min(MAX_NORM_SQ);
        let denom = 1.0f32 + (1.0f32 - k_sq_clamped).sqrt();
        let mut u = [0.0f32; POINCARE_DIM];
        for i in 0..POINCARE_DIM {
            u[i] = k[i] / denom.max(1e-7);
        }
        Self::new(u)
    }

    /// Exact closed-form O(K) computation of the Einstein Hyperbolic Midpoint
    /// using projective equivalence in the Klein model:
    /// \mu_K = \frac{\sum_k w_k \gamma_k k_k}{\sum_k w_k \gamma_k}, \quad \gamma_k = \frac{1}{\sqrt{1 - ||k_k||^2}}
    pub fn einstein_midpoint(points: &[Self], weights: &[f32]) -> Self {
        if points.is_empty() {
            return Self::origin();
        }
        if points.len() == 1 {
            return points[0];
        }

        let mut sum_k = [0.0f32; POINCARE_DIM];
        let mut sum_gamma = 0.0f32;

        for (pt, &w) in points.iter().zip(weights.iter()) {
            if w <= 0.0 {
                continue;
            }
            let k = pt.to_klein();
            let mut k_sq = 0.0f32;
            for &x in &k {
                k_sq += x * x;
            }
            let gamma = 1.0f32 / (1.0f32 - k_sq.min(MAX_NORM_SQ)).sqrt().max(1e-7);
            let eff_w = w * gamma;

            for i in 0..POINCARE_DIM {
                sum_k[i] += eff_w * k[i];
            }
            sum_gamma += eff_w;
        }

        if sum_gamma <= 1e-9 {
            return points[0];
        }

        let mut mean_k = [0.0f32; POINCARE_DIM];
        for i in 0..POINCARE_DIM {
            mean_k[i] = sum_k[i] / sum_gamma;
        }

        Self::from_klein(&mean_k)
    }

    /// Riemannian Stochastic Gradient Descent (RSGD) step with Conformal Factor:
    /// z^{(t+1)} = z^{(t)} - \eta * ((1 - ||z||^2) / 2)^2 * \nabla_E \mathcal{L}
    #[inline(always)]
    pub fn rsgd_step(&mut self, euclid_grad: &[f32; POINCARE_DIM], learning_rate: f32) {
        let n_sq = self.norm_sq().min(MAX_NORM_SQ);
        // Riemannian scaling conformal factor
        let conf = (1.0f32 - n_sq) * 0.5f32;
        let riemann_scale = learning_rate * (conf * conf);

        for i in 0..POINCARE_DIM {
            self.coords[i] -= riemann_scale * euclid_grad[i];
        }
        self.project_to_ball();
    }

    /// Conformal exponential map from the tangent plane at origin to ball B^4:
    /// z_c = \tanh(||v|| / 2) \cdot \frac{v}{||v|| + \epsilon}
    #[inline(always)]
    pub fn exp_map_zero(v: &[f32; POINCARE_DIM]) -> Self {
        let mut norm_sq = 0.0f32;
        for &x in v {
            norm_sq += x * x;
        }
        let norm = norm_sq.sqrt();
        let scale = (norm * 0.5f32).tanh() / (norm + 1e-7);
        let mut z = [0.0f32; POINCARE_DIM];
        for i in 0..POINCARE_DIM {
            z[i] = v[i] * scale;
        }
        Self::new(z)
    }
}

// ============================================================================
// SEMIF FAST SINGLE-PASS SEMANTIC CONTEXT CLASSIFIER
// Hyperbolic Semantic Anchor Mapping into Poincaré Ball B^4 via Einstein Midpoint
// ============================================================================

#[derive(Debug, Clone)]
pub struct SemanticDomainAnchor {
    pub name: &'static str,
    pub keywords: &'static [&'static str],
    pub anchor_point: PoincarePoint,
}

pub struct SemIfClassifier {
    pub domains: Vec<SemanticDomainAnchor>,
    pub temperature: f32,
}

impl Default for SemIfClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SemIfClassifier {
    pub fn new() -> Self {
        let domains = vec![
            SemanticDomainAnchor {
                name: "Systems & Low-Level (Rust, C++, SIMD, Vulkan, Linux)",
                keywords: &[
                    "rust", "c++", "kernel", "vulkan", "simd", "avx", "pointer", "memory",
                    "driver", "cuda", "ptx", "assembly", "spir-v", "shm", "posix", "thread",
                    "threads", "hardware", "architecture", "concurrency", "processor",
                ],
                anchor_point: PoincarePoint::new([0.65, 0.25, 0.15, -0.10]),
            },
            SemanticDomainAnchor {
                name: "High-Level Architecture & Backend (Web, API, Microservices)",
                keywords: &[
                    "http", "api", "database", "sql", "rest", "server", "json", "endpoint",
                    "cloud", "docker", "auth", "token", "async", "gateway", "microservice",
                ],
                anchor_point: PoincarePoint::new([0.20, 0.65, -0.20, 0.15]),
            },
            SemanticDomainAnchor {
                name: "Mathematics, Algorithms & Science",
                keywords: &[
                    "math", "matrix", "tensor", "integral", "derivative", "eigen", "proof",
                    "algorithm", "hash", "crypto", "poincare", "geometry", "hyperbolic", "norm",
                ],
                anchor_point: PoincarePoint::new([-0.60, 0.35, 0.30, 0.10]),
            },
            SemanticDomainAnchor {
                name: "Natural Language, Reasoning & Humanities",
                keywords: &[
                    "summary", "explain", "why", "history", "philosophy", "translate",
                    "compare", "write", "essay", "analyze", "creative", "context", "story",
                ],
                anchor_point: PoincarePoint::new([-0.25, -0.65, 0.10, -0.25]),
            },
            SemanticDomainAnchor {
                name: "Data Science, Neural Networks & AI Architecture",
                keywords: &[
                    "transformer", "attention", "gradient", "loss", "backprop", "embedding",
                    "layer", "weights", "gguf", "llama", "deepseek", "qwen", "sparse", "moe",
                ],
                anchor_point: PoincarePoint::new([0.35, -0.20, 0.65, 0.20]),
            },
        ];

        Self {
            domains,
            temperature: 0.85,
        }
    }

    /// Evaluates incoming prompt in a single pass (Prefill Analysis).
    /// Returns the Poincaré Barycenter of conversation (mu_conv) and calibrated probabilities.
    pub fn classify_prompt_to_poincare(&self, prompt: &str) -> (PoincarePoint, Vec<(String, f32)>) {
        let text_lower = prompt.to_lowercase();
        let tokens: Vec<&str> = text_lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty())
            .collect();

        let mut raw_scores = vec![0.0f32; self.domains.len()];

        // 1. Direct token affinity scoring
        for (d_idx, domain) in self.domains.iter().enumerate() {
            let mut matches = 0.0f32;
            for &token in &tokens {
                for &kw in domain.keywords {
                    if token == kw {
                        matches += 2.5;
                    } else if token.contains(kw) || (kw.contains(token) && token.len() >= 4) {
                        matches += 1.0;
                    }
                }
            }
            raw_scores[d_idx] = matches;
        }

        let total_score: f32 = raw_scores.iter().sum();
        let probs: Vec<f32> = if total_score < 1.0 {
            let mut byte_hash_scores = vec![0.0f32; self.domains.len()];
            for (i, &byte) in prompt.as_bytes().iter().enumerate() {
                let slot = ((byte as usize) ^ (i * 31)) % self.domains.len();
                byte_hash_scores[slot] += 1.0;
            }
            let max_s = byte_hash_scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let exps: Vec<f32> = byte_hash_scores
                .iter()
                .map(|&s| ((s - max_s) / (self.temperature * 12.0)).exp())
                .collect();
            let sum_exp: f32 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum_exp.max(1e-7)).collect()
        } else {
            let max_s = raw_scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let exps: Vec<f32> = raw_scores
                .iter()
                .map(|&s| ((s - max_s) / self.temperature).exp())
                .collect();
            let sum_exp: f32 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum_exp.max(1e-7)).collect()
        };

        // 2. Exact Einstein hyperbolic midpoint in the Poincaré model
        let anchors: Vec<PoincarePoint> = self.domains.iter().map(|d| d.anchor_point).collect();
        let mu_conv = PoincarePoint::einstein_midpoint(&anchors, &probs);

        let mut scored_domains: Vec<(String, f32)> = self
            .domains
            .iter()
            .zip(probs.iter())
            .map(|(d, &p)| (d.name.to_string(), p))
            .collect();

        scored_domains.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        (mu_conv, scored_domains)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_poincare_distance_and_mobius() {
        let origin = PoincarePoint::origin();
        let pt1 = PoincarePoint::new([0.3, 0.0, 0.0, 0.0]);
        let pt2 = PoincarePoint::new([0.0, 0.4, 0.0, 0.0]);

        // d(0, x) = 2 * artanh(||x||) = ln((1+x)/(1-x))
        let d01 = origin.distance(&pt1);
        let expected_d01 = ((1.0 + 0.3) / (1.0 - 0.3f32)).ln();
        assert!((d01 - expected_d01).abs() < 1e-4, "d01: {} vs {}", d01, expected_d01);

        // Möbius addition with origin is identity: 0 \oplus x = x
        let sum_origin = origin.mobius_add(&pt1);
        assert!((sum_origin.coords[0] - 0.3).abs() < 1e-5);

        // Hyperbolic triangle
        let d12 = pt1.distance(&pt2);
        assert!(d12 > 0.0);
    }

    #[test]
    fn test_einstein_midpoint() {
        let pt1 = PoincarePoint::new([0.5, 0.0, 0.0, 0.0]);
        let pt2 = PoincarePoint::new([-0.5, 0.0, 0.0, 0.0]);

        // Symmetric barycenter with equal weights must converge to origin
        let mid = PoincarePoint::einstein_midpoint(&[pt1, pt2], &[0.5, 0.5]);
        assert!(mid.norm() < 1e-4, "Midpoint norm: {}", mid.norm());
    }

    #[test]
    fn test_rsgd_convergence() {
        let target = PoincarePoint::new([0.6, 0.0, 0.0, 0.0]);
        let mut mover = PoincarePoint::new([0.0, 0.0, 0.0, 0.0]);

        let initial_dist = mover.distance(&target);

        // Move towards target using RSGD
        for _ in 0..50 {
            let mut grad = [0.0f32; POINCARE_DIM];
            for d in 0..POINCARE_DIM {
                grad[d] = 2.0 * (mover.coords[d] - target.coords[d]);
            }
            mover.rsgd_step(&grad, 0.1);
        }

        let final_dist = mover.distance(&target);
        assert!(final_dist < initial_dist, "RSGD did not reduce distance: {} vs {}", final_dist, initial_dist);
    }

    #[test]
    fn test_semif_prompt_classification() {
        let classifier = SemIfClassifier::new();
        let prompt_systems = "Implement an optimized AVX2 SIMD kernel in Rust for memory mapping with Vulkan";
        let (mu_conv, domains) = classifier.classify_prompt_to_poincare(prompt_systems);

        assert!(domains[0].1 > 0.40, "Systems branch should have highest prob: {:?}", domains);
        assert!(mu_conv.norm() > 0.1, "mu_conv should be displaced towards systems branch: norm={}", mu_conv.norm());
    }

    #[test]
    fn test_semif_general_prompt() {
        let classifier = SemIfClassifier::new();
        let prompt_general = "hello tell me a generic greeting";
        let (mu_conv, _) = classifier.classify_prompt_to_poincare(prompt_general);

        assert!(mu_conv.norm() < 0.25, "Generic prompt should stay near center: norm={}", mu_conv.norm());
    }
}
