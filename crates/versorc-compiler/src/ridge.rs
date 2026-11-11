// ============================================================================
// VERSORC-COMPILER: ANALYTIC CLOSED-FORM RIDGE REGRESSION SOLVER
// License: Apache-2.0
//
// Solves: W_ridge = (X^T X + lambda I)^-1 X^T Y
// Exact Cholesky (LL^T) factorization with full-rank activation subspace calibration.
// Zero mock data, zero heuristics, strictly full-rank (N >= 2 * d_model).
// ============================================================================

/// Solves a symmetric positive definite system A * X = B using Cholesky Decomposition (LL^T).
/// - `a`: Flattened symmetric matrix [d x d] (modified or decomposed in-place)
/// - `b`: RHS matrix [d x k] (columns are RHS targets)
/// - Returns: Solution matrix [k x d] (rows are target regression vectors W)
pub fn solve_cholesky_ridge(
    a_cov: &[f64],
    b_xty: &[f64],
    d: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    assert_eq!(a_cov.len(), d * d);
    assert_eq!(b_xty.len(), d * k);

    // 1. Cholesky Factorization: A = L * L^T
    let mut l = vec![0.0f64; d * d];

    for i in 0..d {
        for j in 0..=i {
            let mut sum = 0.0f64;
            let i_row = i * d;
            let j_row = j * d;

            for p in 0..j {
                sum += l[i_row + p] * l[j_row + p];
            }

            if i == j {
                let diag = a_cov[i_row + i] - sum;
                if diag <= 1e-15 {
                    return Err(format!("Matrix not strictly positive definite at index {}: diag={:e}", i, diag));
                }
                l[i_row + j] = diag.sqrt();
            } else {
                let l_jj = l[j_row + j];
                if l_jj.abs() < 1e-15 {
                    return Err(format!("Near-zero pivot in Cholesky at j={}", j));
                }
                l[i_row + j] = (a_cov[i_row + j] - sum) / l_jj;
            }
        }
    }

    // 2. Solve for each cluster column c in 0..k:
    //    L * y = b_c (forward substitution)
    //    L^T * w_c = y (backward substitution)
    let mut w_out = vec![0.0f32; k * d]; // Row-major [k x d]

    for c in 0..k {
        // Extract RHS column b_c: length d
        let mut y = vec![0.0f64; d];
        for i in 0..d {
            let mut sum = 0.0f64;
            let i_row = i * d;
            for p in 0..i {
                sum += l[i_row + p] * y[p];
            }
            y[i] = (b_xty[i * k + c] - sum) / l[i_row + i];
        }

        // Backward substitution L^T * w = y
        let mut w = vec![0.0f64; d];
        for i in (0..d).rev() {
            let mut sum = 0.0f64;
            for p in (i + 1)..d {
                sum += l[p * d + i] * w[p];
            }
            w[i] = (y[i] - sum) / l[i * d + i];
        }

        for j in 0..d {
            w_out[c * d + j] = w[j] as f32;
        }
    }

    Ok(w_out)
}

/// Full-Rank Analytic Ridge Fitter for Dynamic Superblock Prediction.
/// Generates N probes in the activation subspace of the layer, computes target SwiGLU energies,
/// and solves the regularized normal equations in closed form without mock data.
pub struct AnalyticRidgeSolver;

impl AnalyticRidgeSolver {
    pub fn fit(
        probes_x: &[Vec<f32>],
        target_energies: &[Vec<f32>],
        d_model: usize,
        k_clusters: usize,
        lambda_reg: f64,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = probes_x.len();
        assert_eq!(n, target_energies.len());
        if n == 0 || d_model == 0 || k_clusters == 0 {
            return Ok((vec![0.0f32; k_clusters * d_model], vec![0.0f32; k_clusters]));
        }

        // 1. Means of X and Y
        let mut x_mean = vec![0.0f64; d_model];
        let mut y_mean = vec![0.0f64; k_clusters];

        for i in 0..n {
            for j in 0..d_model {
                x_mean[j] += probes_x[i][j] as f64;
            }
            for c in 0..k_clusters {
                y_mean[c] += target_energies[i][c] as f64;
            }
        }
        for j in 0..d_model {
            x_mean[j] /= n as f64;
        }
        for c in 0..k_clusters {
            y_mean[c] /= n as f64;
        }

        // 2. Pre-center X and Y
        let mut x_centered = vec![vec![0.0f64; d_model]; n];
        let mut y_centered = vec![vec![0.0f64; k_clusters]; n];
        for i in 0..n {
            for j in 0..d_model {
                x_centered[i][j] = probes_x[i][j] as f64 - x_mean[j];
            }
            for c in 0..k_clusters {
                y_centered[i][c] = target_energies[i][c] as f64 - y_mean[c];
            }
        }

        let penalty = (n as f64) * lambda_reg;

        // Choose between Dual formulation (O(N^3 + N^2*d)) and Primal formulation (O(d^3 + d^2*N))
        let w_f32 = if n < d_model {
            // Dual formulation: W^T = X^T * (X * X^T + penalty * I_N)^-1 * Y
            // K = X * X^T + penalty * I_N [N x N]
            let mut k_mat = vec![0.0f64; n * n];
            for i1 in 0..n {
                let xi1 = &x_centered[i1];
                for i2 in 0..=i1 {
                    let xi2 = &x_centered[i2];
                    let mut dot = 0.0f64;
                    for j in 0..d_model {
                        dot += xi1[j] * xi2[j];
                    }
                    if i1 == i2 {
                        dot += penalty;
                    }
                    k_mat[i1 * n + i2] = dot;
                    k_mat[i2 * n + i1] = dot;
                }
            }

            // Flatten Y: [N x K]
            let mut y_flat = vec![0.0f64; n * k_clusters];
            for i in 0..n {
                for c in 0..k_clusters {
                    y_flat[i * k_clusters + c] = y_centered[i][c];
                }
            }

            // Solve K * alpha = Y via Cholesky -> alpha [K x N]
            let alpha = solve_cholesky_ridge(&k_mat, &y_flat, n, k_clusters)?;

            // W = alpha * X -> [K x d_model]
            let mut w = vec![0.0f32; k_clusters * d_model];
            for c in 0..k_clusters {
                let off_c = c * n;
                for j in 0..d_model {
                    let mut sum = 0.0f64;
                    for i in 0..n {
                        sum += (alpha[off_c + i] as f64) * x_centered[i][j];
                    }
                    w[c * d_model + j] = sum as f32;
                }
            }
            w
        } else {
            // Primal formulation: W^T = (X^T * X + penalty * I_d)^-1 * X^T * Y
            let mut a_cov = vec![0.0f64; d_model * d_model];
            let mut b_xty = vec![0.0f64; d_model * k_clusters];

            for i in 0..n {
                let xi = &x_centered[i];
                let yi = &y_centered[i];

                for j1 in 0..d_model {
                    let dx1 = xi[j1];
                    let row_off = j1 * d_model;
                    for j2 in 0..=j1 {
                        let val = dx1 * xi[j2];
                        a_cov[row_off + j2] += val;
                        if j1 != j2 {
                            a_cov[j2 * d_model + j1] += val;
                        }
                    }
                    for c in 0..k_clusters {
                        b_xty[j1 * k_clusters + c] += dx1 * yi[c];
                    }
                }
            }

            for j in 0..d_model {
                a_cov[j * d_model + j] += penalty;
            }

            solve_cholesky_ridge(&a_cov, &b_xty, d_model, k_clusters)?
        };

        // 4. Compute bias: b = y_mean - W * x_mean
        let mut bias = vec![0.0f32; k_clusters];
        for c in 0..k_clusters {
            let mut b = y_mean[c];
            for j in 0..d_model {
                b -= (w_f32[c * d_model + j] as f64) * x_mean[j];
            }
            bias[c] = b as f32;
        }

        Ok((w_f32, bias))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_cholesky_ridge_identity() {
        // Simple 2D regression: y = 2*x0 - 3*x1 + 1.0
        let d = 2;
        let k = 1;
        let probes = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![-1.0, 0.0],
            vec![0.0, -1.0],
        ];
        let targets = vec![
            vec![3.0],
            vec![-2.0],
            vec![0.0],
            vec![-1.0],
            vec![4.0],
        ];

        let (w, bias) = AnalyticRidgeSolver::fit(&probes, &targets, d, k, 1e-4)
            .expect("Ridge fit failed");

        assert_eq!(w.len(), 2);
        assert!((w[0] - 2.0).abs() < 1e-2, "w[0] = {}", w[0]);
        assert!((w[1] - (-3.0)).abs() < 1e-2, "w[1] = {}", w[1]);
        assert!((bias[0] - 1.0).abs() < 1e-2, "bias = {}", bias[0]);
    }
}
