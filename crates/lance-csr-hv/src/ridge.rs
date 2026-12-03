//! Sum-only ("sufficient statistic") ridge regression on fixed features.
//!
//! The model is class-weighted ridge regression `w = (A + lambda I)^-1 b` with `A = sum_i w_i phi_i phi_i^T` and
//! `b = sum_i w_i phi_i y_i`, where `phi` is any fixed feature map (for example the real and imaginary parts of an
//! [`Fpe`](crate::Fpe) record divided by `sqrt(dim)`) and `y` is +1 or -1. Because the data enter only through the sums
//! `A` and `b`, the model is:
//!
//! * **federated**: clients send their `(A, b)` and the server adds them ([`RidgeStats::merge`]); the result equals the model
//!   fitted on the pooled data (verified to about 1e-11 on the Elliptic++ experiments of `HYPERVECTOR_PLAN.md`);
//! * **unlearnable**: removing a record subtracts its term ([`RidgeStats::remove`]), which equals retraining without it;
//! * **streaming**: new labelled records are added with [`RidgeStats::add`]; [`RidgeStats::decay`] down-weights older data.
//!
//! This is the one-shot federated ridge / exact-unlearning mechanism already described in the literature (arXiv 2601.08216,
//! 2603.12977); nothing here is new beyond packaging it next to the hypervector indexes. Statistics are held in `f64`
//! because the normal equations are ill-conditioned for the smooth feature maps that worked best (float32 accumulation gave
//! visibly different weights on the experiments). Privacy is NOT provided: adding Gaussian noise to `(A, b)` destroyed accuracy
//! in the experiments.
//!
//! Memory is `dim^2` doubles for `A` (a 2,049-dimensional model takes about 34 MB) and a solve is `O(dim^3)`.

use std::fmt;

/// Error from [`RidgeStats::solve`].
#[derive(Debug, Clone, PartialEq)]
pub enum RidgeError {
    /// The regularised matrix was not positive definite (no data, or `lambda` too small for the numerical precision).
    NotPositiveDefinite,
}

impl fmt::Display for RidgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RidgeError::NotPositiveDefinite => {
                write!(f, "regularised normal matrix is not positive definite")
            }
        }
    }
}

impl std::error::Error for RidgeError {}

/// Additive statistics `(A, b)` of a weighted ridge regression.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeStats {
    dim: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    count: f64,
}

impl RidgeStats {
    /// Empty statistics for `dim` features.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            a: vec![0.0; dim * dim],
            b: vec![0.0; dim],
            count: 0.0,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Total weight added so far (adds minus removes, after decay).
    pub fn weight(&self) -> f64 {
        self.count
    }

    fn update(&mut self, phi: &[f32], y: f32, weight: f32, sign: f64) {
        assert_eq!(
            phi.len(),
            self.dim,
            "feature length must equal the model dimension"
        );
        assert!(
            y.is_finite() && weight.is_finite() && phi.iter().all(|x| x.is_finite()),
            "features, target and weight must be finite (a NaN would poison the statistics for good)"
        );
        let w = f64::from(weight) * sign;
        for i in 0..self.dim {
            let pi = f64::from(phi[i]) * w;
            let row = &mut self.a[i * self.dim..(i + 1) * self.dim];
            for (cell, &pj) in row.iter_mut().zip(phi.iter()) {
                *cell += pi * f64::from(pj);
            }
            self.b[i] += pi * f64::from(y);
        }
        self.count += w;
    }

    /// Add one labelled record with feature vector `phi`, target `y` (+1 or -1 for classification) and weight `weight`.
    pub fn add(&mut self, phi: &[f32], y: f32, weight: f32) {
        self.update(phi, y, weight, 1.0);
    }

    /// Remove a record previously added with the same `(phi, y, weight)`: exact unlearning.
    pub fn remove(&mut self, phi: &[f32], y: f32, weight: f32) {
        self.update(phi, y, weight, -1.0);
    }

    /// Add another party's statistics (federated aggregation).
    pub fn merge(&mut self, other: &RidgeStats) {
        assert_eq!(self.dim, other.dim, "dimension mismatch");
        for (x, y) in self.a.iter_mut().zip(&other.a) {
            *x += *y;
        }
        for (x, y) in self.b.iter_mut().zip(&other.b) {
            *x += *y;
        }
        self.count += other.count;
    }

    /// Subtract another party's statistics (remove a whole client or batch).
    pub fn subtract(&mut self, other: &RidgeStats) {
        assert_eq!(self.dim, other.dim, "dimension mismatch");
        for (x, y) in self.a.iter_mut().zip(&other.a) {
            *x -= *y;
        }
        for (x, y) in self.b.iter_mut().zip(&other.b) {
            *x -= *y;
        }
        self.count -= other.count;
    }

    /// Multiply all statistics by `gamma` (0 < gamma <= 1): exponential forgetting of older data.
    pub fn decay(&mut self, gamma: f64) {
        assert!(
            gamma > 0.0 && gamma <= 1.0,
            "gamma must be in (0, 1], got {gamma}"
        );
        self.a.iter_mut().for_each(|x| *x *= gamma);
        self.b.iter_mut().for_each(|x| *x *= gamma);
        self.count *= gamma;
    }

    /// Solve `(A + lambda I) w = b` with `lambda = lambda_rel * trace(A) / dim`, by Cholesky decomposition.
    pub fn solve(&self, lambda_rel: f64) -> Result<Vec<f64>, RidgeError> {
        let d = self.dim;
        let trace: f64 = (0..d).map(|i| self.a[i * d + i]).sum();
        let lam = lambda_rel * trace / d as f64;
        let mut l = self.a.clone();
        for i in 0..d {
            l[i * d + i] += lam;
        }
        // in-place Cholesky (lower triangle)
        for j in 0..d {
            let mut s = l[j * d + j];
            for k in 0..j {
                s -= l[j * d + k] * l[j * d + k];
            }
            if s <= 0.0 || !s.is_finite() {
                return Err(RidgeError::NotPositiveDefinite);
            }
            let diag = s.sqrt();
            l[j * d + j] = diag;
            for i in (j + 1)..d {
                let mut t = l[i * d + j];
                for k in 0..j {
                    t -= l[i * d + k] * l[j * d + k];
                }
                l[i * d + j] = t / diag;
            }
        }
        // forward then backward substitution
        let mut z = self.b.clone();
        for i in 0..d {
            for k in 0..i {
                z[i] -= l[i * d + k] * z[k];
            }
            z[i] /= l[i * d + i];
        }
        for i in (0..d).rev() {
            for k in (i + 1)..d {
                z[i] -= l[k * d + i] * z[k];
            }
            z[i] /= l[i * d + i];
        }
        Ok(z)
    }
}

/// Score a feature vector with solved weights.
pub fn predict(weights: &[f64], phi: &[f32]) -> f64 {
    assert_eq!(weights.len(), phi.len());
    weights
        .iter()
        .zip(phi)
        .map(|(w, &p)| w * f64::from(p))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "must be finite")]
    fn a_nan_feature_is_rejected_before_it_poisons_the_statistics() {
        RidgeStats::new(2).add(&[1.0, f32::NAN], 1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "gamma must be in (0, 1]")]
    fn decay_rejects_a_gamma_outside_the_documented_range() {
        RidgeStats::new(2).decay(1.5);
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn data(n: usize, dim: usize, seed: u64) -> Vec<(Vec<f32>, f32, f32)> {
        let mut s = seed;
        let truth: Vec<f32> = (0..dim).map(|_| lcg(&mut s)).collect();
        (0..n)
            .map(|_| {
                let phi: Vec<f32> = (0..dim).map(|_| lcg(&mut s)).collect();
                let y: f32 =
                    phi.iter().zip(&truth).map(|(a, b)| a * b).sum::<f32>() + 0.01 * lcg(&mut s);
                (phi, y, 0.5 + lcg(&mut s).abs())
            })
            .collect()
    }

    fn fit(rows: &[(Vec<f32>, f32, f32)], dim: usize) -> RidgeStats {
        let mut st = RidgeStats::new(dim);
        for (p, y, w) in rows {
            st.add(p, *y, *w);
        }
        st
    }

    #[test]
    fn merged_clients_equal_pooled_fit() {
        let dim = 12;
        let rows = data(300, dim, 1);
        let pooled = fit(&rows, dim);
        let mut merged = RidgeStats::new(dim);
        for chunk in rows.chunks(70) {
            merged.merge(&fit(chunk, dim));
        }
        let (wp, wm) = (pooled.solve(1e-6).unwrap(), merged.solve(1e-6).unwrap());
        let max_diff = wp
            .iter()
            .zip(&wm)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-9,
            "federated weights differ from pooled by {max_diff}"
        );
        assert!((pooled.weight() - merged.weight()).abs() < 1e-9);
    }

    #[test]
    fn removing_records_equals_retraining_without_them() {
        let dim = 12;
        let rows = data(300, dim, 2);
        let mut st = fit(&rows, dim);
        for (p, y, w) in &rows[100..140] {
            st.remove(p, *y, *w);
        }
        let kept: Vec<_> = rows[..100]
            .iter()
            .chain(rows[140..].iter())
            .cloned()
            .collect();
        let (wu, wr) = (
            st.solve(1e-6).unwrap(),
            fit(&kept, dim).solve(1e-6).unwrap(),
        );
        let max_diff = wu
            .iter()
            .zip(&wr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-8,
            "unlearned weights differ from retrained by {max_diff}"
        );
    }

    #[test]
    fn subtract_removes_a_whole_client() {
        let dim = 8;
        let rows = data(200, dim, 3);
        let mut all = fit(&rows, dim);
        all.subtract(&fit(&rows[50..120], dim));
        let kept: Vec<_> = rows[..50]
            .iter()
            .chain(rows[120..].iter())
            .cloned()
            .collect();
        let (a, b) = (
            all.solve(1e-6).unwrap(),
            fit(&kept, dim).solve(1e-6).unwrap(),
        );
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-8));
    }

    #[test]
    fn recovers_a_linear_target_and_predicts() {
        let dim = 10;
        let rows = data(600, dim, 4);
        let w = fit(&rows, dim).solve(1e-9).unwrap();
        let err: f64 = rows
            .iter()
            .map(|(p, y, _)| (predict(&w, p) - f64::from(*y)).abs())
            .sum::<f64>()
            / rows.len() as f64;
        assert!(err < 0.05, "mean abs error {err}");
    }

    #[test]
    fn decay_scales_old_statistics_and_empty_model_errors() {
        let dim = 6;
        let rows = data(100, dim, 5);
        let mut st = fit(&rows[..60], dim);
        st.decay(0.5);
        st.merge(&fit(&rows[60..], dim));
        let mut manual = RidgeStats::new(dim);
        for (p, y, w) in &rows[..60] {
            manual.add(p, *y, *w * 0.5);
        }
        manual.merge(&fit(&rows[60..], dim));
        let (a, b) = (st.solve(1e-6).unwrap(), manual.solve(1e-6).unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6));
        assert_eq!(
            RidgeStats::new(4).solve(0.0),
            Err(RidgeError::NotPositiveDefinite)
        );
    }
}
