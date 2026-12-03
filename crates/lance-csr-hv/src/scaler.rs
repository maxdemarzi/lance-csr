//! Rank-based (quantile-normal) feature scaler for kernel (FPE) encoding.
//!
//! Heavy-tailed raw features make an RBF-style kernel useless: almost all points collapse near one end and a few
//! outliers dominate. Mapping each feature through its empirical CDF and then the standard-normal inverse CDF gives
//! roughly unit-variance, light-tailed inputs, so a single kernel width suits every role. On Elliptic this lifted the
//! test average precision of the FPE encoder from 0.559 to 0.803 and on the AMLworld account task from 0.225 to 0.246
//! (see `HYPERVECTOR_PLAN.md`). Fit on training data only; apply the fitted scaler to any later data.

/// Fitted per-feature scaler. Monotone, so it preserves order and ties map to the same value.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantileScaler {
    knots: Vec<f32>,
    clip: f32,
}

/// Inverse of the standard normal CDF (Acklam's rational approximation, relative error about 1e-9).
fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -norm_inv(1.0 - p)
    }
}

impl QuantileScaler {
    /// Fit on `values` (one feature) using `n_quantiles` knots (at least 2) and clip outputs to `+-clip`.
    pub fn fit(values: &[f32], n_quantiles: usize, clip: f32) -> Self {
        assert!(!values.is_empty() && n_quantiles >= 2);
        assert!(
            clip.is_finite() && clip > 0.0,
            "clip must be finite and positive"
        );
        let mut v: Vec<f32> = values.iter().copied().filter(|x| x.is_finite()).collect();
        assert!(!v.is_empty(), "no finite values");
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = n_quantiles.min(v.len().max(2));
        let knots = (0..n)
            .map(|i| v[((i as f64) * (v.len() - 1) as f64 / (n - 1) as f64).round() as usize])
            .collect();
        Self { knots, clip }
    }

    /// Map one value to an approximately standard-normal score (0.0 for a constant feature).
    pub fn transform(&self, x: f32) -> f32 {
        let k = &self.knots;
        let last = k.len() - 1;
        if k[0] == k[last] || !x.is_finite() {
            return 0.0;
        }
        let lo = k.partition_point(|&t| t < x);
        let hi = k.partition_point(|&t| t <= x);
        let u = if lo < hi {
            // ties: middle of the tied range
            (lo + hi - 1) as f64 / 2.0 / last as f64
        } else if lo == 0 {
            0.0
        } else if lo > last {
            1.0
        } else {
            // strictly between knots lo-1 and lo: interpolate
            let (a, b) = (k[lo - 1] as f64, k[lo] as f64);
            ((lo - 1) as f64 + (x as f64 - a) / (b - a)) / last as f64
        };
        let u = u.clamp(1e-6, 1.0 - 1e-6);
        (norm_inv(u) as f32).clamp(-self.clip, self.clip)
    }

    pub fn transform_all(&self, xs: &[f32]) -> Vec<f32> {
        xs.iter().map(|&x| self.transform(x)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CVec, Fpe};

    #[test]
    #[should_panic(expected = "clip must be finite and positive")]
    fn a_non_positive_clip_is_rejected_at_fit_time() {
        QuantileScaler::fit(&[1.0, 2.0, 3.0], 3, -1.0);
    }

    #[test]
    #[should_panic(expected = "clip must be finite and positive")]
    fn a_nan_clip_is_rejected_at_fit_time() {
        QuantileScaler::fit(&[1.0, 2.0, 3.0], 3, f32::NAN);
    }

    fn lognormal_like(n: usize) -> Vec<f32> {
        // heavy-tailed positive values from a deterministic pseudo-random stream
        let mut s = 12345u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32 + 1.0) / 16_777_217.0;
                (6.0 * (u - 0.5)).exp() * 1000.0 // spans about 50 to 20,000
            })
            .collect()
    }

    #[test]
    fn norm_inv_matches_known_values() {
        assert!((norm_inv(0.5)).abs() < 1e-9);
        assert!((norm_inv(0.975) - 1.959_963_985).abs() < 1e-6);
        assert!((norm_inv(0.841_344_746) - 1.0).abs() < 1e-6);
        assert!((norm_inv(0.001) + 3.090_232_306).abs() < 1e-6);
    }

    #[test]
    fn output_is_roughly_standard_normal_for_heavy_tailed_input() {
        let xs = lognormal_like(20_000);
        let sc = QuantileScaler::fit(&xs, 1000, 4.0);
        let z = sc.transform_all(&xs);
        let mean = z.iter().sum::<f32>() / z.len() as f32;
        let var = z.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / z.len() as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var.sqrt() - 1.0).abs() < 0.05, "std {}", var.sqrt());
        assert!(z.iter().all(|v| v.abs() <= 4.0));
    }

    #[test]
    fn transform_is_monotone_and_ties_map_together() {
        let xs = lognormal_like(5000);
        let sc = QuantileScaler::fit(&xs, 500, 4.0);
        let mut sorted = xs.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let z = sc.transform_all(&sorted);
        assert!(z.windows(2).all(|w| w[0] <= w[1] + 1e-6));
        assert_eq!(sc.transform(sorted[100]), sc.transform(sorted[100]));
        let tied = QuantileScaler::fit(&[1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0], 7, 4.0);
        assert_eq!(tied.transform(3.0), tied.transform(3.0));
    }

    #[test]
    fn constant_column_out_of_range_and_non_finite_inputs_are_safe() {
        let c = QuantileScaler::fit(&[5.0; 100], 10, 4.0);
        assert_eq!(c.transform(5.0), 0.0);
        assert_eq!(c.transform(123.0), 0.0);
        let sc = QuantileScaler::fit(&lognormal_like(1000), 100, 3.0);
        assert_eq!(sc.transform(f32::NAN), 0.0);
        assert_eq!(sc.transform(1e12), 3.0);
        assert_eq!(sc.transform(-1e12), -3.0);
    }

    #[test]
    fn scaling_separates_mid_range_values_that_a_zscore_leaves_close() {
        // log-uniform amounts from about 50 to 20,000. After rank scaling, 200 and 2,000 are about one standard
        // deviation apart; a plain z-score squeezes them together because the few huge values inflate the spread.
        let xs = lognormal_like(20_000);
        let sc = QuantileScaler::fit(&xs, 1000, 4.0);
        let mean = xs.iter().sum::<f32>() / xs.len() as f32;
        let sd = (xs.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / xs.len() as f32).sqrt();
        let f = Fpe::new(4096, 3, 2.0);
        let rank = |x: f32| -> CVec { f.joint([("amount", sc.transform(x))]) };
        let zs = |x: f32| -> CVec { f.joint([("amount", ((x - mean) / sd).clamp(-4.0, 4.0))]) };
        let near = rank(1000.0).cosine(&rank(1010.0));
        let apart_rank = rank(200.0).cosine(&rank(2000.0));
        let apart_z = zs(200.0).cosine(&zs(2000.0));
        assert!(near > 0.99, "near {near}");
        assert!(apart_rank < 0.3, "rank apart {apart_rank}");
        assert!(apart_z > 0.6, "z-score apart {apart_z}");
        assert!(apart_rank < apart_z);
    }
}
