//! End-to-end numeric pipeline in Rust: heavy-tailed features -> per-feature scaling -> joint-kernel FPE encoding -> centred
//! ComplexIndex -> retrieval of noisy copies.
//!
//!   cargo run --release -p lance-csr-hv --example fpe_pipeline
//!
//! Synthetic data: 20,000 records of 6 log-normal features with different scales (heavy right tails, like amounts and counts).
//! A query is a stored record with multiplicative noise on every feature. We compare two scalings at the same kernel width:
//!   zscore    (x - mean) / std, clipped to +-4
//!   quantile  `QuantileScaler` (rank to standard normal), fitted on the first half of the records only
//! and report recall@1 of the source record (exact scan and two-stage K=50), for a few noise levels. Synthetic and independent
//! features: this shows the pipeline works and what the scaler does on skewed inputs, not accuracy on real data.

use lance_csr_hv::{fit_center, CVec, ComplexIndex, Fpe, QuantileScaler};

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform(s: &mut u64) -> f64 {
    ((next(s) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(s: &mut u64) -> f64 {
    (-2.0 * uniform(s).ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform(s)).cos()
}

const F: usize = 6;
const ROLES: [&str; F] = ["f0", "f1", "f2", "f3", "f4", "f5"];

fn encode(fpe: &Fpe, feats: [f32; F]) -> CVec {
    fpe.joint(ROLES.iter().copied().zip(feats))
}

fn main() {
    let n = 20_000usize;
    let dim = 512usize;
    let mut st = 5u64;
    // heavy-tailed positive features with per-feature scale and spread
    let raw: Vec<[f64; F]> = (0..n)
        .map(|_| {
            let mut r = [0.0; F];
            for (j, x) in r.iter_mut().enumerate() {
                *x = (3.0 + j as f64 + 1.2 * gauss(&mut st)).exp();
            }
            r
        })
        .collect();

    // z-score statistics and quantile scalers, fitted on the first half only
    let half = n / 2;
    let mut mean = [0.0f64; F];
    let mut sd = [0.0f64; F];
    for j in 0..F {
        mean[j] = raw[..half].iter().map(|r| r[j]).sum::<f64>() / half as f64;
        sd[j] = (raw[..half]
            .iter()
            .map(|r| (r[j] - mean[j]).powi(2))
            .sum::<f64>()
            / half as f64)
            .sqrt();
    }
    let scalers: Vec<QuantileScaler> = (0..F)
        .map(|j| {
            let col: Vec<f32> = raw[..half].iter().map(|r| r[j] as f32).collect();
            QuantileScaler::fit(&col, 1000, 4.0)
        })
        .collect();

    let zs = |r: &[f64; F]| -> [f32; F] {
        let mut o = [0f32; F];
        for j in 0..F {
            o[j] = (((r[j] - mean[j]) / sd[j]) as f32).clamp(-4.0, 4.0);
        }
        o
    };
    let qs = |r: &[f64; F]| -> [f32; F] {
        let mut o = [0f32; F];
        for j in 0..F {
            o[j] = scalers[j].transform(r[j] as f32);
        }
        o
    };

    println!("n = {n}, {F} log-normal features, complex dim = {dim}, sigma = 0.5; scalers fitted on the first {half} records");
    for (label, scale) in [
        ("zscore", &zs as &dyn Fn(&[f64; F]) -> [f32; F]),
        ("quantile", &qs),
    ] {
        let fpe = Fpe::new(dim, 1, 0.5);
        let recs: Vec<CVec> = raw.iter().map(|r| encode(&fpe, scale(r))).collect();
        let mut idx = ComplexIndex::new_centered(dim, fit_center(&recs[..half]));
        for r in &recs {
            idx.add(r.clone());
        }
        for noise in [0.02f64, 0.05, 0.1] {
            let queries = 200usize;
            let (mut exact_hit, mut two_hit) = (0, 0);
            for q in 0..queries {
                let target = (q * 7919 + 13) % n;
                let mut noisy = raw[target];
                for x in noisy.iter_mut() {
                    *x *= (noise * gauss(&mut st)).exp(); // multiplicative noise
                }
                let query = encode(&fpe, scale(&noisy));
                if idx.search(&query, n, 1)[0].id == target {
                    exact_hit += 1;
                }
                if idx.search(&query, 50, 1)[0].id == target {
                    two_hit += 1;
                }
            }
            println!(
                "  {label:<9} noise {noise:<5} recall@1: exact scan {:.2}, two-stage K=50 {:.2}",
                exact_hit as f64 / queries as f64,
                two_hit as f64 / queries as f64
            );
        }
    }
}
