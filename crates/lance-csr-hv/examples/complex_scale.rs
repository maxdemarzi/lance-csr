//! Scale test of `ComplexIndex` on synthetic joint-FPE records (random data, planted noisy queries).
//!
//!   cargo run --release -p lance-csr-hv --example complex_scale -- 100000 512 0.1
//!
//! Records are joint-kernel FPE encodings of 4 standardised features. A query is a stored record's features
//! plus Gaussian-like noise of the given scale. We report recall@1 of the source record for an exact scan and
//! for several candidate-set sizes K, plus latency per query. Synthetic and independent features only: this
//! measures index recall and speed, not accuracy on real data.

use lance_csr_hv::{ComplexIndex, Fpe};
use std::time::Instant;

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform(state: &mut u64) -> f32 {
    ((next(state) >> 40) as f32 / 8_388_608.0) - 1.0 // [-1, 1)
}

const ROLES: [&str; 4] = ["a", "b", "c", "d"];

fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let dim: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(512);
    let noise: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.1);
    let fpe = Fpe::new(dim, 1, 0.8);

    let mut st = 99u64;
    let feats: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            [
                uniform(&mut st) * 2.5,
                uniform(&mut st) * 2.5,
                uniform(&mut st) * 2.5,
                uniform(&mut st) * 2.5,
            ]
        })
        .collect();

    let t = Instant::now();
    let mut idx = ComplexIndex::new(dim);
    for f in &feats {
        idx.add(fpe.joint(ROLES.iter().copied().zip(f.iter().copied())));
    }
    println!(
        "n = {n}, complex dim = {dim}, noise = {noise}; built index in {:.1}s ({} MB of records)",
        t.elapsed().as_secs_f64(),
        n * dim * 8 / 1_000_000
    );

    let queries = 100usize;
    let qs: Vec<(usize, _)> = (0..queries)
        .map(|q| {
            let target = (q * 7919 + 13) % n;
            let f = feats[target];
            let noisy: Vec<f32> = f.iter().map(|x| x + noise * uniform(&mut st)).collect();
            (
                target,
                fpe.joint(ROLES.iter().copied().zip(noisy.iter().copied())),
            )
        })
        .collect();

    for k_cand in [n, 10, 50, 200, 1000] {
        let t = Instant::now();
        let mut hit = 0;
        for (target, q) in &qs {
            if idx.search(q, k_cand, 1).first().map(|h| h.id) == Some(*target) {
                hit += 1;
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / queries as f64;
        let label = if k_cand == n {
            "exact scan".to_string()
        } else {
            format!("K={k_cand}")
        };
        println!(
            "  {label:<11} recall@1 {:.2}   {ms:.1} ms/query",
            hit as f64 / queries as f64
        );
    }
}
