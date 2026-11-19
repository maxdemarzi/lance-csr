//! Brute-force nearest-neighbour search throughput: integer bundles (cosine) vs packed binary
//! (XOR/popcount). Run in release mode:
//!
//!   cargo run --release -p lance-csr-hv --example search_bench -- 100000 4096
//!
//! Single-threaded, one query at a time, std only. This measures raw scan cost on random data;
//! it says nothing about accuracy and is not a substitute for an indexed (ANN) search.

use lance_csr_hv::{Binary, Bipolar, Bundle};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let dim: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(4096);
    let queries = 20;

    println!("n = {n}, dim = {dim}, {queries} queries, single thread");

    let t = Instant::now();
    let bipolar: Vec<Bipolar> = (0..n)
        .map(|i| Bipolar::symbol(1, "rec", &i.to_string(), dim))
        .collect();
    println!("generate {n} vectors: {:.2}s", t.elapsed().as_secs_f64());

    let bundles: Vec<Bundle> = bipolar.iter().map(|b| b.to_bundle()).collect();
    let bins: Vec<Binary> = bipolar.iter().map(Binary::from_bipolar).collect();
    let bundle_mb = (n * dim * 4) as f64 / 1e6;
    let binary_mb = (n * dim / 8) as f64 / 1e6;
    println!(
        "memory: bundles (i32) {bundle_mb:.0} MB, binary {binary_mb:.0} MB ({:.0}x smaller)",
        bundle_mb / binary_mb
    );

    let qidx: Vec<usize> = (0..queries).map(|i| (i * 7919) % n).collect();

    let t = Instant::now();
    let mut hits = 0;
    for &q in &qidx {
        let mut best = (f64::MIN, 0usize);
        for (i, b) in bundles.iter().enumerate() {
            let s = bundles[q].dot(b) as f64;
            if s > best.0 {
                best = (s, i);
            }
        }
        hits += usize::from(best.1 == q);
        black_box(best);
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "bundle dot scan:   {:.1} ms/query, {:.0} M comparisons/s (self-hit {hits}/{queries})",
        dt / queries as f64 * 1e3,
        (n * queries) as f64 / dt / 1e6
    );

    let t = Instant::now();
    let mut hits = 0;
    for &q in &qidx {
        let mut best = (u32::MAX, 0usize);
        for (i, b) in bins.iter().enumerate() {
            let h = bins[q].hamming(b);
            if h < best.0 {
                best = (h, i);
            }
        }
        hits += usize::from(best.1 == q);
        black_box(best);
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "binary hamming:    {:.1} ms/query, {:.0} M comparisons/s (self-hit {hits}/{queries})",
        dt / queries as f64 * 1e3,
        (n * queries) as f64 / dt / 1e6
    );
}
