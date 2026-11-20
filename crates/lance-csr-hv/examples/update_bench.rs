//! Incremental-update cost of `HvIndex` (release build, one thread, random synthetic records).
//!
//!   cargo run --release -p lance-csr-hv --example update_bench -- 50000 4096
//!
//! Measures, per operation: adding one fact to a stored record (`add_fact`), retracting it, replacing a whole
//! record (`update`), re-encoding a 30-fact record from scratch, and tombstoning (`remove`); then the search latency
//! before and after 100,000 edits, and a full index rebuild for comparison.

use lance_csr_hv::{Bundle, Encoder, HvIndex};
use std::hint::black_box;
use std::time::Instant;

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn main() {
    let mut a = std::env::args().skip(1);
    let n: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let dim: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(4096);
    let enc = Encoder::new(1, dim);
    let facts_per_record = 30usize;
    let vocab = 5000u64;
    let mut st = 7u64;

    // fact cache: (role, value) -> bundle
    let roles = 30usize;
    let mut cache: Vec<Vec<Option<Bundle>>> = vec![vec![None; vocab as usize]; roles];
    let mut fact = |r: usize, v: u64| -> Bundle {
        let s = &mut cache[r][v as usize];
        if s.is_none() {
            *s = Some(enc.fact(&format!("r{r}"), &format!("v{v}")));
        }
        s.as_ref().unwrap().clone()
    };

    let t = Instant::now();
    let mut recs: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut idx = HvIndex::new(dim);
    for _ in 0..n {
        let rec: Vec<u64> = (0..facts_per_record)
            .map(|_| next(&mut st) % vocab)
            .collect();
        let mut b = Bundle::zeros(dim);
        for (r, &v) in rec.iter().enumerate() {
            b.add(&fact(r, v));
        }
        idx.add(b);
        recs.push(rec);
    }
    let build_s = t.elapsed().as_secs_f64();
    println!("n = {n}, dim = {dim}, {facts_per_record} facts per record; full index build {build_s:.2}s ({:.1} us per record)", build_s / n as f64 * 1e6);

    let queries: Vec<Bundle> = (0..50)
        .map(|q| {
            let t = (q * 7919 + 13) % n;
            let mut b = Bundle::zeros(dim);
            for (r, &v) in recs[t].iter().enumerate().take(4) {
                b.add(&fact(r, v));
            }
            b
        })
        .collect();
    let search_ms = |idx: &HvIndex| {
        let t = Instant::now();
        for q in &queries {
            black_box(idx.search(q, 50, 1));
        }
        t.elapsed().as_secs_f64() * 1e3 / queries.len() as f64
    };
    let before = search_ms(&idx);

    let ops = 100_000usize;
    let extra = fact(0, 4999);
    let ids: Vec<usize> = (0..ops).map(|_| (next(&mut st) as usize) % n).collect();

    let t = Instant::now();
    for &i in &ids {
        idx.add_fact(i, &extra, 1);
    }
    let add_us = t.elapsed().as_secs_f64() / ops as f64 * 1e6;
    let t = Instant::now();
    for &i in ids.iter().rev() {
        idx.add_fact(i, &extra, -1);
    }
    let del_us = t.elapsed().as_secs_f64() / ops as f64 * 1e6;

    let fresh: Vec<Bundle> = (0..1000)
        .map(|_| {
            let mut b = Bundle::zeros(dim);
            for r in 0..facts_per_record {
                b.add(&fact(r, next(&mut st) % vocab));
            }
            b
        })
        .collect();
    let t = Instant::now();
    for (k, b) in fresh.iter().enumerate() {
        idx.update(ids[k], b.clone());
    }
    let upd_us = t.elapsed().as_secs_f64() / fresh.len() as f64 * 1e6;

    let t = Instant::now();
    for k in 0..1000 {
        let mut b = Bundle::zeros(dim);
        for (r, &v) in recs[k % n].iter().enumerate().take(facts_per_record) {
            b.add(&fact(r, v));
        }
        black_box(b);
    }
    let reencode_us = t.elapsed().as_secs_f64() / 1000.0 * 1e6;

    let t = Instant::now();
    for &i in ids.iter().take(10_000) {
        idx.remove(i);
    }
    let rm_us = t.elapsed().as_secs_f64() / 10_000.0 * 1e6;
    let after = search_ms(&idx);

    println!("per operation (microseconds):");
    println!("  add_fact (weight +1)            {add_us:>8.2}");
    println!("  add_fact (weight -1, retract)   {del_us:>8.2}");
    println!("  update (replace whole record)   {upd_us:>8.2}");
    println!("  re-encode a {facts_per_record}-fact record        {reencode_us:>8.2}   (cached fact vectors)");
    println!("  remove (tombstone)              {rm_us:>8.3}");
    println!("search ms/query (two-stage, K=50): before edits {before:.2}, after {ops} edits + 1000 updates + 10000 removals {after:.2}");
    println!(
        "one add_fact is {:.0}x cheaper than rebuilding the whole index ({:.2}s)",
        build_s * 1e6 / add_us,
        build_s
    );
}
