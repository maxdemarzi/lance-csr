//! Scale test of the two-stage index on synthetic records (random data, planted queries).
//!
//!   cargo run --release -p lance-csr-hv --example scale_test -- 200000 2048
//!
//! Each record has 8 role-bound facts drawn from per-role vocabularies. A query keeps `keep` of a target
//! record's facts and adds 2 random distractor facts. We report, per candidate-set size K, recall@1 of the
//! target after the exact re-rank and the latency per query, against an exact full scan.
//! Synthetic and independent facts only: this measures index recall and speed, not real-data accuracy.

use lance_csr_hv::{Bundle, Encoder, HvIndex};
use std::time::Instant;

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const ROLES: usize = 8;
const VOCAB: u64 = 5000;

fn facts_of(rec: &[u64]) -> Vec<(String, String)> {
    rec.iter()
        .enumerate()
        .map(|(r, v)| (format!("r{r}"), format!("v{v}")))
        .collect()
}

fn main() {
    let mut a = std::env::args().skip(1);
    let n: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let dim: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(2048);
    let enc = Encoder::new(1, dim);

    // cache role-bound fact vectors so building N records is cheap
    let mut cache = vec![Vec::<Option<Bundle>>::new(); ROLES];
    for c in cache.iter_mut() {
        c.resize(VOCAB as usize, None);
    }
    let mut fact = |r: usize, v: u64| -> Bundle {
        let slot = &mut cache[r][v as usize];
        if slot.is_none() {
            *slot = Some(enc.fact(&format!("r{r}"), &format!("v{v}")));
        }
        slot.as_ref().unwrap().clone()
    };

    let mut st = 42u64;
    let t = Instant::now();
    let mut recs: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut idx = HvIndex::new(dim);
    for _ in 0..n {
        let rec: Vec<u64> = (0..ROLES).map(|_| next(&mut st) % VOCAB).collect();
        let mut b = Bundle::zeros(dim);
        for (r, &v) in rec.iter().enumerate() {
            b.add(&fact(r, v));
        }
        idx.add(b);
        recs.push(rec);
    }
    println!(
        "n = {n}, dim = {dim}; built index in {:.1}s",
        t.elapsed().as_secs_f64()
    );
    let _ = facts_of(&recs[0]);

    for keep in [4usize, 3, 2] {
        let queries = 100;
        let mut qs = Vec::new();
        for q in 0..queries {
            let target = (q * 7919 + 13) % n;
            let mut b = Bundle::zeros(dim);
            for (r, &v) in recs[target].iter().enumerate().take(keep) {
                b.add(&fact(r, v));
            }
            for r in keep..keep + 2 {
                b.add(&fact(r, next(&mut st) % VOCAB)); // distractors
            }
            qs.push((target, b));
        }
        println!("\nquery = {keep} true facts + 2 distractors ({queries} queries)");
        for k_cand in [n, 10, 50, 200, 1000] {
            let t = Instant::now();
            let mut hit = 0;
            for (target, q) in &qs {
                let h = idx.search(q, k_cand, 1);
                if h.first().map(|x| x.id) == Some(*target) {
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
}
