//! Scale test of the Lance Hamming (IVF_FLAT) first stage for `ComplexIndex` (feature `lance`).
//!
//!   cargo run --release -p lance-csr-hv --features lance --example lance_hamming_scale -- 300000 256 0.1 512
//!
//! Records are joint-kernel FPE encodings of 10 uniform features (synthetic, independent: this measures the Lance index path, not
//! accuracy on real data; the real-data recall of sign codes is in `HYPERVECTOR_PLAN.md`). A query is a stored record's features
//! plus noise. For 100 queries we report: recall@1 of the source record and overlap@10 with the exact scan for (a) the in-memory
//! brute-force Hamming scan with 200 candidates, and (b) the Lance IVF_FLAT Hamming index with 200 candidates at several `nprobes`,
//! followed by the same exact re-rank. Latency for (b) includes opening the dataset on every call (the current `hamming_candidates`
//! API does that), so it overstates a long-lived service.

use lance_csr_hv::store::{build_hamming_index, hamming_candidates, save_complex};
use lance_csr_hv::{fit_center, ComplexIndex, Fpe};
use std::collections::HashSet;
use std::time::Instant;

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform(state: &mut u64) -> f32 {
    ((next(state) >> 40) as f32 / 8_388_608.0) - 1.0
}

const ROLES: [&str; 10] = ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9"];

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(300_000);
    let dim: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(256);
    let noise: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.1);
    let parts: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(512);
    let fpe = Fpe::new(dim, 1, 0.5);
    let mut st = 7u64;
    let feats: Vec<[f32; 10]> = (0..n)
        .map(|_| {
            let mut f = [0f32; 10];
            for x in f.iter_mut() {
                *x = uniform(&mut st) * 2.5;
            }
            f
        })
        .collect();
    let t = Instant::now();
    let recs: Vec<_> = feats
        .iter()
        .map(|f| fpe.joint(ROLES.iter().copied().zip(f.iter().copied())))
        .collect();
    let mut idx = ComplexIndex::new_centered(dim, fit_center(&recs[..recs.len().min(50_000)]));
    for r in recs {
        idx.add(r);
    }
    println!(
        "n = {n}, complex dim = {dim}; encoded and indexed in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    let dir = std::env::temp_dir().join(format!("lance_hamming_scale_{n}.lance"));
    let _ = std::fs::remove_dir_all(&dir);
    let uri = dir.to_str().unwrap().to_string();
    let t = Instant::now();
    save_complex(&idx, &uri).await.unwrap();
    println!("saved to Lance in {:.1}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    build_hamming_index(&uri, parts).await.unwrap();
    println!(
        "built the IVF_FLAT Hamming index ({parts} partitions) in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    let queries = 100usize;
    let qs: Vec<(usize, _)> = (0..queries)
        .map(|q| {
            let target = (q * 7919 + 13) % n;
            let mut f = feats[target];
            for x in f.iter_mut() {
                *x += uniform(&mut st) * noise;
            }
            (
                target,
                fpe.joint(ROLES.iter().copied().zip(f.iter().copied())),
            )
        })
        .collect();

    let t = Instant::now();
    let exact: Vec<Vec<usize>> = qs
        .iter()
        .map(|(_, q)| idx.search(q, n, 10).into_iter().map(|h| h.id).collect())
        .collect();
    println!(
        "exact scan (all {n} re-ranked): {:.1} ms/query",
        1e3 * t.elapsed().as_secs_f64() / queries as f64
    );

    let report = |name: &str, found: &[Vec<usize>], secs: f64| {
        let r1 = qs
            .iter()
            .zip(found)
            .filter(|((t, _), f)| f.first() == Some(t))
            .count() as f64
            / queries as f64;
        let ov: f64 = exact
            .iter()
            .zip(found)
            .map(|(e, f)| {
                let s: HashSet<_> = e.iter().collect();
                f.iter().filter(|x| s.contains(x)).count() as f64 / e.len() as f64
            })
            .sum::<f64>()
            / queries as f64;
        println!(
            "{name:<44} recall@1 {r1:.2}  overlap@10 {ov:.3}  {:.1} ms/query",
            1e3 * secs / queries as f64
        );
    };

    let t = Instant::now();
    let mem: Vec<Vec<usize>> = qs
        .iter()
        .map(|(_, q)| idx.search(q, 200, 10).into_iter().map(|h| h.id).collect())
        .collect();
    report(
        "in-memory Hamming scan, 200 candidates",
        &mem,
        t.elapsed().as_secs_f64(),
    );

    for nprobes in [4usize, 16, 64] {
        let t = Instant::now();
        let mut found = Vec::new();
        for (_, q) in &qs {
            let ids = hamming_candidates(&uri, &idx.query_code_bytes(q), 200, nprobes)
                .await
                .unwrap();
            found.push(idx.rerank(q, &ids, 10).into_iter().map(|h| h.id).collect());
        }
        report(
            &format!("Lance IVF_FLAT Hamming nprobes={nprobes}, 200 cand."),
            &found,
            t.elapsed().as_secs_f64(),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
