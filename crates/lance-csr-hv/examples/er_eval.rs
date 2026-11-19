//! End-to-end parity check against the Python harness: entity resolution on a Leipzig dataset
//! (CC BY-4.0) through the Rust encoder and `HvIndex`.
//!
//!   cargo run --release -p lance-csr-hv --example er_eval -- <dataset-dir> <left.csv> <right.csv> <mapping.csv> \
//!       <comma-separated text columns> [dim]
//!
//! Example (Abt-Buy):
//!   ... -- experiments/phase1/data/Abt-Buy Abt.csv Buy.csv abt_buy_perfectMapping.csv name,description 4096
//!
//! Records are role-bound (field, token) facts weighted by IDF (weights scaled by 16 and rounded so bundles stay
//! integer). Reports recall@1 and MRR for a full exact scan and for the two-stage search.

use lance_csr_hv::{Bundle, Encoder, HvIndex};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

fn read_latin1(path: &Path) -> String {
    fs::read(path).unwrap().iter().map(|&b| b as char).collect()
}

/// Minimal RFC-4180-ish CSV parser (quoted fields, doubled quotes, embedded newlines).
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_q = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_q = false;
                }
            } else {
                field.push(c);
            }
        } else {
            match c {
                '"' => in_q = true,
                ',' => row.push(std::mem::take(&mut field)),
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                }
                '\r' => {}
                _ => field.push(c),
            }
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn tokens(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .map(String::from)
        .collect()
}

type Facts = BTreeSet<(String, String)>;

fn load_side(path: &Path, cols: &[&str]) -> (Vec<String>, Vec<Facts>) {
    let rows = parse_csv(&read_latin1(path));
    let header = &rows[0];
    let idx = |name: &str| header.iter().position(|h| h == name).unwrap();
    let id_col = idx("id");
    let col_idx: Vec<(usize, &str)> = cols.iter().map(|c| (idx(c), *c)).collect();
    let mut ids = Vec::new();
    let mut facts = Vec::new();
    for r in rows.iter().skip(1) {
        if r.len() <= id_col {
            continue;
        }
        ids.push(r[id_col].clone());
        let mut s = Facts::new();
        for &(i, name) in &col_idx {
            if let Some(text) = r.get(i) {
                for t in tokens(text) {
                    s.insert((name.to_string(), t));
                }
            }
        }
        facts.push(s);
    }
    (ids, facts)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 5 {
        eprintln!("usage: er_eval <dir> <left.csv> <right.csv> <mapping.csv> <cols,comma> [dim]");
        std::process::exit(2);
    }
    let dir = Path::new(&a[0]);
    let cols: Vec<&str> = a[4].split(',').collect();
    let dim: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(4096);

    let (lid, lfacts) = load_side(&dir.join(&a[1]), &cols);
    let (rid, rfacts) = load_side(&dir.join(&a[2]), &cols);
    let map_rows = parse_csv(&read_latin1(&dir.join(&a[3])));
    let ridx: HashMap<&str, usize> = rid
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let lidx: HashMap<&str, usize> = lid
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut truth: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for r in map_rows.iter().skip(1) {
        if r.len() >= 2 {
            if let (Some(&l), Some(&rr)) = (lidx.get(r[0].as_str()), ridx.get(r[1].as_str())) {
                truth.entry(l).or_default().insert(rr);
            }
        }
    }
    println!(
        "{} left, {} right, {} matched left records, dim {dim}",
        lfacts.len(),
        rfacts.len(),
        truth.len()
    );

    // IDF over both sides, as in the Python harness: ln(N / df)
    let n = (lfacts.len() + rfacts.len()) as f64;
    let mut df: HashMap<&(String, String), usize> = HashMap::new();
    for s in lfacts.iter().chain(rfacts.iter()) {
        for f in s {
            *df.entry(f).or_default() += 1;
        }
    }

    for seed in 0..3u64 {
        let enc = Encoder::new(seed, dim);
        let encode = |s: &Facts| -> Bundle {
            let mut b = Bundle::zeros(dim);
            for f in s {
                let w = ((n / df[f] as f64).ln() * 16.0).round() as i32;
                let fact = enc.fact(&f.0, &f.1);
                for (x, y) in b.0.iter_mut().zip(&fact.0) {
                    *x += w * y;
                }
            }
            b
        };
        let mut idx = HvIndex::new(dim);
        for s in &rfacts {
            idx.add(encode(s));
        }
        let queries: Vec<(usize, Bundle)> =
            truth.keys().map(|&l| (l, encode(&lfacts[l]))).collect();

        for (label, cands) in [("exact scan", idx.len()), ("two-stage K=50", 50)] {
            let (mut r1, mut mrr) = (0usize, 0.0f64);
            for (l, q) in &queries {
                let hits = idx.search(q, cands, idx.len());
                let gold = &truth[l];
                let rank = hits
                    .iter()
                    .position(|h| gold.contains(&h.id))
                    .map(|p| p + 1);
                match rank {
                    Some(1) => {
                        r1 += 1;
                        mrr += 1.0;
                    }
                    Some(r) => mrr += 1.0 / r as f64,
                    None => {} // gold not among the re-ranked candidates
                }
            }
            let nq = queries.len() as f64;
            println!(
                "seed {seed} {label:<16} R@1 {:.4}  MRR {:.4}",
                r1 as f64 / nq,
                mrr / nq
            );
        }
    }
}
