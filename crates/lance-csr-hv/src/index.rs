//! Two-stage hypervector index: a packed-binary Hamming scan proposes candidates, an exact bundle
//! cosine re-ranks them, and per-fact attribution explains a match.
//!
//! This is the design the Phase 1/2 experiments pointed at (see `HYPERVECTOR_PLAN.md`): the binary
//! stage is about 20x faster and 32x smaller than scanning bundles, the re-rank recovers accuracy
//! (within 0.3 points at D >= 4096 on Abt-Buy), and the stored bundle keeps the exact additive
//! decomposition that makes attribution faithful.

use crate::{Binary, Bundle};

/// A stored record: the exact bundle plus its thresholded binary copy.
#[derive(Clone, Debug)]
pub struct HvIndex {
    dim: usize,
    bundles: Vec<Bundle>,
    bins: Vec<Binary>,
    /// Tombstones for removed records (ids stay stable until `compact`).
    deleted: Vec<bool>,
}

/// A ranked search hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub id: usize,
    /// Exact bundle cosine with the query.
    pub score: f64,
}

impl HvIndex {
    pub fn new(dim: usize) -> Self {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64");
        Self {
            dim,
            bundles: Vec::new(),
            bins: Vec::new(),
            deleted: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.bundles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bundles.is_empty()
    }

    /// Add a record and return its id.
    pub fn add(&mut self, bundle: Bundle) -> usize {
        assert_eq!(bundle.dim(), self.dim);
        self.bins.push(Binary::from_bundle(&bundle));
        self.bundles.push(bundle);
        self.deleted.push(false);
        self.bundles.len() - 1
    }

    /// Replace a record's bundle (id unchanged). O(dim). Clears a tombstone on `id`.
    pub fn update(&mut self, id: usize, bundle: Bundle) {
        assert_eq!(bundle.dim(), self.dim);
        self.bins[id] = Binary::from_bundle(&bundle);
        self.bundles[id] = bundle;
        self.deleted[id] = false;
    }

    /// Incremental edit: `bundle[id] += weight * fact` (use a negative weight to retract a fact).
    /// Exact for integer bundles, so adding then removing the same fact restores the record
    /// bit for bit. O(dim); nothing else in the index is touched.
    pub fn add_fact(&mut self, id: usize, fact: &Bundle, weight: i32) {
        assert_eq!(fact.dim(), self.dim);
        for (a, f) in self.bundles[id].0.iter_mut().zip(&fact.0) {
            // checked: release builds would otherwise wrap silently and corrupt the record
            *a = weight
                .checked_mul(*f)
                .and_then(|x| a.checked_add(x))
                .expect("bundle element overflowed i32");
        }
        self.bins[id] = Binary::from_bundle(&self.bundles[id]);
    }

    /// Tombstone a record; it disappears from `search` but keeps its id.
    pub fn remove(&mut self, id: usize) {
        self.deleted[id] = true;
    }

    pub fn is_deleted(&self, id: usize) -> bool {
        self.deleted[id]
    }

    pub fn has_deleted(&self) -> bool {
        self.deleted.iter().any(|&d| d)
    }

    /// Number of live (not removed) records.
    pub fn live_len(&self) -> usize {
        self.deleted.iter().filter(|&&d| !d).count()
    }

    /// A new index without the tombstoned records (ids are renumbered densely).
    pub fn compact(&self) -> HvIndex {
        let mut out = HvIndex::new(self.dim);
        for (i, b) in self.bundles.iter().enumerate() {
            if !self.deleted[i] {
                out.add(b.clone());
            }
        }
        out
    }

    pub fn get(&self, id: usize) -> Option<&Bundle> {
        self.bundles.get(id)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stored exact bundles, in id order.
    pub fn bundles(&self) -> &[Bundle] {
        &self.bundles
    }

    /// Stored binary copies, in id order.
    pub fn bins(&self) -> &[Binary] {
        &self.bins
    }

    /// Rebuild an index from persisted columns. The binary copies are taken as stored
    /// (not recomputed) so a round trip is checked against what was written.
    pub fn from_parts(dim: usize, bundles: Vec<Bundle>, bins: Vec<Binary>) -> Self {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64");
        assert_eq!(bundles.len(), bins.len());
        assert!(bundles.iter().all(|b| b.dim() == dim));
        assert!(bins.iter().all(|b| b.dim == dim));
        let deleted = vec![false; bundles.len()];
        Self {
            dim,
            bundles,
            bins,
            deleted,
        }
    }

    /// Like `from_parts`, restoring tombstones (ids stay stable, removed records stay removed).
    pub fn from_parts_with_deleted(
        dim: usize,
        bundles: Vec<Bundle>,
        bins: Vec<Binary>,
        deleted: Vec<bool>,
    ) -> Self {
        assert_eq!(deleted.len(), bundles.len());
        let mut idx = Self::from_parts(dim, bundles, bins);
        idx.deleted = deleted;
        idx
    }

    /// Tombstone flags, one per stored record.
    pub fn deleted_flags(&self) -> &[bool] {
        &self.deleted
    }

    /// Search: take the `candidates` nearest by Hamming distance, re-rank them by exact cosine,
    /// return the best `k`. With `candidates >= len()` this equals an exact scan.
    pub fn search(&self, query: &Bundle, candidates: usize, k: usize) -> Vec<Hit> {
        assert_eq!(query.dim(), self.dim);
        let qbin = Binary::from_bundle(query);
        let mut ham: Vec<(u32, usize)> = self
            .bins
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.deleted[*i])
            .map(|(i, b)| (qbin.hamming(b), i))
            .collect();
        let c = candidates.min(ham.len());
        if c == 0 {
            return Vec::new();
        }
        if c < ham.len() {
            ham.select_nth_unstable_by_key(c - 1, |&(h, _)| h);
            ham.truncate(c);
        }
        let mut hits: Vec<Hit> = ham
            .into_iter()
            .map(|(_, id)| Hit {
                id,
                score: query.cosine(&self.bundles[id]),
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.id.cmp(&b.id))
        });
        hits.truncate(k);
        hits
    }

    /// Faithful attribution: contribution of each labelled query fact to the dot product with the
    /// stored record `id`, sorted from largest to smallest. Because a record is an exact sum of its
    /// facts and the dot product is linear, the contributions sum to the dot of the query bundle
    /// with the record (when `facts` are exactly the facts that were summed into the query).
    pub fn attribute<'a>(&self, id: usize, facts: &'a [(String, Bundle)]) -> Vec<(&'a str, i64)> {
        let rec = &self.bundles[id];
        let mut out: Vec<(&str, i64)> = facts
            .iter()
            .map(|(label, f)| (label.as_str(), f.dot(rec)))
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bundle, Encoder};

    const D: usize = 2048;

    fn record(enc: &Encoder, props: &[(&str, &str)]) -> Bundle {
        enc.node(props.iter().copied())
    }

    fn corpus(enc: &Encoder, n: usize) -> (HvIndex, Vec<Vec<(String, String)>>) {
        let mut idx = HvIndex::new(enc.dim);
        let mut props = Vec::new();
        for i in 0..n {
            let p: Vec<(String, String)> = vec![
                ("name".into(), format!("n{}", i)),
                ("city".into(), format!("c{}", i % 37)),
                ("kind".into(), format!("k{}", i % 11)),
                ("tag".into(), format!("t{}", (i * 7) % 101)),
            ];
            let b = record(
                enc,
                &p.iter()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .collect::<Vec<_>>(),
            );
            idx.add(b);
            props.push(p);
        }
        (idx, props)
    }

    #[test]
    fn finds_the_record_itself() {
        let enc = Encoder::new(1, D);
        let (idx, props) = corpus(&enc, 500);
        for &q in &[0usize, 17, 250, 499] {
            let qb = record(
                &enc,
                &props[q]
                    .iter()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .collect::<Vec<_>>(),
            );
            let hits = idx.search(&qb, 20, 3);
            assert_eq!(hits[0].id, q);
            assert!((hits[0].score - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn full_candidate_set_equals_exact_scan() {
        let enc = Encoder::new(2, D);
        let (idx, _) = corpus(&enc, 300);
        let q = record(&enc, &[("city", "c3"), ("kind", "k4")]);
        let two = idx.search(&q, idx.len(), 10);
        let mut exact: Vec<Hit> = (0..idx.len())
            .map(|i| Hit {
                id: i,
                score: q.cosine(idx.get(i).unwrap()),
            })
            .collect();
        exact.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id)));
        exact.truncate(10);
        assert_eq!(two, exact);
    }

    #[test]
    fn partial_query_retrieves_a_matching_record_with_small_candidate_set() {
        let enc = Encoder::new(3, 4096);
        let (idx, props) = corpus(&enc, 2000);
        // query by two shared facts of record 1234 plus its unique name
        let q = record(
            &enc,
            &[
                ("name", props[1234][0].1.as_str()),
                ("city", props[1234][1].1.as_str()),
                ("kind", props[1234][2].1.as_str()),
            ],
        );
        let hits = idx.search(&q, 50, 1);
        assert_eq!(hits[0].id, 1234);
    }

    #[test]
    fn attribution_sums_to_the_dot_product_and_finds_shared_facts() {
        let enc = Encoder::new(4, D);
        let (idx, props) = corpus(&enc, 100);
        let target = 42usize;
        let labels = [
            ("name", props[target][0].1.clone()),
            ("city", props[target][1].1.clone()),
            ("kind", "k-other".to_string()),
            ("tag", "t-other".to_string()),
        ];
        let facts: Vec<(String, Bundle)> = labels
            .iter()
            .map(|(r, v)| (format!("{r}={v}"), enc.fact(r, v)))
            .collect();
        let q = bundle(facts.iter().map(|(_, f)| f), D);
        let attr = idx.attribute(target, &facts);
        let total: i64 = attr.iter().map(|(_, c)| *c).sum();
        assert_eq!(total, q.dot(idx.get(target).unwrap()));
        // the two genuinely shared facts contribute about D each; unshared ones about 0
        let top: Vec<&str> = attr.iter().take(2).map(|(l, _)| *l).collect();
        assert!(top.iter().any(|l| l.starts_with("name=")));
        assert!(top.iter().any(|l| l.starts_with("city=")));
        assert!(attr[0].1 > (D as i64) / 2 && attr[1].1 > (D as i64) / 2);
        assert!(attr[2].1.abs() < (D as i64) / 4);
    }

    #[test]
    fn add_then_remove_a_fact_restores_the_record_exactly_and_search_follows_the_edit() {
        let enc = Encoder::new(11, D);
        let (mut idx, _) = corpus(&enc, 200);
        let original = idx.get(17).unwrap().clone();
        let extra = enc.fact("badge", "gold");
        idx.add_fact(17, &extra, 1);
        assert_ne!(idx.get(17).unwrap(), &original);
        // a query on the new fact now finds record 17 first
        let q = record(&enc, &[("badge", "gold")]);
        assert_eq!(idx.search(&q, 50, 1)[0].id, 17);
        idx.add_fact(17, &extra, -1);
        assert_eq!(idx.get(17).unwrap(), &original);
        assert_eq!(idx.bins()[17], Binary::from_bundle(&original));
    }

    #[test]
    fn update_replaces_a_record() {
        let enc = Encoder::new(12, D);
        let (mut idx, _) = corpus(&enc, 100);
        let b = record(&enc, &[("name", "brand-new"), ("city", "nowhere")]);
        idx.update(5, b.clone());
        assert_eq!(idx.get(5).unwrap(), &b);
        assert_eq!(idx.search(&b, 20, 1)[0].id, 5);
    }

    #[test]
    fn removed_records_are_not_returned_and_compact_renumbers() {
        let enc = Encoder::new(13, D);
        let (mut idx, props) = corpus(&enc, 120);
        let q = record(
            &enc,
            &props[30]
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect::<Vec<_>>(),
        );
        assert_eq!(idx.search(&q, 30, 1)[0].id, 30);
        idx.remove(30);
        assert!(idx.is_deleted(30) && idx.has_deleted());
        assert_eq!(idx.live_len(), 119);
        assert!(idx.search(&q, idx.len(), 120).iter().all(|h| h.id != 30));
        let c = idx.compact();
        assert_eq!(c.len(), 119);
        assert!(!c.has_deleted());
        // record 31 became id 30
        assert_eq!(c.get(30).unwrap(), idx.get(31).unwrap());
    }

    #[test]
    fn empty_index_and_zero_candidates_are_safe() {
        let idx = HvIndex::new(D);
        let q = Bundle::zeros(D);
        assert!(idx.search(&q, 10, 5).is_empty());
        let enc = Encoder::new(5, D);
        let (idx2, _) = corpus(&enc, 5);
        assert!(idx2.search(&q, 0, 5).is_empty());
    }
}
