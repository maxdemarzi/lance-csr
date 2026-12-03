//! Two-stage hypervector index: a packed-binary Hamming scan proposes candidates, an exact bundle
//! cosine re-ranks them, and per-fact attribution explains a match.
//!
//! This is the design the Phase 1/2 experiments pointed at (see `HYPERVECTOR_PLAN.md`): the binary
//! stage is about 20x faster and 32x smaller than scanning bundles, the re-rank recovers accuracy
//! (within 0.3 points at D >= 4096 on Abt-Buy), and the stored bundle keeps the exact additive
//! decomposition that makes attribution faithful.

use std::fmt;

use crate::{Binary, Bundle};

/// Error from the fallible (`try_*`) index operations. The plain methods panic with the same message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexError {
    /// `id` is not a stored record.
    IdOutOfRange { id: usize, len: usize },
    /// A vector's dimension differs from the index's.
    DimMismatch { expected: usize, got: usize },
    /// A weighted sum does not fit in `i32`.
    Overflow,
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::IdOutOfRange { id, len } => {
                write!(f, "id {id} out of range (index holds {len} records)")
            }
            IndexError::DimMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            IndexError::Overflow => write!(f, "weighted bundle element overflows int32"),
        }
    }
}

impl std::error::Error for IndexError {}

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

    fn check_id(&self, id: usize) -> Result<(), IndexError> {
        if id < self.bundles.len() {
            Ok(())
        } else {
            Err(IndexError::IdOutOfRange {
                id,
                len: self.bundles.len(),
            })
        }
    }

    fn check_dim(&self, got: usize) -> Result<(), IndexError> {
        if got == self.dim {
            Ok(())
        } else {
            Err(IndexError::DimMismatch {
                expected: self.dim,
                got,
            })
        }
    }

    /// Replace a record's bundle (id unchanged). O(dim). Clears a tombstone on `id`.
    /// Panics on a bad id or dimension; see [`HvIndex::try_update`].
    pub fn update(&mut self, id: usize, bundle: Bundle) {
        self.try_update(id, bundle)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fallible [`HvIndex::update`].
    pub fn try_update(&mut self, id: usize, bundle: Bundle) -> Result<(), IndexError> {
        self.check_id(id)?;
        self.check_dim(bundle.dim())?;
        self.bins[id] = Binary::from_bundle(&bundle);
        self.bundles[id] = bundle;
        self.deleted[id] = false;
        Ok(())
    }

    /// Incremental edit: `bundle[id] += weight * fact` (use a negative weight to retract a fact).
    /// Exact for integer bundles, so adding then removing the same fact restores the record
    /// bit for bit. O(dim); nothing else in the index is touched.
    /// Panics on a bad id, a dimension mismatch or overflow; see [`HvIndex::try_add_fact`].
    pub fn add_fact(&mut self, id: usize, fact: &Bundle, weight: i32) {
        self.try_add_fact(id, fact, weight)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fallible [`HvIndex::add_fact`]. All-or-nothing: on `Overflow` the stored record is unchanged
    /// (release builds would otherwise wrap silently, and a mid-loop panic would leave it half updated).
    pub fn try_add_fact(
        &mut self,
        id: usize,
        fact: &Bundle,
        weight: i32,
    ) -> Result<(), IndexError> {
        self.check_id(id)?;
        self.check_dim(fact.dim())?;
        let updated: Vec<i32> = self.bundles[id]
            .0
            .iter()
            .zip(&fact.0)
            .map(|(&a, &f)| weight.checked_mul(f).and_then(|x| a.checked_add(x)))
            .collect::<Option<_>>()
            .ok_or(IndexError::Overflow)?;
        self.bundles[id] = Bundle(updated);
        self.bins[id] = Binary::from_bundle(&self.bundles[id]);
        Ok(())
    }

    /// Tombstone a record; it disappears from `search` but keeps its id. Panics on a bad id; see [`HvIndex::try_remove`].
    pub fn remove(&mut self, id: usize) {
        self.try_remove(id).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fallible [`HvIndex::remove`].
    pub fn try_remove(&mut self, id: usize) -> Result<(), IndexError> {
        self.check_id(id)?;
        self.deleted[id] = true;
        Ok(())
    }

    /// Panics on a bad id; see [`HvIndex::try_is_deleted`].
    pub fn is_deleted(&self, id: usize) -> bool {
        self.try_is_deleted(id).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`HvIndex::is_deleted`].
    pub fn try_is_deleted(&self, id: usize) -> Result<bool, IndexError> {
        self.check_id(id)?;
        Ok(self.deleted[id])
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
        self.try_attribute(id, facts)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`HvIndex::attribute`] (bad id or a fact of the wrong dimension).
    pub fn try_attribute<'a>(
        &self,
        id: usize,
        facts: &'a [(String, Bundle)],
    ) -> Result<Vec<(&'a str, i64)>, IndexError> {
        self.check_id(id)?;
        for (_, f) in facts {
            self.check_dim(f.dim())?;
        }
        let rec = &self.bundles[id];
        let mut out: Vec<(&str, i64)> = facts
            .iter()
            .map(|(label, f)| (label.as_str(), f.dot(rec)))
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bundle, Encoder};

    const D: usize = 2048;

    #[test]
    fn try_variants_report_errors_and_leave_the_index_unchanged() {
        let mut idx = HvIndex::new(64);
        let b = Bundle(vec![1; 64]);
        let id = idx.add(b.clone());
        assert_eq!(
            idx.try_remove(7),
            Err(IndexError::IdOutOfRange { id: 7, len: 1 })
        );
        assert!(matches!(
            idx.try_is_deleted(1),
            Err(IndexError::IdOutOfRange { .. })
        ));
        assert!(matches!(
            idx.try_update(id, Bundle(vec![1; 128])),
            Err(IndexError::DimMismatch { .. })
        ));
        assert!(matches!(
            idx.try_attribute(9, &[]),
            Err(IndexError::IdOutOfRange { .. })
        ));
        // overflow part-way through must not leave a half-updated record
        let mut big = vec![0; 64];
        big[63] = i32::MAX;
        idx.update(id, Bundle(big.clone()));
        let before = idx.get(id).unwrap().clone();
        let mut fact = vec![1; 64];
        fact[63] = 1;
        assert_eq!(
            idx.try_add_fact(id, &Bundle(fact), 1),
            Err(IndexError::Overflow)
        );
        assert_eq!(idx.get(id).unwrap(), &before);
        assert_eq!(idx.try_remove(id), Ok(()));
        assert_eq!(idx.try_is_deleted(id), Ok(true));
    }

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
