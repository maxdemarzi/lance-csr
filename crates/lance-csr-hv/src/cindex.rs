//! Two-stage index for complex (FHRR / FPE) records.
//!
//! Same design as [`crate::HvIndex`] but the exact stage is complex cosine over `CVec` records and the
//! first stage is a Hamming scan over the sign bits of `[re..., im...]` (SimHash of the real embedding),
//! which approximates the angle between records. Use this for records built with [`crate::Fpe`].

use crate::{Binary, CVec, IndexError};

/// Index over complex records.
#[derive(Clone, Debug)]
pub struct ComplexIndex {
    dim: usize,
    recs: Vec<CVec>,
    bins: Vec<Binary>,
    /// Optional per-coordinate offset (length `2 * dim`, real parts then imaginary parts) subtracted before taking signs.
    /// FPE records are not zero-mean, so uncentred sign bits are skewed and carry less information; centring with the mean of
    /// a sample of records (the mean, in the earlier experiment) was worth about +0.03 overlap@10 on 2 million real vectors
    /// (see `HYPERVECTOR_PLAN.md`); `fit_center` now uses the median, which balances the bits.
    center: Option<Vec<f32>>,
    /// Tombstones for removed records (ids stay stable until `compact`).
    deleted: Vec<bool>,
}

/// A ranked hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CHit {
    pub id: usize,
    /// Exact complex cosine (real part) with the query.
    pub score: f64,
}

fn sign_code(v: &CVec, center: Option<&[f32]>) -> Binary {
    let mut signs = Vec::with_capacity(2 * v.dim());
    signs.extend_from_slice(&v.re);
    signs.extend_from_slice(&v.im);
    if let Some(c) = center {
        for (x, m) in signs.iter_mut().zip(c) {
            *x -= m;
        }
    }
    Binary::from_signs(&signs)
}

/// Per-coordinate MEDIAN of `records` in the layout `ComplexIndex::new_centered` expects (real parts, then imaginary parts).
/// The median (not the mean) makes each sign bit about equally likely to be set, which maximises the information in a sign
/// code; FPE coordinates are skewed (cosines pile up near +1), so the mean leaves the bits unbalanced.
pub fn fit_center(records: &[CVec]) -> Vec<f32> {
    assert!(!records.is_empty());
    let d = records[0].dim();
    let mut c = vec![0.0f32; 2 * d];
    let mut col = vec![0.0f32; records.len()];
    for (i, slot) in c.iter_mut().enumerate() {
        for (k, r) in records.iter().enumerate() {
            col[k] = if i < d { r.re[i] } else { r.im[i - d] };
        }
        let mid = col.len() / 2;
        col.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        *slot = col[mid];
    }
    c
}

impl ComplexIndex {
    /// `dim` is the complex dimension; `2 * dim` must be a multiple of 64.
    pub fn new(dim: usize) -> Self {
        assert_eq!((2 * dim) % 64, 0, "2 * dim must be a multiple of 64");
        Self {
            dim,
            recs: Vec::new(),
            bins: Vec::new(),
            center: None,
            deleted: Vec::new(),
        }
    }

    /// Like `new`, but sign codes are taken after subtracting `center` (length `2 * dim`; see [`fit_center`]).
    /// The centre is fixed at construction: records added later are encoded with it, so fit it on a representative sample.
    pub fn new_centered(dim: usize, center: Vec<f32>) -> Self {
        assert_eq!(center.len(), 2 * dim);
        let mut idx = Self::new(dim);
        idx.center = Some(center);
        idx
    }

    pub fn has_center(&self) -> bool {
        self.center.is_some()
    }

    pub fn len(&self) -> usize {
        self.recs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.recs.is_empty()
    }

    pub fn add(&mut self, rec: CVec) -> usize {
        assert_eq!(rec.dim(), self.dim);
        self.bins.push(sign_code(&rec, self.center.as_deref()));
        self.recs.push(rec);
        self.deleted.push(false);
        self.recs.len() - 1
    }

    fn check_id(&self, id: usize) -> Result<(), IndexError> {
        if id < self.recs.len() {
            Ok(())
        } else {
            Err(IndexError::IdOutOfRange {
                id,
                len: self.recs.len(),
            })
        }
    }

    /// Replace record `id` (its sign code is recomputed with the index's centre). Clears a tombstone.
    /// Panics on a bad id or dimension; see [`ComplexIndex::try_update`].
    pub fn update(&mut self, id: usize, rec: CVec) {
        self.try_update(id, rec).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fallible [`ComplexIndex::update`].
    pub fn try_update(&mut self, id: usize, rec: CVec) -> Result<(), IndexError> {
        self.check_id(id)?;
        if rec.dim() != self.dim {
            return Err(IndexError::DimMismatch {
                expected: self.dim,
                got: rec.dim(),
            });
        }
        self.bins[id] = sign_code(&rec, self.center.as_deref());
        self.recs[id] = rec;
        self.deleted[id] = false;
        Ok(())
    }

    /// Tombstone record `id`: it is skipped by `search`; ids stay stable until `compact`.
    /// Panics on a bad id; see [`ComplexIndex::try_remove`].
    pub fn remove(&mut self, id: usize) {
        self.try_remove(id).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fallible [`ComplexIndex::remove`].
    pub fn try_remove(&mut self, id: usize) -> Result<(), IndexError> {
        self.check_id(id)?;
        self.deleted[id] = true;
        Ok(())
    }

    /// Panics on a bad id; see [`ComplexIndex::try_is_deleted`].
    pub fn is_deleted(&self, id: usize) -> bool {
        self.try_is_deleted(id).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`ComplexIndex::is_deleted`].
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

    /// Tombstone flags, one per stored record.
    pub fn deleted_flags(&self) -> &[bool] {
        &self.deleted
    }

    /// A new index without the tombstoned records (ids renumbered densely; the centre is kept).
    pub fn compact(&self) -> ComplexIndex {
        let mut out = match &self.center {
            Some(c) => ComplexIndex::new_centered(self.dim, c.clone()),
            None => ComplexIndex::new(self.dim),
        };
        for (i, r) in self.recs.iter().enumerate() {
            if !self.deleted[i] {
                out.add(r.clone());
            }
        }
        out
    }

    pub fn get(&self, id: usize) -> Option<&CVec> {
        self.recs.get(id)
    }

    /// Complex dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stored records, in id order.
    pub fn records(&self) -> &[CVec] {
        &self.recs
    }

    /// Stored sign codes, in id order.
    pub fn bins(&self) -> &[Binary] {
        &self.bins
    }

    /// Rebuild an index from persisted columns. The sign codes are taken as stored (not recomputed)
    /// so a round trip is checked against what was written.
    pub fn from_parts(dim: usize, recs: Vec<CVec>, bins: Vec<Binary>) -> Self {
        assert_eq!((2 * dim) % 64, 0, "2 * dim must be a multiple of 64");
        assert_eq!(recs.len(), bins.len());
        assert!(recs.iter().all(|r| r.dim() == dim));
        assert!(bins.iter().all(|b| b.dim == 2 * dim));
        let deleted = vec![false; recs.len()];
        Self {
            dim,
            recs,
            bins,
            center: None,
            deleted,
        }
    }

    /// Like `from_parts`, for an index that was built with a centre (see `new_centered`).
    pub fn from_parts_centered(
        dim: usize,
        recs: Vec<CVec>,
        bins: Vec<Binary>,
        center: Vec<f32>,
    ) -> Self {
        assert_eq!(center.len(), 2 * dim);
        let mut idx = Self::from_parts(dim, recs, bins);
        idx.center = Some(center);
        idx
    }

    /// Restore tombstones on an index rebuilt with `from_parts` / `from_parts_centered`.
    pub fn with_deleted(mut self, deleted: Vec<bool>) -> Self {
        assert_eq!(deleted.len(), self.recs.len());
        self.deleted = deleted;
        self
    }

    /// The centre subtracted before taking signs, if any (real parts then imaginary parts).
    pub fn center(&self) -> Option<&[f32]> {
        self.center.as_deref()
    }

    /// The query's sign code (same centring as the stored codes), as bytes in the layout of the stored `code` column.
    pub fn query_code_bytes(&self, query: &CVec) -> Vec<u8> {
        sign_code(query, self.center.as_deref())
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }

    /// Exact complex-cosine re-rank of the given candidate ids (tombstoned or out-of-range ids are skipped), best `k`.
    /// Use with a first stage that returns ids, such as a Lance Hamming index (`store::hamming_candidates`).
    pub fn rerank(&self, query: &CVec, ids: &[usize], k: usize) -> Vec<CHit> {
        assert_eq!(query.dim(), self.dim);
        let mut hits: Vec<CHit> = ids
            .iter()
            .copied()
            .filter(|&i| i < self.recs.len() && !self.deleted[i])
            .map(|id| CHit {
                id,
                score: query.cosine(&self.recs[id]),
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.id.cmp(&b.id))
        });
        hits.dedup_by_key(|h| h.id);
        hits.truncate(k);
        hits
    }

    /// Hamming scan for `candidates`, exact complex-cosine re-rank, best `k`.
    /// With `candidates >= len()` this equals an exact scan.
    pub fn search(&self, query: &CVec, candidates: usize, k: usize) -> Vec<CHit> {
        assert_eq!(query.dim(), self.dim);
        let q = sign_code(query, self.center.as_deref());
        let mut ham: Vec<(u32, usize)> = self
            .bins
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.deleted[*i])
            .map(|(i, b)| (q.hamming(b), i))
            .collect();
        let c = candidates.min(ham.len());
        if c == 0 {
            return Vec::new();
        }
        if c < ham.len() {
            ham.select_nth_unstable_by_key(c - 1, |&(h, _)| h);
            ham.truncate(c);
        }
        let mut hits: Vec<CHit> = ham
            .into_iter()
            .map(|(_, id)| CHit {
                id,
                score: query.cosine(&self.recs[id]),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Fpe;

    #[test]
    fn fit_center_tolerates_non_finite_values() {
        let mut r = CVec::zeros(32);
        r.re[0] = f32::NAN;
        let c = fit_center(&[r.clone(), r.clone(), CVec::zeros(32)]);
        assert_eq!(c.len(), 64);
    }

    fn rec_features(i: usize) -> [f32; 4] {
        // deterministic pseudo-random standardised features
        let mut s = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 8_388_608.0) - 1.0
        };
        [next() * 2.5, next() * 2.5, next() * 2.5, next() * 2.5]
    }

    fn encode(f: &Fpe, x: &[f32; 4]) -> CVec {
        f.joint([("a", x[0]), ("b", x[1]), ("c", x[2]), ("d", x[3])])
    }

    #[test]
    fn finds_a_noisy_copy_of_a_stored_record() {
        let f = Fpe::new(512, 1, 0.8);
        let mut idx = ComplexIndex::new(512);
        for i in 0..3000 {
            idx.add(encode(&f, &rec_features(i)));
        }
        for &t in &[0usize, 77, 1500, 2999] {
            let mut x = rec_features(t);
            for v in x.iter_mut() {
                *v += 0.05; // small perturbation
            }
            let hits = idx.search(&encode(&f, &x), 50, 3);
            assert_eq!(hits[0].id, t, "target {t}");
            assert!(hits[0].score > 0.9);
        }
    }

    #[test]
    fn full_candidate_set_equals_exact_scan() {
        let f = Fpe::new(256, 2, 0.8);
        let mut idx = ComplexIndex::new(256);
        for i in 0..400 {
            idx.add(encode(&f, &rec_features(i)));
        }
        let q = encode(&f, &rec_features(123));
        let two = idx.search(&q, idx.len(), 10);
        let mut exact: Vec<CHit> = (0..idx.len())
            .map(|i| CHit {
                id: i,
                score: q.cosine(idx.get(i).unwrap()),
            })
            .collect();
        exact.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id)));
        exact.truncate(10);
        assert_eq!(two, exact);
    }

    #[test]
    fn hamming_stage_keeps_the_neighbours_in_a_small_candidate_set() {
        // the true nearest neighbours must survive the binary stage with a modest K
        let f = Fpe::new(512, 3, 0.8);
        let mut idx = ComplexIndex::new(512);
        for i in 0..5000 {
            idx.add(encode(&f, &rec_features(i)));
        }
        let mut found = 0;
        let trials = 50;
        for t in 0..trials {
            let target = t * 97 % 5000;
            let mut x = rec_features(target);
            x[0] += 0.1;
            let q = encode(&f, &x);
            if idx.search(&q, 20, 1)[0].id == target {
                found += 1;
            }
        }
        assert!(found >= trials - 1, "found {found}/{trials}");
    }

    #[test]
    fn centring_balances_the_sign_bits_of_non_zero_mean_records() {
        // small sigma makes the cosine half of an FPE record strongly positive on average
        let f = Fpe::new(256, 21, 0.3);
        let recs: Vec<CVec> = (0..400).map(|i| encode(&f, &rec_features(i))).collect();
        let density = |idx: &ComplexIndex| {
            let ones: u32 = idx
                .bins()
                .iter()
                .map(|b| b.words.iter().map(|w| w.count_ones()).sum::<u32>())
                .sum();
            f64::from(ones) / (idx.len() as f64 * 512.0)
        };
        let mut plain = ComplexIndex::new(256);
        let mut centred = ComplexIndex::new_centered(256, fit_center(&recs));
        for r in &recs {
            plain.add(r.clone());
            centred.add(r.clone());
        }
        let (dp, dc) = (density(&plain), density(&centred));
        assert!(dp > 0.6, "uncentred bit density {dp}");
        assert!((dc - 0.5).abs() < 0.03, "centred bit density {dc}");
    }

    #[test]
    fn centred_index_finds_noisy_copies_and_equals_exact_scan_with_all_candidates() {
        let f = Fpe::new(256, 22, 0.8);
        let recs: Vec<CVec> = (0..2000).map(|i| encode(&f, &rec_features(i))).collect();
        let mut idx = ComplexIndex::new_centered(256, fit_center(&recs));
        for r in &recs {
            idx.add(r.clone());
        }
        for &t in &[3usize, 500, 1999] {
            let mut x = rec_features(t);
            x[1] += 0.05;
            let hits = idx.search(&encode(&f, &x), 40, 1);
            assert_eq!(hits[0].id, t);
        }
        let q = encode(&f, &rec_features(77));
        let two = idx.search(&q, idx.len(), 5);
        let mut exact: Vec<CHit> = (0..idx.len())
            .map(|i| CHit {
                id: i,
                score: q.cosine(idx.get(i).unwrap()),
            })
            .collect();
        exact.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id)));
        exact.truncate(5);
        assert_eq!(two, exact);
    }

    #[test]
    fn empty_and_zero_candidates_are_safe() {
        let idx = ComplexIndex::new(64);
        assert!(idx.search(&CVec::zeros(64), 5, 5).is_empty());
        let f = Fpe::new(64, 4, 1.0);
        let mut idx2 = ComplexIndex::new(64);
        idx2.add(f.joint([("a", 0.0)]));
        assert!(idx2.search(&CVec::zeros(64), 0, 5).is_empty());
    }
}
