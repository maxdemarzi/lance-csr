//! Two-stage index for complex (FHRR / FPE) records.
//!
//! Same design as [`crate::HvIndex`] but the exact stage is complex cosine over `CVec` records and the
//! first stage is a Hamming scan over the sign bits of `[re..., im...]` (SimHash of the real embedding),
//! which approximates the angle between records. Use this for records built with [`crate::Fpe`].

use crate::{Binary, CVec};

/// Index over complex records.
#[derive(Clone, Debug)]
pub struct ComplexIndex {
    dim: usize,
    recs: Vec<CVec>,
    bins: Vec<Binary>,
}

/// A ranked hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CHit {
    pub id: usize,
    /// Exact complex cosine (real part) with the query.
    pub score: f64,
}

fn sign_code(v: &CVec) -> Binary {
    let mut signs = Vec::with_capacity(2 * v.dim());
    signs.extend_from_slice(&v.re);
    signs.extend_from_slice(&v.im);
    Binary::from_signs(&signs)
}

impl ComplexIndex {
    /// `dim` is the complex dimension; `2 * dim` must be a multiple of 64.
    pub fn new(dim: usize) -> Self {
        assert_eq!((2 * dim) % 64, 0, "2 * dim must be a multiple of 64");
        Self {
            dim,
            recs: Vec::new(),
            bins: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.recs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.recs.is_empty()
    }

    pub fn add(&mut self, rec: CVec) -> usize {
        assert_eq!(rec.dim(), self.dim);
        self.bins.push(sign_code(&rec));
        self.recs.push(rec);
        self.recs.len() - 1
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
        Self { dim, recs, bins }
    }

    /// Hamming scan for `candidates`, exact complex-cosine re-rank, best `k`.
    /// With `candidates >= len()` this equals an exact scan.
    pub fn search(&self, query: &CVec, candidates: usize, k: usize) -> Vec<CHit> {
        assert_eq!(query.dim(), self.dim);
        let q = sign_code(query);
        let mut ham: Vec<(u32, usize)> = self
            .bins
            .iter()
            .enumerate()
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
    fn empty_and_zero_candidates_are_safe() {
        let idx = ComplexIndex::new(64);
        assert!(idx.search(&CVec::zeros(64), 5, 5).is_empty());
        let f = Fpe::new(64, 4, 1.0);
        let mut idx2 = ComplexIndex::new(64);
        idx2.add(f.joint([("a", 0.0)]));
        assert!(idx2.search(&CVec::zeros(64), 0, 5).is_empty());
    }
}
