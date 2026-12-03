//! Baseline MAP (multiply-add-permute) hypervector encoder.
//!
//! Mirrors the published `graph-to-hypervectors` design (see `HYPERVECTOR_PLAN.md`,
//! "Baseline spec"): bipolar random symbols, element-wise multiply to bind, unthresholded
//! integer sums to bundle, right cyclic shift to permute, cosine similarity.
//!
//! Parity with the Python baseline is statistical, not bitwise: the torch generator cannot be
//! reproduced here, so symbols are drawn from a deterministic SplitMix64 stream instead.

pub mod cindex;
pub mod fpe;
pub mod index;
pub mod ridge;
pub mod scaler;
#[cfg(feature = "lance")]
pub mod store;
pub use cindex::{fit_center, CHit, ComplexIndex};
pub use fpe::{CVec, Fpe};
pub use index::{Hit, HvIndex, IndexError};
pub use ridge::{predict as ridge_predict, RidgeError, RidgeStats};
pub use scaler::QuantileScaler;

/// Default dimensionality used by the Python baseline.
pub const DEFAULT_DIM: usize = 4096;

/// A bipolar (+1 / -1) hypervector stored as `i8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bipolar(pub Vec<i8>);

/// An unthresholded integer bundle (sum of bipolar vectors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle(pub Vec<i32>);

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a over byte slices, then scrambled; stable across processes and platforms.
fn stable_hash(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in part.iter() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^= 0xFF; // separator so ("ab", "c") differs from ("a", "bc")
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let mut s = h;
    splitmix64(&mut s)
}

impl Bipolar {
    /// Deterministic random symbol for `(seed, namespace, value)`.
    pub fn symbol(seed: u64, namespace: &str, value: &str, dim: usize) -> Self {
        let mut state = stable_hash(&[&seed.to_le_bytes(), namespace.as_bytes(), value.as_bytes()]);
        let mut v = Vec::with_capacity(dim);
        let mut bits = 0u64;
        let mut left = 0;
        for _ in 0..dim {
            if left == 0 {
                bits = splitmix64(&mut state);
                left = 64;
            }
            v.push(if bits & 1 == 1 { 1 } else { -1 });
            bits >>= 1;
            left -= 1;
        }
        Bipolar(v)
    }

    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Element-wise multiply. Self-inverse: `bind(bind(a, b), b) == a`.
    pub fn bind(&self, other: &Bipolar) -> Bipolar {
        assert_eq!(self.dim(), other.dim());
        Bipolar(self.0.iter().zip(&other.0).map(|(a, b)| a * b).collect())
    }

    /// Right cyclic shift by `shifts` (matches `torchhd.permute(x, shifts=k)`).
    pub fn permute(&self, shifts: usize) -> Bipolar {
        let n = self.dim();
        if n == 0 {
            return self.clone();
        }
        let k = shifts % n;
        let mut out = vec![0i8; n];
        for (i, &x) in self.0.iter().enumerate() {
            out[(i + k) % n] = x;
        }
        Bipolar(out)
    }

    pub fn to_bundle(&self) -> Bundle {
        Bundle(self.0.iter().map(|&x| i32::from(x)).collect())
    }
}

impl Bundle {
    pub fn zeros(dim: usize) -> Self {
        Bundle(vec![0; dim])
    }

    pub fn dim(&self) -> usize {
        self.0.len()
    }

    pub fn add(&mut self, other: &Bundle) {
        assert_eq!(self.dim(), other.dim());
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += b;
        }
    }

    pub fn sub(&mut self, other: &Bundle) {
        assert_eq!(self.dim(), other.dim());
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a -= b;
        }
    }

    pub fn permute(&self, shifts: usize) -> Bundle {
        let n = self.dim();
        if n == 0 {
            return self.clone();
        }
        let k = shifts % n;
        let mut out = vec![0i32; n];
        for (i, &x) in self.0.iter().enumerate() {
            out[(i + k) % n] = x;
        }
        Bundle(out)
    }

    /// Bind a bundle with a bipolar vector (element-wise multiply).
    pub fn bind(&self, other: &Bipolar) -> Bundle {
        assert_eq!(self.dim(), other.dim());
        Bundle(
            self.0
                .iter()
                .zip(&other.0)
                .map(|(&a, &b)| a * i32::from(b))
                .collect(),
        )
    }

    pub fn dot(&self, other: &Bundle) -> i64 {
        assert_eq!(self.dim(), other.dim());
        self.0
            .iter()
            .zip(&other.0)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum()
    }

    /// Cosine similarity; returns 0.0 if either vector is all zeros.
    pub fn cosine(&self, other: &Bundle) -> f64 {
        let na = (self.dot(self) as f64).sqrt();
        let nb = (other.dot(other) as f64).sqrt();
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            self.dot(other) as f64 / (na * nb)
        }
    }
}

/// Sum a sequence of bundles (unthresholded).
pub fn bundle<'a>(items: impl IntoIterator<Item = &'a Bundle>, dim: usize) -> Bundle {
    let mut out = Bundle::zeros(dim);
    for b in items {
        out.add(b);
    }
    out
}

/// Deterministic codebook: roles and values are random symbols keyed by seed.
#[derive(Clone, Debug)]
pub struct Encoder {
    pub seed: u64,
    pub dim: usize,
}

impl Encoder {
    pub fn new(seed: u64, dim: usize) -> Self {
        Self { seed, dim }
    }

    pub fn role(&self, key: &str) -> Bipolar {
        Bipolar::symbol(self.seed, "role", key, self.dim)
    }

    /// Values are lower-cased with spaces replaced by underscores; synonyms are NOT merged.
    pub fn value(&self, value: &str) -> Bipolar {
        let norm = value.to_lowercase().replace(' ', "_");
        Bipolar::symbol(self.seed, "value", &norm, self.dim)
    }

    pub fn fact(&self, key: &str, value: &str) -> Bundle {
        self.role(key).bind(&self.value(value)).to_bundle()
    }

    /// Node = unthresholded sum of its facts.
    pub fn node<'a>(&self, props: impl IntoIterator<Item = (&'a str, &'a str)>) -> Bundle {
        let facts: Vec<Bundle> = props.into_iter().map(|(k, v)| self.fact(k, v)).collect();
        bundle(facts.iter(), self.dim)
    }

    /// Length-one path: source at offset 0, relationship at 1, target at 2.
    pub fn edge(&self, source: &Bundle, relationship: &Bundle, target: &Bundle) -> Bundle {
        let mut out = source.clone();
        out.add(&relationship.permute(1));
        out.add(&target.permute(2));
        out
    }

    /// Two-edge path from two stored edges that share a middle node (subtract it once).
    /// Exact for unthresholded sums.
    pub fn compose_edges(&self, first: &Bundle, second: &Bundle, shared: &Bundle) -> Bundle {
        let mut out = first.clone();
        out.add(&second.permute(2));
        out.sub(&shared.permute(2));
        out
    }

    /// Direct five-position path encoding: node, edge, node, edge, node at offsets 0..4.
    pub fn path(&self, nodes: [&Bundle; 3], edges: [&Bundle; 2]) -> Bundle {
        let mut out = nodes[0].clone();
        out.add(&edges[0].permute(1));
        out.add(&nodes[1].permute(2));
        out.add(&edges[1].permute(3));
        out.add(&nodes[2].permute(4));
        out
    }
}

/// Packed binary hypervector (BSC style): bit set means +1, bit clear means -1.
/// Binding is XOR; similarity is Hamming-based. `dim` must be a multiple of 64.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binary {
    pub words: Vec<u64>,
    pub dim: usize,
}

impl Binary {
    /// Threshold a bundle at zero (ties become +1, a deterministic choice).
    pub fn from_bundle(b: &Bundle) -> Self {
        assert_eq!(b.dim() % 64, 0, "dim must be a multiple of 64");
        let mut words = vec![0u64; b.dim() / 64];
        for (i, &x) in b.0.iter().enumerate() {
            if x >= 0 {
                words[i / 64] |= 1u64 << (i % 64);
            }
        }
        Binary {
            words,
            dim: b.dim(),
        }
    }

    pub fn from_bipolar(v: &Bipolar) -> Self {
        Self::from_bundle(&v.to_bundle())
    }

    /// Sign bits of a real slice (ties become +1). Hamming distance between sign codes of real
    /// vectors approximates their angle (SimHash), so this serves as a first-stage filter for
    /// real-valued or complex records. `signs.len()` must be a multiple of 64.
    pub fn from_signs(signs: &[f32]) -> Self {
        assert_eq!(signs.len() % 64, 0, "length must be a multiple of 64");
        let mut words = vec![0u64; signs.len() / 64];
        for (i, &x) in signs.iter().enumerate() {
            if x >= 0.0 {
                words[i / 64] |= 1u64 << (i % 64);
            }
        }
        Binary {
            words,
            dim: signs.len(),
        }
    }

    /// XOR is the binary analogue of bipolar multiply (+1 = bit set).
    pub fn bind(&self, other: &Binary) -> Binary {
        assert_eq!(self.dim, other.dim);
        Binary {
            // bipolar product is +1 when the signs agree, i.e. when bits are equal: XNOR
            words: self
                .words
                .iter()
                .zip(&other.words)
                .map(|(a, b)| !(a ^ b))
                .collect(),
            dim: self.dim,
        }
    }

    pub fn hamming(&self, other: &Binary) -> u32 {
        assert_eq!(
            self.dim, other.dim,
            "Hamming distance needs equal dimensions"
        );
        self.words
            .iter()
            .zip(&other.words)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum()
    }

    /// Cosine-equivalent similarity for bipolar vectors: 1 - 2 * hamming / dim.
    pub fn similarity(&self, other: &Binary) -> f64 {
        1.0 - 2.0 * f64::from(self.hamming(other)) / self.dim as f64
    }

    /// Right cyclic shift by `shifts` positions (same convention as `Bipolar::permute`).
    pub fn permute(&self, shifts: usize) -> Binary {
        let n = self.dim;
        if n == 0 {
            return self.clone();
        }
        let k = shifts % n;
        let mut out = vec![0u64; self.words.len()];
        for i in 0..n {
            if (self.words[i / 64] >> (i % 64)) & 1 == 1 {
                let j = (i + k) % n;
                out[j / 64] |= 1u64 << (j % 64);
            }
        }
        Binary { words: out, dim: n }
    }
}

#[cfg(test)]
mod binary_tests {
    use super::*;

    #[test]
    fn xnor_bind_matches_bipolar_multiply() {
        let a = Bipolar::symbol(1, "v", "a", 1024);
        let b = Bipolar::symbol(1, "v", "b", 1024);
        let bin = Binary::from_bipolar(&a).bind(&Binary::from_bipolar(&b));
        assert_eq!(bin, Binary::from_bipolar(&a.bind(&b)));
    }

    #[test]
    fn similarity_equals_bipolar_cosine() {
        let a = Bipolar::symbol(2, "v", "a", 1024);
        let b = Bipolar::symbol(2, "v", "b", 1024);
        let cos = a.to_bundle().cosine(&b.to_bundle());
        let sim = Binary::from_bipolar(&a).similarity(&Binary::from_bipolar(&b));
        assert!((cos - sim).abs() < 1e-12, "cos={cos} sim={sim}");
    }

    #[test]
    fn permute_matches_bipolar_permute() {
        let a = Bipolar::symbol(3, "v", "a", 1024);
        for k in [0usize, 1, 63, 64, 65, 1023, 1024, 2051] {
            assert_eq!(
                Binary::from_bipolar(&a).permute(k),
                Binary::from_bipolar(&a.permute(k)),
                "shift {k}"
            );
        }
    }

    #[test]
    fn thresholding_a_bundle_keeps_member_similarity() {
        let enc = Encoder::new(9, 4096);
        let n = enc.node([("a", "1"), ("b", "2"), ("c", "3")]);
        let member = Binary::from_bipolar(&enc.role("a").bind(&enc.value("1")));
        let other = Binary::from_bipolar(&enc.role("a").bind(&enc.value("9")));
        let nb = Binary::from_bundle(&n);
        assert!(nb.similarity(&member) > 0.3);
        assert!(nb.similarity(&other).abs() < 0.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = DEFAULT_DIM;

    #[test]
    #[should_panic(expected = "equal dimensions")]
    fn hamming_rejects_mismatched_dimensions() {
        let a = Binary::from_signs(&[1.0; 64]);
        let b = Binary::from_signs(&[1.0; 128]);
        a.hamming(&b);
    }

    #[test]
    fn permute_on_empty_vectors_is_a_noop() {
        assert_eq!(Bipolar(vec![]).permute(5).dim(), 0);
        assert_eq!(Bundle(vec![]).permute(5).dim(), 0);
    }

    #[test]
    fn permute_round_trips_and_bind_is_self_inverse() {
        let a = Bipolar::symbol(1, "n", "a", D);
        let b = Bipolar::symbol(1, "n", "b", D);
        assert_eq!(a.permute(7).permute(D - 7), a);
        assert_eq!(a.bind(&b).bind(&b), a);
        let (ba, bb) = (Binary::from_bipolar(&a), Binary::from_bipolar(&b));
        assert_eq!(ba.permute(7).permute(D - 7), ba);
        assert_eq!(ba.bind(&bb).bind(&bb), ba);
    }

    #[test]
    fn symbols_are_deterministic_and_distinct() {
        let a1 = Bipolar::symbol(1, "role", "hair", D);
        let a2 = Bipolar::symbol(1, "role", "hair", D);
        let b = Bipolar::symbol(1, "role", "eyes", D);
        let c = Bipolar::symbol(2, "role", "hair", D);
        assert_eq!(a1, a2);
        assert_ne!(a1, b);
        assert_ne!(a1, c);
        assert!(a1.0.iter().all(|&x| x == 1 || x == -1));
    }

    #[test]
    fn separator_prevents_concatenation_collisions() {
        let a = Bipolar::symbol(1, "ab", "c", 256);
        let b = Bipolar::symbol(1, "a", "bc", 256);
        assert_ne!(a, b);
    }

    #[test]
    fn unrelated_symbols_are_nearly_orthogonal() {
        let a = Bipolar::symbol(7, "value", "x", D).to_bundle();
        let b = Bipolar::symbol(7, "value", "y", D).to_bundle();
        // std of cosine is about 1/sqrt(D) = 0.0156; 5 sigma bound
        assert!(a.cosine(&b).abs() < 0.08, "cos = {}", a.cosine(&b));
        assert!((a.cosine(&a) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bind_is_self_inverse() {
        let r = Bipolar::symbol(3, "role", "color", D);
        let v = Bipolar::symbol(3, "value", "blue", D);
        assert_eq!(r.bind(&v).bind(&r), v);
    }

    #[test]
    fn permute_roundtrip_and_orthogonality() {
        let a = Bipolar::symbol(3, "value", "x", D);
        assert_eq!(a.permute(D), a);
        assert_eq!(a.permute(1).permute(D - 1), a);
        assert!(a.to_bundle().cosine(&a.permute(1).to_bundle()).abs() < 0.08);
    }

    #[test]
    fn shared_fact_scores_about_one_over_n() {
        let enc = Encoder::new(2026, D);
        let a = enc.node([("a", "1"), ("b", "2"), ("c", "3"), ("d", "4"), ("e", "5")]);
        let b = enc.node([("a", "1"), ("b", "9"), ("c", "8"), ("d", "7"), ("e", "6")]);
        let cos = a.cosine(&b);
        assert!((cos - 0.2).abs() < 0.08, "cos = {cos}"); // one of five facts shared
    }

    #[test]
    fn value_normalisation_matches_baseline() {
        let enc = Encoder::new(1, 512);
        assert_eq!(enc.value("Dong Ding"), enc.value("dong_ding"));
        assert_ne!(enc.value("black"), enc.value("dark"));
    }

    #[test]
    fn compose_edges_equals_direct_path_encoding() {
        // The Python baseline claims query-time composition is exact for unthresholded sums.
        let enc = Encoder::new(2026, 1024);
        let n1 = enc.node([("name", "ada")]);
        let n2 = enc.node([("name", "bo")]);
        let n3 = enc.node([("name", "cy")]);
        let r1 = enc.fact("rel", "mentors");
        let r2 = enc.fact("rel", "works_at");
        let e1 = enc.edge(&n1, &r1, &n2);
        let e2 = enc.edge(&n2, &r2, &n3);
        let composed = enc.compose_edges(&e1, &e2, &n2);
        let direct = enc.path([&n1, &n2, &n3], [&r1, &r2]);
        assert_eq!(composed, direct);
    }

    #[test]
    fn role_probe_recovers_value_with_crosstalk() {
        let enc = Encoder::new(5, D);
        let node = enc.node([("hair", "black"), ("eyes", "brown"), ("age", "34")]);
        let probe = node.bind(&enc.role("hair"));
        let hit = probe.cosine(&enc.value("black").to_bundle());
        let miss = probe.cosine(&enc.value("blonde").to_bundle());
        assert!(hit > 0.45 && miss.abs() < 0.1, "hit={hit} miss={miss}");
    }
}
