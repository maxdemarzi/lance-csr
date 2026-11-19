//! Fractional power encoding (FPE) for continuous values in an FHRR (unit-phasor) space.
//!
//! `value(x) = exp(i * sigma * theta * x)` with `theta ~ N(0, 1)` per dimension, so the normalised
//! inner product of two encoded values approximates the RBF kernel `exp(-sigma^2 (x - y)^2 / 2)`:
//! nearby values are similar and nothing is quantised. A role-bound fact is the element-wise product
//! with a random role phasor. Sums of facts (records) and means of records (neighbourhoods) stay in the
//! same space. On the AMLworld account task this replaced rank-bucketed random codes and roughly tripled
//! the linear-readout average precision (see `HYPERVECTOR_PLAN.md`).

use std::f32::consts::PI;

/// A complex vector stored as separate real and imaginary parts.
#[derive(Clone, Debug, PartialEq)]
pub struct CVec {
    pub re: Vec<f32>,
    pub im: Vec<f32>,
}

impl CVec {
    pub fn zeros(dim: usize) -> Self {
        CVec {
            re: vec![0.0; dim],
            im: vec![0.0; dim],
        }
    }

    pub fn dim(&self) -> usize {
        self.re.len()
    }

    /// `self += scale * other`
    pub fn add_scaled(&mut self, other: &CVec, scale: f32) {
        assert_eq!(self.dim(), other.dim());
        for i in 0..self.dim() {
            self.re[i] += scale * other.re[i];
            self.im[i] += scale * other.im[i];
        }
    }

    /// Element-wise complex multiply (binding).
    pub fn bind(&self, other: &CVec) -> CVec {
        assert_eq!(self.dim(), other.dim());
        let mut out = CVec::zeros(self.dim());
        for i in 0..self.dim() {
            out.re[i] = self.re[i] * other.re[i] - self.im[i] * other.im[i];
            out.im[i] = self.re[i] * other.im[i] + self.im[i] * other.re[i];
        }
        out
    }

    /// Real part of the Hermitian inner product, `Re <self, other>`.
    pub fn dot(&self, other: &CVec) -> f64 {
        assert_eq!(self.dim(), other.dim());
        let mut s = 0.0f64;
        for i in 0..self.dim() {
            s += f64::from(self.re[i] * other.re[i] + self.im[i] * other.im[i]);
        }
        s
    }

    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Cosine similarity (real part); 0.0 if either vector is zero.
    pub fn cosine(&self, other: &CVec) -> f64 {
        let d = self.norm() * other.norm();
        if d == 0.0 {
            0.0
        } else {
            self.dot(other) / d
        }
    }

    /// Real feature vector `[re..., im...]`, for feeding a linear or tree readout.
    pub fn to_real_features(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(2 * self.dim());
        v.extend_from_slice(&self.re);
        v.extend_from_slice(&self.im);
        v
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit_f32(state: &mut u64) -> f32 {
    // 24 random bits mapped into (0, 1]
    (((splitmix64(state) >> 40) as f32) + 1.0) / 16_777_216.0
}

fn gaussian(state: &mut u64) -> f32 {
    let (u1, u2) = (unit_f32(state), unit_f32(state));
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn hash(seed: u64, role: &str, salt: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed.rotate_left(17) ^ salt.rotate_left(41);
    for b in role.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let mut s = h;
    splitmix64(&mut s)
}

/// Per-role phase and frequency tables, derived deterministically from `(seed, role)`.
#[derive(Clone, Debug)]
pub struct Fpe {
    pub dim: usize,
    pub seed: u64,
    /// Kernel bandwidth parameter: inner products approximate `exp(-sigma^2 d^2 / 2)`.
    pub sigma: f32,
}

impl Fpe {
    pub fn new(dim: usize, seed: u64, sigma: f32) -> Self {
        Self { dim, seed, sigma }
    }

    fn role_phasor(&self, role: &str) -> CVec {
        let mut st = hash(self.seed, role, 1);
        let mut out = CVec::zeros(self.dim);
        for i in 0..self.dim {
            let a = 2.0 * PI * unit_f32(&mut st);
            out.re[i] = a.cos();
            out.im[i] = a.sin();
        }
        out
    }

    fn thetas(&self, role: &str) -> Vec<f32> {
        let mut st = hash(self.seed, role, 2);
        (0..self.dim).map(|_| gaussian(&mut st)).collect()
    }

    /// Encode `x` (use standardised values so one `sigma` suits every role) without a role.
    pub fn value(&self, role: &str, x: f32) -> CVec {
        let th = self.thetas(role);
        let mut out = CVec::zeros(self.dim);
        for (i, t) in th.iter().enumerate() {
            let a = self.sigma * t * x;
            out.re[i] = a.cos();
            out.im[i] = a.sin();
        }
        out
    }

    /// Role-bound fact: `role_phasor(role) * value(role, x)`.
    pub fn fact(&self, role: &str, x: f32) -> CVec {
        self.role_phasor(role).bind(&self.value(role, x))
    }

    /// Own-feature record: normalised sum of role-bound facts.
    pub fn record<'a>(&self, feats: impl IntoIterator<Item = (&'a str, f32)>) -> CVec {
        let mut acc = CVec::zeros(self.dim);
        let mut n = 0.0f32;
        for (role, x) in feats {
            acc.add_scaled(&self.fact(role, x), 1.0);
            n += 1.0;
        }
        if n > 0.0 {
            let s = 1.0 / n.sqrt();
            for i in 0..self.dim {
                acc.re[i] *= s;
                acc.im[i] *= s;
            }
        }
        acc
    }

    /// Joint record: bind the value phasors of all roles into one phasor,
    /// `exp(i * sum_r sigma * theta_r * x_r)`. Inner products approximate the joint RBF kernel
    /// `prod_r exp(-sigma^2 (x_r - y_r)^2 / 2)`, so features interact (the additive `record` has no
    /// interactions). On the AMLworld account task this beat the additive record (see the plan).
    pub fn joint<'a>(&self, feats: impl IntoIterator<Item = (&'a str, f32)>) -> CVec {
        let mut phase = vec![0.0f32; self.dim];
        for (role, x) in feats {
            for (p, t) in phase.iter_mut().zip(self.thetas(role)) {
                *p += self.sigma * t * x;
            }
        }
        let mut out = CVec::zeros(self.dim);
        for (i, p) in phase.iter().enumerate() {
            out.re[i] = p.cos();
            out.im[i] = p.sin();
        }
        out
    }

    /// Mean of a set of records, a kernel mean embedding of the neighbours' feature distribution.
    pub fn mean(&self, items: &[CVec]) -> CVec {
        let mut acc = CVec::zeros(self.dim);
        if items.is_empty() {
            return acc;
        }
        let w = 1.0 / items.len() as f32;
        for it in items {
            acc.add_scaled(it, w);
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 8192;

    #[test]
    fn value_similarity_approximates_the_rbf_kernel() {
        let f = Fpe::new(D, 1, 1.5);
        let a = f.value("amount", 0.0);
        for dx in [0.0f32, 0.2, 0.5, 1.0, 2.0] {
            let b = f.value("amount", dx);
            let got = a.dot(&b) / D as f64;
            let want = f64::from((-(1.5f32 * dx).powi(2) / 2.0).exp());
            assert!((got - want).abs() < 0.04, "dx={dx} got={got} want={want}");
        }
    }

    #[test]
    fn nearby_values_beat_distant_values() {
        let f = Fpe::new(2048, 2, 2.0);
        let x = f.fact("r", 0.0);
        let near = f.fact("r", 0.1);
        let far = f.fact("r", 1.5);
        assert!(x.cosine(&near) > 0.9);
        assert!(x.cosine(&far).abs() < 0.15);
    }

    #[test]
    fn different_roles_are_nearly_orthogonal_even_at_the_same_value() {
        let f = Fpe::new(D, 3, 1.0);
        let a = f.fact("in_sum", 0.7);
        let b = f.fact("out_sum", 0.7);
        assert!(a.cosine(&b).abs() < 0.05, "cos={}", a.cosine(&b));
    }

    #[test]
    fn record_similarity_tracks_feature_similarity() {
        let f = Fpe::new(D, 4, 2.0);
        let base = f.record([("a", 0.0), ("b", 1.0), ("c", -1.0)]);
        let close = f.record([("a", 0.1), ("b", 0.9), ("c", -1.1)]);
        let far = f.record([("a", 2.0), ("b", -1.5), ("c", 1.8)]);
        assert!(base.cosine(&close) > 0.8);
        assert!(base.cosine(&far) < 0.2);
    }

    #[test]
    fn mean_of_records_is_closer_to_its_members_than_to_strangers() {
        let f = Fpe::new(4096, 5, 2.0);
        let members: Vec<CVec> = (0..5)
            .map(|i| f.record([("a", 0.05 * i as f32), ("b", 1.0)]))
            .collect();
        let m = f.mean(&members);
        let stranger = f.record([("a", 2.5), ("b", -2.0)]);
        assert!(m.cosine(&members[2]) > 0.8);
        assert!(m.cosine(&stranger).abs() < 0.15);
    }

    #[test]
    fn joint_record_approximates_the_product_kernel() {
        let f = Fpe::new(D, 6, 0.8);
        let a = f.joint([("a", 0.0), ("b", 0.0), ("c", 0.0)]);
        for (dx, dy, dz) in [
            (0.0f32, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (1.0, -1.0, 0.5),
        ] {
            let b = f.joint([("a", dx), ("b", dy), ("c", dz)]);
            let got = a.dot(&b) / D as f64;
            let sq = f64::from(dx * dx + dy * dy + dz * dz);
            let want = (-f64::from(0.8f32 * 0.8) * sq / 2.0).exp();
            assert!(
                (got - want).abs() < 0.04,
                "d=({dx},{dy},{dz}) got={got} want={want}"
            );
        }
    }

    #[test]
    fn joint_record_captures_interactions_the_additive_record_cannot() {
        // (0, 1) and (1, 0) share both marginals, but the joint kernel treats them as far apart
        let f = Fpe::new(D, 7, 2.0);
        let x = f.joint([("a", 0.0), ("b", 1.0)]);
        let y = f.joint([("a", 1.0), ("b", 0.0)]);
        let same = f.joint([("a", 0.0), ("b", 1.0)]);
        assert!(x.cosine(&same) > 0.999);
        assert!(x.cosine(&y).abs() < 0.1);
    }

    #[test]
    fn deterministic_and_seed_dependent() {
        let a1 = Fpe::new(256, 9, 1.0).fact("r", 0.3);
        let a2 = Fpe::new(256, 9, 1.0).fact("r", 0.3);
        let b = Fpe::new(256, 10, 1.0).fact("r", 0.3);
        assert_eq!(a1, a2);
        assert_ne!(a1, b);
        assert_eq!(a1.to_real_features().len(), 512);
    }
}
