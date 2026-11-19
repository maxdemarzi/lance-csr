"""Phase 2 candidate: compare VSA algebras on the same entity-resolution task and the same IDF-weighted facts.

All models encode a record as sum_over_facts idf(fact) * bind(role_symbol, token_symbol), then rank by similarity.
  MAP   bipolar real vectors, bind = multiply, bundle = sum, cosine (our baseline).
  BSC   binary spatter code: MAP record thresholded to bits, similarity = agreement (Hamming).
  HRR   real vectors, bind = circular convolution (done in the frequency domain), bundle = sum, cosine.
  FHRR  unit phasors, bind = phase addition (complex multiply), bundle = complex sum, real part of the inner product.
  SBC   sparse block code: D/L blocks of length L, one active slot per block, bind = add slot indices mod L,
        bundle = count sum, cosine.
Dimension is stated in real degrees of freedom: FHRR D=2048 uses 2048 complex numbers (= 4096 floats).
"""
import hashlib
import sys

import numpy as np

import er_eval as ev
import er_hybrid as hy


def rng_for(seed, kind, text):
    h = hashlib.sha256(f"{seed}|{kind}|{text}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


class Spectral:
    """HRR and FHRR share the machinery (bind = product, bundle = sum); only symbol generation differs."""

    def __init__(self, dim, seed, kind):
        self.dim, self.seed, self.kind, self.cache = dim, seed, kind, {}

    def sym(self, k, text):
        key = (k, text)
        if key not in self.cache:
            r = rng_for(self.seed, k, text)
            if self.kind == "fhrr":
                self.cache[key] = np.exp(1j * r.uniform(0, 2 * np.pi, self.dim)).astype(np.complex64)
            else:  # hrr: real gaussian symbol, kept in the frequency domain
                self.cache[key] = np.fft.fft(r.standard_normal(self.dim) / np.sqrt(self.dim)).astype(np.complex64)
        return self.cache[key]

    def encode(self, facts, w):
        out = np.zeros((len(facts), self.dim), dtype=np.complex64)
        for i, s in enumerate(facts):
            for role, tok in s:
                out[i] += w[(role, tok)] * self.sym("role", role) * self.sym("val", tok)
        return out

    def sim(self, L, R):
        def n(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

        return np.real(n(L) @ n(R).conj().T)


class SBC:
    def __init__(self, dim, seed, block=64):
        self.block, self.nb, self.seed, self.cache = block, dim // block, seed, {}

    def sym(self, k, text):
        key = (k, text)
        if key not in self.cache:
            self.cache[key] = rng_for(self.seed, k, text).integers(0, self.block, self.nb)
        return self.cache[key]

    def encode(self, facts, w):
        out = np.zeros((len(facts), self.nb, self.block), dtype=np.float32)
        arange = np.arange(self.nb)
        for i, s in enumerate(facts):
            for role, tok in s:
                idx = (self.sym("role", role) + self.sym("val", tok)) % self.block
                out[i, arange, idx] += w[(role, tok)]
        return out.reshape(len(facts), -1)

    def sim(self, L, R):
        def n(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

        return n(L) @ n(R).T


def map_bsc(dim, seed, lfacts, rfacts, w):
    cb = ev.MapCodebook(dim, seed)

    def enc(facts):
        out = np.zeros((len(facts), dim), dtype=np.float32)
        for i, s in enumerate(facts):
            for role, tok in s:
                out[i] += w[(role, tok)] * cb.fact(role, tok)
        return out

    L, R = enc(lfacts), enc(rfacts)
    nl = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
    nr = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)
    bl, br = np.where(L >= 0, 1.0, -1.0), np.where(R >= 0, 1.0, -1.0)
    return nl @ nr.T, (bl @ br.T).astype(np.float32)


def main(name):
    lfacts, rfacts, truth, _, _ = ev.load(name)
    w = hy.idf_weights(lfacts, rfacts)
    print(f"\n== {name}  (R@1 / MRR, mean of 3 seeds; IDF-weighted role-bound token facts)")
    for dim in (1024, 4096):
        res = {}
        for seed in (0, 1, 2):
            sim_map, sim_bsc = map_bsc(dim, seed, lfacts, rfacts, w)
            runs = {"MAP": sim_map, "BSC (binary)": sim_bsc}
            for kind, dd in (("HRR", dim), ("FHRR", dim // 2), ("SBC", dim)):
                m = SBC(dd, seed) if kind == "SBC" else Spectral(dd, seed, kind.lower())
                runs[f"{kind}" + (f" (D={dd} complex)" if kind == "FHRR" else "")] = m.sim(m.encode(lfacts, w), m.encode(rfacts, w))
            for k, s in runs.items():
                r = ev.summarize(ev.ranks_from_sim(s, truth))
                res.setdefault(k, []).append((r["r1"], r["mrr"]))
        print(f"  D={dim} real degrees of freedom")
        for k, v in res.items():
            a = np.array(v)
            print(f"    {k:<22} R@1 {a[:,0].mean():.4f} (sd {a[:,0].std():.4f})  MRR {a[:,1].mean():.4f}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["Abt-Buy", "DBLP-ACM"]:
        main(n)
