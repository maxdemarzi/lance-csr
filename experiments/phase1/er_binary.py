"""Two-stage retrieval on entity resolution: binary (sign) Hamming scan for top-K candidates, then exact
IDF-weighted bundle cosine re-rank. Reports recall@1 of: full float scan, binary scan only, and two-stage for K."""
import sys

import numpy as np

import er_eval as ev
import er_hybrid as hy


def bundles(lfacts, rfacts, dim, seed):
    cb = ev.MapCodebook(dim, seed)
    w = hy.idf_weights(lfacts, rfacts)

    def enc(facts):
        out = np.zeros((len(facts), dim), dtype=np.float32)
        for i, s in enumerate(facts):
            for role, tok in s:
                out[i] += w[(role, tok)] * cb.fact(role, tok)
        return out

    return enc(lfacts), enc(rfacts)


def main(name):
    lfacts, rfacts, truth, _, _ = ev.load(name)
    print(f"\n== {name}")
    for dim in (1024, 4096, 10000):
        rs = {k: [] for k in ("float", "binary", "2stage K=10", "2stage K=50")}
        for seed in (0, 1, 2):
            L, R = bundles(lfacts, rfacts, dim, seed)
            Ln = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
            Rn = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)
            full = Ln @ Rn.T
            Lb, Rb = np.where(L >= 0, 1.0, -1.0).astype(np.float32), np.where(R >= 0, 1.0, -1.0).astype(np.float32)
            binsim = Lb @ Rb.T  # = D - 2*hamming
            rs["float"].append(ev.summarize(ev.ranks_from_sim(full, truth))["r1"])
            rs["binary"].append(ev.summarize(ev.ranks_from_sim(binsim, truth))["r1"])
            for K in (10, 50):
                two = np.full_like(full, -np.inf)
                top = np.argpartition(-binsim, K, axis=1)[:, :K]
                rows = np.arange(len(L))[:, None]
                two[rows, top] = full[rows, top]
                rs[f"2stage K={K}"].append(ev.summarize(ev.ranks_from_sim(two, truth))["r1"])
        print(f"D={dim:<6}", {k: round(float(np.mean(v)), 4) for k, v in rs.items()})


if __name__ == "__main__":
    for n in sys.argv[1:] or ["Abt-Buy", "DBLP-ACM"]:
        main(n)
