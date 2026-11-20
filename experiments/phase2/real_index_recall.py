"""Two-stage index recall on REAL (clustered) feature vectors: AMLworld HI-Medium accounts (synthetic transactions, but the
feature distribution is far from uniform: heavy ties and dense clusters, unlike the random planted records of the earlier scale tests).

Each of the 2,077,023 accounts is encoded as a joint-RBF FPE vector (10 rank-transformed log features, D complex dims, sigma 0.5).
All own vectors have unit-magnitude entries, so cosine = dot / D. Queries are random accounts (the query itself is excluded).
Ground truth = exact top-10 neighbours by cosine over all accounts. Two-stage = Hamming (sign-code) top-K candidates, then exact
re-rank. Reported per K: recall of the exact top-1 (tie-tolerant: the best re-ranked candidate's cosine is within 0.01 of the exact
best), and overlap@10 with the exact top-10. Also reports the fraction of queries whose exact top-1 has cosine >= 0.99 to the
query (near duplicates), since such queries are easy.
"""
import sys
import time

import numpy as np
import polars as pl
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

D = int(sys.argv[1]) if len(sys.argv) > 1 else 256
SIGMA = 0.5
Q = 100


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    X, _ = aa.own_features(df, n)
    del df
    Z = np.log1p(np.abs(X))
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((Z.shape[1], D)).astype(np.float32)
    # real features [cos, sin] so that dot / D is the cosine
    F = np.empty((n, 2 * D), dtype=np.float32)
    chunk = 200_000
    for i in range(0, n, chunk):
        ph = (Z[i : i + chunk] @ theta) * SIGMA
        F[i : i + chunk, :D] = np.cos(ph)
        F[i : i + chunk, D:] = np.sin(ph)
    VARIANT = sys.argv[2] if len(sys.argv) > 2 else "raw"  # raw | centered | rotated
    if VARIANT == "raw":
        S = np.where(F >= 0, 1.0, -1.0).astype(np.float32)  # sign codes as +-1 floats; dot = (bits - 2*Hamming), no int8 overflow
    else:
        mu = np.median(F, axis=0, keepdims=True) if VARIANT == "median" else F.mean(axis=0, keepdims=True)
        G = F - mu
        if VARIANT == "rotated":
            Rm, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((2 * D, 2 * D)))
            G = (G @ Rm.astype(np.float32)).astype(np.float32)
        S = np.where(G >= 0, 1.0, -1.0).astype(np.float32)
        del G
    print(f"{n:,} accounts encoded, D={D} complex ({2*D} real); {time.perf_counter()-t0:.0f}s", flush=True)

    qs = rng.choice(n, size=Q, replace=False)
    res = {k: [[], []] for k in (10, 50, 200, 1000)}
    near_dup = 0
    t_exact = t_two = 0.0
    for q in qs:
        t = time.perf_counter()
        cos = (F @ F[q]) / D
        cos[q] = -2
        top10 = np.argpartition(-cos, 10)[:10]
        top10 = top10[np.argsort(-cos[top10])]
        best = cos[top10[0]]
        t_exact += time.perf_counter() - t
        near_dup += int(best >= 0.99)
        t = time.perf_counter()
        ham = S @ S[q]  # larger = smaller Hamming distance
        t_two += time.perf_counter() - t
        for k in res:
            cand = np.argpartition(-ham, k)[:k]
            cand = cand[cand != q]
            c = cos[cand]
            ok1 = c.max() >= best - 0.01
            ov = len(set(cand[np.argsort(-c)[:10]].tolist()) & set(top10.tolist())) / 10
            res[k][0].append(ok1)
            res[k][1].append(ov)
    print(f"variant: {VARIANT}")
    print(f"queries {Q}; exact top-1 is a near duplicate (cos >= 0.99) for {near_dup} of them")
    print(f"{'K':>6} {'top-1 recall':>13} {'overlap@10':>11}")
    for k, (a, b) in res.items():
        print(f"{k:>6} {np.mean(a):>13.2f} {np.mean(b):>11.2f}")


if __name__ == "__main__":
    main()
