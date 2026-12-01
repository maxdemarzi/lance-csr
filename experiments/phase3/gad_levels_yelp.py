"""Can a sum-only (ridge) model close the gap to boosting on the GADBench fraud sets by using HDC-style level + binding encodings instead of random Fourier features?
Encodings of the input G (own + 1-hop + 2-hop neighbour means), all fixed random/quantile maps with a ridge on top (A = F'F, B = F'y: exact federation/deletion kept):
  fourier  random Fourier features (the earlier baseline), D=1024
  level    thermometer levels: each feature quantile-binned to B levels (quantiles from the training rows), unary code (additive, piecewise-constant per feature)
  level+pair  level + P random feature pairs, each pair's (bin_i, bin_j) cell hashed with a random sign into M buckets (HDC binding of two level codes, bundled)
Official GADBench masks, fully supervised splits 0-2, AUPRC %. Usage: python gad_levels.py tolokers tfinance questions
YelpChi / Amazon variant: gad_levels_yelp.py (my 70/10/20 split, 3 seeds, own+rel+2hop inputs)"""
import os, sys, time
import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score as ap
import gad_fraud as g

base = os.path.join(g.D, "npz")
B = int(os.environ.get("BINS", 16)); P = int(os.environ.get("PAIRS", 4000)); M = int(os.environ.get("BUCKETS", 6144))

def bins(G, tr):
    qs = np.quantile(G[tr], np.linspace(0, 1, B + 1)[1:-1], axis=0)  # (B-1, d)
    out = np.empty(G.shape, dtype=np.int16)
    for j in range(G.shape[1]):
        out[:, j] = np.searchsorted(qs[:, j], G[:, j])
    return out

def thermo(Q):
    n, d = Q.shape
    T = np.zeros((n, d * (B - 1)), dtype=np.float32)
    for lv in range(1, B):
        T[:, (lv - 1)::(B - 1)][:, :d] = (Q >= lv)
    return T / np.sqrt(d)

def pairs(Q, seed):
    rng = np.random.default_rng(seed)
    n, d = Q.shape
    I = rng.integers(0, d, P); J = rng.integers(0, d, P)
    salt = rng.integers(1, 2**31 - 1, P)
    h = ((Q[:, I].astype(np.int64) * B + Q[:, J]) * 2654435761 + salt) % (2**31 - 1)
    col = (h % M).astype(np.int64)
    sgn = np.where((h // M) % 2 == 0, 1.0, -1.0).astype(np.float32)
    F = np.zeros((n, M), dtype=np.float32)
    rows = np.repeat(np.arange(n), P)
    np.add.at(F, (rows, col.ravel()), sgn.ravel())
    return F / np.sqrt(P)

def ridge_fit(Ftr, ytr, Fva, yva, Fte, lams=(1e-3, 1e-2, 1e-1, 1.0)):
    w = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())).astype(np.float32)
    A = (Ftr * w[:, None]).T @ Ftr; Bv = (Ftr * w[:, None]).T @ (2.0 * ytr - 1)
    best = None
    for lam in lams:
        c = np.linalg.solve(A + lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0], dtype=np.float32), Bv)
        v = ap(yva, Fva @ c)
        if best is None or v > best[0]:
            best = (v, Fte @ c)
    return best[1]

import scipy.io as sio
from sklearn.model_selection import train_test_split
t0 = time.perf_counter()
for name, (path, rels) in g.SETS.items():
    m = sio.loadmat(os.path.join(g.D, path))
    X = m["features"].toarray() if sparse.issparse(m["features"]) else m["features"]
    X = X.astype(np.float32); y = m["label"].ravel().astype(int)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Ah = m["homo"].tocsr().astype(np.float32); Ah.setdiag(0); Ah.eliminate_zeros()
    nb2 = g.rn(Ah) @ (g.rn(Ah) @ X)
    G = np.hstack([X] + [g.rn(m[r].tocsr().astype(np.float32)) @ X for r in rels] + [nb2]).astype(np.float32)
    lab = np.arange(3305, len(y)) if name == "Amazon" else np.arange(len(y))
    print(f"{name}: {G.shape[1]} input columns ({time.perf_counter()-t0:.0f}s)", flush=True)
    res = {"fourier": [], "level": [], "level+pair": []}
    for seed in range(3):
        tr, rest = train_test_split(lab, train_size=0.7, stratify=y[lab], random_state=seed)
        va, te = train_test_split(rest, train_size=1 / 3, stratify=y[rest], random_state=seed)
        Q = bins(G, tr); T = thermo(Q); Fp = pairs(Q, seed)
        s_ = g.fourier_ridge(G[tr], y[tr], G[va], y[va], G[te]); res["fourier"].append(ap(y[te], s_))
        s_ = ridge_fit(T[tr], y[tr], T[va], y[va], T[te]); res["level"].append(ap(y[te], s_))
        L = np.hstack([T, Fp]); s_ = ridge_fit(L[tr], y[tr], L[va], y[va], L[te]); res["level+pair"].append(ap(y[te], s_))
        print(f"   seed {seed}: " + " | ".join(f"{k} {100*v[-1]:.1f}" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"  {name}: " + " | ".join(f"{k} AUPRC {100*np.mean(v):.1f}" for k, v in res.items()), flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
