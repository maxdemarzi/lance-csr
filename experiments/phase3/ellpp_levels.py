"""Elliptic++ (internal use only): sum-only ridge with level + bound-pair encodings vs the earlier Fourier ridge and boosting, on the deduplicated actor rows
(groups.npz; train steps <= 29, val 30-34, test >= 35; test AP). Statistics A = F'F, B = F'y are accumulated in row chunks, so the model is still sums only.
Variants: own+nb (157 columns); own+nb+tx reduced to the TOP columns by |correlation| with the label on training rows (a training-only choice).
Usage: python ellpp_levels.py"""
import os, time
import numpy as np
from sklearn.metrics import average_precision_score as ap

CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz")
B = int(os.environ.get("BINS", 16)); P = int(os.environ.get("PAIRS", 6000)); M = int(os.environ.get("BUCKETS", 6144)); TOP = int(os.environ.get("TOP", 200))
t0 = time.perf_counter()
g = np.load(CACHE, allow_pickle=True)
y, step = g["y"].astype(int), g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
print(f"{len(y):,} rows; train {tr.sum():,} val {va.sum():,} test {te.sum():,}", flush=True)

def make(G, seed=0):
    d = G.shape[1]
    qs = np.quantile(G[tr], np.linspace(0, 1, B + 1)[1:-1], axis=0)
    Q = np.empty(G.shape, dtype=np.int8)
    for j in range(d):
        Q[:, j] = np.searchsorted(qs[:, j], G[:, j])
    rng = np.random.default_rng(seed)
    I = rng.integers(0, d, P); J = rng.integers(0, d, P); salt = rng.integers(1, 2**31 - 1, P)
    def enc(rows, pairs=True):
        q = Q[rows]
        n = len(q)
        T = np.zeros((n, d * (B - 1)), dtype=np.float32)
        for lv in range(1, B):
            T[:, (lv - 1)::(B - 1)][:, :d] = (q >= lv)
        T /= np.sqrt(d)
        if not pairs:
            return T
        h = ((q[:, I].astype(np.int64) * B + q[:, J]) * 2654435761 + salt) % (2**31 - 1)
        col = h % M; sgn = np.where((h // M) % 2 == 0, 1.0, -1.0).astype(np.float32)
        F = np.zeros((n, M), dtype=np.float32)
        np.add.at(F, (np.repeat(np.arange(n), P), col.ravel()), sgn.ravel())
        return np.hstack([T, F / np.sqrt(P)])
    return enc

def run(G, name, pairs):
    enc = make(G)
    idx = np.where(tr)[0]
    w_pos, w_neg = 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean())
    A = None
    for s in range(0, len(idx), 15000):
        r = idx[s:s + 15000]; F = enc(r, pairs)
        w = np.where(y[r] == 1, w_pos, w_neg).astype(np.float32)
        if A is None:
            A = np.zeros((F.shape[1],) * 2, dtype=np.float32); Bv = np.zeros(F.shape[1], dtype=np.float32)
        A += (F * w[:, None]).T @ F; Bv += (F * w[:, None]).T @ (2.0 * y[r] - 1)
    def score(rows, c):
        out = np.empty(len(rows), dtype=np.float32)
        for s in range(0, len(rows), 15000):
            out[s:s + 15000] = enc(rows[s:s + 15000], pairs) @ c
        return out
    best = None
    vrows, trows = np.where(va)[0], np.where(te)[0]
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        c = np.linalg.solve(A + lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0], dtype=np.float32), Bv)
        v = ap(y[va], score(vrows, c))
        if best is None or v > best[0]:
            best = (v, lam, ap(y[te], score(trows, c)))
    print(f"  {name:<34} {'level+pair' if pairs else 'level     '} features {A.shape[0]:>6}: val AP {best[0]:.3f} test AP {best[2]:.3f} (lam {best[1]}) ({time.perf_counter()-t0:.0f}s)", flush=True)

Gnb = np.hstack([g["own"], g["nb"]]).astype(np.float32)
for pairs in (False, True):
    run(Gnb, "own+nb (157 cols)", pairs)
Gall = np.hstack([g["own"], g["nb"], g["tx"]]).astype(np.float32)
cor = np.abs([np.corrcoef(Gall[tr, j], y[tr])[0, 1] if Gall[tr, j].std() > 0 else 0 for j in range(Gall.shape[1])])
Gtop = Gall[:, np.argsort(-np.nan_to_num(cor))[:TOP]]
for pairs in (False, True):
    run(Gtop, f"own+nb+tx top {TOP} by |corr|", pairs)
print(f"total {time.perf_counter()-t0:.0f}s")
