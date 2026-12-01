"""YelpChi follow-up: bigger pair budgets, bound triples, and neighbour std as extra inputs, for the sum-only level+binding ridge.
YelpChi, my 70/10/20 split, 3 seeds, AUPRC %. Variants (env VARIANTS): p16 (16k pairs), p32 (32k pairs), t16 (16k pairs + 16k triples), p16std (16k pairs, inputs + 1-hop neighbour std).
Hashed cells are scattered in chunks with bincount to bound memory."""
import os, time, numpy as np, scipy.io as sio
from scipy import sparse
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import train_test_split
import gad_fraud as g

B = 16
def bins(G, tr):
    qs = np.quantile(G[tr], np.linspace(0, 1, B + 1)[1:-1], axis=0)
    out = np.empty(G.shape, dtype=np.int64)
    for j in range(G.shape[1]):
        out[:, j] = np.searchsorted(qs[:, j], G[:, j])
    return out

def thermo(Q):
    n, d = Q.shape
    T = np.zeros((n, d * (B - 1)), dtype=np.float32)
    for lv in range(1, B):
        T[:, (lv - 1)::(B - 1)][:, :d] = (Q >= lv)
    return T / np.sqrt(d)

def hashed(Q, seed, P, M, order, chunk=1500, rb=6000):
    rng = np.random.default_rng(seed + 17 * order)
    n, d = Q.shape
    idx = [rng.integers(0, d, P) for _ in range(order)]
    salt = rng.integers(1, 2**31 - 1, P)
    F = np.zeros((n, M), dtype=np.float32)
    for r0 in range(0, n, rb):
        r1 = min(n, r0 + rb); Qb = Q[r0:r1]; rows = np.arange(r1 - r0)[:, None] * M
        acc = np.zeros((r1 - r0) * M)
        for s in range(0, P, chunk):
            e = min(P, s + chunk)
            code = np.zeros((r1 - r0, e - s), dtype=np.int64)
            for I in idx:
                code = code * B + Qb[:, I[s:e]]
            h = (code * 2654435761 + salt[s:e]) % (2**31 - 1)
            col = rows + (h % M)
            sg = np.where((h // M) % 2 == 0, 1.0, -1.0)
            acc += np.bincount(col.ravel(), weights=sg.ravel(), minlength=(r1 - r0) * M)
        F[r0:r1] = acc.reshape(r1 - r0, M)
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

t0 = time.perf_counter()
m = sio.loadmat(os.path.join(g.D, "YelpChi/YelpChi.mat"))
rels = ["net_rur", "net_rtr", "net_rsr"]
X = m["features"].toarray() if sparse.issparse(m["features"]) else m["features"]
X = X.astype(np.float32); y = m["label"].ravel().astype(int)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
Ah = m["homo"].tocsr().astype(np.float32); Ah.setdiag(0); Ah.eliminate_zeros()
Pn = g.rn(Ah)
nb2 = Pn @ (Pn @ X)
G = np.hstack([X] + [g.rn(m[r].tocsr().astype(np.float32)) @ X for r in rels] + [nb2]).astype(np.float32)
sd = np.sqrt(np.maximum(Pn @ (X * X) - (Pn @ X) ** 2, 0)).astype(np.float32)
Gs = np.hstack([G, sd])
V = os.environ.get("VARIANTS", "p16,p32,t16,p16std").split(",")
lab = np.arange(len(y))
res = {k: [] for k in V}
for seed in range(3):
    tr, rest = train_test_split(lab, train_size=0.7, stratify=y[lab], random_state=seed)
    va, te = train_test_split(rest, train_size=1 / 3, stratify=y[rest], random_state=seed)
    for k in V:
        GG = Gs if k.endswith("std") else G
        Q = bins(GG, tr); T = thermo(Q)
        if k == "p16b": L = np.hstack([T, hashed(Q, seed, 16000, 16384, 2)])
        elif k == "p32b": L = np.hstack([T, hashed(Q, seed, 32000, 16384, 2)])
        elif k == "p32": L = np.hstack([T, hashed(Q, seed, 32000, 12288, 2)])
        elif k == "t16": L = np.hstack([T, hashed(Q, seed, 16000, 8192, 2), hashed(Q, seed, 16000, 8192, 3)])
        else: L = np.hstack([T, hashed(Q, seed, 16000, 8192, 2)])
        s_ = ridge_fit(L[tr], y[tr], L[va], y[va], L[te]); res[k].append(ap(y[te], s_))
        print(f"  seed {seed} {k}: {100*res[k][-1]:.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        del L
print("YelpChi: " + " | ".join(f"{k} AUPRC {100*np.mean(v):.1f}" for k, v in res.items()))
print(f"total {time.perf_counter()-t0:.0f}s")
