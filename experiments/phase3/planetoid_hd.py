"""Cora / Citeseer / Pubmed with the Planetoid splits (Yang et al. 2016; 20 labels per class, 500 validation, 1,000 test; accuracy), the setting of HDGL (arXiv 2402.17073, Table 2).
Published (HDGL Table 2, 10 runs): GCN 81.9 / 70.3 / 79.0, GAT 82.8 / 72.0 / 79.1, SGC 79.8 / 68.5 / 75.4, HDGL 79.5 / 70.0 / 76.8, RelHD 78.9 / 69.3 / 69.1.
Ours (10 seeds for the random parts), all trained in one pass with sum-only ridge statistics:
  ridge      linear ridge on row-normalised bag-of-words features
  prop K     same after K steps of symmetric-normalised propagation (SGC-style smoothing)
  hd bundle  random-hyperplane sign codes (D=10,000, +-1) of the features, bundled over self + neighbours (K hops), ridge on the bundle (HDGL-like, my implementation from the abstract, not the authors' code)
  fourier    random Fourier features (D=4,096) of the propagated features, ridge
Ridge penalty by validation accuracy.
"""
import os, pickle, sys, time
import numpy as np
import scipy.sparse as sp

D = os.path.join(os.path.dirname(__file__), "data", "planetoid")


def load(name):
    ld = lambda s: pickle.load(open(os.path.join(D, f"ind.{name}.{s}"), "rb"), encoding="latin1")
    x, y, tx, ty, allx, ally, graph = [ld(s) for s in ["x", "y", "tx", "ty", "allx", "ally", "graph"]]
    ti = np.loadtxt(os.path.join(D, f"ind.{name}.test.index"), dtype=int)
    tr = np.sort(ti)
    if name == "citeseer":
        full = np.arange(tr.min(), tr.max() + 1)
        txe = sp.lil_matrix((len(full), x.shape[1])); txe[tr - tr.min(), :] = tx; tx = txe
        tye = np.zeros((len(full), y.shape[1])); tye[tr - tr.min(), :] = ty; ty = tye
    X = sp.vstack((allx, tx)).tolil(); X[ti, :] = X[tr, :]
    Y = np.vstack((ally, ty)); Y[ti, :] = Y[tr, :]
    n = X.shape[0]
    rows = [i for i, nb in graph.items() for j in nb]
    cols = [j for i, nb in graph.items() for j in nb]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)); A = ((A + A.T) > 0).astype(np.float64); A.setdiag(0); A.eliminate_zeros()
    return X.tocsr().astype(np.float64), Y.argmax(1), A, np.arange(y.shape[0]), np.arange(y.shape[0], y.shape[0] + 500), ti


def ridge_pick(F, y, tr, va, te, k):
    Y = np.eye(k)[y[tr]]
    best = None
    for lam in (1e-3, 1e-2, 1e-1, 1, 10, 100):
        G = F[tr].T @ F[tr]
        w = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), F[tr].T @ Y)
        v = ((F[va] @ w).argmax(1) == y[va]).mean()
        if best is None or v > best[0]:
            best = (v, ((F[te] @ w).argmax(1) == y[te]).mean())
    return best[1]


def main():
    t0 = time.perf_counter()
    for name in ("cora", "citeseer", "pubmed"):
        X, y, A, tr, va, te = load(name)
        n, k = X.shape[0], y.max() + 1
        rs = np.asarray(X.sum(1)).ravel(); rs[rs == 0] = 1
        Xn = sp.diags(1.0 / rs) @ X
        At = A + sp.eye(n); d = np.asarray(At.sum(1)).ravel(); S = sp.diags(d ** -0.5) @ At @ sp.diags(d ** -0.5)
        res = {}
        Pk = {0: Xn}
        for h in (1, 2):
            Pk[h] = S @ Pk[h - 1]
        Xd = {h: np.asarray(Pk[h].todense()) if sp.issparse(Pk[h]) else Pk[h] for h in Pk}
        for h in (0, 1, 2):
            res[f"ridge prop {h}"] = [ridge_pick(Xd[h] if h else np.asarray(Xn.todense()), y, tr, va, te, k)]
        for h in (1, 2):
            r = []
            for seed in range(10):
                rng = np.random.default_rng(seed)
                Dm = 4096
                W = rng.normal(0, 1, (Xd[h].shape[1], Dm)).astype(np.float64) * (np.sqrt(Xd[h].shape[1]) * 0.5 / np.sqrt(max((Xd[h] ** 2).sum(1).mean(), 1e-9)) / np.sqrt(Xd[h].shape[1]))
                b = rng.uniform(0, 2 * np.pi, Dm)
                F = np.sqrt(2.0 / Dm) * np.cos(Xd[h] @ W * 10 + b)
                r.append(ridge_pick(F, y, tr, va, te, k))
            res[f"fourier prop {h}"] = r
        for h in (1, 2):
            r = []
            for seed in range(10):
                rng = np.random.default_rng(seed)
                R = rng.normal(0, 1, (X.shape[1], 10000)).astype(np.float32)
                C = np.sign(Xn @ R); C[C == 0] = 1
                Hh = C.astype(np.float32)
                B = Hh.copy()
                cur = Hh
                for _ in range(h):
                    cur = np.asarray(S @ cur)
                    B = B + cur
                B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
                r.append(ridge_pick(B.astype(np.float64), y, tr, va, te, k))
            res[f"hd bundle {h} hop"] = r
        print(f"{name}: {n:,} nodes, {int(A.nnz // 2):,} links, {k} classes ({time.perf_counter()-t0:.0f}s)", flush=True)
        for kk, v in res.items():
            print(f"  {kk:<18} test acc {100*np.mean(v):.1f} ± {100*np.std(v):.1f}", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
