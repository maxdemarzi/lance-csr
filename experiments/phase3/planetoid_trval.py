"""Fairness control for the HDGL comparison: HDGL's authors train on train+val nodes (640 / 620 / 560+? labels). Plain 2-hop propagated-feature ridge, standard split,
(a) train only (lambda by val), (b) train+val with the lambda chosen in (a). Usage: python planetoid_trval.py"""
import numpy as np, scipy.sparse as sp
import planetoid_hd as ph
for name in ("cora", "citeseer", "pubmed"):
    X, y, A, tr, va, te = ph.load(name)
    n, k = X.shape[0], y.max() + 1
    rs = np.asarray(X.sum(1)).ravel(); rs[rs == 0] = 1
    Xn = sp.diags(1.0 / rs) @ X
    At = A + sp.eye(n); d = np.asarray(At.sum(1)).ravel(); S = sp.diags(d ** -0.5) @ At @ sp.diags(d ** -0.5)
    F = np.asarray((S @ (S @ Xn)).todense())
    best = None
    for lam in (1e-3, 1e-2, 1e-1, 1, 10, 100):
        Y = np.eye(k)[y[tr]]; G = F[tr].T @ F[tr]
        w = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), F[tr].T @ Y)
        v = ((F[va] @ w).argmax(1) == y[va]).mean()
        if best is None or v > best[0]: best = (v, lam, ((F[te] @ w).argmax(1) == y[te]).mean())
    tv = np.concatenate([tr, va]); Y = np.eye(k)[y[tv]]; G = F[tv].T @ F[tv]
    w = np.linalg.solve(G + best[1] * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), F[tv].T @ Y)
    print(f"{name}: ridge on 2-hop features, train only ({len(tr)} labels) test {100*best[2]:.1f}; train+val ({len(tv)} labels) test {100*((F[te] @ w).argmax(1) == y[te]).mean():.1f}", flush=True)
