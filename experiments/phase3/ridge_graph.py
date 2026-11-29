"""Can the sum-only ridge close the gap to boosting once it gets graph features? (Elliptic++ dedup rows, internal use only)
Inputs own+nb+tx (521). (a) Fourier ridge, D in {1024, 4096}; (b) tree-leaf hybrid: LightGBM (100 trees, 8 leaves, fitted on train) -> one-hot leaves + inputs -> ridge (sums stay exact for a fixed tree set).
Selection by validation AP; test AP over steps >= 35. Usage: python ridge_graph.py"""
import os, time
import numpy as np
import lightgbm as lgb
from scipy import sparse
from suffstat_pp import Fourier, ap, balanced_w, solve, stats
g = np.load(os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz"), allow_pickle=True)
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
G = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
LAMS = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
t0 = time.perf_counter()
for D in (1024, 4096):
    best = None
    for sigma in (0.003, 0.005, 0.01, 0.02):
        fo = Fourier(G.shape[1], D, sigma, 0)
        Ftr, Fva, Fte = fo(G[tr]), fo(G[va]), fo(G[te])
        A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
        v, l = max((ap(y[va], Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
        if best is None or v > best[0]:
            best = (v, sigma, ap(y[te], Fte @ solve(A, b, l)))
    print(f"Fourier ridge D={D}: val {best[0]:.3f} test {best[2]:.3f} sigma {best[1]} ({time.perf_counter()-t0:.0f}s)", flush=True)
m = lgb.LGBMClassifier(n_estimators=100, num_leaves=8, learning_rate=0.1, scale_pos_weight=(1 - y[tr].mean()) / y[tr].mean(), verbose=-1, n_jobs=4).fit(G[tr], y[tr])
print(f"  the 100-tree model itself: test {ap(y[te], m.predict_proba(G[te])[:,1]):.3f}", flush=True)
def leaves(X):
    L = m.predict(X, pred_leaf=True)
    return sparse.csr_matrix((np.ones(L.size, np.float32), (np.repeat(np.arange(len(L)), L.shape[1]), (L + 8 * np.arange(L.shape[1])).ravel())), shape=(len(L), 8 * L.shape[1]))
Ltr, Lva, Lte = (leaves(G[i]) for i in (tr, va, te))
fo = Fourier(G.shape[1], 1024, 0.005, 0)
H = lambda L, X: np.hstack([L.toarray(), fo(X)]).astype(np.float32)
Htr, Hva, Hte = H(Ltr, G[tr]), H(Lva, G[va]), H(Lte, G[te])
A, b = stats(Htr, y[tr], balanced_w(y[tr]))
v, l = max((ap(y[va], Hva @ solve(A, b, l_)), l_) for l_ in LAMS)
print(f"Leaf + Fourier hybrid ridge ({Htr.shape[1]} features): val {v:.3f} test {ap(y[te], Hte @ solve(A, b, l)):.3f} lambda {l} ({time.perf_counter()-t0:.0f}s)")
print("total")
