"""T-Social gap investigation (my boosting 92.7 AUPRC vs published XGB-Graph 97.3 / RF-Graph 97.6, fully supervised): try aggregations beyond the mean.
Variants on fully supervised mask 0 (and mask 1 for the best): base (own + 1-hop mean + 2-hop mean, 30 columns), +log degree, +1-hop max, +1-hop sum, all of these, and a bigger boosting config on the richest set.
Env VAR=comma list of variants to run."""
import os, time, numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
import gad_fraud as g

t0 = time.perf_counter()
d = np.load(os.path.join(g.D, "npz", "tsocial.npz"))
X = d["feature"].astype(np.float32); y = d["label"].astype(int); n = len(y)
A = sparse.csr_matrix((np.ones(len(d["src"]), dtype=np.float32), (d["src"], d["dst"])), shape=(n, n))
A = A.maximum(A.T).tocsr(); A.setdiag(0); A.eliminate_zeros()
deg = np.diff(A.indptr)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
P = g.rn(A).astype(np.float32)
m1 = (P @ X).astype(np.float32); m2 = (P @ m1).astype(np.float32)
s1 = (A @ X).astype(np.float32)
mx = np.zeros_like(X); mn = np.zeros_like(X)
ip = A.indptr[:-1].clip(max=len(A.indices) - 1)
for f in range(X.shape[1]):
    v = X[A.indices, f]
    mx[:, f] = np.where(deg > 0, np.maximum.reduceat(v, ip), 0)
    mn[:, f] = np.where(deg > 0, np.minimum.reduceat(v, ip), 0)
ld = np.log1p(deg)[:, None].astype(np.float32)
sq = np.sqrt(np.maximum((P @ (X * X)) - m1 * m1, 0)).astype(np.float32)
print(f"features built ({time.perf_counter()-t0:.0f}s); degree mean {deg.mean():.1f}, max {deg.max()}", flush=True)
blocks = {"base": [X, m1, m2], "+deg": [X, m1, m2, ld], "+max": [X, m1, m2, mx], "+sum+deg": [X, m1, m2, s1, ld], "+std": [X, m1, m2, sq], "all": [X, m1, m2, mx, mn, s1, sq, ld]}
want = os.environ.get("VAR", "base,+deg,+max,+sum+deg,+std,all").split(",")
masks = {k: d[k] for k in ("train_masks", "val_masks", "test_masks")}
BIG = [(0.1, 127, 100, 1.0, 500)]

def boost(Gtr, ytr, Gva, yva, Gte, big=False):
    fits = []
    for lr, lv, msl, l2, it in (BIG if big else g.CONFIGS):
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Gtr, ytr)
        fits.append((ap(yva, gb.decision_function(Gva)), gb))
    return max(fits, key=lambda f: f[0])[1].decision_function(Gte)

c = int(os.environ.get("MASK", 0))
tr, va, te = [np.where(masks[k][:, c] == 1)[0] for k in ("train_masks", "val_masks", "test_masks")]
for vn in want:
    big = vn.endswith("!big")
    G = np.hstack(blocks[vn.replace("!big", "")])
    s = boost(G[tr], y[tr], G[va], y[va], G[te], big)
    print(f"  tsocial full mask {c} {vn:<10} {G.shape[1]:>3} in | boosting AUROC {100*auc(y[te], s):.1f} AUPRC {100*ap(y[te], s):.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
