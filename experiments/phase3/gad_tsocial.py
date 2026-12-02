"""GADBench T-Social (5.78M nodes, 76M undirected links, 10 features) with the official masks, columns 0-2 (fully supervised) and 10-12 (semi-supervised), own implementation.
Inputs: own, +1-hop mean, +1+2-hop means (symmetrised, row-normalised, sparse). Models: sum-only Fourier ridge (D=1024, chunked accumulation of A and B), histogram boosting (3 configs by validation AUPRC).
Published (GADBench Table 4, tuned): XGBoost 16.60, RF 41.56, MLP 9.69, XGB-Graph 97.34, RF-Graph 97.63, NA 79.21 (fully supervised AUPRC %)."""
import os, time, numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
import gad_fraud as g

t0 = time.perf_counter()
d = np.load(os.path.join(g.D, "npz", "tsocial.npz"))
X = d["feature"].astype(np.float32); y = d["label"].astype(int)
n = len(y)
A = sparse.csr_matrix((np.ones(len(d["src"]), dtype=np.float32), (d["src"], d["dst"])), shape=(n, n))
A = A.maximum(A.T).tocsr(); A.setdiag(0); A.eliminate_zeros()
print(f"{n:,} nodes, {A.nnz//2:,} undirected links, fraud rate {y.mean():.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
P = g.rn(A).astype(np.float32); del A
nb1 = (P @ X).astype(np.float32); nb2 = (P @ nb1).astype(np.float32); del P
G = np.hstack([X, nb1, nb2]); del nb1, nb2
print(f"features built {G.shape} ({time.perf_counter()-t0:.0f}s)", flush=True)
masks = {k: d[k] for k in ("train_masks", "val_masks", "test_masks")}

def ridge(Gtr, ytr, Gva, yva, Gte, dim=1024, chunk=200000):
    best = None
    for sigma in (0.1, 0.3):
        rng = np.random.default_rng(0)
        W = rng.normal(0, sigma, (Gtr.shape[1], dim)).astype(np.float32); b = rng.uniform(0, 2 * np.pi, dim).astype(np.float32)
        F = lambda M: np.sqrt(2.0 / dim) * np.cos(M @ W + b)
        w1, w0 = 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())
        Am = np.zeros((dim, dim)); Bm = np.zeros(dim)
        for s in range(0, len(Gtr), chunk):
            f = F(Gtr[s:s + chunk]); ww = np.where(ytr[s:s + chunk] == 1, w1, w0)
            Am += (f * ww[:, None]).T @ f; Bm += (f * ww[:, None]).T @ (2.0 * ytr[s:s + chunk] - 1)
        Fva, Fte = F(Gva), None
        for lam in (1e-6, 1e-4, 1e-2):
            c = np.linalg.solve(Am + lam * np.trace(Am) / dim * np.eye(dim), Bm)
            v = ap(yva, Fva @ c)
            if best is None or v > best[0]:
                best = (v, np.concatenate([F(Gte[s:s + chunk]) @ c for s in range(0, len(Gte), chunk)]))
    return best[1]

def boost(Gtr, ytr, Gva, yva, Gte):
    fits = []
    for lr, lv, msl, l2, it in g.CONFIGS:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Gtr, ytr)
        fits.append((ap(yva, gb.decision_function(Gva)), gb))
        print(f"     config {lr},{lv}: val AUPRC {100*fits[-1][0]:.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return max(fits, key=lambda f: f[0])[1].decision_function(Gte)

cols = {"own": slice(0, 10), "own+1+2hop": slice(0, 30)}
for setting, cs in (("semi", [10, 11, 12]), ("full", [0, 1, 2])):
    for vn, sl in cols.items():
        res = {"ridge": [], "boosting": []}
        for c in cs:
            tr, va, te = [np.where(masks[k][:, c] == 1)[0] for k in ("train_masks", "val_masks", "test_masks")]
            Gs = G[:, sl]
            for k, f in (("ridge", ridge), ("boosting", boost)):
                s = f(Gs[tr], y[tr], Gs[va], y[va], Gs[te]); res[k].append((auc(y[te], s), ap(y[te], s)))
            print(f"   {setting} mask {c} {vn}: " + " | ".join(f"{k} AUPRC {100*v[-1][1]:.1f}" for k, v in res.items()) + f" (train {len(tr):,}, test {len(te):,}) ({time.perf_counter()-t0:.0f}s)", flush=True)
        print(f"  tsocial {setting} {vn:<11} | " + " | ".join(f"{k} AUROC {100*np.mean([a for a, _ in v]):.1f} AUPRC {100*np.mean([b for _, b in v]):.1f}" for k, v in res.items()), flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
