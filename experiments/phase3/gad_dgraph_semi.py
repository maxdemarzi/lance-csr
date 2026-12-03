"""SEMI-SUPERVISED draws on DGraph-Fin (10 draws: 20 fraud + 80 normal train, 20 + 80 validation, test = all other labelled nodes; rng 3407+10*i). Same features and models as gad_dgraph.py. Original docstring: DGraph-Fin (3.70M nodes, 4.30M edges, 17 features; fraud = class 1 vs normal = class 0, classes 2/3 are background nodes that only take part in the graph).
Third-party copy of the official dgraphfin.npz from Hugging Face (dingyiz/fraud_detection_collections), internal use only (DGraph licence is non-commercial; not verified). Official 70/15/15 train/valid/test masks stored in the file.
Inputs: own (missing = -1 kept, plus a missing-count column), +1-hop mean, +1+2-hop means over the symmetrised graph (all nodes, background included), +log degree. Models: sum-only Fourier ridge (D=1024), histogram boosting (3 configs by validation AUPRC).
Published GADBench Table 4 (fully supervised AUPRC %, tuned): MLP 2.69, XGBoost 2.75, XGB-Graph 3.79, RF-Graph 2.15, GCN 3.80, BWGNN 3.97, best (NA) 4.13; base rate 1.3%."""
import os, time, numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
import gad_fraud as g

t0 = time.perf_counter()
d = np.load(os.path.join(os.path.dirname(__file__), "data", "dgraph", "dgraphfin.npz"))
X = d["x"].astype(np.float32); ylab = d["y"].astype(int); E = d["edge_index"]
n = len(ylab)
print({k: d[k].shape for k in d.files}, {c: int((ylab == c).sum()) for c in range(4)}, flush=True)
A = sparse.csr_matrix((np.ones(len(E), dtype=np.float32), (E[:, 0], E[:, 1])), shape=(n, n))
A = A.maximum(A.T).tocsr(); A.setdiag(0); A.eliminate_zeros()
deg = np.asarray(A.sum(1)).ravel()
miss = (X == -1).sum(1, keepdims=True).astype(np.float32)
Xs = X.copy(); Xs[X == -1] = np.nan
mu, sd = np.nanmean(Xs, 0), np.nanstd(Xs, 0) + 1e-6
Z = np.where(X == -1, 0.0, (X - mu) / sd).astype(np.float32)
P = g.rn(A).astype(np.float32)
nb1 = (P @ Z).astype(np.float32); nb2 = (P @ nb1).astype(np.float32)
G = np.hstack([Z, miss, nb1, nb2, np.log1p(deg)[:, None].astype(np.float32)])
print(f"{n:,} nodes, {A.nnz//2:,} links; features {G.shape} ({time.perf_counter()-t0:.0f}s)", flush=True)
y = (ylab == 1).astype(int)
tr, va, te = [d[k][ylab[d[k]] <= 1] for k in ("train_mask", "valid_mask", "test_mask")]  # the masks are node-index arrays
print(f"train {len(tr):,} (fraud {y[tr].mean():.4f}), valid {len(va):,}, test {len(te):,} (fraud {y[te].mean():.4f})", flush=True)
def ridge(Gtr, ytr, Gva, yva, Gte, dim=1024):
    best = None
    for sigma in (0.1, 0.3):
        rng = np.random.default_rng(0)
        W = rng.normal(0, sigma, (Gtr.shape[1], dim)).astype(np.float32); b = rng.uniform(0, 2 * np.pi, dim).astype(np.float32)
        F = lambda M: np.sqrt(2.0 / dim) * np.cos(M @ W + b)
        w = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())).astype(np.float32)
        Am = np.zeros((dim, dim)); Bm = np.zeros(dim)
        for s in range(0, len(Gtr), 200000):
            f = F(Gtr[s:s + 200000]); ww = w[s:s + 200000]
            Am += (f * ww[:, None]).T @ f; Bm += (f * ww[:, None]).T @ (2.0 * ytr[s:s + 200000] - 1)
        Fva, Fte = F(Gva), F(Gte)
        for lam in (1e-6, 1e-4, 1e-2):
            c = np.linalg.solve(Am + lam * np.trace(Am) / dim * np.eye(dim), Bm)
            v = ap(yva, Fva @ c)
            if best is None or v > best[0]:
                best = (v, Fte @ c)
    return best[1]

def boost(Gtr, ytr, Gva, yva, Gte):
    fits = []
    for lr, lv, msl, l2, it in g.CONFIGS:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Gtr, ytr)
        fits.append((ap(yva, gb.decision_function(Gva)), gb))
    return max(fits, key=lambda f: f[0])[1].decision_function(Gte)


variants = {"own": list(range(17)), "own+1+2hop": list(range(17)) + list(range(18, 52)), "own+1+2hop+deg": list(range(53))}
lab = np.concatenate([d[k] for k in ("train_mask", "valid_mask", "test_mask")]); lab = lab[ylab[lab] <= 1]
pos, neg = lab[y[lab] == 1], lab[y[lab] == 0]
res = {vn: {"ridge": [], "boosting": []} for vn in variants}
for i in range(10):
    rng = np.random.default_rng(3407 + 10 * i)
    pp, nn = rng.permutation(pos), rng.permutation(neg)
    tr = np.concatenate([pp[:20], nn[:80]]); va = np.concatenate([pp[20:40], nn[80:160]])
    te = np.concatenate([pp[40:], nn[160:]])
    for vn, cols in variants.items():
        Gs = G[:, cols]
        for k, f in (("ridge", ridge), ("boosting", boost)):
            s = f(Gs[tr], y[tr], Gs[va], y[va], Gs[te]); res[vn][k].append(100 * ap(y[te], s))
    print(f"draw {i} base rate {y[te].mean():.4f} | " + " | ".join(f"{vn} {k} {res[vn][k][-1]:.2f}" for vn in variants for k in ("ridge", "boosting")) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
for vn in variants:
    print(f"  SEMI dgraph {vn:<15} " + " | ".join(f"{k} AUPRC {np.mean(v):.2f} (sd {np.std(v):.2f})" for k, v in res[vn].items()))
print(f"total {time.perf_counter()-t0:.0f}s")
