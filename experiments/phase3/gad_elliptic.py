"""Elliptic Bitcoin with GADBench's OWN split protocol, reconstructed from the preprocessing notebook of the GADBench repo (squareRoot3/GADBench, preprocess.ipynb):
labelled nodes only (class 1 = illicit = positive, 2 = licit); 166 features = timestep + 165 local/aggregated features (the timestep column is kept as a feature, as in their file);
train = time step <= 25, validation 26-34, test > 34; semi-supervised = 20 positive + 80 negative train and 20 + 80 validation drawn at random from all labelled nodes, test = every other labelled node (my own 10 random draws; their draws were unseeded).
Inputs: own, + 1-hop mean, + 1+2-hop means (symmetrised, row-normalised). Models: sum-only Fourier ridge (D=1024), histogram boosting (3 configs by validation AUPRC).
Internal-use dataset (terms not verified, see DATASETS.md); numbers stay in the private fork.
Published GADBench Table 4 (fully supervised AUPRC %): MLP 43.77, XGBoost 76.93, RF 78.42, XGB-Graph 77.78, RF-Graph 78.86, NA 29.14. Table 11 (semi, default hparams): RF 85.0, XGBoost 79.5, NA 79.2, MLP 45.0."""
import os, time, numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
import gad_fraud as g
from sklearn.ensemble import HistGradientBoostingClassifier

D = os.path.join(os.path.dirname(__file__), "data", "elliptic", "elliptic_bitcoin_dataset")
t0 = time.perf_counter()
cls = pd.read_csv(os.path.join(D, "elliptic_txs_classes.csv")).to_numpy()
F = pd.read_csv(os.path.join(D, "elliptic_txs_features.csv"), header=None).to_numpy()
assert (cls[:, 0] == F[:, 0]).all()
ids = {t: i for i, t in enumerate(cls[:, 0])}
marks = cls[:, 1] != "unknown"
y = (cls[:, 1] == "1").astype(int)
X = F[:, 1:].astype(np.float32); step = X[:, 0]
E = pd.read_csv(os.path.join(D, "elliptic_txs_edgelist.csv")).to_numpy()
src = np.array([ids[t] for t in E[:, 0]]); dst = np.array([ids[t] for t in E[:, 1]])
n = len(y)
A = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n)); A = A.maximum(A.T).tocsr(); A.setdiag(0); A.eliminate_zeros()
Z = ((X - X[marks].mean(0)) / (X[marks].std(0) + 1e-6)).astype(np.float32)
P = g.rn(A).astype(np.float32); nb1 = P @ Z; nb2 = P @ nb1
G = np.hstack([Z, nb1, nb2]).astype(np.float32)
tr = np.where((step <= 25) & marks)[0]; va = np.where((step > 25) & (step <= 34) & marks)[0]; te = np.where((step > 34) & marks)[0]
print(f"{n:,} nodes, {A.nnz//2:,} links, labelled {marks.sum():,}; train {len(tr):,} (illicit {y[tr].mean():.3f}), val {len(va):,}, test {len(te):,} (illicit {y[te].mean():.3f}) ({time.perf_counter()-t0:.0f}s)", flush=True)
cols = {"own": slice(0, 166), "own+1hop": slice(0, 332), "own+1+2hop": slice(0, 498)}

def ridge(Gtr, ytr, Gva, yva, Gte, dim=1024):
    best = None
    for sigma in (0.05, 0.1, 0.2):
        rng = np.random.default_rng(0)
        W = rng.normal(0, sigma, (Gtr.shape[1], dim)).astype(np.float32); b = rng.uniform(0, 2 * np.pi, dim).astype(np.float32)
        Fm = lambda M: np.sqrt(2.0 / dim) * np.cos(M @ W + b)
        w = np.where(ytr == 1, 0.5 / max(ytr.mean(), 1e-9), 0.5 / (1 - ytr.mean())).astype(np.float32)
        f = Fm(Gtr); Am = (f * w[:, None]).T @ f; Bm = (f * w[:, None]).T @ (2.0 * ytr - 1)
        Fva, Fte = Fm(Gva), Fm(Gte)
        for lam in (1e-6, 1e-4, 1e-2, 1e-1):
            c = np.linalg.solve(Am + lam * np.trace(Am) / dim * np.eye(dim), Bm)
            v = ap(yva, Fva @ c)
            if best is None or v > best[0]:
                best = (v, Fte @ c)
    return best[1]

def boost(Gtr, ytr, Gva, yva, Gte):
    fits = []
    for lr, lv, msl, l2, it in g.CONFIGS:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=min(msl, max(2, len(ytr) // 20)), l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Gtr, ytr)
        fits.append((ap(yva, gb.decision_function(Gva)), gb))
    return max(fits, key=lambda f: f[0])[1].decision_function(Gte)

for vn, sl in cols.items():
    Gs = G[:, sl]; r = {}
    for k, f in (("ridge", ridge), ("boosting", boost)):
        s = f(Gs[tr], y[tr], Gs[va], y[va], Gs[te]); r[k] = (auc(y[te], s), ap(y[te], s))
    print(f"  elliptic full {vn:<11} | " + " | ".join(f"{k} AUROC {100*a:.1f} AUPRC {100*b:.1f}" for k, (a, b) in r.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
lab = np.where(marks)[0]; pos = lab[y[lab] == 1]; neg = lab[y[lab] == 0]
for vn, sl in cols.items():
    Gs = G[:, sl]; res = {"ridge": [], "boosting": []}
    for i in range(10):
        rng = np.random.default_rng(3407 + 10 * i)
        p = rng.choice(pos, 40, replace=False); q = rng.choice(neg, 160, replace=False)
        str_ = np.concatenate([p[:20], q[:80]]); sva = np.concatenate([p[20:], q[80:]])
        ste = np.setdiff1d(lab, np.concatenate([str_, sva]))
        for k, f in (("ridge", ridge), ("boosting", boost)):
            s = f(Gs[str_], y[str_], Gs[sva], y[sva], Gs[ste]); res[k].append((auc(y[ste], s), ap(y[ste], s)))
    print(f"  elliptic semi {vn:<11} | " + " | ".join(f"{k} AUROC {100*np.mean([a for a, _ in v]):.1f} AUPRC {100*np.mean([b for _, b in v]):.1f} (sd {100*np.std([b for _, b in v]):.1f})" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
