"""Tabular foundation model (TabICL 2.2.0, upstream package, CPU) on the Elliptic++ aggregated features (dedup rows, internal use only).
Inputs: the 100 most important columns (LightGBM gain on own+nb+tx+coclu, fitted on steps <= 29; tabicl_prep.py). Context: a class-balanced sample of N_CTX training rows (steps <= 29); test: a random sample of N_TEST rows of steps >= 35.
Scores are compared with boosting on the same test rows: the full-feature HistGB (base 0.723-style, coclu 0.770-style) and HistGB on the same 100 columns with the full training set, plus HistGB trained on the SAME small context (fair comparison: same data budget).
Usage: python tabicl_ellpp.py   (env N_CTX, N_TEST, N_EST)"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
from tabicl import TabICLClassifier
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
N_CTX, N_TEST, N_EST = int(os.environ.get("N_CTX", 10000)), int(os.environ.get("N_TEST", 20000)), int(os.environ.get("N_EST", 4))
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True); g3 = np.load(os.path.join(C, "groups3.npz"))
y, step = g["y"], g["step"]
tr, te = np.where(step <= 29)[0], np.where(step >= 35)[0]
G = np.hstack([g[k] for k in ("own", "nb", "tx")] + [g3["coclu"]]).astype(np.float32)
top = np.load(os.path.join(C, "tabicl_top100.npy"))
rng = np.random.default_rng(0)
pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
ctx = np.concatenate([rng.choice(pos, N_CTX // 2, replace=False), rng.choice(neg, N_CTX // 2, replace=False)])
sel = rng.choice(len(te), min(N_TEST, len(te)), replace=False)
Xtr, ytr, Xte, yte = G[ctx][:, top], y[ctx], G[te[sel]][:, top], y[te[sel]]
Xtr = np.nan_to_num(Xtr, nan=0.0); Xte = np.nan_to_num(Xte, nan=0.0)
t0 = time.perf_counter()
clf = TabICLClassifier(n_estimators=N_EST, random_state=0, device="cpu", verbose=False)
clf.fit(Xtr, ytr)
p = clf.predict_proba(Xte)[:, 1]
print(f"TabICL (context {N_CTX} balanced, {N_EST} estimators, 100 columns): test AP {ap(yte, p):.3f} on {len(sel):,} test rows ({time.perf_counter()-t0:.0f}s)", flush=True)
for name in ("base", "coclu", "top100"):
    s = np.load(os.path.join(C, f"ref_scores_{name}.npy"))[sel]
    print(f"  HistGB full training set, {name}: test AP {ap(yte, s):.3f} on the same rows", flush=True)
gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=300, early_stopping=False, random_state=0).fit(Xtr, ytr)
print(f"  HistGB on the same {N_CTX}-row context, 100 columns: test AP {ap(yte, gb.decision_function(Xte)):.3f}", flush=True)
print(f"  positive share of the test sample {yte.mean():.3f}")
print("total")
