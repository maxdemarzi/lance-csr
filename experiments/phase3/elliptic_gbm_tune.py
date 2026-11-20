"""Elliptic: boosting tuned on validation AP, for a fair comparison with the tuned FPE encoder (internal use only).
Same temporal split (train 1-29, validate 30-34, test 35-49). Feature sets: local (93), all (165), local + in/out neighbour
means of the quantile-transformed local features. Grid over learning rate, leaf count and L2; the configuration with the best
VALIDATION AP is reported with its test AP and F1 (threshold from validation). All configurations are printed.
"""
import itertools
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

import elliptic_eval as ee
from elliptic_tune import ee_row_norm

D = ee.D
t0 = time.perf_counter()
feats = pl.read_csv(D / "elliptic_txs_features.csv", has_header=False)
ids, step = feats[:, 0].to_numpy(), feats[:, 1].to_numpy()
X = feats[:, 2:].to_numpy().astype(np.float32)
cls = pl.read_csv(D / "elliptic_txs_classes.csv", schema_overrides={"txId": pl.Int64})
lab = dict(zip(cls["txId"].to_list(), cls["class"].to_list()))
y = np.array([{"1": 1, "2": 0}.get(str(lab.get(int(i), "unknown")), -1) for i in ids])
idx = {int(i): k for k, i in enumerate(ids)}
ed = pl.read_csv(D / "elliptic_txs_edgelist.csv").to_numpy()
e = np.array([(idx[int(a)], idx[int(b)]) for a, b in ed if int(a) in idx and int(b) in idx])
n = len(ids)
A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
Aout, Ain = ee_row_norm(A), ee_row_norm(A.T.tocsr())
tr, va, te = (step <= 29) & (y >= 0), (step >= 30) & (step <= 34) & (y >= 0), (step >= 35) & (y >= 0)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(X[:, :93][tr])
Z = np.clip(qt.transform(X[:, :93]), -4, 4).astype(np.float32)
sets = {"local": X[:, :93], "all165": X, "local+nb": np.hstack([X[:, :93], Aout @ Z, Ain @ Z])}
grid = list(itertools.product((0.03, 0.1), (15, 63), (0.0, 10.0)))
print(f"grid {len(grid)} configs x {len(sets)} feature sets", flush=True)
for name, F in sets.items():
    best = None
    for lr, leaves, l2 in grid:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=300, early_stopping=False, random_state=0).fit(F[tr], y[tr])
        s = np.full(n, -1.0)
        s[va | te] = m.predict_proba(F[va | te])[:, 1]
        r = (average_precision_score(y[va], s[va]), average_precision_score(y[te], s[te]), ee.f1_at(s[te], y[te], ee.best_thr(s[va], y[va])), (lr, leaves, l2))
        if best is None or r[0] > best[0]:
            best = r
    print(f"  gbm_{name:<9} selected {best[3]}: val AP {best[0]:.3f}  test AP {best[1]:.3f}  test F1 {best[2]:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
