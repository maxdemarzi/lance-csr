"""Elliptic: a fairer tuning attempt for the FPE encoder (internal use only, see DATASETS.md).

Changes versus elliptic_eval.py: (1) a quantile (rank-gauss) transform of the 93 local features, fitted on train steps only,
instead of clipped z-scores, because Elliptic features are heavy-tailed; (2) a sweep over the kernel width sigma and the
logistic-regression C; (3) the configuration is chosen by VALIDATION average precision (steps 30-34) and only then its test
numbers are quoted; every configuration is printed. Same temporal protocol as before (train 1-29, validate 30-34, test 35-49).
Encoders compared: fpe_own and fpe_nb (own + mean-in + mean-out neighbour embeddings). Boosting on the same inputs is included
as the reference (trees are invariant to the transform, so one row).
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

import elliptic_eval as ee

D = ee.D
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1024


def main():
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
    tr = (step <= 29) & (y >= 0)
    va = (step >= 30) & (step <= 34) & (y >= 0)
    te = (step >= 35) & (y >= 0)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(X[:, :93][tr])
    Z = np.clip(qt.transform(X[:, :93]), -4, 4).astype(np.float32)
    print(f"{n:,} nodes; train {tr.sum():,}, val {va.sum():,}, test {te.sum():,}; quantile-transformed local features", flush=True)

    rows = []

    def record(name, s):
        thr = ee.best_thr(s[va], y[va])
        rows.append((name, average_precision_score(y[va], s[va]), average_precision_score(y[te], s[te]), ee.f1_at(s[te], y[te], thr)))
        print(f"  {name:<28} val AP {rows[-1][1]:.3f}  test AP {rows[-1][2]:.3f}  test F1 {rows[-1][3]:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    m = HistGradientBoostingClassifier(random_state=0).fit(X[:, :93][tr], y[tr])
    s = np.full(n, -1.0)
    s[va | te] = m.predict_proba(X[:, :93][va | te])[:, 1]
    record("gbm_local (reference)", s)

    rng = np.random.default_rng(0)
    theta = rng.standard_normal((93, DIM)).astype(np.float32)
    for sigma in (0.03, 0.06, 0.1, 0.2):
        own = np.exp(1j * ((Z @ theta) * sigma)).astype(np.complex64)
        F_own = np.hstack([own.real, own.imag])
        F_nb = np.hstack([F_own, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
        for tag, F in (("own", F_own), ("nb", F_nb)):
            for C in (0.01, 0.1, 1.0):
                lr = LogisticRegression(max_iter=500, C=C, class_weight="balanced").fit(F[tr], y[tr])
                s = np.full(n, -1e9)
                s[va | te] = lr.decision_function(F[va | te])
                record(f"fpe_{tag} s={sigma} C={C}", s)
    best = max((r for r in rows if r[0].startswith("fpe")), key=lambda r: r[1])
    print(f"\nselected by validation AP: {best[0]}  ->  test AP {best[2]:.3f}, test F1 {best[3]:.3f}")
    print(f"reference gbm_local: test AP {rows[0][2]:.3f}, test F1 {rows[0][3]:.3f}")


def ee_row_norm(M):
    s = np.asarray(M.sum(axis=1)).ravel()
    s[s == 0] = 1
    return sparse.diags(1 / s) @ M


if __name__ == "__main__":
    main()
