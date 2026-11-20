"""AMLworld accounts: boosting tuned on validation average precision, for a fair comparison with the FPE encoder.

Same task, features and split as aml_numeric_fpe.py (HI-Small or HI-Medium via AML_TRANS; own log features rank-transformed with a
quantile-normal transform; neighbour means over out- and in-neighbours; stratified random 60/20/20 account split, seeds 0-2: train 60%,
VALIDATION 20% (used here for model selection, unused before), test 20%). Grid (8 configurations, 300 trees, no early stopping):
learning rate {0.05, 0.1} x max leaves {31, 127} x L2 {0, 10}. The configuration with the best validation AP is reported with its
test AP and recall@top-1% (mean over 3 seeds, selection done per seed), for own-only and own + neighbour-mean features.
Reference points from earlier runs (HI-Small, quantile features): untuned boosting own 0.210, own + neighbour means 0.265; FPE
joint-RBF + logistic head 0.246. HI-Medium: untuned 0.281 / 0.352, FPE 0.296.
"""
import itertools
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    Z = np.log1p(np.abs(X))
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    RN = np.hstack([Z, Aout @ Z, Ain @ Z])
    print(f"{n:,} accounts, {int(y.sum()):,} positive; features: own {Z.shape[1]}, own+neighbour means {RN.shape[1]}", flush=True)

    import os

    fast = os.environ.get("GBM_FAST") == "1"  # reduced grid and one seed, for the 2-million-account HI-Medium run
    grid = [(0.05, 127, 10.0), (0.1, 127, 10.0)] if fast else list(itertools.product((0.05, 0.1), (31, 127), (0.0, 10.0)))
    res = {"own": [], "own+nb": []}
    for seed in ((0,) if fast else (0, 1, 2)):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        for name, F in (("own", Z), ("own+nb", RN)):
            best = None
            for lr, leaves, l2 in grid:
                m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(F[tr], y[tr])
                s_va = m.predict_proba(F[va])[:, 1]
                ap_va = average_precision_score(y[va], s_va)
                if best is None or ap_va > best[0]:
                    s_te = m.predict_proba(F[te])[:, 1]
                    best = (ap_va, average_precision_score(y[te], s_te), aa.topk_recall(y[te], s_te), (lr, leaves, l2))
            res[name].append(best)
            print(f"  seed {seed} {name:<7} selected {best[3]}: val AP {best[0]:.3f}  test AP {best[1]:.3f}  recall@1% {best[2]:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"\nmean over {len(res['own'])} seed(s) (configuration chosen by validation AP, per seed):")
    for name, v in res.items():
        a = np.array([[x[0], x[1], x[2]] for x in v])
        print(f"  gbm_tuned {name:<7} val AP {a[:,0].mean():.3f}  test AP {a[:,1].mean():.3f} (sd {a[:,1].std():.3f})  recall@1% {a[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
