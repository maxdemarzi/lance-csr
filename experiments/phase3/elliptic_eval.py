"""Elliptic Bitcoin dataset (real fraud labels). Internal use only: terms not verified, see DATASETS.md.

Node classification of transactions (illicit vs licit; unknown nodes ignored). Temporal protocol: train on time
steps 1-29, choose the decision threshold on steps 30-34, report on test steps 35-49. Features: 93 local
transaction features (+72 aggregated-neighbour features that Elliptic ships; used only by the *_all baseline).
Graph: directed payment edges within each time step.
Methods (illicit-class F1 at the validation threshold, and average precision):
  gbm_local     boosting on the 93 local features
  gbm_all       boosting on all 165 shipped features (the usual strong baseline)
  gbm_local_nb  boosting on local features + mean of in- and out-neighbours' local features
  fpe_own       joint-RBF FPE (random Fourier features) of the 93 local features + logistic regression
  fpe_nb        FPE own + mean-in + mean-out neighbour embeddings + logistic regression
  lr_local_nb   logistic regression on standardised local + neighbour-mean features (linear control)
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

D = Path(__file__).parent / "data" / "elliptic" / "elliptic_bitcoin_dataset"
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
SIGMAS = [float(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.05, 0.1, 0.2]


def f1_at(scores, y, thr):
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum())
    p, r = tp / max(int(pred.sum()), 1), tp / max(int(y.sum()), 1)
    return 2 * p * r / max(p + r, 1e-12)


def best_thr(scores, y):
    order = np.argsort(-scores)
    ys = y[order]
    tp = np.cumsum(ys)
    prec, rec = tp / np.arange(1, len(ys) + 1), tp / max(ys.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(scores[order][int(np.argmax(f1))])


def main():
    t0 = time.perf_counter()
    feats = pl.read_csv(D / "elliptic_txs_features.csv", has_header=False)
    ids = feats[:, 0].to_numpy()
    step = feats[:, 1].to_numpy()
    X = feats[:, 2:].to_numpy().astype(np.float32)
    cls = pl.read_csv(D / "elliptic_txs_classes.csv", schema_overrides={"txId": pl.Int64})
    lab = dict(zip(cls["txId"].to_list(), cls["class"].to_list()))
    y_all = np.array([{"1": 1, "2": 0}.get(str(lab.get(int(i), "unknown")), -1) for i in ids])
    idx = {int(i): k for k, i in enumerate(ids)}
    ed = pl.read_csv(D / "elliptic_txs_edgelist.csv").to_numpy()
    e = [(idx[int(a)], idx[int(b)]) for a, b in ed if int(a) in idx and int(b) in idx]
    e = np.array(e)
    n = len(ids)
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))

    def row_norm(M):
        s = np.asarray(M.sum(axis=1)).ravel()
        s[s == 0] = 1
        return sparse.diags(1 / s) @ M

    Aout, Ain = row_norm(A), row_norm(A.T.tocsr())
    local = X[:, :93]
    tr_m = (step <= 29) & (y_all >= 0)
    va_m = (step >= 30) & (step <= 34) & (y_all >= 0)
    te_m = (step >= 35) & (y_all >= 0)
    print(f"{n:,} nodes, {len(e):,} edges; labelled train {tr_m.sum():,} (illicit {int(y_all[tr_m].sum())}), "
          f"val {va_m.sum():,} ({int(y_all[va_m].sum())}), test {te_m.sum():,} ({int(y_all[te_m].sum())})", flush=True)

    # standardise with train statistics, clip
    mu, sd = local[tr_m].mean(axis=0), local[tr_m].std(axis=0) + 1e-6
    Z = np.clip((local - mu) / sd, -5, 5).astype(np.float32)
    NB = np.hstack([Z, Aout @ Z, Ain @ Z])

    res = {}

    def rec(name, score_fn):
        s = score_fn
        thr = best_thr(s[va_m], y_all[va_m])
        res[name] = (f1_at(s[te_m], y_all[te_m], thr), average_precision_score(y_all[te_m], s[te_m]))
        print(f"  {name:<22} test illicit F1 {res[name][0]:.3f}   AP {res[name][1]:.3f}   ({time.perf_counter()-t0:.0f}s)", flush=True)

    def gbm(Xm):
        m = HistGradientBoostingClassifier(random_state=0).fit(Xm[tr_m], y_all[tr_m])
        s = np.full(n, -1.0)
        mask = va_m | te_m
        s[mask] = m.predict_proba(Xm[mask])[:, 1]
        return s

    rec("gbm_local", gbm(Z))
    rec("gbm_all", gbm(X))
    rec("gbm_local_nb", gbm(NB))
    lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced").fit(NB[tr_m], y_all[tr_m])
    s = np.full(n, -1e9)
    s[va_m | te_m] = lr.decision_function(NB[va_m | te_m])
    rec("lr_local_nb", s)

    rng = np.random.default_rng(0)
    theta = rng.standard_normal((Z.shape[1], DIM)).astype(np.float32)
    for sigma in SIGMAS:
        phase = (Z @ theta) * sigma
        own = np.exp(1j * phase).astype(np.complex64)
        nb = np.hstack([own.real, own.imag, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
        for name, F in ((f"fpe_own s={sigma}", np.hstack([own.real, own.imag])), (f"fpe_nb s={sigma}", nb)):
            m = LogisticRegression(max_iter=500, C=0.1, class_weight="balanced").fit(F[tr_m], y_all[tr_m])
            sc = np.full(n, -1e9)
            sc[va_m | te_m] = m.decision_function(F[va_m | te_m])
            rec(name, sc)


if __name__ == "__main__":
    main()
