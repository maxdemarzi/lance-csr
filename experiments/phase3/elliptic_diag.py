"""Elliptic diagnostic: is the F1 gap between the FPE encoder and boosting a ranking problem or a threshold-transfer problem?
(internal use only, see DATASETS.md). Same split as elliptic_tune.py (train 1-29, validate 30-34, test 35-49), same selected
configurations: FPE own + neighbour embeddings (sigma 0.1, C 0.01, D=1024 complex) and boosting on local + neighbour means
(learning rate 0.1, 63 leaves). For each model we report: F1 at the validation-chosen threshold (what we reported before),
the ORACLE best-threshold F1 on the test set (an upper bound that uses test labels, only to separate ranking from threshold),
precision and recall at the validation threshold, and the share of test nodes flagged vs the true illicit share. Also the F1
when the threshold is set by a fixed flag rate equal to the validation illicit rate (a label-free rule).
"""
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

import elliptic_eval as ee
from elliptic_tune import ee_row_norm

D = ee.D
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

theta = np.random.default_rng(0).standard_normal((93, 1024)).astype(np.float32)
own = np.exp(1j * ((Z @ theta) * 0.1)).astype(np.complex64)
F = np.hstack([own.real, own.imag, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
lr = LogisticRegression(max_iter=500, C=0.01, class_weight="balanced").fit(F[tr], y[tr])
s_fpe = np.full(n, -1e9)
s_fpe[va | te] = lr.decision_function(F[va | te])
NB = np.hstack([X[:, :93], Aout @ Z, Ain @ Z])
gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, random_state=0).fit(NB[tr], y[tr])
s_gbm = np.full(n, -1.0)
s_gbm[va | te] = gb.predict_proba(NB[va | te])[:, 1]


def report(name, s):
    thr = ee.best_thr(s[va], y[va])
    pred = s[te] >= thr
    yt = y[te]
    tp = int((pred & (yt == 1)).sum())
    p, r = tp / max(pred.sum(), 1), tp / max(yt.sum(), 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    order = np.argsort(-s[te])
    tps = np.cumsum(yt[order])
    prec, rec = tps / np.arange(1, len(yt) + 1), tps / yt.sum()
    oracle = float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())
    rate = float(y[va].mean())
    k = int(round(rate * len(yt)))
    flag = np.zeros(len(yt), dtype=bool)
    flag[order[:k]] = True
    tpf = int((flag & (yt == 1)).sum())
    pf, rf = tpf / max(k, 1), tpf / yt.sum()
    f1f = 2 * pf * rf / max(pf + rf, 1e-12)
    print(f"{name:<12} AP {average_precision_score(yt, s[te]):.3f} | val-threshold: F1 {f1:.3f} (P {p:.3f}, R {r:.3f}), flagged {pred.mean()*100:.1f}% of test "
          f"vs {yt.mean()*100:.1f}% illicit | ORACLE test F1 {oracle:.3f} | flag-rate rule (top {rate*100:.1f}%): F1 {f1f:.3f}")


report("fpe_nb", s_fpe)
report("gbm_local_nb", s_gbm)

print("\nlogistic head WITHOUT class weights (probabilities follow the training prior), same FPE features:")
for C in (0.01, 0.1, 1.0):
    lr2 = LogisticRegression(max_iter=500, C=C).fit(F[tr], y[tr])
    s2 = np.full(n, -1e9)
    s2[va | te] = lr2.decision_function(F[va | te])
    report(f"fpe_nb C={C}", s2)
