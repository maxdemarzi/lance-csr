"""Elliptic: threshold-transfer fixes for the hypervector (FPE) classifier and for boosting (internal use only, see DATASETS.md).

The diagnostic (elliptic_diag.py) showed the encoders rank equally well (oracle test F1 0.795 vs 0.805) while the F1 at the
validation-chosen threshold differs (0.674 vs 0.751): the validation window is 16.8% illicit, the test window 6.5%.
Threshold rules compared, all using only train/validation labels and UNLABELLED test scores:
  val-F1        threshold maximising F1 on the validation window (previous protocol)
  val-recent    same but only the last two validation steps (33-34)
  iso+expF1     isotonic calibration fitted on validation, then the threshold maximising the EXPECTED F1 over the unlabelled test
                scores (decision-theoretic, no test labels)
  iso+EM+expF1  as above after estimating the test illicit prior with the Saerens EM prior-shift correction
  oracle        best threshold on test (uses test labels; upper bound only)
Scores: FPE own + neighbour embeddings (sigma 0.1, D=1024 complex, logistic head with and without class weights, C=0.01) and
boosting on local + neighbour means (lr 0.1, 63 leaves). Same temporal split as before: train 1-29, validate 30-34, test 35-49.
"""
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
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
va_recent = (step >= 33) & (step <= 34) & (y >= 0)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(X[:, :93][tr])
Z = np.clip(qt.transform(X[:, :93]), -4, 4).astype(np.float32)


def f1_pred(pred, yt):
    tp = int((pred & (yt == 1)).sum())
    p, r = tp / max(int(pred.sum()), 1), tp / max(int(yt.sum()), 1)
    return 2 * p * r / max(p + r, 1e-12)


def exp_f1_threshold(q):
    """Threshold on probabilities q maximising the expected F1 over the (unlabelled) set."""
    order = np.argsort(-q)
    cs = np.cumsum(q[order])
    k = np.arange(1, len(q) + 1)
    ef1 = 2 * cs / (k + q.sum())
    kbest = int(np.argmax(ef1)) + 1
    return q[order][kbest - 1]


def saerens_em(p, prior_ref, iters=100):
    """Re-estimate the class prior of an unlabelled set from calibrated probabilities p (calibrated at prior_ref)."""
    pi = prior_ref
    for _ in range(iters):
        a = p * pi / prior_ref
        b = (1 - p) * (1 - pi) / (1 - prior_ref)
        pa = a / np.maximum(a + b, 1e-12)
        new = pa.mean()
        if abs(new - pi) < 1e-6:
            break
        pi = new
    return pi, pa


def evaluate(name, s):
    yt = y[te]
    st, sv = s[te], s[va]
    out = {}
    out["val-F1"] = f1_pred(st >= ee.best_thr(sv, y[va]), yt)
    out["val-recent"] = f1_pred(st >= ee.best_thr(s[va_recent], y[va_recent]), yt)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, y[va])
    pt = np.clip(iso.predict(st), 1e-6, 1 - 1e-6)
    out["iso+expF1"] = f1_pred(pt >= exp_f1_threshold(pt), yt)
    prior_val = float(y[va].mean())
    pi_hat, pa = saerens_em(pt, prior_val)
    out["iso+EM+expF1"] = f1_pred(pa >= exp_f1_threshold(pa), yt)
    order = np.argsort(-st)
    tps = np.cumsum(yt[order])
    prec, rec = tps / np.arange(1, len(yt) + 1), tps / yt.sum()
    out["oracle"] = float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())
    print(f"{name:<26} AP {average_precision_score(yt, st):.3f} | " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()) + f" | EM prior est {pi_hat:.3f} (true test {yt.mean():.3f}, val {prior_val:.3f})", flush=True)


def main():
    theta = np.random.default_rng(0).standard_normal((93, 1024)).astype(np.float32)
    own = np.exp(1j * ((Z @ theta) * 0.1)).astype(np.complex64)
    Fm = np.hstack([own.real, own.imag, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
    for tag, kw in (("fpe_nb balanced C=0.01", dict(class_weight="balanced")), ("fpe_nb unweighted C=0.01", dict())):
        lr = LogisticRegression(max_iter=500, C=0.01, **kw).fit(Fm[tr], y[tr])
        s = np.full(n, -1e9)
        s[va | te] = lr.decision_function(Fm[va | te])
        evaluate(tag, s)
    NB = np.hstack([X[:, :93], Aout @ Z, Ain @ Z])
    gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, random_state=0).fit(NB[tr], y[tr])
    s = np.full(n, -1.0)
    s[va | te] = gb.predict_proba(NB[va | te])[:, 1]
    evaluate("gbm_local_nb (63 leaves)", s)


if __name__ == "__main__":
    main()
