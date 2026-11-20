"""Elliptic: is the hypervector (FPE) encoder complementary to boosting? (internal use only, see DATASETS.md)

Same data, temporal split (train steps 1-29, validate 30-34, test 35-49), FPE features (sigma 0.1, D=1024 complex, own + out + in neighbour embeddings,
logistic head C=0.01, balanced) and boosting (local + neighbour means, lr 0.1, 63 leaves) as elliptic_calib.py. Systems on the same test nodes:
  fpe        logistic head on the FPE features
  gbm        boosting trained on the training steps
  gbm_trval  the same boosting retrained on train + validation (control for the stack using validation labels)
  rank_avg   mean of the two models' score ranks (no fitting)
  stack      logistic regression on the two z-scored scores, fitted on the validation window
Reported: test average precision, F1 at the Platt + EM expected-F1 threshold (elliptic_thresh2 rule), and the oracle F1. One split, so no seed variance:
the boosting and FPE projections are the only random parts, repeated over 3 seeds (boosting seed, FPE frequency seed).
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from elliptic_calib import Aout, Ain, X, Z, y, n, tr, va, te, f1_pred, exp_f1_threshold, saerens_em


def oracle_f1(s, yt):
    order = np.argsort(-s)
    tps = np.cumsum(yt[order])
    prec, rec = tps / np.arange(1, len(yt) + 1), tps / yt.sum()
    return float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())


def thresholded_f1(s, y_va_scores, yv, st, yt):
    """Platt on validation scores, Saerens EM on the unlabelled test scores, expected-F1 threshold."""
    pl = LogisticRegression(C=1e6, max_iter=500).fit(y_va_scores[:, None], yv)
    pt = np.clip(pl.predict_proba(st[:, None])[:, 1], 1e-6, 1 - 1e-6)
    _, pa = saerens_em(pt, float(yv.mean()))
    return f1_pred(pa >= exp_f1_threshold(pa), yt)


def z(a, ref):
    return (a - ref.mean()) / (ref.std() + 1e-12)


def main():
    names = ["fpe", "gbm", "gbm_trval", "rank_avg", "stack"]
    res = {k: [] for k in names}
    NB = np.hstack([X[:, :93], Aout @ Z, Ain @ Z])
    tv = tr | va
    yt = y[te]
    for seed in range(3):
        theta = np.random.default_rng(seed).standard_normal((93, 1024)).astype(np.float32)
        own = np.exp(1j * ((Z @ theta) * 0.1)).astype(np.complex64)
        Fm = np.hstack([own.real, own.imag, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
        lr = LogisticRegression(max_iter=500, C=0.01, class_weight="balanced").fit(Fm[tr], y[tr])
        f_va, f_te = lr.decision_function(Fm[va]), lr.decision_function(Fm[te])
        kw = dict(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, random_state=seed)
        gb = HistGradientBoostingClassifier(**kw).fit(NB[tr], y[tr])
        g_va, g_te = gb.decision_function(NB[va]), gb.decision_function(NB[te])
        gtv = HistGradientBoostingClassifier(**kw).fit(NB[tv], y[tv])
        gtv_te = gtv.decision_function(NB[te])
        # stack on validation
        Fv = np.c_[z(f_va, f_va), z(g_va, g_va)]
        Ft = np.c_[z(f_te, f_va), z(g_te, g_va)]
        stk = LogisticRegression(C=1.0).fit(Fv, y[va])
        st_va, st_te = stk.decision_function(Fv), stk.decision_function(Ft)
        rk_te = rankdata(f_te) + rankdata(g_te)
        rk_va = rankdata(f_va) + rankdata(g_va)
        scores = {
            "fpe": (f_va, f_te),
            "gbm": (g_va, g_te),
            "gbm_trval": (g_va, gtv_te),  # validation scores are those of the train-only model (used only for the Platt step)
            "rank_avg": (rk_va / len(rk_va), rk_te / len(rk_te)),
            "stack": (st_va, st_te),
        }
        for k in names:
            sv, stt = scores[k]
            res[k].append((average_precision_score(yt, stt), thresholded_f1(None, sv, y[va], stt, yt), oracle_f1(stt, yt)))
        print(f"  seed {seed}: " + "  ".join(f"{k} AP {res[k][-1][0]:.3f}" for k in names), flush=True)
    print("\nmean over 3 seeds: test AP | F1 at Platt+EM threshold | oracle F1")
    for k in names:
        a = np.array(res[k])
        print(f"  {k:<10} AP {a[:,0].mean():.3f} (sd {a[:,0].std():.3f}) | F1 {a[:,1].mean():.3f} | oracle {a[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
