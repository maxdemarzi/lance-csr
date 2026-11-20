"""Elliptic: more threshold-transfer rules (internal use only). Extends elliptic_calib.py (same data, split and scores).

New rules, all using only train/validation labels and UNLABELLED test scores unless stated:
  platt+EM      Platt scaling (logistic on the score) fitted on validation, then Saerens EM + expected-F1 threshold
  beta+EM       beta calibration (logistic on ln p and -ln(1-p) of the sigmoid score) fitted on validation, then EM + expected-F1
  few-label-K   uses K labelled TEST-window examples (random, K = 50, 200, 1000; mean over 20 draws): isotonic fitted on those K
                labels only, then the expected-F1 threshold. This is a different information setting (needs a little labelling
                in the deployment window), reported separately.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

import elliptic_calib as ec
from elliptic_calib import (A, Aout, Ain, X, Z, y, n, tr, va, te, f1_pred, exp_f1_threshold, saerens_em)
import elliptic_eval as ee


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def evaluate(name, s, is_prob=False):
    yt, st, sv = y[te], s[te], s[va]
    pv = sv if is_prob else sig(sv)
    pt_raw = st if is_prob else sig(st)
    prior_val = float(y[va].mean())
    out = {}
    # Platt
    pl_ = LogisticRegression(C=1e6, max_iter=500).fit(np.c_[sv if not is_prob else np.log(pv / (1 - pv + 1e-12) + 1e-12)], y[va])
    pt = np.clip(pl_.predict_proba(np.c_[st if not is_prob else np.log(pt_raw / (1 - pt_raw + 1e-12) + 1e-12)])[:, 1], 1e-6, 1 - 1e-6)
    _, pa = saerens_em(pt, prior_val)
    out["platt+EM"] = f1_pred(pa >= exp_f1_threshold(pa), yt)
    # beta calibration
    f = lambda p: np.c_[np.log(np.clip(p, 1e-6, 1 - 1e-6)), -np.log(np.clip(1 - p, 1e-6, 1))]
    bl = LogisticRegression(C=1e6, max_iter=1000).fit(f(pv), y[va])
    pt = np.clip(bl.predict_proba(f(pt_raw))[:, 1], 1e-6, 1 - 1e-6)
    _, pa = saerens_em(pt, prior_val)
    out["beta+EM"] = f1_pred(pa >= exp_f1_threshold(pa), yt)
    # few labelled test examples
    ti = np.where(te)[0]
    rng = np.random.default_rng(0)
    for K in (50, 200, 1000):
        v = []
        for _ in range(20):
            pick = rng.choice(len(ti), K, replace=False)
            yk = y[ti][pick]
            if yk.sum() < 2 or yk.sum() == K:
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(st[pick], yk)
            q = np.clip(iso.predict(st), 1e-6, 1 - 1e-6)
            v.append(f1_pred(q >= exp_f1_threshold(q), yt))
        out[f"few-label-{K}"] = float(np.mean(v)) if v else float("nan")
    print(f"{name:<26} AP {average_precision_score(yt, st):.3f} | " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)


def main():
    theta = np.random.default_rng(0).standard_normal((93, 1024)).astype(np.float32)
    own = np.exp(1j * ((Z @ theta) * 0.1)).astype(np.complex64)
    Fm = np.hstack([own.real, own.imag, (Aout @ own).real, (Aout @ own).imag, (Ain @ own).real, (Ain @ own).imag])
    lr = LogisticRegression(max_iter=500, C=0.01, class_weight="balanced").fit(Fm[tr], y[tr])
    s = np.full(n, -1e9)
    s[va | te] = lr.decision_function(Fm[va | te])
    evaluate("fpe_nb balanced C=0.01", s)
    NB = np.hstack([X[:, :93], Aout @ Z, Ain @ Z])
    gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, random_state=0).fit(NB[tr], y[tr])
    s = np.full(n, 0.5)
    s[va | te] = gb.predict_proba(NB[va | te])[:, 1]
    evaluate("gbm_local_nb (63 leaves)", s, is_prob=True)


if __name__ == "__main__":
    main()
