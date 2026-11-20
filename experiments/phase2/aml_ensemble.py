"""AMLworld accounts: is the hypervector encoder COMPLEMENTARY to tuned boosting? (internal use, see DATASETS.md)

Same task, features, splits and models as aml_fpe_head.py and aml_gbm_tune.py, scored on the same test accounts:
  enc   joint-RBF FPE (sigma 0.35, D given by argv[1]) + neighbour means + MLP head (epoch chosen on validation AP)
  gbm_trval  the selected boosting configuration retrained on train + validation (control for the stack's use of validation labels)
  gbm   boosting on own + neighbour-mean features, configuration chosen on validation AP from 4 configurations
Ensembles, using only validation labels to fit anything:
  rank_avg  mean of the two models' score ranks (no fitting)
  stack     logistic regression on the two models' z-scored scores, fitted on the validation split
Usage: python aml_ensemble.py DIM   (env SEEDS=0,1,2; AML_TRANS selects the dataset)
Reports mean test AP and recall@top-1% over seeds, and the per-seed AP of each system.
"""
import os
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa
from aml_fpe_head import train_mlp

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
SIGMA = 0.35
GRID = [(0.05, 127, 10.0), (0.1, 127, 10.0), (0.05, 31, 0.0), (0.1, 31, 0.0)]


def z(a):
    return (a - a.mean()) / (a.std() + 1e-12)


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
    theta = np.random.default_rng(0).standard_normal((Z.shape[1], DIM)).astype(np.float32)
    own = np.exp(1j * (SIGMA * (Z @ theta))).astype(np.complex64)

    def feats(idx):
        parts = [own[idx], Aout[idx] @ own, Ain[idx] @ own]
        return np.hstack([x for p in parts for x in (p.real, p.imag)]).astype(np.float32)

    names = ["enc", "gbm", "gbm_trval", "rank_avg", "stack"]
    res = {k: [] for k in names}
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        sub = np.concatenate([tr[y[tr] == 1], np.random.default_rng(seed).choice(tr[y[tr] == 0], size=60000, replace=False)])
        import torch

        net = train_mlp(feats(sub), y[sub], feats(va), y[va], seed)
        with torch.no_grad():
            enc_va = net(torch.from_numpy(feats(va))).squeeze(1).numpy()
            enc_te = net(torch.from_numpy(feats(te))).squeeze(1).numpy()
        best = None
        for lr, leaves, l2 in GRID:
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(RN[tr], y[tr])
            ap_va = average_precision_score(y[va], m.predict_proba(RN[va])[:, 1])
            if best is None or ap_va > best[0]:
                best = (ap_va, m.predict_proba(RN[va])[:, 1], m.predict_proba(RN[te])[:, 1], (lr, leaves, l2))
        _, gbm_va, gbm_te, (blr, bleaves, bl2) = best
        # control: the same configuration retrained on train + validation (the stack also uses the validation labels)
        tv = np.concatenate([tr, va])
        gtv = HistGradientBoostingClassifier(learning_rate=blr, max_leaf_nodes=bleaves, l2_regularization=bl2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(RN[tv], y[tv])
        sc = {"enc": enc_te, "gbm": gbm_te, "gbm_trval": gtv.predict_proba(RN[te])[:, 1]}
        sc["rank_avg"] = rankdata(enc_te) + rankdata(gbm_te)
        # stack: logistic on z-scored logit scores, fitted on validation
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        Fva = np.c_[z(enc_va), z(lg(gbm_va))]
        Fte = np.c_[(enc_te - enc_va.mean()) / (enc_va.std() + 1e-12), (lg(gbm_te) - lg(gbm_va).mean()) / (lg(gbm_va).std() + 1e-12)]
        st = LogisticRegression(C=1.0).fit(Fva, y[va])
        sc["stack"] = st.decision_function(Fte)
        for k in names:
            res[k].append((average_precision_score(y[te], sc[k]), aa.topk_recall(y[te], sc[k])))
        print(f"  seed {seed}: " + "  ".join(f"{k} AP {res[k][-1][0]:.3f}" for k in names) + f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"\nD={DIM}, {len(SEEDS)} seed(s), mean test (sd of AP across seeds)")
    for k in names:
        a = np.array(res[k])
        print(f"  {k:<9} AP {a[:,0].mean():.3f} (sd {a[:,0].std():.3f})  recall@1% {a[:,1].mean():.3f}")


if __name__ == "__main__":
    main()
