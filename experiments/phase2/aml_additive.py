"""AMLworld accounts: an ADDITIVE hypervector model with exact per-feature attribution versus boosting + TreeSHAP (internal use, see DATASETS.md).

The joint-kernel (product) encoder used elsewhere cannot be split into exact per-feature terms. This script tests the alternative whose score IS an exact sum
over features: each of the 30 inputs (10 own features, mean-out and mean-in neighbour means; rank-to-normal) gets its own random Fourier encoding
phi_c(x) = [cos(w_j x), sin(w_j x)], w_j ~ N(0, s^2); the head is logistic regression on the concatenation. Score = b + sum_c w_c . phi_c(x_c), so the
exact attribution of feature c is a_c = w_c . phi_c(x_c) (a generalised additive model with random Fourier shape functions).
Part A  accuracy: test AP of the additive model vs LightGBM (same split protocol as aml_ensemble.py; s and C chosen on validation AP).
Part B  deletion test on test-set true positives: delete (set to the training median) the top-k features by attribution, k = 1..5, and measure the drop in
        each model's score. Attributions: additive_exact (own model), treeshap (LightGBM pred_contrib), random. Each ordering is scored under BOTH models.
        Reported: AOPC and the normalised AOPC (method - random) / (greedy oracle - random), where the oracle greedily removes the feature that lowers
        that model's score most.
Part C  cost: time per explained instance.
Usage: SEED=0 AML_TRANS=... python aml_additive.py   (HI-Small by default)
"""
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

SEED = int(os.environ.get("SEED", "0"))
M = 16  # frequencies per feature
K = 5
N_EXPLAIN = int(os.environ.get("N_EXPLAIN", "300"))


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, names = aa.own_features(df, n)
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    RN = np.hstack([Z, Aout @ Z, Ain @ Z]).astype(np.float32)
    fn = names + ["nbr_out_" + s for s in names] + ["nbr_in_" + s for s in names]
    C = RN.shape[1]
    tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    sub = np.concatenate([tr[y[tr] == 1], np.random.default_rng(SEED).choice(tr[y[tr] == 0], size=60000, replace=False)])
    med = np.median(RN[tr], axis=0)

    def phi(Xm, W):  # Xm: (r, C); W: (C, M) -> (r, C, 2M)
        ang = Xm[:, :, None] * W[None, :, :]
        return np.concatenate([np.cos(ang), np.sin(ang)], axis=2).astype(np.float32)

    best = None
    for s in (0.5, 1.0, 2.0):
        W = np.random.default_rng(SEED).standard_normal((C, M)).astype(np.float32) * s
        Ftr = phi(RN[sub], W).reshape(len(sub), -1)
        for c in (0.01, 0.1):
            lr = LogisticRegression(max_iter=300, C=c, class_weight="balanced").fit(Ftr, y[sub])
            ap = average_precision_score(y[va], lr.decision_function(phi(RN[va], W).reshape(len(va), -1)))
            print(f"  additive s={s} C={c}: val AP {ap:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
            if best is None or ap > best[0]:
                best = (ap, s, c, W, lr)
    _, s_best, c_best, W, lr = best
    coef = lr.coef_[0].reshape(C, 2 * M)

    def add_score(Xm):
        return lr.decision_function(phi(Xm, W).reshape(len(Xm), -1))

    gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=127, class_weight="balanced", random_state=SEED, verbose=-1).fit(RN[tr], y[tr])

    def gbm_score(Xm):
        return gb.predict(Xm, raw_score=True)

    ap_add = average_precision_score(y[te], add_score(RN[te]))
    ap_gbm = average_precision_score(y[te], gbm_score(RN[te]))
    print(f"\nPart A, test AP (seed {SEED}): additive Fourier model {ap_add:.3f} (s={s_best}, C={c_best}) | LightGBM {ap_gbm:.3f}", flush=True)

    # Part B: deletion test on true-positive test accounts
    rng = np.random.default_rng(SEED)
    pidx = te[y[te] == 1]
    pidx = rng.choice(pidx, size=min(N_EXPLAIN, len(pidx)), replace=False)
    Xp = RN[pidx]
    t1 = time.perf_counter()
    # exact per-feature contributions, measured from the deletion reference (the training median): a_c(x) - a_c(median)
    a_ref = np.einsum("rcm,cm->rc", phi(med[None, :], W), coef)
    a_add = np.einsum("rcm,cm->rc", phi(Xp, W), coef) - a_ref
    t_add = time.perf_counter() - t1
    t1 = time.perf_counter()
    a_shap = gb.predict(Xp, pred_contrib=True)[:, :-1]
    t_shap = time.perf_counter() - t1
    err = np.abs(a_add.sum(1) + add_score(med[None, :])[0] - add_score(Xp)).max()
    print(f"Part B check: additive attributions + the median's score reproduce the score to {err:.2e}", flush=True)
    orders = {"additive_exact": np.argsort(-a_add, axis=1), "treeshap": np.argsort(-a_shap, axis=1),
              "random": np.stack([rng.permutation(C) for _ in range(len(pidx))])}
    scorers = {"additive": add_score, "gbm": gbm_score}

    def drop_curve(order, sc):
        base = sc(Xp)
        out = np.zeros((len(pidx), K))
        Xd = Xp.copy()
        for k in range(K):
            Xd[np.arange(len(pidx)), order[:, k]] = med[order[:, k]]
            out[:, k] = base - sc(Xd)
        return out

    def oracle_curve(sc):
        base = sc(Xp)
        Xd = Xp.copy()
        gone = np.zeros((len(pidx), C), dtype=bool)
        out = np.zeros((len(pidx), K))
        for k in range(K):
            best_s = np.full(len(pidx), np.inf)
            best_c = np.zeros(len(pidx), dtype=int)
            for c in range(C):
                Xt = Xd.copy()
                Xt[:, c] = med[c]
                s_ = np.where(gone[:, c], np.inf, sc(Xt))
                better = s_ < best_s
                best_s[better], best_c[better] = s_[better], c
            Xd[np.arange(len(pidx)), best_c] = med[best_c]
            gone[np.arange(len(pidx)), best_c] = True
            out[:, k] = base - best_s
        return out

    print(f"\nPart B: deletion test, {len(pidx)} true-positive test accounts, delete top-k of 30 features (to the training median), k=1..{K}")
    for sname, sc in scorers.items():
        rnd = drop_curve(orders["random"], sc).mean()
        orc = oracle_curve(sc).mean()
        print(f"\n  scored by the {sname} model (mean score drop over k=1..{K}; oracle {orc:.3f}, random {rnd:.3f}):")
        for m in ("additive_exact", "treeshap"):
            a = drop_curve(orders[m], sc).mean()
            print(f"    {m:<15} AOPC {a:.3f}   normalised {(a - rnd) / (orc - rnd):.2f}")
    print(f"\nPart C: cost per explained account: additive exact {1e6*t_add/len(pidx):.1f} us, TreeSHAP (LightGBM pred_contrib, 300 trees x 127 leaves) {1e6*t_shap/len(pidx):.1f} us")
    top = np.argsort(-np.abs(a_add).mean(0))[:5]
    print("  top additive features by mean |contribution|: " + ", ".join(fn[i] for i in top))
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
