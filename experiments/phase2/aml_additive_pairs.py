"""AMLworld accounts: closing the additive model's accuracy gap with pairwise terms, and an EBM baseline (internal use, see DATASETS.md).

Extends aml_additive.py. Models on the same 30 inputs and split (stratified 60/20/20; train subsample = all positives + 60,000 negatives):
  add        additive random-Fourier model (per-feature encoding, logistic head), as before
  add_pairs  add + pairwise random-Fourier terms on P feature pairs (each pair term encodes the 2-D point (x_i, x_j)); still an exact sum of terms
  ebm        Explainable Boosting Machine (interpret; shape functions + pairwise interactions): the standard exact-additive-with-interactions model
  gbm        LightGBM (300 trees, 127 leaves) + TreeSHAP as the accuracy reference
The pairs for add_pairs are the P interaction terms the EBM selected (FAST), so the comparison is about the term encoding, not pair discovery.
Accuracy: test AP. Deletion test (300 true-positive test accounts, delete top-5 of 30 features to the training median, normalised AOPC against a greedy oracle):
per-feature attribution = term contribution relative to the median, a pair term's contribution split equally between its two features (not a Shapley split).
Usage: SEED=0 python aml_additive_pairs.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from interpret.glassbox import ExplainableBoostingClassifier
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

SEED = int(os.environ.get("SEED", "0"))
M, M2, K = 16, 24, 5
P_MAX = int(os.environ.get("PAIRS", "20"))
N_EXPLAIN = 300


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
    C = RN.shape[1]
    tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    sub = np.concatenate([tr[y[tr] == 1], np.random.default_rng(SEED).choice(tr[y[tr] == 0], size=60000, replace=False)])
    med = np.median(RN[tr], axis=0).astype(np.float32)

    ebm = ExplainableBoostingClassifier(interactions=P_MAX, random_state=SEED, n_jobs=-1).fit(RN[sub], y[sub])
    pairs = [t for t in ebm.term_features_ if len(t) == 2][:P_MAX]
    print(f"EBM fitted ({time.perf_counter()-t0:.0f}s); {len(pairs)} pair terms selected", flush=True)

    def feats(Xm, W1, W2):
        a1 = Xm[:, :, None] * W1[None]
        # per-feature layout (cos and sin of one feature adjacent) so term contributions can be read as (feature, 2M) groups
        blocks = [np.concatenate([np.cos(a1), np.sin(a1)], axis=2).reshape(len(Xm), -1)]
        if pairs:
            ii, jj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            a2 = Xm[:, ii, None] * W2[None, :, :, 0] + Xm[:, jj, None] * W2[None, :, :, 1]
            blocks.append(np.concatenate([np.cos(a2), np.sin(a2)], axis=2).reshape(len(Xm), -1))
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def fit_fourier(use_pairs, label):
        best = None
        for s in (1.0, 2.0):
            g = np.random.default_rng(SEED)
            W1 = g.standard_normal((C, M)).astype(np.float32) * s
            W2 = g.standard_normal((len(pairs), M2, 2)).astype(np.float32) * s
            F = feats(RN[sub], W1, W2) if use_pairs else None
            if not use_pairs:
                saved = list(pairs)
                pairs.clear()
                F = feats(RN[sub], W1, W2)
                pairs.extend(saved)
            for c in (0.03, 0.1):
                lr = LogisticRegression(max_iter=300, C=c, class_weight="balanced").fit(F, y[sub])
                if use_pairs:
                    Fv = feats(RN[va], W1, W2)
                else:
                    saved = list(pairs)
                    pairs.clear()
                    Fv = feats(RN[va], W1, W2)
                    pairs.extend(saved)
                ap = average_precision_score(y[va], lr.decision_function(Fv))
                print(f"  {label} s={s} C={c}: val AP {ap:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
                if best is None or ap > best[0]:
                    best = (ap, W1, W2, lr)
        return best

    _, W1a, W2a, lra = fit_fourier(False, "add")
    _, W1p, W2p, lrp = fit_fourier(True, "add_pairs")
    gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=127, class_weight="balanced", random_state=SEED, verbose=-1).fit(RN[tr], y[tr])

    def add_score(Xm):
        saved = list(pairs)
        pairs.clear()
        out = lra.decision_function(feats(Xm, W1a, W2a))
        pairs.extend(saved)
        return out

    def pair_score(Xm):
        return lrp.decision_function(feats(Xm, W1p, W2p))

    def ebm_score(Xm):
        return ebm.decision_function(Xm)

    def gbm_score(Xm):
        return gb.predict(Xm, raw_score=True)

    scorers = {"add": add_score, "add_pairs": pair_score, "ebm": ebm_score, "gbm": gbm_score}
    print("\nTest AP (seed %d): " % SEED + " | ".join(f"{k} {average_precision_score(y[te], f(RN[te])):.3f}" for k, f in scorers.items()), flush=True)

    rng = np.random.default_rng(SEED)
    pidx = rng.choice(te[y[te] == 1], size=N_EXPLAIN, replace=False)
    Xp = RN[pidx]

    def split_terms(contrib, feature_lists):
        a = np.zeros((contrib.shape[0], C))
        for t, fl in enumerate(feature_lists):
            for f in fl:
                a[:, f] += contrib[:, t] / len(fl)
        return a

    # exact per-term contributions relative to the median, for the two Fourier models and the EBM
    ref = med[None, :]
    coef_a = lra.coef_[0]
    saved = list(pairs)
    pairs.clear()
    d_add = (feats(Xp, W1a, W2a) - feats(ref, W1a, W2a)) * coef_a[None, :]
    pairs.extend(saved)
    a_add = d_add.reshape(len(Xp), C, 2 * M).sum(2)
    d_p = (feats(Xp, W1p, W2p) - feats(ref, W1p, W2p)) * lrp.coef_[0][None, :]
    n1 = C * 2 * M
    a_pairs_core = d_p[:, :n1].reshape(len(Xp), C, 2 * M).sum(2)
    pair_contrib = d_p[:, n1:].reshape(len(Xp), len(pairs), 2 * M2).sum(2)
    a_pair = a_pairs_core.copy()
    for t, (i, j) in enumerate(pairs):
        a_pair[:, i] += pair_contrib[:, t] / 2
        a_pair[:, j] += pair_contrib[:, t] / 2
    a_ebm = split_terms(ebm.eval_terms(Xp) - ebm.eval_terms(ref), ebm.term_features_)
    a_shap = gb.predict(Xp, pred_contrib=True)[:, :-1]
    orders = {"add_exact": a_add, "add_pairs_exact": a_pair, "ebm_exact": a_ebm, "treeshap": a_shap}
    orders = {k: np.argsort(-v, axis=1) for k, v in orders.items()}
    orders["random"] = np.stack([rng.permutation(C) for _ in range(len(Xp))])

    def curve(order, sc):
        base = sc(Xp)
        out, Xd = np.zeros((len(Xp), K)), Xp.copy()
        for k in range(K):
            Xd[np.arange(len(Xp)), order[:, k]] = med[order[:, k]]
            out[:, k] = base - sc(Xd)
        return out

    def oracle(sc):
        base = sc(Xp)
        Xd, gone, out = Xp.copy(), np.zeros((len(Xp), C), bool), np.zeros((len(Xp), K))
        for k in range(K):
            bs, bc = np.full(len(Xp), np.inf), np.zeros(len(Xp), int)
            for c in range(C):
                Xt = Xd.copy()
                Xt[:, c] = med[c]
                s_ = np.where(gone[:, c], np.inf, sc(Xt))
                b = s_ < bs
                bs[b], bc[b] = s_[b], c
            Xd[np.arange(len(Xp)), bc] = med[bc]
            gone[np.arange(len(Xp)), bc] = True
            out[:, k] = base - bs
        return out

    print(f"\nDeletion test, {len(Xp)} true-positive test accounts; normalised AOPC = (method - random) / (oracle - random)", flush=True)
    for sname, sc in scorers.items():
        rnd, orc = curve(orders["random"], sc).mean(), oracle(sc).mean()
        row = "  ".join(f"{m} {(curve(o, sc).mean() - rnd) / (orc - rnd):.2f}" for m, o in orders.items() if m != "random")
        print(f"  scored by {sname:<9}: {row}   (oracle {orc:.2f}, random {rnd:.2f})", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
