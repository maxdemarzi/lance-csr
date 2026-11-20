"""Phase 2 candidate: better numeric encoding for hypervectors on the AMLworld account task.

Instead of rank-bucketing own features into 10 bins with independent (or level) codes, encode each continuous
feature with fractional power encoding (FPE) in an FHRR space: value(x) = exp(i * theta * x) with theta drawn
from N(0, sigma^2) per dimension. Inner products then approximate an RBF kernel exp(-sigma^2 (x - y)^2 / 2), so
nearby values are similar and the encoding is not quantised. Roles are random phasors; a node is
sum_r role_r * value_r(x_r) (own facts). Neighbour aggregation averages the neighbours' own vectors, which is a
kernel mean embedding of the neighbours' feature distribution (out- and in-neighbours kept separate, like the
permuted hops in the MAP version).

Compared with (all use the same 60/20/20 stratified account split, 3 seeds, test-only metrics):
  fpe_lr      : logistic regression on [own, mean-out, mean-in] FPE vectors (real and imaginary parts)
  lr_rawnb    : logistic regression on standardised log features [own, mean-out, mean-in] (30 features)
  gbm_rawnb   : boosting on the same 30 features
  gbm_raw     : boosting on own raw features only (previous best own-only baseline)
Data: IBM AMLworld HI-Small (internal use, see DATASETS.md).
"""
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

import aml_accounts as aa

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SIGMAS = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.5, 1.0, 2.0]
TRANSFORM = sys.argv[5] if len(sys.argv) > 5 else "zclip"  # zclip | quantile (rank-gauss, fitted on all accounts, unsupervised)
HOPS = int(sys.argv[4]) if len(sys.argv) > 4 else 1  # 2 adds 2-hop mean embeddings (out-out, in-in)
MODE = sys.argv[3] if len(sys.argv) > 3 else "sum"  # sum = additive kernel over roles; prod = bind all roles (joint RBF)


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
    if TRANSFORM == "quantile":
        from sklearn.preprocessing import QuantileTransformer

        Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    else:
        Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-9)
        Z = np.clip(Z, -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    print(f"{n:,} accounts, {int(y.sum()):,} positive, {len(e):,} edges; D={DIM}", flush=True)

    # raw-feature baselines with neighbour means
    RN = np.hstack([Z, Aout @ Z, Ain @ Z])

    rng = np.random.default_rng(0)
    R = Z.shape[1]
    role_phase = rng.uniform(0, 2 * np.pi, (R, DIM)).astype(np.float32)
    base_theta = rng.standard_normal((R, DIM)).astype(np.float32)

    def fpe_features(sigma):
        if MODE == "prod":
            # bind the value phasors of all roles: exp(i * sum_r sigma*theta_r*x_r) = random Fourier features of x,
            # whose inner product is the joint RBF kernel prod_r exp(-sigma^2 (x_r - y_r)^2 / 2)
            phase = np.zeros((n, DIM), dtype=np.float32)
            for r in range(R):
                phase += sigma * Z[:, r : r + 1] * base_theta[r][None, :]
            return np.exp(1j * phase).astype(np.complex64)
        own = np.zeros((n, DIM), dtype=np.complex64)
        for r in range(R):
            own += np.exp(1j * (role_phase[r][None, :] + sigma * Z[:, r : r + 1] * base_theta[r][None, :])).astype(np.complex64)
        own /= np.sqrt(R)
        return own

    res = {}
    for sigma in SIGMAS:
        own = fpe_features(sigma)

        if HOPS == 2:
            out_full, in_full = (Aout @ own).astype(np.complex64), (Ain @ own).astype(np.complex64)

        def feats(idx):
            if HOPS == 2:
                out, inn = out_full[idx], in_full[idx]
                out2, in2 = Aout[idx] @ out_full, Ain[idx] @ in_full
                parts = [own[idx], out, inn, out2, in2]
            else:
                out, inn = Aout[idx] @ own, Ain[idx] @ own  # neighbour means computed only for the rows we need
                parts = [own[idx], out, inn]
            return np.hstack([x for p in parts for x in (p.real, p.imag)])

        for seed in (0, 1, 2):
            tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
            tr, _ = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
            ytr, yte = y[tr], y[te]
            sub = np.concatenate([tr[ytr == 1], np.random.default_rng(seed).choice(tr[ytr == 0], size=60000, replace=False)])
            lr = LogisticRegression(max_iter=400, C=0.1, class_weight="balanced").fit(feats(sub), y[sub])
            s = lr.decision_function(feats(te))
            res.setdefault(f"fpe_{MODE}_h{HOPS}_{TRANSFORM}_lr sigma={sigma}", []).append((average_precision_score(yte, s), aa.topk_recall(yte, s)))
            if sigma == SIGMAS[0]:
                for name, fit in (
                    ("lr_rawnb", lambda: LogisticRegression(max_iter=500, C=1.0, class_weight="balanced").fit(RN[tr], ytr)),
                    ("gbm_rawnb", lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(RN[tr], ytr)),
                    ("gbm_raw", lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(Z[tr], ytr)),
                ):
                    m = fit()
                    sc = m.decision_function(RN[te] if "nb" in name else Z[te]) if hasattr(m, "decision_function") else m.predict_proba(RN[te] if "nb" in name else Z[te])[:, 1]
                    res.setdefault(name, []).append((average_precision_score(yte, sc), aa.topk_recall(yte, sc)))
        print(f"sigma {sigma} done ({time.perf_counter()-t0:.0f}s)", flush=True)
        del own
    print(f"\nD={DIM} complex per component (3 components); prevalence {100*y.mean():.2f}%  (mean over 3 seeds)")
    print(f"{'method':<22} {'AP':>7} {'recall@top1%':>13}")
    for k, v in res.items():
        a = np.array(v)
        print(f"{k:<22} {a[:,0].mean():>7.3f} {a[:,1].mean():>13.3f}   (AP sd {a[:,0].std():.3f})")


if __name__ == "__main__":
    main()
