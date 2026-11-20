"""Literature-driven test: Nystrom (data-adaptive) features instead of random Fourier features (NysHD, AAAI 2025).

Same task, split, metric and readout as aml_numeric_fpe.py (AMLworld HI-Small accounts, 60/20/20 stratified, 3
seeds, AP and recall@top1%, logistic regression on [own, mean-out, mean-in] embeddings). The encoder is the RBF
Nystrom map  phi(x) = K(x, L) K(L, L)^(-1/2)  with landmarks L chosen either uniformly at random from the training
accounts or as k-means centres, versus the random Fourier features (FPE joint-RBF) we used before, at the same
number of real dimensions per component. Kernel: exp(-gamma ||x - y||^2) with gamma = sigma^2 / 2 (sigma = 0.5,
the best FPE setting, so the kernels are directly comparable).
Reference points from earlier runs: FPE joint-RBF D=1024 complex (2048 real) sigma 0.5: AP 0.235;
boosting on own + neighbour means 0.284.
"""
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

import aml_accounts as aa

M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024  # landmarks = real dims per component
SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5


def rbf(X, L, gamma):
    x2 = (X**2).sum(axis=1)[:, None]
    l2 = (L**2).sum(axis=1)[None, :]
    return np.exp(-gamma * np.maximum(x2 + l2 - 2 * X @ L.T, 0))


def nystrom_map(Z, L, gamma, chunk=50000):
    KLL = rbf(L, L, gamma).astype(np.float64)
    w, V = np.linalg.eigh(KLL + 1e-6 * np.eye(len(L)))
    W = (V / np.sqrt(np.maximum(w, 1e-8))) @ V.T  # K(L,L)^(-1/2)
    out = np.empty((len(Z), len(L)), dtype=np.float32)
    for i in range(0, len(Z), chunk):
        out[i : i + chunk] = (rbf(Z[i : i + chunk], L, gamma) @ W).astype(np.float32)
    # phi has unit norm (k(x,x)=1) while the FPE features have norm sqrt(D); rescale so the same logistic-regression
    # regularisation (C) means the same thing for both encoders
    return out * np.float32(np.sqrt(len(L)))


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
    Z = np.clip((Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-9), -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    gamma = SIGMA**2 / 2
    print(f"{n:,} accounts; Nystrom M={M} sigma={SIGMA} gamma={gamma:.3f}", flush=True)

    res = {}
    for seed in (0, 1, 2):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, _ = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        ytr, yte = y[tr], y[te]
        sub = np.concatenate([tr[ytr == 1], np.random.default_rng(seed).choice(tr[ytr == 0], size=60000, replace=False)])
        rng = np.random.default_rng(seed)
        landmark_sets = {
            "uniform": Z[rng.choice(tr, size=M, replace=False)],
            "kmeans": MiniBatchKMeans(n_clusters=M, random_state=seed, n_init=1, batch_size=8192, max_iter=50).fit(Z[rng.choice(tr, size=100000, replace=False)]).cluster_centers_.astype(np.float32),
        }
        for name, L in landmark_sets.items():
            Phi = nystrom_map(Z, L, gamma)

            def feats(idx):
                return np.hstack([Phi[idx], Aout[idx] @ Phi, Ain[idx] @ Phi])

            lr = LogisticRegression(max_iter=400, C=0.1, class_weight="balanced").fit(feats(sub), y[sub])
            s = lr.decision_function(feats(te))
            res.setdefault(f"nystrom_{name}", []).append((average_precision_score(yte, s), aa.topk_recall(yte, s)))
            del Phi
        print(f"seed {seed} done ({time.perf_counter()-t0:.0f}s): " + ", ".join(f"{k} AP={v[-1][0]:.3f}" for k, v in res.items()), flush=True)

    print(f"\nM={M} landmarks, sigma={SIGMA}; prevalence {100*y.mean():.2f}% (mean over 3 seeds)")
    print(f"{'method':<18} {'AP':>7} {'recall@top1%':>13}")
    for k, v in res.items():
        a = np.array(v)
        print(f"{k:<18} {a[:,0].mean():>7.3f} {a[:,1].mean():>13.3f}   (AP sd {a[:,0].std():.3f})")


if __name__ == "__main__":
    main()
