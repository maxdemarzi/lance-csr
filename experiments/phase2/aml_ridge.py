"""AMLworld accounts: does the small-bandwidth sum-only ridge (the Elliptic++ finding) change the encoder-vs-boosting comparison on the original headline task? (internal use, see DATASETS.md)

Same task, features and splits as aml_ensemble.py: own features and neighbour means RN = [Z, mean-out Z, mean-in Z] (30 rank-normal inputs); stratified 60/20/20 splits (3 seeds). Ridge (sufficient statistics, class-balanced
weights over the full training split) on random Fourier features of RN, D=1024, bandwidth in {0.02, 0.05, 0.1, 0.2, 0.35}, lambda on validation AP. References (HI-Small, seed-averaged): tuned boosting 0.291, encoder + MLP head 0.275-0.280,
product-kernel logistic head 0.246, stack of encoder and boosting 0.315.
Usage: python aml_ridge.py   (AML_TRANS selects the dataset)
"""
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

sys.path.insert(0, "../phase3")
from suffstat_pp import Fourier, balanced_w, solve, stats  # noqa: E402

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    RN = np.hstack([Z, Aout @ Z, Ain @ Z]).astype(np.float32)
    print(f"{n:,} accounts, {int(y.sum()):,} positives, {RN.shape[1]} inputs ({time.perf_counter()-t0:.0f}s)", flush=True)
    for sigma in (0.02, 0.05, 0.1, 0.2, 0.35):
        vals, tests = [], []
        for seed in range(3):
            tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
            tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
            fo = Fourier(RN.shape[1], 1024, sigma, seed)
            Ftr, Fva, Fte = fo(RN[tr]), fo(RN[va]), fo(RN[te])
            Am, bm = stats(Ftr, y[tr], balanced_w(y[tr]))
            v, l = max((average_precision_score(y[va], Fva @ solve(Am, bm, l_)), l_) for l_ in LAMS)
            vals.append(v)
            tests.append(average_precision_score(y[te], Fte @ solve(Am, bm, l)))
        print(f"  ridge sigma {sigma}: val AP {np.mean(vals):.3f}, test AP {np.mean(tests):.3f} (sd {np.std(tests):.3f}) {np.round(tests,3).tolist()} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
