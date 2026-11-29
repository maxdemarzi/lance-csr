"""Non-IID federation on Elliptic++ (dedup, own+nb+tx inputs, internal use only): federated boosting vs the sum-only ridge when the banks differ.
Training rows (steps <= 29) are split into K=5 banks in three ways: random (IID reference, as fed_vs_boost.py), by common-input cluster (a bank owns whole clusters; clusters are label-homogeneous, so banks differ in label rate and in typology), and by quantile of the log degree (feature skew).
Methods on test AP (steps >= 35): pooled boosting | federated boosting (mean of local rank-normalised scores) | federated boosting with raw scores averaged (calibration differs across banks) | local-only mean | federated ridge (D=1024, exact sum of banks' statistics).
Usage: python fed_noniid.py"""
import os, time
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from suffstat_pp import D as DDIR, Fourier, ap, balanced_w, solve, stats
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True)
y, step, addr = g["y"], g["step"], g["addr"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
G = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
K = 5
itr = np.where(tr)[0]
# common-input clusters (as ellpp_coinput.py)
ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique()
ain = ain.join(ain.group_by("txId").len().filter(pl.col("len") <= 100).select("txId"), on="txId")
ids = pl.concat([ain["input_address"].alias("a"), pl.Series("a", addr)]).unique().to_frame("a").with_row_index("aid")
ain = ain.join(ids.rename({"a": "input_address", "aid": "ai"}), on="input_address")
tx = ain["txId"].unique().to_frame("txId").with_row_index("ti"); ain = ain.join(tx, on="txId")
na, nt = ids.height, tx.height
B = sparse.csr_matrix((np.ones(ain.height, np.float32), (ain["ai"].to_numpy(), na + ain["ti"].to_numpy())), shape=(na + nt, na + nt))
_, comp = connected_components(B + B.T, directed=False)
rcomp = comp[:na][pl.DataFrame({"a": addr}).join(ids.rename({"aid": "ai"}), on="a", how="left")["ai"].to_numpy()]
rng = np.random.default_rng(0)
perm_c = rng.permutation(rcomp.max() + 1)
split = {
    "random": rng.integers(0, K, len(itr)),
    "by cluster": perm_c[rcomp[itr]] % K,
    "by degree": np.minimum((rankdata(g["cent"][itr, 11]) / len(itr) * K).astype(int), K - 1),
}
kw = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0)
fit = lambda idx: HistGradientBoostingClassifier(**kw).fit(G[idx], y[idx])
t0 = time.perf_counter()
pooled = fit(itr)
print(f"pooled boosting: test {ap(y[te], pooled.decision_function(G[te])):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
fo = Fourier(G.shape[1], 1024, 0.005, 0); Fall = fo(G)
wfull = np.zeros(len(y)); wfull[itr] = balanced_w(y[tr])
A0, b0 = stats(Fall[itr], y[itr], wfull[itr])
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
lam = max((ap(y[va], Fall[va] @ solve(A0, b0, l_)), l_) for l_ in LAMS)[1]
print(f"pooled ridge (D=1024): test {ap(y[te], Fall[te] @ solve(A0, b0, lam)):.3f}", flush=True)
for name, bank in split.items():
    sizes = [int((bank == k).sum()) for k in range(K)]
    rate = [float(y[itr][bank == k].mean()) for k in range(K)]
    print(f"[{name}] bank sizes {sizes}; illicit share per bank {[round(r, 3) for r in rate]}", flush=True)
    sc = []
    for k in range(K):
        ii = itr[bank == k]
        if y[ii].sum() < 5:
            continue
        sc.append(fit(ii).decision_function(G[te]))
    print(f"  local-only boosting (mean over {len(sc)} banks with >= 5 positives): {np.mean([ap(y[te], s) for s in sc]):.3f}", flush=True)
    print(f"  federated boosting, rank-normalised average: {ap(y[te], np.mean([rankdata(s) for s in sc], axis=0)):.3f}", flush=True)
    print(f"  federated boosting, raw score average: {ap(y[te], np.mean(sc, axis=0)):.3f}", flush=True)
    A = np.zeros_like(A0); b = np.zeros_like(b0)
    for k in range(K):
        ii = itr[bank == k]
        a_, b_ = stats(Fall[ii], y[ii], wfull[ii]); A += a_; b += b_
    print(f"  federated ridge (exact sum of banks): {ap(y[te], Fall[te] @ solve(A, b, lam)):.3f} (pooled ridge identical to {np.abs(solve(A, b, lam) - solve(A0, b0, lam)).max():.1e})", flush=True)
print("total")
