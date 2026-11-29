"""Hops to the nearest known-illicit address (internal use only, see DATASETS.md); the min-plus / 'hops to nearest positive' idea of the tabicl scaling fork.
Directed address graph from transactions: input address -> output address, links dated by the transaction's step; for a row at step s only links of transactions with step <= s are used (no future structure).
Sources: addresses labelled illicit whose first appearance is >= LAG=3 steps before s (FROZEN: and <= step 34). fwd = hops (1..3, 4 = none) along links to the nearest source, bwd = same against the link direction.
Rows whose own address already appeared at an earlier step get NaN (their own label could otherwise reach them through a 2-cycle); new-address rows have no own label in the source set. PERM=1 shuffles address labels (control).
Writes data/ellpp_cache/groups4[_perm].npz with dist (rolling) and dist_frozen, aligned with groups.npz. Usage: python ellpp_dist.py"""
import os, time
import numpy as np
import polars as pl
from scipy import sparse
from suffstat_pp import D as DDIR
CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
LAG, CAP, KMAX = 3, 2500, 3
PERM = os.environ.get("PERM") == "1"
t0 = time.perf_counter()
g = np.load(os.path.join(CACHE, "groups.npz"), allow_pickle=True)
addr, step, y = g["addr"], g["step"], g["y"]
txs = pl.read_csv(os.path.join(DDIR, "txs_features.csv"), columns=["txId", "Time step"]).rename({"Time step": "ts"})
ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique().rename({"input_address": "a"})
aout = pl.read_csv(os.path.join(DDIR, "TxAddr_edgelist.csv")).unique().rename({"output_address": "b"})
ni, no = ain.group_by("txId").len().rename({"len": "ni"}), aout.group_by("txId").len().rename({"len": "no"})
ok = ni.join(no, on="txId").filter(pl.col("ni") * pl.col("no") <= CAP).select("txId")
pairs = ain.join(ok, on="txId").join(aout, on="txId").join(txs, on="txId").select("a", "b", "ts").unique()
ids = pl.concat([pairs["a"].alias("x"), pairs["b"].alias("x"), pl.Series("x", addr)]).unique().to_frame("x").with_row_index("i")
pairs = pairs.join(ids.rename({"x": "a", "i": "ai"}), on="a").join(ids.rename({"x": "b", "i": "bi"}), on="b").filter(pl.col("ai") != pl.col("bi")).sort("ts")
n = ids.height
src, dst, pts = pairs["ai"].to_numpy(), pairs["bi"].to_numpy(), pairs["ts"].to_numpy()
print(f"{n:,} address nodes, {len(src):,} dated links ({time.perf_counter()-t0:.0f}s)", flush=True)
row_ai = pl.DataFrame({"x": addr}).join(ids, on="x", how="left")["i"].to_numpy()
df = pl.DataFrame({"ai": row_ai, "s": step, "y": y})
ad = df.group_by("ai").agg(pl.col("s").min().alias("f"), pl.col("y").max().alias("y"))
ai, f, ya = ad["ai"].to_numpy(), ad["f"].to_numpy(), ad["y"].to_numpy()
if PERM:
    ya = np.random.default_rng(0).permutation(ya)
first = np.full(n, 10**6); first[ai] = f
out = {}
for frozen in (False, True):
    F = np.full((len(y), 2), np.nan, np.float32)
    for s in np.unique(step):
        m = pts <= s
        L = sparse.csr_matrix((np.ones(m.sum(), np.float32), (src[m], dst[m])), shape=(n, n))
        LT = L.T.tocsr()
        use = (f <= s - LAG) & (ya == 1) & ((f <= 34) if frozen else True)
        S = np.zeros(n, np.float32); S[ai[use]] = 1
        r = np.where((step == s) & (first[row_ai] >= s))[0]  # new-address rows only
        for col, M in enumerate((L, LT)):
            reach = S.copy(); h = np.full(n, 4, np.float32)
            for k in range(1, KMAX + 1):
                reach = ((M @ reach) > 0).astype(np.float32)
                h = np.where((h == 4) & (reach > 0), k, h)
            F[r, col] = h[row_ai[r]]
    out["dist_frozen" if frozen else "dist"] = F
    print(f"{'frozen' if frozen else 'rolling'}: new-address rows {np.mean(~np.isnan(F[:,0])):.3f}; share within 3 hops (fwd) {np.nanmean(F[:,0] < 4):.3f}, (bwd) {np.nanmean(F[:,1] < 4):.3f}; test rows within 3 hops {np.nanmean(F[step>=35,0] < 4):.3f}/{np.nanmean(F[step>=35,1] < 4):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
np.savez(os.path.join(CACHE, "groups4_perm.npz" if PERM else "groups4.npz"), **out)
print("total")
