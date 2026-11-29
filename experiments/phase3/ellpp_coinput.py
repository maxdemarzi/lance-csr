"""Common-input cluster label features for Elliptic++ (internal use only, see DATASETS.md); inspired by the shared-key track record and label-homophily gate of the tabicl scaling work.
Addresses that are inputs of the same transaction are assumed to share an owner (common-input-ownership heuristic); clusters are connected components of the address-transaction input graph over ALL steps (transactions with more than MAXIN input addresses are skipped, as coinjoin-like).
For a labelled row (address, step s): over the OTHER addresses of its cluster whose label is usable (the address first appeared >= LAG=3 steps before s; optionally FROZEN: only labels of addresses first seen in steps <= 34), count illicit, count licit, share illicit (NaN when none), plus log cluster size.
Own label never enters (self-exclusion by subtracting own contribution). Outputs data/ellpp_cache/groups3.npz aligned with groups.npz. Controls: label_homophily of the clusters, and PERM=1 shuffles the address labels (features should then carry no signal).
Usage: python ellpp_coinput.py   (env PERM=1 for the control; writes groups3.npz or groups3_perm.npz)"""
import os, time
import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from suffstat_pp import D as DDIR
CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
LAG, MAXIN = 3, 100
PERM = os.environ.get("PERM") == "1"
t0 = time.perf_counter()
g = np.load(os.path.join(CACHE, "groups.npz"), allow_pickle=True)
addr, step, y = g["addr"], g["step"], g["y"]
ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique()
cnt = ain.group_by("txId").len()
ain = ain.join(cnt.filter(pl.col("len") <= MAXIN).select("txId"), on="txId")
ids = pl.concat([ain["input_address"].alias("a"), pl.Series("a", addr)]).unique().to_frame("a").with_row_index("aid")
ain = ain.join(ids.rename({"a": "input_address", "aid": "ai"}), on="input_address")
tx = ain["txId"].unique().to_frame("txId").with_row_index("ti")
ain = ain.join(tx, on="txId")
na, nt = ids.height, tx.height
B = sparse.csr_matrix((np.ones(ain.height, np.float32), (ain["ai"].to_numpy(), na + ain["ti"].to_numpy())), shape=(na + nt, na + nt))
ncomp, comp_all = connected_components(B + B.T, directed=False)
comp = comp_all[:na]
size = np.bincount(comp)
row_aid = pl.DataFrame({"a": addr}).join(ids.rename({"aid": "ai"}), on="a", how="left")["ai"].to_numpy()
rcomp = comp[row_aid]
print(f"{na:,} addresses, {nt:,} transactions, {ncomp:,} clusters; largest {size.max():,}; labelled rows in a cluster of size > 1: {np.mean(size[rcomp] > 1):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
# address-level label and first step
df = pl.DataFrame({"ai": row_aid, "s": step, "y": y})
ad = df.group_by("ai").agg(pl.col("s").min().alias("f"), pl.col("y").max().alias("y"))
ai, f, ya = ad["ai"].to_numpy(), ad["f"].to_numpy(), ad["y"].to_numpy()
if PERM:
    ya = np.random.default_rng(0).permutation(ya)
ac = comp[ai]
# homophily of labels among labelled addresses within a cluster
lab = pl.DataFrame({"c": ac, "y": ya}).group_by("c").agg(pl.len().alias("n"), pl.col("y").sum().alias("p")).filter(pl.col("n") > 1)
same = (lab["p"] * (lab["p"] - 1) / 2 + (lab["n"] - lab["p"]) * (lab["n"] - lab["p"] - 1) / 2).sum()
pairs = (lab["n"] * (lab["n"] - 1) / 2).sum()
P = ya.mean()
print(f"cluster label homophily: {same/pairs:.3f} of within-cluster labelled pairs share a label (chance {P**2 + (1-P)**2:.3f}); {int(pairs):,} pairs in {lab.height:,} clusters", flush=True)
own_f = pl.DataFrame({"ai": row_aid}).join(ad.rename({"f": "f0"}), on="ai", how="left")
rows_y_addr = own_f["y"].to_numpy()
out = {}
for frozen in (False, True):
    F = np.zeros((len(y), 4), np.float32)
    for s in np.unique(step):
        usable = (f <= s - LAG) & ((f <= 34) if frozen else True)
        ci = np.bincount(ac[usable & (ya == 1)], minlength=ncomp).astype(np.float64)
        cl = np.bincount(ac[usable & (ya == 0)], minlength=ncomp).astype(np.float64)
        r = np.where(step == s)[0]
        oi, ol = ci[rcomp[r]].copy(), cl[rcomp[r]].copy()
        # self-exclusion: own address counted if usable
        own_usable = (own_f["f0"].to_numpy()[r] <= s - LAG) & ((own_f["f0"].to_numpy()[r] <= 34) if frozen else True)
        # own label as used in the cluster counts is ya (permuted under PERM); look it up
        yo = pl.DataFrame({"ai": row_aid[r]}).join(pl.DataFrame({"ai": ai, "yy": ya}), on="ai", how="left")["yy"].to_numpy()
        oi -= own_usable * (yo == 1); ol -= own_usable * (yo == 0)
        sh = np.where(oi + ol > 0, oi / np.maximum(oi + ol, 1), np.nan)
        F[r] = np.stack([np.log1p(oi), np.log1p(ol), sh, np.log1p(size[rcomp[r]])], axis=1)
    out["coclu_frozen" if frozen else "coclu"] = F
    print(f"{'frozen' if frozen else 'rolling'}: rows with a usable illicit peer {np.mean(F[:,0] > 0):.3f}, any labelled peer {np.mean(~np.isnan(F[:,2])):.3f}, test rows with a labelled peer {np.mean(~np.isnan(F[step >= 35, 2])):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
np.savez(os.path.join(CACHE, "groups3_perm.npz" if PERM else "groups3.npz"), **out)
print("total")
