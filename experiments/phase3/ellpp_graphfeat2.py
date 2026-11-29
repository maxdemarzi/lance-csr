"""Second set of Elliptic++ graph feature groups (internal use only, see DATASETS.md), aligned with groups.npz of ellpp_graphfeat.py (same labelled rows, same order). Needs the graph files of a SKIP_GROUPS=1 run.

  nlab   neighbour labels from the past ('guilt by association'): for every row, among its dated same-step out- and in-neighbours, the number whose address is labelled illicit, the number labelled licit, and the share
         illicit among the labelled ones, counting a neighbour only if its address first appeared at least LAG=3 steps earlier (label assumed observable by then; the rule is the same for train and test rows) (6)
  txs    two-level model: a transaction classifier (HistGradientBoosting on the 182 rank-normal transaction features, labelled transactions class 1 or 2) is trained on transactions of steps <= 29 (cross-fitted for steps <= 29:
         held-out fold = step mod 5, so training rows never see an in-sample score; transactions of later steps scored by the model fitted on all steps <= 29); the address features are the mean and the max predicted illicit
         probability over the transactions it is an input of and an output of at that step, and the counts (6)
  chain  pass-through ('peeling chain') features: with pt = nodes of in-degree 1 and out-degree 1, the share of out-neighbours that are pass-through and the same propagated 2 and 3 hops forward, and the backward versions (8)
Usage: python ellpp_graphfeat2.py   (writes data/ellpp_cache/groups2.npz)
"""
import os
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from ellpp_graphfeat import CACHE, rn
from suffstat_pp import D as DDIR

LAG = 3


def main():
    t0 = time.perf_counter()
    A = sparse.load_npz(os.path.join(CACHE, "A.npz")).tocsr()
    m = np.load(os.path.join(CACHE, "graph_meta.npz"), allow_pickle=True)
    lab, y, step, addr = m["lab"], m["y"], m["step"], m["addr"]
    n = A.shape[0]
    d_out, d_in = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    Ao, Ai = inv(d_out) @ A, inv(d_in) @ A.T.tocsr()
    # ---- neighbour labels from the past
    first = pl.DataFrame({"a": addr, "s": step}).group_by("a").agg(pl.col("s").min().alias("first"))
    first_row = pl.DataFrame({"a": addr}).join(first, on="a", how="left")["first"].to_numpy()
    usable = (first_row <= step - LAG)
    ill, lic = ((y == 1) & usable).astype(np.float32), ((y == 0) & usable).astype(np.float32)
    nl = []
    for M in (A, A.T.tocsr()):
        ci, cl = M @ ill, M @ lic
        nl += [ci, cl, ci / np.maximum(ci + cl, 1.0)]
    nlab = np.log1p(np.stack(nl, axis=1))
    nlab[:, [2, 5]] = np.expm1(nlab[:, [2, 5]])  # shares stay shares
    print(f"neighbour-label features built; rows with a usable illicit out/in neighbour {np.mean(nl[0] > 0):.3f}/{np.mean(nl[3] > 0):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    # ---- pass-through chain features
    pt = ((d_in == 1) & (d_out == 1)).astype(np.float32)
    ch = []
    for M in (Ao, Ai):
        c1 = M @ pt
        c2 = M @ (pt * c1)
        c3 = M @ (pt * c2)
        ch += [c1, c2, c3, c1 * (d_out if M is Ao else d_in)]
    chain = np.stack(ch, axis=1).astype(np.float32)
    chain[:, [3, 7]] = np.log1p(chain[:, [3, 7]])
    # ---- two-level transaction model
    txs = pl.read_csv(os.path.join(DDIR, "txs_features.csv"))
    tcls = pl.read_csv(os.path.join(DDIR, "txs_classes.csv"))
    txs = txs.join(tcls, on="txId", how="left")
    tcols = [x for x in txs.columns if x not in ("txId", "Time step", "class")]
    tstep = txs["Time step"].to_numpy()
    ty = np.where(txs["class"].to_numpy() == 1, 1, np.where(txs["class"].to_numpy() == 2, 0, -1))
    Tz = rn(np.log1p(np.abs(np.nan_to_num(txs.select(tcols).fill_null(0).to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))), tstep <= 29)
    p = np.zeros(txs.height, dtype=np.float32)
    kw = dict(learning_rate=0.1, max_leaf_nodes=31, max_iter=150, early_stopping=False, class_weight="balanced", random_state=0)
    known = (ty >= 0) & (tstep <= 29)
    for fold in range(5):
        trn = known & (tstep % 5 != fold)
        hold = (tstep <= 29) & (tstep % 5 == fold)
        p[hold] = HistGradientBoostingClassifier(**kw).fit(Tz[trn], ty[trn]).predict_proba(Tz[hold])[:, 1]
    # forward chaining: steps in blocks of 3 are scored by a model trained only on transactions at least 6 steps earlier (the test rows are 6-20 steps after the last training step)
    pfc = np.full(txs.height, np.nan, dtype=np.float32)
    for s0 in range(1, 30, 3):
        blk = (tstep >= s0) & (tstep <= min(s0 + 2, 29))
        trn = (ty >= 0) & (tstep <= s0 - 6)
        if trn.sum() >= 5000 and ty[trn].sum() >= 100:
            pfc[blk] = HistGradientBoostingClassifier(**kw).fit(Tz[trn], ty[trn]).predict_proba(Tz[blk])[:, 1]
    later = tstep >= 30
    p[later] = HistGradientBoostingClassifier(**kw).fit(Tz[known], ty[known]).predict_proba(Tz[later])[:, 1]
    pfc[later] = p[later]
    fc_known = known & ~np.isnan(pfc)
    print(f"forward-chaining transaction scores for {int(fc_known.sum()):,} labelled training-step transactions, their AP {average_precision_score(ty[fc_known], pfc[fc_known]):.3f}", flush=True)
    ev = (ty >= 0) & (tstep >= 35)
    print(f"transaction model: test-step transaction AP {average_precision_score(ty[ev], p[ev]):.3f} on {int(ev.sum()):,} labelled transactions; held-out-fold AP on steps <= 29: {average_precision_score(ty[known], p[known]):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique()
    aout = pl.read_csv(os.path.join(DDIR, "TxAddr_edgelist.csv")).unique()
    rows = pl.DataFrame({"address": addr, "step": step, "rid": np.arange(n)})
    out = {}
    for tag, vec in (("txs", p), ("txsfc", np.where(np.isnan(pfc), 0.0, pfc).astype(np.float32))):
        tx_index = pl.DataFrame({"txId": txs["txId"].to_numpy(), "ti": np.arange(txs.height), "tstep": tstep, "p": vec})
        feats = []
        for edges, col in ((ain, "input_address"), (aout, "output_address")):
            pr = edges.join(tx_index, on="txId").join(rows.rename({"address": col}), on=col).filter(pl.col("step") == pl.col("tstep"))
            g = pr.group_by("rid").agg(pl.col("p").mean().alias("pm"), pl.col("p").max().alias("px"), pl.len().alias("c"))
            f = np.zeros((n, 3), dtype=np.float32)
            f[g["rid"].to_numpy()] = np.stack([g["pm"].to_numpy(), g["px"].to_numpy(), np.log1p(g["c"].to_numpy())], axis=1)
            feats.append(f)
        out[tag] = np.hstack(feats)[lab]
    np.savez(os.path.join(CACHE, "groups2.npz"), nlab=nlab[lab].astype(np.float32), chain=chain[lab], **out)
    print(f"saved groups2 for {len(lab):,} rows: nlab {nlab.shape[1]}, txs 6 (interleaved cross-fit), txsfc 6 (forward chaining, 0 where no earlier model existed), chain {chain.shape[1]} ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
