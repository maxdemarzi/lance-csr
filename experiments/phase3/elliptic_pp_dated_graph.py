"""Time-resolved actor graph for Elliptic++ (internal use only, see DATASETS.md): removes the undated-edge caveat of elliptic_pp_graph.py.

The address-address edge list has no dates, but the address->transaction and transaction->address lists go through transactions, and every transaction has a time step (txs_features.csv). For each transaction t at
step s: every input address a and every output address b of t gives a DATED link a -> b at step s. A row (address, step s) gets out-neighbours = outputs of transactions at step s that it is an input of, and
in-neighbours = inputs of transactions at step s that it pays (only neighbours that also have a row at step s contribute features). No link uses information from a different step. Transactions with more than 2,500
input x output pairs (coin-joins) are skipped. Inputs per row as elliptic_pp_graph.py: own, mean of out-neighbour features, mean of in-neighbour features, log degrees (DROP_ABS_TIME=1).
Models: plain MLP and boosting (validation-chosen config), 3 seeds. Reference (own features only): MLP 0.602, boosting 0.480; undated same-step links: 0.779 / 0.731; placebo random neighbours: 0.648 / 0.522.
Usage: python elliptic_pp_dated_graph.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np
import polars as pl
from scipy import sparse

from elliptic_pp_placebo import evaluate
from suffstat_pp import D as DDIR
from suffstat_pp import load

CAP = 2500


def build_dated(Z, y, step, addr, t0=None):
    """Row-normalised out/in adjacency over the dated same-step links, plus log degrees (see the module docstring)."""
    n = len(y)
    txs = pl.read_csv(os.path.join(DDIR, "txs_features.csv"), columns=["txId", "Time step"]).rename({"Time step": "tstep"})
    ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique()
    aout = pl.read_csv(os.path.join(DDIR, "TxAddr_edgelist.csv")).unique()
    n_in = ain.group_by("txId").agg(pl.len().alias("n_in"))
    n_out = aout.group_by("txId").agg(pl.len().alias("n_out"))
    ok = n_in.join(n_out, on="txId").filter(pl.col("n_in") * pl.col("n_out") <= CAP).select("txId")
    links = ain.join(ok, on="txId").join(aout, on="txId").join(txs, on="txId").rename({"input_address": "a", "output_address": "b", "tstep": "step"})
    links = links.filter(pl.col("a") != pl.col("b"))
    rows = pl.DataFrame({"address": addr, "step": step, "rid": np.arange(n)})
    j = links.join(rows.rename({"address": "a", "rid": "ra"}), on=["a", "step"]).join(rows.rename({"address": "b", "rid": "rb"}), on=["b", "step"])
    ra, rb = j["ra"].to_numpy(), j["rb"].to_numpy()
    A = sparse.csr_matrix((np.ones(len(ra), np.float32), (ra, rb)), shape=(n, n))
    A.data[:] = 1.0
    deg_o, deg_i = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    return inv(deg_o) @ A, inv(deg_i) @ A.T.tocsr(), deg_o, deg_i


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    Aout, Ain, deg_o, deg_i = build_dated(Z, y, step, addr)
    G = np.hstack([Z, Aout @ Z, Ain @ Z, np.log1p(deg_o)[:, None], np.log1p(deg_i)[:, None]]).astype(np.float32)
    print(f"rows with an out-neighbour {np.mean(deg_o > 0):.2f}, in-neighbour {np.mean(deg_i > 0):.2f}; {G.shape[1]} inputs ({time.perf_counter()-t0:.0f}s)", flush=True)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    evaluate(G, y, tr, va, te, "dated", t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
