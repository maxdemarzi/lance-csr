"""Trigram (q-gram) blocking on synthetic-1m-heavy at three block-purge thresholds (2,000 queries).

Run from this folder: uv run --no-project --with pylance --with pyarrow --with numpy --with scipy python qgram_sweep.py .
The threshold is chosen on the test queries here, so the best row is a tuned result.
"""
import sys, os, time
sys.path.insert(0, sys.argv[1])
import numpy as np, scipy.sparse as sp
import er_search as E
data = E.Data("synthetic-1m-heavy")
qset = np.arange(2000)
Tq, Tr = E.qgram_matrices(data)
size = np.asarray(Tr.sum(0)).ravel()
for maxb in (10_000, 30_000, 100_000):
    w = np.where((size > 0) & (size <= maxb), 1.0 / np.log2(1 + size + 1e-9), 0.0).astype(np.float32)
    W = (Tr @ sp.diags(w)).T.tocsr()
    def query(i):
        s = (Tq[i] @ W).tocoo()
        top = np.argsort(-s.data)[:E.K]
        return s.col[top].astype(np.int64)
    r = E.evaluate(data, "q", query, qset, 300)
    print(f"qgram purge > {maxb}: r@1 {r[0]:.4f} cand@100 {r[2]:.4f} reranked {r[3]:.4f} {r[4]:.1f} ms", flush=True)
