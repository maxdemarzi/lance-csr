"""Part D of bench.py on its own: is the 8,192-d projection worth its 16 KiB per row?

Usage: python -I redundancy.py <workdir>
"""
import os
import statistics
import sys
import time

import numpy as np
from usearch.index import Index

work = sys.argv[1]
hv = np.load(os.path.join(work, "hv_f16.npy"), mmap_mode="r")
emb = np.load(os.path.join(work, "emb.npy"))
N, d = emb.shape
qidx = np.random.default_rng(42).choice(N, 50, replace=False)  # same queries as bench.py
Q = np.asarray(hv[qidx], dtype=np.float32)
sims = np.empty((50, N), np.float32)
for a in range(0, N, 16384):
    sims[:, a : a + 16384] = Q @ np.asarray(hv[a : a + 16384], dtype=np.float32).T
truth = [set(np.argpartition(-s, 10)[:10].tolist()) for s in sims]
se = emb[qidx] @ emb.T
truth_e = [set(np.argpartition(-s, 10)[:10].tolist()) for s in se]
ov = statistics.mean(len(a & b) / 10 for a, b in zip(truth, truth_e))
print(f"exact top-10 by the {d}-d embedding vs by the 8,192-d float16 hv: overlap {ov:.3f}; {d * 2} vs {8192 * 2} bytes per row (float16)")

u = Index(ndim=d, metric="cos", dtype="f16", connectivity=16, expansion_add=128)
t0 = time.perf_counter()
u.add(np.arange(N, dtype=np.uint64), emb.astype(np.float16))
build = time.perf_counter() - t0
ip = os.path.join(work, "store", "usearch_emb.index")
u.save(ip)
u.expansion_search = 64
found, ts = [], []
for q in emb[qidx]:
    t0 = time.perf_counter()
    found.append(u.search(q.astype(np.float16), 20).keys.astype(np.int64))
    ts.append(time.perf_counter() - t0)
rec = statistics.mean(len(set(map(int, f[:10])) & t) / 10 for f, t in zip(found, truth))
print(f"USearch HNSW f16 on the {d}-d embedding: build {build:.0f} s, {os.path.getsize(ip) / 1e6:.1f} MB, "
      f"recall@10 against the exact 8,192-d hv neighbours {rec:.3f}, search p50 {statistics.median(ts[1:]) * 1000:.2f} ms")
