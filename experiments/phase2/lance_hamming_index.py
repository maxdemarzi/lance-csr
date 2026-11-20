"""Does LanceDB's native Hamming index work as our first stage? (AMLworld HI-Medium account vectors, internal/CDLA data, see DATASETS.md)

2,077,023 accounts encoded as joint-RBF FPE vectors (D=256 complex = 512 real, sigma 0.5, rank-transformed features, as in
real_index_recall.py); sign codes (median-centred) packed to 64 bytes per account and stored in a LanceDB table as a fixed-size
uint8 vector column. An IVF_FLAT index with the Hamming metric is built on it (LanceDB documents Hamming search via IVF_FLAT on
packed binary vectors). For 100 random query accounts we compare, at candidate-set size K = 200:
  brute        exhaustive Hamming scan in numpy (what our Rust index does)
  lance nprobes=n   LanceDB IVF_FLAT Hamming search with n probed partitions
Each candidate set is re-ranked by exact cosine; reported: top-1 recall (tie-tolerant, cosine within 0.01 of the exact best),
overlap@10 with the exact top-10, and search latency per query (LanceDB vs the numpy scan; machine is shared with other jobs, so
latency is indicative only).
"""
import sys
import tempfile
import time

import lancedb
import numpy as np
import pyarrow as pa
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

D = 256
SIGMA = 0.5
Q = 100
K = 200


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    X, _ = aa.own_features(df, n)
    del df
    Z = np.log1p(np.abs(X))
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((Z.shape[1], D)).astype(np.float32)
    F = np.empty((n, 2 * D), dtype=np.float32)
    for i in range(0, n, 200_000):
        ph = (Z[i : i + 200_000] @ theta) * SIGMA
        F[i : i + 200_000, :D] = np.cos(ph)
        F[i : i + 200_000, D:] = np.sin(ph)
    med = np.median(F, axis=0, keepdims=True)
    bits = (F - med) >= 0
    codes = np.packbits(bits, axis=1)  # n x 64 uint8
    S = np.where(bits, 1.0, -1.0).astype(np.float32)
    print(f"{n:,} accounts encoded ({time.perf_counter()-t0:.0f}s); code = {codes.shape[1]} bytes", flush=True)

    tmp = tempfile.mkdtemp(prefix="lance_ham_")
    db = lancedb.connect(tmp)
    arr = pa.FixedSizeListArray.from_arrays(pa.array(codes.reshape(-1), type=pa.uint8()), codes.shape[1])
    tbl = db.create_table("codes", pa.table({"id": pa.array(np.arange(n), type=pa.int64()), "code": arr}))
    t1 = time.perf_counter()
    nparts = int(np.sqrt(n))
    tbl.create_index(metric="hamming", vector_column_name="code", index_type="IVF_FLAT", num_partitions=nparts)
    print(f"IVF_FLAT hamming index built with {nparts} partitions in {time.perf_counter()-t1:.0f}s", flush=True)

    qs = rng.choice(n, size=Q, replace=False)
    methods = ["brute"] + [f"lance nprobes={p}" for p in (1, 5, 20, 50)]
    res = {m: {"top1": [], "ov": [], "ms": []} for m in methods}
    for q in qs:
        cos = (F @ F[q]) / D
        cos[q] = -2
        top10 = np.argpartition(-cos, 10)[:10]
        top10 = top10[np.argsort(-cos[top10])]
        best = cos[top10[0]]
        for m in methods:
            t = time.perf_counter()
            if m == "brute":
                ham = S @ S[q]
                cand = np.argpartition(-ham, K)[:K]
            else:
                p = int(m.split("=")[1])
                r = tbl.search(codes[q]).metric("hamming").nprobes(p).limit(K + 1).to_arrow()
                cand = np.array(r["id"].to_pylist(), dtype=np.int64)
            res[m]["ms"].append((time.perf_counter() - t) * 1e3)
            cand = cand[cand != q]
            if len(cand) == 0:
                res[m]["top1"].append(False)
                res[m]["ov"].append(0.0)
                continue
            c = cos[cand]
            res[m]["top1"].append(bool(c.max() >= best - 0.01))
            res[m]["ov"].append(len(set(cand[np.argsort(-c)[:10]].tolist()) & set(top10.tolist())) / 10)
    print(f"\ncandidate set K = {K}, {Q} queries, re-ranked by exact cosine")
    print(f"{'method':<20} {'top-1 recall':>13} {'overlap@10':>11} {'ms/query':>9}")
    for m in methods:
        r = res[m]
        print(f"{m:<20} {np.mean(r['top1']):>13.2f} {np.mean(r['ov']):>11.2f} {np.mean(r['ms']):>9.1f}")


if __name__ == "__main__":
    sys.argv = sys.argv[:1]
    main()
