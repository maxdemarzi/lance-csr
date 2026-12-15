"""Independent checks of the HDC Labs Lance-vs-Parquet claims (my own code; their harness is not run).

Usage: python -I bench.py <wines.parquet> <workdir>
  A. write time and size: Parquet zstd / uncompressed, default / tuned, against Lance with and without zstd metadata
  B. random take of k rows with the 8,192-d hv: Lance take() against DuckDB `WHERE row_idx IN` on tuned Parquet
  C. vector top-20 + full hv: Lance IVF_PQ (their settings) against USearch HNSW f16, hydrating from Parquet (their
     method) and from the USearch index itself (which already stores every vector), with recall@10 for each
  D. redundancy: the 8,192-d hv is a projection of a 384-d embedding; the same neighbours from the embedding itself
"""
import os
import shutil
import statistics
import sys
import time

import duckdb
import lance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from usearch.index import Index

src, work = sys.argv[1], sys.argv[2]
store = os.path.join(work, "store")
D = 8192
COLS = ["row_idx", "wine_id", "title", "country", "points", "price", "hv"]


def size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def p50(xs):
    return statistics.median(xs) * 1000


meta = pq.read_table(src)
hv = np.load(os.path.join(work, "hv_f16.npy"), mmap_mode="r")
emb = np.load(os.path.join(work, "emb.npy"))
N = len(hv)
meta = meta.add_column(0, "row_idx", pa.array(np.arange(N, dtype=np.int64)))
fsl = pa.FixedSizeListArray.from_arrays(pa.array(np.ascontiguousarray(hv).reshape(-1), type=pa.float16()), D)
tbl = meta.append_column(pa.field("hv", pa.list_(pa.float16(), D), nullable=False), fsl)
zstd_schema = pa.schema([pa.field(f.name, f.type, f.nullable, {"lance-encoding:compression": "zstd"}) for f in tbl.schema])
print(f"# {N} rows, hv {D} x float16 = {hv.nbytes / 1e6:.0f} MB raw", flush=True)

# ---- A. writes
shutil.rmtree(store, ignore_errors=True)
os.makedirs(store)
print("## A. write | seconds | MB on disk")
paths = {}
for name, kw in (("parquet default zstd", dict(compression="zstd")),
                 ("parquet default uncompressed", dict(compression="none")),
                 ("parquet tuned zstd", dict(compression="zstd", row_group_size=4096, data_page_size=50 * 1024, write_page_index=True)),
                 ("parquet tuned uncompressed", dict(compression="none", row_group_size=4096, data_page_size=50 * 1024, write_page_index=True))):
    p = os.path.join(store, name.replace(" ", "_") + ".parquet")
    t0 = time.perf_counter()
    pq.write_table(tbl, p, **kw)
    print(f"{name} | {time.perf_counter() - t0:.2f} | {size(p) / 1e6:.1f}", flush=True)
    paths[name] = p
for name, t in (("lance zstd metadata (theirs)", tbl.cast(zstd_schema)), ("lance default", tbl)):
    p = os.path.join(store, name.split(" (")[0].replace(" ", "_") + ".lance")
    t0 = time.perf_counter()
    lance.write_dataset(t, p, data_storage_version="stable")
    print(f"{name} | {time.perf_counter() - t0:.2f} | {size(p) / 1e6:.1f}", flush=True)
    paths[name] = p
ds = lance.dataset(paths["lance zstd metadata (theirs)"])

# ---- B. random takes
print("## B. take k random rows (p50 ms of 5 after 1 warm-up) | Lance take() | DuckDB tuned zstd | DuckDB tuned uncompressed")
rng = np.random.default_rng(142)
con = duckdb.connect()
for k in (10, 100, 1000):
    batches = [sorted(rng.choice(N, k, replace=False).tolist()) for _ in range(6)]
    res = []
    for how in ("lance", "parquet tuned zstd", "parquet tuned uncompressed"):
        ts = []
        for i, idx in enumerate(batches):
            t0 = time.perf_counter()
            if how == "lance":
                out = ds.take(idx, columns=COLS)
            else:
                out = con.execute(f"SELECT {', '.join(COLS)} FROM read_parquet('{paths[how]}') WHERE row_idx IN ({', '.join(map(str, idx))})").to_arrow_table()
            assert out.num_rows == k
            if i:
                ts.append(time.perf_counter() - t0)
        res.append(p50(ts))
    print(f"k={k} | {res[0]:.2f} | {res[1]:.2f} | {res[2]:.2f}", flush=True)

# ---- C. vector search + hydrate
NQ = 50
qidx = np.random.default_rng(42).choice(N, NQ, replace=False)
Q = np.asarray(hv[qidx], dtype=np.float32)
sims = np.empty((NQ, N), np.float32)
for a in range(0, N, 16384):
    sims[:, a : a + 16384] = Q @ np.asarray(hv[a : a + 16384], dtype=np.float32).T
truth = [set(np.argpartition(-s, 10)[:10].tolist()) for s in sims]
Qe = emb[qidx]
se = Qe @ emb.T
truth_e = [set(np.argpartition(-s, 10)[:10].tolist()) for s in se]


def recall(found):
    return statistics.mean(len(set(map(int, f[:10])) & t) / 10 for f, t in zip(found, truth))


print("## C. top-20 + full hv | build s | index MB | recall@10 vs exact hv | p50 ms per query")
t0 = time.perf_counter()
ds.create_index("hv", index_type="IVF_PQ", metric="cosine", num_partitions=256, num_sub_vectors=512)
build = time.perf_counter() - t0
idx_mb = (size(paths["lance zstd metadata (theirs)"]) - size(os.path.join(store, "lance_zstd_metadata.lance", "data"))) / 1e6
for nprobes, refine in ((20, 10), (64, 10), (64, 40)):
    found, ts = [], []
    for i, q in enumerate(Q):
        t0 = time.perf_counter()
        r = ds.to_table(nearest={"column": "hv", "q": q, "k": 20, "nprobes": nprobes, "refine_factor": refine, "metric": "cosine"},
                        columns=["row_idx", "wine_id", "title", "hv", "_distance"])
        ts.append(time.perf_counter() - t0)
        found.append(r.column("row_idx").to_numpy())
    print(f"Lance IVF_PQ 256x512, nprobes {nprobes}, refine {refine} | {build:.0f} | {idx_mb:.1f} | {recall(found):.3f} | {p50(ts[1:]):.2f}", flush=True)

for dtype in ("f16", "i8"):
    ip = os.path.join(store, f"usearch_{dtype}.index")
    u = Index(ndim=D, metric="cos", dtype=dtype, connectivity=16, expansion_add=128)
    t0 = time.perf_counter()
    for a in range(0, N, 8192):
        u.add(np.arange(a, min(N, a + 8192), dtype=np.uint64), np.asarray(hv[a : a + 8192]))
    build = time.perf_counter() - t0
    u.save(ip)
    del u
    u = Index.restore(ip, view=True)
    u.expansion_search = 64
    tz = paths["parquet tuned zstd"]
    found, t_idx, t_pq, t_get = [], [], [], []
    for q in Q:
        t0 = time.perf_counter()
        m = u.search(q.astype(np.float16) if dtype == "f16" else q, 20)
        keys = m.keys.astype(np.int64)
        t1 = time.perf_counter()
        con.execute(f"SELECT row_idx, wine_id, title, hv FROM read_parquet('{tz}') WHERE row_idx IN ({', '.join(map(str, keys))})").to_arrow_table()
        t2 = time.perf_counter()
        meta_rows = con.execute(f"SELECT row_idx, wine_id, title FROM read_parquet('{tz}') WHERE row_idx IN ({', '.join(map(str, keys))})").to_arrow_table()
        vecs = u.get(keys.astype(np.uint64))
        t3 = time.perf_counter()
        found.append(keys)
        t_idx.append(t1 - t0)
        t_pq.append(t2 - t0)
        t_get.append((t1 - t0) + (t3 - t2))
    print(f"USearch HNSW {dtype} (M16, ef 64), hv from Parquet (their Q7) | {build:.0f} | {size(ip) / 1e6:.1f} | {recall(found):.3f} | {p50(t_pq[1:]):.2f}", flush=True)
    print(f"USearch HNSW {dtype}, search only | | | | {p50(t_idx[1:]):.2f}", flush=True)
    print(f"USearch HNSW {dtype}, hv from the index itself + metadata from Parquet | | | | {p50(t_get[1:]):.2f}", flush=True)
    if dtype == "f16":
        assert np.allclose(np.asarray(vecs[0], np.float32), np.asarray(hv[keys[0]], np.float32), atol=1e-3), "get() returned other vectors"
    del u

# ---- D. redundancy of the 8,192-d projection
ov = statistics.mean(len(a & b) / 10 for a, b in zip(truth, truth_e))
print(f"## D. exact top-10 by the {emb.shape[1]}-d embedding vs by the 8,192-d float16 hv: overlap {ov:.3f}; bytes per row {emb.shape[1] * 2} (float16) vs {D * 2}")
u = Index(ndim=emb.shape[1], metric="cos", dtype="f16", connectivity=16, expansion_add=128)
t0 = time.perf_counter()
u.add(np.arange(N, dtype=np.uint64), emb.astype(np.float16))
build = time.perf_counter() - t0
ip = os.path.join(store, "usearch_emb.index")
u.save(ip)
u.expansion_search = 64
found, ts = [], []
for q in Qe:
    t0 = time.perf_counter()
    found.append(u.search(q.astype(np.float16), 20).keys.astype(np.int64))
    ts.append(time.perf_counter() - t0)
print(f"USearch HNSW f16 on the {emb.shape[1]}-d embedding | build {build:.0f} s | {size(ip) / 1e6:.1f} MB | recall@10 vs exact hv {recall(found):.3f} | {p50(ts[1:]):.3f} ms")
