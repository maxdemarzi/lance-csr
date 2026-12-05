"""Lance brute-force latency for the same HDC raw-sum vectors stored four ways (DBLP-Scholar, 64k x 1024, 200 queries)."""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/erprof"))
import numpy as np, pyarrow as pa, lance
import er_search as E

data = E.Data("dblp-scholar")
R = np.load(data.p("hdc1024_r.npy")).astype(np.float32)
Q = np.load(data.p("hdc1024_q.npy")).astype(np.float32)
Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
qs = np.arange(200)
for name, vecs, qv, typ, metric in (
    ("float16 cosine (as in er_search)", R, Q, pa.float16(), "cosine"),
    ("float32 cosine", R, Q, pa.float32(), "cosine"),
    ("float16 dot, pre-normalised", Rn, Qn, pa.float16(), "dot"),
    ("float32 dot, pre-normalised", Rn, Qn, pa.float32(), "dot"),
):
    flat = pa.array(vecs.reshape(-1).astype(np.float16 if typ == pa.float16() else np.float32), type=typ)
    tbl = pa.table({"id": pa.array(np.arange(len(vecs), dtype=np.int64)), "vector": pa.FixedSizeListArray.from_arrays(flat, vecs.shape[1])})
    ds = lance.write_dataset(tbl, os.path.expanduser(f"~/erprof/mt_{len(name)}.lance"), mode="overwrite")
    hits, lat = 0, []
    for i in qs:
        t = time.perf_counter()
        ids = ds.to_table(nearest={"column": "vector", "q": qv[i], "k": 100, "metric": metric, "use_index": False}, columns=["id", "_distance"]).column("id").to_numpy()
        lat.append(time.perf_counter() - t)
        hits += any(int(x) in data.truth[i] for x in ids)
    print(f"{name}: median {1000 * np.median(lat):.1f} ms, true match in top 100 {hits / len(qs):.3f}", flush=True)
