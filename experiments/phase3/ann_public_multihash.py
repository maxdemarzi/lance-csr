"""Multi-index hashing only (the multi-hash step of ann_public_binary_index.py failed on a constructor signature). INDEXED sign codes (binary IVF, binary HNSW, multi-index hashing) vs float HNSW on the same public vectors; follows ann_public_hnsw.py, which gave sign codes only a flat scan.
Original docstring: Sign-code index vs HNSW, scalar-quantised HNSW and IVF-PQ on a PUBLIC vector set (ogbn-arxiv node features, ODC-BY), with latency and memory.
Closes the gap left by ann_families.py (internal-data vectors, HNSW at one ef, no latency): is the operational claim 'compact sign codes + exact re-rank' competitive with HNSW?

Vectors: 169,343 x 128 ogbn-arxiv features, mean-centred and L2-normalised; cosine ground truth = exact top-10 (the query excluded); 500 random queries, one query at a time, one thread.
Methods (overlap@10 with the exact top-10 after the stated re-rank; ms per query; bytes per vector of the INDEX, not counting the float vectors a re-rank also needs, 512 B):
  flat        exact float scan (faiss IndexFlatIP)
  hnsw        float HNSW M=32, efConstruction 200, efSearch swept
  hnsw_sq8    HNSW over 8-bit scalar-quantised vectors, same graph parameters
  ivfpq       IVF-PQ (256 lists, 16 sub-quantisers x 8 bits = 16 B), nprobe 16, optional exact re-rank of the top 200
  sign128     128-bit sign codes (16 B), exact Hamming scan, exact re-rank of K candidates
  sign512     random Gaussian projection to 512 dims then sign codes (64 B), same
Usage: python ann_public_hnsw.py   (run from experiments/phase3, with the phase3 venv)
"""
import os, sys, time
import numpy as np
import faiss

sys.path.insert(0, os.path.dirname(__file__))
Q = 500
K = 10
t0 = time.perf_counter()


def load():
    import torch
    _o = torch.load
    torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
    from ogb.nodeproppred import NodePropPredDataset
    ds = NodePropPredDataset("ogbn-arxiv", root=os.path.join(os.path.dirname(__file__), "data", "ogb"))
    return ds[0][0]["node_feat"].astype(np.float32)


def overlap(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


X = load()
X = X - X.mean(0, keepdims=True)
X = np.ascontiguousarray(X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9), dtype=np.float32)
n, d = X.shape
rng = np.random.default_rng(0)
qi = rng.choice(n, size=Q, replace=False)
Qv = X[qi].copy()
faiss.omp_set_num_threads(8)
flat = faiss.IndexFlatIP(d)
flat.add(X)
_, T = flat.search(Qv, K + 1)
truth = [[j for j in row if j != q][:K] for row, q in zip(T, qi)]
faiss.omp_set_num_threads(1)
print(f"{n:,} vectors, d={d}, {Q} queries ({time.perf_counter()-t0:.0f}s)", flush=True)
rows = []


def run(name, bytes_per, fn, note=""):
    """fn(row_index) -> candidate/result ids for query row_index (may include the query itself)."""
    t = time.perf_counter()
    res = [fn(r) for r in range(Q)]
    ms = 1000 * (time.perf_counter() - t) / Q
    res = [[j for j in list(f) if j != q and j >= 0][:K] for f, q in zip(res, qi)]
    o = overlap(res, truth)
    rows.append((name, bytes_per, o, ms, note))
    print(f"  {name:<34} {bytes_per:>5} B/vec  overlap@10 {o:.3f}  {ms:7.3f} ms/query {note}", flush=True)


def reranked(cands, r, k=K + 1):
    c = np.asarray([x for x in cands if x >= 0])
    return c[np.argsort(-(X[c] @ Qv[r]))[:k]]




def codes(F, Qf):
    mu = F.mean(0, keepdims=True)
    return np.packbits((F - mu) >= 0, axis=1), np.packbits((Qf - mu) >= 0, axis=1)


P = np.random.default_rng(1).normal(size=(d, 512)).astype(np.float32)
B, QB = codes(X @ P, Qv @ P)
for nh, b in ((8, 16), (16, 12)):
    mh = faiss.IndexBinaryMultiHash(512, nh, b)
    mh.add(B)
    for nflip in (0, 1):
        mh.nflip = nflip
        for Kc in (200,):
            run(f"sign512 multi-hash {nh} tables x {b} bits nflip{nflip} + rerank {Kc}", 64, lambda r: reranked(mh.search(QB[r:r + 1], Kc)[1][0], r))
print(f"total {time.perf_counter()-t0:.0f}s")
