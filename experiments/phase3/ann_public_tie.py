"""What does it take for sign codes + exact re-rank to tie float HNSW (overlap@10 ~0.995) on a PUBLIC set?
Same data/queries/ground truth as ann_public_hnsw.py (ogbn-arxiv features, 169,343 x 128, 500 queries, 1 thread).
Sweep: code length (512/1024/2048 bits) x projection (random Gaussian, random on PCA-whitened data; ITQ for 128 bits)
       x candidates re-ranked (200/500/1000/2000), flat Hamming scan. Then the best configs behind binary IVF / binary HNSW.
Reference: float HNSW M32 efC200 at ef 64/128/256. Index bytes exclude the 512 B float vectors needed for re-rank.
Usage: python ann_public_tie.py   (run from experiments/phase3, phase3 venv)
"""
import os, sys, time
import numpy as np
import faiss

Q, K = 500, 10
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
print(f"{n:,} vectors, {Q} queries ({time.perf_counter()-t0:.0f}s)", flush=True)


def run(name, fn, bytes_per):
    t = time.perf_counter()
    res = [fn(r) for r in range(Q)]
    ms = 1000 * (time.perf_counter() - t) / Q
    res = [[j for j in list(f) if j != q and j >= 0][:K] for f, q in zip(res, qi)]
    print(f"  {name:<46} {bytes_per:>5} B  overlap@10 {overlap(res, truth):.3f}  {ms:7.3f} ms", flush=True)


def reranked(cands, r, k=K + 1):
    c = np.asarray([x for x in cands if x >= 0])
    return c[np.argsort(-(X[c] @ Qv[r]))[:k]]


# float HNSW reference
h = faiss.IndexHNSWFlat(d, 32)
h.hnsw.efConstruction = 200
h.add(X)
for ef in (64, 128, 256):
    h.hnsw.efSearch = ef
    run(f"float HNSW M32 ef{ef}", lambda r: h.search(Qv[r:r + 1], K + 1)[1][0], 4 * d + 256)

# projections
pca_mu = X.mean(0, keepdims=True)
U, S, Vt = np.linalg.svd(X[:50000] - pca_mu, full_matrices=False)
W = (Vt.T / (S / np.sqrt(50000)))  # whitening
Xw, Qw = (X - pca_mu) @ W, (Qv - pca_mu) @ W


def itq(V, iters=50):
    R = np.linalg.qr(np.random.default_rng(3).normal(size=(V.shape[1], V.shape[1])))[0]
    for _ in range(iters):
        B = np.sign(V @ R)
        u, _, vt = np.linalg.svd(B.T @ V)
        R = (u @ vt).T
    return R


Rm = itq(Xw[:50000])
variants = {
    "itq128": (Xw @ Rm, Qw @ Rm, 128),
}
for bits in (512, 1024, 2048):
    P = np.random.default_rng(1).normal(size=(d, bits)).astype(np.float32)
    variants[f"rand{bits}"] = (X @ P, Qv @ P, bits)
    Pw = np.random.default_rng(2).normal(size=(d, bits)).astype(np.float32)
    variants[f"whiten-rand{bits}"] = (Xw @ Pw, Qw @ Pw, bits)

built = {}
for name, (F, Qf, bits) in variants.items():
    mu = F.mean(0, keepdims=True)
    bits_db = np.packbits((F - mu) >= 0, axis=1)
    qb = np.packbits((Qf - mu) >= 0, axis=1)
    bi = faiss.IndexBinaryFlat(bits)
    bi.add(bits_db)
    built[name] = (bits_db, qb, bits, bi)
    for Kc in (200, 500, 1000, 2000):
        run(f"{name} flat + rerank {Kc}", lambda r: reranked(bi.search(qb[r:r + 1], Kc)[1][0], r), bits // 8)

# indexed versions of the longer codes
for name in ("whiten-rand1024", "rand1024", "whiten-rand2048", "rand2048"):
    bits_db, qb, bits, _ = built[name]
    ivf = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(bits), bits, 512)
    ivf.train(bits_db); ivf.add(bits_db)
    for npb in (32, 64):
        ivf.nprobe = npb
        for Kc in (500, 1000):
            run(f"{name} IVF512 np{npb} + rerank {Kc}", lambda r: reranked(ivf.search(qb[r:r + 1], Kc)[1][0], r), bits // 8)
    bh = faiss.IndexBinaryHNSW(bits, 32)
    bh.hnsw.efConstruction = 200
    bh.add(bits_db)
    for ef in (128, 256):
        bh.hnsw.efSearch = ef
        for Kc in (500, 1000):
            if Kc <= ef:
                continue
            run(f"{name} bHNSW ef{ef} + rerank {Kc}", lambda r: reranked(bh.search(qb[r:r + 1], Kc)[1][0], r), bits // 8 + 128)
print(f"total {time.perf_counter()-t0:.0f}s")
