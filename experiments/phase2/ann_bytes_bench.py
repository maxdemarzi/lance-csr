"""Equal-bytes nearest-neighbour benchmark on real (clustered) account vectors (internal use, see DATASETS.md): sign codes vs product quantisation vs dense HNSW.

Vectors: the AMLworld accounts of the dataset selected by env AML_TRANS (HI-Small 515,088 by default; HI-Medium 2,077,023 with AML_TRANS=data/medium/HI-Medium_Trans.csv) encoded exactly as real_index_recall.py (10 rank-normal log features, joint-RBF Fourier features, D=256 complex = 512 real
dims, sigma 0.5; cosine = dot / D). Queries: random accounts (200, the query itself excluded). Ground truth: exact top-10 by cosine (FAISS flat inner product).
Systems (single thread for latency; the first-stage index is held in RAM, full float vectors are only used to re-rank candidates):
  sign+rerank   mean-centred sign codes (512 bits = 64 bytes) in a FAISS binary flat index (exact Hamming), top-K candidates re-ranked by exact cosine
  pq64+rerank   FAISS IVF-PQ with 64 sub-quantisers x 8 bits = 64 bytes per vector (nlist 2048), top-K candidates re-ranked by exact cosine
  hnsw          hnswlib HNSW on the float vectors (M=16), no quantisation (about 2 KB per vector)
  bin_hnsw / bin_ivf   FAISS IndexBinaryHNSW (M=32) and IndexBinaryIVF (1024 lists) on the same sign codes, top-200 re-ranked exactly (sublinear first stages for the 64-byte codes)
Caveat: the vectors contain many near-duplicates, so the exact top-10 is partly arbitrary among ties and overlap@10 is capped below 1 for every method.
Reported: overlap@10 with the exact top-10, milliseconds per query, and index bytes per vector held in RAM.
Usage: python ann_bytes_bench.py
"""
import time

import faiss
import hnswlib
import numpy as np
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

D, SIGMA, Q = 256, 0.5, 200


def overlap(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    X, _ = aa.own_features(df, n)
    del df
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    theta = np.random.default_rng(0).standard_normal((Z.shape[1], D)).astype(np.float32)
    F = np.empty((n, 2 * D), dtype=np.float32)
    for i in range(0, n, 200_000):
        ph = (Z[i : i + 200_000] @ theta) * SIGMA
        F[i : i + 200_000, :D], F[i : i + 200_000, D:] = np.cos(ph), np.sin(ph)
    print(f"{n:,} vectors, {2*D} dims ({time.perf_counter()-t0:.0f}s)", flush=True)
    rng = np.random.default_rng(0)
    qi = rng.choice(n, size=Q, replace=False)
    Qv = F[qi].copy()
    faiss.omp_set_num_threads(8)
    flat = faiss.IndexFlatIP(2 * D)
    flat.add(F)
    _, T = flat.search(Qv, 11)
    truth = [[j for j in row if j != q][:10] for row, q in zip(T, qi)]  # drop the query itself
    print(f"ground truth ({time.perf_counter()-t0:.0f}s)", flush=True)

    def rerank(cands, q, qq, k=10):
        c = cands[cands >= 0]
        c = c[c != qq]
        s = F[c] @ q
        return c[np.argsort(-s)[:k]]

    del flat
    faiss.omp_set_num_threads(1)
    # sign codes (mean-centred), 64 bytes
    mu = F.mean(axis=0, keepdims=True)
    bits = np.packbits((F - mu) >= 0, axis=1)
    bidx = faiss.IndexBinaryFlat(2 * D)
    bidx.add(bits)
    qbits = np.packbits((Qv - mu) >= 0, axis=1)
    print("\nsystem                      overlap@10   ms/query   index bytes/vector", flush=True)
    for K in (50, 200, 1000):
        t = time.perf_counter()
        found = []
        for r in range(Q):
            _, I = bidx.search(qbits[r : r + 1], K + 1)
            found.append(rerank(I[0], Qv[r], qi[r]))
        print(f"sign+rerank  K={K:<5}        {overlap(found, truth):.3f}        {1e3*(time.perf_counter()-t)/Q:7.1f}    64", flush=True)
    # sublinear first stages on the same sign codes
    bh = faiss.IndexBinaryHNSW(2 * D, 32)
    bh.hnsw.efConstruction = 100
    faiss.omp_set_num_threads(8)
    bh.add(bits)
    faiss.omp_set_num_threads(1)
    print(f"binary HNSW built ({time.perf_counter()-t0:.0f}s)", flush=True)
    for ef in (64, 256, 1024):
        bh.hnsw.efSearch = ef
        t = time.perf_counter()
        found = []
        for r in range(Q):
            _, I = bh.search(qbits[r : r + 1], 201)
            found.append(rerank(I[0], Qv[r], qi[r]))
        print(f"bin_hnsw     ef={ef:<5} K=200   {overlap(found, truth):.3f}        {1e3*(time.perf_counter()-t)/Q:7.1f}    ~{64 + 32*2*4}", flush=True)
    del bh
    q2 = faiss.IndexBinaryFlat(2 * D)
    bi = faiss.IndexBinaryIVF(q2, 2 * D, 1024)
    bi.train(bits[rng.choice(n, size=min(n, 200_000), replace=False)])
    bi.add(bits)
    for npb in (4, 16, 64):
        bi.nprobe = npb
        t = time.perf_counter()
        found = []
        for r in range(Q):
            _, I = bi.search(qbits[r : r + 1], 201)
            found.append(rerank(I[0], Qv[r], qi[r]))
        print(f"bin_ivf      nprobe={npb:<3} K=200 {overlap(found, truth):.3f}        {1e3*(time.perf_counter()-t)/Q:7.1f}    ~{64 + 4}", flush=True)
    del bi
    # IVF-PQ 64 bytes
    quant = faiss.IndexFlatIP(2 * D)
    pq = faiss.IndexIVFPQ(quant, 2 * D, 2048, 64, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(F[rng.choice(n, size=200_000, replace=False)])
    pq.add(F)
    print(f"PQ trained ({time.perf_counter()-t0:.0f}s)", flush=True)
    for nprobe in (8, 32, 128):
        pq.nprobe = nprobe
        for K in (50, 200, 1000):
            t = time.perf_counter()
            found = []
            for r in range(Q):
                _, I = pq.search(Qv[r : r + 1], K + 1)
                c = I[0][I[0] >= 0]
                c = c[c != qi[r]]
                found.append(c[np.argsort(-(F[c] @ Qv[r]))[:10]])
            print(f"pq64+rerank  nprobe={nprobe:<3} K={K:<5} {overlap(found, truth):.3f}        {1e3*(time.perf_counter()-t)/Q:7.1f}    ~{64 + 8}", flush=True)
    # HNSW on floats
    del pq, quant
    h = hnswlib.Index(space="ip", dim=2 * D)
    h.init_index(max_elements=n, ef_construction=100, M=16)
    h.set_num_threads(8)
    h.add_items(F, np.arange(n))
    print(f"HNSW built ({time.perf_counter()-t0:.0f}s)", flush=True)
    h.set_num_threads(1)
    for ef in (50, 200, 800):
        h.set_ef(ef)
        t = time.perf_counter()
        L, _ = h.knn_query(Qv, k=11)
        found = [[j for j in row if j != q][:10] for row, q in zip(L, qi)]
        print(f"hnsw         ef={ef:<5}         {overlap(found, truth):.3f}        {1e3*(time.perf_counter()-t)/Q:7.1f}    ~{2*D*4 + 16*2*4}", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
