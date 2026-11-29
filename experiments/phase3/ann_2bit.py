"""Does the sign-code advantage survive at more than 1 bit per dimension? (internal use only; AML HI-Small Fourier account vectors, 515,088 x 512 dims)

Codes: sign1 = sign of the mean-centred dimension (512 bits = 64 B); sign2 = two bits per dimension (sign, and whether |x - mean| exceeds the dimension's median absolute deviation; 1024 bits = 128 B), compared by Hamming distance.
PQ: IVF1024 + PQ with 64 and 128 sub-quantisers (64 B and 128 B), and OPQ + IVF-PQ at 128 B. Overlap@10 with the exact cosine top-10 after exact re-ranking of the top-200 candidates (200 queries, one run).
Reference at 64 B from ann_families.py: sign 0.914, PQ 0.735, OPQ 0.742, float HNSW 0.877. Usage: python ann_2bit.py
"""
import os
import sys
import time

import faiss
import numpy as np
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
Q = 200


def overlap(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def main():
    t0 = time.perf_counter()
    import aml_accounts as aa

    df, n = aa.load()
    X, _ = aa.own_features(df, n)
    del df
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    theta = np.random.default_rng(0).standard_normal((Z.shape[1], 256)).astype(np.float32)
    ph = Z @ theta * 0.5
    F = np.ascontiguousarray(np.hstack([np.cos(ph), np.sin(ph)]) / np.sqrt(256), dtype=np.float32)
    d = F.shape[1]
    rng = np.random.default_rng(0)
    qi = rng.choice(n, size=Q, replace=False)
    Qv = F[qi].copy()
    faiss.omp_set_num_threads(8)
    flat = faiss.IndexFlatIP(d)
    flat.add(F)
    _, T = flat.search(Qv, 11)
    truth = [[j for j in row if j != q][:10] for row, q in zip(T, qi)]
    del flat
    print(f"{n:,} vectors, {d} dims; ground truth ({time.perf_counter()-t0:.0f}s)", flush=True)

    def rerank(I, r):
        c = I[I >= 0]
        c = c[c != qi[r]][:200]
        return c[np.argsort(-(F[c] @ Qv[r]))[:10]]

    faiss.omp_set_num_threads(1)
    mu = F.mean(axis=0, keepdims=True)
    mad = np.median(np.abs(F - mu), axis=0, keepdims=True)

    def code(M, bits):
        c = M - mu
        parts = [c >= 0] if bits == 1 else [c >= 0, np.abs(c) > mad]
        return np.packbits(np.hstack(parts), axis=1)

    for bits in (1, 2):
        bidx = faiss.IndexBinaryFlat(d * bits)
        bidx.add(code(F, bits))
        qb = code(Qv, bits)
        found = [rerank(bidx.search(qb[r : r + 1], 201)[1][0], r) for r in range(Q)]
        print(f"  sign{bits} ({d * bits // 8} B per vector, Hamming scan): overlap@10 {overlap(found, truth):.3f}", flush=True)
        del bidx
    train = F[rng.choice(n, size=100_000, replace=False)]
    for label, spec, nbytes in (("pq64", "IVF1024,PQ64", 64), ("pq128", "IVF1024,PQ128", 128), ("opq128", "OPQ128,IVF1024,PQ128", 128)):
        ix = faiss.index_factory(d, spec, faiss.METRIC_INNER_PRODUCT)
        ix.train(train)
        ix.add(F)
        faiss.extract_index_ivf(ix).nprobe = 32
        found = [rerank(ix.search(Qv[r : r + 1], 201)[1][0], r) for r in range(Q)]
        print(f"  {label} ({nbytes} B per vector, IVF nprobe 32): overlap@10 {overlap(found, truth):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        del ix
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
