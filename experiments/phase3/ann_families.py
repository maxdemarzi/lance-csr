"""Does the sign-code advantage at equal bytes (ann_bytes_bench.py) survive other vector families? (internal use only, see DATASETS.md)

At d/8 bytes per vector (d bits for sign codes = d/8 sub-quantisers x 8 bits for PQ), compare overlap@10 with the exact cosine top-10 after exact re-ranking of the top-200 candidates:
  sign      mean-centred sign codes (random rotation to d bits when needed), exact Hamming scan
  pq        FAISS IVF-PQ (1024 lists, nprobe 32)
  opq       FAISS OPQ + IVF-PQ (same bytes; a learned rotation helps PQ on correlated dimensions)
  hnsw      float HNSW reference (ef 200), not byte-matched
Families (all L2-normalised, cosine ground truth, 200 random queries, the query excluded):
  fourier   joint-RBF Fourier features of the AML HI-Small account features (D=256 complex = 512 dims, 64 B), as in ann_bytes_bench.py
  randproj  dense random Gaussian projection of the same 10 rank-normal account features to 512 dims (64 B): not periodic, no unit-magnitude structure
  mlp256    256-d hidden activations (ReLU) of a plain MLP trained on Elliptic++ actors (367,472 vectors, 32 B): a realistic learned dense embedding
Usage: python ann_families.py   (run from experiments/phase3)
"""
import os
import sys
import time

os.environ["DROP_ABS_TIME"] = "1"
import faiss
import hnswlib
import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
Q = 200


def overlap(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def evaluate(F, name, t0):
    F = np.ascontiguousarray(F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9), dtype=np.float32)
    n, d = F.shape
    rng = np.random.default_rng(0)
    qi = rng.choice(n, size=Q, replace=False)
    Qv = F[qi].copy()
    faiss.omp_set_num_threads(8)
    flat = faiss.IndexFlatIP(d)
    flat.add(F)
    _, T = flat.search(Qv, 11)
    truth = [[j for j in row if j != q][:10] for row, q in zip(T, qi)]
    del flat
    m = d // 8
    print(f"\n{name}: {n:,} vectors, d={d}, {m} bytes per vector for sign codes and PQ ({time.perf_counter()-t0:.0f}s)", flush=True)

    def rerank(I, r, K=200):
        c = I[I >= 0]
        c = c[c != qi[r]][:K]
        return c[np.argsort(-(F[c] @ Qv[r]))[:10]]

    faiss.omp_set_num_threads(1)
    mu = F.mean(axis=0, keepdims=True)
    G = F - mu
    bits = np.packbits(G >= 0, axis=1)
    bidx = faiss.IndexBinaryFlat(d)
    bidx.add(bits)
    qb = np.packbits((Qv - mu) >= 0, axis=1)
    res = {}
    found = [rerank(bidx.search(qb[r : r + 1], 201)[1][0], r) for r in range(Q)]
    res["sign (flat Hamming scan)"] = overlap(found, truth)
    del bidx
    train = F[rng.choice(n, size=min(n, 100_000), replace=False)]
    for label, spec in (("pq", f"IVF1024,PQ{m}"), ("opq", f"OPQ{m},IVF1024,PQ{m}")):
        ix = faiss.index_factory(d, spec, faiss.METRIC_INNER_PRODUCT)
        ix.train(train)
        ix.add(F)
        faiss.extract_index_ivf(ix).nprobe = 32
        found = [rerank(ix.search(Qv[r : r + 1], 201)[1][0], r) for r in range(Q)]
        res[label + " (IVF-PQ, nprobe 32)"] = overlap(found, truth)
        del ix
    h = hnswlib.Index(space="ip", dim=d)
    h.init_index(max_elements=n, ef_construction=100, M=16)
    h.set_num_threads(8)
    h.add_items(F, np.arange(n))
    h.set_ef(200)
    L, _ = h.knn_query(Qv, k=11)
    res["float HNSW (ef 200, not byte-matched)"] = overlap([[j for j in row if j != q][:10] for row, q in zip(L, qi)], truth)
    for k, v in res.items():
        print(f"    {k:<40} overlap@10 {v:.3f}", flush=True)
    print(f"    ({time.perf_counter()-t0:.0f}s)", flush=True)


def main():
    t0 = time.perf_counter()
    import aml_accounts as aa

    df, n = aa.load()
    X, _ = aa.own_features(df, n)
    del df
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    theta = np.random.default_rng(0).standard_normal((Z.shape[1], 256)).astype(np.float32)
    ph = Z @ theta * 0.5
    evaluate(np.hstack([np.cos(ph), np.sin(ph)]), "fourier (AML HI-Small accounts)", t0)
    P = np.random.default_rng(1).standard_normal((Z.shape[1], 512)).astype(np.float32)
    evaluate(Z @ P, "randproj (AML HI-Small accounts, dense random projection)", t0)
    from elliptic_pp_learned import train as train_net
    from suffstat_pp import load

    Zp, y, step, addr = load()
    tr, va = step <= 29, (step >= 30) & (step <= 34)
    rng = np.random.default_rng(0)
    itr = np.where(tr)[0]
    sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
    net, _ = train_net("raw_mlp", Zp[sub], y[sub], Zp[va], y[va], 0)
    with torch.no_grad():
        H = torch.relu(net.head[0](torch.from_numpy(Zp))).numpy()
    evaluate(H, "mlp256 (Elliptic++ MLP hidden activations)", t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
