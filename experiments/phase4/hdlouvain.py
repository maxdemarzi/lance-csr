"""HDLouvain (Gul et al., arXiv 2610.30687), as restated in the HDC Labs review, on labelled public data (MNIST, 70,000 images).

The paper clusters mass spectra and, on real data, reports only modularity and time; the review asks for label-based quality,
representative variants, arrival order and novel groups. MNIST has labels, so cluster quality can be scored directly.

Pipeline (paper): ID-level binary encoding (here pixel id XOR quantised intensity level, D = 2,048, 16 levels, majority bundle),
weighted kNN graph with w = 1 - normalised Hamming distance, Louvain on a bootstrap fraction, one representative per community by
bitwise majority (ties to 0), then each later point joins its nearest representative if within a normalised-Hamming threshold,
otherwise it founds a new group and becomes a representative. Representatives are never updated. No mass buckets (one bucket).
Our choices: k = 10 neighbours (faiss binary flat index), networkx Louvain (resolution 1, seed 0), threshold = 95th percentile of
bootstrap member-to-representative distances.
Compared:
  static      Louvain on the full kNN graph (all 70,000 points)
  hdl-major   HDLouvain, majority representatives, fixed (the paper)
  hdl-medoid  same with the community medoid (member with least total Hamming distance to a 200-member sample) as representative
  hdl-update  majority representatives recomputed from all members every 5,000 arrivals (the review's 'periodically updated')
Arrival orders: random; and 'novel', where the bootstrap holds digits 0-6 only and 7-9 arrive only in the stream.
Metrics: NMI and ARI against digit labels, number of clusters, wall time (one process; graph + Louvain + assignment).
"""
import os
import sys
import time

import faiss
import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = os.path.dirname(os.path.abspath(__file__))
D, LEVELS, K = 2048, 16, 10


def encode(X, seed=0):
    rng = np.random.default_rng(seed)
    f = X.shape[1]
    ID = rng.integers(0, 2, (f, D), dtype=np.uint8)
    base = rng.integers(0, 2, D, dtype=np.uint8)
    flips = rng.permutation(D)
    L = np.empty((LEVELS, D), dtype=np.uint8)
    for q in range(LEVELS):
        row = base.copy()
        row[flips[: q * (D // 2) // (LEVELS - 1)]] ^= 1
        L[q] = row
    Q = np.minimum(X.astype(np.int32) * LEVELS // 256, LEVELS - 1)
    out = np.empty((len(X), D // 8), dtype=np.uint8)
    for i in range(len(X)):
        cnt = (L[Q[i]] ^ ID).sum(0, dtype=np.int32)
        out[i] = np.packbits(cnt > f // 2)
    return out


def knn_graph(P, idx):
    index = faiss.IndexBinaryFlat(D)
    index.add(P[idx])
    dist, nb = index.search(P[idx], K + 1)
    G = nx.Graph()
    G.add_nodes_from(range(len(idx)))
    for i in range(len(idx)):
        for d, j in zip(dist[i, 1:], nb[i, 1:]):
            if j >= 0 and j != i:
                G.add_edge(i, int(j), weight=1.0 - d / D)
    return G


def louvain(G):
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=0)
    lab = np.empty(G.number_of_nodes(), dtype=np.int64)
    for c, members in enumerate(comms):
        lab[list(members)] = c
    return lab


def ham(a, B):
    return np.bitwise_count(np.bitwise_xor(B, a[None, :])).sum(1)


def majority(Pm):
    bits = np.unpackbits(Pm, axis=1)
    return np.packbits(bits.sum(0) * 2 > len(Pm))  # ties -> 0


def medoid(Pm, rng):
    s = Pm if len(Pm) <= 200 else Pm[rng.choice(len(Pm), 200, replace=False)]
    tot = np.array([ham(s[i], s).sum() for i in range(len(s))])
    return s[tot.argmin()]


def hdlouvain(P, order, frac, variant, rng):
    n = len(order)
    nb = int(frac * n)
    boot, stream = order[:nb], order[nb:]
    t0 = time.perf_counter()
    lab_b = louvain(knn_graph(P, boot))
    labels = np.full(len(P), -1, dtype=np.int64)
    labels[boot] = lab_b
    ncl = lab_b.max() + 1
    reps = []
    for c in range(ncl):
        m = P[boot[lab_b == c]]
        reps.append(medoid(m, rng) if variant == "medoid" else majority(m))
    reps = np.array(reps)
    dists = np.concatenate([ham(reps[c], P[boot[lab_b == c]]) for c in range(ncl)]) / D
    thr = np.quantile(dists, 0.95)
    for t, i in enumerate(stream):
        d = ham(P[i], reps) / D
        j = int(d.argmin())
        if d[j] <= thr:
            labels[i] = j
        else:
            labels[i] = len(reps)
            reps = np.vstack([reps, P[i][None, :]])
        if variant == "update" and (t + 1) % 5000 == 0:
            seen = labels >= 0
            for c in np.unique(labels[seen]):
                reps[c] = majority(P[seen & (labels == c)])
    return labels, time.perf_counter() - t0, thr


def score(lab, y, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    return normalized_mutual_info_score(y[m], lab[m]), adjusted_rand_score(y[m], lab[m]), len(np.unique(lab[m]))


def main():
    z = np.load(os.path.join(HERE, "data", "mnist.npz"))
    X, y = z["X"], z["y"]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(y)
    sel = np.random.default_rng(0).permutation(len(y))[:n]
    X, y = X[sel], y[sel]
    t0 = time.perf_counter()
    P = encode(X)
    print(f"{n} images encoded to {D}-bit codes in {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    lab_s = louvain(knn_graph(P, np.arange(n)))
    t_s = time.perf_counter() - t0
    s = score(lab_s, y)
    print("order | method | bootstrap | NMI | ARI | clusters | time s | threshold | NMI on stream points | NMI on digits 7-9", flush=True)
    late = y >= 7
    print(f"- | static Louvain (all points) | 100% | {s[0]:.4f} | {s[1]:.4f} | {s[2]} | {t_s:.0f} | - | - | {score(lab_s, y, late)[0]:.4f}", flush=True)
    rng = np.random.default_rng(1)
    for order_name in ("random", "novel"):
        if order_name == "random":
            order = rng.permutation(n)
        else:
            early, lat = np.where(y < 7)[0], np.where(y >= 7)[0]
            early = rng.permutation(early)
            # bootstrap fraction is drawn from digits 0-6 only; the rest (incl. all of 7-9) streams in random order
            order = None
        for frac in (0.5, 0.3):
            for variant in ("major", "medoid", "update"):
                if order_name == "novel":
                    nb = min(int(frac * n), len(early))
                    rest = rng.permutation(np.concatenate([early[nb:], lat]))
                    order = np.concatenate([early[:nb], rest])
                lab, t, thr = hdlouvain(P, order, frac, variant, np.random.default_rng(2))
                s = score(lab, y)
                stream_mask = np.zeros(n, bool)
                stream_mask[order[int(frac * n):]] = True
                print(f"{order_name} | hdl-{variant} | {int(frac * 100)}% | {s[0]:.4f} | {s[1]:.4f} | {s[2]} | {t:.0f} | {thr:.3f} | {score(lab, y, stream_mask)[0]:.4f} | {score(lab, y, late)[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()
