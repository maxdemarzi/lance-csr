"""Literature-driven test: VS-Graph-style encoding (arXiv 2512.03394) on the AMLworld pattern-type task.

VS-Graph (as described in the paper): (1) Spike Diffusion: every node starts with a unit spike that is summed over
neighbours for K hops; nodes are ranked by the resulting score and each rank maps to a random binary hypervector
(tied scores share a vector here). (2) Associative Message Passing: for L layers each node takes the bitwise OR of its
neighbours' vectors and blends it with its previous state using factor alpha. (3) Readout: mean over node vectors
gives the graph embedding; class memory = mean of training embeddings; cosine scoring.
The paper uses undirected topology; laundering patterns are directional (fan-in vs fan-out), so we also test a
DIRECTED variant that diffuses and passes messages along out-edges and in-edges separately and concatenates.
Compared on the same 20 random splits and macro-F1 as aml_patterns.py (chance 0.125). Data: IBM AMLworld HI-Small.
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

import aml_patterns as ap

DIM = 4096


def adjacency(g):
    n, u, v = ap.to_arrays(g)
    A = np.zeros((n, n), dtype=np.float32)
    np.add.at(A, (u, v), 1.0)  # directed multi-edge counts
    return n, A


def spike_scores(A, k):
    s = np.ones(A.shape[0], dtype=np.float64)
    for _ in range(k):
        s = A @ s + s  # sum over neighbours (plus own spike so isolated nodes keep a score)
    return s


def dense_rank(scores):
    rounded = np.round(scores / (np.abs(scores).max() + 1e-12), 6)
    uniq, inv = np.unique(rounded, return_inverse=True)
    return inv


def node_vectors(ranks, cb):
    return np.stack([(cb.sym(("vs", int(r))) > 0).astype(np.float32) for r in ranks])


def message_passing(H, A, layers, alpha):
    for _ in range(layers):
        nb = (A @ H > 0).astype(np.float32)  # bitwise OR of neighbours' binary vectors
        H = alpha * H + (1 - alpha) * nb
    return H


def encode(graphs, cb, directed, k=2, layers=2, alpha=0.5):
    out = []
    for g in graphs:
        n, A = adjacency(g)
        if directed:
            parts = []
            for M in (A, A.T):  # out-edges, then in-edges
                r = dense_rank(spike_scores(M, k))
                H = message_passing(node_vectors(r, cb), M, layers, alpha)
                parts.append(H.mean(axis=0))
            out.append(np.concatenate(parts))
        else:
            M = ((A + A.T) > 0).astype(np.float32)
            r = dense_rank(spike_scores(M, k))
            H = message_passing(node_vectors(r, cb), M, layers, alpha)
            out.append(H.mean(axis=0))
    return np.array(out, dtype=np.float32)


def main(repeats=20):
    graphs, y = ap.parse()
    cb = ap.Codebook(DIM, 0)
    feats = {
        "vs_undirected": encode(graphs, cb, False),
        "vs_directed": encode(graphs, cb, True),
        "vs_directed_k1_l1": encode(graphs, cb, True, k=1, layers=1),
        "vs_directed_k3_l3": encode(graphs, cb, True, k=3, layers=3),
    }
    # prototypes from means; centre by the global mean so cosine is not dominated by the shared 'half ones' offset
    print(f"{'k/class':>8} " + " ".join(f"{k:>18}" for k in feats) + "   (macro-F1 mean over 20 splits)")
    for k in (1, 2, 5, 10, 0):
        sc = {m: [] for m in feats}
        for r in range(repeats):
            tr, te = ap.split(y, k, np.random.default_rng(r))
            for m, F in feats.items():
                mu = F[tr].mean(axis=0)
                Fc = F - mu
                classes = np.unique(y[tr])
                proto = normalize(np.stack([Fc[tr][y[tr] == c].mean(axis=0) for c in classes]))
                pred = classes[(normalize(Fc[te]) @ proto.T).argmax(axis=1)]
                sc[m].append(f1_score(y[te], pred, average="macro"))
        label = "80%" if k == 0 else str(k)
        print(f"{label:>8} " + " ".join(f"{np.mean(v):>18.3f}" for v in sc.values()))


if __name__ == "__main__":
    main()
