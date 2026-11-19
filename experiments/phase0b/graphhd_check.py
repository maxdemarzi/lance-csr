"""Phase 0b: GraphHD encoder sanity check vs. our own WL-kernel baseline.

Protocol follows GraphHD (arXiv 2205.07826): bipolar hypervectors, PageRank-rank node ids
(10 iterations), edge = bind(u, v), graph = majority bundle of edges, class = bundle of
training graph vectors, cosine nearest class. 10-fold stratified CV, repeated 3 times.
Datasets are local copies of Hugging Face mirrors (license unknown): INTERNAL USE ONLY.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"


def load(name):
    rows = [json.loads(line) for line in open(DATA / f"{name}.jsonl")]
    graphs = []
    for r in rows:
        n = r["num_nodes"]
        ei = np.array(r["edge_index"], dtype=np.int64).reshape(2, -1)
        keep = ei[0] != ei[1]  # drop self loops
        ei = ei[:, keep]
        graphs.append((n, ei))
    y = np.array([r["y"][0] for r in rows])
    return graphs, y


def pagerank_rank(n, ei, iters=10, d=0.85):
    """Rank (0 = most central) from 10 power iterations; ties broken by node index."""
    a = sparse.coo_matrix((np.ones(ei.shape[1]), (ei[1], ei[0])), shape=(n, n)).tocsr()
    a.data[:] = 1.0  # unweighted
    out = np.asarray(a.sum(axis=0)).ravel()
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    pr = np.full(n, 1.0 / n)
    for _ in range(iters):
        dangling = pr[out == 0].sum()
        pr = (1 - d) / n + d * (a @ (pr * inv) + dangling / n)
    order = np.lexsort((np.arange(n), -pr))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    return rank


def make_basis(max_nodes, dim, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(max_nodes, dim))


def encode_graph(n, ei, rank, basis):
    if ei.shape[1] == 0:
        return np.zeros(basis.shape[1], dtype=np.int8)
    hu = basis[rank[ei[0]]].astype(np.int32)
    hv = basis[rank[ei[1]]].astype(np.int32)
    s = (hu * hv).sum(axis=0)
    return np.where(s >= 0, 1, -1).astype(np.int8)  # majority; ties -> +1 (deterministic)


def graphhd_cv(graphs, y, dim, seed, folds=10):
    ranks = [pagerank_rank(n, ei) for n, ei in graphs]
    basis = make_basis(max(n for n, _ in graphs), dim, seed)
    t0 = time.perf_counter()
    H = np.stack([encode_graph(n, ei, r, basis) for (n, ei), r in zip(graphs, ranks)])
    enc_s = (time.perf_counter() - t0) / len(graphs)
    accs = []
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(H, y):
        classes = np.unique(y[tr])
        proto = np.stack([H[tr][y[tr] == c].astype(np.int32).sum(axis=0) for c in classes]).astype(np.float64)
        proto = normalize(proto)
        sim = normalize(H[te].astype(np.float64)) @ proto.T
        accs.append((classes[sim.argmax(axis=1)] == y[te]).mean())
    return float(np.mean(accs)), enc_s


def wl_features(graphs, iters=3):
    """1-WL subtree feature counts with unlabeled start (degree as initial label)."""
    vocab, rows, cols, vals = {}, [], [], []
    for gi, (n, ei) in enumerate(graphs):
        nbrs = [[] for _ in range(n)]
        for u, v in ei.T:
            nbrs[u].append(v)
        lab = [len(nb) for nb in nbrs]
        counts = {}
        for it in range(iters + 1):
            for l in lab:
                counts[(it, l)] = counts.get((it, l), 0) + 1
            if it == iters:
                break
            lab = [hash((lab[i], tuple(sorted(lab[j] for j in nbrs[i])))) for i in range(n)]
        for k, c in counts.items():
            rows.append(gi); cols.append(vocab.setdefault(k, len(vocab))); vals.append(c)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(graphs), len(vocab)), dtype=np.float64)


def wl_cv(graphs, y, seed, folds=10):
    X = wl_features(graphs)
    X = normalize(X)
    accs = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = LinearSVC(C=1.0, max_iter=20000).fit(X[tr], y[tr])
        accs.append((clf.predict(X[te]) == y[te]).mean())
    return float(np.mean(accs))


def main(names, dims=(1024, 4096, 10000), repeats=3):
    out = {}
    for name in names:
        graphs, y = load(name)
        major = max(np.bincount(y)) / len(y)
        res = {"n_graphs": len(graphs), "majority": major}
        for dim in dims:
            vals = [graphhd_cv(graphs, y, dim, seed)[0] for seed in range(repeats)]
            res[f"graphhd_{dim}"] = (float(np.mean(vals)), float(np.std(vals)))
        wl = [wl_cv(graphs, y, seed) for seed in range(repeats)]
        res["wl_svm"] = (float(np.mean(wl)), float(np.std(wl)))
        out[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["MUTAG", "PROTEINS", "IMDB-BINARY"])
