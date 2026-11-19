"""Phase 2 first cut: few-shot laundering-pattern type classification on IBM AMLworld HI-Small.

Each of the 370 ground-truth laundering patterns (8 types: fan-in, fan-out, cycle, gather-scatter,
scatter-gather, bipartite, stack, random) is a small directed multigraph of transactions. Task: predict
the type from the graph, using k labeled examples per class (k = 1, 2, 5, 10, and 80% of the data).
Data: IBM AMLworld, CDLA-Sharing-1.0 (internal use here; see DATASETS.md).

Methods
  hdc_struct : GraphHD-style structure. Node id = PageRank rank in the pattern; edge = bind(h[u], permute(h[v]))
               so direction matters; graph = sum of edges; class memory = sum of training graphs; cosine.
  hdc_attr   : role-bound edge attributes only (cross-currency flag, log-amount bucket, time-order bucket).
  hdc_both   : normalised sum of the two.
  lr_hand    : logistic regression on handcrafted graph statistics (counts, degrees, density, ...).
  wl_svm     : directed 1-WL subtree counts + linear SVM.
Type names are used only as labels; nothing derived from the block header enters any feature.
"""
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC
from scipy import sparse

DATA = Path(__file__).parent / "data"
DIM = 4096


def parse():
    graphs, labels = [], []
    cur, typ = None, None
    for line in open(DATA / "HI-Small_Patterns.txt", encoding="utf-8"):
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            typ = line.split(" - ")[1].split(":")[0].strip()
            cur = []
        elif line.startswith("END LAUNDERING ATTEMPT"):
            graphs.append(cur)
            labels.append(typ)
            cur = None
        elif cur is not None and line:
            p = line.split(",")
            cur.append(dict(ts=p[0], src=(p[1], p[2]), dst=(p[3], p[4]), amt=float(p[5]), cur_in=p[6], cur_out=p[8], fmt=p[9]))
    return graphs, np.array(labels)


def to_arrays(edges):
    nodes = {}
    for e in edges:
        for k in (e["src"], e["dst"]):
            nodes.setdefault(k, len(nodes))
    n = len(nodes)
    u = np.array([nodes[e["src"]] for e in edges])
    v = np.array([nodes[e["dst"]] for e in edges])
    return n, u, v


def pagerank_rank(n, u, v, iters=10, d=0.85):
    out = np.bincount(u, minlength=n).astype(float)
    pr = np.full(n, 1.0 / n)
    for _ in range(iters):
        nxt = np.full(n, (1 - d) / n)
        dangling = pr[out == 0].sum()
        contrib = np.zeros(n)
        np.add.at(contrib, v, pr[u] / np.maximum(out[u], 1))
        pr = nxt + d * (contrib + dangling / n)
    order = np.lexsort((np.arange(n), -pr))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    return rank


class Codebook:
    def __init__(self, dim, seed):
        self.dim, self.seed, self.cache = dim, seed, {}

    def sym(self, key):
        if key not in self.cache:
            import hashlib

            h = hashlib.sha256(f"{self.seed}|{key}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            self.cache[key] = rng.integers(0, 2, self.dim, dtype=np.int8) * 2 - 1
        return self.cache[key]


def encode_struct(graphs, cb):
    out = np.zeros((len(graphs), cb.dim), dtype=np.float32)
    for gi, g in enumerate(graphs):
        n, u, v = to_arrays(g)
        rank = pagerank_rank(n, u, v)
        for a, b in zip(u, v):
            out[gi] += cb.sym(("n", int(rank[a]))) * np.roll(cb.sym(("n", int(rank[b]))), 1)
    return out


def encode_deg(graphs, cb, hops=1):
    """Node identity from degree (hops=1) or degree plus neighbour-degree multiset (hops=2); edge = bind(u, perm(v))."""
    out = np.zeros((len(graphs), cb.dim), dtype=np.float32)
    for gi, g in enumerate(graphs):
        n, u, v = to_arrays(g)
        indeg, outdeg = np.bincount(v, minlength=n), np.bincount(u, minlength=n)
        key = [(min(int(indeg[i]), 8), min(int(outdeg[i]), 8)) for i in range(n)]
        if hops == 2:
            nb = [[] for _ in range(n)]
            for a, b in zip(u, v):
                nb[a].append(("o", key[b]))
                nb[b].append(("i", key[a]))
            key = [(key[i], tuple(sorted(nb[i]))) for i in range(n)]
        for a, b in zip(u, v):
            out[gi] += cb.sym(("d", key[a])) * np.roll(cb.sym(("d", key[b])), 1)
    return out


def encode_attr(graphs, cb):
    out = np.zeros((len(graphs), cb.dim), dtype=np.float32)
    for gi, g in enumerate(graphs):
        order = np.argsort([e["ts"] for e in g])
        pos = np.empty(len(g), dtype=int)
        pos[order] = np.arange(len(g))
        for k, e in enumerate(g):
            facts = [
                ("xcur", e["cur_in"] != e["cur_out"]),
                ("amt", int(math.log10(max(e["amt"], 1.0)))),
                ("time", int(4 * pos[k] / max(len(g), 1))),
            ]
            for role, val in facts:
                out[gi] += cb.sym(("r", role)) * cb.sym(("v", role, val))
    return out


def handcrafted(graphs):
    rows = []
    for g in graphs:
        n, u, v = to_arrays(g)
        indeg, outdeg = np.bincount(v, minlength=n), np.bincount(u, minlength=n)
        both = set(zip(u.tolist(), v.tolist()))
        recip = sum(1 for a, b in both if (b, a) in both) / max(len(both), 1)
        amts = np.array([e["amt"] for e in g])
        rows.append([
            n, len(g), len(both), len(g) / n, (outdeg == 0).sum(), (indeg == 0).sum(),
            outdeg.max(), indeg.max(), outdeg.mean(), indeg.mean(), outdeg.std(), indeg.std(),
            recip, math.log10(max(amts.sum(), 1)), amts.std() / (amts.mean() + 1e-9),
            len({e["cur_in"] for e in g}),
        ])
    return np.array(rows, dtype=float)


def wl_features(graphs, iters=3):
    vocab, rows, cols, vals = {}, [], [], []
    for gi, g in enumerate(graphs):
        n, u, v = to_arrays(g)
        outn = [[] for _ in range(n)]
        inn = [[] for _ in range(n)]
        for a, b in zip(u, v):
            outn[a].append(b)
            inn[b].append(a)
        lab = [(len(inn[i]), len(outn[i])) for i in range(n)]
        counts = {}
        for it in range(iters + 1):
            for l in lab:
                counts[(it, l)] = counts.get((it, l), 0) + 1
            if it == iters:
                break
            lab = [hash((lab[i], tuple(sorted(lab[j] for j in inn[i])), tuple(sorted(lab[j] for j in outn[i])))) for i in range(n)]
        for k, c in counts.items():
            rows.append(gi); cols.append(vocab.setdefault(k, len(vocab))); vals.append(c)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(graphs), len(vocab)), dtype=float)


def proto_predict(Htr, ytr, Hte):
    classes = np.unique(ytr)
    proto = normalize(np.stack([Htr[ytr == c].sum(axis=0) for c in classes]))
    return classes[(normalize(Hte) @ proto.T).argmax(axis=1)]


def split(y, k, rng):
    tr = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        tr.extend(idx[: (k if k else int(0.8 * len(idx)))])
    tr = np.array(tr)
    te = np.setdiff1d(np.arange(len(y)), tr)
    return tr, te


def main(repeats=20):
    graphs, y = parse()
    print(len(graphs), "patterns;", dict(zip(*np.unique(y, return_counts=True))))
    cb = Codebook(DIM, 0)
    S = encode_struct(graphs, cb)
    A = encode_attr(graphs, cb)
    D1, D2 = encode_deg(graphs, cb, 1), encode_deg(graphs, cb, 2)
    both = normalize(S) + normalize(A)
    Hf = StandardScaler().fit_transform(handcrafted(graphs))
    W = normalize(wl_features(graphs))
    print(f"{'k/class':>8} {'hdc_struct':>11} {'hdc_attr':>9} {'hdc_both':>9} {'hdc_deg1':>9} {'hdc_deg2':>9} {'lr_hand':>8} {'wl_svm':>7}   (macro-F1 mean over {repeats} splits)")
    for k in (1, 2, 5, 10, 0):
        sc = {m: [] for m in ("hdc_struct", "hdc_attr", "hdc_both", "hdc_deg1", "hdc_deg2", "lr_hand", "wl_svm")}
        for r in range(repeats):
            tr, te = split(y, k, np.random.default_rng(r))
            f = lambda p: f1_score(y[te], p, average="macro")
            sc["hdc_struct"].append(f(proto_predict(S[tr], y[tr], S[te])))
            sc["hdc_attr"].append(f(proto_predict(A[tr], y[tr], A[te])))
            sc["hdc_both"].append(f(proto_predict(both[tr], y[tr], both[te])))
            sc["hdc_deg1"].append(f(proto_predict(D1[tr], y[tr], D1[te])))
            sc["hdc_deg2"].append(f(proto_predict(D2[tr], y[tr], D2[te])))
            sc["lr_hand"].append(f(LogisticRegression(max_iter=2000, C=1.0).fit(Hf[tr], y[tr]).predict(Hf[te])))
            sc["wl_svm"].append(f(LinearSVC(C=1.0, max_iter=20000).fit(W[tr], y[tr]).predict(W[te])))
        label = "80%" if k == 0 else str(k)
        print(f"{label:>8} " + " ".join(f"{np.mean(v):>{w}.3f}" for v, w in zip(sc.values(), (11, 9, 9, 9, 9, 8, 7))))


if __name__ == "__main__":
    main()
