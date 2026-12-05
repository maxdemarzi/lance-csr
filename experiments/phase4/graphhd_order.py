"""GraphHD-Order (Sica & Vazquez, CLEI EJ 29(4), 2026) conformance check, following the HDC Labs review.

The review found that the released code's GraphHD-Order bundles node hypervectors chosen by node INDEX, so its output depends only
on the node count, and asked for a reproduction of the PUBLISHED algorithms plus controls. Data: official TUDataset copies
(DD, ENZYMES, MUTAG, NCI1, PROTEINS, PTC_FM; graph counts match the paper), topology only, internal research use.

Encoders (D = 10,000 bipolar; bind = elementwise product; graph = sign(sum); class prototype = sum of training graph vectors;
predict by cosine), each with degree or PageRank centrality:
  GraphHD        rank nodes by centrality, random hv per rank, edge = h(rank u) * h(rank v), graph = sign(sum of edges)
  GraphHD-Level  centrality value -> one of 64 levels (dataset-wide quantiles, correlated level hvs), edge = bind of levels
  GraphHD-Order  sign(sum over nodes of the level hv of the node's centrality)  (published; no edges); also without the sign,
                 because with sum-then-sign the degree version collapses (MUTAG: every graph encodes nearly alike) and the paper's
                 tie and normalisation details are not given
  Order-as-code  sign(sum over nodes of h(node index))  (the released code's behaviour: depends only on node count)
Controls without hypervectors (logistic regression, standardised):
  node count     log(number of nodes)
  profile        histogram of the node centrality values over the same 64 levels, normalised (what GraphHD-Order bundles)
Protocol: 100 random stratified 80/20 splits shared by all methods; weighted F1 (and accuracy) mean; paired Wilcoxon signed-rank
test of each method vs GraphHD with the same centrality, Holm-corrected within dataset.
Plus the review's matched-pair test: random pairs of graphs with the same node count; fraction whose encodings are identical.
"""
import os
import sys
import time

import networkx as nx
import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
D, LEVELS, SPLITS = 10_000, 64, 100


def load_tu(name):
    base = os.path.join(HERE, "data", "tu", name, name)
    A = np.loadtxt(base + "_A.txt", delimiter=",", dtype=np.int64) - 1
    gi = np.loadtxt(base + "_graph_indicator.txt", dtype=np.int64) - 1
    y = np.loadtxt(base + "_graph_labels.txt", dtype=np.int64)
    first = np.searchsorted(gi, np.arange(gi.max() + 1))
    graphs = []
    eg = gi[A[:, 0]]
    order = np.argsort(eg, kind="stable")
    A, eg = A[order], eg[order]
    bounds = np.searchsorted(eg, np.arange(gi.max() + 2))
    for g in range(gi.max() + 1):
        n = int((gi == g).sum()) if g == gi.max() else int(first[g + 1] - first[g])
        e = A[bounds[g] : bounds[g + 1]] - first[g]
        e = e[e[:, 0] < e[:, 1]]  # undirected: keep each edge once, drop self loops
        graphs.append((n, e))
    return graphs, y


def centrality(n, e, kind):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(map(tuple, e))
    if kind == "degree":
        c = dict(G.degree())
    else:
        c = nx.pagerank(G, max_iter=200)
    return np.array([c[i] for i in range(n)], dtype=np.float64)


def rank_of(c):
    order = np.lexsort((np.arange(len(c)), -c))
    r = np.empty(len(c), dtype=np.int64)
    r[order] = np.arange(len(c))
    return r


def main():
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["MUTAG", "PTC_FM", "ENZYMES", "PROTEINS", "NCI1", "DD"]
    rng = np.random.default_rng(0)
    maxn = 6000
    basis = (rng.integers(0, 2, (maxn, D), dtype=np.int8) * 2 - 1)
    lv_base = rng.integers(0, 2, D, dtype=np.int8) * 2 - 1
    flips = rng.permutation(D)
    level_hv = np.empty((LEVELS, D), dtype=np.int8)
    for q in range(LEVELS):
        row = lv_base.copy()
        row[flips[: q * (D // 2) // (LEVELS - 1)]] *= -1
        level_hv[q] = row
    print("dataset | centrality | method | weighted F1 | accuracy | diff vs GraphHD | Holm p | encode s", flush=True)
    for name in names:
        graphs, y = load_tu(name)
        nnodes = np.array([n for n, _ in graphs])
        splits = list(StratifiedShuffleSplit(n_splits=SPLITS, test_size=0.2, random_state=0).split(np.zeros(len(y)), y))
        for kind in ("degree", "pagerank"):
            cents = [centrality(n, e, kind) for n, e in graphs]
            allc = np.concatenate(cents)
            edges_q = np.unique(np.quantile(allc, np.linspace(0, 1, LEVELS + 1)[1:-1]))
            # spread the occupied quantile bins over the full level range (degree has few distinct values; without this only the
            # first few, nearly identical, level hvs are used and every graph encodes alike)
            spread = (LEVELS - 1) / max(len(edges_q), 1)
            lvl = [np.round(np.searchsorted(edges_q, c, side="right") * spread).astype(np.int64) for c in cents]
            feats, times = {}, {}
            t0 = time.perf_counter()
            H = np.zeros((len(graphs), D), dtype=np.int8)
            for g, (n, e) in enumerate(graphs):
                if len(e):
                    r = rank_of(cents[g])
                    H[g] = np.sign((basis[r[e[:, 0]]].astype(np.int32) * basis[r[e[:, 1]]]).sum(0))
            feats["GraphHD"], times["GraphHD"] = H, time.perf_counter() - t0
            t0 = time.perf_counter()
            H = np.zeros((len(graphs), D), dtype=np.int8)
            for g, (n, e) in enumerate(graphs):
                if len(e):
                    H[g] = np.sign((level_hv[lvl[g][e[:, 0]]].astype(np.int32) * level_hv[lvl[g][e[:, 1]]]).sum(0))
            feats["GraphHD-Level"], times["GraphHD-Level"] = H, time.perf_counter() - t0
            t0 = time.perf_counter()
            H = np.stack([np.sign(level_hv[lvl[g]].sum(0, dtype=np.int32)) for g in range(len(graphs))]).astype(np.int8)
            feats["GraphHD-Order (published)"], times["GraphHD-Order (published)"] = H, time.perf_counter() - t0
            H = np.stack([level_hv[lvl[g]].sum(0, dtype=np.int32) for g in range(len(graphs))]).astype(np.int16)
            feats["GraphHD-Order (raw sum, no sign)"] = H
            t0 = time.perf_counter()
            H = np.stack([np.sign(basis[:n].sum(0, dtype=np.int32)) for n, _ in graphs]).astype(np.int8)
            feats["Order-as-code (node count only)"], times["Order-as-code (node count only)"] = H, time.perf_counter() - t0
            ctrl = {
                "control: log node count, logistic": np.log(nnodes)[:, None],
                "control: centrality histogram, logistic": np.stack([np.bincount(l, minlength=LEVELS) / len(l) for l in lvl]),
            }
            scores = {}
            for m, H in feats.items():
                Hf = H.astype(np.float32)
                f1s, accs = [], []
                for tr, te in splits:
                    P = np.stack([Hf[tr][y[tr] == c].sum(0) for c in np.unique(y)])
                    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
                    pred = np.unique(y)[(Hf[te] @ P.T).argmax(1)]
                    f1s.append(f1_score(y[te], pred, average="weighted"))
                    accs.append(accuracy_score(y[te], pred))
                scores[m] = (np.array(f1s), np.array(accs))
            for m, Xc in ctrl.items():
                f1s, accs = [], []
                for tr, te in splits:
                    sc = StandardScaler().fit(Xc[tr])
                    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xc[tr]), y[tr])
                    pred = clf.predict(sc.transform(Xc[te]))
                    f1s.append(f1_score(y[te], pred, average="weighted"))
                    accs.append(accuracy_score(y[te], pred))
                scores[m] = (np.array(f1s), np.array(accs))
            ref = scores["GraphHD"][0]
            others = [m for m in scores if m != "GraphHD"]
            ps = []
            for m in others:
                d = scores[m][0] - ref
                ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
            order = np.argsort(ps)
            holm = np.empty(len(ps))
            running = 0.0
            for rank, i in enumerate(order):
                running = max(running, min(1.0, ps[i] * (len(ps) - rank)))
                holm[i] = running
            print(f"{name} | {kind} | GraphHD | {ref.mean():.4f} | {scores['GraphHD'][1].mean():.4f} | - | - | {times['GraphHD']:.1f}", flush=True)
            for m, hp in zip(others, holm):
                f, a = scores[m]
                print(f"{name} | {kind} | {m} | {f.mean():.4f} | {a.mean():.4f} | {f.mean() - ref.mean():+.4f} | {hp:.2g} | {times.get(m, 0):.1f}", flush=True)
        # matched pairs: same node count, are the encodings identical?
        by_n = {}
        for g, (n, _) in enumerate(graphs):
            by_n.setdefault(n, []).append(g)
        pairs = [(v[0], v[1]) for v in by_n.values() if len(v) >= 2][:200]
        same_code = np.mean([np.array_equal(feats["Order-as-code (node count only)"][a], feats["Order-as-code (node count only)"][b]) for a, b in pairs])
        same_pub = np.mean([np.array_equal(feats["GraphHD-Order (published)"][a], feats["GraphHD-Order (published)"][b]) for a, b in pairs])
        same_ghd = np.mean([np.array_equal(feats["GraphHD"][a], feats["GraphHD"][b]) for a, b in pairs])
        print(f"{name} | matched pairs (same node count, {len(pairs)} pairs, pagerank) | identical encodings: as-code {same_code:.2f}, published Order {same_pub:.2f}, GraphHD {same_ghd:.2f}", flush=True)


if __name__ == "__main__":
    main()
