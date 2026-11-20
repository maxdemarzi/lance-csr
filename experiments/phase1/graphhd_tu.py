"""GraphHD sanity check on the cleaned TU datasets from the nd7141/graph_datasets mirror (NCI1, DD, PTC_FM, plus the
cleaned MUTAG and PROTEINS). These are NOT the standard TUDataset versions (graph counts differ, see the log), so the
numbers are not comparable to the literature; the comparison here is GraphHD vs our own 1-WL + linear SVM baseline.
Protocol as graphhd_check.py: 10-fold stratified CV x 3 repeats, dimension 10,000 (and 4,096).
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "phase0b"))
import graphhd_check as gc  # noqa: E402

import os

# TU_OFFICIAL=1 reads the official TUDataset files (data/tu_official, unzipped from chrsmrrs.github.io) and keeps ALL classes
OFFICIAL = os.environ.get("TU_OFFICIAL") == "1"
ROOT = Path(__file__).parent / "data" / ("tu_official" if OFFICIAL else "tu")


def load_tu(name):
    base = glob.glob(str(ROOT / "**" / f"{name}_A.txt"), recursive=True)[0][: -len("_A.txt")]
    edges = np.loadtxt(base + "_A.txt", delimiter=",", dtype=np.int64) - 1
    ind = np.loadtxt(base + "_graph_indicator.txt", dtype=np.int64) - 1
    y_raw = np.loadtxt(base + "_graph_labels.txt", dtype=np.int64)
    y = np.unique(y_raw, return_inverse=True)[1].astype(int) if OFFICIAL else (y_raw == y_raw.max()).astype(int)
    n_graphs = len(y)
    first = np.zeros(n_graphs + 1, dtype=np.int64)
    np.add.at(first, ind + 1, 1)
    first = np.cumsum(first)
    graphs = []
    g_of_edge = ind[edges[:, 0]]
    order = np.argsort(g_of_edge, kind="stable")
    edges, g_of_edge = edges[order], g_of_edge[order]
    bounds = np.searchsorted(g_of_edge, np.arange(n_graphs + 1))
    for g in range(n_graphs):
        e = edges[bounds[g] : bounds[g + 1]] - first[g]
        e = e[e[:, 0] != e[:, 1]]
        graphs.append((int(first[g + 1] - first[g]), e.T.copy()))
    return graphs, y


def main(names):
    for name in names:
        graphs, y = load_tu(name)
        print(f"\n== {name}: {len(graphs)} graphs, avg nodes {np.mean([n for n, _ in graphs]):.1f}, majority {max(np.bincount(y))/len(y):.3f}", flush=True)
        for dim in (4096, 10000):
            vals = [gc.graphhd_cv(graphs, y, dim, seed)[0] for seed in range(3)]
            print(f"  GraphHD D={dim:<6} acc {np.mean(vals):.3f} (sd {np.std(vals):.3f})", flush=True)
        wl = [gc.wl_cv(graphs, y, seed) for seed in range(3)]
        print(f"  WL + linear SVM      acc {np.mean(wl):.3f} (sd {np.std(wl):.3f})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["PTC_FM", "NCI1", "DD", "MUTAG", "PROTEINS"])
