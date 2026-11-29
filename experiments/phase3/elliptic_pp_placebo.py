"""Placebo checks for the large graph-context lift on Elliptic++ actors (internal use only, see DATASETS.md).

The same-step link construction (elliptic_pp_graph.py) lifted every model by 0.2-0.3 AP. Two ways that could be an artefact rather than real neighbour information:
  degree_only   own features + log in/out same-step degree (no neighbour features at all): are the lift just a count of how many addresses co-occur?
  placebo       own features + degrees + neighbour feature means where each row's neighbours are replaced by RANDOM rows of the same time step with the same in/out degree
                (degree-preserving, information-free apart from step and degree)
  real          the actual same-step links (the elliptic_pp_graph.py setting)
  own_only      reference
All with DROP_ABS_TIME=1 (set below) so the absolute-time columns are not used. Models: plain MLP and boosting with the validation-chosen configuration (lr 0.05, 7 leaves, min leaf 200, L2 10, 300 rounds), 3 seeds each.
If 'placebo' or 'degree_only' recovers most of the 'real' lift, the real lift is not evidence of neighbour information. Usage: python elliptic_pp_placebo.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np
import torch
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier

from elliptic_pp_graph_kme import build_graph
from elliptic_pp_learned import train
from suffstat_pp import ap, load


def random_same_step(step, deg, rng):
    """Sparse row-normalised matrix: row i has deg[i] (rounded) random columns drawn uniformly from the rows of the same step."""
    n = len(step)
    rows, cols = [], []
    order = np.argsort(step, kind="stable")
    for t in np.unique(step):
        idx = order[np.searchsorted(step[order], t) : np.searchsorted(step[order], t, side="right")]
        d = np.rint(np.expm1(deg[idx])).astype(int)
        tot = int(d.sum())
        if tot == 0:
            continue
        rows.append(np.repeat(idx, d))
        cols.append(idx[rng.integers(0, len(idx), size=tot)])
    r, c = np.concatenate(rows), np.concatenate(cols)
    M = sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
    cnt = np.asarray(M.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(cnt, 1.0)) @ M


def evaluate(G, y, tr, va, te, label, t0):
    mlp, gbm = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        itr = np.where(tr)[0]
        sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
        net, _ = train("raw_mlp", G[sub], y[sub], G[va], y[va], seed)
        with torch.no_grad():
            mlp.append(ap(y[te], net(torch.from_numpy(G[te])).numpy()))
        gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10.0, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], y[tr])
        gbm.append(ap(y[te], gb.decision_function(G[te])))
    print(f"  {label:<12} {G.shape[1]:>3} inputs: MLP test AP {np.mean(mlp):.3f} (sd {np.std(mlp):.3f}) | boosting {np.mean(gbm):.3f} (sd {np.std(gbm):.3f})  ({time.perf_counter()-t0:.0f}s)", flush=True)


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    Aout, Ain, lo, li = build_graph(y, step, addr)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    deg = np.stack([lo, li], axis=1).astype(np.float32)
    rng = np.random.default_rng(0)
    Pout, Pin = random_same_step(step, lo, rng), random_same_step(step, li, rng)
    variants = {
        "own_only": Z,
        "degree_only": np.hstack([Z, deg]),
        "placebo": np.hstack([Z, Pout @ Z, Pin @ Z, deg]),
        "real": np.hstack([Z, Aout @ Z, Ain @ Z, deg]),
    }
    print(f"{len(y):,} rows, test {te.sum():,}", flush=True)
    for k, G in variants.items():
        evaluate(G.astype(np.float32), y, tr, va, te, k, t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
