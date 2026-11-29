"""Few-shot typology hunt with an analyst in the loop (AMLworld HI-Small patterns, internal use; see DATASETS.md).

Scenario: an investigator has k example patterns of one laundering scheme (one of 8 types) and wants the other instances in a pool of all 370 patterns.
Round 0: rank the unlabelled pool by similarity to the seeds. Then each round the analyst labels the 10 top-ranked unlabelled patterns (true type = relevant, otherwise
not) and the ranking is updated; we report average precision of the ranking over the still-unlabelled pool after rounds 0..3 (labels used: k, k+10, k+20, k+30).
Methods (all similarity-based with the same update, Rocchio: score = cos(x, mean(relevant) - 0.5 * mean(not relevant))):
  vs_hdc      directed VS-Graph hypervectors (aml_patterns_vs.py, K=1, L=1), centred by the pool mean
  wl          directed 1-WL histogram (log1p, l2-normalised)
  stats       16 handcrafted graph statistics, z-scored
And a refit baseline: wl_lr = logistic regression (C=10) on the WL histograms refit every round once both classes are present (round 0 falls back to wl Rocchio).
Mean over the 8 types x 30 random seed draws. Random ranking = the type's base rate. Usage: python aml_typology_hunt.py
"""
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

import aml_patterns as ap
import aml_patterns_vs as vs

DIM = 4096
ROUNDS, BATCH, DRAWS = 3, 10, 30


def rocchio(F, pos, neg):
    q = F[pos].mean(axis=0)
    if len(neg):
        q = q - 0.5 * F[neg].mean(axis=0)
    return normalize(F) @ (q / (np.linalg.norm(q) + 1e-12))


def main():
    graphs, y = ap.parse()
    cb = ap.Codebook(DIM, 0)
    H = vs.encode(graphs, cb, True, k=1, layers=1)
    H = H - H.mean(axis=0)
    W = ap.wl_features(graphs)
    W = normalize(sparse.csr_matrix(W.log1p())).toarray()
    S = ap.handcrafted(graphs)
    S = (S - S.mean(axis=0)) / (S.std(axis=0) + 1e-9)
    feats = {"vs_hdc": H, "wl": W, "stats": S}
    methods = list(feats) + ["wl_lr"]
    types = np.unique(y)
    res = {(m, k): [[] for _ in range(ROUNDS + 1)] for m in methods for k in (1, 2, 5)}
    found = {(m, k): [[] for _ in range(ROUNDS)] for m in methods for k in (1, 2, 5)}
    for k in (1, 2, 5):
        for t in types:
            target = (y == t).astype(int)
            for d in range(DRAWS):
                rng = np.random.default_rng(1000 * k + d)
                seeds = rng.choice(np.flatnonzero(target), size=k, replace=False)
                for m in methods:
                    pos, neg = list(seeds), []
                    for r in range(ROUNDS + 1):
                        unl = np.setdiff1d(np.arange(len(y)), pos + neg)
                        if m == "wl_lr" and neg and pos:
                            lab = np.array(pos + neg)
                            clf = LogisticRegression(C=10, max_iter=300, class_weight="balanced").fit(W[lab], target[lab])
                            sc = clf.decision_function(W)
                        elif m == "wl_lr":
                            sc = rocchio(W, pos, neg)
                        else:
                            sc = rocchio(feats[m], pos, neg)
                        if target[unl].sum() > 0:
                            res[(m, k)][r].append(average_precision_score(target[unl], sc[unl]))
                        top = unl[np.argsort(-sc[unl])[:BATCH]]
                        for j in top:
                            (pos if target[j] else neg).append(int(j))
                        if r < ROUNDS:
                            found[(m, k)][r].append((len(pos) - k) / (target.sum() - k))
    base = np.mean([(y == t).mean() for t in types])
    print(f"average precision over the unlabelled pool, mean over {len(types)} types x {DRAWS} draws (random ranking = base rate {base:.3f})")
    print("(AP over the still-unlabelled pool falls each round for every method because the analyst has already pulled out the easy instances; the discovery table below is the fair measure)")
    print(f"{'k seeds':>8} {'method':<8} " + "  ".join(f"AP r{r}" for r in range(ROUNDS + 1)))
    for k in (1, 2, 5):
        for m in methods:
            print(f"{k:>8} {m:<8} " + "  ".join(f"{np.mean(res[(m, k)][r]):7.3f}" for r in range(ROUNDS + 1)))
    print(f"Discovery (analyst review): fraction of the type's remaining instances found after the analyst has reviewed 10 / 20 / 30 patterns (random ranking finds about {BATCH*100/370:.0f}% / {2*BATCH*100/370:.0f}% / {3*BATCH*100/370:.0f}%)")
    print(f"{'k seeds':>8} {'method':<8} " + "  ".join(f"{BATCH*(r+1):>3} reviewed" for r in range(ROUNDS)))
    for k in (1, 2, 5):
        for m in methods:
            print(f"{k:>8} {m:<8} " + "  ".join(f"{np.mean(found[(m, k)][r]):11.3f}" for r in range(ROUNDS)))


if __name__ == "__main__":
    main()
