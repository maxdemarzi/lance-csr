"""AMLworld pattern-type classification: plain class-memory sums vs retrained class memories (OnlineHD / perceptron style).

Feature sets (hypervector embeddings of the 370 laundering patterns): degree-based HDC (aml_patterns.encode_deg, 1 hop) and the
DIRECTED VS-Graph-style encoding (aml_patterns_vs.encode, K=3, L=3), mean-centred with the training mean as in aml_patterns_vs.py.
Readouts, all on the same 20 random splits and macro-F1 as before (chance 0.125):
  sum        class memory = sum of the training vectors, cosine (what the earlier tables used)
  perceptron after the sum, 20 passes: for each misclassified training vector add it to the true class memory and subtract it from the
             predicted one (unit rate, normalised memories)
  onlinehd   as perceptron but each update is weighted by (1 - cosine to that memory) with learning rate 0.05 (Hernandez-Cano et al.)
Update cost is measured separately in learning_update_cost.py; retraining needs the stored training vectors, plain sums do not.
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

import aml_patterns as ap
import aml_patterns_vs as vs


def fit_sum(H, y, classes):
    return normalize(np.stack([H[y == c].sum(axis=0) for c in classes]))


def fit_retrain(H, y, classes, mode, epochs=20, lr=0.05):
    W = fit_sum(H, y, classes)
    cidx = {c: i for i, c in enumerate(classes)}
    yi = np.array([cidx[c] for c in y])
    Hn = normalize(H)
    order = np.random.default_rng(0).permutation(len(H))
    for _ in range(epochs):
        wrong = 0
        for k in order:
            s = W @ Hn[k]
            p = int(np.argmax(s))
            if p != yi[k]:
                wrong += 1
                if mode == "onlinehd":
                    W[yi[k]] += lr * (1 - s[yi[k]]) * Hn[k]
                    W[p] -= lr * (1 - s[p]) * Hn[k]
                else:
                    W[yi[k]] += lr * Hn[k]
                    W[p] -= lr * Hn[k]
                W[yi[k]] /= max(np.linalg.norm(W[yi[k]]), 1e-9)
                W[p] /= max(np.linalg.norm(W[p]), 1e-9)
        if wrong == 0:
            break
    return W


def main(repeats=20):
    graphs, y = ap.parse()
    cb = ap.Codebook(4096, 0)
    feats = {
        "deg1": ap.encode_deg(graphs, cb, 1),
        "vs_directed": vs.encode(graphs, cb, True, k=3, layers=3),
    }
    print("macro-F1 over 20 random splits (chance 0.125); readouts: sum / perceptron / onlinehd")
    print(f"{'k/class':>8} " + " ".join(f"{name + ' ' + r:>20}" for name in feats for r in ("sum", "perc", "onlinehd")))
    for k in (1, 2, 5, 10, 0):
        sc = {(n, r): [] for n in feats for r in ("sum", "perc", "onlinehd")}
        for rep in range(repeats):
            tr, te = ap.split(y, k, np.random.default_rng(rep))
            classes = np.unique(y[tr])
            for name, F in feats.items():
                Fc = F - F[tr].mean(axis=0)
                Wsum = fit_sum(Fc[tr], y[tr], classes)
                Wp = fit_retrain(Fc[tr], y[tr], classes, "perc")
                Wo = fit_retrain(Fc[tr], y[tr], classes, "onlinehd")
                Xte = normalize(Fc[te])
                for r, W in (("sum", Wsum), ("perc", Wp), ("onlinehd", Wo)):
                    pred = classes[np.argmax(Xte @ W.T, axis=1)]
                    sc[(name, r)].append(f1_score(y[te], pred, average="macro"))
        label = "80%" if k == 0 else str(k)
        print(f"{label:>8} " + " ".join(f"{np.mean(v):>20.3f}" for v in sc.values()), flush=True)


if __name__ == "__main__":
    main()
