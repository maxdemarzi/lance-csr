"""Phase 2 candidate: learned encoder (TrainableHD-style accuracy ceiling) vs a frozen random HDC encoder.

TrainableHD's idea: keep the HDC shape (encode to a D-dimensional vector, compare with class hypervectors) but
let gradient descent adjust the encoder as well as the classes. Here, on the AMLworld account task:
  frozen_proto : h = tanh(W x) with random W (a frozen random-projection HDC encoder), class memory = sum of
                 training h, cosine scoring (the native HDC readout)
  frozen_lr    : same frozen encoder, logistic-regression head
  learned      : the encoder W is trained jointly with a linear head (a one-hidden-layer network, hidden = D),
                 i.e. the TrainableHD structure, using sklearn's MLPClassifier (tanh, Adam)
Input x = the 400 bucket-histogram features (own + out + in + 2-hop) used in aml_accounts.py. Training set =
all train positives + 60k sampled train negatives (all methods). Test = the untouched 20% of accounts, 3 seeds.
This is an accuracy CEILING for encoder learning, not an explainable model: the learned encoder gives up the
exact fact-level decomposition.
"""
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

import aml_accounts as aa

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1024


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    OH = aa.onehot(aa.bucketize(X))
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    H = sparse.hstack([OH, aa.row_norm(A @ OH), aa.row_norm(A.T.tocsr() @ OH), aa.row_norm(aa.row_norm(A) @ (A @ OH))]).tocsr().astype(np.float32)
    print(f"{n:,} accounts, {int(y.sum()):,} positive, input dim {H.shape[1]}, encoder dim {DIM}", flush=True)

    res = {}
    for seed in (0, 1, 2):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, _ = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        ytr, yte = y[tr], y[te]
        sub = np.concatenate([tr[ytr == 1], np.random.default_rng(seed).choice(tr[ytr == 0], size=60000, replace=False)])
        Xs, ys = H[sub].toarray(), y[sub]
        Xte = H[te].toarray()
        W = np.random.default_rng(seed).standard_normal((H.shape[1], DIM)).astype(np.float32) / np.sqrt(H.shape[1])
        enc = lambda x: np.tanh(x @ W)
        Es, Ete = enc(Xs), enc(Xte)

        def rec(name, s):
            res.setdefault(name, []).append((average_precision_score(yte, s), aa.topk_recall(yte, s)))

        proto = normalize(np.stack([Es[ys == 0].sum(axis=0), Es[ys == 1].sum(axis=0)]))
        En = normalize(Ete)
        rec("frozen_proto", En @ proto[1] - En @ proto[0])
        rec("frozen_lr", LogisticRegression(max_iter=400, C=0.1, class_weight="balanced").fit(Es, ys).decision_function(Ete))
        mlp = MLPClassifier(hidden_layer_sizes=(DIM,), activation="tanh", alpha=1e-3, batch_size=512, max_iter=30,
                            early_stopping=True, validation_fraction=0.1, n_iter_no_change=4, random_state=seed)
        mlp.fit(Xs, ys)
        rec("learned_encoder", mlp.predict_proba(Xte)[:, 1])
        print(f"seed {seed}: " + ", ".join(f"{k} AP={v[-1][0]:.3f}" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)

    print(f"\nencoder dim {DIM}; prevalence {100*y.mean():.2f}% (mean over 3 seeds)")
    print(f"{'method':<18} {'AP':>7} {'recall@top1%':>13}")
    for k, v in res.items():
        a = np.array(v)
        print(f"{k:<18} {a[:,0].mean():>7.3f} {a[:,1].mean():>13.3f}   (AP sd {a[:,0].std():.3f})")


if __name__ == "__main__":
    main()
