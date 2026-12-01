"""GADBench datasets other than YelpChi/Amazon, with GADBench's OWN official split masks (train_masks/val_masks/test_masks columns).
Columns 0-9: fully supervised (ratios per dataset); columns 10-19: semi-supervised (100 train / 100 val labelled nodes).
Models as in gad_fraud.py: sum-only Fourier ridge (D=1024), MLP, histogram boosting; inputs: own, +1-hop mean, +1+2-hop means (homogeneous graph, symmetrised, row-normalised).
Convert first (WSL): python3 gad_convert.py <name>.   Usage: python gad_other.py reddit tolokers questions tfinance"""
import os, sys, time
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
import gad_fraud as g

base = os.path.join(g.D, "npz")
t0 = time.perf_counter()
FULL = [int(s) for s in os.environ.get("FULL", "0,1,2").split(",")]
SEMI = [int(s) for s in os.environ.get("SEMI", "10,11,12").split(",")]
for name in sys.argv[1:]:
    d = np.load(os.path.join(base, name + ".npz"))
    X = d["feature"].astype(np.float32); y = d["label"].astype(int); n = len(y)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    A = sparse.csr_matrix((np.ones(len(d["src"]), dtype=np.float32), (d["src"], d["dst"])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr(); A.setdiag(0); A.eliminate_zeros()
    P = g.rn(A); nb1 = P @ X; nb2 = P @ nb1
    V = {"own": X, "own+1hop": np.hstack([X, nb1]), "own+1+2hop": np.hstack([X, nb1, nb2])}
    print(f"{name}: {n:,} nodes, {A.nnz // 2:,} links, fraud rate {y.mean():.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    for setting, cols in (("full", FULL), ("semi", SEMI)):
        for vn, G in V.items():
            G = G.astype(np.float32)
            res = {"ridge": [], "MLP": [], "boosting": []}
            for c in cols:
                tr, va, te = [np.where(d[k][:, c] == 1)[0] for k in ("train_masks", "val_masks", "test_masks")]
                for k, f in (("ridge", lambda: g.fourier_ridge(G[tr], y[tr], G[va], y[va], G[te])), ("MLP", lambda: g.mlp(G[tr], y[tr], G[va], y[va], G[te], c)), ("boosting", lambda: g.boost(G[tr], y[tr], G[va], y[va], G[te], c))):
                    s = f(); res[k].append((auc(y[te], s), ap(y[te], s)))
            print(f"  {name:<9} {setting:<4} {vn:<11} {G.shape[1]:>3} in | " + " | ".join(f"{k} AUROC {100*np.mean([a for a, _ in v]):.1f} AUPRC {100*np.mean([b for _, b in v]):.1f}" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
