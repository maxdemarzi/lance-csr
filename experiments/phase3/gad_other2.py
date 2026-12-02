"""GADBench datasets re-run with a bigger boosting search and node degree as an extra feature (follow-up to the T-Social finding, `gad_tsocial2.py`: stronger config +3, degree +2 there).
Inputs own + 1-hop mean + 2-hop mean (as gad_other.py), with and without log degree. Boosting configs: the 3 standard ones (gad_fraud.CONFIGS) and one bigger one (lr 0.1, 127 leaves, min leaf 100, 500 iterations; fixed before this run).
Reports test AUPRC % for: base+3 configs (the earlier protocol), base+4 configs, +deg+3 configs, +deg+4 configs; config by validation AUPRC. Official masks: FULL (default 0-9) and SEMI (default 10-19).
Usage: python gad_other2.py reddit tolokers tfinance weibo"""
import os, sys, time, numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
import gad_fraud as g

base = os.path.join(g.D, "npz")
t0 = time.perf_counter()
FULL = [int(s) for s in os.environ.get("FULL", "0,1,2,3,4,5,6,7,8,9").split(",")]
SEMI = [int(s) for s in os.environ.get("SEMI", "10,11,12,13,14,15,16,17,18,19").split(",")]
BIG = (0.1, 127, 100, 1.0, 500)

def fits(G, y, tr, va, te):
    out = []
    for cfg in g.CONFIGS + [BIG]:
        lr, lv, msl, l2, it = cfg
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
        out.append((ap(y[va], gb.decision_function(G[va])), gb.decision_function(G[te])))
    return out

def pick(f):
    return max(f, key=lambda t: t[0])[1]

for name in sys.argv[1:]:
    d = np.load(os.path.join(base, name + ".npz"))
    X = d["feature"].astype(np.float32); y = d["label"].astype(int); n = len(y)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    A = sparse.csr_matrix((np.ones(len(d["src"]), dtype=np.float32), (d["src"], d["dst"])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr(); A.setdiag(0); A.eliminate_zeros()
    P = g.rn(A); nb1 = P @ X; nb2 = P @ nb1
    ld = np.log1p(np.diff(A.indptr))[:, None].astype(np.float32)
    G0 = np.hstack([X, nb1, nb2]).astype(np.float32); G1 = np.hstack([G0, ld])
    print(f"{name}: {n:,} nodes, {A.nnz // 2:,} links ({time.perf_counter()-t0:.0f}s)", flush=True)
    for setting, cols in (("full", FULL), ("semi", SEMI)):
        res = {"base 3cfg": [], "base 4cfg": [], "+deg 3cfg": [], "+deg 4cfg": []}
        for c in cols:
            tr, va, te = [np.where(d[k][:, c] == 1)[0] for k in ("train_masks", "val_masks", "test_masks")]
            f0 = fits(G0, y, tr, va, te); f1 = fits(G1, y, tr, va, te)
            for k, s in (("base 3cfg", pick(f0[:3])), ("base 4cfg", pick(f0)), ("+deg 3cfg", pick(f1[:3])), ("+deg 4cfg", pick(f1))):
                res[k].append(ap(y[te], s))
        print(f"  {name:<9} {setting:<4} AUPRC | " + " | ".join(f"{k} {100*np.mean(v):.1f} (sd {100*np.std(v):.1f})" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
