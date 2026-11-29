"""Do common-input cluster label features add signal on Elliptic++ (dedup rows, internal use only)? Boosting (3 configs, validation-chosen) on own+nb+tx plus: coclu (rolling label pool), coclu_frozen (labels only from addresses first seen <= step 34),
the permuted-label control (labels shuffled across addresses before building the same features; must not help), and a pure-noise column control (4 random columns). Boosting is deterministic here, so spread between variants of about 0.01 is the noise scale (see fed_vs_boost). Usage: python coinput_eval.py"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import ap
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True); g3 = np.load(os.path.join(C, "groups3.npz")); g3p = np.load(os.path.join(C, "groups3_perm.npz"))
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
base = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
CF = [(0.05, 7, 200, 10.0, 300), (0.02, 15, 1000, 30.0, 500), (0.1, 63, 20, 0.0, 300)]
V = {"base": base, "+coclu": np.hstack([base, g3["coclu"]]), "+coclu_frozen": np.hstack([base, g3["coclu_frozen"]]), "+coclu_perm (control)": np.hstack([base, g3p["coclu"]]),
     "+noise (control)": np.hstack([base, np.random.default_rng(0).normal(size=(len(y), 4)).astype(np.float32)]), "own+coclu only": np.hstack([g["own"], g3["coclu"]]).astype(np.float32), "own only": g["own"].astype(np.float32)}
t0 = time.perf_counter()
for k, G in V.items():
    best = None
    for lr, lv, msl, l2, it in CF:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
        v = ap(y[va], gb.decision_function(G[va]))
        if best is None or v > best[0]:
            best = (v, ap(y[te], gb.decision_function(G[te])), (lr, lv))
    print(f"  {k:<24} {G.shape[1]:>4} inputs: val {best[0]:.3f} test {best[1]:.3f} config {best[2]} ({time.perf_counter()-t0:.0f}s)", flush=True)
print("total")
