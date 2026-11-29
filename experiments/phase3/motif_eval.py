"""Directed triangle role features (ellpp_motif.py) on top of the base own+nb+tx, boosting fixed config (0.1, 63 leaves); base 0.723, noise-column control 0.720, cluster features 0.770. Usage: python motif_eval.py"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import ap
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True); g5 = np.load(os.path.join(C, "groups5.npz"))
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
base = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
t0 = time.perf_counter()
for k, G in {"+motif (8)": np.hstack([base, g5["motif"]]), "own+motif": np.hstack([g["own"], g5["motif"]]).astype(np.float32)}.items():
    for lr, lv, msl, l2, it in ((0.1, 63, 20, 0.0, 300), (0.02, 15, 1000, 30.0, 500)):
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
        print(f"  {k:<12} {G.shape[1]:>4} inputs, config {(lr, lv)}: val {ap(y[va], gb.decision_function(G[va])):.3f} test {ap(y[te], gb.decision_function(G[te])):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print("total")
