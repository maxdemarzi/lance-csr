"""Hops-to-nearest-illicit features on Elliptic++ (dedup, internal use only). Boosting with the fixed configuration (0.1, 63 leaves, min leaf 20, 300 rounds), which the validation chose for the base in every earlier run; base own+nb+tx = 0.723 (coinput_eval.py).
Variants: +dist (rolling), +dist_frozen, +dist_perm (control), and +coclu +dist (both label-derived feature sets, rolling) vs +coclu 0.770. Usage: python dist_eval.py"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import ap
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True); g3 = np.load(os.path.join(C, "groups3.npz")); g4 = np.load(os.path.join(C, "groups4.npz")); g4p = np.load(os.path.join(C, "groups4_perm.npz"))
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
base = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
V = {"+dist": np.hstack([base, g4["dist"]]), "+dist_frozen": np.hstack([base, g4["dist_frozen"]]), "+dist_perm (control)": np.hstack([base, g4p["dist"]]), "+coclu +dist": np.hstack([base, g3["coclu"], g4["dist"]])}
t0 = time.perf_counter()
for k, G in V.items():
    gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.0, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
    print(f"  {k:<22} {G.shape[1]:>4} inputs: val {ap(y[va], gb.decision_function(G[va])):.3f} test {ap(y[te], gb.decision_function(G[te])):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print("total")
