"""Why did the 13-feature centrality bundle collapse boosting (own+cent 0.302 vs own 0.388)? Fit own and own+cent under each of the three configurations separately (no validation selection), report val and test AP.
If the collapse appears only under the large configuration (0.1, 63 leaves) the cause is configuration selection on an unrepresentative validation window; if it appears under all three the bundle itself hurts. Elliptic++ dedup, internal use only. Usage: python cent_bundle_cfg.py"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import ap
g = np.load(os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz"), allow_pickle=True)
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
CF = [(0.05, 7, 200, 10.0, 300), (0.02, 15, 1000, 30.0, 500), (0.1, 63, 20, 0.0, 300)]
t0 = time.perf_counter()
for name, G in (("own", g["own"]), ("own+cent", np.hstack([g["own"], g["cent"]]))):
    G = G.astype(np.float32)
    for lr, lv, msl, l2, it in CF:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
        print(f"  {name:<9} config {(lr, lv, msl, l2, it)}: val {ap(y[va], gb.decision_function(G[va])):.3f} test {ap(y[te], gb.decision_function(G[te])):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print("total")
