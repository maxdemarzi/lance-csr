"""Which single centrality feature helps or hurts? Elliptic++ dedup rows (internal use only). Boosting (config (0.02,15,1000,30,500) and (0.1,63,20,0,300), picked by validation AP), seed 0, own + one feature; reference own alone.
The 13 cent columns: pr, pr_rev, core, tri, clus, ego_in, ego_boundary, nb_deg, p2_out, p2_in, recip, degree, hub. Usage: python cent_single.py"""
import os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import ap
g = np.load(os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz"), allow_pickle=True)
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
names = ["pr", "pr_rev", "core", "tri", "clus", "ego_in", "ego_boundary", "nb_deg", "p2_out", "p2_in", "recip", "degree", "hub"]
CF = [(0.05, 7, 200, 10.0, 300), (0.02, 15, 1000, 30.0, 500)]
def run(G):
    best = None
    for lr, lv, msl, l2, it in CF:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
        v = ap(y[va], gb.decision_function(G[va]))
        if best is None or v > best[0]:
            best = (v, ap(y[te], gb.decision_function(G[te])))
    return best
t0 = time.perf_counter()
base = run(g["own"].astype(np.float32))
print(f"own alone: val {base[0]:.3f} test {base[1]:.3f}", flush=True)
for j, nm in enumerate(names):
    G = np.hstack([g["own"], g["cent"][:, [j]]]).astype(np.float32)
    r = run(G)
    print(f"  own + {nm:<13} val {r[0]:.3f} test {r[1]:.3f} ({r[1]-base[1]:+.3f}) ({time.perf_counter()-t0:.0f}s)", flush=True)
G = np.hstack([g["own"], g["cent"][:, [11, 12]]]).astype(np.float32); r = run(G)
print(f"  own + degree + hub   val {r[0]:.3f} test {r[1]:.3f} ({r[1]-base[1]:+.3f})")
print("total")
