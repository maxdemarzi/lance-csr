"""Yelp/Amazon MLP with GADBench's OFFICIAL masks (fully supervised masks 0-2), instead of my inferred 70/10/20 split. Tests whether the split explains the published MLP gap (Yelp 47.7, Amazon 87.3).
Reuses gad_mlp_check.run. Configs: mine, GADBench-like (raw, no pos_weight, 64x2, 100 ep, lr 1e-2). Also boosting (gad_fraud first config) as a sanity anchor."""
import numpy as np, time, sys, types
src = open("gad_mlp_check.py").read().split("CFG = {")[0]
ns = {"__name__": "x"}; exec(src, ns); run = ns["run"]
from sklearn.metrics import average_precision_score as ap
from sklearn.ensemble import HistGradientBoostingClassifier as H
CF = {"mine": dict(std=True, pw=True, hid=128, layers=2, ep=150, lr=3e-3),
      "GADBench-like": dict(std=False, pw=False, hid=64, layers=2, ep=100, lr=1e-2)}
t0 = time.perf_counter()
for name in ("yelp", "amazon"):
    d = np.load(f"data/gadbench/npz/{name}.npz")
    X = d["feature"].astype(np.float32); y = d["label"].astype(int)
    for m in range(3):
        tr, va, te = [np.where(d[k][:, m] > 0)[0] for k in ("train_masks", "val_masks", "test_masks")]
        print(f"{name} mask {m}: train {len(tr)} (pos {y[tr].mean():.3f}) val {len(va)} test {len(te)} (pos {y[te].mean():.3f})", flush=True)
        for cn, c in CF.items():
            r = [run(X, y, tr, va, te, s, **c) for s in range(2)]
            print(f"   MLP {cn:<14} AUPRC {100*np.mean(r):.1f}", flush=True)
        gb = H(learning_rate=0.05, max_leaf_nodes=31, max_iter=300, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
        print(f"   boosting own      AUPRC {100*ap(y[te], gb.decision_function(X[te])):.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
