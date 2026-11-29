"""Prepare the tabular-foundation-model test: LightGBM gain importance on base + cluster features (525 columns) -> top-100 column indices, and the HistGB reference scores (test rows) for base and base+coclu. Usage: python tabicl_prep.py"""
import os
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
C = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
g = np.load(os.path.join(C, "groups.npz"), allow_pickle=True); g3 = np.load(os.path.join(C, "groups3.npz"))
y, step = g["y"], g["step"]
tr, te = step <= 29, step >= 35
G = np.hstack([g[k] for k in ("own", "nb", "tx")] + [g3["coclu"]]).astype(np.float32)
m = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, importance_type="gain", scale_pos_weight=(1 - y[tr].mean()) / y[tr].mean(), verbose=-1, n_jobs=2).fit(G[tr], y[tr])
top = np.argsort(-m.feature_importances_)[:100]
np.save(os.path.join(C, "tabicl_top100.npy"), top)
print("top-100 columns saved; clusters features among them:", int(np.sum(top >= G.shape[1] - 4)), flush=True)
kw = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0)
for name, cols in (("base", slice(0, G.shape[1] - 4)), ("coclu", slice(0, G.shape[1])), ("top100", top)):
    gb = HistGradientBoostingClassifier(**kw).fit(G[tr][:, cols], y[tr])
    np.save(os.path.join(C, f"ref_scores_{name}.npy"), gb.decision_function(G[te][:, cols]))
    print("saved", name, flush=True)
print("total")
