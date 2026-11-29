"""Broader boosting search on Elliptic++ actors with two model-selection rules (own features, absolute-time columns dropped; internal use only).

24 random HistGradientBoosting configurations (learning rate 0.01-0.2 log-uniform; leaves 3/5/7/15/31; min samples per leaf 20-2000; L2 0-100; 100-500 rounds; max_features 0.3/0.5/1.0), class-balanced.
Rule A (the earlier rule): fit on steps <= 29, select by AP on steps 30-34, report the test AP (steps >= 35) of that fit.
Rule B (validate further from the training window, closer to the test distance): fit on steps <= 24, select by AP on steps 25-29, then REFIT the chosen configuration on steps <= 29 and report the test AP.
Also reports the oracle (best test AP over the 24 refits, unknowable in practice). Reference: the 8-configuration grid gave 0.479 by validation and 0.491 oracle; ridge 0.606, MLP 0.602.
Usage: python elliptic_pp_boost_search.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from suffstat_pp import ap, load


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    rng = np.random.default_rng(0)
    cfgs = []
    for _ in range(24):
        cfgs.append(dict(learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))), max_leaf_nodes=int(rng.choice([3, 5, 7, 15, 31])), min_samples_leaf=int(rng.choice([20, 100, 200, 500, 1000, 2000])),
                         l2_regularization=float(rng.choice([0.0, 1.0, 10.0, 30.0, 100.0])), max_iter=int(rng.choice([100, 200, 300, 500])), max_features=float(rng.choice([0.3, 0.5, 1.0]))))
    tr29, va29, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    tr24, va24 = step <= 24, (step >= 25) & (step <= 29)
    rows = []
    for i, c in enumerate(cfgs):
        kw = dict(c, early_stopping=False, class_weight="balanced", random_state=0)
        g29 = HistGradientBoostingClassifier(**kw).fit(Z[tr29], y[tr29])
        vA, tA = ap(y[va29], g29.decision_function(Z[va29])), ap(y[te], g29.decision_function(Z[te]))
        g24 = HistGradientBoostingClassifier(**kw).fit(Z[tr24], y[tr24])
        vB = ap(y[va24], g24.decision_function(Z[va24]))
        rows.append((vA, vB, tA, c))
        print(f"  cfg {i:2d} lr {c['learning_rate']:.3f} leaves {c['max_leaf_nodes']:>2} min_leaf {c['min_samples_leaf']:>4} l2 {c['l2_regularization']:>5} iters {c['max_iter']} feat {c['max_features']}: valA {vA:.3f} valB {vB:.3f} test {tA:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    a = max(rows, key=lambda r: r[0])
    b = max(rows, key=lambda r: r[1])
    print(f"rule A (validation 30-34): test AP {a[2]:.3f}; rule B (validation 25-29 with a train <= 24 fit, then refit): test AP {b[2]:.3f}; oracle over the 24 configurations {max(r[2] for r in rows):.3f}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
