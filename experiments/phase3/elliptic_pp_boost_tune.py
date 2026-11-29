"""Fair boosting on Elliptic++ actors: does tuning rescue boosting when the absolute-time columns are removed? (internal use only)

Same data, split and own-feature setting as elliptic_pp_noblock.py. Boosting (HistGradientBoosting, class-balanced) over a grid of 8 configurations (learning rate, leaves, min samples per leaf, L2, rounds), on two feature sets:
all_55 and no_abs_time (the 4 absolute-time columns removed, DROP_ABS_TIME=1). Reports validation AP (steps 30-34), test AP (steps 35-49) per config, the config chosen by validation AP, and the best test AP over the grid
(an oracle ceiling that would not be known in practice). One seed per config (boosting seed 0). Usage: python elliptic_pp_boost_tune.py
"""
import os
import time

from sklearn.ensemble import HistGradientBoostingClassifier

from suffstat_pp import ap, load

GRID = [(0.1, 63, 20, 0.0, 300), (0.05, 15, 100, 1.0, 300), (0.05, 7, 200, 10.0, 300), (0.03, 31, 200, 10.0, 500), (0.1, 4, 500, 10.0, 200), (0.02, 15, 1000, 30.0, 500), (0.1, 3, 1000, 100.0, 150), (0.05, 31, 50, 3.0, 150)]


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    print(f"{Z.shape[1]} features (DROP_ABS_TIME={os.environ.get('DROP_ABS_TIME', '0')})", flush=True)
    rows = []
    for lr, leaves, msl, l2, it in GRID:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Z[tr], y[tr])
        v, t = ap(y[va], gb.decision_function(Z[va])), ap(y[te], gb.decision_function(Z[te]))
        rows.append(((lr, leaves, msl, l2, it), v, t))
        print(f"  lr {lr} leaves {leaves} min_leaf {msl} l2 {l2} iters {it}: val AP {v:.3f}, test AP {t:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    sel = max(rows, key=lambda r: r[1])
    print(f"chosen by validation AP: {sel[0]} -> test AP {sel[2]:.3f}; best test AP over the grid (oracle): {max(r[2] for r in rows):.3f}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
