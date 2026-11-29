"""Is 'smooth models beat tuned boosting under temporal shift' (Elliptic++ actors, own features, absolute-time columns dropped) robust to the choice of split? (internal use only)

Four temporal cut points (train steps <= a, validation a+1..a+5, test >= a+6): a in {19, 24, 29, 34}. For each: ridge on random Fourier features (sufficient statistics; D=1024, sigma 0.02, lambda from a grid on
validation AP; 3 seeds), plain MLP (3 seeds, epoch by validation AP), boosting with the configuration chosen by validation AP among 3 configurations of elliptic_pp_boost_tune.py (lr 0.05/7 leaves/min leaf 200/L2 10/300 rounds,
lr 0.02/15/1000/30/500 and the fixed lr 0.1/63 leaves/300) with 3 seeds. Test AP over all rows at each cut. a=29 reproduces the earlier numbers (ridge 0.606, MLP 0.602, tuned boosting 0.479).
Usage: python elliptic_pp_splits.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from elliptic_pp_learned import train
from suffstat_pp import Fourier, ap, balanced_w, load, solve, stats

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
CONFIGS = [(0.05, 7, 200, 10.0, 300), (0.02, 15, 1000, 30.0, 500), (0.1, 63, 20, 0.0, 300)]


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    for a in (19, 24, 29, 34):
        tr, va, te = step <= a, (step > a) & (step <= a + 5), step > a + 5
        if y[te].sum() == 0 or y[va].sum() == 0:
            continue
        r_ridge, r_mlp, r_gbm = [], [], []
        for seed in range(3):
            fo = Fourier(Z.shape[1], 1024, 0.02, seed)
            Ftr, Fva, Fte = fo(Z[tr]), fo(Z[va]), fo(Z[te])
            A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
            v, l = max((ap(y[va], Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
            r_ridge.append(ap(y[te], Fte @ solve(A, b, l)))
            rng = np.random.default_rng(seed)
            itr = np.where(tr)[0]
            neg = itr[y[itr] == 0]
            sub = np.concatenate([itr[y[itr] == 1], rng.choice(neg, size=min(60000, len(neg)), replace=False)])
            net, _ = train("raw_mlp", Z[sub], y[sub], Z[va], y[va], seed)
            with torch.no_grad():
                r_mlp.append(ap(y[te], net(torch.from_numpy(Z[te])).numpy()))
        fits = []
        for lr, leaves, msl, l2, it in CONFIGS:
            gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(Z[tr], y[tr])
            fits.append(((lr, leaves, msl, l2, it), ap(y[va], gb.decision_function(Z[va]))))
        cfg = max(fits, key=lambda f: f[1])[0]
        for seed in range(3):
            lr, leaves, msl, l2, it = cfg
            gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=seed).fit(Z[tr], y[tr])
            r_gbm.append(ap(y[te], gb.decision_function(Z[te])))
        print(f"  train <= {a}, val {a+1}-{a+5}, test >= {a+6} ({te.sum():,} rows, {y[te].mean():.3f} illicit): ridge {np.mean(r_ridge):.3f} (sd {np.std(r_ridge):.3f}) | MLP {np.mean(r_mlp):.3f} (sd {np.std(r_mlp):.3f}) | "
              f"tuned boosting {np.mean(r_gbm):.3f} (sd {np.std(r_gbm):.3f}, config {cfg})  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
