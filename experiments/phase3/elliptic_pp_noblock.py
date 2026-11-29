"""Control: do the 20 block-number (time-identifying) features help or hurt the Elliptic++ actor models under the temporal split? (internal use only)

The novelty experiment showed that 20 of the 55 wallet features are block numbers / block gaps that identify the time step, so test rows (steps 35-49) lie outside the training range in those columns.
This reruns the own-feature comparison with and without them: boosting (3 seeds), ridge on random Fourier features (sigma 0.02 and 0.05, lambda on validation AP, 3 seeds), plain MLP (3 seeds).
Same split, protocols and metrics as elliptic_pp_actors.py / suffstat_controls.py / elliptic_pp_learned.py (test AP over all rows).
Usage: python elliptic_pp_noblock.py
"""
import os
import time

import numpy as np
import polars as pl
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from elliptic_pp_learned import train
from suffstat_pp import D as DDIR
from suffstat_pp import Fourier, ap, balanced_w, load, solve, stats

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def run(Z, y, step, label, t0):
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    out = {}
    res = []
    for seed in range(3):
        gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(Z[tr], y[tr])
        res.append(ap(y[te], gb.decision_function(Z[te])))
    out["boosting"] = res
    for sigma in (0.02, 0.05):
        r_, v_ = [], []
        for seed in range(3):
            fo = Fourier(Z.shape[1], 1024, sigma, seed)
            Ftr, Fva, Fte = fo(Z[tr]), fo(Z[va]), fo(Z[te])
            A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
            v, l = max((ap(y[va], Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
            r_.append(ap(y[te], Fte @ solve(A, b, l)))
            v_.append(v)
        out[f"ridge_fourier_s{sigma}"] = r_
    res = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        itr = np.where(tr)[0]
        sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
        net, _ = train("raw_mlp", Z[sub], y[sub], Z[va], y[va], seed)
        with torch.no_grad():
            res.append(ap(y[te], net(torch.from_numpy(Z[te])).numpy()))
    out["raw_mlp"] = res
    for k, v in out.items():
        print(f"  {label:<10} {k:<18} test AP {np.mean(v):.3f} (sd {np.std(v):.3f}) per seed {np.round(v,3).tolist()}", flush=True)
    print(f"  ({time.perf_counter()-t0:.0f}s)", flush=True)


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    cols = [c for c in pl.read_csv(os.path.join(DDIR, "wallets_features.csv"), n_rows=1).columns if c not in ("address", "Time step", "class")]
    block_idx = [i for i, c in enumerate(cols) if "block" in c.lower()]
    print(f"{len(cols)} features, {len(block_idx)} block-number columns removed in the 'no_block' run", flush=True)
    abs_idx = [i for i, c in enumerate(cols) if c in ("first_block_appeared_in", "last_block_appeared_in", "first_sent_block", "first_received_block")]
    runs = os.environ.get("RUNS", "all_55,no_abs_time,no_block").split(",")
    if "all_55" in runs:
        run(Z, y, step, "all_55", t0)
    if "no_abs_time" in runs:
        print(f"removing only the {len(abs_idx)} absolute-time columns {[cols[i] for i in abs_idx]} (lifetimes and gaps between transactions kept)", flush=True)
        run(np.delete(Z, abs_idx, axis=1), y, step, "no_abs_time", t0)
    if "no_block" in runs:
        run(np.delete(Z, block_idx, axis=1), y, step, "no_block", t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
