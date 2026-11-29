"""Can a sum-only ridge close the gap to the MLP on the dated actor graph with richer context? (Elliptic++; internal use only)

Dated same-step graph from elliptic_pp_dated_graph.py (DROP_ABS_TIME=1). Inputs: 1-hop [own, mean-out, mean-in, log degrees] (155) and 2-hop [own, out, in, out-out, in-in, out-in, in-out, log degrees] (2 x 51 more... 357 inputs).
Ridge on random Fourier features (D=1024, bandwidth in {0.003, 0.005, 0.01, 0.02}; lambda chosen on validation AP; 3 seeds). Reference on the 1-hop inputs: MLP 0.793, tuned boosting 0.722; undated 1-hop ridge 0.694.
Usage: python elliptic_pp_dated_ridge.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np

from elliptic_pp_dated_graph import build_dated
from suffstat_pp import Fourier, ap, balanced_w, load, solve, stats

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def run(G, y, tr, va, te, label, t0):
    for sigma in (0.003, 0.005, 0.01, 0.02):
        vals, tests = [], []
        for seed in range(3):
            fo = Fourier(G.shape[1], 1024, sigma, seed)
            Ftr, Fva, Fte = fo(G[tr]), fo(G[va]), fo(G[te])
            A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
            v, l = max((ap(y[va], Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
            vals.append(v)
            tests.append(ap(y[te], Fte @ solve(A, b, l)))
        print(f"  {label} ({G.shape[1]} inputs) sigma {sigma}: val AP {np.mean(vals):.3f}, test AP {np.mean(tests):.3f} (sd {np.std(tests):.3f}) ({time.perf_counter()-t0:.0f}s)", flush=True)


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    Aout, Ain, do, di = build_dated(Z, y, step, addr)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    deg = np.stack([np.log1p(do), np.log1p(di)], axis=1)
    G1 = np.hstack([Z, Aout @ Z, Ain @ Z, deg]).astype(np.float32)
    run(G1, y, tr, va, te, "1-hop", t0)
    O, I = Aout @ Z, Ain @ Z
    G2 = np.hstack([Z, O, I, Aout @ O, Ain @ I, Aout @ I, Ain @ O, deg]).astype(np.float32)
    run(G2, y, tr, va, te, "2-hop", t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
