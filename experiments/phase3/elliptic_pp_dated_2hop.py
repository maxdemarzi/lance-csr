"""MLP and boosting on the same 2-hop dated-graph inputs as elliptic_pp_dated_ridge.py (Elliptic++ actors; DROP_ABS_TIME=1; 3 seeds; internal use only).

2-hop inputs: [own, mean-out, mean-in, out-out, in-in, out-in, in-out, log degrees] (359). Reference: 1-hop MLP 0.793, boosting 0.722; sum-only ridge 1-hop 0.70, 2-hop 0.739.
Usage: python elliptic_pp_dated_2hop.py
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np

from elliptic_pp_dated_graph import build_dated
from elliptic_pp_placebo import evaluate
from suffstat_pp import load


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    Aout, Ain, do, di = build_dated(Z, y, step, addr)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    deg = np.stack([np.log1p(do), np.log1p(di)], axis=1)
    O, I = Aout @ Z, Ain @ Z
    G2 = np.hstack([Z, O, I, Aout @ O, Ain @ I, Aout @ I, Ain @ O, deg]).astype(np.float32)
    evaluate(G2, y, tr, va, te, "dated 2-hop", t0)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
