"""Controls for the ridge-on-Fourier result on Elliptic++ actors: is the Fourier layer doing anything beyond a linear / low-order model? (internal use only)

Same data, split, class-balanced weighted ridge (sufficient statistics) and validation-chosen lambda as suffstat_pp.py. Feature maps compared (test AP, 3 seeds where random):
  linear      [Z, 1]                                   55 + 1 dims
  quadratic   [Z, Z^2, all pairwise Z_i Z_j, 1]        1,596 dims
  fourier     random Fourier features, D complex dims, sigma in {0.01, 0.02, 0.05, 0.1}, lambda grid down to 1e-8
Reference: boosting 0.466, plain MLP 0.494, frozen-Fourier MLP 0.436, logistic-on-Fourier 0.329, ridge on Fourier sigma 0.05 (D=1024, lambda_rel 1e-3, grid edge) 0.450.
Usage: python suffstat_controls.py [D]
"""
import sys
import time

import numpy as np

from suffstat_pp import Fourier, SEEDS, ap, balanced_w, load, solve, stats

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
LAMS = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def best_lam(Ftr, ytr, Fva, yva):
    A, b = stats(Ftr, ytr, balanced_w(ytr))
    sc = [(ap(yva, Fva @ solve(A, b, l)), l) for l in LAMS]
    return max(sc), A, b


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    one = lambda n: np.ones((n, 1), np.float32)
    lin = lambda M: np.hstack([M, one(len(M))])
    iu = np.triu_indices(Z.shape[1], 1)
    quad = lambda M: np.hstack([M, M**2, (M[:, :, None] * M[:, None, :])[:, iu[0], iu[1]], one(len(M))]).astype(np.float32)
    for name, fm in (("linear", lin), ("quadratic", quad)):
        Ftr, Fva, Fte = fm(Z[tr]), fm(Z[va]), fm(Z[te])
        (a, l), A, b = best_lam(Ftr, y[tr], Fva, y[va])
        print(f"  {name:<10} dims {Ftr.shape[1]:>5}: val AP {a:.3f}, lambda_rel {l:g}, test AP {ap(y[te], Fte @ solve(A, b, l)):.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    for sigma in (0.01, 0.02, 0.05, 0.1):
        res = []
        for seed in SEEDS:
            fo = Fourier(Z.shape[1], DIM, sigma, seed)
            Ftr, Fva, Fte = fo(Z[tr]), fo(Z[va]), fo(Z[te])
            (a, l), A, b = best_lam(Ftr, y[tr], Fva, y[va])
            res.append((ap(y[te], Fte @ solve(A, b, l)), l))
        r = np.array([x[0] for x in res])
        print(f"  fourier D={DIM} sigma {sigma}: test AP {r.mean():.3f} (sd {r.std():.3f}) per seed {np.round(r,3).tolist()}, lambda_rel {[x[1] for x in res]}  ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
