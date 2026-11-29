"""Exactness of federation and unlearning (float64, prediction level) and a differential-privacy study for the ridge-on-Fourier sufficient statistics (Elliptic++ actors; internal use only).

suffstat_pp.py stage 2 compared weights in float32-accumulated statistics with a tiny lambda, which is ill-conditioned (weights differed by 34 while the model was fine, and the DP run used a
lambda tuned for noise-free statistics). Here:
  exactness: A and b in float64 from float64 features; federated (sum of 5 address-hash banks) and unlearned (A - A_removed) models vs the pooled / retrained model, compared by the
             maximum absolute score difference on the test rows and by test AP, at lambda_rel in {1e-3, 1e-5}
  DP:        Gaussian mechanism on (A, b) for record-level add/remove DP: sensitivity sqrt(2) * w_max (||phi|| <= 1, |y| = 1, so ||w phi phi^T||_F <= w_max and ||w phi y||_2 <= w_max);
             noise N(0, s^2) per entry, symmetric for A; ONE release. lambda re-selected on the validation split from a grid in absolute units (the usual caveat: validation labels are
             treated as public). D in {256, 1024}; eps in {1, 3, 10, 30, 100}; delta 1e-5; 3 noise draws.
Usage: python suffstat_exact_dp.py
"""
import time

import numpy as np

from suffstat_pp import Fourier, ap, balanced_w, load, solve

SIGMA = 0.02


def stats64(F, y, w):
    A = np.zeros((F.shape[1], F.shape[1]))
    b = np.zeros(F.shape[1])
    t = 2.0 * y - 1.0
    for i in range(0, len(F), 20000):
        f = F[i : i + 20000].astype(np.float64)
        fw = f * w[i : i + 20000, None]
        A += fw.T @ f
        b += fw.T @ t[i : i + 20000]
    return A, b


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    fo = Fourier(Z.shape[1], 1024, SIGMA, 0)
    Ftr, Fva, Fte = fo(Z[tr]), fo(Z[va]), fo(Z[te])
    w = balanced_w(y[tr]).astype(np.float64)
    ytr = y[tr]
    A, b = stats64(Ftr, ytr, w)
    K = 5
    bank = np.array([int(a.__hash__() % K) if False else (sum(map(ord, a)) % K) for a in addr[tr]])
    parts = [stats64(Ftr[bank == k], ytr[bank == k], w[bank == k]) for k in range(K)]
    Af, bf = sum(p[0] for p in parts), sum(p[1] for p in parts)
    rng = np.random.default_rng(1)
    rm = rng.random(len(ytr)) < 0.05
    Ar, br = stats64(Ftr[rm], ytr[rm], w[rm])
    Ak, bk = stats64(Ftr[~rm], ytr[~rm], w[~rm])
    print(f"bank sizes {[int((bank == k).sum()) for k in range(K)]}; exactness checks (float64) ({time.perf_counter()-t0:.0f}s)", flush=True)
    for lam in (1e-3, 1e-5):
        wp, wf = solve(A, b, lam), solve(Af, bf, lam)
        wu, wk = solve(A - Ar, b - br, lam), solve(Ak, bk, lam)
        sp, sf, su, sk = Fte @ wp, Fte @ wf, Fte @ wu, Fte @ wk
        print(f"  lambda_rel {lam:g}: federated vs pooled: max|dA| {np.abs(Af-A).max():.1e}, max score diff {np.abs(sf-sp).max():.1e} (score sd {sp.std():.2f}), AP {ap(y[te], sf):.4f} vs {ap(y[te], sp):.4f} | "
              f"unlearned vs retrained: max|dA| {np.abs((A-Ar)-Ak).max():.1e}, max score diff {np.abs(su-sk).max():.1e}, AP {ap(y[te], su):.4f} vs {ap(y[te], sk):.4f}", flush=True)
    # bank-only for the same banks
    bo = [ap(y[te], Fte @ solve(*parts[k], 1e-3)) for k in range(K)]
    print(f"  bank-only models (1/{K} of the addresses each, lambda_rel 1e-3): test AP " + ", ".join(f"{x:.3f}" for x in bo) + f"; federated {ap(y[te], Fte @ solve(Af, bf, 1e-3)):.3f}", flush=True)

    print("\nDP study (one release of A and b; record-level add/remove, delta 1e-5)", flush=True)
    wmax = float(w.max())
    sens = wmax * np.sqrt(2.0)
    for D in (256, 1024):
        fo = Fourier(Z.shape[1], D, SIGMA, 0)
        Ftr_, Fva_, Fte_ = fo(Z[tr]), fo(Z[va]), fo(Z[te])
        A_, b_ = stats64(Ftr_, ytr, w)
        base = max(ap(y[va], Fva_ @ solve(A_, b_, l)) for l in (1e-5, 1e-3, 1e-1)), 0
        lams = [1e-3, 1e-1, 1e1, 1e2, 1e3, 1e4, 1e5]  # absolute ridge values added to A
        clean = max((ap(y[va], Fva_ @ np.linalg.solve(A_ + l * np.eye(len(A_)), b_)), l) for l in lams)
        clean_te = ap(y[te], Fte_ @ np.linalg.solve(A_ + clean[1] * np.eye(len(A_)), b_))
        print(f"  D={D}: noise-free ridge (absolute lambda {clean[1]:g}): val AP {clean[0]:.3f}, test AP {clean_te:.3f}", flush=True)
        for eps in (1.0, 3.0, 10.0, 30.0, 100.0):
            s = sens * np.sqrt(2 * np.log(1.25 / 1e-5)) / eps
            tes = []
            for r in range(3):
                g = np.random.default_rng(100 + r)
                N = g.standard_normal(A_.shape) * s
                N = (N + N.T) / np.sqrt(2)
                An, bn = A_ + N, b_ + g.standard_normal(len(b_)) * s
                bl = max((ap(y[va], Fva_ @ np.linalg.solve(An + l * np.eye(len(An)), bn)), l) for l in lams)
                tes.append(ap(y[te], Fte_ @ np.linalg.solve(An + bl[1] * np.eye(len(An)), bn)))
            print(f"    eps {eps:>5}: noise sd per entry {s:7.2f}, test AP {np.mean(tes):.3f} (sd {np.std(tes):.3f})", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
