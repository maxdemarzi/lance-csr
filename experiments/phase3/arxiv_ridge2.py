"""ogbn-arxiv: improve the sum-only (ridge) model. All pieces keep the ridge as sufficient statistics (A = F'F, B = F'Y); propagation and C&S are parameter-free post-steps.
Variants (test accuracy, official split):
  A  SIGN-style: own + 1/2/3-hop means concatenated, Fourier D=4096 / 8192 ridge
  B  A + Correct-and-Smooth (Huang et al. 2021): propagate train residuals, then smooth predictions with train labels clamped
Usage: python arxiv_ridge2.py  (venv python)"""
import os, time
import numpy as np, torch
from scipy import sparse
import ogbn_arxiv as oa

torch.set_num_threads(int(os.environ.get("THREADS", 8)))
t0 = time.perf_counter()
X, y, sp_, A = oa.load()
tr, va, te = sp_["train"], sp_["valid"], sp_["test"]
n = len(y)
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xs = ((X - mu) / sd).astype(np.float32)
P = oa.rownorm(A)
d = np.asarray(A.sum(1)).ravel() + 1
Sg = (sparse.diags(d ** -0.5) @ (A + sparse.eye(n)) @ sparse.diags(d ** -0.5)).tocsr().astype(np.float32)  # symmetric-normalised with self loops
hops = [Xs]
for _ in range(3):
    hops.append((P @ hops[-1]).astype(np.float32))
Y1 = np.eye(40, dtype=np.float32)[y]

def fit_ridge(F, lams, D):
    Ftr = F[tr]
    A_ = Ftr.T @ Ftr; B_ = Ftr.T @ Y1[tr]
    best = None
    for lam in lams:
        w = np.linalg.solve(A_ + lam * np.trace(A_) / D * np.eye(D, dtype=np.float32), B_)
        S = F @ w
        v = (S[va].argmax(1) == y[va]).mean()
        if best is None or v > best[0]:
            best = (v, lam, S)
    return best

def fourier(G, D, sigma, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, sigma / np.sqrt(G.shape[1] / 128), (G.shape[1], D)).astype(np.float32)
    b = rng.uniform(0, 2 * np.pi, D).astype(np.float32)
    return (np.sqrt(2.0 / D) * np.cos(G @ W + b)).astype(np.float32)

def cs(S, alpha1=0.8, alpha2=0.8, it=50, scale=1.0):
    """Correct and Smooth on score matrix S (n x 40). Base predictions are scores; train labels are one-hot."""
    Z = S.copy()
    E = np.zeros_like(Z); E[tr] = Y1[tr] - Z[tr]
    E0 = E.copy()
    for _ in range(it):
        E = alpha1 * (Sg @ E) + (1 - alpha1) * E0
    Zc = Z + scale * E
    G0 = Zc.copy(); G0[tr] = Y1[tr]
    G = G0.copy()
    for _ in range(it):
        G = alpha2 * (Sg @ G) + (1 - alpha2) * G0
    return G

acc = lambda S, idx: (S[idx].argmax(1) == y[idx]).mean()
variants = {"own+1+2hop": np.hstack(hops[:3]), "own+1+2+3hop": np.hstack(hops)}
for vn, G in variants.items():
    for D in (4096, 8192):
        best = None
        for sigma in (0.03, 0.06, 0.12):
            F = fourier(G, D, sigma)
            r = fit_ridge(F, (1e-3, 1e-2, 1e-1), D)
            if best is None or r[0] > best[0]:
                best = r + (sigma,)
        v, lam, S, sigma = best
        print(f"  ridge {vn:<14} D={D} sigma {sigma} lam {lam}: val {v:.4f} test {acc(S, te):.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        # C&S: choose alpha / scale by validation
        bc = None
        for a1 in (0.6, 0.8, 0.9):
            for a2 in (0.6, 0.8, 0.9):
                for sc in (1.0, 2.0):
                    Gc = cs(S, a1, a2, 40, sc)
                    vv = acc(Gc, va)
                    if bc is None or vv > bc[0]:
                        bc = (vv, a1, a2, sc, acc(Gc, te))
        print(f"    + C&S (a1 {bc[1]}, a2 {bc[2]}, scale {bc[3]}): val {bc[0]:.4f} test {bc[4]:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
