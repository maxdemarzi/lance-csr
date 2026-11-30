"""Planetoid follow-up (closes the gaps listed for planetoid_hd.py): (a) fixed random-Fourier ridge, (b) my own GCN and SGC runs under the same data (so the published numbers are not the only reference),
(c) 10 random splits (20 labels per class, 500 validation, 1,000 test nodes drawn at random) next to the standard split, for a spread.
Ridge variants as in planetoid_hd.py (propagation by symmetric-normalised adjacency with self loops, K=2). Fourier: z = cos(Wx + b), W ~ N(0, s^2 I), s chosen among 3 values by validation; D=4,096.
"""
import os, time
import numpy as np
import scipy.sparse as sp
import torch, torch.nn as nn
import planetoid_hd as ph

torch.set_num_threads(4)


def ridge(F, y, tr, va, te, k):
    return ph.ridge_pick(F, y, tr, va, te, k)


def fourier(P, y, tr, va, te, k, seed):
    best = None
    for s in (0.5, 1.0, 2.0):
        rng = np.random.default_rng(seed)
        Dm = 4096
        sc = s / np.sqrt(np.mean(np.sum(P * P, 1)))
        W = rng.normal(0, 1, (P.shape[1], Dm)) * sc
        b = rng.uniform(0, 2 * np.pi, Dm)
        F = np.sqrt(2.0 / Dm) * np.cos(P @ W + b)
        Y = np.eye(k)[y[tr]]
        G = F[tr].T @ F[tr]
        for lam in (1e-3, 1e-2, 1e-1, 1):
            w = np.linalg.solve(G + lam * np.trace(G) / Dm * np.eye(Dm), F[tr].T @ Y)
            v = ((F[va] @ w).argmax(1) == y[va]).mean()
            if best is None or v > best[0]:
                best = (v, ((F[te] @ w).argmax(1) == y[te]).mean())
    return best[1]


def gcn(Xt, St, y, tr, va, te, k, seed, hid=64, ep=200):
    torch.manual_seed(seed)
    W1 = nn.Linear(Xt.shape[1], hid); W2 = nn.Linear(hid, k)
    opt = torch.optim.Adam(list(W1.parameters()) + list(W2.parameters()), lr=0.01, weight_decay=5e-4)
    yt = torch.from_numpy(y)
    best = (0, 0)
    for e in range(ep):
        W1.train(); opt.zero_grad()
        h = torch.dropout(torch.relu(torch.sparse.mm(St, W1(torch.dropout(Xt, 0.5, True)))), 0.5, True)
        out = torch.sparse.mm(St, W2(h))
        nn.functional.cross_entropy(out[tr], yt[tr]).backward(); opt.step()
        with torch.no_grad():
            o = torch.sparse.mm(St, W2(torch.relu(torch.sparse.mm(St, W1(Xt))))).argmax(1).numpy()
        v = (o[va] == y[va]).mean()
        if v > best[0]:
            best = (v, (o[te] == y[te]).mean())
    return best[1]


def sgc(Pd, y, tr, va, te, k, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(Pd.astype(np.float32)); yt = torch.from_numpy(y)
    lin = nn.Linear(X.shape[1], k)
    opt = torch.optim.Adam(lin.parameters(), lr=0.2, weight_decay=5e-6)
    best = (0, 0)
    for e in range(100):
        opt.zero_grad(); nn.functional.cross_entropy(lin(X[tr]), yt[tr]).backward(); opt.step()
        with torch.no_grad():
            o = lin(X).argmax(1).numpy()
        v = (o[va] == y[va]).mean()
        if v > best[0]:
            best = (v, (o[te] == y[te]).mean())
    return best[1]


def main():
    t0 = time.perf_counter()
    for name in ("cora", "citeseer", "pubmed"):
        X, y, A, tr0, va0, te0 = ph.load(name)
        n, k = X.shape[0], y.max() + 1
        rs = np.asarray(X.sum(1)).ravel(); rs[rs == 0] = 1
        Xn = sp.diags(1.0 / rs) @ X
        At = A + sp.eye(n); d = np.asarray(At.sum(1)).ravel(); S = (sp.diags(d ** -0.5) @ At @ sp.diags(d ** -0.5)).tocsr()
        P2 = np.asarray((S @ (S @ Xn)).todense())
        Xt = torch.from_numpy(np.asarray(Xn.todense()).astype(np.float32))
        Sc = S.tocoo(); St = torch.sparse_coo_tensor(np.vstack([Sc.row, Sc.col]), Sc.data.astype(np.float32), S.shape).coalesce()
        splits = [("standard", tr0, va0, te0)]
        for r in range(10):
            rng = np.random.default_rng(100 + r)
            tr = np.concatenate([rng.choice(np.where(y == c)[0], 20, replace=False) for c in range(k)])
            rest = np.setdiff1d(np.arange(n), tr); rng.shuffle(rest)
            splits.append((f"random{r}", tr, rest[:500], rest[500:1500]))
        res = {}
        for sn, tr, va, te in splits:
            row = {"ridge 2-hop": ridge(P2, y, tr, va, te, k), "fourier 2-hop": fourier(P2, y, tr, va, te, k, 0), "SGC (own, K=2)": sgc(P2, y, tr, va, te, k, 0), "GCN (own)": gcn(Xt, St, y, tr, va, te, k, 0)}
            for kk, v in row.items():
                res.setdefault((kk, "standard" if sn == "standard" else "random"), []).append(v)
        print(f"{name} ({time.perf_counter()-t0:.0f}s)", flush=True)
        for kk in ("ridge 2-hop", "fourier 2-hop", "SGC (own, K=2)", "GCN (own)"):
            sv = res[(kk, "standard")][0]; rv = res[(kk, "random")]
            print(f"  {kk:<16} standard split {100*sv:.1f} | 10 random splits {100*np.mean(rv):.1f} ± {100*np.std(rv):.1f}", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
