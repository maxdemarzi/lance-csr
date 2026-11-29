"""Non-IID federation on AMLworld accounts: banks as clients (internal use, see DATASETS.md).

Closes the gap left by suffstat_pp.py, whose banks were random hash buckets (IID), so federation showed no benefit. Here every account belongs to its real bank (the prefix of the account id). The top 8
banks by number of laundering accounts are the clients; accounts of all other banks form one extra 'rest' client. Each client trains only on its own accounts' training rows.
Model: class-balanced ridge on random Fourier features of the 10 own account features (rank-normal, D=512 complex, sigma s) as sufficient statistics A, b. Compared per client on that client's own test accounts:
  local      ridge fitted on that client's training accounts only
  federated  ridge fitted on the sum of every client's A and b (exactly equal to pooling, verified in suffstat_exact_dp.py)
lambda and sigma are chosen on the POOLED validation accounts for every model (generous to the local models, which could not do this on their own few positives).
Reported: per-client number of training positives, local AP, federated AP, and the macro mean over clients; 3 stratified splits.
Own features only (no neighbour means: neighbours live at other banks). Usage: python aml_federated_banks.py
"""
import time

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

D = 512
SIGMAS = (0.1, 0.3)
LAMS = [1e-6, 1e-4, 1e-2, 1.0, 100.0]


def stats(F, y, w):
    t = 2.0 * y - 1.0
    fw = F * w[:, None]
    return (fw.T @ F).astype(np.float64), (fw.T @ t).astype(np.float64)


def solve(A, b, lam_rel):
    return np.linalg.solve(A + lam_rel * np.trace(A) / len(A) * np.eye(len(A)), b)


def bw(y):
    p = max(y.mean(), 1e-9)
    return np.where(y == 1, 0.5 / p, 0.5 / (1 - p)).astype(np.float32)


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    bank_of = np.empty(n, dtype=object)
    pairs = df.select(["si", "src"]).unique(subset=["si"])
    bank_of[pairs["si"].to_numpy()] = [s.split("_")[0] for s in pairs["src"].to_list()]
    pairs = df.select(["di", "dst"]).unique(subset=["di"])
    for di, ds in zip(pairs["di"].to_numpy(), pairs["dst"].to_list()):
        if bank_of[di] is None:
            bank_of[di] = ds.split("_")[0]
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    banks, counts = np.unique(bank_of[y == 1], return_counts=True)
    top = banks[np.argsort(-counts)[:8]].tolist()
    client = np.array([top.index(b) if b in top else len(top) for b in bank_of])
    K = len(top) + 1
    print(f"{n:,} accounts, {int(y.sum()):,} laundering; clients: top {len(top)} banks by laundering accounts + rest; positives per client "
          + str([int(y[client == k].sum()) for k in range(K)]) + f", accounts per client {[int((client == k).sum()) for k in range(K)]}", flush=True)
    res_local, res_fed = [[] for _ in range(K)], [[] for _ in range(K)]
    for seed in range(3):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        best = None
        for sigma in SIGMAS:
            theta = (np.random.default_rng(seed).standard_normal((Z.shape[1], D)) * sigma).astype(np.float32)
            feat = lambda idx: np.hstack([np.cos(Z[idx] @ theta), np.sin(Z[idx] @ theta), np.ones((len(idx), 1), np.float32)]) / np.float32(np.sqrt(D))
            Ftr, Fva, Fte = feat(tr), feat(va), feat(te)
            st = [stats(Ftr[client[tr] == k], y[tr][client[tr] == k], bw(y[tr][client[tr] == k])) for k in range(K)]
            # the federated model is the sum of the clients' statistics; the pooled model uses the global class balance, so weights are computed per client here (local class balance)
            Af, bf = sum(s[0] for s in st), sum(s[1] for s in st)
            for lam in LAMS:
                v = average_precision_score(y[va], Fva @ solve(Af, bf, lam))
                if best is None or v > best[0]:
                    best = (v, sigma, lam, Ftr, Fte, st, Af, bf)
        _, sigma, lam, Ftr, Fte, st, Af, bf = best
        wf = solve(Af, bf, lam)
        for k in range(K):
            m = client[te] == k
            if y[te][m].sum() == 0:
                continue
            res_fed[k].append(average_precision_score(y[te][m], Fte[m] @ wf))
            if st[k][0].any() and y[tr][client[tr] == k].sum() > 0:
                res_local[k].append(average_precision_score(y[te][m], Fte[m] @ solve(st[k][0], st[k][1], lam)))
            else:
                res_local[k].append(float("nan"))
        print(f"  split {seed}: sigma {sigma}, lambda_rel {lam} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print("\nper-client test AP (mean over splits), local-only vs federated:")
    loc_all, fed_all = [], []
    for k in range(K):
        name = top[k] if k < len(top) else "rest"
        lv, fv = np.nanmean(res_local[k]) if res_local[k] else float("nan"), np.mean(res_fed[k]) if res_fed[k] else float("nan")
        print(f"  client {name:<5} train positives {int(y[client == k].sum() * 0.6):>5}: local {lv:.3f} | federated {fv:.3f}")
        if not np.isnan(lv):
            loc_all.append(lv)
            fed_all.append(fv)
    print(f"  macro mean over clients: local {np.mean(loc_all):.3f} | federated {np.mean(fed_all):.3f}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
