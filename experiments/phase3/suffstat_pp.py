"""Sum-only ("sufficient statistic") learning on Elliptic++ actors: ridge on random Fourier features (internal use only, see DATASETS.md).

The model is weighted ridge regression on phi(x) = [cos(sigma W x), sin(sigma W x)] / sqrt(D) (+ a constant column), target +1 (illicit) / -1 (licit), class-balanced weights.
Everything the model needs is A = sum w phi phi^T and b = sum w phi y, so it is exactly: federated (add the banks' A and b), unlearnable (subtract a record's term), streaming
(add new terms, optionally decay old ones: recursive least squares with forgetting) and differentially-privatisable (noise on A and b).
Stage 1 (accuracy): test AP vs boosting (0.466), MLP on frozen Fourier (0.436), plain MLP (0.494), logistic head (0.329) from elliptic_pp_actors.py / elliptic_pp_learned.py.
Stage 2 (properties): federation exactness and bank-only comparison; exact unlearning vs retraining; DP noise vs AP; test-then-train drift protocol with delayed labels.
Usage: python suffstat_pp.py [D]   (env STAGE=1,2; SEEDS=0,1,2)
"""
import os
import sys
import time

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
STAGES = os.environ.get("STAGE", "1,2").split(",")
D = os.path.join(os.path.dirname(__file__), "data", "elliptic_pp", "Elliptic++ Dataset")


def load():
    f = pl.read_csv(os.path.join(D, "wallets_features.csv"), infer_schema_length=20000)
    c = pl.read_csv(os.path.join(D, "wallets_classes.csv"))
    f = f.join(c, on="address", how="inner").filter(pl.col("class").is_in([1, 2]))
    step = f["Time step"].to_numpy()
    y = (f["class"].to_numpy() == 1).astype(int)
    addr = f["address"].to_numpy()
    cols = [x for x in f.columns if x not in ("address", "Time step", "class")]
    X = np.nan_to_num(f.select(cols).fill_null(0).to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    if os.environ.get("DROP_ABS_TIME") == "1":  # drop the four absolute-time columns (first/last block appeared in, first sent/received block)
        drop = [i for i, c in enumerate(cols) if c in ("first_block_appeared_in", "last_block_appeared_in", "first_sent_block", "first_received_block")]
        Z = np.delete(Z, drop, axis=1)
    return Z, y, step, addr


class Fourier:
    def __init__(self, d_in, dim, sigma, seed):
        self.W = (np.random.default_rng(seed).standard_normal((d_in, dim)) * sigma).astype(np.float32)
        self.dim = dim

    def __call__(self, Z):
        ph = Z @ self.W
        return np.hstack([np.cos(ph), np.sin(ph), np.ones((len(Z), 1), np.float32)]).astype(np.float32) / np.float32(np.sqrt(self.dim))


def stats(F, y, w):
    """A = sum w phi phi^T, b = sum w phi y (y in +-1), accumulated in float64 over chunks."""
    A = np.zeros((F.shape[1], F.shape[1]))
    b = np.zeros(F.shape[1])
    t = 2.0 * y - 1.0
    for i in range(0, len(F), 20000):
        f = F[i : i + 20000]
        fw = f * w[i : i + 20000, None]
        A += (fw.T @ f).astype(np.float64)
        b += (fw.T @ t[i : i + 20000]).astype(np.float64)
    return A, b


def solve(A, b, lam_rel):
    lam = lam_rel * np.trace(A) / len(A)
    return np.linalg.solve(A + lam * np.eye(len(A)), b)


def balanced_w(y):
    p = y.mean()
    return np.where(y == 1, 0.5 / p, 0.5 / (1 - p)).astype(np.float32)


def ap(y, s):
    return average_precision_score(y, s)


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    print(f"{len(y):,} rows; train {tr.sum():,} val {va.sum():,} test {te.sum():,}; D={DIM}", flush=True)
    lam_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    if "1" in STAGES:
        print("\nStage 1: accuracy of ridge on Fourier features (test AP; boosting 0.466, frozen-Fourier MLP 0.436, plain MLP 0.494, logistic 0.329)", flush=True)
        for sigma in (0.05, 0.1, 0.2, 0.35):
            res = []
            for seed in SEEDS:
                fo = Fourier(Z.shape[1], DIM, sigma, seed)
                Ftr, Fva, Fte = fo(Z[tr]), fo(Z[va]), fo(Z[te])
                A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
                best = max(((ap(y[va], Fva @ solve(A, b, l)), l) for l in lam_grid))
                res.append((ap(y[te], Fte @ solve(A, b, best[1])), best[1]))
            r = np.array([x[0] for x in res])
            print(f"  sigma {sigma}: test AP {r.mean():.3f} (sd {r.std():.3f}) per seed {np.round(r,3).tolist()}, lambda_rel {[x[1] for x in res]} ({time.perf_counter()-t0:.0f}s)", flush=True)
    if "2" in STAGES:
        sigma = float(os.environ.get("SIGMA", "0.7"))
        lam_rel = float(os.environ.get("LAM", "1e-3"))
        seed = 0
        fo = Fourier(Z.shape[1], DIM, sigma, seed)
        F = fo(Z)
        w = balanced_w(y[tr])
        A, b = stats(F[tr], y[tr], w)
        base = ap(y[te], F[te] @ solve(A, b, lam_rel))
        print(f"\nStage 2 (sigma {sigma}, lambda_rel {lam_rel}, seed {seed}); pooled model test AP {base:.3f}", flush=True)
        # federation: split the training rows into K banks by address hash; sum of the banks' statistics vs the pooled model
        K = 5
        bank = np.array([hash(a) % K for a in addr[tr]])
        parts = [stats(F[tr][bank == k], y[tr][bank == k], w[bank == k]) for k in range(K)]
        Af, bf = sum(p[0] for p in parts), sum(p[1] for p in parts)
        print(f"  federation: max |A_fed - A_pooled| = {np.abs(Af - A).max():.2e}; federated test AP {ap(y[te], F[te] @ solve(Af, bf, lam_rel)):.3f} (same as pooled)")
        print("  bank-only models (each bank sees 1/%d of the addresses): test AP " % K + ", ".join(f"{ap(y[te], F[te] @ solve(*parts[k], lam_rel)):.3f}" for k in range(K)), flush=True)
        # unlearning: remove 5% of training rows exactly vs retrain from scratch
        rng = np.random.default_rng(1)
        rm = rng.random(tr.sum()) < 0.05
        t1 = time.perf_counter()
        Ar, br = stats(F[tr][rm], y[tr][rm], w[rm])
        Au, bu = A - Ar, b - br
        wu = solve(Au, bu, lam_rel)
        t_unl = time.perf_counter() - t1
        t1 = time.perf_counter()
        Ak, bk = stats(F[tr][~rm], y[tr][~rm], w[~rm])
        wk = solve(Ak, bk, lam_rel)
        t_ret = time.perf_counter() - t1
        print(f"  unlearning 5% of rows: max |w_unlearned - w_retrained| = {np.abs(wu - wk).max():.2e}; time {t_unl:.2f}s vs retrain {t_ret:.2f}s (retrain re-reads all kept rows; boosting must retrain fully)", flush=True)
        # differential privacy: Gaussian noise on A and b (rows have ||phi|| ~ 1 and weight <= wmax); sensitivity of (A, b) under add/remove one row
        wmax = float(w.max())
        for eps in (10.0, 3.0, 1.0):
            delta = 1e-5
            sens = wmax * np.sqrt(1.0 + 1.0)  # ||w phi phi^T||_F <= wmax, ||w phi y||_2 <= wmax (||phi|| <= 1.001, |y| = 1)
            sigma_n = sens * np.sqrt(2 * np.log(1.25 / delta)) / eps
            aps = []
            for r in range(3):
                g = np.random.default_rng(100 + r)
                N = g.standard_normal(A.shape) * sigma_n
                N = (N + N.T) / np.sqrt(2)
                aps.append(ap(y[te], F[te] @ solve(A + N, b + g.standard_normal(len(b)) * sigma_n, lam_rel)))
            print(f"  DP (eps {eps}, delta 1e-5, one release of A and b): test AP {np.mean(aps):.3f} (sd {np.std(aps):.3f}); noise sd per entry {sigma_n:.1f} vs trace(A)/dim {np.trace(A)/len(A):.1f}", flush=True)
        # drift: test-then-train with delayed labels
        delay = 2
        tv = tr | va
        Atv, btv = stats(F[tv], y[tv], balanced_w(y[tv]))
        steps = list(range(35, 50))
        step_stats = {}
        for t in steps:
            m = step == t
            if m.sum():
                step_stats[t] = stats(F[m], y[m], balanced_w(y[m]) if y[m].sum() and (1 - y[m]).sum() else np.ones(m.sum(), np.float32))
        print(f"  drift protocol: fit on steps <= 34, then for each test step t score it, then add the labels of step t-{delay} (decay gamma on the old totals):", flush=True)
        out = {}
        for name, gamma in (("static", None), ("gamma 1.0", 1.0), ("gamma 0.9", 0.9), ("gamma 0.7", 0.7)):
            Ac, bc = Atv.copy(), btv.copy()
            sc, yy = [], []
            for t in steps:
                m = step == t
                if m.sum():
                    sc.append(F[m] @ solve(Ac, bc, lam_rel))
                    yy.append(y[m])
                if gamma is not None and (t - delay) in step_stats and (t - delay) >= 35:
                    Ac = gamma * Ac + step_stats[t - delay][0]
                    bc = gamma * bc + step_stats[t - delay][1]
            out[name] = ap(np.concatenate(yy), np.concatenate(sc))
        print("   ridge test AP: " + " | ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)
        # boosting: static vs retrained every 3 steps on all labels available at that time
        gb_static = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0).fit(Z[tv], y[tv])
        sc_s, sc_r, yy = [], [], []
        gb = gb_static
        for t in steps:
            m = step == t
            if (t - 35) % 3 == 0 and t > 35:
                avail = step <= (t - delay)
                gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0).fit(Z[avail], y[avail])
            if m.sum():
                sc_s.append(gb_static.decision_function(Z[m]))
                sc_r.append(gb.decision_function(Z[m]))
                yy.append(y[m])
        yy = np.concatenate(yy)
        print(f"   boosting test AP: static {ap(yy, np.concatenate(sc_s)):.3f} | retrained every 3 steps with labels up to t-{delay}: {ap(yy, np.concatenate(sc_r)):.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
