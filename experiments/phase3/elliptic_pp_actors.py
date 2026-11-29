"""Elliptic++ actors (real Bitcoin wallet addresses): hypervector encoder vs tuned boosting (internal use only, see DATASETS.md).

Nodes are (address, time step) rows with their own wallet features (all columns after `address` and `Time step`); the address class (1 illicit, 2 licit, 3 unknown)
comes from wallets_classes.csv. Only classes 1 and 2 are used. Temporal split like Elliptic: train steps 1-29, validation 30-34, test 35-49. The address graph has no
time column, so NO neighbour features are used here (own features only; stated limitation). Because an address can appear in several steps, test AP is reported on
all test rows and on test rows whose address never occurs in steps 1-34 ('new addresses', no identity overlap).
Systems: gbm (HistGradientBoosting, lr 0.1, 63 leaves, 300 iterations, balanced), fpe_lr / fpe_mlp (joint-RBF FPE, sigma 0.35, D given by argv[1], on log1p-then-
rank-normal features; logistic head C=0.1 balanced / MLP head, epoch by validation AP; train subsample = all positives + 60,000 negatives).
Usage: SEEDS=0,1,2 python elliptic_pp_actors.py 512   (run from experiments/phase3; imports the MLP head from ../phase2)
"""
import os
import sys
import time

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
SIGMA = 0.35
D = os.path.join(os.path.dirname(__file__), "data", "elliptic_pp", "Elliptic++ Dataset")


def best_f1(y, s):
    order = np.argsort(-s)
    tps = np.cumsum(y[order])
    prec, rec = tps / np.arange(1, len(y) + 1), tps / max(y.sum(), 1)
    return float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())


def main():
    import torch

    from aml_fpe_head import train_mlp

    t0 = time.perf_counter()
    f = pl.read_csv(os.path.join(D, "wallets_features.csv"), infer_schema_length=20000)
    c = pl.read_csv(os.path.join(D, "wallets_classes.csv"))
    f = f.join(c, on="address", how="inner").filter(pl.col("class").is_in([1, 2]))
    step = f["Time step"].to_numpy()
    y = (f["class"].to_numpy() == 1).astype(int)
    addr = f["address"].to_numpy()
    cols = [x for x in f.columns if x not in ("address", "Time step", "class")]
    X = f.select(cols).fill_null(0).to_numpy().astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"{len(y):,} labelled address-step rows, {len(cols)} features, {y.sum():,} illicit ({y.mean():.3f}); load {time.perf_counter()-t0:.0f}s", flush=True)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    seen = set(addr[tr | va].tolist())
    new = np.array([a not in seen for a in addr[te]])
    print(f"train {tr.sum():,} (illicit {y[tr].mean():.3f}), val {va.sum():,} ({y[va].mean():.3f}), test {te.sum():,} ({y[te].mean():.3f}); test rows with a new address: {new.sum():,} ({y[te][new].mean():.3f} illicit)", flush=True)
    names = ["gbm", "fpe_lr", "fpe_mlp"]
    res = {k: [] for k in names}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        itr = np.where(tr)[0]
        sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=min(60000, int((y[itr] == 0).sum())), replace=False)])
        theta = rng.standard_normal((Z.shape[1], DIM)).astype(np.float32)

        def feats(idx):
            ph = np.exp(1j * (SIGMA * (Z[idx] @ theta))).astype(np.complex64)
            return np.hstack([ph.real, ph.imag]).astype(np.float32)

        Fs, Fv = feats(sub), feats(np.where(va)[0])
        ite = np.where(te)[0]
        Ft = feats(ite)
        lr = LogisticRegression(max_iter=400, C=0.1, class_weight="balanced").fit(Fs, y[sub])
        s_lr = lr.decision_function(Ft)
        net = train_mlp(Fs, y[sub], Fv, y[va], seed)
        with torch.no_grad():
            s_mlp = net(torch.from_numpy(Ft)).squeeze(1).numpy()
        gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(Z[tr], y[tr])
        s_gb = gb.decision_function(Z[te])
        for k, s in (("gbm", s_gb), ("fpe_lr", s_lr), ("fpe_mlp", s_mlp)):
            res[k].append((average_precision_score(y[te], s), average_precision_score(y[te][new], s[new]), best_f1(y[te], s)))
        print(f"  seed {seed}: " + "  ".join(f"{k} AP {res[k][-1][0]:.3f}/{res[k][-1][1]:.3f}" for k in names) + f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"\nD={DIM}, {len(SEEDS)} seeds: test AP (all rows) | test AP (new addresses only) | oracle F1 (all rows)")
    for k in names:
        a = np.array(res[k])
        print(f"  {k:<8} AP {a[:,0].mean():.3f} (sd {a[:,0].std():.3f}) | new {a[:,1].mean():.3f} (sd {a[:,1].std():.3f}) | oracle F1 {a[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
