"""ogbg-molhiv follow-up: Morgan-fingerprint baselines and bootstrap confidence intervals on the fixed scaffold test split.
Models: HV sketch (WL 1 iteration, K=4096) + ridge; hashed WL-1 counts + ridge; Morgan counts (radius 2, 2048 bits, RDKit) + ridge / random forest / boosting.
Ridge penalty and boosting config are picked by validation AUC. Boosting and the forest use 3 seeds (mean shown). 95% CI = percentile bootstrap over test molecules (1,000 resamples) of the model's test scores.
"""
import os, time, gzip, csv
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score as auc
import ogbg_molhiv as mh
import torch

RDLogger.DisableLog("rdApp.*")
ROOT = mh.ROOT


def ci(y, s, n=1000):
    rng = np.random.default_rng(0)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(auc(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def pick_ridge(G, y, tr, va, te):
    best = None
    for lam in (0.01, 0.1, 1, 10, 100):
        m = Ridge(alpha=lam).fit(G[tr], 2.0 * y[tr] - 1)
        v = auc(y[va], m.predict(G[va]))
        if best is None or v > best[0]:
            best = (v, m.predict(G[te]))
    return best[1]


def main():
    t0 = time.perf_counter()
    _o = torch.load
    torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
    from ogb.graphproppred import GraphPropPredDataset
    ds = GraphPropPredDataset("ogbg-molhiv", root=ROOT)
    sp = ds.get_idx_split()
    y = np.array([ds[i][1][0] for i in range(len(ds))])
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    smi = [r[-1] if False else r for r in csv.reader(gzip.open(os.path.join(ROOT, "ogbg_molhiv", "mapping", "mol.csv.gz"), "rt"))]
    hdr, rows = smi[0], smi[1:]
    ci_s = hdr.index("smiles")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    Mo = np.zeros((len(ds), 2048), dtype=np.float32)
    bad = 0
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r[ci_s])
        if m is None:
            bad += 1
            continue
        Mo[i] = gen.GetCountFingerprintAsNumPy(m)
    print(f"{len(ds):,} molecules; unparsable SMILES {bad}; Morgan built ({time.perf_counter()-t0:.0f}s)", flush=True)
    K = mh.K
    Hv = np.zeros((len(ds), K), dtype=np.float32); Cn = np.zeros((len(ds), K), dtype=np.float32)
    for i in range(len(ds)):
        for t in mh.tokens(ds[i][0], 1):
            b = t % K
            Hv[i, b] += 1.0 if (t >> 40) & 1 else -1.0
            Cn[i, b] += 1.0
    nrm = lambda M: M / np.sqrt(np.maximum((M ** 2).sum(1, keepdims=True), 1))
    Cl, Ml = np.log1p(Cn), np.log1p(Mo)
    out = {}
    out["HV sketch (WL 1) + ridge"] = pick_ridge(nrm(Hv), y, tr, va, te)
    out["WL-1 counts + ridge"] = pick_ridge(nrm(Cl), y, tr, va, te)
    out["Morgan counts + ridge"] = pick_ridge(nrm(Ml), y, tr, va, te)
    rf = [RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=4, random_state=s).fit(Ml[tr], y[tr]).predict_proba(Ml[te])[:, 1] for s in range(3)]
    out["Morgan counts + random forest"] = np.mean(rf, 0)
    for name, G in (("Morgan counts + boosting", Ml), ("WL-1 counts + boosting", Cl)):
        sc = []
        for s in range(3):
            fits = []
            for lr, lv, msl, l2 in ((0.05, 7, 20, 10.0), (0.1, 15, 20, 1.0), (0.05, 31, 40, 5.0)):
                gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=s).fit(G[tr], y[tr])
                fits.append((auc(y[va], gb.decision_function(G[va])), gb.decision_function(G[te])))
            sc.append(max(fits, key=lambda f: f[0])[1])
        out[name] = np.mean(sc, 0)
    for k, s in out.items():
        lo, hi = ci(y[te], s)
        print(f"  {k:<32} test AUC {auc(y[te], s):.3f} (95% CI {lo:.3f}-{hi:.3f})", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
