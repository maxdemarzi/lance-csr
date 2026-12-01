"""ogbg-molhiv on the official scaffold split plus 5 randomised scaffold splits (scaffold sets shuffled, 80/10/10, seeds 0-4); mean and sd of test AUC per model. Same models as ogbg_molhiv3.py. Original docstring: paired bootstrap: is the Morgan random forest really better than the HV sketch and the WL counts? Same models as ogbg_molhiv2.py, paired resampling of the test molecules.
Models: HV sketch (WL 1 iteration, K=4096) + ridge; hashed WL-1 counts + ridge; Morgan counts (radius 2, 2048 bits, RDKit) + ridge / random forest / boosting.
Ridge penalty and boosting config are picked by validation AUC. Boosting and the forest use 3 seeds (mean shown). 95% CI = percentile bootstrap over test molecules (1,000 resamples) of the model's test scores.
"""
import os, time, gzip, csv
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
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
    scaf = {}
    for i, r in enumerate(rows):
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(smiles=r[ci_s])
        except Exception:
            sc = ""
        scaf.setdefault(sc, []).append(i)
    sets = list(scaf.values())
    print(f"{len(sets):,} scaffolds ({time.perf_counter()-t0:.0f}s)", flush=True)
    def rand_split(seed):
        r = np.random.default_rng(seed)
        big = [s for s in sets if len(s) > 0.05 * len(y)]   # big sets go to train first (as in standard balanced scaffold splitting)
        small = [s for s in sets if len(s) <= 0.05 * len(y)]
        r.shuffle(big); r.shuffle(small)
        tr_, va_, te_ = [], [], []
        for s_ in big + small:
            if len(tr_) + len(s_) <= 0.8 * len(y): tr_ += s_
            elif len(va_) + len(s_) <= 0.1 * len(y): va_ += s_
            else: te_ += s_
        return np.array(tr_), np.array(va_), np.array(te_)
    splits = {"official": (tr, va, te)}
    for sd in range(5):
        splits[f"random scaffold {sd}"] = rand_split(sd)
    res = {}
    for nm, (a, b, c) in splits.items():
        o = {}
        o["HV sketch (WL 1) + ridge"] = pick_ridge(nrm(Hv), y, a, b, c)
        o["WL-1 counts + ridge"] = pick_ridge(nrm(Cl), y, a, b, c)
        o["Morgan counts + ridge"] = pick_ridge(nrm(Ml), y, a, b, c)
        o["Morgan counts + random forest"] = np.mean([RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=4, random_state=s).fit(Ml[a], y[a]).predict_proba(Ml[c])[:, 1] for s in range(2)], 0)
        line = f"  {nm:<20} train {len(a):,} val {len(b):,} test {len(c):,} (positives {y[c].sum()}): " + "; ".join(f"{k} {auc(y[c], v):.3f}" for k, v in o.items())
        print(line + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
        for k, v in o.items():
            res.setdefault(k, {})[nm] = auc(y[c], v)
    print("summary over the 5 random scaffold splits (mean ± sd) | official split")
    for k, d in res.items():
        r5 = [v for n_, v in d.items() if n_ != "official"]
        print(f"  {k:<32} {np.mean(r5):.3f} ± {np.std(r5):.3f} | {d['official']:.3f}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
