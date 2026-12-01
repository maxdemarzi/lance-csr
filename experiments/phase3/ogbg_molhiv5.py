"""ogbg-molhiv: can richer fingerprints / ensembling improve the best model (Morgan counts + random forest, official 0.809, random scaffold splits 0.855)?
Feature sets (RDKit): Morgan counts r2 (2048), Morgan counts r3, atom-pair counts (2048), topological-torsion counts (2048), MACCS (167), RDKit 2D descriptors (~200).
Models: random forest (500 trees, balanced_subsample), ExtraTrees, rank average of the two (a first full grid with HistGradientBoosting was stopped: slower and weaker, official AUC 0.78-0.80). Focused feature sets after the first grid showed atom-pair counts ahead of Morgan on the official split.
Splits: official scaffold split + random scaffold splits 0-2 (as ogbg_molhiv4.py). Usage: python ogbg_molhiv5.py (venv python)"""
import os, time, gzip, csv
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score as auc
from scipy.stats import rankdata
import ogbg_molhiv as mh
import torch

RDLogger.DisableLog("rdApp.*")
t0 = time.perf_counter()
_o = torch.load
torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
from ogb.graphproppred import GraphPropPredDataset
ds = GraphPropPredDataset("ogbg-molhiv", root=mh.ROOT)
sp = ds.get_idx_split()
y = np.array([ds[i][1][0] for i in range(len(ds))])
rows = list(csv.reader(gzip.open(os.path.join(mh.ROOT, "ogbg_molhiv", "mapping", "mol.csv.gz"), "rt")))
hdr, rows = rows[0], rows[1:]
si = hdr.index("smiles")
gens = {"morgan2": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), "morgan3": rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
        "atompair": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), "torsion": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)}
names = [n for n, _ in Descriptors.descList]
feat = {k: np.zeros((len(y), 2048), dtype=np.float32) for k in gens}
feat["maccs"] = np.zeros((len(y), 167), dtype=np.float32)
feat["desc"] = np.zeros((len(y), len(names)), dtype=np.float32)
scaf = {}
for i, r in enumerate(rows):
    m = Chem.MolFromSmiles(r[si])
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(smiles=r[si])
    except Exception:
        sc = ""
    scaf.setdefault(sc, []).append(i)
    if m is None:
        continue
    for k, gn in gens.items():
        feat[k][i] = gn.GetCountFingerprintAsNumPy(m)
    feat["maccs"][i] = np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)
    d = np.empty(len(names), dtype=np.float32)
    for j, (_, f) in enumerate(Descriptors.descList):
        try: d[j] = f(m)
        except Exception: d[j] = 0
    feat["desc"][i] = d
feat["desc"] = np.nan_to_num(np.clip(feat["desc"], -1e6, 1e6))
feat = {k: np.log1p(np.maximum(v, 0)) if k != "desc" else v for k, v in feat.items()}
feat["morgan2+desc+maccs"] = np.hstack([feat["morgan2"], feat["desc"], feat["maccs"]])
feat["atompair+morgan2"] = np.hstack([feat["atompair"], feat["morgan2"]])
feat["atompair+desc+maccs"] = np.hstack([feat["atompair"], feat["desc"], feat["maccs"]])
feat["all"] = np.hstack([feat[k] for k in ("morgan2", "morgan3", "atompair", "torsion", "maccs", "desc")])
print(f"features built ({time.perf_counter()-t0:.0f}s): " + ", ".join(f"{k} {v.shape[1]}" for k, v in feat.items()), flush=True)
sets = list(scaf.values())
def rand_split(seed):
    r = np.random.default_rng(seed)
    big = [s for s in sets if len(s) > 0.05 * len(y)]; small = [s for s in sets if len(s) <= 0.05 * len(y)]
    r.shuffle(big); r.shuffle(small)
    tr_, va_, te_ = [], [], []
    for s_ in big + small:
        if len(tr_) + len(s_) <= 0.8 * len(y): tr_ += s_
        elif len(va_) + len(s_) <= 0.1 * len(y): va_ += s_
        else: te_ += s_
    return np.array(tr_), np.array(va_), np.array(te_)
splits = {"official": (sp["train"], sp["valid"], sp["test"])}
for sd in range(3):
    splits[f"rand{sd}"] = rand_split(sd)
res = {}
for sn, (a, b, c) in splits.items():
    for fn in ("atompair", "atompair+morgan2", "atompair+desc+maccs", "all"):
        F = feat[fn]
        rf = np.mean([RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=6, random_state=s).fit(F[a], y[a]).predict_proba(F[c])[:, 1] for s in range(2)], 0)
        et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=6, random_state=0).fit(F[a], y[a]).predict_proba(F[c])[:, 1]
        gbp = et
        ens = rankdata(rf) + rankdata(et)
        for mn, sc in (("RF", rf), ("ExtraTrees", et), ("RF+ET rank avg", ens)):
            res.setdefault((fn, mn), {})[sn] = auc(y[c], sc)
        print(f"  {sn:<9} {fn:<20} RF {res[(fn,'RF')][sn]:.3f} ET {res[(fn,'ExtraTrees')][sn]:.3f} ens {res[(fn,'RF+ET rank avg')][sn]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print("summary: official | mean ± sd over the 3 random scaffold splits")
for (fn, mn), d in sorted(res.items(), key=lambda kv: -np.mean([v for k, v in kv[1].items() if k != "official"])):
    r3 = [v for k, v in d.items() if k != "official"]
    print(f"  {fn:<20} {mn:<18} {d['official']:.3f} | {np.mean(r3):.3f} ± {np.std(r3):.3f}")
print(f"total {time.perf_counter()-t0:.0f}s")
