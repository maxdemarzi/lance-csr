"""Control for J2 with raw sums: the symbolic score HDC approximates, computed exactly.
score(query, record) = sum over categorical fields of [values equal] + sum over numeric fields of max(0, 1 - |level difference| / 31),
with the same 32 quantile levels as bundle_test's encoder (its level hvs have cosine ~ 1 - |dq|/31). No hypervectors."""
import numpy as np
import bundle_test as bt

z = np.load(bt.os.path.join(bt.HERE, "data", "adult.npz"), allow_pickle=True)
Xnum, Xcat, y = np.nan_to_num(z["Xnum"]), z["Xcat"].astype(object), z["y"]
perm = np.random.default_rng(0).permutation(len(y)); cut = int(0.7 * len(y)); tr, te = perm[:cut], perm[cut:]
bt.CAT_VALUES = [sorted(set(Xcat[tr, j])) for j in range(Xcat.shape[1])]
enc = bt.Encoder(Xnum[tr], Xcat[tr], z["num"], z["cat"])
store = te[:10_000]; qi = np.arange(2000)
def levels(Xn): return np.stack([enc.level_of(j, Xn[:, j]) for j in range(Xn.shape[1])], 1)
def codes(Xc): return np.stack([[hash(v) for v in Xc[:, j]] for j in range(Xc.shape[1])], 1)
Ls, Cs = levels(Xnum[store]), codes(Xcat[store])
res = []
for k in (0, 2, 4, 6):
    Xn, Xc = (Xnum[store[qi]], Xcat[store[qi]]) if k == 0 else bt.corrupt(Xnum[store[qi]], Xcat[store[qi]], k, Xnum[tr], 20 + k)
    Lq, Cq = levels(Xn), codes(Xc)
    hits = 0
    for i in range(len(qi)):
        s = (Cs == Cq[i]).sum(1) + np.clip(1 - np.abs(Ls - Lq[i]) / (bt.LEVELS - 1), 0, None).sum(1)
        hits += int(s.argmax() == qi[i])
    res.append(hits / len(qi))
print("symbolic field-match score (no HDC) | " + " | ".join(f"{a:.4f}" for a in res))
