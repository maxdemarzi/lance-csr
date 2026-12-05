"""Re-run the phase-4 tests that used sign-thresholded bundles, with raw (unthresholded) sums instead.

Every HDC Labs post (graph-to-hypervectors, bundling capacity, cleanup/crosstalk, recoverability) keeps bundles as raw integer sums;
their capacity post shows a sign-only encoding loses a lot (cosine 0.28 vs 0.4 for two shared facts of five). composability.py
part B and bundle_test.py J1-J3 thresholded records with sign(); this checks whether that choice changed any conclusion.
"""
import numpy as np
import torch

import bundle_test as bt
import composability as c

dev = c.dev


def analogy_raw():
    print("## B (raw sums). Analogy without a schema: answer = cleanup(A * B * a), records kept as raw sums", flush=True)
    print("D | roles | role overlap | accuracy raw sums | accuracy sign (from composability_b_fixed.out)", flush=True)
    g = torch.Generator().manual_seed(1)
    for D in (1000, 4000, 10000):
        for R in (3, 5, 10, 20, 40):
            for overlap in ("full", "half"):
                n_roles = R if overlap == "full" else 2 * R
                roles = c.rand_bip(n_roles, D, g)
                n_rec, n_fill = 200, 200 * R
                fillers = c.rand_bip(n_fill, D, g)
                rec_roles = []
                for i in range(n_rec):
                    if overlap == "full":
                        rec_roles.append(np.arange(R))
                    else:
                        shared = np.arange(R // 2)
                        rest = R // 2 + np.random.default_rng(i).choice(n_roles - R // 2, R - R // 2, replace=False)
                        rec_roles.append(np.concatenate([shared, rest]))
                rec_fill = torch.arange(n_rec * R).reshape(n_rec, R)
                recs = torch.stack([(roles[rec_roles[i]] * fillers[rec_fill[i]]).sum(0) for i in range(n_rec)])
                rng = np.random.default_rng(2)
                qs = []
                for _ in range(2000):
                    A, B = rng.choice(n_rec, 2, replace=False)
                    r = rng.choice(np.intersect1d(rec_roles[A], rec_roles[B]))
                    ia = int(np.where(rec_roles[A] == r)[0][0])
                    ib = int(np.where(rec_roles[B] == r)[0][0])
                    qs.append((A, B, rec_fill[A, ia].item(), rec_fill[B, ib].item()))
                qs = np.array(qs)
                q = recs[qs[:, 0]] * recs[qs[:, 1]] * fillers[qs[:, 2]]
                acc = ((q @ fillers.T).argmax(1).cpu().numpy() == qs[:, 3]).mean()
                print(f"{D} | {R} | {overlap} | {acc:.3f}", flush=True)


def bundle_raw():
    import lightgbm  # noqa: F401  (same environment as bundle_test)

    z = np.load(bt.os.path.join(bt.HERE, "data", "adult.npz"), allow_pickle=True)
    Xnum, Xcat, y = np.nan_to_num(z["Xnum"]), z["Xcat"].astype(object), z["y"]
    perm = np.random.default_rng(0).permutation(len(y))
    cut = int(0.7 * len(y))
    tr, te = perm[:cut], perm[cut:]
    bt.CAT_VALUES = [sorted(set(Xcat[tr, j])) for j in range(Xcat.shape[1])]
    enc = bt.Encoder(Xnum[tr], Xcat[tr], z["num"], z["cat"])
    Str, Btr = enc.encode(Xnum[tr], Xcat[tr], 1)
    from sklearn.metrics import roc_auc_score

    print("\n## J1 (raw sums vs sign), Adult income AUC, clean / 2 / 4 fields corrupted", flush=True)
    for label, Htr in (("sign", Btr), ("raw sums", Str)):
        H = torch.tensor(Htr, device=dev, dtype=torch.float32)
        yt = torch.tensor(y[tr], device=dev)
        Msum = torch.zeros(2, bt.D, device=dev).index_add_(0, yt, H)
        Mon = torch.zeros(2, bt.D, device=dev)
        Hn = H / H.norm(dim=1, keepdim=True)
        for i in range(len(tr)):
            h = Hn[i]
            s = (Mon @ h) / (Mon.norm(dim=1) + 1e-9)
            cl = int(yt[i])
            Mon[cl] += 0.035 * (1 - s[cl]) * h
            p = int(s.argmax())
            if p != cl:
                Mon[p] -= 0.035 * (1 - s[p]) * h
        out = {"sums": [], "onlinehd": []}
        for k in (0, 2, 4):
            Xn, Xc = (Xnum[te], Xcat[te]) if k == 0 else bt.corrupt(Xnum[te], Xcat[te], k, Xnum[tr], 10 + k)
            S, B = enc.encode(Xn, Xc, 2)
            Q = torch.tensor(S if label == "raw sums" else B, device=dev, dtype=torch.float32)
            Q = Q / Q.norm(dim=1, keepdim=True)
            for name, M in (("sums", Msum), ("onlinehd", Mon)):
                Mn = M / M.norm(dim=1, keepdim=True)
                sc = (Q @ Mn.T).cpu().numpy()
                out[name].append(roc_auc_score(y[te], sc[:, 1] - sc[:, 0]))
        for name, v in out.items():
            print(f"{label} | {name} | " + " | ".join(f"{a:.4f}" for a in v), flush=True)

    print("\n## J2 (raw sums vs sign), recall@1 of the stored record from a corrupted copy, k = 0 / 2 / 4 / 6", flush=True)
    store = te[:10_000]
    Sst, Bst = enc.encode(Xnum[store], Xcat[store], 3)
    qi = np.arange(2000)
    for label, St in (("sign (1,250 B)", Bst), ("raw sums (int8 would do: |sum| <= 14)", Sst)):
        T = torch.tensor(St, device=dev, dtype=torch.float32)
        T = T / T.norm(dim=1, keepdim=True)
        res = []
        for k in (0, 2, 4, 6):
            Xn, Xc = (Xnum[store[qi]], Xcat[store[qi]]) if k == 0 else bt.corrupt(Xnum[store[qi]], Xcat[store[qi]], k, Xnum[tr], 20 + k)
            S, B = enc.encode(Xn, Xc, 4)
            Q = torch.tensor(S if "raw" in label else B, device=dev, dtype=torch.float32)
            Q = Q / Q.norm(dim=1, keepdim=True)
            res.append(((Q @ T.T).argmax(1).cpu().numpy() == qi).mean())
        print(f"{label} | " + " | ".join(f"{a:.4f}" for a in res), flush=True)


if __name__ == "__main__":
    analogy_raw()
    bundle_raw()
