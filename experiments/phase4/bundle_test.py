"""The 'all at once' test: one hypervector memory doing several jobs vs the best specialist for each job.

HDC Labs' pitch is a bundle (interpretable, robust to messiness, real-time learning, hybrid types, composable) in ONE
representation. Earlier phases scored each property alone against a specialist. Here a single encoding of UCI Adult records
(public, OpenML; 6 numeric + 8 categorical fields; 70/30 split, seed 0) serves every job, and each job is scored against its
specialist on the same split, with clean and with corrupted inputs.

Encoding (D = 10,000 bipolar): record = sum_f role_f * value_f; categorical value = random hv per (field, value), an unseen value
(typo) gets a fresh hash-seeded hv; numeric value = one of 32 quantile levels with correlated level hvs (progressive bit flips).
Stored form = sign(sum + per-record random tie-break), 1,250 bytes per record.

Jobs:
  J1 classify income (>50K), single pass, plain class sums (exactly deletable) and OnlineHD (one pass); AUC.
     Specialists: LightGBM (batch), logistic regression on one-hot + scaled numerics.
  J2 find a stored record from a corrupted copy (k of 14 fields replaced): 10,000 stored test records, 2,000 queries, recall@1.
     Specialist: exact nearest neighbour on one-hot + standardised numerics (same corruption; unseen category = all zeros).
  J3 decode fields back out of the stored 1,250-byte vector alone (unbind role, clean up against that field's codebook):
     categorical exact-match accuracy, numeric level within +-1 of the true level. Specialist: the raw row (always exact).
  J4 explanation: the HDC class score is an exact sum of per-field terms <role_f * value_f, M1 - M0>; TreeSHAP (LightGBM
     pred_contrib) is also exact-additive for its own model. Report deletion fidelity for both: mean drop in the model's
     margin when the top-2 attributed fields are removed vs 2 random fields (HDC: drop the field's term; LightGBM: set the
     feature missing). Larger drop for top-2 relative to random = attributions point at what the model uses.
  J5 update / delete cost: add or remove one training record (HDC class sums: one vector add / subtract, exact) vs LightGBM
     refit on the remaining data.
Corruption: k in {0, 2, 4} fields per record; half of the corrupted categorical fields become an unseen typo value, the rest
another valid value; numeric fields get a random value from the column.
"""
import os
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
D = 10_000
LEVELS = 32
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)


def hv_from_key(key):
    g = np.random.default_rng(zlib.crc32(key.encode()))
    return (g.integers(0, 2, D, dtype=np.int8) * 2 - 1)


class Encoder:
    def __init__(self, Xnum_tr, Xcat_tr, num_names, cat_names):
        self.num_names, self.cat_names = list(num_names), list(cat_names)
        self.fields = self.num_names + self.cat_names
        self.roles = np.stack([hv_from_key("role:" + f) for f in self.fields])
        self.qs = [np.unique(np.quantile(Xnum_tr[:, j], np.linspace(0, 1, LEVELS + 1)[1:-1])) for j in range(Xnum_tr.shape[1])]
        self.levels = []
        for j, f in enumerate(self.num_names):
            base = hv_from_key("level:" + f)
            order = np.random.default_rng(zlib.crc32(("flip:" + f).encode())).permutation(D)
            L = np.empty((LEVELS, D), dtype=np.int8)
            for q in range(LEVELS):
                row = base.copy()
                row[order[: q * (D // 2) // (LEVELS - 1)]] *= -1
                L[q] = row
            self.levels.append(L)
        self.vals = []
        for j, f in enumerate(self.cat_names):
            vs = sorted(set(Xcat_tr[:, j]))
            self.vals.append((vs, {v: i for i, v in enumerate(vs)}, np.stack([hv_from_key(f"val:{f}:{v}") for v in vs])))

    def level_of(self, j, x):
        return np.searchsorted(self.qs[j], x, side="right")

    def field_hvs(self, xnum, xcat):
        """[n_fields, D] int8: role * value for one record."""
        out = np.empty((len(self.fields), D), dtype=np.int8)
        for j in range(len(self.num_names)):
            out[j] = self.roles[j] * self.levels[j][self.level_of(j, xnum[j])]
        for j, f in enumerate(self.cat_names):
            vs, vi, book = self.vals[j]
            v = xcat[j]
            hv = book[vi[v]] if v in vi else hv_from_key(f"val:{f}:{v}")
            out[len(self.num_names) + j] = self.roles[len(self.num_names) + j] * hv
        return out

    def encode(self, Xnum, Xcat, ties_seed=0):
        S = np.empty((len(Xnum), D), dtype=np.int16)
        for i in range(len(Xnum)):
            S[i] = self.field_hvs(Xnum[i], Xcat[i]).sum(0, dtype=np.int16)
        tie = np.random.default_rng(ties_seed).integers(0, 2, (len(Xnum), D), dtype=np.int8) * 2 - 1
        B = np.where(S + 0.5 * tie > 0, 1, -1).astype(np.int8)
        return S, B


def corrupt(Xnum, Xcat, k, pool_num, seed):
    r = np.random.default_rng(seed)
    Xn, Xc = Xnum.copy(), Xcat.copy().astype(object)
    nf = Xn.shape[1] + Xc.shape[1]
    for i in range(len(Xn)):
        for f in r.choice(nf, k, replace=False):
            if f < Xn.shape[1]:
                Xn[i, f] = r.choice(pool_num[:, f])
            else:
                j = f - Xn.shape[1]
                if r.random() < 0.5:
                    Xc[i, j] = str(Xc[i, j]) + "~typo" + str(r.integers(1000))
                else:
                    others = CAT_VALUES[j]
                    Xc[i, j] = others[r.integers(len(others))]
    return Xn, Xc


def onehot_matrix(Xnum, Xcat, mu, sd, cats):
    parts = [(Xnum - mu) / sd]
    for j, vs in enumerate(cats):
        idx = {v: i for i, v in enumerate(vs)}
        M = np.zeros((len(Xcat), len(vs)), dtype=np.float32)
        for i, v in enumerate(Xcat[:, j]):
            if v in idx:
                M[i, idx[v]] = 1.0
        parts.append(M)
    return np.hstack(parts).astype(np.float32)


def auc(y, s):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(y, s)


def main():
    global CAT_VALUES
    z = np.load(os.path.join(HERE, "data", "adult.npz"), allow_pickle=True)
    Xnum, Xcat, y = z["Xnum"], z["Xcat"].astype(object), z["y"]
    Xnum = np.nan_to_num(Xnum, nan=0.0)
    perm = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    tr, te = perm[:cut], perm[cut:]
    CAT_VALUES = [sorted(set(Xcat[tr, j])) for j in range(Xcat.shape[1])]
    enc = Encoder(Xnum[tr], Xcat[tr], z["num"], z["cat"])
    t0 = time.perf_counter()
    Str, Btr = enc.encode(Xnum[tr], Xcat[tr], 1)
    enc_us = (time.perf_counter() - t0) / len(tr) * 1e6
    print(f"train {len(tr)}, test {len(te)}; encode {enc_us:.0f} us/record (numpy, unoptimised)", flush=True)

    # ---------- J1 classification ----------
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    H = torch.tensor(Btr, device=dev, dtype=torch.float32)
    yt = torch.tensor(y[tr], device=dev)
    Msum = torch.zeros(2, D, device=dev)
    Msum.index_add_(0, yt, H)
    Mon = torch.zeros(2, D, device=dev)
    for i in range(len(tr)):  # OnlineHD single pass
        h = H[i]
        s = (Mon @ h) / (Mon.norm(dim=1) * h.norm() + 1e-9)
        c = int(yt[i])
        Mon[c] += 0.035 * (1 - s[c]) * h
        p = int(s.argmax())
        if p != c:
            Mon[p] -= 0.035 * (1 - s[p]) * h
    mu, sd = Xnum[tr].mean(0), Xnum[tr].std(0) + 1e-9
    OHtr = onehot_matrix(Xnum[tr], Xcat[tr], mu, sd, CAT_VALUES)
    lr = LogisticRegression(max_iter=3000, C=1.0).fit(OHtr, y[tr])
    Xlgb = lambda Xn, Xc: np.hstack([Xn, np.stack([[CAT_VALUES[j].index(v) if v in CAT_VALUES[j] else np.nan for v in Xc[:, j]] for j in range(Xc.shape[1])], 1)])
    cat_idx = list(range(Xnum.shape[1], Xnum.shape[1] + Xcat.shape[1]))
    t0 = time.perf_counter()
    gb = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0).fit(
        Xlgb(Xnum[tr], Xcat[tr]), y[tr], categorical_feature=cat_idx)
    gb_fit_s = time.perf_counter() - t0

    def hdc_score(M, B):
        Mn = M / M.norm(dim=1, keepdim=True)
        Q = torch.tensor(B, device=dev, dtype=torch.float32)
        return ((Q @ Mn.T)[:, 1] - (Q @ Mn.T)[:, 0]).cpu().numpy()

    print("\n## J1 classify income: test AUC (clean / 2 fields corrupted / 4 fields corrupted)", flush=True)
    rows = {}
    for k in (0, 2, 4):
        Xn, Xc = (Xnum[te], Xcat[te]) if k == 0 else corrupt(Xnum[te], Xcat[te], k, Xnum[tr], 10 + k)
        _, Bte = enc.encode(Xn, Xc, 2)
        rows.setdefault("HDC class sums (single pass, deletable)", []).append(auc(y[te], hdc_score(Msum, Bte)))
        rows.setdefault("HDC OnlineHD (single pass)", []).append(auc(y[te], hdc_score(Mon, Bte)))
        rows.setdefault("logistic, one-hot (batch)", []).append(auc(y[te], lr.decision_function(onehot_matrix(Xn, Xc, mu, sd, CAT_VALUES))))
        rows.setdefault("LightGBM (batch)", []).append(auc(y[te], gb.predict_proba(Xlgb(Xn, Xc))[:, 1]))
    for name, v in rows.items():
        print(f"{name} | " + " | ".join(f"{a:.4f}" for a in v), flush=True)

    # ---------- J2 retrieval of corrupted duplicates ----------
    print("\n## J2 find the stored record from a corrupted copy: recall@1 over 10,000 stored, 2,000 queries", flush=True)
    store = te[:10_000]
    _, Bst = enc.encode(Xnum[store], Xcat[store], 3)
    Bst_t = torch.tensor(Bst, device=dev, dtype=torch.float16)
    OHst = torch.tensor(onehot_matrix(Xnum[store], Xcat[store], mu, sd, CAT_VALUES), device=dev)
    qi = np.arange(2000)
    print("fields corrupted | HDC Hamming (1,250 B/record) | exact NN on one-hot + standardised numerics", flush=True)
    for k in (0, 2, 4, 6):
        Xn, Xc = (Xnum[store[qi]], Xcat[store[qi]]) if k == 0 else corrupt(Xnum[store[qi]], Xcat[store[qi]], k, Xnum[tr], 20 + k)
        _, Bq = enc.encode(Xn, Xc, 4)
        hits_h = ((torch.tensor(Bq, device=dev, dtype=torch.float16) @ Bst_t.T).argmax(1).cpu().numpy() == qi).mean()
        OQ = torch.tensor(onehot_matrix(Xn, Xc, mu, sd, CAT_VALUES), device=dev)
        hits_e = (torch.cdist(OQ, OHst).argmin(1).cpu().numpy() == qi).mean()
        print(f"{k} | {hits_h:.4f} | {hits_e:.4f}", flush=True)

    # ---------- J3 decode fields from the stored vector ----------
    print("\n## J3 decode each field from the stored 1,250-byte vector alone (10,000 stored test records)", flush=True)
    Bf = Bst.astype(np.float32)
    out = []
    for j, f in enumerate(enc.num_names):
        q = Bf * enc.roles[j]
        lv = (q @ enc.levels[j].T.astype(np.float32)).argmax(1)
        true = enc.level_of(j, Xnum[store, j])
        out.append((f, "numeric, level within +-1 of 32", (np.abs(lv - true) <= 1).mean()))
    for j, f in enumerate(enc.cat_names):
        vs, vi, book = enc.vals[j]
        q = Bf * enc.roles[len(enc.num_names) + j]
        pred = (q @ book.T.astype(np.float32)).argmax(1)
        true = np.array([vi.get(v, -1) for v in Xcat[store, j]])
        out.append((f, f"categorical, {len(vs)} values, exact", (pred == true).mean()))
    for f, kind, a in out:
        print(f"{f} | {kind} | {a:.4f}", flush=True)
    print(f"mean over fields | | {np.mean([a for _, _, a in out]):.4f}  (raw row: 1.0000)", flush=True)

    # ---------- J4 explanation deletion fidelity ----------
    print("\n## J4 explanation fidelity: margin drop when removing top-2 attributed fields vs 2 random fields (2,000 test rows)", flush=True)
    ev = te[:2000]
    Mn = (Msum / Msum.norm(dim=1, keepdim=True)).cpu().numpy()
    w = Mn[1] - Mn[0]
    drops_top, drops_rand, margins_h = [], [], []
    r = np.random.default_rng(5)
    for i in ev:
        F = enc.field_hvs(Xnum[i], Xcat[i]).astype(np.float32)
        contrib = F @ w  # exact additive terms of the unthresholded score
        margin = contrib.sum()
        sgn = 1 if margin >= 0 else -1
        margins_h.append(abs(margin))
        top = np.argsort(-sgn * contrib)[:2]
        rnd = r.choice(len(contrib), 2, replace=False)
        drops_top.append(sgn * (margin - (margin - contrib[top].sum())))
        drops_rand.append(sgn * (margin - (margin - contrib[rnd].sum())))
    Xev = Xlgb(Xnum[ev], Xcat[ev])
    contrib_g = gb.predict(Xev, pred_contrib=True)[:, :-1]
    base_margin = gb.predict(Xev, raw_score=True)
    g_top, g_rand = [], []
    for n in range(len(ev)):
        sgn = 1 if base_margin[n] >= 0 else -1
        top = np.argsort(-sgn * contrib_g[n])[:2]
        rnd = r.choice(Xev.shape[1], 2, replace=False)
        for idxs, sink in ((top, g_top), (rnd, g_rand)):
            x = Xev[n : n + 1].copy()
            x[0, idxs] = np.nan
            sink.append(sgn * (base_margin[n] - gb.predict(x, raw_score=True)[0]))
    print("model | top-2 drop / mean |margin| | random-2 drop / mean |margin| | note", flush=True)
    mh, mg = np.mean(margins_h), np.mean(np.abs(base_margin))
    print(f"HDC class sums (exact field terms) | {np.mean(drops_top) / mh:.3f} | {np.mean(drops_rand) / mh:.3f} | removal = dropping the term, so fidelity is exact by construction", flush=True)
    print(f"LightGBM + TreeSHAP (feature set missing) | {np.mean(g_top) / mg:.3f} | {np.mean(g_rand) / mg:.3f} | missing-value routing is not the same as removing the SHAP term", flush=True)

    # ---------- J5 update / delete ----------
    print("\n## J5 add or delete one training record", flush=True)
    h = H[0]
    t0 = time.perf_counter()
    for _ in range(1000):
        Msum[int(yt[0])] -= h
        Msum[int(yt[0])] += h
    torch.cuda.synchronize()
    hdc_us = (time.perf_counter() - t0) / 2000 * 1e6
    print(f"HDC class sums: {hdc_us:.0f} us per add or delete (GPU, exact); LightGBM refit on the remaining rows: {gb_fit_s:.1f} s", flush=True)

    # ---------- resources ----------
    n_vals = sum(len(v[0]) for v in enc.vals)
    code_bytes = (len(enc.fields) + n_vals + LEVELS * len(enc.num_names)) * D / 8
    print("\n## Resources", flush=True)
    print(f"HDC: codebooks {code_bytes / 1e6:.2f} MB (could be regenerated from seeds), class memory {2 * D * 4 / 1e3:.0f} KB, 1,250 B per stored record", flush=True)
    print(f"Specialists: LightGBM model {len(gb.booster_.model_to_string()) / 1e6:.2f} MB; raw row about {Xnum.shape[1] * 4 + Xcat.shape[1]} B (dictionary-coded)", flush=True)


if __name__ == "__main__":
    main()
