"""WDC Products pair-wise matching (internal use only: the WDC page states no license, see DATASETS.md).

Each test pair (left offer, right offer, label) is scored by the similarity of the two encoded offers; a single
threshold is tuned on the matching validation set (max F1) and applied to the test set. Reported: F1 of the match
class, precision and recall. These are UNSUPERVISED similarity scorers with a tuned threshold, NOT trained matchers,
so the numbers are not comparable to published results of fine-tuned models (Ditto etc.).
Methods: tfidf (lexical), hdc_idf (role-bound token facts weighted by IDF, MAP D=4096, 3 seeds), dense (bge-small),
hybrid (hdc_idf + 2 x randomly projected dense embedding, same as the Abt-Buy hybrid).
Test sets: 'rnd000/050/100' = 0%, 50%, 100% of test products unseen (here only the score distribution matters).
"""
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).parent / "data" / "wdc"
TOKEN = re.compile(r"\w+")
DIM = 4096


def load(path):
    return [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]


def text(r, side):
    parts = [r.get(f"title_{side}") or "", r.get(f"brand_{side}") or "", (r.get(f"description_{side}") or "")[:300]]
    return " . ".join(p for p in parts if p and p != "None")


def facts(r, side):
    out = set()
    for fld, key, cap in (("title", f"title_{side}", None), ("brand", f"brand_{side}", None), ("desc", f"description_{side}", 300)):
        v = r.get(key) or ""
        if v == "None":
            continue
        v = v[:cap] if cap else v
        out.update((fld, t) for t in TOKEN.findall(v.lower()))
    return out


class Codebook:
    def __init__(self, dim, seed):
        self.dim, self.seed, self.cache = dim, seed, {}

    def sym(self, kind, key):
        k = (kind, key)
        if k not in self.cache:
            h = hashlib.sha256(f"{self.seed}|{kind}|{key}".encode()).digest()
            self.cache[k] = np.random.default_rng(int.from_bytes(h[:8], "little")).integers(0, 2, self.dim, dtype=np.int8) * 2 - 1
        return self.cache[k]


def best_threshold(scores, y):
    order = np.argsort(-scores)
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(ys.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    return float(scores[order][i])


def prf(scores, y, thr):
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(y.sum()), 1)
    return 2 * p * r / max(p + r, 1e-12), p, r


def pair_sims(valid, test):
    rows = valid + test
    nv = len(valid)
    lf, rf = [facts(r, "left") for r in rows], [facts(r, "right") for r in rows]
    lt, rt = [text(r, "left") for r in rows], [text(r, "right") for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    out = {}

    # tfidf over all offers
    docs = lambda fs: [" ".join(f"{a}_{b}" for a, b in s) for s in fs]
    vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit(docs(lf) + docs(rf))
    A, B = vec.transform(docs(lf)), vec.transform(docs(rf))
    out["tfidf"] = np.asarray(A.multiply(B).sum(axis=1)).ravel()

    # hdc idf (unique offer facts for df, as in the ER harness)
    df = Counter(f for s in lf + rf for f in s)
    n = len(lf) + len(rf)
    w = {f: math.log(n / c) for f, c in df.items()}
    hd = {}
    for seed in (0, 1, 2):
        cb = Codebook(DIM, seed)

        def enc(fs):
            M = np.zeros((len(fs), DIM), dtype=np.float32)
            for i, s in enumerate(fs):
                for role, tok in s:
                    M[i] += w[(role, tok)] * (cb.sym("r", role) * cb.sym("v", tok))
            return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)

        hd[seed] = (enc(lf), enc(rf))
        out[f"hdc_idf_s{seed}"] = (hd[seed][0] * hd[seed][1]).sum(axis=1)

    # dense + hybrid
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    uniq = sorted(set(lt) | set(rt))
    E = np.array(list(emb.embed(uniq)), dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    pos = {t: i for i, t in enumerate(uniq)}
    L, R = E[[pos[t] for t in lt]], E[[pos[t] for t in rt]]
    out["dense"] = (L * R).sum(axis=1)
    for seed in (0, 1, 2):
        proj = np.random.default_rng(10_000 + seed).standard_normal((L.shape[1], DIM)).astype(np.float32)

        def sem(M):
            p = M @ proj
            return p / np.linalg.norm(p, axis=1, keepdims=True)

        a = hd[seed][0] + 2.0 * sem(L)
        b = hd[seed][1] + 2.0 * sem(R)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        out[f"hybrid_s{seed}"] = (a * b).sum(axis=1)
    return out, y, nv


def run(group, test_name):
    d = DATA / group
    stem = test_name.split("un")[0].replace("rnd", "rnd") + "un"
    valid = load(next(d.glob('*_valid_large.json.gz')))
    test = load(d / test_name)
    sims, y, nv = pair_sims(valid, test)
    yv, yt = y[:nv], y[nv:]
    print(f"\n== {group} / {test_name}: valid {nv} pairs ({int(yv.sum())} pos), test {len(yt)} pairs ({int(yt.sum())} pos)")
    groups = {"tfidf": ["tfidf"], "hdc_idf": [f"hdc_idf_s{s}" for s in range(3)], "dense": ["dense"], "hybrid": [f"hybrid_s{s}" for s in range(3)]}
    for name, keys in groups.items():
        res = []
        for k in keys:
            thr = best_threshold(sims[k][:nv], yv)
            res.append(prf(sims[k][nv:], yt, thr))
        a = np.array(res)
        print(f"  {name:<8} F1 {a[:,0].mean():.3f} (P {a[:,1].mean():.3f}, R {a[:,2].mean():.3f})" + (f"  sd {a[:,0].std():.3f}" if len(keys) > 1 else ""))


if __name__ == "__main__":
    for group in ("50pair", "80pair"):
        for t in sorted(p.name for p in (DATA / group).glob("*_gs.json.gz")):
            run(group, t)
