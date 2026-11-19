"""Phase 1 harness (first cut): entity resolution on the Leipzig benchmarks (CC BY-4.0).

For each left record with a known match, rank all right records and report recall@1/5 and MRR.
Methods:
  tfidf    : lexical control (word TF-IDF, cosine). NOT a dense-embedding control; that comes later.
  hdc_map  : baseline MAP encoding, each (field role) x (token) fact bundled, cosine.
Explanation proxy (hdc_map only): for each correctly ranked top-1 pair, decompose the dot product
into per-fact contributions and compare the facts recovered as "shared" against the true shared
(role, token) facts. Because the record is an exact sum of facts, this decomposition is exact; the
proxy measures how cleanly it separates shared from unshared facts (precision / recall).
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).parent / "data"
TOKEN = re.compile(r"\w+")

DATASETS = {
    "DBLP-ACM": dict(
        left=("DBLP-ACM/DBLP2.csv", ["title", "authors", "venue", "year"]),
        right=("DBLP-ACM/ACM.csv", ["title", "authors", "venue", "year"]),
        mapping="DBLP-ACM/DBLP-ACM_perfectMapping.csv",
    ),
    "Abt-Buy": dict(
        left=("Abt-Buy/Abt.csv", ["name", "description"]),
        right=("Abt-Buy/Buy.csv", ["name", "description"]),
        mapping="Abt-Buy/abt_buy_perfectMapping.csv",
    ),
}


def read(path, fields):
    with open(DATA / path, encoding="latin-1", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    facts = []  # list of sets of (role, token)
    for r in rows:
        s = set()
        for fld in fields:
            for tok in TOKEN.findall((r.get(fld) or "").lower()):
                s.add((fld, tok))
        facts.append(s)
    return ids, facts, rows


def load(name):
    cfg = DATASETS[name]
    lid, lfacts, lrows = read(*cfg["left"])
    rid, rfacts, rrows = read(*cfg["right"])
    ltext = [" . ".join((r.get(f) or "") for f in cfg["left"][1]) for r in lrows]
    rtext = [" . ".join((r.get(f) or "") for f in cfg["right"][1]) for r in rrows]
    with open(DATA / cfg["mapping"], encoding="latin-1", newline="") as f:
        pairs = [tuple(r) for r in csv.reader(f)][1:]
    ridx = {k: i for i, k in enumerate(rid)}
    lidx = {k: i for i, k in enumerate(lid)}
    truth = {}
    for a, b in pairs:
        if a in lidx and b in ridx:
            truth.setdefault(lidx[a], set()).add(ridx[b])
    return lfacts, rfacts, truth, ltext, rtext


def ranks_from_sim(sim, truth):
    out = []
    for i, golds in truth.items():
        order = np.argsort(-sim[i])
        pos = {int(j): r for r, j in enumerate(order)}
        out.append(min(pos[g] for g in golds) + 1)
    return np.array(out)


def summarize(ranks):
    return dict(
        n=len(ranks),
        r1=float((ranks <= 1).mean()),
        r5=float((ranks <= 5).mean()),
        mrr=float((1.0 / ranks).mean()),
    )


def tfidf_sim(lfacts, rfacts):
    def doc(s):
        return " ".join(f"{r}_{t}" for r, t in s)

    vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)
    vec.fit([doc(s) for s in lfacts + rfacts])
    a = vec.transform([doc(s) for s in lfacts])
    b = vec.transform([doc(s) for s in rfacts])
    return (a @ b.T).toarray()


class MapCodebook:
    """Deterministic bipolar symbols keyed by (seed, kind, text)."""

    def __init__(self, dim, seed):
        self.dim, self.seed, self.cache = dim, seed, {}

    def sym(self, kind, text):
        key = (kind, text)
        v = self.cache.get(key)
        if v is None:
            import hashlib

            h = hashlib.sha256(f"{self.seed}|{kind}|{text}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            v = rng.integers(0, 2, self.dim, dtype=np.int8) * 2 - 1
            self.cache[key] = v
        return v

    def fact(self, role, tok):
        return self.sym("role", role) * self.sym("value", tok)


def encode_all(facts, cb):
    out = np.zeros((len(facts), cb.dim), dtype=np.int32)
    for i, s in enumerate(facts):
        for role, tok in s:
            out[i] += cb.fact(role, tok)
    return out


def hdc_sim(lfacts, rfacts, dim, seed):
    cb = MapCodebook(dim, seed)
    L, R = encode_all(lfacts, cb), encode_all(rfacts, cb)

    def norm(x):
        x = x.astype(np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(n == 0, 1, n)

    return norm(L) @ norm(R).T, cb, L, R


def hdc_idf_sim(lfacts, rfacts, dim, seed, power=1.0):
    """MAP with each fact weighted by idf**power (fact = (field, token))."""
    import math
    from collections import Counter

    df = Counter()
    for s in lfacts + rfacts:
        df.update(s)
    n = len(lfacts) + len(rfacts)
    w = {k: (math.log(n / c) ** power) for k, c in df.items()}
    cb = MapCodebook(dim, seed)

    def enc(facts):
        out = np.zeros((len(facts), dim), dtype=np.float32)
        for i, s in enumerate(facts):
            for role, tok in s:
                out[i] += w[(role, tok)] * cb.fact(role, tok)
        n_ = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n_ == 0, 1, n_)

    return enc(lfacts) @ enc(rfacts).T


def dense_sim(ltext, rtext, model="BAAI/bge-small-en-v1.5"):
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name=model)
    a = np.array(list(emb.embed(ltext)), dtype=np.float32)
    b = np.array(list(emb.embed(rtext)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def explanation_proxy(lfacts, rfacts, sim, truth, cb, L, R, limit=500):
    """For correct top-1 pairs: recovered shared facts (contribution > D/2) vs true shared facts."""
    tp = fp = fn = 0
    checked = 0
    for i, golds in truth.items():
        j = int(np.argmax(sim[i]))
        if j not in golds:
            continue
        shared_true = lfacts[i] & rfacts[j]
        recovered = set()
        for role, tok in lfacts[i]:
            contrib = int(cb.fact(role, tok).astype(np.int32) @ R[j])
            if contrib > cb.dim / 2:
                recovered.add((role, tok))
        tp += len(recovered & shared_true)
        fp += len(recovered - shared_true)
        fn += len(shared_true - recovered)
        checked += 1
        if checked >= limit:
            break
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return dict(pairs=checked, precision=prec, recall=rec)


def main(names):
    for name in names:
        lfacts, rfacts, truth, ltext, rtext = load(name)
        print(f"\n== {name}: {len(lfacts)} left, {len(rfacts)} right, {len(truth)} matched left records")
        print("tfidf        ", summarize(ranks_from_sim(tfidf_sim(lfacts, rfacts), truth)))
        for dim in (1024, 4096, 10000):
            seeds = []
            for seed in (0, 1, 2):
                sim, cb, L, R = hdc_sim(lfacts, rfacts, dim, seed)
                seeds.append(summarize(ranks_from_sim(sim, truth)))
            mean = {k: float(np.mean([s[k] for s in seeds])) for k in ("r1", "r5", "mrr")}
            sd = {k: float(np.std([s[k] for s in seeds])) for k in ("r1",)}
            print(f"hdc_map D={dim:<5}", {k: round(v, 4) for k, v in mean.items()}, "r1_sd", round(sd["r1"], 4))
        for dim in (4096, 10000):
            seeds = [summarize(ranks_from_sim(hdc_idf_sim(lfacts, rfacts, dim, sd), truth)) for sd in (0, 1, 2)]
            mean = {k: round(float(np.mean([x[k] for x in seeds])), 4) for k in ("r1", "r5", "mrr")}
            print(f"hdc_map+idf D={dim:<5}", mean)
        print("dense bge-small", summarize(ranks_from_sim(dense_sim(ltext, rtext), truth)))
        sim, cb, L, R = hdc_sim(lfacts, rfacts, 4096, 0)
        print("explanation proxy (hdc_map D=4096, seed 0):", explanation_proxy(lfacts, rfacts, sim, truth, cb, L, R))


if __name__ == "__main__":
    main(sys.argv[1:] or list(DATASETS))
