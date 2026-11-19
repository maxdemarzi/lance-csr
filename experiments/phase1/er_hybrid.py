"""Phase 1 follow-ups on entity resolution (Leipzig, CC BY-4.0).

(1) Hybrid encoding: IDF-weighted role-bound token facts + a dense embedding projected into MAP space.
    Controls: score fusion of TF-IDF and dense cosine (no hypervectors) to show whether the hypervector
    hybrid adds anything beyond ordinary fusion.
(2) Explanation under perturbation: right-record tokens are corrupted with typos at rate p. For correct top-1
    pairs we ask whether the top-3 attributed query tokens are tokens shared in the UNPERTURBED pair.
    HDC attribution = exact per-fact contribution (cheap, exact decomposition).
    Dense attribution = leave-one-token-out occlusion (re-embeds; expensive, approximate).
    Ground truth is the unperturbed shared-token set, so a method is not rewarded merely for exact string
    overlap that the corruption destroyed.
"""
import math
import re
import sys
import time
from collections import Counter

import numpy as np

import er_eval as ev

TOKEN = re.compile(r"\w+")


def typo(tok, rng):
    if len(tok) < 4:
        return tok
    i = int(rng.integers(1, len(tok) - 2))
    return tok[:i] + tok[i + 1] + tok[i] + tok[i + 2 :]


def perturb(rfacts, rtext, p, seed):
    """Corrupt right-side tokens consistently in facts and text."""
    rng = np.random.default_rng(seed)
    nf, nt = [], []
    for facts, text in zip(rfacts, rtext):
        mapping = {}
        for _, tok in facts:
            if tok not in mapping:
                mapping[tok] = typo(tok, rng) if rng.random() < p else tok
        nf.append({(r, mapping[t]) for r, t in facts})
        nt.append(TOKEN.sub(lambda m: mapping.get(m.group(0).lower(), m.group(0)), text))
    return nf, nt


def embed(texts, cache=None):
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    x = np.array(list(emb.embed(texts)), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def idf_weights(lfacts, rfacts):
    df = Counter()
    for s in lfacts + rfacts:
        df.update(s)
    n = len(lfacts) + len(rfacts)
    return {k: math.log(n / c) for k, c in df.items()}


def lexical_unit(facts, w, cb):
    out = np.zeros((len(facts), cb.dim), dtype=np.float32)
    for i, s in enumerate(facts):
        for role, tok in s:
            out[i] += w.get((role, tok), 1.0) * cb.fact(role, tok)
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def hybrid_sim(lfacts, rfacts, le, re_, dim, seed, beta, sign=False):
    cb = ev.MapCodebook(dim, seed)
    w = idf_weights(lfacts, rfacts)
    proj = np.random.default_rng(10_000 + seed).standard_normal((le.shape[1], dim)).astype(np.float32)

    def sem(e):
        p = e @ proj
        if sign:
            p = np.sign(p)
        return p / np.linalg.norm(p, axis=1, keepdims=True)

    a = lexical_unit(lfacts, w, cb) + beta * sem(le)
    b = lexical_unit(rfacts, w, cb) + beta * sem(re_)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def minmax(s):
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


def part1(name):
    lfacts, rfacts, truth, ltext, rtext = ev.load(name)
    le, re_ = embed(ltext), embed(rtext)
    dense = le @ re_.T
    tfidf = ev.tfidf_sim(lfacts, rfacts)
    print(f"\n== {name} (1) hybrid, typo rate 0")
    row = lambda tag, sim: print(f"{tag:<34}", {k: round(v, 4) for k, v in ev.summarize(ev.ranks_from_sim(sim, truth)).items() if k != "n"})
    row("tfidf", tfidf)
    row("dense bge-small", dense)
    row("fusion z(tfidf)+z(dense) [no HDC]", minmax(tfidf) + minmax(dense))
    for beta in (0.5, 1.0, 2.0):
        for sign in (False, True):
            rs = []
            for seed in (0, 1, 2):
                rs.append(ev.summarize(ev.ranks_from_sim(hybrid_sim(lfacts, rfacts, le, re_, 4096, seed, beta, sign), truth)))
            print(f"hybrid MAP D=4096 beta={beta} sign={sign!s:<5}", {k: round(float(np.mean([r[k] for r in rs])), 4) for k in ("r1", "r5", "mrr")})


def top3_precision(attrib, gold):
    top = sorted(attrib, key=attrib.get, reverse=True)[:3]
    return sum(1 for t in top if t in gold) / max(len(top), 1)


def part2(name, p, n_pairs=150, seed=0):
    lfacts, rfacts, truth, ltext, rtext = ev.load(name)
    rf_p, rt_p = perturb(rfacts, rtext, p, seed)
    le, re_p = embed(ltext), embed(rt_p)
    dense = le @ re_p.T
    cb = ev.MapCodebook(4096, seed)
    w = idf_weights(lfacts, rf_p)
    Lh = lexical_unit(lfacts, w, cb)
    Rh = lexical_unit(rf_p, w, cb)
    hdc = Lh @ Rh.T
    tf = ev.tfidf_sim(lfacts, rf_p)
    r = {tag: ev.summarize(ev.ranks_from_sim(s, truth)) for tag, s in (("tfidf", tf), ("hdc+idf", hdc), ("dense", dense))}
    print(f"\n== {name} (2) typo rate {p}: retrieval R@1", {k: round(v["r1"], 3) for k, v in r.items()})

    # explanation: pairs where BOTH hdc and dense rank the true match first
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    rng = np.random.default_rng(seed)
    cand = [i for i, g in truth.items() if int(np.argmax(hdc[i])) in g and int(np.argmax(dense[i])) in g]
    rng.shuffle(cand)
    prec_h, prec_d, n_ok = [], [], 0
    t_h = t_d = 0.0
    for i in cand[:n_pairs]:
        j = int(np.argmax(hdc[i]))
        gold = {t for (_, t) in (lfacts[i] & rfacts[j])}  # shared tokens in the UNPERTURBED pair
        if not gold:
            continue
        # HDC: exact per-fact contribution to the dot product with the right record bundle
        t0 = time.perf_counter()
        contrib = {}
        for role, tok in lfacts[i]:
            contrib[tok] = max(contrib.get(tok, -1e9), float(w[(role, tok)] * (cb.fact(role, tok).astype(np.float32) @ Rh[j])))
        t_h += time.perf_counter() - t0
        prec_h.append(top3_precision(contrib, gold))
        # Dense: leave-one-token-out occlusion on the left text
        t0 = time.perf_counter()
        toks = sorted({t for (_, t) in lfacts[i]})
        words = TOKEN.findall(ltext[i])
        variants = []
        for t in toks:
            variants.append(" ".join(x for x in words if x.lower() != t))
        ev_ = np.array(list(emb.embed(variants)), dtype=np.float32)
        ev_ /= np.linalg.norm(ev_, axis=1, keepdims=True)
        base = float(le[i] @ re_p[j])
        drop = {t: base - float(ev_[k] @ re_p[j]) for k, t in enumerate(toks)}
        t_d += time.perf_counter() - t0
        prec_d.append(top3_precision(drop, gold))
        n_ok += 1
    print(f"   explanation top-3 precision vs unperturbed shared tokens ({n_ok} pairs): "
          f"HDC exact decomposition {np.mean(prec_h):.3f} ({t_h/n_ok*1000:.1f} ms/pair), "
          f"dense occlusion {np.mean(prec_d):.3f} ({t_d/n_ok*1000:.0f} ms/pair)")


if __name__ == "__main__":
    names = sys.argv[1:] or ["Abt-Buy"]
    for n in names:
        part1(n)
        for p in (0.0, 0.15, 0.3):
            part2(n, p)
