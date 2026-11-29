"""Explanation faithfulness with deletion curves and baselines (Leipzig Abt-Buy, CC BY 4.0).

Replaces the earlier top-3-precision proxy, which rewarded exact token overlap. For correctly matched (query, record) pairs we rank
the query's tokens by four attribution methods and delete the top-k (k = 1..5) from the query, then measure how much the model's
match score DROPS (a faithful attribution should point at tokens whose removal hurts the score most):
  hdc_exact     exact per-fact contribution to the dot product with the matched record's IDF-weighted bundle (the hypervector decomposition)
  dense_occl    leave-one-token-out occlusion of the dense model (re-embeds the text once per token)
  idf_overlap   lexical baseline: tokens that also occur in the matched record, ranked by IDF
  random        random token order (mean over 5 permutations): the null baseline
Each deletion curve is scored under BOTH models (the hypervector cosine and the dense cosine), so no method is judged only by its
own scorer. AOPC = mean over k of the score drop; also reported as a multiple of the random baseline (normalised AOPC style). Query
tokens are deleted from the text (dense) or from the fact set (hypervector), so the dense model sees edited text; the usual
out-of-distribution caveat for deletion metrics applies, which is why the random baseline is included.
"""
import re
import sys

import numpy as np
SEED = int(__import__("os").environ.get("SEED", "0"))  # repeat runs: SEED=0..4

import er_eval as ev
import er_hybrid as hy

TOKEN = re.compile(r"\w+")
K = 5
DIM = 4096


def main(name="Abt-Buy", n_pairs=150):
    lfacts, rfacts, truth, ltext, rtext = ev.load(name)
    w = hy.idf_weights(lfacts, rfacts)
    cb = ev.MapCodebook(DIM, SEED)
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    def embed(texts):
        x = np.array(list(emb.embed(texts)), dtype=np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def hdc_vec(facts):
        v = np.zeros(DIM, dtype=np.float32)
        for role, tok in facts:
            v += w.get((role, tok), 1.0) * cb.fact(role, tok)
        return v

    R_vec = [hdc_vec(f) for f in rfacts]
    Rn = [v / max(np.linalg.norm(v), 1e-9) for v in R_vec]
    right_emb = embed(rtext)

    # pairs where both models rank the true match first (so there is a score to destroy)
    dense_all = embed(ltext) @ right_emb.T
    rng = np.random.default_rng(SEED)
    cand = list(truth.keys())
    rng.shuffle(cand)
    used = []
    for i in cand:
        j = int(np.argmax(dense_all[i]))
        if j in truth[i]:  # the dense model ranks the true match first
            used.append((i, j))
        if len(used) >= n_pairs:
            break

    methods = ["hdc_exact", "dense_occl", "idf_overlap", "random"]
    drops = {(m, s): [[] for _ in range(K)] for m in methods for s in ("hdc", "dense")}
    orc = {"hdc": [[] for _ in range(K)], "dense": [[] for _ in range(K)]}
    for i, j in used:
        facts = sorted(lfacts[i])  # (role, token) facts of the query
        tokens = sorted({t for _, t in facts})
        words = TOKEN.findall(ltext[i])
        base_h = float(hdc_vec(lfacts[i]) @ Rn[j]) / max(np.linalg.norm(hdc_vec(lfacts[i])), 1e-9)
        base_d = float(embed([ltext[i]])[0] @ right_emb[j])

        # attributions (token -> score), larger = more important
        attr = {}
        attr["hdc_exact"] = {}
        for role, tok in facts:
            c = float(w[(role, tok)] * (cb.fact(role, tok) @ R_vec[j]))
            attr["hdc_exact"][tok] = max(attr["hdc_exact"].get(tok, -1e18), c)
        variants = [" ".join(x for x in words if x.lower() != t) for t in tokens]
        ev_ = embed(variants)
        attr["dense_occl"] = {t: base_d - float(ev_[k] @ right_emb[j]) for k, t in enumerate(tokens)}
        shared = {t for _, t in rfacts[j]}
        attr["idf_overlap"] = {t: (max(w[(r, t)] for r, tt in facts if tt == t) if t in shared else 0.0) for t in tokens}
        rng_i = np.random.default_rng(i + 1000 * SEED)
        orders = {m: sorted(attr[m], key=attr[m].get, reverse=True) for m in ("hdc_exact", "dense_occl", "idf_overlap")}
        random_orders = [list(rng_i.permutation(tokens)) for _ in range(5)]

        def score_after(deleted):
            keep = [(r, t) for r, t in facts if t not in deleted]
            v = hdc_vec(keep)
            sh = float(v @ Rn[j]) / max(np.linalg.norm(v), 1e-9) if keep else 0.0
            txt = " ".join(x for x in words if x.lower() not in deleted)
            sd = float(embed([txt])[0] @ right_emb[j]) if txt else 0.0
            return sh, sd

        # greedy oracle per scorer: at each step delete the token whose removal lowers THAT scorer's score the most (an upper bound)
        for sname, idx in (("hdc", 0), ("dense", 1)):
            gone, base = [], (base_h if idx == 0 else base_d)
            for k in range(1, K + 1):
                rest = [t for t in tokens if t not in gone]
                if not rest:
                    orc[sname][k - 1].append(orc[sname][k - 2][-1] if k > 1 else 0.0)
                    continue
                best = min(rest, key=lambda t: score_after(set(gone) | {t})[idx])
                gone.append(best)
                orc[sname][k - 1].append(base - score_after(set(gone))[idx])
        for m in methods:
            ords = random_orders if m == "random" else [orders[m]]
            for k in range(1, K + 1):
                dh, dd = [], []
                for o in ords:
                    sh, sd = score_after(set(o[:k]))
                    dh.append(base_h - sh)
                    dd.append(base_d - sd)
                drops[(m, "hdc")][k - 1].append(np.mean(dh))
                drops[(m, "dense")][k - 1].append(np.mean(dd))
    print(f"\n{name}: {len(used)} pairs where the dense model ranks the true match first; deleting the top-k query tokens, k = 1..{K}")
    print("AOPC = mean score drop over k=1..5 (higher = the deleted tokens mattered more); 'x random' = AOPC divided by the random baseline's")
    for s in ("hdc", "dense"):
        rnd = np.mean([np.mean(drops[("random", s)][k]) for k in range(K)])
        orc_a = np.mean([np.mean(orc[s][k]) for k in range(K)])
        print(f"\n  scored by the {s} model (base score drops, mean over pairs):")
        for m in methods:
            a = np.mean([np.mean(drops[(m, s)][k]) for k in range(K)])
            per_k = " ".join(f"{np.mean(drops[(m, s)][k]):.3f}" for k in range(K))
            print(f"    {m:<12} AOPC {a:.4f}  ({a / rnd:4.1f}x random)   normalised (m-rand)/(oracle-rand) {(a - rnd) / (orc_a - rnd):.2f}   per k: {per_k}")
        print(f"    {'greedy oracle':<12} AOPC {orc_a:.4f}  ({orc_a / rnd:4.1f}x random)   per k: " + " ".join(f"{np.mean(orc[s][k]):.3f}" for k in range(K)))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["Abt-Buy"]))
