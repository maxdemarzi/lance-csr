"""Entity resolution: rank fusion and cross-encoder re-ranking versus our random-projection hybrid (Leipzig data, CC BY 4.0).

Retrievers (left record -> ranked right records), 3 codebook seeds where hypervectors are involved:
  dense          bge-small cosine
  tfidf          word TF-IDF
  hdc_idf        IDF-weighted role-bound token bundle (MAP, D=4096)
  hybrid_proj    hdc_idf + 2 x randomly projected dense embedding (the earlier hybrid)
  rrf(a, b)      reciprocal rank fusion of two rankings, 1/(60 + rank)
  rerank(K)      take the top-K of hybrid_proj, re-score the K pairs with a cross-encoder (ms-marco MiniLM via fastembed) and re-sort
All numbers are recall@1 / MRR over the matched left records. The cross-encoder is a general passage re-ranker, not trained on
product or citation matching, and it only sees the concatenated text fields.
"""
import sys

import numpy as np

import er_eval as ev
import er_hybrid as hy


def ranks_matrix(sim):
    order = np.argsort(-sim, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(sim.shape[0])[:, None]
    ranks[rows, order] = np.arange(sim.shape[1])[None, :]
    return ranks


def rrf(*sims, k=60):
    return sum(1.0 / (k + ranks_matrix(s) + 1) for s in sims)


def metrics(sim, truth):
    return ev.summarize(ev.ranks_from_sim(sim, truth))


def main(name):
    lfacts, rfacts, truth, ltext, rtext = ev.load(name)
    le, re_ = hy.embed(ltext), hy.embed(rtext)
    dense = le @ re_.T
    tfidf = ev.tfidf_sim(lfacts, rfacts)
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    ce = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
    print(f"\n== {name}: {len(lfacts)} left, {len(rfacts)} right, {len(truth)} matched")
    rows = {}

    def add(label, sim):
        m = metrics(sim, truth)
        rows.setdefault(label, []).append((m["r1"], m["mrr"]))

    add("dense", dense)
    add("tfidf", tfidf)
    rows["dense"] *= 3
    rows["tfidf"] *= 3
    for seed in (0, 1, 2):
        hdc = ev.hdc_idf_sim(lfacts, rfacts, 4096, seed)
        hyb = hy.hybrid_sim(lfacts, rfacts, le, re_, 4096, seed, 2.0)
        add("hdc_idf", hdc)
        add("hybrid_proj (beta 2)", hyb)
        add("rrf(hdc_idf, dense)", rrf(hdc, dense))
        add("rrf(tfidf, dense)", rrf(tfidf, dense))
        add("rrf(hdc_idf, tfidf, dense)", rrf(hdc, tfidf, dense))
        if seed == 0:  # cross-encoder rerank of the hybrid top-10 (deterministic given the hybrid; run once)
            for K in (10,):
                rer = np.full_like(hyb, -1e9)
                top = np.argsort(-hyb, axis=1)[:, :K]
                todo = [(i, j) for i in truth for j in top[i]]
                scores = np.array(list(ce.rerank_pairs([(ltext[i], rtext[j]) for i, j in todo])), dtype=np.float32) if hasattr(ce, "rerank_pairs") else None
                if scores is None:
                    scores = np.array([next(iter(ce.rerank(ltext[i], [rtext[j]]))) for i, j in todo], dtype=np.float32)
                for (i, j), s in zip(todo, scores):
                    rer[i, j] = s
                m = metrics(rer, {i: truth[i] for i in truth})
                rows["rerank(K=10) of hybrid_proj"] = [(m["r1"], m["mrr"])]
    print(f"{'method':<34} {'R@1':>7} {'MRR':>7}")
    for k, v in rows.items():
        a = np.array(v)
        print(f"{k:<34} {a[:,0].mean():>7.4f} {a[:,1].mean():>7.4f}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["Abt-Buy", "DBLP-ACM"]:
        main(n)
