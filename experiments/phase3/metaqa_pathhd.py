"""MetaQA: PathHD-style compositional relation-path scoring versus whole-path classification (open item 1; CC BY 3.0, read in place).

Question: can a hypervector memory predict a relation path it never saw as a whole in training? Whole-path classifiers cannot, by
construction. The non-commutative formulation scores a candidate path c = (s_1..s_h) (steps are (relation, direction) pairs) as
    score(q, c) = sum_i cos(q, M[i][s_i])        M[i][s] = normalised sum of training-question vectors whose i-th step is s
i.e. the path hypervector is the position-bound bundle sum_i rho^i(s_i), and the question is matched against each position's memory (the order
of steps is carried by the position index, so (a,b) and (b,a) differ). Candidates are every question type of that hop count in the dataset
(the schema's composable paths), so held-out types ARE candidates (zero-shot over paths, not over steps).
Protocol: for each hop count, hold out 30% of the question types (3 random draws); train on questions of the other types only (masked topic
mention, hypervector n-gram text encoder as in metaqa_relpred.py, D=4096); test on questions of seen types and of held-out types.
Systems: pathhd (above); tfidf_pos (same per-position factorisation with a TF-IDF + logistic regression classifier per position, product of
probabilities over candidates); whole_hdc (whole-path class memory, restricted to seen types, so held-out accuracy is 0 by construction).
Metric: path accuracy over all candidates. Vanilla (template) questions only; topic entity is given.
"""
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import metaqa_eval as mq
from metaqa_relpred import HdcText, mask, read

DIM = 4096


def steps_of(qtype):
    return tuple(mq.path_of(qtype))


def main():
    t0 = time.perf_counter()
    ntrain = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    ntest = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rng = np.random.default_rng(0)
    for hop in (2, 3):
        trq, trt = read(hop, "train", "vanilla")
        teq, tet = read(hop, "test", "vanilla")
        types = sorted(set(trt) | set(tet))
        cand = [steps_of(t) for t in types]
        itr = rng.choice(len(trq), ntrain * 3, replace=False)
        ite = rng.choice(len(teq), ntest, replace=False)
        Xte_all = [mask(teq[i][0])[0] for i in ite]
        yte_all = np.array([tet[i] for i in ite])
        agg = {k: [] for k in ("pathhd/seen", "pathhd/held", "tfidf_pos/seen", "tfidf_pos/held", "whole_hdc/seen", "whole_hdc/held")}
        for draw in range(3):
            held = set(rng.choice(types, size=max(1, round(0.3 * len(types))), replace=False))
            keep = [i for i in itr if trt[i] not in held][:ntrain]
            Xtr = [mask(trq[i][0])[0] for i in keep]
            ytr = [trt[i] for i in keep]
            hd = HdcText(DIM)
            hd.fit_idf(Xtr)
            Htr, Hte = hd.encode(Xtr), hd.encode(Xte_all)
            # per-position memories
            mem = []
            for p in range(hop):
                m = {}
                for h, t in zip(Htr, ytr):
                    s = steps_of(t)[p]
                    m[s] = m.get(s, 0) + h
                mem.append({s: v / np.linalg.norm(v) for s, v in m.items()})
            sc = np.zeros((len(Xte_all), len(cand)), dtype=np.float32)
            for ci, c in enumerate(cand):
                for p in range(hop):
                    sc[:, ci] += Hte @ mem[p][c[p]] if c[p] in mem[p] else -1.0
            pred_pathhd = np.array(types)[sc.argmax(axis=1)]
            # per-position TF-IDF logistic regression, product of probabilities
            tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(Xtr)
            Ttr, Tte = tf.transform(Xtr), tf.transform(Xte_all)
            logp = np.zeros((len(Xte_all), len(cand)), dtype=np.float32)
            for p in range(hop):
                ys = [steps_of(t)[p] for t in ytr]
                labs = sorted(set(ys))
                clf = LogisticRegression(max_iter=1000, C=10).fit(Ttr, [labs.index(s) for s in ys])
                lp = np.log(np.clip(clf.predict_proba(Tte), 1e-9, 1))
                for ci, c in enumerate(cand):
                    logp[:, ci] += lp[:, labs.index(c[p])] if c[p] in labs else -30.0
            pred_tf = np.array(types)[logp.argmax(axis=1)]
            # whole-path class memory over seen types only
            seen_types = sorted(set(ytr))
            W = np.stack([sum(h for h, t in zip(Htr, ytr) if t == s) for s in seen_types])
            W /= np.linalg.norm(W, axis=1, keepdims=True)
            pred_whole = np.array(seen_types)[(Hte @ W.T).argmax(axis=1)]
            is_held = np.array([t in held for t in yte_all])
            for name, pr in (("pathhd", pred_pathhd), ("tfidf_pos", pred_tf), ("whole_hdc", pred_whole)):
                ok = pr == yte_all
                agg[f"{name}/seen"].append(ok[~is_held].mean())
                if is_held.any():
                    agg[f"{name}/held"].append(ok[is_held].mean())
            print(f"  {hop}-hop draw {draw}: held out {len(held)} of {len(types)} types ({time.perf_counter()-t0:.0f}s)", flush=True)
        print(f"{hop}-hop ({len(types)} types, {ntrain} train, {ntest} test, 3 draws)")
        for k, v in agg.items():
            print(f"   {k:<16} path accuracy {np.mean(v):.3f}  (sd {np.std(v):.3f})")


if __name__ == "__main__":
    main()
