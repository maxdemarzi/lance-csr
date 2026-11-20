"""MetaQA: predict the relation path from the question text, then answer by exact traversal (CC BY 3.0, read in place).

Closes the "oracle path" caveat of metaqa_eval.py / metaqa_link.py: the question-type label (e.g. actor_to_movie_to_director) is now
PREDICTED from the question with the topic mention masked, and the predicted path drives exact traversal from the (known) topic entity.
Classifiers (trained on a subsample of the vanilla training questions, tested on vanilla test questions AND on the NTM-paraphrased
test questions of the same items, i.e. a robustness check):
  tfidf_lr      TF-IDF over word 1-2 grams + logistic regression
  hdc_proto     hypervector n-gram encoder (MAP, D=4096: IDF-weighted sum of hashed word-unigram and bigram vectors, bigram bound with
                the permuted left word) + class memory = sum of training vectors, cosine (the native HDC readout)
  hdc_retrain   the same class memory refined with OnlineHD-style similarity-weighted retraining (misclassified samples only)
  dense_lr      bge-small sentence embeddings + logistic regression
Reported per hop count: question-type accuracy and end-to-end answer F1 / exact match versus the real gold answers. Topic mention is the
bracketed span (given), so only relation-path prediction is evaluated, not entity linking.
"""
import hashlib
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import metaqa_eval as mq
SEED = int(__import__("os").environ.get("SEED", "0"))  # repeat runs: SEED=0..4

DIM = 4096


def read(hop, split, variant):
    qs = [l.rstrip("\n").split("\t") for l in open(mq.ROOT / f"{hop}-hop" / variant / f"qa_{split}.txt", encoding="utf-8")]
    qt = [l.split()[0] for l in open(mq.ROOT / f"{hop}-hop" / f"qa_{split}_qtype.txt", encoding="utf-8")]
    assert len(qs) == len(qt)
    return qs, qt


def mask(text):
    i, j = text.index("["), text.index("]")
    return text[:i] + "ENT" + text[j + 1 :], text[i + 1 : j]


class HdcText:
    def __init__(self, dim, seed=0):
        self.dim, self.seed, self.cache = dim, seed, {}

    def sym(self, token):
        if token not in self.cache:
            h = hashlib.sha256(f"{self.seed}|{token}".encode()).digest()
            self.cache[token] = (np.random.default_rng(int.from_bytes(h[:8], "little")).integers(0, 2, self.dim, dtype=np.int8) * 2 - 1).astype(np.float32)
        return self.cache[token]

    def facts(self, text):
        w = text.lower().replace("?", " ").split()
        out = list(w)
        out += [f"{a}_{b}" for a, b in zip(w[:-1], w[1:])]
        return out

    def fit_idf(self, texts):
        from collections import Counter

        df = Counter()
        for t in texts:
            df.update(set(self.facts(t)))
        n = len(texts)
        self.idf = {k: np.log((n + 1) / (c + 1)) + 1 for k, c in df.items()}

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self.facts(t):
                out[i] += self.idf.get(f, 1.0) * self.sym(f)
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


def proto_fit(H, y, classes):
    return np.stack([H[y == c].sum(axis=0) for c in classes])


def retrain(W, H, y, classes, epochs=10, lr=0.05):
    cidx = {c: i for i, c in enumerate(classes)}
    yi = np.array([cidx[c] for c in y])
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9)
    for _ in range(epochs):
        wrong = 0
        for k in np.random.default_rng(0).permutation(len(H)):
            s = Wn @ H[k]
            p = int(np.argmax(s))
            if p != yi[k]:
                wrong += 1
                Wn[yi[k]] += lr * (1 - s[yi[k]]) * H[k]
                Wn[p] -= lr * (1 - s[p]) * H[k]
                Wn[yi[k]] /= max(np.linalg.norm(Wn[yi[k]]), 1e-9)
                Wn[p] /= max(np.linalg.norm(Wn[p]), 1e-9)
        if wrong == 0:
            break
    return Wn


def main():
    t0 = time.perf_counter()
    triples, ents, rels = mq.load_kb()
    ex = mq.Exact(triples)
    ntrain = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    ntest = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    from fastembed import TextEmbedding

    emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    rng = np.random.default_rng(SEED)
    for hop in (1, 2, 3):
        trq, trt = read(hop, "train", "vanilla")
        teq, tet = read(hop, "test", "vanilla")
        ntq, _ = read(hop, "test", "ntm")
        itr = rng.choice(len(trq), ntrain, replace=False)
        ite = rng.choice(len(teq), ntest, replace=False)
        Xtr = [mask(trq[i][0])[0] for i in itr]
        ytr = np.array([trt[i] for i in itr])
        classes = sorted(set(ytr))
        sets = {
            "vanilla": ([mask(teq[i][0])[0] for i in ite], [mask(teq[i][0])[1] for i in ite], [set(teq[i][1].split("|")) for i in ite], np.array([tet[i] for i in ite])),
            "ntm": ([mask(ntq[i][0])[0] for i in ite], [mask(teq[i][0])[1] for i in ite], [set(teq[i][1].split("|")) for i in ite], np.array([tet[i] for i in ite])),
        }
        # models
        tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(Xtr)
        lr = LogisticRegression(max_iter=1000, C=10).fit(tf.transform(Xtr), ytr)
        hd = HdcText(DIM, SEED)
        hd.fit_idf(Xtr)
        Htr = hd.encode(Xtr)
        W0 = proto_fit(Htr, ytr, classes)
        W1 = retrain(W0, Htr, ytr, classes)
        Etr = np.array(list(emb.embed(Xtr)), dtype=np.float32)
        lrd = LogisticRegression(max_iter=1000, C=10).fit(Etr, ytr)
        print(f"\n{hop}-hop: {len(classes)} question types, {ntrain} train, {ntest} test questions ({time.perf_counter()-t0:.0f}s)", flush=True)
        for name, (X, topics, golds, yt) in sets.items():
            preds = {
                "tfidf_lr": lr.predict(tf.transform(X)),
                "hdc_proto": np.array(classes)[np.argmax(hd.encode(X) @ (W0 / np.linalg.norm(W0, axis=1, keepdims=True)).T, axis=1)],
                "hdc_retrain": np.array(classes)[np.argmax(hd.encode(X) @ W1.T, axis=1)],
                "dense_lr": lrd.predict(np.array(list(emb.embed(X)), dtype=np.float32)),
            }
            line = []
            for m, pr in preds.items():
                acc = float(np.mean(pr == yt))
                f1s, ems = [], []
                for q, t, g in zip(pr, topics, golds):
                    ans = ex.answer(t, mq.path_of(q)) if t in ents else set()
                    r = mq.f1(ans, g)
                    f1s.append(r[0])
                    ems.append(r[3])
                line.append(f"{m}: type acc {acc:.3f}, answer F1 {np.mean(f1s):.3f} / EM {np.mean(ems):.3f}")
            print(f"  {name:<8} " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
