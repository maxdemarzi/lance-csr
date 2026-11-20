"""MetaQA: typo-robust entity linking in front of exact multi-hop traversal (MetaQA, CC BY 3.0; read in place from METAQA_DIR).

The topic-entity mention in each test question is corrupted with character typos (each character is replaced by a random letter or
swapped with its neighbour with probability p), then linked to a knowledge-base entity by:
  exact    : case-insensitive string lookup (fails whenever the mention is not an exact name)
  tfidf    : character-trigram TF-IDF cosine over all entity names (sklearn)
  hdc      : the same trigram facts as a hypervector sketch (MAP, D=4096, IDF-weighted sum of hashed trigram vectors), cosine
Each linker is run unconstrained and TYPE-CONSTRAINED (candidates limited to entities of the type the oracle relation path starts
from, e.g. 'actor' for 'actor_to_movie_to_director'; the type comes from the question-type annotation, as in metaqa_eval.py).
Reported per hop count and p: linking accuracy (top-1 equals the true topic entity) and end-to-end answer F1 / exact-match after
exact traversal from the linked entity, against the real gold answers (traversal drops the topic entity at every step).
"""
import os
import sys
import time
import hashlib

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

import metaqa_eval as mq
SEED = int(__import__("os").environ.get("SEED", "0"))  # repeat runs: SEED=0..4

DIM = 4096
LETTERS = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def typo(name, p, rng):
    chars = list(name)
    i = 0
    while i < len(chars):
        if chars[i] != " " and rng.random() < p:
            if rng.random() < 0.5 and i + 1 < len(chars) and chars[i + 1] != " ":
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
                i += 1
            else:
                chars[i] = str(rng.choice(LETTERS))
        i += 1
    return "".join(chars)


def entity_types(triples):
    t = {}
    role = {"starred_actors": "actor", "directed_by": "director", "written_by": "writer", "has_tags": "tags", "has_tags2": "tag"}
    for s, r, o in triples:
        t.setdefault(s, set()).add("movie")
        if r in role:
            t.setdefault(o, set()).add(role[r])
            if r == "has_tags":
                t[o].add("tag")
        if r == "release_year":
            t.setdefault(o, set()).add("year")
        if r == "has_genre":
            t.setdefault(o, set()).add("genre")
        if r == "in_language":
            t.setdefault(o, set()).add("language")
    return t


def trigrams(name):
    s = f"  {name.lower()} "
    return {s[i : i + 3] for i in range(len(s) - 2)}


class HdcNames:
    def __init__(self, names, dim=DIM, seed=0):
        grams = [trigrams(n) for n in names]
        vocab = {}
        for g in grams:
            for x in g:
                vocab.setdefault(x, len(vocab))
        rows, cols = [], []
        for i, g in enumerate(grams):
            for x in g:
                rows.append(i)
                cols.append(vocab[x])
        df = np.bincount(cols, minlength=len(vocab)).astype(np.float64)
        self.idf = np.log((len(names) + 1) / (df + 1)) + 1
        self.vocab, self.dim = vocab, dim
        rng = np.random.default_rng(seed)
        self.V = (rng.integers(0, 2, (len(vocab), dim), dtype=np.int8) * 2 - 1).astype(np.float32)
        S = sparse.csr_matrix((self.idf[cols].astype(np.float32), (rows, cols)), shape=(len(names), len(vocab)))
        self.N = np.asarray(S @ self.V, dtype=np.float32)
        self.N /= np.maximum(np.linalg.norm(self.N, axis=1, keepdims=True), 1e-9)
        # grams unseen at build time still contribute random noise vectors; seeded by content
        self._rng_seed = seed

    def encode(self, mention):
        v = np.zeros(self.dim, dtype=np.float32)
        for g in trigrams(mention):
            j = self.vocab.get(g)
            if j is not None:
                v += self.idf[j] * self.V[j]
        n = np.linalg.norm(v)
        return v / n if n else v

    def link(self, mention, allowed):
        s = self.N[allowed] @ self.encode(mention)
        return allowed[int(np.argmax(s))]


def main():
    t0 = time.perf_counter()
    triples, ents, rels = mq.load_kb()
    ex = mq.Exact(triples)
    types = entity_types(triples)
    names = [None] * len(ents)
    for k, v in ents.items():
        names[v] = k
    lower = {}
    for i, n in enumerate(names):
        lower.setdefault(n.lower(), []).append(i)
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True, sublinear_tf=False)
    T = tf.fit_transform(names)
    hd = HdcNames(names)
    by_type = {}
    for i, n in enumerate(names):
        for ty in types.get(n, set()):
            by_type.setdefault(ty, []).append(i)
    by_type = {k: np.array(v) for k, v in by_type.items()}
    all_ids = np.arange(len(names))
    print(f"{len(names):,} entity names; linkers built in {time.perf_counter()-t0:.0f}s", flush=True)

    nq = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(SEED)
    for hop in (1, 2, 3):
        qs = mq.load_questions(hop, nq, seed=hop + 100 * SEED)
        # first entity type of each question comes from the qtype file (re-read here to keep the topic type)
        qt_all = [l.split()[0] for l in open(mq.ROOT / f"{hop}-hop" / "qa_test_qtype.txt", encoding="utf-8")]
        rng_idx = np.random.default_rng(hop + 100 * SEED).choice(len(qt_all), size=min(nq, len(qt_all)), replace=False)
        first_type = [qt_all[i].split("_to_")[0] for i in rng_idx]
        print(f"\n{hop}-hop ({len(qs)} questions): link accuracy / answer F1 / answer exact-match", flush=True)
        for p in (0.0, 0.05, 0.1, 0.2):
            row = {}
            for (topic, path, gold), ft in zip(qs, first_type):
                mention = typo(topic, p, rng) if p > 0 else topic
                allowed_t = by_type.get(ft, all_ids)
                cands = {
                    "exact": lambda: (lower.get(mention.lower()) or [None])[0],
                    "tfidf": lambda: int(np.argmax((T @ tf.transform([mention]).T).toarray().ravel())),
                    "hdc": lambda: hd.link(mention, all_ids),
                    "tfidf+type": lambda: int(allowed_t[int(np.argmax((T[allowed_t] @ tf.transform([mention]).T).toarray().ravel()))]),
                    "hdc+type": lambda: hd.link(mention, allowed_t),
                }
                for name, f in cands.items():
                    i = f()
                    ok = i is not None and names[i] == topic
                    ans = ex.answer(names[i], path) if i is not None else set()
                    m = mq.f1(ans, gold)
                    row.setdefault(name, []).append((ok, m[0], m[3]))
            line = f"  p={p:<4} " + "  ".join(f"{k}: {np.mean([a for a,_,_ in v]):.2f}/{np.mean([b for _,b,_ in v]):.2f}/{np.mean([c for _,_,c in v]):.2f}" for k, v in row.items())
            print(line, flush=True)


if __name__ == "__main__":
    main()
