"""MetaQA multi-hop retrieval with a hypervector graph memory (MetaQA: Zhang et al., AAAI 2018; CC BY 3.0, built on MovieQA).

Task: for a question with a topic entity and a known relation path (taken from the *_qtype.txt annotation, i.e. an ORACLE path:
no question parsing is evaluated), return the answer entity set. Data is read in place from METAQA_DIR (default
C:/Users/maxde/Downloads/MetaQA); nothing is copied into the repository.

Methods
  exact      : set traversal over the triple store (the ceiling; it should reproduce the gold answers if parsing is right)
  hdc        : pure hypervector graph memory. M[e] = sum over outgoing and reverse edges (r, o) of  rel_r * ent_o  (MAP, bipolar).
               One hop = sum the memories of the current entity set, unbind the relation, score every entity by dot / D, keep
               entities above tau = 0.5. Multi-hop = repeat on the kept set. No exact adjacency is consulted.
  hdc+verify : the same but with a permissive threshold (0.25) and each candidate then checked against the exact adjacency of
               the current set, i.e. the hypervector memory only proposes and the graph disposes.
Metrics per hop count: mean answer-set F1, precision, recall and exact-set-match rate over a sample of test questions.
"""
import collections
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(os.environ.get("METAQA_DIR", "C:/Users/maxde/Downloads/MetaQA"))
REL_OF = {  # entity type -> (relation, direction when going FROM movie to this type)
    "actor": "starred_actors", "director": "directed_by", "writer": "written_by", "year": "release_year",
    "genre": "has_genre", "tags": "has_tags", "tag": "has_tags", "language": "in_language",
    "imdbrating": "has_imdb_rating", "imdbvotes": "has_imdb_votes",
}


def load_kb():
    triples = [l.rstrip("\n").split("|") for l in open(ROOT / "kb.txt", encoding="utf-8")]
    ents = {}
    for s, r, o in triples:
        for e in (s, o):
            ents.setdefault(e, len(ents))
    rels = sorted({r for _, r, _ in triples})
    return triples, ents, rels


def path_of(qtype):
    """'actor_to_movie_to_director' -> [(relation, reverse?), ...]"""
    types = qtype.split("_to_")
    steps = []
    for a, b in zip(types[:-1], types[1:]):
        if a == "movie":
            steps.append((REL_OF[b], False))
        else:
            steps.append((REL_OF[a], True))
    return steps


def load_questions(hop, n, seed):
    qs = [l.rstrip("\n").split("\t") for l in open(ROOT / f"{hop}-hop" / "vanilla" / "qa_test.txt", encoding="utf-8")]
    qt = [l.split()[0] for l in open(ROOT / f"{hop}-hop" / "qa_test_qtype.txt", encoding="utf-8")]
    assert len(qs) == len(qt)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(qs), size=min(n, len(qs)), replace=False)
    out = []
    for i in idx:
        text, ans = qs[i]
        topic = text[text.index("[") + 1 : text.index("]")]
        out.append((topic, path_of(qt[i]), set(ans.split("|"))))
    return out


def f1(pred, gold):
    tp = len(pred & gold)
    p, r = tp / max(len(pred), 1), tp / max(len(gold), 1)
    return (2 * p * r / (p + r) if p + r else 0.0), p, r, float(pred == gold)


class Exact:
    def __init__(self, triples):
        self.fwd = collections.defaultdict(lambda: collections.defaultdict(set))
        self.rev = collections.defaultdict(lambda: collections.defaultdict(set))
        for s, r, o in triples:
            self.fwd[r][s].add(o)
            self.rev[r][o].add(s)

    def step(self, ents, rel, reverse):
        table = self.rev[rel] if reverse else self.fwd[rel]
        out = set()
        for e in ents:
            out |= table.get(e, set())
        return out

    def answer(self, topic, path):
        cur = {topic}
        for rel, rev in path:
            cur = self.step(cur, rel, rev) - {topic}  # MetaQA gold answers never contain the topic entity (verified)
        return cur


class HdcMemory:
    def __init__(self, triples, ents, rels, dim, seed=0):
        self.dim, self.ents = dim, ents
        self.names = [None] * len(ents)
        for k, v in ents.items():
            self.names[v] = k
        rng = np.random.default_rng(seed)
        n = len(ents)
        self.E = (rng.integers(0, 2, (n, dim), dtype=np.int8) * 2 - 1).astype(np.float32)
        self.rel_ids = {(r, rev): i for i, (r, rev) in enumerate((r, rev) for r in rels for rev in (False, True))}
        self.Rv = (rng.integers(0, 2, (len(self.rel_ids), dim), dtype=np.int8) * 2 - 1).astype(np.float32)
        # M = sum over relation-directions of  Rv[rd] * (A_rd @ E)  where A_rd[s, o] = 1 for edges (s, rd, o)
        idx = collections.defaultdict(lambda: ([], []))
        for s, r, o in triples:
            si, oi = ents[s], ents[o]
            idx[(r, False)][0].append(si); idx[(r, False)][1].append(oi)
            idx[(r, True)][0].append(oi); idx[(r, True)][1].append(si)
        self.M = np.zeros((n, dim), dtype=np.float32)
        for key, (rows, cols) in idx.items():
            A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
            A.data[:] = 1.0
            self.M += self.Rv[self.rel_ids[key]][None, :] * (A @ self.E)

    def hop(self, ent_ids, rel, rev, tau):
        q = self.M[ent_ids].sum(axis=0) * self.Rv[self.rel_ids[(rel, rev)]]
        scores = (self.E @ q) / self.dim
        return np.flatnonzero(scores > tau), scores

    def answer(self, topic, path, tau=0.5, exact=None):
        cur = np.array([self.ents[topic]]) if topic in self.ents else np.array([], dtype=int)
        for rel, rev in path:
            if len(cur) == 0:
                break
            cand, _ = self.hop(cur, rel, rev, tau)
            cand = cand[cand != self.ents[topic]]  # same rule as the exact traversal
            if exact is not None:  # verify candidates against the exact adjacency of the current set
                truth = exact.step({self.names[i] for i in cur}, rel, rev) - {topic}
                cand = np.array([i for i in cand if self.names[i] in truth], dtype=int)
            cur = cand
        return {self.names[i] for i in cur}


def main():
    t0 = time.perf_counter()
    triples, ents, rels = load_kb()
    ex = Exact(triples)
    print(f"{len(triples):,} triples, {len(ents):,} entities, {len(rels)} relations", flush=True)
    dims = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1024, 4096]
    nq = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    qsets = {h: load_questions(h, nq, seed=h) for h in (1, 2, 3)}

    print("\nexact traversal vs the gold answers (sanity check of path parsing):")
    for h, qs in qsets.items():
        m = np.array([f1(ex.answer(t, p), g) for t, p, g in qs])
        print(f"  {h}-hop: F1 {m[:,0].mean():.3f}, exact-set-match {m[:,3].mean():.3f}  ({len(qs)} questions)", flush=True)

    for dim in dims:
        mem = HdcMemory(triples, ents, rels, dim)
        print(f"\nD = {dim} (memory built in {time.perf_counter()-t0:.0f}s total)", flush=True)
        for h, qs in qsets.items():
            n_use = qs if dim <= 4096 else qs[: max(100, len(qs) // 3)]
            res = {"hdc": [], "hdc+verify": []}
            for t, p, g in n_use:
                gold = g  # the real MetaQA gold answers
                res["hdc"].append(f1(mem.answer(t, p, 0.5), gold))
                res["hdc+verify"].append(f1(mem.answer(t, p, 0.25, exact=ex), gold))
            for k, v in res.items():
                a = np.array(v)
                print(f"  {h}-hop {k:<11} F1 {a[:,0].mean():.3f}  P {a[:,1].mean():.3f}  R {a[:,2].mean():.3f}  exact-match {a[:,3].mean():.3f}  ({len(n_use)} q)", flush=True)
        del mem


if __name__ == "__main__":
    main()
