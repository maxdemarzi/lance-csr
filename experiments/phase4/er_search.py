"""Entity-resolution head-to-head, step 2 of 2: candidate generation, re-ranking and scoring (uv env with pylance).

Run: uv run --no-project --with pylance --with pyarrow --with numpy --with scipy python er_search.py <dataset> [n_timed]

Candidate generators (top 100 per query):
  exact-scan        the exact field-match score against every reference (the quality ceiling HDC approximates; full scan)
  hdc-raw-D         HDC raw-sum records in Lance (cosine): brute force, plus IVF_FLAT at nprobes 5% and 20% at 20k+ references; D = 1024, 4096
  hdc-sign-D        sign bits of the same records in Lance (Hamming), same settings
  dense-bge         bge-small-en-v1.5 embeddings in a Lance vector index (cosine)
  numeric kNN       numeric-cover only: the numbers themselves as z-scores (missing -> 0) plus one-hot categories, Lance L2
  binned blocking   numeric-cover only: blocking keys = pairs of binned numeric fields (10 bins over the 1-99% range, two grid
                    offsets), same weighting and purge as token blocking
  dense-ml          multilingual-e5-small (multiscript set only): queries embedded from the native-script name, no romanization
  qgram blocking    the same, with character trigrams of all string fields as the tokens (the standard typo-tolerant variant)
  blocking          schema-agnostic token blocking: word tokens of all fields, blocks larger than max(100, 1% of references) purged,
                    candidates ranked by the sum over shared tokens of 1 / log2(1 + block size) (weighted common blocks)
Every generator's top 100 is then re-ranked by the same exact field-match score (propose, then validate).
Field-match score = sum over string fields of the cosine of trigram count vectors + sum over numeric fields of
max(0, 1 - |level difference| / 31) + sum over categorical fields of [equal]; missing values contribute 0.
Reported: recall@1 / @10 by the generator's own ranking, candidate recall@100, recall@1 after re-ranking, median latency per
query (generator + re-rank; one process; Lance uses its default threads, BLAS limited to 1), index build seconds, bytes per record.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lance
import numpy as np
import pyarrow as pa
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
K = 100
LEVELS = 32


class Data:
    def __init__(self, name):
        self.dir = os.path.join(HERE, "data", "er", name)
        m = json.load(open(os.path.join(self.dir, "meta.json")))
        self.schema, self.nq, self.nr = m["schema"], m["nq"], m["nr"]
        T = np.load(os.path.join(self.dir, "truth.npy"))
        self.truth = [set(int(x) for x in row if x >= 0) for row in T]
        self.tf = {f: (sp.load_npz(self.p(f"tf_{f}_q.npz")), sp.load_npz(self.p(f"tf_{f}_r.npz")).tocsr())
                   for f, t in self.schema.items() if t == "str"}
        self.lev = {f: (np.load(self.p(f"lev_{f}_q.npy")), np.load(self.p(f"lev_{f}_r.npy"))) for f, t in self.schema.items() if t == "num"}
        self.cat = {f: (np.load(self.p(f"cat_{f}_q.npy")), np.load(self.p(f"cat_{f}_r.npy"))) for f, t in self.schema.items() if t == "cat"}

    def p(self, f):
        return os.path.join(self.dir, f)

    def score(self, i, cands):
        """Exact field-match score of query i against candidate reference ids."""
        s = np.zeros(len(cands))
        for f, (Q, R) in self.tf.items():
            s += np.asarray((R[cands] @ Q[i].T).todense()).ravel()
        for f, (lq, lr) in self.lev.items():
            a, b = lq[i], lr[cands]
            s += np.where((a >= 0) & (b >= 0), np.clip(1 - np.abs(b - a) / (LEVELS - 1), 0, None), 0)
        for f, (cq, cr) in self.cat.items():
            s += (cr[cands] == cq[i]) & (cq[i] >= 0)
        return s

    def score_all(self, qs):
        """Exact scores of queries qs against all references (dense nq x nr)."""
        S = np.zeros((len(qs), self.nr), dtype=np.float32)
        for f, (Q, R) in self.tf.items():
            S += (Q[qs] @ R.T).toarray()
        for f, (lq, lr) in self.lev.items():
            a = lq[qs][:, None]
            S += np.where((a >= 0) & (lr[None, :] >= 0), np.clip(1 - np.abs(lr[None, :] - a) / (LEVELS - 1), 0, None), 0)
        for f, (cq, cr) in self.cat.items():
            S += (cr[None, :] == cq[qs][:, None]) & (cq[qs][:, None] >= 0)
        return S


def lance_table(uri, vecs, kind):
    n, d = vecs.shape
    typ = pa.uint8() if kind == "bits" else pa.float16()
    schema = pa.schema([("id", pa.int64()), ("vector", pa.list_(typ, d))])

    def batches():  # stream in chunks so a 1M x 4096 table never sits in memory twice
        for a in range(0, n, 50_000):
            v = vecs[a : a + 50_000]
            flat = pa.array(v.reshape(-1) if kind == "bits" else v.reshape(-1).astype(np.float16), type=typ)
            yield pa.record_batch([pa.array(np.arange(a, a + len(v), dtype=np.int64)), pa.FixedSizeListArray.from_arrays(flat, d)], schema=schema)

    return lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), uri, mode="overwrite")


def lance_generator(data, name, Rv, Qv, kind, metric):
    uri = data.p(os.path.join("lance", f"{name}.lance"))
    t0 = time.perf_counter()
    ds = lance_table(uri, Rv, kind)
    write = time.perf_counter() - t0

    def make(nprobes):
        def query(i):
            nearest = {"column": "vector", "q": Qv[i], "k": K, "metric": metric}
            if nprobes:
                nearest["nprobes"] = nprobes
            else:
                nearest["use_index"] = False
            t = ds.to_table(nearest=nearest, columns=["id", "_distance"])
            return np.array(t.column("id").to_pylist(), dtype=np.int64)
        return query

    settings = [("brute force", make(None), write)]  # (label, query, build seconds)
    if data.nr >= 20_000:
        parts = int(np.sqrt(data.nr))
        t0 = time.perf_counter()
        ds.create_index("vector", index_type="IVF_FLAT", num_partitions=parts, metric=metric)
        build = time.perf_counter() - t0
        for frac in (20, 5):
            n = max(1, parts // frac)
            settings.append((f"IVF_FLAT {parts} partitions, nprobes {n}", make(n), build))
    return settings


def qgram_matrices(data):
    """Schema-agnostic character-trigram tokens: a trigram present in any string field (binary)."""
    Q = sum((Qf > 0).astype(np.float32) for Qf, _ in data.tf.values())
    R = sum((Rf > 0).astype(np.float32) for _, Rf in data.tf.values())
    return (Q > 0).astype(np.float32).tocsr(), (R > 0).astype(np.float32).tocsc()


def binned_pair_matrices(data, bins=10):
    """Numeric blocking keys: for every pair of numeric fields and two grid offsets (0 and half a bin), the pair of bins
    (bin width = 1/bins of the field's 1-99% range). Missing values give no key."""
    import glob
    fields = sorted(os.path.basename(p)[4:-6] for p in glob.glob(data.p("num_*_r.npy")))
    raw = {f: (np.load(data.p(f"num_{f}_q.npy")), np.load(data.p(f"num_{f}_r.npy"))) for f in fields}
    out = []
    for side in (0, 1):
        n = data.nq if side == 0 else data.nr
        rows, cols, base = [], [], 0
        B = bins + 2
        for a in range(len(fields)):
            for b in range(a + 1, len(fields)):
                for off in (0.0, 0.5):
                    ids = []
                    for f in (fields[a], fields[b]):
                        lo, hi = np.nanquantile(raw[f][1], [0.01, 0.99])
                        x = raw[f][side]
                        ids.append(np.where(np.isnan(x), -1, np.clip(np.floor((np.nan_to_num(x) - lo) / ((hi - lo) / bins) + off), -1, bins) + 1).astype(np.int64))
                    ok = (ids[0] >= 0) & (ids[1] >= 0) & ~np.isnan(raw[fields[a]][side]) & ~np.isnan(raw[fields[b]][side])
                    r_ = np.flatnonzero(ok)
                    rows.append(r_)
                    cols.append(base + ids[0][ok] * B + ids[1][ok])
                    base += B * B
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        out.append(sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, base)))
    return out[0], out[1].tocsc()


def blocking_generator(data, qgram=False, frac=0.01, mats=None):
    t0 = time.perf_counter()
    if mats is not None:
        Tq, Tr = mats
    elif qgram:
        Tq, Tr = qgram_matrices(data)
    else:
        Tr = sp.load_npz(data.p("tok_r.npz")).tocsc()
        Tq = sp.load_npz(data.p("tok_q.npz")).tocsr()
    size = np.asarray(Tr.sum(0)).ravel()
    maxb = max(100, int(frac * data.nr))
    w = np.where((size > 0) & (size <= maxb), 1.0 / np.log2(1 + size + 1e-9), 0.0).astype(np.float32)
    W = (Tr @ sp.diags(w)).T.tocsr()  # tokens x references, weighted
    build = time.perf_counter() - t0

    def query(i):
        row = Tq[i]
        s = row @ W
        s = s.tocoo() if sp.issparse(s) else sp.coo_matrix(s)
        if s.nnz == 0:
            return np.zeros(0, dtype=np.int64)
        top = np.argsort(-s.data)[:K]
        return s.col[top].astype(np.int64)

    return query, build, f"purge blocks > {maxb}", Tr.nnz * 8 / data.nr


BREAKDOWN = []  # (row label, query ids, per-query hit after re-rank), for the per-language table


def evaluate(data, label, query, qset, n_timed):
    r1 = r10 = r100 = rr1 = 0
    lat = []
    hits = np.zeros(len(qset), dtype=bool)
    for j, i in enumerate(qset):
        t0 = time.perf_counter()
        c = query(i)
        if len(c):
            s = data.score(i, c)
            best = c[int(np.argmax(s))]
        else:
            best = -1
        dt = time.perf_counter() - t0
        if j < n_timed:
            lat.append(dt)
        tr = data.truth[i]
        r1 += len(c) > 0 and int(c[0]) in tr
        r10 += any(int(x) in tr for x in c[:10])
        r100 += any(int(x) in tr for x in c[:K])
        rr1 += best in tr
        hits[j] = best in tr
    BREAKDOWN.append((label, np.asarray(qset), hits))
    n = len(qset)
    return r1 / n, r10 / n, r100 / n, rr1 / n, 1000 * float(np.median(lat))


def main():
    name = sys.argv[1]
    n_timed = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    data = Data(name)
    qset = np.arange(data.nq) if data.nr <= 100_000 else np.arange(2_000)  # 2,000 of the 10,000 corrupted queries at 1M
    rerank_bytes = sum(R.nnz * 8 for _, R in data.tf.values()) / data.nr  # trigram counts (int32 index + float32), for re-ranking
    print(f"# {name}: {data.nq} queries, {data.nr} references; re-ranking data about {rerank_bytes:.0f} B per record (trigram vectors)", flush=True)
    print("generator | index | recall@1 | recall@10 | cand recall@100 | recall@1 after re-rank | median ms/query | build s | index B/record", flush=True)

    # exact scan ceiling (on at most 1,000 queries for the 1M set)
    qs_exact = qset if data.nr <= 100_000 else qset[:1000]
    hits1 = hits10 = 0
    lat = []
    ex_hits = []
    for a in range(0, len(qs_exact), 50):
        chunk = qs_exact[a : a + 50]
        t0 = time.perf_counter()
        S = data.score_all(chunk)
        top = np.argsort(-S, axis=1)[:, :10]
        lat.append((time.perf_counter() - t0) / len(chunk))
        for k, i in enumerate(chunk):
            hits1 += int(top[k, 0]) in data.truth[i]
            ex_hits.append(int(top[k, 0]) in data.truth[i])
            hits10 += any(int(x) in data.truth[i] for x in top[k])
    BREAKDOWN.append(("exact-scan", np.asarray(qs_exact), np.array(ex_hits)))
    n = len(qs_exact)
    print(f"exact-scan (field-match ceiling, {n} queries) | full scan | {hits1 / n:.4f} | {hits10 / n:.4f} | - | {hits1 / n:.4f} | {1000 * np.median(lat):.1f} (batched 50) | 0 | 0", flush=True)

    only_blocking = len(sys.argv) > 3 and sys.argv[3] == "blocking"
    lean = len(sys.argv) > 3 and sys.argv[3] == "lean"  # skip sign-1024 and the English text embedding
    os.makedirs(data.p("lance"), exist_ok=True)
    big = data.nr > 100_000
    qs_brute = qset[:500] if big else qset  # brute-force scans of 1M rows: 500 queries

    def run(label, settings, nbytes):
        for how, q, b in settings:
            qs = qs_brute if how == "brute force" else qset
            r = evaluate(data, f"{label}, {how}", q, qs, n_timed)
            print(f"{label} (Lance) | {how} ({len(qs)} q) | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.1f} | {b:.0f} | {nbytes}", flush=True)

    for D in (() if only_blocking else (1024, 4096)):
        Rv = np.load(data.p(f"hdc{D}_r.npy"), mmap_mode="r")
        Qv = np.load(data.p(f"hdc{D}_q.npy")).astype(np.float32)
        if not (big and D == 4096):  # raw 4096 at 1M is 8 GB float16 and was no better than 1024 on the smaller sets
            run(f"hdc-raw-{D}", lance_generator(data, f"hdc{D}", Rv, Qv, "float", "cosine"), f"{D} (int8; stored float16 {2 * D})")
        if lean and D == 1024:
            continue
        bits_r = np.packbits(Rv >= 0, axis=1)
        bits_q = np.packbits(Qv >= 0, axis=1)
        run(f"hdc-sign-{D}", lance_generator(data, f"sign{D}", bits_r, bits_q, "bits", "hamming"), f"{D // 8}")
        del Rv, Qv, bits_r
    if not only_blocking and os.path.exists(data.p("zs_r.npy")):  # plain numbers: z-scores + one-hot categories, L2
        Rv = np.load(data.p("zs_r.npy"))
        Qv = np.load(data.p("zs_q.npy"))
        run("numeric kNN (z-scores)", lance_generator(data, "zs", Rv, Qv, "float", "l2"), f"{Rv.shape[1] * 2} (float16)")
    if not only_blocking and not lean and os.path.exists(data.p("dense_r.npy")):
        Rv = np.load(data.p("dense_r.npy"))
        Qv = np.load(data.p("dense_q.npy")).astype(np.float32)
        run("dense-bge", lance_generator(data, "dense", Rv, Qv, "float", "cosine"), "768 (float16)")
        if os.path.exists(data.p("dense_ml_r.npy")):  # multilingual model; queries read the native-script name
            Rv = np.load(data.p("dense_ml_r.npy"))
            Qv = np.load(data.p("dense_ml_q.npy")).astype(np.float32)
            run("dense-multilingual-e5 (native script)", lance_generator(data, "dense_ml", Rv, Qv, "float", "cosine"), "768 (float16)")
    blockers = [("token blocking", False, 0.01, None)]
    if data.tf:
        blockers += [("trigram (q-gram) blocking", True, 0.01, None), ("trigram (q-gram) blocking", True, 0.03, None)]
    if data.lev and os.path.exists(data.p(f"num_{next(iter(data.lev))}_r.npy")):
        mats = binned_pair_matrices(data)
        blockers += [("binned field-pair blocking", False, 0.01, mats), ("binned field-pair blocking", False, 0.03, mats)]
    for label, qg, frac, mats in blockers:
        q, b, how, nb = blocking_generator(data, qg, frac, mats)
        r = evaluate(data, f"{label}, {how}", q, qset, n_timed)
        print(f"{label} | {how} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.1f} | {b:.0f} | {nb:.0f} (inverted index)", flush=True)

    if os.path.exists(data.p("lang_q.npy")):  # found after re-ranking, per query language
        lang = np.load(data.p("lang_q.npy"))
        langs = sorted(set(lang))
        print("# per language: found after re-ranking (query count in brackets per row)")
        print("method | " + " | ".join(langs))
        for label, qs, hits in BREAKDOWN:
            cells = []
            for l in langs:
                m = lang[qs] == l
                cells.append(f"{hits[m].mean():.3f} ({m.sum()})" if m.any() else "-")
            print(f"{label} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
