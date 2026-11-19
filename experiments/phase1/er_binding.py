"""Entity resolution through the Python bindings (lance_csr_hv): IDF-weighted role-bound facts, two-stage search.

Run with the bindings' environment:
  uv run --project crates/lance-csr-hv-python python experiments/phase1/er_binding.py [dim]
Leipzig data (CC BY-4.0) under experiments/phase1/data/.
"""
import csv
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from lance_csr_hv import HvIndex, encode_weighted

DATA = Path(__file__).parent / "data"
TOKEN = re.compile(r"\w+")
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 4096

CFG = {
    "Abt-Buy": ("Abt-Buy/Abt.csv", "Abt-Buy/Buy.csv", "Abt-Buy/abt_buy_perfectMapping.csv", ["name", "description"]),
    "DBLP-ACM": ("DBLP-ACM/DBLP2.csv", "DBLP-ACM/ACM.csv", "DBLP-ACM/DBLP-ACM_perfectMapping.csv", ["title", "authors", "venue", "year"]),
}


def side(path, cols):
    with open(DATA / path, encoding="latin-1", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    facts = [sorted({(c, t) for c in cols for t in TOKEN.findall((r.get(c) or "").lower())}) for r in rows]
    return ids, facts


def run(name):
    lpath, rpath, mpath, cols = CFG[name]
    lid, lf = side(lpath, cols)
    rid, rf = side(rpath, cols)
    with open(DATA / mpath, encoding="latin-1", newline="") as f:
        pairs = list(csv.reader(f))[1:]
    li, ri = {k: i for i, k in enumerate(lid)}, {k: i for i, k in enumerate(rid)}
    truth = {}
    for a, b in pairs:
        if a in li and b in ri:
            truth.setdefault(li[a], set()).add(ri[b])
    n = len(lf) + len(rf)
    df = Counter(f for s in lf + rf for f in s)
    weight = {f: round(math.log(n / c) * 16) for f, c in df.items()}
    print(f"\n== {name}: {len(lf)} left, {len(rf)} right, {len(truth)} matched, dim {DIM}")
    for seed in (0, 1, 2):
        enc = lambda s: encode_weighted(seed, DIM, [(r, t, weight[(r, t)]) for r, t in s])
        t0 = time.perf_counter()
        idx = HvIndex(DIM)
        idx.add_many(b"".join(enc(s) for s in rf))
        build = time.perf_counter() - t0
        queries = {l: enc(lf[l]) for l in truth}
        for label, cands in (("exact scan", len(idx)), ("two-stage K=50", 50)):
            t0 = time.perf_counter()
            hit = 0
            for l, q in queries.items():
                hits = idx.search(q, cands, 1)
                hit += int(hits[0][0] in truth[l])
            ms = (time.perf_counter() - t0) / len(queries) * 1e3
            print(f"seed {seed} {label:<15} R@1 {hit/len(queries):.4f}  {ms:.2f} ms/query  (build {build:.1f}s)")


if __name__ == "__main__":
    for n in sys.argv[2:] or list(CFG):
        run(n)
