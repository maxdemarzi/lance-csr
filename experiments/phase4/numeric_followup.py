"""Follow-up on the mostly numeric entity-resolution test (numeric-cover): the three untested factors.

Run (after `er_prepare.py numeric-cover`):
  uv run --no-project --with pylance --with pyarrow --with numpy --with scipy python numeric_followup.py

Same 2,000 queries as er_search.py; every candidate list is re-ranked by the same 32-level field-match score.
  1. Finer HDC levels: numbers quantised to L = 32, 64 or 128 quantile levels before the level hypervectors are looked up
     (sign-4096 for every L; raw-1024 for L = 32 and 128), in Lance with IVF_FLAT, nprobes 5% of partitions.
  2. Plain numbers without mean-filling: z-scores compared only on the fields the query has (a masked distance), plus a
     variant that caps each field's |z difference| (so one wrong value cannot dominate) and adds a fixed cost per category
     mismatch. Ten dimensions, so an exact numpy scan of all records, no index.
  3. Binned field-pair blocking at 5, 10 and 20 bins per field (purge 1% and 3%).
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import er_search as E  # noqa: E402

NAME = "numeric-cover"
NQ = 2000
NUM = ["elevation", "aspect", "slope", "h_hydro", "v_hydro", "h_road", "hill_9am", "hill_noon", "hill_3pm", "h_fire"]
CAT = ["wilderness", "soil"]


def hdc_records(data, raw_q, raw_r, L, D, seed=11):
    """HDC raw-sum records with numbers quantised to L quantile levels (same construction as er_prepare.py)."""
    g = np.random.default_rng(seed)
    roles = {f: g.choice(np.array([-1, 1], np.int8), D) for f in NUM + CAT}
    base = g.choice(np.array([-1, 1], np.int8), D)
    flips = g.permutation(D)
    level_hv = np.empty((L, D), np.int8)
    for q in range(L):
        row = base.copy()
        row[flips[: q * (D // 2) // (L - 1)]] *= -1
        level_hv[q] = row
    cat_hv = {f: g.choice(np.array([-1, 1], np.int8), (64, D)) for f in CAT}
    out = []
    for side in (0, 1):
        n = data.nq if side == 0 else data.nr
        rec = np.zeros((n, D), np.int8)
        for f in NUM:
            xr = raw_r[f]
            edges = np.unique(np.quantile(xr[~np.isnan(xr)], np.linspace(0, 1, L + 1)[1:-1]))
            spread = (L - 1) / max(len(edges), 1)
            x = raw_q[f] if side == 0 else xr
            lv = np.where(np.isnan(x), -1, np.round(np.searchsorted(edges, np.nan_to_num(x), side="right") * spread)).astype(np.int64)
            for a in range(0, n, 100_000):
                b = min(n, a + 100_000)
                v = lv[a:b]
                rec[a:b] += np.where((v >= 0)[:, None], level_hv[np.clip(v, 0, None)] * roles[f], 0).astype(np.int8)
        for f in CAT:
            cq, cr = data.cat[f]
            c = cq if side == 0 else cr
            for a in range(0, n, 100_000):
                b = min(n, a + 100_000)
                v = c[a:b]
                rec[a:b] += np.where((v >= 0)[:, None], cat_hv[f][np.clip(v, 0, None)] * roles[f], 0).astype(np.int8)
        out.append(rec)
    return out


def masked_knn(data, raw_q, raw_r, cap=None, cat_cost=0.0):
    mu = {f: np.nanmean(raw_r[f]) for f in NUM}
    sd = {f: np.nanstd(raw_r[f]) + 1e-12 for f in NUM}
    Zr = np.stack([(raw_r[f] - mu[f]) / sd[f] for f in NUM], 1).astype(np.float32)
    Zq = np.stack([(raw_q[f] - mu[f]) / sd[f] for f in NUM], 1).astype(np.float32)
    Cr = np.stack([data.cat[f][1] for f in CAT], 1)
    Cq = np.stack([data.cat[f][0] for f in CAT], 1)

    def query(i):
        m = ~np.isnan(Zq[i])
        diff = np.abs(Zr[:, m] - Zq[i, m])
        if cap is not None:
            diff = np.minimum(diff, cap)
        dist = (diff * diff).sum(1)
        if cat_cost:
            for k in range(len(CAT)):
                if Cq[i, k] >= 0:
                    dist += cat_cost * (Cr[:, k] != Cq[i, k])
        top = np.argpartition(dist, E.K)[: E.K]
        return top[np.argsort(dist[top])]

    return query


def row(label, how, r, nbytes):
    print(f"{label} | {how} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.1f} | {nbytes}", flush=True)


def main():
    data = E.Data(NAME)
    qs = np.arange(NQ)
    raw_q = {f: np.load(data.p(f"num_{f}_q.npy")) for f in NUM}
    raw_r = {f: np.load(data.p(f"num_{f}_r.npy")) for f in NUM}
    os.makedirs(data.p("lance"), exist_ok=True)
    print(f"# {NAME} follow-up: {NQ} queries, {data.nr} references; all re-ranked by the 32-level field-match score")
    print("method | setting | recall@1 | recall@10 | cand recall@100 | recall@1 after re-rank | median ms/query | B/record")

    # 2. plain numbers, missing-aware (cheap, run first)
    for cap, cc, label in ((None, 0.0, "masked z-score kNN"), (1.0, 0.0, "masked z-score kNN, |dz| capped at 1"),
                           (1.0, 1.0, "masked z-score kNN, |dz| capped at 1, +1 per category mismatch"),
                           (0.5, 0.25, "masked z-score kNN, |dz| capped at 0.5, +0.25 per category mismatch")):
        r = E.evaluate(data, label, masked_knn(data, raw_q, raw_r, cap, cc), qs, 300)
        row(label, "exact numpy scan", r, "48 (10 x float32) + 2 categories")

    # 3. binned blocking at other bin counts
    for bins in (5, 10, 20):
        mats = E.binned_pair_matrices(data, bins)
        for frac in (0.01, 0.03):
            q, b, how, nb = E.blocking_generator(data, False, frac, mats)
            r = E.evaluate(data, "binned", q, qs, 300)
            row(f"binned field-pair blocking, {bins} bins", how, r, f"{nb:.0f}")

    # 1. finer HDC levels
    parts = int(np.sqrt(data.nr))
    for L, D, kind in ((32, 4096, "sign"), (64, 4096, "sign"), (128, 4096, "sign"), (32, 1024, "raw"), (128, 1024, "raw")):
        t0 = time.perf_counter()
        Q, R = hdc_records(data, raw_q, raw_r, L, D)
        enc = time.perf_counter() - t0
        if kind == "sign":
            Rv, Qv, k_, metric, nb = np.packbits(R >= 0, axis=1), np.packbits(Q >= 0, axis=1), "bits", "hamming", D // 8
        else:
            Rv, Qv, k_, metric, nb = R, Q.astype(np.float32), "float", "cosine", 2 * D
        settings = E.lance_generator(data, f"fu_{kind}{D}_L{L}", Rv, Qv, k_, metric)
        how, q, b = settings[1]  # IVF_FLAT, nprobes 5%
        r = E.evaluate(data, "hdc", q, qs, 300)
        row(f"hdc-{kind}-{D}, {L} levels", f"{how} (encode {enc:.0f} s, index {b:.0f} s)", r, nb)
        del Q, R, Rv, Qv


if __name__ == "__main__":
    main()
