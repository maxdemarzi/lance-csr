"""Phase 2b: account-level laundering detection on IBM AMLworld HI-Small, with neighbourhood encodings.

Label: an account is positive if it takes part in at least one transaction flagged Is Laundering.
Own features (10 per account, from transactions only; the laundering flag is never a feature) are bucketed
into 10 rank-quantile bins. Neighbourhood = bucket histograms of out-neighbours, in-neighbours and 2-hop
out-neighbours (row-normalised).

Key identity: the hypervector encoding
    h(v) = sum_r role_r*val_{r,b_r(v)}                       (own facts)
         + perm1( sum_{u in out(v)} own(u) ) / |out(v)|     (out-neighbours)
         + perm2( sum_{u in in(v)}  own(u) ) / |in(v)|      (in-neighbours)
         + perm3( 2-hop out )
is exactly a structured random linear sketch of the histogram features [onehot, C_out, C_in, C_2hop].
So we compute it as (histograms) @ (codebook matrix), and compare readouts on:
  gbm_raw   : HistGradientBoosting on the 10 raw own features
  gbm_own   : HistGradientBoosting on the bucketed own features only (isolates the effect of neighbours)
  gbm_hist  : HistGradientBoosting on the exact (unsketched) histogram features
  lr_hist   : logistic regression on the histograms
  hdc_proto : class-memory prototype on the hypervectors (the native HDC readout, no training beyond sums)
  hdc_lr    : logistic regression on the hypervectors
Split: stratified random 60/20/20 over accounts (3 seeds); models see only train; we report on test.
Metrics: average precision (PR-AUC) and recall among the top 1% highest-scored accounts.
Data: IBM AMLworld HI-Small (CDLA-Sharing-1.0; internal use, see DATASETS.md).
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"
import os

TRANS_PATH = os.environ.get("AML_TRANS", str(DATA / "HI-Small_Trans.csv"))  # e.g. data/medium/HI-Medium_Trans.csv
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
CODES = sys.argv[2] if len(sys.argv) > 2 else "random"  # random | level
NB = 10  # buckets per role


def load():
    cols = ["ts", "fb", "fa", "tb", "ta", "amt_recv", "cur_recv", "amt_paid", "cur_paid", "fmt", "y"]
    df = pl.read_csv(TRANS_PATH, has_header=True, new_columns=cols,
                     schema_overrides={"fb": pl.Utf8, "tb": pl.Utf8, "fa": pl.Utf8, "ta": pl.Utf8})
    df = df.with_columns(
        (pl.col("fb") + "_" + pl.col("fa")).alias("src"),
        (pl.col("tb") + "_" + pl.col("ta")).alias("dst"),
        pl.col("ts").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M").dt.epoch("s").alias("t"),
    ).select("src", "dst", "t", "amt_recv", "cur_recv", "amt_paid", "cur_paid", "y")
    accts = pl.concat([df["src"], df["dst"]]).unique().sort().to_frame("acct").with_row_index("idx")
    df = df.join(accts.rename({"acct": "src", "idx": "si"}), on="src").join(accts.rename({"acct": "dst", "idx": "di"}), on="dst")
    return df, accts.height


def own_features(df, n):
    out = df.group_by("si").agg(
        pl.len().alias("out_cnt"), pl.col("amt_paid").sum().alias("out_sum"), pl.col("amt_paid").max().alias("out_max"),
        pl.col("di").n_unique().alias("out_uniq"), pl.col("t").min().alias("t0o"), pl.col("t").max().alias("t1o"))
    inn = df.group_by("di").agg(
        pl.len().alias("in_cnt"), pl.col("amt_recv").sum().alias("in_sum"), pl.col("amt_recv").max().alias("in_max"),
        pl.col("si").n_unique().alias("in_uniq"), pl.col("t").min().alias("t0i"), pl.col("t").max().alias("t1i"))
    base = pl.DataFrame({"idx": np.arange(n)})
    f = base.join(out.rename({"si": "idx"}), on="idx", how="left").join(inn.rename({"di": "idx"}), on="idx", how="left")
    f = f.with_columns(
        (pl.max_horizontal("t1o", "t1i") - pl.min_horizontal("t0o", "t0i")).alias("span")).fill_null(0)
    names = ["out_cnt", "in_cnt", "out_sum", "in_sum", "out_uniq", "in_uniq", "out_max", "in_max", "span"]
    X = f.select(names).to_numpy().astype(np.float64)
    # pass-through ratio as a tenth role
    ratio = X[:, 3] / (X[:, 2] + 1.0)
    X = np.column_stack([X, ratio])
    return X, names + ["ratio"]


def bucketize(X):
    B = np.empty(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        r = rankdata(X[:, j], method="average") / X.shape[0]
        B[:, j] = np.minimum((r * NB).astype(np.int64), NB - 1)
    return B


def onehot(B):
    n, r = B.shape
    cols = (np.arange(r) * NB)[None, :] + B
    return sparse.csr_matrix((np.ones(n * r, dtype=np.float32), (np.repeat(np.arange(n), r), cols.ravel())), shape=(n, r * NB))


def row_norm(M):
    s = np.asarray(M.sum(axis=1)).ravel()
    s[s == 0] = 1.0
    return sparse.diags(1.0 / s) @ M


def topk_recall(y, s, frac=0.01):
    k = max(int(len(y) * frac), 1)
    return float(y[np.argsort(-s)[:k]].sum() / max(y.sum(), 1))


def main():
    t0 = time.perf_counter()
    df, n = load()
    print(f"{df.height:,} transactions, {n:,} accounts, loaded in {time.perf_counter()-t0:.0f}s", flush=True)
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    print(f"positive accounts: {y.sum():,} ({100*y.mean():.2f}%)", flush=True)

    X, names = own_features(df, n)
    B = bucketize(X)
    OH = onehot(B)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Cout = row_norm(A @ OH)
    Cin = row_norm(A.T.tocsr() @ OH)
    C2 = row_norm(row_norm(A) @ (A @ OH))  # 2-hop out: neighbours of out-neighbours
    H = sparse.hstack([OH, Cout, Cin, C2]).tocsr().astype(np.float32)
    print(f"unique edges {len(e):,}; histogram features {H.shape[1]}", flush=True)

    # codebook: T[r, b] = role_r * value_{r,b}; encoding = histograms @ stacked (rolled) codebooks
    rng = np.random.default_rng(0)
    R = X.shape[1]
    roles = rng.choice([-1, 1], size=(R, DIM)).astype(np.float32)
    if CODES == "level":
        # level hypervectors: bucket b flips the first b/(NB-1)*DIM/2 components (in a fixed random order) of a
        # base vector, so neighbouring buckets are similar and the extremes are nearly orthogonal
        vals = np.empty((R, NB, DIM), dtype=np.float32)
        for r in range(R):
            base = rng.choice([-1, 1], size=DIM).astype(np.float32)
            order = rng.permutation(DIM)
            for b in range(NB):
                v = base.copy()
                v[order[: int(round(b / (NB - 1) * DIM / 2))]] *= -1
                vals[r, b] = v
    else:
        vals = rng.choice([-1, 1], size=(R, NB, DIM)).astype(np.float32)
    T = (roles[:, None, :] * vals).reshape(R * NB, DIM)
    CB = np.vstack([T, np.roll(T, 1, axis=1), np.roll(T, 2, axis=1), np.roll(T, 3, axis=1)])  # own, out, in, 2hop

    def encode(idx):
        return np.asarray(H[idx] @ CB, dtype=np.float32)

    results = {m: [] for m in ("gbm_raw", "gbm_own", "gbm_hist", "lr_hist", "hdc_proto", "hdc_lr")}
    for seed in (0, 1, 2):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, _ = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)  # keep 60% train, 20% unused val
        ytr, yte = y[tr], y[te]
        res = {}

        def rec(name, s):
            res[name] = (average_precision_score(yte, s), topk_recall(yte, s))

        rec("gbm_raw", HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(np.log1p(np.abs(X[tr])), ytr).predict_proba(np.log1p(np.abs(X[te])))[:, 1])
        rec("gbm_own", HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(OH[tr].toarray(), ytr).predict_proba(OH[te].toarray())[:, 1])
        rec("gbm_hist", HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(H[tr].toarray(), ytr).predict_proba(H[te].toarray())[:, 1])
        sc = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced")
        rec("lr_hist", sc.fit(H[tr], ytr).decision_function(H[te]))
        # hdc prototype: class memory = sum of train hypervectors (streamed)
        proto = np.zeros((2, DIM), dtype=np.float64)
        for c in (0, 1):
            ids = tr[ytr == c]
            for i in range(0, len(ids), 20000):
                proto[c] += encode(ids[i:i + 20000]).sum(axis=0)
        proto = normalize(proto)
        Hte = encode(te)
        Hn = normalize(Hte)
        rec("hdc_proto", Hn @ proto[1] - Hn @ proto[0])
        neg = tr[ytr == 0]
        sub = np.concatenate([tr[ytr == 1], np.random.default_rng(seed).choice(neg, size=min(60000, len(neg)), replace=False)])
        lr = LogisticRegression(max_iter=300, C=0.1, class_weight="balanced").fit(normalize(encode(sub)), y[sub])
        rec("hdc_lr", lr.decision_function(Hn))
        for m, v in res.items():
            results[m].append(v)
        print(f"seed {seed}: " + ", ".join(f"{m} AP={v[0]:.3f}" for m, v in res.items()), flush=True)

    print(f"\nDIM={DIM}, test positives ~{int(y.sum()*0.2)}; prevalence {100*y.mean():.2f}%  (mean over 3 seeds)")
    print(f"{'method':<10} {'AP':>7} {'recall@top1%':>13}")
    for m, v in results.items():
        a = np.array(v)
        print(f"{m:<10} {a[:,0].mean():>7.3f} {a[:,1].mean():>13.3f}   (AP sd {a[:,0].std():.3f})")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
