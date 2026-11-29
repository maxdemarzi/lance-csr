"""Novelty / uncertainty from the memory itself vs boosting's own uncertainty, under temporal drift (Elliptic++ actors; internal use only, see DATASETS.md).

Question: does a distance-to-memory signal (how far a test row is from anything stored in training) flag the rows where a model is wrong, or the time steps where the world has shifted,
better than the model's own confidence or a standard domain classifier?
Data/split as elliptic_pp_actors.py (train steps 1-29, validation 30-34, test 35-49; classes 1 and 2).
Model scored: boosting (HistGradientBoosting, same settings), trained on steps <= 34 (train + validation), scores on test rows.
Abstention criteria (higher = more suspicious):
  hdc_hamming   mean Hamming distance to the 5 nearest stored sign codes (Fourier features sigma 0.35, D=512 complex = 1024 bits, mean-centred; the native hypervector memory)
  knn_l2        mean Euclidean distance to the 5 nearest training rows in the rank-normal feature space (dense kNN novelty)
  gbm_conf      boosting's own uncertainty: -|decision score - threshold at the prior|, i.e. closeness of the predicted probability to 0.5 after Platt calibration on validation
  domain_clf    probability, from a boosting classifier trained to separate train+val rows from test-step rows, that the row is from the test regime (a standard drift detector)
Evaluations: (1) selective prediction: AP of the boosting scores among the rows kept after abstaining on the most suspicious 20% and 50%; (2) per-step drift: Spearman correlation across test steps
between each criterion's mean value in the step and the boosting model's per-step AP (negative = flags the bad steps), plus the step with the largest increase.
Usage: python novelty_pp.py
"""
import time

import faiss
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from suffstat_pp import load


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    import os as _os
    import polars as _pl
    from suffstat_pp import D as _DDIR
    _cols = [c for c in _pl.read_csv(_os.path.join(_DDIR, "wallets_features.csv"), n_rows=1).columns if c not in ("address", "Time step", "class")]
    block_idx = [i for i, c in enumerate(_cols) if "block" in c.lower()]
    print(f"{len(block_idx)} block-number feature columns (time-identifying): {[_cols[i] for i in block_idx]}", flush=True)
    Znb = np.delete(Z, block_idx, axis=1)
    mem = step <= 34
    te = step >= 35
    rng = np.random.default_rng(0)
    # boosting trained on steps <= 34 (platt on a validation tail would leak; use train steps <= 29 for the model and 30-34 for Platt)
    tr, va = step <= 29, (step >= 30) & (step <= 34)
    gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0).fit(Z[tr], y[tr])
    s_va, s_te = gb.decision_function(Z[va]), gb.decision_function(Z[te])
    pl = LogisticRegression(C=1e6, max_iter=500).fit(s_va[:, None], y[va])
    p_te = pl.predict_proba(s_te[:, None])[:, 1]
    conf = -np.abs(p_te - 0.5)
    yt, st = y[te], step[te]
    print(f"boosting test AP {average_precision_score(yt, s_te):.3f}; {te.sum():,} test rows ({time.perf_counter()-t0:.0f}s)", flush=True)

    # memory for novelty: a 200k sample of the rows with step <= 34
    midx = rng.choice(np.where(mem)[0], size=min(200_000, int(mem.sum())), replace=False)
    def novelty(M):
        index = faiss.IndexFlatL2(M.shape[1])
        index.add(np.ascontiguousarray(M[midx]))
        d, _ = index.search(np.ascontiguousarray(M[te]), 5)
        knn = np.sqrt(np.maximum(d, 0)).mean(axis=1)
        theta = (np.random.default_rng(0).standard_normal((M.shape[1], 512)) * 0.35).astype(np.float32)
        feat = lambda X_: np.hstack([np.cos(X_ @ theta), np.sin(X_ @ theta)])
        Fm = feat(M[midx])
        mu = Fm.mean(axis=0, keepdims=True)
        bidx = faiss.IndexBinaryFlat(1024)
        bidx.add(np.packbits((Fm - mu) >= 0, axis=1))
        Mt = M[te]
        qb = np.vstack([np.packbits((feat(Mt[i : i + 20000]) - mu) >= 0, axis=1) for i in range(0, len(Mt), 20000)])
        dh, _ = bidx.search(qb, 5)
        return dh.mean(axis=1).astype(np.float64), knn

    hdc_ham, knn_l2 = novelty(Z)
    hdc_ham_nb, knn_l2_nb = novelty(Znb)
    print(f"novelty signals computed ({time.perf_counter()-t0:.0f}s)", flush=True)
    # domain classifier: memory rows (sample) vs test rows, with a 50/50 split of the test rows so the scored rows are held out
    te_idx = np.where(te)[0]
    half = rng.random(len(te_idx)) < 0.5
    Xd = np.vstack([Z[midx], Z[te_idx[half]]])
    yd = np.r_[np.zeros(len(midx)), np.ones(half.sum())]
    dc = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=31, max_iter=100, early_stopping=False, random_state=0).fit(Xd, yd)
    dom = np.full(len(te_idx), np.nan)
    dom[~half] = dc.decision_function(Z[te_idx[~half]])  # raw margin: the probabilities saturate at 1 for every test row, which makes the criterion degenerate
    crit = {"hdc_hamming": hdc_ham, "knn_l2": knn_l2, "hdc_ham_noblock": hdc_ham_nb, "knn_l2_noblock": knn_l2_nb, "gbm_conf": conf, "domain_clf": dom}
    held = ~half  # evaluate every criterion on the same held-out half
    print(f"\n(1) Selective prediction on {held.sum():,} held-out test rows: AP of boosting scores among the rows kept (all rows: {average_precision_score(yt[held], s_te[held]):.3f}; random abstention keeps the same AP in expectation)", flush=True)
    for name, c in crit.items():
        out = []
        for frac in (0.2, 0.5):
            cut = np.quantile(c[held], 1 - frac)
            keep = held & (c <= cut)
            out.append(average_precision_score(yt[keep], s_te[keep]))
        print(f"  abstain on most suspicious by {name:<12}: AP kept after 20% {out[0]:.3f} | after 50% {out[1]:.3f}", flush=True)
    steps = sorted(set(st.tolist()))
    ap_step = np.array([average_precision_score(yt[st == t], s_te[st == t]) if yt[st == t].sum() > 0 and (1 - yt[st == t]).sum() > 0 else np.nan for t in steps])
    ok = ~np.isnan(ap_step)
    print(f"\n(2) Per-step drift over test steps {steps[0]}-{steps[-1]}: boosting per-step AP " + " ".join(f"{a:.2f}" for a in ap_step), flush=True)
    r0 = spearmanr(np.array(steps)[ok], ap_step[ok])
    print(f"  CONTROL: Spearman(step index, boosting AP) {r0.statistic:+.2f} (p {r0.pvalue:.2f}) -- a plain time trend", flush=True)
    from scipy.stats import rankdata

    def partial(x, yv, z_):
        rx, ry, rz = rankdata(x), rankdata(yv), rankdata(z_)
        res = lambda a_, b_: a_ - np.polyval(np.polyfit(b_, a_, 1), b_)
        return float(np.corrcoef(res(rx, rz), res(ry, rz))[0, 1])

    for name, c in crit.items():
        m = np.array([np.nanmean(c[(st == t) & held]) if ((st == t) & held).any() else np.nan for t in steps])
        okk = ok & ~np.isnan(m)
        r = spearmanr(m[okk], ap_step[okk])
        jump = steps[1 + int(np.nanargmax(np.diff(m)))] if np.isfinite(m).all() else None
        pc = partial(m[okk], ap_step[okk], np.array(steps)[okk]) if okk.sum() > 4 else float("nan")
        print(f"  {name:<16}: Spearman(step mean, boosting AP) {r.statistic:+.2f} (p {r.pvalue:.2f}); partial correlation controlling for step index {pc:+.2f}", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
