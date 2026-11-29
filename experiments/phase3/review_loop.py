"""Investigator feedback loop on Elliptic++ actors: does cheap exact updating of the sum-only ridge beat static models and periodic boosting retraining? (internal use only)

Protocol (own features, DROP_ABS_TIME=1): all labelled rows of steps 1-34 are known. For each test step t = 35..49 every policy scores the step's rows, reviewers check the top B scored rows (their labels are
then revealed to that policy only), and the policy may update. Metric: illicit rows found among the reviewed B (precision@B) per step, averaged over steps; also the total found.
Policies: static_ridge / static_gbm (never updated); ridge_online (sufficient statistics: add the reviewed rows' terms, class weights fixed at the initial balance; milliseconds per step); ridge_decay (the same with the old totals
multiplied by 0.9 before each update); gbm_retrain (retrained after every step on steps 1-34 + all reviewed rows so far; validation-chosen configuration lr 0.05, 7 leaves, min leaf 200, L2 10, 300 rounds); random; oracle (ceiling).
The reviewed rows are the top-scored ones, so the feedback labels are biased toward positives; class-balanced weights and the initial data keep the models anchored.
Usage: B=200 SEED=0 python review_loop.py (SEED sets the Fourier frequencies, the boosting seed and the random policy)
"""
import os
import time

os.environ["DROP_ABS_TIME"] = "1"
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from suffstat_pp import Fourier, load, solve, stats

B = int(os.environ.get("B", "200"))
SEED = int(os.environ.get("SEED", "0"))
LAM = 1e-5
SIGMA = 0.02


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    known = step <= 34
    fo = Fourier(Z.shape[1], 1024, SIGMA, SEED)
    F = fo(Z)
    p0 = y[known].mean()
    wrow = np.where(y == 1, 0.5 / p0, 0.5 / (1 - p0)).astype(np.float32)
    A0, b0 = stats(F[known], y[known], wrow[known])
    w_static = solve(A0, b0, LAM)
    kw = dict(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10.0, max_iter=300, early_stopping=False, class_weight="balanced", random_state=SEED)
    gb_static = HistGradientBoostingClassifier(**kw).fit(Z[known], y[known])
    pol = {"static_ridge": None, "static_gbm": None, "ridge_online": (A0.copy(), b0.copy()), "ridge_decay": (A0.copy(), b0.copy()), "gbm_retrain": gb_static, "random": None, "oracle": None}
    hits = {k: [] for k in pol}
    rng = np.random.default_rng(SEED)
    rev_idx = {"gbm_retrain": []}
    t_ridge = t_gbm = 0.0
    for t in range(35, 50):
        rows = np.where(step == t)[0]
        if len(rows) <= B or y[rows].sum() == 0:
            continue
        sc = {
            "static_ridge": F[rows] @ w_static,
            "static_gbm": gb_static.decision_function(Z[rows]),
            "ridge_online": F[rows] @ solve(*pol["ridge_online"], LAM),
            "ridge_decay": F[rows] @ solve(*pol["ridge_decay"], LAM),
            "gbm_retrain": pol["gbm_retrain"].decision_function(Z[rows]),
            "random": rng.random(len(rows)),
            "oracle": y[rows] + 0.0,
        }
        chosen = {}
        for k, s in sc.items():
            top = rows[np.argsort(-s)[:B]]
            chosen[k] = top
            hits[k].append(int(y[top].sum()))
        t1 = time.perf_counter()
        for k, decay in (("ridge_online", 1.0), ("ridge_decay", 0.9)):
            A, b = pol[k]
            Ar, br = stats(F[chosen[k]], y[chosen[k]], wrow[chosen[k]])
            pol[k] = (decay * A + Ar, decay * b + br)
        t_ridge += time.perf_counter() - t1
        t1 = time.perf_counter()
        rev_idx["gbm_retrain"].extend(chosen["gbm_retrain"].tolist())
        tr_idx = np.concatenate([np.where(known)[0], np.array(rev_idx["gbm_retrain"])])
        pol["gbm_retrain"] = HistGradientBoostingClassifier(**kw).fit(Z[tr_idx], y[tr_idx])
        t_gbm += time.perf_counter() - t1
        print(f"  step {t}: illicit in step {int(y[rows].sum())}, hits in top {B}: " + " ".join(f"{k} {hits[k][-1]}" for k in pol), flush=True)
    print(f"\nreview budget {B} per step, {len(hits['oracle'])} steps; precision@{B} (mean over steps) and total illicit found:")
    for k in pol:
        print(f"  {k:<13} precision {np.mean(hits[k])/B:.3f}  total found {sum(hits[k]):>5}")
    print(f"update cost over the run: ridge_online + ridge_decay {t_ridge:.1f}s (statistics for the reviewed rows plus nothing else; the solve happens at scoring time), gbm_retrain {t_gbm:.1f}s")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
