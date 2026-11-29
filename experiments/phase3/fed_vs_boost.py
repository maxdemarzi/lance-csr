"""Federation and deletion: sum-only ridge vs federated boosting (Elliptic++ dedup rows, own+nb+tx inputs, internal use only).
Training rows (steps <= 29) are split at random into K=5 banks. Compared on test AP (steps >= 35):
  pooled boosting | pooled ridge (= federated ridge exactly: the sum of the banks' (A, b)) | federated boosting (each bank fits locally, scores averaged after rank-normalising) | mean local-only boosting
Deletion: remove a random 1% of the training rows; ridge subtracts their (A, b) (time and AP vs a refit from scratch; max abs difference of the solutions); boosting must be refitted (time, AP).
Usage: python fed_vs_boost.py"""
import os, time
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from suffstat_pp import Fourier, ap, balanced_w, solve, stats
g = np.load(os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz"), allow_pickle=True)
y, step = g["y"], g["step"]
tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
G = np.hstack([g[k] for k in ("own", "nb", "tx")]).astype(np.float32)
K = 5
rng = np.random.default_rng(0)
itr = np.where(tr)[0]
bank = rng.integers(0, K, len(itr))
kw = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0)
t0 = time.perf_counter()
def fit(idx):
    return HistGradientBoostingClassifier(**kw).fit(G[idx], y[idx])
tt = time.perf_counter(); pooled = fit(itr); t_pool = time.perf_counter() - tt
print(f"pooled boosting: test {ap(y[te], pooled.decision_function(G[te])):.3f} (fit {t_pool:.0f}s)", flush=True)
loc = [fit(itr[bank == k]) for k in range(K)]
sc = [m.decision_function(G[te]) for m in loc]
print(f"local-only boosting (mean of {K} banks): test {np.mean([ap(y[te], s) for s in sc]):.3f}", flush=True)
fed = np.mean([rankdata(s) / len(s) for s in sc], axis=0)
print(f"federated boosting (average of local scores): test {ap(y[te], fed):.3f}", flush=True)
D, sigma = 4096, 0.005
fo = Fourier(G.shape[1], D, sigma, 0)
Fall = fo(G)
w = balanced_w(y[tr])  # fixed class weights so that sums add exactly
wfull = np.zeros(len(y)); wfull[itr] = w
Ab = []
for k in range(K):
    ii = itr[bank == k]
    Ab.append(stats(Fall[ii], y[ii], wfull[ii]))
A = sum(a for a, _ in Ab); b = sum(bb for _, bb in Ab)
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
v, lam = max((ap(y[va], Fall[va] @ solve(A, b, l_)), l_) for l_ in LAMS)
beta = solve(A, b, lam)
print(f"pooled ridge = federated ridge (sum of {K} banks' sufficient statistics), D={D}: test {ap(y[te], Fall[te] @ beta):.3f}", flush=True)
A0, b0 = stats(Fall[itr], y[itr], wfull[itr])
print(f"  max |beta(sum of banks) - beta(pooled)| = {np.abs(beta - solve(A0, b0, lam)).max():.2e}", flush=True)
# deletion of 1% of the training rows
dele = rng.choice(len(itr), size=len(itr) // 100, replace=False)
keep = np.ones(len(itr), bool); keep[dele] = False
tt = time.perf_counter()
Ad, bd = stats(Fall[itr[dele]], y[itr[dele]], wfull[itr[dele]])
beta_del = solve(A - Ad, b - bd, lam); t_sub = time.perf_counter() - tt
tt = time.perf_counter()
Ar, br = stats(Fall[itr[keep]], y[itr[keep]], wfull[itr[keep]]); beta_ref = solve(Ar, br, lam); t_refit = time.perf_counter() - tt
print(f"ridge delete 1% ({len(dele):,} rows): subtract {t_sub:.2f}s vs refit from scratch {t_refit:.2f}s; max |difference| {np.abs(beta_del - beta_ref).max():.2e}; test {ap(y[te], Fall[te] @ beta_del):.3f}", flush=True)
tt = time.perf_counter(); mb = fit(itr[keep]); t_bref = time.perf_counter() - tt
print(f"boosting after deleting the same 1%: refit {t_bref:.0f}s, test {ap(y[te], mb.decision_function(G[te])):.3f}")
print("total")
