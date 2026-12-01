"""Port of the HDGL authors' reference recipe (github.com/Abhishek-Dalvi410/HDGL, MIT; HDGL_Cora_citeseer.ipynb) to numpy, no DGL.
Faithful details: row-normalised features; RHPT sign(xQ + lambda), Q~N(0,1), lambda~U(-2,2); bipolar; 11 one-hop / 21 two-hop neighbours sampled WITH replacement;
two-hop set = nonzeros of A^2 (includes self and one-hop); bundle=sum then sign; Pi = roll by -1 / -2; z = r * R1 * R2;
class vectors start as RANDOM bipolar vectors, add z of train+val nodes (authors use both), plus 0.1*random tie-break, sign; test = nearest class by Hamming.
Flag TRAIN_ONLY=1 uses only the standard train nodes (what the other models get).  Standard Planetoid splits, SEEDS random instantiations.
Usage: python hdgl_port.py cora|citeseer|pubmed"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
import planetoid_hd as ph

name = sys.argv[1]
D = int(os.environ.get("DIM", 20000 if name == "pubmed" else 50000))
SEEDS = int(os.environ.get("SEEDS", 10))
TRAIN_ONLY = bool(os.environ.get("TRAIN_ONLY"))
X, y, A, tr, va, te = ph.load(name)
k = y.max() + 1
n = X.shape[0]
rs = np.asarray(X.sum(1)).ravel(); rs[rs == 0] = 1e-8
Xn = sp.diags(1 / rs) @ X
A2 = ((A @ A) > 0).astype(np.float32).tocsr()
Ai = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]
A2i = [A2.indices[A2.indptr[i]:A2.indptr[i + 1]] for i in range(n)]
fit_nodes = np.concatenate([tr, va]) if not TRAIN_ONLY else tr
print(f"{name}: {n} nodes, D={D}, fit nodes {len(fit_nodes)}, test {len(te)}, train_only={TRAIN_ONLY}", flush=True)

def encode(H, node, rng):
    n1, n2 = Ai[node], A2i[node]
    if len(n1) == 0 or len(n2) == 0:
        return None
    r1 = np.sign(H[rng.choice(n1, 11)].sum(0, dtype=np.int32)).astype(np.int8)
    r2 = np.sign(H[rng.choice(n2, 21)].sum(0, dtype=np.int32)).astype(np.int8)
    return H[node] * np.roll(r1, -1) * np.roll(r2, -2)

accs = []
for seed in range(SEEDS):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((X.shape[1], D), dtype=np.float32)
    lam = rng.uniform(-2, 2, D).astype(np.float32)
    H = np.where(np.asarray(Xn @ Q) + lam > 0, 1, -1).astype(np.int8)
    C = rng.choice([-1, 1], (k, D)).astype(np.int32)
    for node in fit_nodes:
        z = encode(H, node, rng)
        if z is not None:
            C[y[node]] += z
    C = np.sign(C + 0.1 * rng.choice([-1, 1], (k, D))).astype(np.int8)
    pred = []
    for node in te:
        z = encode(H, node, rng)
        pred.append(0 if z is None else int(((z[None, :] != C).sum(1)).argmin()))
    accs.append((np.array(pred) == y[te]).mean())
    print(f"  seed {seed}: test {accs[-1]:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
print(f"{name} authors' recipe ({'train only' if TRAIN_ONLY else 'train+val'}): {100*np.mean(accs):.1f} ± {100*np.std(accs):.1f} over {SEEDS} instantiations   (paper Table 2: Cora 79.5±0.7, CiteSeer 70.0±0.6, PubMed 76.8±1.1)")
