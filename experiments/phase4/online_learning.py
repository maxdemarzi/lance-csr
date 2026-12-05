"""Real-time (single-pass, test-then-train) learning: hypervector class memories vs real online learners.

Claim under test (HDC Labs): "real-time learning". Earlier work here compared HDC only to batch models; this compares it to
proper streaming learners on public data.

Datasets (OpenML, public): isolet (26 classes, shuffled, 3 seeds), har (6 classes, shuffled, 3 seeds), electricity (2 classes,
time order, drift), covertype (7 classes, first 100,000 rows in file order).

Every method sees the same online standardisation (Welford mean/var, updated before use) and the same stream, one sample at a
time: predict, score, then learn. Methods:
  hd_sum        random Fourier encoder cos(xW+b), D=4096, class memory += h (centroid); argmax cosine
  hd_bin_sum    same but bipolar sign(xW) codes, integer class counters, Hamming/dot readout (the low-power form)
  hd_onlinehd   OnlineHD single-pass rule (Hernandez-Cano et al. 2021): M[y] += lr(1-s_y)h, and if wrong M[p] -= lr(1-s_p)h
  sgd_raw       softmax regression, plain SGD on the raw standardised features
  sgd_hd        softmax regression on the same D=4096 hypervector features (separates encoder from learner)
  hat           river Hoeffding Adaptive Tree (defaults)
  arf           river Adaptive Random Forest, 10 trees
  lgbm_retrain  LightGBM refitted from scratch on all seen data at 10 checkpoints (batch ceiling with periodic retrain)
Grid (best reported per method, same optimism for all): hd sigma factor {0.5, 1, 2}; OnlineHD lr {0.035, 0.2}; sgd lr {0.01, 0.1}.
Metrics: prequential accuracy over the whole stream, over the first 1% and first 10% (early learning), median update time
(predict + learn, microseconds, Python process, one thread), model bytes.

Second test, class-incremental (isolet and har, held-out 30% test set): the training stream presents classes in blocks of 2
(isolet) or 1 (har) with no replay. Report final test accuracy over all classes, and accuracy on the first block's classes
(forgetting). A centroid memory cannot forget by construction; softmax SGD and trees can.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

D = 4096


def load(name):
    """OpenML data cached as npz by the system Python (the uv pandas breaks sklearn's ARFF parser)."""
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{name}.npz"))
    X, y, k = z["X"], z["y"], int(z["k"])
    if name == "covertype":
        X, y = X[:100_000], y[:100_000]
    return X, y, k


class Scaler:
    def __init__(self, d):
        self.n = 0
        self.mean = np.zeros(d)
        self.m2 = np.zeros(d)

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def transform(self, x):
        var = self.m2 / max(self.n - 1, 1)
        return (x - self.mean) / np.sqrt(var + 1e-8)


class Encoder:
    def __init__(self, d, sigma_factor, seed, binary=False):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((d, D)) / (sigma_factor * np.sqrt(d))
        self.b = rng.uniform(0, 2 * np.pi, D)
        self.binary = binary

    def __call__(self, x):
        z = x @ self.W
        if self.binary:
            return np.where(z >= 0, 1, -1).astype(np.int32)
        return np.cos(z + self.b)


class HdSum:
    def __init__(self, k, enc):
        self.enc = enc
        self.M = np.zeros((k, D), dtype=np.int64 if enc.binary else np.float64)

    def step(self, x, y):
        h = self.enc(x)
        if self.enc.binary:
            s = self.M @ h  # integer dot; argmax equals best cosine only if norms equal, so normalise
            norms = np.sqrt((self.M.astype(np.float64) ** 2).sum(1)) + 1e-9
            p = int(np.argmax(s / norms))
        else:
            norms = np.linalg.norm(self.M, axis=1) + 1e-9
            p = int(np.argmax((self.M @ h) / norms))
        self.M[y] += h
        return p

    def nbytes(self):
        return self.M.nbytes + self.enc.W.nbytes

    def predict(self, x):
        h = self.enc(x)
        norms = np.sqrt((self.M.astype(np.float64) ** 2).sum(1)) + 1e-9
        return int(np.argmax((self.M @ h) / norms))

    def learn(self, x, y):
        self.M[y] += self.enc(x)


class OnlineHD:
    def __init__(self, k, enc, lr):
        self.enc = enc
        self.lr = lr
        self.M = np.zeros((k, D))

    def _sims(self, h):
        return (self.M @ h) / ((np.linalg.norm(self.M, axis=1) + 1e-9) * (np.linalg.norm(h) + 1e-9))

    def step(self, x, y):
        h = self.enc(x)
        s = self._sims(h)
        p = int(np.argmax(s))
        self.M[y] += self.lr * (1 - s[y]) * h
        if p != y:
            self.M[p] -= self.lr * (1 - s[p]) * h
        return p

    def predict(self, x):
        return int(np.argmax(self._sims(self.enc(x))))

    def learn(self, x, y):
        h = self.enc(x)
        s = self._sims(h)
        p = int(np.argmax(s))
        self.M[y] += self.lr * (1 - s[y]) * h
        if p != y:
            self.M[p] -= self.lr * (1 - s[p]) * h

    def nbytes(self):
        return self.M.nbytes + self.enc.W.nbytes


class Softmax:
    def __init__(self, k, d, lr, enc=None):
        self.enc = enc
        dd = D if enc is not None else d
        self.W = np.zeros((k, dd))
        self.b = np.zeros(k)
        self.lr = lr

    def _f(self, x):
        return self.enc(x) if self.enc is not None else x

    def step(self, x, y):
        f = self._f(x)
        z = self.W @ f + self.b
        p = int(np.argmax(z))
        z = np.exp(z - z.max())
        z /= z.sum()
        z[y] -= 1
        self.W -= self.lr * np.outer(z, f)
        self.b -= self.lr * z
        return p

    def predict(self, x):
        return int(np.argmax(self.W @ self._f(x) + self.b))

    def learn(self, x, y):
        self.step(x, y)

    def nbytes(self):
        return self.W.nbytes + (self.enc.W.nbytes if self.enc is not None else 0)


class RiverModel:
    def __init__(self, kind, seed):
        from river import forest, tree

        if kind == "hat":
            self.m = tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
        else:
            self.m = forest.ARFClassifier(n_models=10, seed=seed)

    def _d(self, x):
        return {i: float(v) for i, v in enumerate(x)}

    def step(self, x, y):
        d = self._d(x)
        p = self.m.predict_one(d)
        self.m.learn_one(d, int(y))
        return -1 if p is None else int(p)

    def predict(self, x):
        p = self.m.predict_one(self._d(x))
        return -1 if p is None else int(p)

    def learn(self, x, y):
        self.m.learn_one(self._d(x), int(y))

    def nbytes(self):
        import pickle

        return len(pickle.dumps(self.m))


def make(method, k, d, seed, hp):
    if method == "hd_sum":
        return HdSum(k, Encoder(d, hp, seed))
    if method == "hd_bin_sum":
        return HdSum(k, Encoder(d, hp, seed, binary=True))
    if method == "hd_onlinehd":
        sf, lr = hp
        return OnlineHD(k, Encoder(d, sf, seed), lr)
    if method == "sgd_raw":
        return Softmax(k, d, hp)
    if method == "sgd_hd":
        sf, lr = hp
        return Softmax(k, d, lr, Encoder(d, sf, seed))
    if method in ("hat", "arf"):
        return RiverModel(method, seed)
    raise ValueError(method)


GRID = {
    "hd_sum": [0.5, 1.0, 2.0],
    "hd_bin_sum": [1.0],  # sign(xW) does not depend on the scale of W
    "hd_onlinehd": [(s, lr) for s in (0.5, 1.0, 2.0) for lr in (0.035, 0.2)],
    "sgd_raw": [0.01, 0.1],
    "sgd_hd": [(s, lr) for s in (0.5, 1.0, 2.0) for lr in (0.01, 0.1)],
    "hat": [None],
    "arf": [None],
}


def prequential(X, y, k, method, hp, seed):
    n, d = X.shape
    sc = Scaler(d)
    m = make(method, k, d, seed, hp)
    correct = np.zeros(n, dtype=bool)
    times = np.empty(n)
    for i in range(n):
        sc.update(X[i])
        x = sc.transform(X[i])
        t0 = time.perf_counter()
        p = m.step(x, y[i])
        times[i] = time.perf_counter() - t0
        correct[i] = p == y[i]
    a1 = correct[: max(n // 100, 1)].mean()
    a10 = correct[: max(n // 10, 1)].mean()
    return correct.mean(), a1, a10, np.median(times) * 1e6, m.nbytes()


def lgbm_retrain(X, y, k, seed, checkpoints=10):
    import lightgbm as lgb

    n = len(y)
    bounds = np.linspace(0, n, checkpoints + 1).astype(int)
    correct = np.zeros(n, dtype=bool)
    fit_time = 0.0
    model = None
    for j in range(checkpoints):
        lo, hi = bounds[j], bounds[j + 1]
        if model is None:
            correct[lo:hi] = y[lo:hi] == np.bincount(y[:1], minlength=k).argmax()  # nothing seen yet
        else:
            pr = model.predict(X[lo:hi])
            pr = pr.argmax(1) if pr.ndim == 2 else (pr > 0.5).astype(int)
            correct[lo:hi] = pr == y[lo:hi]
        if len(np.unique(y[:hi])) < 2:
            continue
        t0 = time.perf_counter()
        params = dict(n_estimators=200, learning_rate=0.1, num_leaves=63, verbose=-1, random_state=seed, n_jobs=1)
        model = lgb.LGBMClassifier(**params).fit(X[:hi], y[:hi])
        fit_time += time.perf_counter() - t0
    return correct.mean(), correct[: max(n // 100, 1)].mean(), correct[: max(n // 10, 1)].mean(), fit_time / n * 1e6


def run_prequential(names, methods):
    print("## Prequential (test-then-train), single pass", flush=True)
    print("dataset | method | best hp | acc all | acc first 1% | acc first 10% | median update us | model bytes", flush=True)
    for name in names:
        X0, y0, k = load(name)
        seeds = [0, 1, 2] if name in ("isolet", "har") else [0]
        for method in methods:
            best = None
            for hp in GRID[method]:
                rows = []
                for s in seeds:
                    if name in ("isolet", "har"):
                        perm = np.random.default_rng(s).permutation(len(y0))
                        X, y = X0[perm], y0[perm]
                    else:
                        X, y = X0, y0
                    rows.append(prequential(X, y, k, method, hp, s))
                r = np.mean(np.array(rows, dtype=float), axis=0)
                print(f"  {name} | {method} | {hp} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.0f} | {int(r[4])}", flush=True)
                if best is None or r[0] > best[1][0]:
                    best = (hp, r)
            hp, r = best
            print(f"BEST {name} | {method} | {hp} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.0f} | {int(r[4])}", flush=True)
        rows = []
        for s in seeds:
            if name in ("isolet", "har"):
                perm = np.random.default_rng(s).permutation(len(y0))
                X, y = X0[perm], y0[perm]
            else:
                X, y = X0, y0
            rows.append(lgbm_retrain(X, y, k, s))
        r = np.mean(np.array(rows), axis=0)
        print(f"BEST {name} | lgbm_retrain x10 | - | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.0f} (amortised fit) | -", flush=True)


def run_class_incremental(names, methods):
    print("\n## Class-incremental, no replay (held-out 30% test)", flush=True)
    print("dataset | method | hp | final test acc (all classes) | test acc on first block's classes | same, joint shuffled stream", flush=True)
    for name in names:
        X0, y0, k = load(name)
        block = 2 if name == "isolet" else 1
        for method in methods:
            res = []
            for s in (0, 1, 2):
                rng = np.random.default_rng(s)
                perm = rng.permutation(len(y0))
                cut = int(0.7 * len(y0))
                tr, te = perm[:cut], perm[cut:]
                # scaler fitted on the training stream as it arrives; final scaler used for test
                order_cls = rng.permutation(k)
                rank = np.empty(k, dtype=int)
                rank[order_cls] = np.arange(k)
                first_block = set(order_cls[:block].tolist())
                out = []
                for ordering in ("incremental", "joint"):
                    if ordering == "incremental":
                        key = rank[y0[tr]] // block
                        idx = tr[np.lexsort((rng.random(len(tr)), key))]
                    else:
                        idx = tr
                    d = X0.shape[1]
                    sc = Scaler(d)
                    for i in idx:
                        sc.update(X0[i])
                    # use the full-stream scaler for the whole run so both orderings see identical inputs
                    m = make(method, k, d, s, BEST_HP[name][method])
                    for i in idx:
                        m.learn(sc.transform(X0[i]), y0[i])
                    pred = np.array([m.predict(sc.transform(X0[i])) for i in te])
                    acc = (pred == y0[te]).mean()
                    fb = np.isin(y0[te], list(first_block))
                    out += [acc, (pred[fb] == y0[te][fb]).mean()]
                res.append(out)
            r = np.mean(np.array(res), axis=0)
            print(f"  {name} | {method} | {BEST_HP[name][method]} | {r[0]:.4f} | {r[1]:.4f} | joint {r[2]:.4f} / {r[3]:.4f}", flush=True)


BEST_HP = {}

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "prequential"
    methods = ["hd_sum", "hd_bin_sum", "hd_onlinehd", "sgd_raw", "sgd_hd", "hat", "arf"]
    if part == "prequential":
        names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["isolet", "har", "electricity", "covertype"]
        run_prequential(names, methods)
    else:
        # hyper-parameters picked from the prequential run (passed as name:method=hp;...) or defaults
        for name in ("isolet", "har"):
            BEST_HP[name] = {
                "hd_sum": 1.0, "hd_bin_sum": 1.0, "hd_onlinehd": (1.0, 0.035), "sgd_raw": 0.01,
                "sgd_hd": (1.0, 0.01), "hat": None, "arf": None,
            }
        if len(sys.argv) > 2:
            for item in sys.argv[2].split(";"):
                key, val = item.split("=")
                name, method = key.split(":")
                BEST_HP[name][method] = eval(val)
        run_class_incremental(["isolet", "har"], methods)
