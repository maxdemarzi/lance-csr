"""Cost of learning from one new labelled example: HDC class memory vs refitting standard classifiers.

AMLworld pattern-type task (370 patterns, 8 classes). Inputs for the standard models are the 16 handcrafted statistics;
the HDC model uses the degree-based hypervectors (4096 dims). We time (a) adding one example to HDC class memory (one
vector addition, no retraining), (b) removing it again (one subtraction), (c) refitting logistic regression and (d) refitting a
small MLP on all examples retained so far, as the number of retained examples grows. CPU, single process, wall clock.
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import aml_patterns as ap

graphs, y = ap.parse()
cb = ap.Codebook(4096, 0)
D1 = ap.encode_deg(graphs, cb, 1)
H = StandardScaler().fit_transform(ap.handcrafted(graphs))
classes = np.unique(y)
rng = np.random.default_rng(0)
order = rng.permutation(len(y))


def timeit(f, reps):
    t = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t) / reps


print(f"{'n retained':>10} {'HDC add (us)':>14} {'HDC remove (us)':>16} {'LR refit (ms)':>14} {'MLP refit (ms)':>15}")
for n in (8, 40, 160, 320):
    ids = order[:n]
    mem = {c: D1[ids][y[ids] == c].sum(axis=0) for c in classes if (y[ids] == c).any()}
    new = D1[order[n]].copy()
    c = y[order[n]]
    base = mem.get(c, np.zeros_like(new))

    def add():
        mem[c] = base + new

    def rem():
        mem[c] = mem[c] - new

    add_us = timeit(add, 20000) * 1e6
    mem[c] = base + new
    rem_us = timeit(rem, 20000) * 1e6
    lr_ms = timeit(lambda: LogisticRegression(max_iter=500).fit(H[ids], y[ids]), 10) * 1e3
    mlp_ms = timeit(lambda: MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, random_state=0).fit(H[ids], y[ids]), 3) * 1e3
    print(f"{n:>10} {add_us:>14.1f} {rem_us:>16.1f} {lr_ms:>14.1f} {mlp_ms:>15.1f}")
