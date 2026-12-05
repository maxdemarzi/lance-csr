"""Profiling target: the three hot paths of er_search.py on DBLP-Scholar, 300 queries each."""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/erprof"))
import numpy as np
import er_search as E

data = E.Data("dblp-scholar")
os.makedirs(data.p("lance"), exist_ok=True)
qs = np.arange(300)
Rv = np.load(data.p("hdc1024_r.npy"))
Qv = np.load(data.p("hdc1024_q.npy")).astype(np.float32)
for label, settings in (
    ("hdc-raw-1024 brute", E.lance_generator(data, "hdc1024", Rv, Qv, "float", "cosine")[:1]),
    ("hdc-sign-1024 brute", E.lance_generator(data, "sign1024", np.packbits(Rv >= 0, axis=1), np.packbits(Qv >= 0, axis=1), "bits", "hamming")[:1]),
):
    t = time.perf_counter()
    r = E.evaluate(data, label, settings[0][1], qs, 300)
    print(f"{label}: found {r[3]:.3f}, median {r[4]:.1f} ms, total {time.perf_counter() - t:.1f} s", flush=True)
q, b, how, nb = E.blocking_generator(data, True, 0.03)
t = time.perf_counter()
r = E.evaluate(data, "qgram", q, qs, 300)
print(f"qgram blocking: found {r[3]:.3f}, median {r[4]:.1f} ms, total {time.perf_counter() - t:.1f} s", flush=True)
