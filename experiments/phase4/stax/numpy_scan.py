import os, sys, time
sys.path.insert(0, os.path.expanduser("~/erprof"))
import numpy as np
import er_search as E
data = E.Data("dblp-scholar")
R = np.load(data.p("hdc1024_r.npy")).astype(np.float32)
Q = np.load(data.p("hdc1024_q.npy")).astype(np.float32)
Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
Rh = Rn.astype(np.float16)
for name, M in (("numpy float32 in memory", Rn), ("numpy float16 in memory (upcast per query)", Rh)):
    lat, hits = [], 0
    for i in range(200):
        t = time.perf_counter()
        s = (M @ Q[i].astype(M.dtype)) if M.dtype == np.float32 else (M.astype(np.float32) @ Q[i])
        top = np.argpartition(-s, 100)[:100]
        lat.append(time.perf_counter() - t)
        hits += any(int(x) in data.truth[i] for x in top)
    print(f"{name}: median {1000 * np.median(lat):.1f} ms, true match in top 100 {hits / 200:.3f}", flush=True)
