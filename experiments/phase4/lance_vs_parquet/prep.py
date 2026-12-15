"""Independent re-creation of the HDC Labs wine hypervectors (no code from their repository is run).

Reads their wines.parquet (data only), embeds `description` with bge-small-en-v1.5 (384-d; they used
nomic-embed-text-v1.5, 768-d), projects with a seeded Rademacher matrix to D = 8,192, L2-normalises and
stores float16 -- the same construction as their config.project_embeddings_to_hv_f16.
Usage: python -I prep.py <wines.parquet> <workdir>
"""
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

src, work = sys.argv[1], sys.argv[2]
os.makedirs(work, exist_ok=True)
t = pq.read_table(src)
print("rows", t.num_rows, "cols", t.column_names, flush=True)
desc = [d or "" for d in t.column("description").to_pylist()]

emb_path = os.path.join(work, "emb.npy")
if not os.path.exists(emb_path):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    t0 = time.perf_counter()
    order = np.argsort([len(d) for d in desc])
    e = m.encode([desc[i] for i in order], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    emb = np.empty_like(e)
    emb[order] = e
    np.save(emb_path, emb.astype(np.float32))
    print(f"embedded {len(desc)} in {time.perf_counter() - t0:.0f} s", flush=True)
emb = np.load(emb_path)

D = 8192
g = np.random.default_rng(42)
P = (g.integers(0, 2, (emb.shape[1], D), dtype=np.int8).astype(np.float32) * 2 - 1) / np.sqrt(emb.shape[1])
hv = np.lib.format.open_memmap(os.path.join(work, "hv_f16.npy"), mode="w+", dtype=np.float16, shape=(len(emb), D))
for a in range(0, len(emb), 8192):
    x = emb[a : a + 8192] @ P
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    hv[a : a + 8192] = x.astype(np.float16)
hv.flush()
print("hv", hv.shape, hv.dtype, f"{hv.nbytes / 1e6:.0f} MB", flush=True)
