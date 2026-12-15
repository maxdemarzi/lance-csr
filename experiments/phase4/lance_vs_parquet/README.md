# Lance vs Parquet for wine hypervectors: an independent check

These scripts check the claims in HDC Labs' post "Why we build on top of Lance"
(https://hyperdimensionalcomputing.ai/blog/why-we-build-on-top-of-lance/) and its benchmark repository
(https://github.com/hyperdimensionalcomputingai/lance-vs-parquet-hdc). They are written from scratch;
none of that repository's code is run. Only its data file, `data/winemag/wines.parquet` (119,988 reviews), is read.

Run them in this order. `<workdir>` needs about 18 GB of free space.

```
uv run --no-project --with sentence-transformers --with pyarrow python -I prep.py <wines.parquet> <workdir>
uv run --no-project --with pylance --with duckdb --with usearch --with pyarrow python -I bench.py <wines.parquet> <workdir>
uv run --no-project --with usearch --with numpy python -I redundancy.py <workdir>
uv run --no-project --with lance-csr --with pylance --with duckdb --with pyarrow python -I graph.py <wines.parquet> <workdir>
```

| Script | What it does |
|---|---|
| `prep.py` | Embeds the reviews with bge-small-en-v1.5 (384-d; the post used 768-d nomic-embed-text-v1.5). It then projects them to 8,192-d with a seeded ±1 matrix, normalises them and stores them as float16, the same construction as the post. |
| `bench.py` | A: write time and size. B: random reads. C: vector search plus fetching the full vectors, comparing Lance IVF_PQ with USearch HNSW. D: redundancy. |
| `redundancy.py` | Part D on its own: how far the 8,192-d vectors and the 384-d embedding they come from find the same neighbours. |
| `graph.py` | G1–G3, the post's multi-hop queries. It compares lance-csr with DuckDB over Parquet files (the post's baseline) and DuckDB with the tables in memory. |

## Results

Run on 2026-12-14, Windows, Intel i7-10700K, single runs. The `.out` files hold the raw output.

| Claim in the post | Result here |
|---|---|
| Lance writes faster than Parquet | Holds: 3.8–4.4 s against 66–81 s, at the same size (about 1.9–2.0 GB). |
| 23–208x faster random takes | Holds, with a larger gap: 1.7–45 ms against 1.4–4.2 s. |
| 10–99x faster vector queries with full vectors | Reverses when HNSW returns the vectors it already stores: 45 ms per query against 308–671 ms for IVF_PQ. Reading them from Parquet instead, as the post did, takes 1,586 ms. |
| 46% smaller indexed footprint | Compares IVF_PQ's lossy codes (70 MB, recall@10 0.93–0.98) with HNSW's full float16 copy (1,984 MB, 0.986). |
| 1.9–4.6x faster multi-hop Cypher | Holds against DuckDB on Parquet files (2.8–5.7x). Against DuckDB with its tables in memory it is 0.7x / 1.2x / 1.5x. |

On redundancy, the exact top-10 by the 384-d embedding and by the 8,192-d vectors agree 89.8% of the time. An HNSW index on the embedding itself is 110 MB and searches in 1.6 ms.

The int8 HNSW build in `bench.py` was stopped before it finished, so `bench.out` has no int8 row.

On 2026-12-15 the post's author reran the checks on an Apple M5 with lance-csr 0.19.2. They reported:
- Fetching from HNSW is about 4x faster than IVF_PQ on that machine.
- The graph queries are roughly even, with lance-csr ahead on 2 of 3.
- lance-csr loads about 2.6x faster and uses about 24% less peak memory.

Those figures have not been checked here.
