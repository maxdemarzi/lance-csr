"""Independent check of the multi-hop claim: lance-csr against DuckDB over Parquet files (their baseline) and against
DuckDB with the same tables loaded into its own in-memory tables. Same three queries (G1-G3) as their post.

Usage: python -I graph.py <wines.parquet> <workdir>   (after bench.py, which writes the hv Parquet file)
"""
import os
import shutil
import statistics
import sys
import time

import duckdb
import lance
import lance_csr
import numpy as np
import pyarrow as pa

src, work = sys.argv[1], sys.argv[2]
ns_dir = os.path.join(work, "ns")
pq_dir = os.path.join(work, "graph_pq")
wine_pq = os.path.join(work, "store", "parquet_default_zstd.parquet")  # their graph test used default Parquet
shutil.rmtree(ns_dir, ignore_errors=True)
shutil.rmtree(pq_dir, ignore_errors=True)
os.makedirs(ns_dir)
os.makedirs(pq_dir)

con = duckdb.connect()
con.execute(f"CREATE TEMP VIEW src AS SELECT * FROM read_parquet('{src}')")
q = {
    "Winery": "SELECT (row_number() OVER (ORDER BY winery) - 1)::BIGINT AS winery_id, winery AS winery_name FROM (SELECT DISTINCT winery FROM src WHERE winery IS NOT NULL)",
    "Variety": "SELECT (row_number() OVER (ORDER BY variety) - 1)::BIGINT AS variety_id, variety AS variety_name FROM (SELECT DISTINCT variety FROM src WHERE variety IS NOT NULL)",
    "Taster": "SELECT (row_number() OVER (ORDER BY taster_name) - 1)::BIGINT AS taster_id, taster_name FROM (SELECT DISTINCT taster_name FROM src WHERE taster_name IS NOT NULL)",
}
tabs = {k: con.execute(v).to_arrow_table() for k, v in q.items()}
for k, t in tabs.items():
    con.register(f"_{k}", t)
tabs["PRODUCED_BY"] = con.execute("SELECT s.wine_id, w.winery_id FROM src s JOIN _Winery w ON s.winery = w.winery_name").to_arrow_table()
tabs["OF_VARIETY"] = con.execute("SELECT s.wine_id, v.variety_id FROM src s JOIN _Variety v ON s.variety = v.variety_name").to_arrow_table()
tabs["TASTED_BY"] = con.execute("SELECT s.wine_id, t.taster_id FROM src s JOIN _Taster t ON s.taster_name = t.taster_name").to_arrow_table()
edges = sum(tabs[e].num_rows for e in ("PRODUCED_BY", "OF_VARIETY", "TASTED_BY"))
print(f"# graph: {', '.join(f'{k} {t.num_rows}' for k, t in tabs.items())}; {edges} edges")

import pyarrow.parquet as pq  # noqa: E402

for k, t in tabs.items():
    pq.write_table(t, os.path.join(pq_dir, f"{k}.parquet"), compression="zstd")
    lance.write_dataset(t, os.path.join(ns_dir, f"{k}.lance"))
# Wine node table: the full table including the 8,192-d hv column, as in their shared Wine.lance
shutil.copytree(os.path.join(work, "store", "lance_default.lance"), os.path.join(ns_dir, "Wine.lance"))

cfg = (lance_csr.GraphConfig.builder()
       .node_table("Wine", "wine_id").node_table("Winery", "winery_id").node_table("Variety", "variety_id").node_table("Taster", "taster_id")
       .rel_table("PRODUCED_BY", "Wine", "Winery", "wine_id", "winery_id")
       .rel_table("OF_VARIETY", "Wine", "Variety", "wine_id", "variety_id")
       .rel_table("TASTED_BY", "Wine", "Taster", "wine_id", "taster_id").build())
t0 = time.perf_counter()
eng = lance_csr.CypherEngine(cfg, lance_csr.DirNamespace(ns_dir), use_csr=True)
print(f"# lance-csr engine created in {time.perf_counter() - t0:.2f} s (CSR built on first use)")

files = duckdb.connect()
files.execute(f"CREATE VIEW Wine AS SELECT * FROM read_parquet('{wine_pq}')")
mem = duckdb.connect()
t0 = time.perf_counter()
mem.execute(f"CREATE TABLE Wine AS SELECT wine_id, title FROM read_parquet('{wine_pq}')")
for k in tabs:
    files.execute(f"CREATE VIEW {k} AS SELECT * FROM read_parquet('{os.path.join(pq_dir, k + '.parquet')}')")
    mem.execute(f"CREATE TABLE {k} AS SELECT * FROM read_parquet('{os.path.join(pq_dir, k + '.parquet')}')")
print(f"# DuckDB in-memory tables loaded in {time.perf_counter() - t0:.2f} s")

con.register("_pb", tabs["PRODUCED_BY"])
big = [r[0] for r in con.execute("SELECT winery_id FROM _pb GROUP BY 1 HAVING count(*) >= 10 ORDER BY 1").fetchall()]
rng = np.random.default_rng(42)
seed_wy = [int(x) for x in rng.choice(big, 28, replace=False)]
wines_in_big = [r[0] for r in con.execute("SELECT wine_id FROM _pb WHERE winery_id IN (SELECT winery_id FROM _pb GROUP BY 1 HAVING count(*) >= 10) ORDER BY 1").fetchall()]
seed_w = [int(x) for x in rng.choice(wines_in_big, 28, replace=False)]

G = {
    "G1 2-hop sibling wines": (seed_w,
        "MATCH (w1:Wine)-[:PRODUCED_BY]->(wy:Winery)<-[:PRODUCED_BY]-(w2:Wine) WHERE w1.wine_id = {x} RETURN w2.wine_id, w2.title, wy.winery_name",
        """SELECT w2.wine_id, w2.title, wy.winery_name FROM Wine w1 JOIN PRODUCED_BY e1 ON w1.wine_id = e1.wine_id
           JOIN Winery wy ON e1.winery_id = wy.winery_id JOIN PRODUCED_BY e2 ON wy.winery_id = e2.winery_id
           JOIN Wine w2 ON e2.wine_id = w2.wine_id WHERE w1.wine_id = {x} AND w2.wine_id <> w1.wine_id"""),
    "G2 2-hop winery varieties": (seed_wy,
        "MATCH (wy:Winery)<-[:PRODUCED_BY]-(w:Wine)-[:OF_VARIETY]->(v:Variety) WHERE wy.winery_id = {x} RETURN DISTINCT v.variety_id, v.variety_name",
        """SELECT DISTINCT v.variety_id, v.variety_name FROM Winery wy JOIN PRODUCED_BY e1 ON wy.winery_id = e1.winery_id
           JOIN Wine w ON e1.wine_id = w.wine_id JOIN OF_VARIETY e2 ON w.wine_id = e2.wine_id
           JOIN Variety v ON e2.variety_id = v.variety_id WHERE wy.winery_id = {x}"""),
    "G3 4-hop co-varietal wineries": (seed_wy[:18],
        "MATCH (wy1:Winery)<-[:PRODUCED_BY]-(w1:Wine)-[:OF_VARIETY]->(v:Variety)<-[:OF_VARIETY]-(w2:Wine)-[:PRODUCED_BY]->(wy2:Winery) "
        "WHERE wy1.winery_id = {x} AND wy2.winery_id <> wy1.winery_id RETURN wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines "
        "ORDER BY shared_wines DESC LIMIT 20",
        """SELECT wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines FROM Winery wy1
           JOIN PRODUCED_BY e1 ON wy1.winery_id = e1.winery_id JOIN Wine w1 ON e1.wine_id = w1.wine_id
           JOIN OF_VARIETY e2 ON w1.wine_id = e2.wine_id JOIN Variety v ON e2.variety_id = v.variety_id
           JOIN OF_VARIETY e3 ON v.variety_id = e3.variety_id JOIN Wine w2 ON e3.wine_id = w2.wine_id
           JOIN PRODUCED_BY e4 ON w2.wine_id = e4.wine_id JOIN Winery wy2 ON e4.winery_id = wy2.winery_id
           WHERE wy1.winery_id = {x} AND wy2.winery_id <> wy1.winery_id GROUP BY wy2.winery_name ORDER BY shared_wines DESC LIMIT 20"""),
}
print("query | lance-csr p50 ms | DuckDB on Parquet files (their baseline) | DuckDB in-memory tables | row counts agree")
for name, (seeds, cy, sql) in G.items():
    t = {"csr": [], "files": [], "mem": []}
    agree = True
    for i, x in enumerate(seeds):
        t0 = time.perf_counter()
        n0 = eng.execute(cy.format(x=x)).num_rows
        t1 = time.perf_counter()
        n1 = len(files.execute(sql.format(x=x)).fetchall())
        t2 = time.perf_counter()
        n2 = len(mem.execute(sql.format(x=x)).fetchall())
        t3 = time.perf_counter()
        agree &= n0 == n1 == n2
        if i >= 3:
            t["csr"].append(t1 - t0)
            t["files"].append(t2 - t1)
            t["mem"].append(t3 - t2)
    m = {k: statistics.median(v) * 1000 for k, v in t.items()}
    print(f"{name} | {m['csr']:.2f} | {m['files']:.2f} ({m['files'] / m['csr']:.1f}x) | {m['mem']:.2f} ({m['mem'] / m['csr']:.1f}x) | {agree}", flush=True)
