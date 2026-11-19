# Datasets used in hypervector experiments (internal, private fork)

Policy: see HYPERVECTOR_PLAN.md. Datasets with unverified terms are used locally only and are
never committed, published or redistributed; neither are results derived from them.
Raw data lives in git-ignored `data/` directories.

| Dataset | Source used | Terms | Downloaded | Notes |
|---|---|---|---|---|
| MUTAG (188 graphs) | Hugging Face `graphs-datasets/MUTAG` `full.jsonl` | HF tag `license:unknown` | 2026-11-19 | Stats match TUDataset (17.93 avg nodes). Internal only. |
| PROTEINS (1113 graphs) | Hugging Face `graphs-datasets/PROTEINS` | `license:unknown` | 2026-11-19 | Stats match TUDataset (39.06 avg nodes). Internal only. |
| IMDB-BINARY (1000 graphs) | Hugging Face `graphs-datasets/IMDB-BINARY` | not checked | 2026-11-19 | Added as an extra check. Internal only. |

Not obtained: NCI1, DD, PTC_FM (not on the mirror under that name; the official TUDataset host
did not resolve from this machine on 2026-11-19).

## Phase 1 (entity resolution)

| Dataset | Source | Terms | Downloaded | Notes |
|---|---|---|---|---|
| Abt-Buy | https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip | CC BY-4.0 (credit the Leipzig site and the VLDB 2010 paper if published) | 2026-11-19 | 1,081 Abt, 1,092 Buy records, 1,097 true pairs. Raw data git-ignored. |
| DBLP-ACM | https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip | CC BY-4.0 (same attribution) | 2026-11-19 | 2,616 DBLP, 2,294 ACM records, 2,224 true pairs. Raw data git-ignored. |
