# Datasets used in hypervector experiments

This repository is public, and so are the results derived from these datasets (scripts, `.out` files and reports).
The raw data is never committed: it lives in git-ignored `data/` directories and is fetched from the sources below.
Where the terms are unverified or not stated, check them before redistributing the data itself, and follow each
licence's attribution and use conditions (for example, the Hyperdimensional Probe corpus is non-commercial).

| Dataset | Source used | Terms | Downloaded | Notes |
|---|---|---|---|---|
| MUTAG (188 graphs) | Hugging Face `graphs-datasets/MUTAG` `full.jsonl` | HF tag `license:unknown` | 2026-11-19 | Stats match TUDataset (17.93 avg nodes). Raw data not redistributed. |
| PROTEINS (1113 graphs) | Hugging Face `graphs-datasets/PROTEINS` | `license:unknown` | 2026-11-19 | Stats match TUDataset (39.06 avg nodes). Raw data not redistributed. |
| IMDB-BINARY (1000 graphs) | Hugging Face `graphs-datasets/IMDB-BINARY` | not checked | 2026-11-19 | Added as an extra check. Raw data not redistributed. |

Not obtained: NCI1, DD, PTC_FM (not on the mirror under that name; the official TUDataset host
did not resolve from this machine on 2026-11-19).

## Phase 1 (entity resolution)

| Dataset | Source | Terms | Downloaded | Notes |
|---|---|---|---|---|
| Abt-Buy | https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip | CC BY-4.0 (credit the Leipzig site and the VLDB 2010 paper if published) | 2026-11-19 | 1,081 Abt, 1,092 Buy records, 1,097 true pairs. Raw data git-ignored. |
| DBLP-ACM | https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip | CC BY-4.0 (same attribution) | 2026-11-19 | 2,616 DBLP, 2,294 ACM records, 2,224 true pairs. Raw data git-ignored. |

## Phase 2 (AML)

| Dataset | Source | Terms | Downloaded | Notes |
|---|---|---|---|---|
| IBM AMLworld HI-Small (Trans 476 MB, accounts 34 MB, Patterns 0.3 MB) | Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` via kaggle CLI | Data CDLA-Sharing-1.0 per IBM repo; Kaggle page license field not read | 2026-11-19 | 5,078,345 transactions, 5,177 laundering; 370 ground-truth patterns in 8 types. Raw data git-ignored. Larger variants (Medium 3 GB, Large 17 GB) not downloaded; C: drive had 19 GB free. |

## Added 2026-11-19 (evidence-gap round)

| Dataset | Source | Terms | Downloaded | Notes |
|---|---|---|---|---|
| Elliptic Bitcoin (203,769 nodes, 234,355 edges) | Kaggle `ellipticco/elliptic-data-set` via kaggle CLI | NOT VERIFIED (Kaggle page did not load) | 2026-11-19 | Raw data in `experiments/phase3/data/` (git-ignored), not redistributed. |
| WDC Products pair-wise (50pair, 80pair: train/valid/gold-standard files) | https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/ | NOT STATED on the download page | 2026-11-19 | Raw data git-ignored, not redistributed. |
| Cleaned TU graph sets: NCI1 (3,785 graphs), DD (1,178), PTC_FM (242), MUTAG (135), PROTEINS (975) | https://raw.githubusercontent.com/nd7141/graph_datasets/master/datasets/ | NOT VERIFIED | 2026-11-19 | A cleaned variant of TUDataset: graph counts differ from the official data (NCI1 4,110, PTC_FM 349, MUTAG 188, PROTEINS 1,113; DD identical), so results are NOT comparable with literature numbers on the standard sets. Raw data not redistributed. |
| MetaQA (kb.txt: 134,741 triples, 43,234 entities, 9 relations; 1/2/3-hop vanilla QA with question-type files) | Downloaded by the user into C:\Users\maxde\Downloads\MetaQA (the CLI could not fetch it: Google Drive returned 401); read in place, never copied into the repository (the folder is about 18 GB because of audio files we do not use) | Creative Commons Attribution 3.0 (LICENSE.txt in the folder; also see the MovieQA / WikiMovies terms it is partly based on). Credit: Zhang et al., Variational Reasoning for Question Answering with Knowledge Graph, AAAI 2018 | 2026-11-19 | Used by experiments/phase3/metaqa_eval.py and metaqa_link.py. Attribution applies if results are published. |
| DGraph-Fin (3,700,550 nodes, 4,300,999 edges, 17 features) | Hugging Face `dingyiz/fraud_detection_collections` `data/dgraph_fin/dgraphfin.npz` (third-party copy; dgraph.xinye.com was down) | Not stated on the mirror; the DGraph authors' terms were not read. Raw data not redistributed. | 2026-12-02 | Class counts match the official readme. Raw file git-ignored. Used by experiments/phase3/gad_dgraph.py. |

## Phase 4 (2026-12-04)

| Data | Source | Licence | Fetched | Notes |
|---|---|---|---|---|
| isolet, har, electricity, covertype, adult, mnist_784 | OpenML via scikit-learn `fetch_openml` | OpenML lists them as public | 2026-12-04 | Cached as npz in `experiments/phase4/data/` (git-ignored) |
| papluca/language-identification | Hugging Face | as stated on the dataset card | 2026-12-04 | 20 languages, published train/test splits |
| Hyperdimensional Probe analogy corpus (`splitted_data.json`, `features.json`) | github.com/Ipazia-AI/hyperprobe | CC BY-NC-SA 4.0 | 2026-12-04 | Read from a local clone, not copied into this repository; non-commercial research use only |
| Official TUDataset: DD, ENZYMES, MUTAG, NCI1, PROTEINS, PTC_FM | https://www.chrsmrrs.com/graphkerneldatasets/ (host reachable again) | Per-dataset terms; cite TUDataset | 2026-12-04 | Graph counts match the literature (1,178 / 600 / 188 / 4,110 / 1,113 / 349). Cached under `experiments/phase4/data/tu/` (git-ignored) |
| Leipzig DBLP-Scholar (2,616 / 64,263 records) and Amazon-GoogleProducts (1,363 / 3,226) | https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution | CC BY 4.0 | 2026-12-04 | Stored in `experiments/phase1/data/` (git-ignored) beside the DBLP-ACM and Abt-Buy sets already used in phase 1. The mapping file is named `Amzon_GoogleProducts_perfectMapping.csv` |
| Synthetic person records (1,000,000 references, 10,000 corrupted query copies) | Generated by `experiments/phase4/er_prepare.py` with Faker (en_US, seed 0) | Synthetic; no third-party data | 2026-12-04 | Regenerated by the script; git-ignored |
| Synthetic person records, heavy corruption (same 1,000,000 references; 10,000 queries with every field corrupted) | Generated by `experiments/phase4/er_prepare.py synthetic-1m-heavy` with Faker (en_US, seed 0) | Synthetic; no third-party data | 2026-12-05 | Regenerated by the script; git-ignored |
| Wikidata multi-script name pairs (98,830 people after filtering; English label plus Arabic, Greek, Persian, Hebrew, Hindi, Japanese, Korean, Russian, Thai, Ukrainian or Chinese label) | Wikidata Query Service, fetched by `experiments/phase4/er_multiscript_fetch.py` | CC0 | 2026-12-05 | Names of public figures only; placed into the synthetic population with synthetic attributes for the multiscript-1m test. Raw file git-ignored, not redistributed |
| Covertype, all 581,012 rows (already cached for phase 4) | OpenML via scikit-learn `fetch_openml` (cached in `experiments/phase4/data/covertype.npz`) | OpenML lists it as public | 2026-12-04 | Used again 2026-12-05 for the mostly numeric entity-resolution test (`er_prepare.py numeric-cover`) |
