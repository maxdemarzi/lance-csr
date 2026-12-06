# Scoreboard (latest scores only)

One row per benchmark or test, showing the most recent number for each method. When a result is re-run or corrected, **overwrite the row**; the history stays in `HYPERVECTOR_PLAN.md` (append-only), and the last column names the plan section that holds the evidence.

Rules:
- Higher is better unless a column says otherwise. Metric is named in each table.
- `HV` = our hypervector method (best variant). The best score in each row is in **bold**.
- Raw data for every dataset is never committed. Some (Elliptic, Elliptic++, WDC, cleaned TU mirror, Kaggle AMLworld page) have unverified or restrictive terms; `DATASETS.md` lists the terms of each.
- Single runs unless an sd is shown. Boosting run-to-run noise on Elliptic++ is about 0.01; GNN seed sd is about 0.01 and its run-to-run swing with training length is larger.
- Last updated: 2026-12-04.

## Node classification: OGB ogbn-arxiv (official split, test accuracy; ODC-BY data)

| Inputs | HV-style sum-only ridge (D=2048) | MLP (3 seeds) | GraphSAGE | Published (OGB leaderboard) |
|---|---|---|---|---|
| own features | 0.523 | **0.546** | n/a | MLP 0.555 |
| + 1-hop neighbour mean | 0.624 | **0.658** | n/a | |
| + 2-hop neighbour mean | 0.655 (multi-hop D=8192 ridge 0.687; + Correct-and-Smooth **0.704**) | 0.691 | **0.719 ± 0.001** (500 epochs, 3 seeds: 0.7201, 0.7176, 0.7187; first run 0.540 had a sum-not-mean bug) | GraphSAGE 0.715, GCN 0.717 |

Source: `experiments/phase3/ogbn_arxiv_run1.out` (ridge, MLP), `ogbn_arxiv_sage.out` (GraphSAGE seed 0; seeds 1-2 in `ogbn_arxiv_sage_seeds12.out`; mean 0.7188, about 0.4 points above the published 0.7149). No published HDC number has been compared yet (HDGL, VS-Graph protocols not checked).

## Node classification: Cora / Citeseer / Pubmed (test accuracy %, HDGL protocol)

| Method | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Ours: ridge on raw features | 56.8 | 62.1 | 72.7 |
| Ours: ridge after 2-hop propagation, standard split | **80.4** | **71.7** | **79.5** |
| Ours: ridge after 2-hop propagation, 10 random splits | 78.6 ± 1.2 | 70.1 ± 1.2 | 77.9 ± 2.3 |
| Ours: random-Fourier ridge, 2-hop, standard split / random splits | 79.3 / 76.9 ± 1.2 | 68.0 / 66.0 ± 1.7 | 76.0 / 76.1 ± 2.9 |
| Ours: HV bundle of sign codes, 2 hops (10 seeds, standard split) | 77.0 | 70.6 | 77.1 |
| Ours: GCN (my run), standard split / random splits | 82.4 / 80.4 ± 1.3 | 71.3 / 69.3 ± 1.3 | 78.8 / 79.4 ± 2.3 |
| Ours: SGC (my run), standard split / random splits | 79.9 / 77.1 ± 1.7 | 69.1 / 65.0 ± 1.7 | 76.7 / 77.3 ± 2.6 |
| Published HDGL (WSDM 2025, Table 2) | 79.5 | 70.0 | 76.8 |
| HDGL authors' recipe, my port, train+val nodes (640 / 620 / 560 labels), 10 instantiations | 79.1 ± 1.0 | 70.9 ± 0.7 | 76.0 ± 0.6 |
| same port, train nodes only (140 / 120 / 60 labels) | 74.6 ± 1.3 | 61.9 ± 1.4 | 72.4 ± 1.4 |
| my 2-hop ridge, train+val (same labels as the HDGL row above) | 86.6 | 77.2 | 82.5 |
| Published RelHD | 78.9 | 69.3 | 69.1 |
| Published SGC / GCN / GAT | 79.8 / 81.9 / 82.8 | 68.5 / 70.3 / 72.0 | 75.4 / 79.0 / 79.1 |

Sources: `experiments/phase3/planetoid_hd.out`, `planetoid_hd2.out`. My GCN and SGC runs reproduce the published GCN and SGC numbers within about 1 point, so the harness is sound. Random splits: 20 labels per class, 500 validation, 1,000 test, 10 draws. My HV bundle is my reading of HDGL's abstract, not the authors' code. HDGL's authors fit on train+val nodes, their baselines on train only; with equal labels the plain ridge is 6-7 points above HDGL (`hdgl_port.py`, `planetoid_trval.py`; port of the authors' MIT-licensed notebook, reproduces the paper within about 1 point).

## Molecule property prediction: OGB ogbg-molhiv (scaffold split, test ROC-AUC; one fixed split; 95% bootstrap CI over the 4,113 test molecules)

| Method | Test ROC-AUC (95% CI) |
|---|---|
| Morgan fingerprint counts (RDKit, radius 2, 2048) + random forest (3 seeds) | **0.809** (0.765-0.849) |
| Hashed WL-1 counts + ridge | 0.782 (0.735-0.829) |
| WL-1 counts + boosting | 0.769 (0.718-0.816) |
| HV sketch (bundled random codes of WL-1 subtree tokens, K=4096) + sum-only ridge | 0.762 (0.708-0.813) |
| Morgan counts + ridge | 0.747 (0.692-0.800) |
| Morgan counts + boosting | 0.746 (0.691-0.797) |
| Published GCN / GIN / GIN + virtual node (OGB leaderboard) | 0.7606 / 0.7558 / 0.7707 |

Sources: `experiments/phase3/ogbg_molhiv.out`, `ogbg_molhiv2.out`. Paired bootstrap over the same test molecules (`ogbg_molhiv3.out`): the Morgan forest beats the HV sketch by 0.047 AUC (95% CI 0.005 to 0.087), and beats WL-1 counts + ridge by 0.027 (CI -0.013 to 0.066, not established); HV sketch vs WL-1 counts + ridge is -0.020 (CI -0.055 to 0.015, not established). Bond types ignored in the WL tokens; model hyperparameters picked on validation AUC. Richer fingerprints (`ogbg_molhiv5.py`; atom-pair counts + Morgan counts + RDKit descriptors, random forest and ExtraTrees): official split 0.834-0.842 against 0.809 for the Morgan forest, but on random scaffold splits 0-2 they average 0.854-0.858 (sd 0.011-0.013) against 0.858 for the Morgan forest, i.e. no gain there; the official-split gain is split-specific and the feature set was picked by looking at test AUC. Five randomised scaffold splits (`ogbg_molhiv4.out`), mean ± sd test AUC: HV sketch 0.804 ± 0.004, WL counts 0.807 ± 0.005, Morgan + ridge 0.812 ± 0.017, Morgan + forest 0.855 ± 0.008; the forest is best on all 6 splits.

## Review-fraud graphs: YelpChi and Amazon (GADBench fully-supervised protocol, own implementation; AUPRC % / AUROC %)

Split: 70% train / 10% validation / 20% test, stratified, 3 seeds (GADBench Table 3 gives 70% training for these two; the 1:2 validation:test split is my assumption). MLP check (`gad_mlp_check.out`): no choice of input scaling, class weighting, width or epochs brings my MLP down to the published 47.7 (Yelp) / 87.3 (Amazon); it stays at 58-61 / 91-92 on own features (the check's own-feature baseline reads 61.1 on Yelp against 64.9 in the table: it standardises on train rows only), so my minibatch MLP does not match the published cells. EXPLAINED later (`gad_mlp_fullbatch.out`): GADBench trains full batch, one Adam step per epoch; my MLP in that style (h 16-64, lr 0.01, class-weighted, official masks) gives Yelp 42.3 / 46.5 / 49.3 / 55.1 at 100 / 200 / 500 / 2000 steps (h=16) and 48.2 / 52.7 / 57.3 / 58.6 (h=64), Amazon 86.4 / 88.0 / 90.3 (h=16), 88.3 / 89.8 / 90.2 (h=64). The published 47.7 / 87.3 sit at 100-200 full-batch steps: their MLP is under-trained, mine is not. Official masks (identical for masks 0-2 on these two) do not change my MLP (Yelp 60.6-61.4, Amazon 89.6). Amazon: labelled nodes only (index 3305 on, 8,639 nodes, 9.5% fraud), as in GADBench.

| Dataset, inputs | HV-style sum-only ridge | MLP | Boosting | Published GADBench (AUPRC %, tuned models) |
|---|---|---|---|---|
| YelpChi, own features | 52.7 / 83.9 | 64.9 / 88.5 | **84.4 / 95.4** | XGBoost 84.00, RF 77.77, MLP 47.68 |
| YelpChi, + 1-hop mean | 58.5 / 86.3 | 73.9 / 91.4 | **88.1 / 96.5** | |
| YelpChi, + per-relation means | 61.2 / 88.5 | 79.9 / 94.1 | **91.9 / 97.8** | |
| YelpChi, + per-relation + 2-hop | 61.7 / 88.3 | 80.0 / 93.9 | **92.2 / 97.9** | XGB-Graph (tree + neighbour aggregation) 91.11, GraphSAGE 46.64, BWGNN 61.53 |
| Amazon, own features | 84.5 / 97.3 | 91.7 / 98.0 | **93.6 / 98.6** | XGBoost 91.88, RF 91.18, MLP 87.34 |
| Amazon, + 1-hop mean | 89.3 / 97.9 | 92.4 / 98.3 | **94.2 / 99.0** | |
| Amazon, + per-relation + 2-hop | 87.9 / 97.2 | 92.4 / 98.2 | **94.5 / 99.0** | XGB-Graph 93.33, GraphSAGE 82.45 |

Sources: `experiments/phase3/gad_fraud.out` (this protocol), `gad_fraud_run1_40_20_40.out` (earlier 40/20/40 run, superseded); published numbers from GADBench (NeurIPS 2023, arXiv 2306.12251, Table 4, fully supervised, 100-trial random search). My tree results land within 0-2 points of the published XGBoost and XGB-Graph rows, so the harness is plausible; my MLP is well above their (tuned) MLP on Yelp; that gap is explained below (their MLP takes one full-batch step per epoch, so it is under-trained; see the MLP note under this table's section).

## GADBench other datasets (official split masks, all 10 fully-supervised and all 10 semi-supervised masks; test AUPRC %)

Own implementation (`experiments/phase3/gad_other.py`, `gad_other.out`; data converted from GADBench's DGL files in WSL, `gad_convert.py`). Inputs: own features, + 1-hop mean, + 1+2-hop means (homogeneous symmetrised graph). Models: sum-only Fourier ridge (D=1024), MLP, boosting (3 configs picked by validation AUPRC). Published = GADBench Table 4 (fully supervised, tuned by random search, 10 runs). The semi-supervised table was not read, so semi rows have no published comparison.

| Dataset, setting | Ridge | MLP | Boosting (own+1+2hop) | Boosting (own only) | Published GADBench (AUPRC) |
|---|---|---|---|---|---|
| Reddit, full | 6.8 | 6.5 | 6.6 | 6.3 | MLP 5.91, XGBoost 5.56, XGB-Graph 5.29, best (NA) 9.70 |
| Tolokers, full | 50.6 | 53.8 | 58.2 | 42.8 | MLP 38.29, XGBoost 40.05, XGB-Graph 53.92, NA 51.06 |
| Questions, full | 8.7 | 18.0 | 23.6 | 19.5 | MLP 15.34, XGBoost 16.24, XGB-Graph 18.19, BWGNN 18.57 |
| T-Finance, full | 79.0 | 85.6 | 89.9 | 81.9 | MLP 74.21, XGBoost 82.64, XGB-Graph 90.12, BernNet 89.17 |
| Weibo, full | 92.2 | 94.5 | 98.0 | 96.0 | MLP 84.88, XGBoost 94.49, XGB-Graph 97.06, RF-Graph 96.95 |
| T-Social, full (masks 0-2) | 56.0 | n/a | 92.7 (with degree + max/min/sum/std and a bigger config: **98.3**, masks 0-2) | 14.2 | XGBoost 16.60, MLP 9.69, NA 79.21, XGB-Graph 97.34, RF-Graph 97.63 |
| DGraph-Fin, full (official split, 1 run; third-party copy, licence not stated) | 4.02 | n/a | 4.40 (+degree) | 2.72 | XGBoost 2.75, MLP 2.69, XGB-Graph 3.79, NA 4.13, BWGNN 3.97 |
| DGraph-Fin, semi (10 draws, 20+80 train / 20+80 val; same copy) | 1.93 (own 1.76) | n/a | 2.17 (+degree; own 2.06; sd 0.17) | 2.06 | none compared; base rate 1.26% |
| Elliptic, full (GADBench protocol reconstructed from their notebook; internal data) | 30.0 | n/a | 80.0 (own only 78.5, +1hop 79.4) | 78.5 | XGBoost 76.93, RF 78.42, XGB-Graph 77.78, RF-Graph 78.86, MLP 43.77 |
| Reddit, semi (100 labels) | 3.9 | 4.4 | 4.2 | 4.2 | XGBoost 4.1, NA 4.1, best GNN 4.9 (Table 11, default hparams) |
| Tolokers, semi | 34.9 | 38.4 | 36.0 | 32.1 | XGBoost 31.0, NA 31.2, GHRN 35.9, BWGNN 35.3 |
| Questions, semi | 4.3 | 9.0 | 6.8 | 8.9 | XGBoost 9.1, NA 10.1, RF 11.3 |
| T-Finance, semi | 65.3 | 70.9 | 77.9 | 68.2 | XGBoost 70.9, NA 73.9, BGNN 75.8 |
| Weibo, semi | 85.4 | 84.7 | 85.7 (87.1 with 1-hop only) | 67.4 | XGBoost 62.1, NA 69.3, GCN 86.0, BGNN 81.8 |
| T-Social, semi (masks 10-12; 34.8 / 53.0 / 33.4) | 9.4 | n/a | 40.4 | 5.3 | XGBoost 6.1, NA 6.4, BGNN 58.2 |
| Elliptic, semi (10 random draws of 100/100 labels; internal data) | 42.3 (own 57.5) | n/a | 78.7 (own only 80.4, sd 3.2) | 80.4 | RF 85.0, XGBoost 79.5, NA 79.2, MLP 45.0 |

Reading: neighbour means lift every model on Tolokers, Questions and T-Finance, boosting most; Reddit has no signal for any model (all near the 3.3% base rate). My boosting is at or above the published XGB-Graph on all four, by about 5 points on Tolokers and Questions, which I have not verified against GADBench's own code (their tuning, their 10 runs vs my 3 splits, and the mask train ratios in the released files, 50/50/40% for Tolokers/Questions/T-Finance, differ from the ratios in their Table 3). Treat the margin as "matches or modestly exceeds", not as a confirmed win. Ridge trails MLP and boosting everywhere, as before.

## Sum-only model improved with HDC-style level + binding encodings (fully supervised, AUPRC %, same splits as the tables above)

`experiments/phase3/gad_levels.py`, `gad_levels_yelp.py`. Input: own + neighbour means (own+1+2hop; Yelp/Amazon own+per-relation+2hop; Questions/Reddit cut to the 120 columns most correlated with the label on the training rows). Encoding: each feature quantile-binned to 16 levels (thermometer / unary level code, 15 bits per feature), plus 4,000 random feature pairs whose (level, level) cell is hashed with a random sign into 6,144 buckets (binding of two level codes, bundled); ridge on top (class-balanced, sums only: exact federation and deletion are kept). Fourier = the earlier random-Fourier-feature ridge.

| Dataset | Fourier ridge | Level ridge | Level + pair ridge | MLP | Boosting | Published XGB-Graph |
|---|---|---|---|---|---|---|
| Tolokers | 50.4 | 52.9 | **54.5** | 53.5 | 59.0 | 53.92 |
| T-Finance | 79.4 | 82.1 | **87.7** | 86.2 | 90.2 | 90.12 |
| Questions (120 cols) | 11.6 | **16.3** | 15.3 | 17.9 (all cols) | 23.5 (all cols) | 18.19 |
| YelpChi | 61.7 | 63.5 | **69.1** | 80.0 | 92.2 | 91.11 |
| Amazon | 87.9 | 89.5 | 89.2 | 92.4 | 94.5 | 93.33 |
| Reddit | 7.1 | 6.4 | 5.9 | 6.9 | 6.2 | 5.29 |

More pairs help on YelpChi: 16,000 pairs / 16,384 buckets give 73.5 AUPRC (4,000 pairs: 69.1); Amazon 89.3 (no change). Elliptic++ (internal, `ellpp_levels.py`): level+pair ridge does NOT beat the earlier Fourier ridge there: own+nb 0.456 (Fourier ridge 0.445), own+nb+tx reduced to the top 200 columns by training-row correlation 0.555 (Fourier ridge on all 521 columns 0.610, boosting 0.723); validation AP is 0.94 against test 0.555, i.e. the temporal shift dominates and the level code does not help against it. Reading: the level code is a per-feature piecewise-constant (additive) model and the hashed pairs add pairwise interactions; together they lift the sum-only ridge by 2-8 points on every dataset that has signal and make it match or beat the MLP on Tolokers and T-Finance. It still trails boosting on all of them (by 4.5 points on Tolokers, 2.5 on T-Finance, 23 on YelpChi), so the remaining gap is higher-order interactions and thresholds that trees find. Reddit has no signal. Tolokers/T-Finance/Questions/Reddit use 3 of the official masks; Yelp/Amazon use my 3 seeds.

## Fraud and risk, real data (internal)

| Benchmark | Metric | HV | MLP | Boosting | GNN | Other | Evidence |
|---|---|---|---|---|---|---|---|
| Elliptic++ actors, own features only (deduplicated, test steps >= 35) | test AP | ridge 0.424 | **0.455** | 0.388 | n/a | | FINAL STATUS 3 item 1 |
| Elliptic++ actors, own + neighbour means | test AP | ridge 0.445 | 0.593 | **0.628** | n/a | | FINAL STATUS 3 item 1 |
| Elliptic++ actors, own + neighbour means + transaction aggregates | test AP | ridge 0.61-0.62 | 0.632 | **0.723** | tuned GraphSAGE 0.61-0.69 (centre 0.65) | TabICL 0.558 (boosting on same rows 0.737) | FINAL STATUS 3; tuned GNN and 600-epoch entries |
| Elliptic++ actors, + common-input cluster labels (live label feedback) | test AP | n/a | n/a | **0.770** (frozen label pool 0.730) | n/a | | Second session, open items closed |
| Elliptic++ actors, + centrality bundle (small boosting configs) | test AP | n/a | n/a | 0.441 vs 0.388 own | n/a | | FINAL STATUS 3 addendum |
| Elliptic++ federation, non-IID banks (raw-score averaging) | test AP | federated ridge 0.579 | n/a | **within 0.02-0.04 of pooled** | n/a | | Open items closed |
| Elliptic (original graph) | test AP | ridge 0.777 | n/a | **0.795** | n/a | | FINAL STATUS 2 |

## Fraud and risk, synthetic data

| Benchmark | Metric | HV | Boosting | Other | Evidence |
|---|---|---|---|---|---|
| AMLworld HI-Small accounts, raw features | AP | 0.13 (ridge) / 0.246 (encoder) | **0.29** | | FINAL STATUS 2 |
| AMLworld accounts, + structural features | AP | n/a | **0.416** (a third of the lift is a currency-count artefact) | | Second session, AML section |
| AMLworld pattern types, 80% training | macro-F1 | 0.705 | n/a | WL-SVM **0.797** | Status vs Phase 3 rules |
| AML federation, non-IID banks | macro mean AP | federated 0.280 vs local 0.178 | n/a | | FINAL STATUS 2 |
| Review loop, precision@200 (5 seeds) | P@200 | ridge with decay **0.656** | retrained 0.508 | random 0.076 | FINAL STATUS 2 |

## Graph classification (cleaned TU mirror, accuracy)

| Dataset | HV (GraphHD D=10000) | WL + linear SVM | Majority |
|---|---|---|---|
| MUTAG | **0.872** | 0.865 | 0.665 |
| PROTEINS | **0.727** | **0.727** | 0.596 |
| NCI1 | 0.632 | **0.758** | 0.500 |
| IMDB-BINARY | 0.668 | **0.720** | 0.500 |
| ENZYMES | 0.241 | **0.391** | 0.167 |

Source: `experiments/phase1/tu_official.out`. Standard (non-cleaned) splits were not available, so published numbers are not directly comparable.

## Entity resolution

| Benchmark | Metric | HV (best) | Dense | TF-IDF | Evidence |
|---|---|---|---|---|---|
| Abt-Buy | recall@1 | 0.684 (IDF-weighted MAP); 0.793 only with a dense vector bundled in | **0.781** | n/a | Status vs Phase 3 rules |
| DBLP-ACM | recall@1 | 0.988 | 0.982 | 0.984 | Phase 1 entries (saturated, all about 0.98) |
| WDC Products | | dense ahead by 3 to 10 points | | | FINAL STATUS |

## Multi-hop question answering (MetaQA knowledge base, oracle relation path, answer F1)

| Method | 1-hop | 2-hop | 3-hop |
|---|---|---|---|
| Pure hypervector memory, D=16384 | 0.975 | 0.969 | 0.590 |
| Pure hypervector memory, D=4096 | 0.980 | 0.892 | 0.305 |
| Hypervector shortlist + exact verification, D=16384 | n/a | 1.000 | 0.997 |
| Exact traversal | 0.980 | **1.000** | **1.000** |

## Search speed and size (synthetic or real vectors, as stated)

| Test | Result | Evidence |
|---|---|---|
| Lance Hamming IVF_FLAT, 2,000,000 records, nprobes 16 | 7.9 ms/query, overlap@10 0.988 (exact scan 1,771 ms; in-memory Hamming 60 ms) | FINAL STATUS 2 addendum |
| Sign codes vs product quantisation, 64 B, overlap@10 | sign codes **0.918** vs IVF-PQ 0.718 | ann_2bit entry |
| Sign codes vs product quantisation, 128 B, overlap@10 | sign codes (2 bits/dim) **0.947** vs OPQ + IVF-PQ 0.777 | ann_2bit entry |
| Sign codes vs HNSW, SQ8-HNSW and IVF-PQ on PUBLIC ogbn-arxiv features (169,343 x 128, 500 queries, 1 thread), overlap@10 / ms per query / index bytes per vector | HNSW float 0.995 / 0.21 ms / 768 B (ef 64); HNSW-SQ8 + exact rerank 0.995 / 0.64 ms / 384 B; **IVF-PQ + rerank 200: 0.926 / 0.57 ms / 16 B**; sign128 + rerank 200: 0.800 / 0.52 ms / 16 B (rerank 1000: 0.952 / 1.41 ms); sign512 + rerank 200: 0.976 / 2.1 ms / 64 B; exact scan 6.96 ms. Sign codes lose to HNSW on speed and to IVF-PQ at 16 B on this family | `ann_public_hnsw.out`, plan 2026-12-03 |
| Sign codes behind an index, same public vectors (overlap@10 / ms per query / index B per vector, exact re-rank 200) | 512-bit + binary IVF512 nprobe 64: 0.948 / 0.30 / 64; 512-bit + binary HNSW ef 64: 0.962 / 0.32 / 192; 128-bit + binary IVF nprobe 64: 0.774 / 0.17 / 16; 128-bit + binary HNSW: 0.802 / 0.26 / 144; float HNSW 0.995 / 0.21-0.28 / 768; multi-index hashing best 0.837 | `ann_public_binary_index.out`, `ann_public_multihash.py`, plan 2026-12-03 |
| Two-stage index, 100,000 complex records | 3.8-4.1 ms vs 167.6 ms exact, same recall | Phase 2 entries |

## Updates and deletion

| Test | HV sum-only ridge | Boosting |
|---|---|---|
| Delete 1% of rows (Elliptic++) | **6 s** (exact) | 131 s (retrain) |

## Not yet run (queued)

| Benchmark | Why |
|---|---|
| LDBC SNB traversal speed | Dropped as not applicable: our branch adds only the hypervector crate and leaves the lance-csr query engine unchanged (diff vs upstream is additive, 1 line removed), so this benchmark would re-measure upstream code. Rerun only if we change the engine. |

Note (YelpChi level+pair follow-up, 2026-12-01): 32k pairs 71.6, pairs+triples 70.7, neighbour std 68.7 vs 70.3 for 16k pairs at 8,192 buckets; the earlier 73.5 used 16,384 buckets, so bucket count matters more than pair or triple count. See HYPERVECTOR_PLAN.md.
Update: the YelpChi gain is from bucket count, not pair count: 16k pairs at 16,384 buckets 73.5; 32k pairs at 16,384 buckets 73.0.

| Sign codes tying float HNSW (ogbn-arxiv, public, 2026-12-03) | Ties accuracy, not speed/memory: rand 1024-bit binary HNSW + re-rank 500 = 0.995 at 1.28 ms vs float HNSW 0.995 at 0.27 ms; with the 512 B floats the index+floats memory equals HNSW's 768 B. PCA-whitened codes were worse (0.85). | `ann_public_tie.py` |

## HDC property tests (2026-12-04, public data; `experiments/phase4/`, plan section "the HDC Labs claims")

| Test | Metric | HV (best variant) | Best non-HV | Control without hypervectors |
|---|---|---|---|---|
| isolet one-pass stream | prequential acc | 0.884 (OnlineHD) | **0.891** (SGD) | |
| electricity one-pass stream | prequential acc | 0.769 | **0.916** (SGD on HDC features) | |
| covertype one-pass stream (100k) | prequential acc | 0.778 | **0.924** (SGD on HDC features) | |
| isolet class-incremental, no replay | test acc | **0.899** (OnlineHD) | 0.849 (Hoeffding tree) | nearest class mean 0.881 |
| har class-incremental, no replay | test acc | **0.867** (OnlineHD) | 0.572 (Hoeffding tree) | nearest class mean 0.842 |
| Language ID, 30% characters corrupted | acc | 0.843 (D=10,000) | 0.790 (naive Bayes) | **0.909** (trigram centroid) |
| Language ID, clean | acc | 0.954 | **0.995** (naive Bayes) | 0.972 |
| Adult income (clean / 4 fields corrupted) | AUC | 0.877 / 0.843 | **0.927 / 0.861** (LightGBM) | |
| Adult duplicate retrieval, 2 fields corrupted | recall@1 | 0.766 (raw sums; sign 0.697) | 0.711 (exact NN on raw) | **0.774** (field-match score) |
| ISOLET, TrainableHD D=256 int8 vs logistic | acc / analytic nJ | 0.951 / 254 | **0.962 / 25** | |
| HAR, TrainableHD D=256 int8 vs logistic | acc / analytic nJ | 0.972 / 225 | **0.982 / 5** | |
| TU graph classification: DD / PROTEINS / NCI1 | weighted F1 | 0.758 / **0.726** / **0.651** (GraphHD) | | **0.760** / 0.722 / 0.630 (log node count only) |
| MNIST incremental clustering (HDLouvain, 50% bootstrap) | NMI | 0.629 | **0.817** (full Louvain) | |
| Hyperdimensional Probe, Llama-3.2-1B | P@1 seen / unseen pairs | 0.525 / 0.001 | LLM top-1 0.341 | lookup table 0.460 / 0.000 |

## Entity-resolution head-to-head (2026-12-05; Leipzig public sets + 1M synthetic; `experiments/phase4/er_search.py`)

Recall@1 of each method's own ranking (in brackets: true match in its top 100). Indexed rows use Lance IVF_FLAT probing 20% of partitions.

| Set | Exact field-match scan | HDC raw-1024 | HDC sign-4096 | bge-small dense | Token blocking |
|---|---|---|---|---|---|
| DBLP-ACM | 0.991 | **0.994** | 0.993 | 0.989 | 0.969 (1.000) |
| Abt-Buy | 0.566 | 0.515 (0.857) | 0.310 (0.550) | **0.718 (0.998)** | 0.599 (0.996) |
| Amazon-Google | 0.467 | 0.528 (0.974) | 0.302 (0.837) | **0.642 (0.996)** | 0.480 (0.928) |
| DBLP-Scholar, indexed | 0.852 (full scan) | 0.892 (0.947) | 0.861 (0.910) | **0.979 (0.998)** | 0.937 (0.999) |
| Synthetic 1M, indexed (ms, B/record) | 1.000 (121 ms, full scan) | 0.979 (167 ms, 2,048 B) | 0.969 (10 ms, 512 B) | 0.971 (47 ms, 768 B) | **0.998 (5 ms, 108 B)** |
| Synthetic 1M, every field corrupted, found after re-ranking | 0.982 (full scan) | 0.956 brute force / 0.687 indexed | 0.954 / 0.674 | 0.416 / 0.339 | 0.501 (words); **0.994 (character trigrams, 19 ms, 561 B; threshold tuned on the queries)** |
| Names in 11 other scripts, 1M (Wikidata names, romanized queries), found after re-ranking | **0.569** (full scan) | 0.530 brute force / 0.230 indexed | 0.534 / 0.209 | 0.322 / 0.278 (multilingual on native script 0.454 / 0.271) | 0.215 (words); 0.482 (character trigrams, 10 ms) |
| Mostly numeric, 581k Covertype cells (noise, missing, wrong values), found after re-ranking | 0.629 (full scan) | 0.626 brute force / 0.642 indexed (29 ms) | 0.620 / 0.641 (4.5 ms, 512 B) | numbers as z-scores: 0.476 / 0.486; masked, error-capped: **0.859** unranked (51 ms exact scan) | binned field-pair blocking: 0.731 (10 bins, 12.5 ms); **0.755 (20 bins, 6.7 ms, 720 B)** |
