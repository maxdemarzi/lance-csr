# Hypervector results: one-page summary

Written for: the project owner and anyone reading this repository later. This is a reading guide; the numbers live in `SCOREBOARD.md` (latest per benchmark) and the history in `HYPERVECTOR_PLAN.md` (append-only). Datasets with unverified or restrictive terms (Elliptic, Elliptic++, WDC, cleaned TU mirror, Kaggle AMLworld page) appear below only as pointers; `DATASETS.md` lists the terms of each.

## Headline

No hypervector-specific accuracy or explainability advantage over a plain MLP, tuned boosting or an EBM was found on any real dataset tested. On the same features, the hypervector and sum-only ridge models tie with or trail boosting. The one effect that appears everywhere is **neighbour averaging** (mean of neighbour features, 1-2 hops): it is the largest lever on every graph dataset, for every model.

## What held up

| Claim | Evidence |
|---|---|
| Sign codes + exact re-rank beat PQ/OPQ at equal bytes in three internal-data families (on a public 128-d set IVF-PQ + re-rank wins at 16 B; a 512-bit code behind an index matches float HNSW's latency with a 12x smaller index at about 5 points lower overlap); Lance IVF_FLAT Hamming is 7.6x faster than brute force at 2M records (overlap 0.988) | earlier phases, `HYPERVECTOR_PLAN.md` |
| The sum-only ridge (A = F'F, B = F'y) gives exact federation, deletion and streaming. Deleting 1% of rows takes 6 s against 131 s to retrain | scoreboard rows on deletion and federation. The mechanism is already published; differential privacy on it failed. |
| Boosting on own + neighbour-mean features matches or beats published tree baselines with neighbour aggregation (XGB-Graph) on GADBench | Tolokers 58.2 vs 53.9, Questions 23.6 vs 18.2, T-Finance 89.9 vs 90.1 (AUPRC %, all 10 official masks), YelpChi / Amazon within 0-2 points, Weibo 98.0 vs 97.1, DGraph-Fin 4.40 vs 3.79 (single split, near base rate) |
| Level (thermometer) + hashed bound-pair encodings lift the sum-only ridge by 2-8 points | T-Finance 79 -> 88, YelpChi 62 -> 73.5. Gain comes from hash bucket count, not from more pairs or triples |
| My GCN / SGC runs reproduce published Planetoid numbers within about 1 point, so the harness is sound | `planetoid_hd2.out` |
| ogbn-arxiv: GraphSAGE 0.719 +- 0.001 (3 seeds); the sum-only ridge improves 0.655 -> 0.704 with 3-hop inputs, wider map and Correct-and-Smooth | `arxiv_ridge2.out` |

## What did not hold up, or is weaker than first reported

- **HDGL** (published hypervector graph method): the authors' recipe reproduces (79.1 / 70.9 / 76.0), but they fit on train + validation nodes while their baselines use train only. With equal labels a plain 2-hop ridge is 6-7 points above HDGL.
- **ogbg-molhiv**: the Morgan fingerprint forest is best on all 6 splits. The HV sketch ties with WL counts. Richer fingerprints help only the official split (0.809 -> 0.842), and that feature set was chosen by looking at test AUC, so I do not count it.
- **Level + pair encodings on temporal Elliptic++** (internal): no gain over the Fourier ridge (0.555 vs 0.610), and boosting is 0.723. Cause (validation overfit under temporal shift) is a hypothesis, not tested.
- **More encoding capacity on YelpChi** (32k pairs, triples, neighbour std): inside seed noise or worse. Only bucket count mattered (16,384 buckets: 73.5; 8,192: 70.3).
- **My MLP on YelpChi / Amazon** scores 58-61 / 91-92 against the published 47.7 / 87.3. Explained: GADBench trains full batch, one step per epoch; my MLP in that style reproduces 47-52 / 88-90 at 100-200 steps. The published MLP is under-trained, so it is a weak baseline, not evidence my MLP is wrong.
- **GADBench Questions, semi-supervised**: boosting with neighbour means (6.8) is below published XGBoost (9.1); neighbour means hurt there.

## Caveats that apply across the tables

- Own implementations, not the benchmark authors' code. Splits follow GADBench's released masks where available (all 10 fully supervised and all 10 semi-supervised for Reddit, Tolokers, Questions, T-Finance, Weibo; 3 + 3 for T-Social; 1 for DGraph-Fin); YelpChi / Amazon use my 70/10/20 split over 3 seeds because the protocol had to be inferred.
- Published GADBench numbers are tuned by a 100-trial random search (Table 4) or use default hyperparameters (Table 11, semi-supervised). Mine pick among 3 boosting configs by validation AUPRC.
- Elliptic (internal): rebuilt GADBench's own split from the public preprocessing notebook (train step <= 25, validation 26-34, test > 34). Boosting with neighbour means 80.0 AUPRC against published XGB-Graph 77.8 and RF-Graph 78.9, one fixed split. Neighbour means help boosting by about 1.5 points and hurt the ridge badly (47.5 to 30.0).
- All AML results are on synthetic data. Real bank-style data, buyer-demand evidence, cross-bank neighbour federation and a privacy mechanism that keeps accuracy remain open and need outside input.
- Weibo semi-supervised: boosting with neighbour means (85.7-87.1) is far above published XGBoost / NA (62.1 / 69.3) and level with published GCN (86.0); the gap to NA is large and rests on my own aggregation and 3 boosting configs against default hyperparameters.
- T-Social (5.8M nodes): the first boosting run (1+2-hop means, 3 configs) gave 92.7 AUPRC fully supervised, 4.6 below published XGB-Graph (97.3). Adding node degree (+2) and a bigger boosting config (+3) gives 98.3 over masks 0-2, 0.7 above published. Semi-supervised 40.4 (masks 34.8 / 53.0 / 33.4) with the original features against published XGBoost 6.1 and BGNN 58.2. Re-running Tolokers, T-Finance, Questions, Weibo and Reddit with the bigger config and degree changed results by at most 0.9 points (inside the spread across masks), so the other margins over published numbers are not inflated by under-tuning; T-Social, with 2.3M training rows, is the exception.
- DGraph-Fin comes from a third-party Hugging Face copy (the official site was down); its licence is not stated, so the data itself is not redistributed.
- DGraph-Fin semi-supervised (10 draws): boosting 2.17 AUPRC with degree (own 2.06) against a 1.26% base rate; no published number compared.

## Where to start reading

1. `SCOREBOARD.md` for current numbers.
2. `HYPERVECTOR_PLAN.md`, the "FINAL STATUS" sections, then the dated entries from 2026-11-30 onward.
3. `experiments/phase3/` for scripts; each has a docstring with its protocol and a matching `.out` file (the `.out` files are git-ignored).

## Follow-up 2026-12-04: the properties HDC's advocates claim (public data, `experiments/phase4/`)

| Claim | What held up | What did not |
|---|---|---|
| Real-time learning | No forgetting when classes arrive one at a time (isolet 0.887 vs SGD 0.413) | Loses to plain SGD on every one-pass stream; a nearest-class-mean model without HDC also does not forget |
| Robust to messiness | Language ID degrades gracefully (0.954 to 0.843 at 30% corrupted characters) | A centroid on plain trigram counts degrades less (0.972 to 0.909) |
| Composability | Resonators factor 3 bound factors from 8M combinations (D=8,000, 96.5%); schema-free analogy up to about 10 roles | Capacity drops sharply past that |
| Interpretable (probing an LLM) | | The Hyperdimensional Probe recalls memorised pairs: 0.525 on seen pairs, 0.001 on unseen pairs, independent of the LLM's own correctness |
| Low power | The best HDC classifier (TrainableHD, D=256) is within about 1 point of logistic regression | It still costs 10-45x the energy per inference (analytic) |
| All at once | One encoding classifies, retrieves, decodes (100%), explains and deletes exactly | Best at none: AUC 0.877 vs LightGBM 0.927 |

Second pass, the same day (every HDC Labs research post checked): raw-sum bundles (their convention) double analogy capacity and beat exact NN at finding corrupted duplicates, but the field-match score they approximate does slightly better. On five of six TU graph benchmarks, node count alone is within 2 F1 points of GraphHD. HDLouvain's incremental clustering is 3-7x faster than full Louvain but loses about 20 NMI points on MNIST.

## Follow-up 2026-12-05: entity-resolution head-to-head (`experiments/phase4/er_search.py`)

Raw-sum HDC in a Lance vector index against token blocking, a small text-embedding model (bge-small) and an exact field-match scan, on DBLP-ACM, Abt-Buy, Amazon-Google, DBLP-Scholar and 1M synthetic person records. Searched exhaustively, HDC ties or beats the field-match score it encodes. Behind an IVF index it loses 6-30 points of recall unless probed widely. Token blocking gets 0.9995 at 1M after re-ranking, at 5 ms and 108 B per record; the best indexed HDC gets 0.969 at 10 ms and 512 B. The embedding model wins on product text. No clear win for HDC, so the hypervector layer stays an experiment (HV_REPORT section 3.5).
Heavier corruption (every field of every query) breaks word-token blocking (0.50) and the embedding model (0.42), while exhaustive HDC holds at 0.956. But behind an index HDC drops to 0.69 at best, and blocking on character trigrams keeps 0.994 at 19 ms (threshold tuned on the queries; 0.749 untuned, still above indexed HDC). The verdict stands.
Names in 11 other scripts (real Wikidata name pairs, queries romanized by a generic library): every method fails on Arabic, Persian, Hebrew and Japanese because the romanization loses the information. Exhaustive HDC roughly ties the exact scan (0.53 vs 0.57) but collapses behind an index (0.23); trigram blocking gets 0.48 at 10 ms. Profiling with stax showed Lance's float16 brute-force scan is about 3x slower than an in-memory scan, which does not change the conclusion.
Mostly numeric records (581k Covertype cells with noisy, missing and wrong values) looked like HDC's best case: its level encoding beat mean-filled numbers by about 15 points and indexes well (sign codes 0.641 at 4.5 ms, 512 B). A follow-up closed that niche: a z-score distance that skips missing fields and caps each field's error finds 0.859, blocking with 20 bins finds 0.755 at 6.7 ms, and HDC with 128 levels reaches only 0.675-0.687. HDC has no remaining advantage on numeric records.
