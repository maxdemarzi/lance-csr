# Hypervectors on lance-csr: changes, test results, business case, pros and cons

Public repository `maxdemarzi/lance-csr` (the work was done on the `hv/sota` branch, now merged into `main`), as of 2026-12-05. Some datasets have unverified or restrictive terms (Elliptic, Elliptic++, WDC, the cleaned TU mirror, the Kaggle AMLworld page, the Hugging Face copy of DGraph-Fin); this report describes their results without values, and `DATASETS.md` lists the terms of each. The raw data is never committed. Full evidence: `SCOREBOARD.md` (latest numbers), `HYPERVECTOR_PLAN.md` (append-only log), `RESULTS_SUMMARY.md` (one-page guide).

## 1. Bottom line

- No accuracy or explainability advantage for hypervectors was found on any real dataset. Against tuned gradient boosting, a plain MLP and an interpretable boosting model (EBM), the hypervector and sum-only ridge models tie or trail on the same features.
- The biggest accuracy lever in every graph experiment was not the model family but **neighbour averaging** (mean of neighbour features over 1-2 hops), which helps boosting just as much. The graph engine, not the hypervector layer, is the stronger asset.
- A follow-up (section 3.4) tested the properties HDC's own advocates claim, and checked our implementation against every HDC Labs research post. Two properties held up: learning new classes one after another without forgetting, and composing and decoding structured records (factoring bound vectors, schema-free analogy, exact field decoding). But each time, a control without hypervectors matched or beat HDC: a centroid on the raw features, or a plain field-match score. HDC's contribution is to pack that behaviour into one fixed-width vector. Four claims failed:
  - **Low power:** the best HDC classifier is about 1 point less accurate than a linear model and costs 10-45x the energy.
  - **Graph classification:** node count alone nearly matches GraphHD on five of six standard benchmarks.
  - **LLM interpretability:** a published HDC probe recalls memorised word pairs rather than reading the model.
  - **Incremental clustering (HDLouvain):** 3-7x faster, but about 20 points of cluster quality (NMI) lost.
- The strongest remaining business case was operational: fuzzy matching of mixed-type records inside a vector index. A head-to-head on four public entity-resolution benchmarks and 1M synthetic person records (section 3.5) **did not support it**. HDC compresses the field-match score into one vector faithfully, but its vectors index poorly. Plain token blocking (an inverted index on words) found as many true matches or more on four of five sets, at least 2x faster than HDC behind an index and in a fifth of the bytes or less; a small text-embedding model won on product data. With every field of every query corrupted, word blocking and embeddings broke down and HDC held up, but only by exhaustive search; blocking on character trigrams still beat it (0.994 against 0.956, 6-25x faster). Names in other scripts defeated every method (the limit is romanization). Mostly numeric records came closest at first, because HDC indexes well there, but a follow-up removed that niche: a plain numeric distance that skips missing fields and caps each field's error found 0.86 against HDC's best 0.69, and blocking on narrower bins found 0.76 at 6.7 ms.
- What is left is narrow: compact codes where memory per vector is the binding constraint, and models that delete and merge exactly (section 4). Neither needs hypervectors specifically. The recommendation is to keep the hypervector layer an experiment (section 6).

## 2. What changed in the original repo

Everything is additive. The upstream crates (`lance-csr`, `lance-csr-benches`, `lance-csr-python`) are untouched; the only edit to existing files is a workspace member line in `Cargo.toml` (plus lockfile entries). 153 commits on top of upstream commit 47a94c7: about 5,500 lines of Rust and Python bindings, 14,200 lines of experiment code, plus documentation.

| Area | Where | What it is |
|---|---|---|
| Rust crate `lance-csr-hv` | `crates/lance-csr-hv/src` | Hypervector layer for entities stored in Lance tables: bipolar/binary encoders with bind, bundle, permute (`lib.rs`); two-stage index with Hamming candidate scan, exact cosine re-rank, per-fact attribution and incremental update/remove (`index.rs`); the same for complex vectors (`cindex.rs`); fractional power encoding for numeric features (`fpe.rs`); quantile scaler (`scaler.rs`); Lance save/load (`store.rs`, feature `lance`); `ridge.rs`, the sum-only ridge that keeps only A = F'F and B = F'y |
| Python package | `crates/lance-csr-hv-python` | maturin bindings for the index, with pytest tests (9 pass) |
| Examples | `crates/lance-csr-hv/examples` | scale, search, update, entity-resolution and graph demos, plus a Lance IVF_FLAT Hamming scale test (2M records) |
| Experiments | `experiments/phase1..3` | Benchmarks against baselines on public and internal datasets (ogbn-arxiv, Planetoid, ogbg-molhiv, GADBench, entity resolution, synthetic AML, federation, deletion) |
| Documentation | `HYPERVECTOR_PLAN.md`, `SCOREBOARD.md`, `RESULTS_SUMMARY.md`, `DATASETS.md`, crate README | Append-only log, latest-score table, summary, dataset licence notes |

Quality gates run on the Rust crate: format, clippy with warnings denied, 64 tests with the `lance` feature and 11 Python tests, with a CI workflow for both. Two adversarial reviews found and fixed, among others, an unchecked append that could write duplicate ids, Python-visible panics from bad numeric input, silent integer overflow, and an empty-index save that could not be loaded back. Id-taking index methods now have `try_*` variants that return errors; the plain methods still panic on misuse.

## 3. Test results

All accuracy numbers are my own implementations, not the benchmark authors' code, and use fixed splits as stated. Higher is better.

### 3.1 Search and storage (the clearest wins)

| Test | Result |
|---|---|
| Sign codes with exact re-rank vs product quantisation, overlap@10, 64 bytes | 0.918 vs IVF-PQ 0.718 |
| Same, 128 bytes (2 bits per dimension) | 0.947 vs OPQ + IVF-PQ 0.777 |
| Lance IVF_FLAT Hamming vs brute-force scan, 2M records | 7.6x faster, overlap 0.988 |
| Deleting 1% of training rows from the sum-only ridge | 6 s, against 131 s to retrain |

Sign codes beat PQ in three vector families tested (512, 512 and 256 dimensions, internal-data vectors). On a public low-dimensional set the result reverses: ogbn-arxiv features (169,343 x 128 dimensions, 500 queries, one thread), overlap@10 with the exact top-10 / ms per query / index bytes per vector:

| Method | Overlap@10 | ms/query | Index B/vec |
|---|---|---|---|
| Exact float scan | 1.000 | 6.96 | 512 |
| HNSW float (M32, ef 64) | 0.995 | 0.21 | 768 |
| HNSW over 8-bit vectors + exact re-rank 100 | 0.995 | 0.64 | 384 |
| IVF-PQ 16 B + exact re-rank 200 | 0.926 | 0.57 | 16 |
| Sign codes 128 bit (16 B) + re-rank 200 / 1000 | 0.800 / 0.952 | 0.52 / 1.41 | 16 |
| Sign codes 512 bit (64 B) + re-rank 200 | 0.976 | 2.1 | 64 |

That table gave sign codes only a flat scan. Putting them behind an index (binary IVF with 512 lists, binary HNSW; same vectors and queries) changes the picture for the 512-bit code but not the 128-bit one:

| Indexed sign codes + exact re-rank 200 | Overlap@10 | ms/query | Index B/vec |
|---|---|---|---|
| 512-bit, binary IVF, 64 of 512 lists probed | 0.948 | 0.30 | 64 |
| 512-bit, binary HNSW (ef 64) | 0.962 | 0.32 | 192 (code plus graph) |
| 512-bit, flat scan (for reference) | 0.976 | 1.21 | 64 |
| 128-bit, binary IVF, 64 lists probed | 0.774 | 0.17 | 16 |
| 128-bit, binary HNSW (ef 64) | 0.802 | 0.26 | 144 |

Reading: indexing removes the speed gap for 512-bit codes at about 5 points lower overlap; it does not rescue 128-bit codes.

Can sign codes tie HNSW's 0.995? On accuracy yes, on speed and memory no (random-projection codes, exact re-rank, same queries):

| Sign codes | Overlap@10 | ms/query | Index B/vec |
| --- | --- | --- | --- |
| 512-bit flat scan, re-rank 500 | 0.995 | about 1.8 | 64 |
| 1024-bit flat scan, re-rank 200 | 0.997 | about 4.9 | 128 |
| 1024-bit binary HNSW (ef 256), re-rank 500 | 0.995 | 1.28 | 256 |
| 2048-bit binary HNSW (ef 128), re-rank 500 | 0.996 | 1.04 | 384 |
| Float HNSW (reference) | 0.995 | 0.27 | 768 |

The tying setups are about 4 to 5 times slower than float HNSW, and because the re-rank needs the 512 B float vectors, a 1024-bit index plus floats (768 B) uses the same memory as float HNSW. PCA-whitening the vectors before coding made codes much worse (0.851 vs 0.995 at 512 bits); a rotation learned without whitening is untested. The flat-scan timings are noisy (busy machine). One dataset, one run.

Overall: A 512-bit code behind IVF answers in 0.30 ms, about the speed of float HNSW (0.21 to 0.28 ms), with a 64-byte index instead of 768 and about 5 points lower overlap (0.948 vs 0.995). At 128 bits indexing cannot rescue the recall. So the sign-code case is a memory-for-recall trade on high-dimensional codes, not a speed or accuracy win; with plentiful memory HNSW still dominates. Caveats: every re-ranked variant also needs the float vectors (512 B each) in RAM or on disk, which the index column does not count; multi-index hashing was weak (best 0.837, and slower at that setting); one dataset, one run, FAISS binary indexes rather than the Lance index.

### 3.2 Prediction (fraud and graph benchmarks)

GADBench, AUPRC %, mean over all 10 official masks unless noted (T-Social: 3). Boosting uses own + 1- and 2-hop neighbour means. XGB-Graph is the published tree baseline with neighbour aggregation (tuned, Table 4).

| Dataset (fully supervised) | Sum-only ridge | MLP | Boosting | Published XGB-Graph |
|---|---|---|---|---|
| Tolokers | 50.6 | 53.8 | 58.2 | 53.9 |
| Questions | 8.7 | 18.0 | 23.6 | 18.2 |
| T-Finance | 79.0 | 85.6 | 89.9 | 90.1 |
| Weibo | 92.2 | 94.5 | 98.0 | 97.1 |
| T-Social (3 masks, with degree and bigger config) | 56.0 | n/a | 98.3 | 97.3 |
| Reddit (no signal; base rate about 3%) | 6.8 | 6.5 | 6.6 | 5.3 |

Reading: boosting matches or beats the published tree baselines, and the ridge trails boosting everywhere. The semi-supervised setting (100 labels) shows the same pattern, e.g. T-Finance boosting 77.9 against published XGBoost 70.9; Questions is the exception, where neighbour means hurt (6.8 vs published 9.1). YelpChi and Amazon: boosting within 0-2 points of the published tree results.

Hypervector-style encodings, tried to close the gap: a level (thermometer) code with hashed bound feature pairs lifts the sum-only ridge by 2-8 points (T-Finance 79 to 88, YelpChi 62 to 73.5). The gain comes from the hash bucket count (16,384 buckets: 73.5; 8,192: 70.3), not from more pairs or triples. Boosting stays ahead.

Other benchmarks:
- ogbn-arxiv (accuracy): GraphSAGE 0.719, MLP 0.691, sum-only ridge 0.655, improved to 0.704 with 3-hop inputs, a wider map and Correct-and-Smooth. My GCN/SGC reproduce published Planetoid numbers within about 1 point.
- HDGL (published hypervector graph method): reproduces from the authors' code (79.1 / 70.9 / 76.0), but they fit on train plus validation nodes while the baselines use train only. With equal labels a plain 2-hop ridge is 6-7 points higher.
- ogbg-molhiv: a Morgan fingerprint forest is best on all 6 splits; the hypervector sketch ties with WL counts.
- Internal datasets (values omitted): boosting with neighbour and transaction aggregates led on Elliptic and Elliptic++; hypervector-style models won only on a temporal graph's own features before aggregation; no gain from level + pair encodings there.
- Synthetic AML: structural features lifted boosting from 0.288 to 0.416 (partly a generator artefact). Federated sum-only ridge across non-IID banks: macro AP 0.280 against 0.178 for local models. Synthetic, so it shows the mechanism works, not that it works on real banks.

### 3.3 Checks that changed conclusions

- Published MLP numbers on YelpChi / Amazon (47.7 / 87.3) looked beatable by my MLP (61 / 91). Cause found: GADBench trains full batch, one step per epoch; my MLP in that style gives 47-52 / 88-90 at 100-200 steps. Their MLP is under-trained; this is not a flaw in my MLP.
- A bigger boosting config and node degree changed five datasets by at most 0.9 points, so margins over published numbers are not under-tuning artefacts. T-Social (2.3M training rows) is the exception (+3 and +2 points).
- Differential privacy on the sum-only ridge failed to keep accuracy.

### 3.4 The properties HDC's advocates claim (added 2026-12-04; public data; `experiments/phase4/`)

| Claim | Test | Result |
|---|---|---|
| Real-time learning | One pass, test-then-train, on 4 public streams vs SGD, Hoeffding trees, adaptive random forest | HDC loses to plain SGD on every stream (isolet 0.884 vs 0.891, electricity 0.769 vs 0.912, covertype 0.778 vs 0.916); wins only on the first 1% of samples (few-shot) |
| ... without forgetting | Classes arrive one block at a time, no replay | **HDC keeps 0.887 (isolet) / 0.867 (har); SGD falls to 0.41 / 0.36, random forest to 0.07 / 0.17.** But nearest-class-mean on raw features (no HDC) also keeps 0.86-0.88 / 0.79-0.84 |
| Robust to messiness | Language ID with 0-30% of characters corrupted | HDC 0.954 to 0.843; naive Bayes 0.995 to 0.790. But the same centroid on plain trigram counts goes 0.972 to **0.909**, so the robustness comes from the centroid, not the hypervectors |
| Composability | Resonator factorisation of 3 bound factors, unknown roles | D=8,000 recovers an 8M-combination product 96.5% of the time with about 1/80 of the work of exhaustive search; tolerates 10% bit noise. Analogy queries without a schema, with records kept as raw sums (HDC Labs' convention), work up to about 20 roles per record at D=10,000 (0.907; sign-thresholded records only reach 0.318) |
| Interpretable (of another model) | Hyperdimensional Probe on Llama-3.2-1B, with controls | Probe recovers the answer 37% of the time, but 52% on word pairs seen in training and **0.1% on unseen pairs**, and equally often whether the LLM was right or wrong: it recalls memorised pairs, it does not read the model's answer |
| Low power | ISOLET / HAR, analytic edge energy per inference | The strongest HDC classifier (TrainableHD, learned encoder, D=256, int8) reaches 0.951 / 0.972 at about 254 / 225 nJ; logistic regression reaches 0.962 / 0.982 at about 25 / 5 nJ. So HDC is within about 1 point of accuracy but costs 10-45x the energy. (A first run with a fixed ID-level encoder, 0.90 at 910 nJ, was a weak baseline.) |
| All at once | One Adult-census encoding doing classify, retrieve, decode, explain, delete | Does every job acceptably: decode 100%, exact deletion and attribution built in. With raw sums, retrieval of corrupted duplicates beats exact NN on raw features (0.766 vs 0.711 at 2 fields corrupted), but the symbolic field-match score it approximates does slightly better (0.774). Classification trails LightGBM (AUC 0.880 vs 0.927) |
| Graph classification (GraphHD family) | Official TUDataset, 100 splits, plus a control the papers never ran | log(node count) alone is within 0-2 F1 points of GraphHD on DD, PROTEINS, NCI1, MUTAG and PTC_FM (DD 0.760 vs 0.752); only ENZYMES needs structure. GraphHD-Order as released depends only on node count (identical codes for 100% of same-size pairs) |
| Incremental clustering (HDLouvain) | MNIST 70k with labels, bootstrap + threshold assignment | 3-7x faster than full Louvain but NMI 0.57-0.63 vs 0.82, hundreds of fragments vs 13 clusters, and poor on classes that arrive late (NMI 0.19-0.29 vs 0.67) |

These rows include a second pass that checked every HDC Labs research post against our implementation (plan log, 'checking our work against every HDC Labs research post'). Two bugs were found and fixed in my own code during the first pass: the resonator decode, which had ignored a sign ambiguity, and a tie-break vector shared by all records in the analogy test. Both had made HDC look worse. The CPU energy measurements (RAPL) are logged, but they mostly measure implementation quality, so only the analytic estimate is quoted.

### 3.5 Entity-resolution head-to-head (added 2026-12-05; public data plus synthetic; `experiments/phase4/er_search.py`)

Each method proposes 100 candidates per query, and the same exact field-match score then picks the best of them. Methods compared:

- the exact field-match score by full scan (the quality ceiling HDC approximates);
- HDC raw sums and their sign bits in Lance, at D = 1,024 and 4,096;
- bge-small-en-v1.5 text embeddings in Lance;
- schema-agnostic token blocking: an inverted index on word tokens, with oversized blocks dropped.

With 20k+ references, Lance was tested both by brute force and with an IVF_FLAT index probing 5% and 20% of its partitions.

| Set (references) | Exact scan | HDC raw-1024 | HDC sign-4096 | Dense (bge-small) | Token blocking |
|---|---|---|---|---|---|
| DBLP-ACM (2.3k), recall@1 | 0.991 | 0.994 | 0.993 | 0.989 | 0.969 (1.000 in top 100) |
| Abt-Buy (1.1k), recall@1 / in top 100 | 0.566 | 0.515 / 0.857 | 0.310 / 0.550 | **0.718 / 0.998** | 0.599 / 0.996 |
| Amazon-Google (3.2k), recall@1 / in top 100 | 0.467 | 0.528 / 0.974 | 0.302 / 0.837 | **0.642 / 0.996** | 0.480 / 0.928 |
| DBLP-Scholar (64k), recall@1 brute force | 0.852 | 0.913 | 0.910 | **0.980** | 0.937 (0.999 in top 100) |
| DBLP-Scholar, recall@1 with IVF at 5% / 20% probed | | 0.617 / 0.892 | 0.619 / 0.861 | 0.970 / 0.979 | |
| 1M person records, recall@1 brute force (ms) | 1.000 (121) | 1.000 (2,283) | 1.000 (367) | 0.998 (899) | **0.998 (5)** |
| 1M, recall@1 with IVF at 5% / 20% probed (ms) | | 0.935 / 0.979 (50 / 167) | 0.917 / 0.969 (6 / 10) | 0.944 / 0.971 (17 / 47) | |
| 1M, every field corrupted: found after re-ranking, brute force / IVF at 20% probed | 0.982 | 0.956 / 0.687 | 0.954 / 0.674 | 0.416 / 0.339 | 0.501 (words); **0.994 (character trigrams, 19 ms)** |
| 1M, names in 11 other scripts (Wikidata), found after re-ranking, brute force / IVF at 20% probed | **0.569** | 0.530 / 0.230 | 0.534 / 0.209 | 0.322 / 0.278 (multilingual model on the native script: 0.454 / 0.271) | 0.215 (words); 0.482 (character trigrams, 10 ms) |
| 581k mostly numeric records (Covertype; noise, missing and wrong values), found after re-ranking, brute force / IVF at 5% probed | 0.629 | 0.626 / 0.642 | 0.620 / **0.641 (4.5 ms)** | numbers themselves as a vector: 0.476 / 0.486; skipping missing fields, error capped: **0.859 unranked** (0.727 re-ranked, 51 ms exact scan) | binned field-pairs, 10 bins: 0.550 (3.6 ms, 1% purge) / 0.731 (12.5 ms, 3% purge); 20 bins: **0.755 (6.7 ms, 1% purge)** |
| Bytes per record in the index | 0 | 2,048 (float16) | 512 | 768 | 100-250 (words), 561 (trigrams), 720 (binned pairs) |

What this shows:
- **The encoding works.** Searched exhaustively, HDC matches the exact field-match scan, and as a ranking it beats the scan on Amazon-Google and DBLP-Scholar (by about 6 points each).
- **The indexing does not.** HDC vectors cluster poorly. With 5% of partitions probed, HDC loses 30 points on DBLP-Scholar and 6-9 points at 1M; dense embeddings lose 1 and 5 points. Holding recall needs a wide probe, which can cost more time than the full scan HDC was meant to replace (raw-1024 at 1M: 167 ms against 121 ms).
- **Token blocking is the better candidate generator on structured records:**
  - it puts the true match in its top 100 on 93-100% of queries on every set;
  - it takes 1-5 ms per query and 100-250 B per record;
  - after re-ranking it gets 0.9995 at 1M.

  HDC beats it on candidate recall only on Amazon-Google (0.974 vs 0.928), and a dense model beats both there (0.996).
- **On product text, a small embedding model beats the field-match score itself** (0.718 vs 0.566 on Abt-Buy), so HDC, which approximates that score, cannot win there.
- **Heavy corruption breaks word blocking and embeddings, not HDC, but trigram blocking wins.** With a typo in about half of all words, one changed digit in every zip, phone and birth date, and missing or wrong state and gender:
  - word-token blocking keeps only 0.50 of the true records, and embeddings only 0.42 even by exhaustive search;
  - exhaustive HDC keeps 0.956, though behind an index it falls to 0.69 at best;
  - blocking on character trigrams (the standard typo-tolerant variant) keeps 0.994 at 19 ms per query and 561 B per record, beating the exact scan itself (0.982).

  Its threshold for dropping common trigrams was tuned on these queries; at the untuned setting (blocks above 1% of records dropped) it keeps 0.749 at 6 ms, still above every indexed HDC setting.
- **Names in other scripts defeat every method, because the problem is romanization.** Queries gave real people's names from Wikidata in their native script, romanized by a generic library. Everything does well on Greek and Russian. Everything does poorly on Arabic, Persian and Hebrew, where the library drops the vowels ("Youssef Fares" becomes "ywsf frs"), and on Japanese, where kanji are read as Chinese. Exhaustive HDC roughly ties the exact scan (0.530 vs 0.569) and is a few points above trigram blocking (0.482), but it collapses behind an index (0.23), and exhaustive search costs seconds per query against 10 ms. A multilingual embedding model reading the native script helps on Arabic, Persian and Hebrew but fails on Chinese, Korean and Thai. The fix is a name-aware romanizer per script, not a different vector encoding.
- **Mostly numeric records looked like HDC's best case, until the baselines were fixed.** On 581k Covertype map cells with noisy, missing and wrong values, HDC's graded level encoding beats the numbers themselves as a vector by about 15 points (0.64 vs 0.49), because a missing or wrong field costs only that field. Numeric HDC records also index well: an IVF index loses nothing. Sign-4096 codes behind an index find 0.641 at 4.5 ms and 512 B, ahead of the exhaustive exact scan (0.629) and of binned blocking at the same speed (0.550). But blocking on pairs of binned fields with a looser threshold finds 0.731 at 12.5 ms and 720 B, the best of all methods. A follow-up (`experiments/phase4/numeric_followup.py`) tested the three factors left open, and all three went against HDC. A z-score distance over only the fields the query has finds 0.683 after re-ranking (against 0.486 mean-filled); capping each field's error at half a standard deviation, plus a small cost per category mismatch, finds 0.859 as its own first answer, from an exact scan of 40 bytes per record (the cap was picked from four preset settings on the test queries, so this is slightly optimistic). Blocking with 20 bins instead of 10 keeps the true cell among the candidates 99.6% of the time and finds 0.755 at 6.7 ms. More HDC levels help only a little (0.636 at 32 levels to 0.675 at 128 for sign codes; 0.687 for raw sums at 36 ms). The coarse field-match re-ranker is now the limit (about 0.75 even with every true cell among the candidates), so the earlier "ceiling" of 0.629 was a limit of that score, not of the task. HDC has no remaining advantage on numeric records.
- **Sign codes depend on the data.** They lose 25-30 points against raw sums on product text but nothing on bibliographic or person records. At 1M, sign-4096 behind IVF is the best indexed HDC result (0.969 at 10 ms and 512 B), still behind blocking.

Caveats:
- Nicknames were not tested.
- The heavy-corruption run shared the machine with other jobs, so its latencies are inflated; recall is unaffected.
- Brute-force latencies are mostly Lance's float16 scan path. Profiling with stax showed it reads float16 values one word at a time and re-reads the table on every query, about 3x slower than an in-memory scan. Even at memory speed, raw-sum HDC over 1M records would take about 0.7 s per query.
- The multi-script brute-force rows use 500 queries, so differences of a few points there are within noise.
- Lance ran single-threaded on the three small sets and multi-threaded on the two large ones, so compare latencies only within a set.
- Only IVF_FLAT was tested; no HNSW for HDC vectors.
- One synthetic seed.

## 4. The business case for hypervectors

What a buyer would actually pay for, ranked by how well the evidence supports it:

1. **Fuzzy matching of mixed-type records inside a vector index** (entity resolution, deduplication, case and pattern matching), with lance-csr confirming candidates exactly. This was the leading case, and the head-to-head in section 3.5 weakened it.
   - For: raw-sum HDC carries a field-match score into one fixed-width vector faithfully. Searched exhaustively, it ties the exact score on 1M person records and beats it as a ranking on two public benchmarks. The same vectors answer analogy queries and decode every field back out (100%).
   - Against:
     - HDC vectors index poorly: an IVF index loses 6-30 points of recall unless it probes widely, and then it is no faster than a full scan.
     - A plain token-blocking index with field-match re-ranking finds as many true matches or more on structured records, at least 2x faster than indexed HDC, in 100-250 B per record against 512-2,048 B.
     - On product text, a small embedding model is better than the field-match score that HDC approximates.
   - Heavy corruption of every field did not revive it: word blocking and embeddings broke down, but trigram blocking kept 0.994 against exhaustive HDC's 0.956.
   - Names in other scripts did not revive it either: the limit there is romanization, and HDC inherits it.
   - Mostly numeric records came closest, but a missing-aware, error-capped numeric distance (0.859) and finer binned blocking (0.755 at 6.7 ms) both beat HDC's best setting (0.687).
   - What could still revive it: workloads where a few milliseconds per query matter more than the last 9 points of recall, or a vector index that suits HDC better than IVF_FLAT.
2. **Compact similarity search where memory per vector is the binding constraint.** 512-bit sign codes behind an index match float HNSW's latency with a 12x smaller index, at about 5 points lower overlap. Sign codes beat PQ at equal bytes in three internal-data vector families, but not on a public 128-dimensional set, and 128-bit codes do not hold up (section 3.1). A niche, not a headline.
3. **Models that can forget and merge exactly.** Because the sum-only ridge keeps only sums, removing a customer's rows is a subtraction (6 s versus 131 s retraining at 1%). Banks can contribute statistics instead of rows, and streaming updates are exact. This matters for data-deletion obligations and multi-bank collaboration. Evidence: mechanism verified; synthetic federation shows a gain for small banks. Gaps: the mechanism is already published (classical ridge on sufficient statistics), differential privacy on it failed, boosting can also be federated by score averaging at a small loss, and no real bank data was tested.
4. **Adding classes without retraining or forgetting** (new fraud typologies, new product categories). HDC keeps 0.89 when classes arrive one at a time, where SGD drops to 0.41. But a nearest-class-mean model without hypervectors keeps 0.86-0.88, so this is a convenient property of the same memory, not a moat.
5. **Per-fact attribution.** A match score is an exact sum of per-field contributions, which suits audit trails. That exactness is by construction; nothing showed it beats EBM or tree explanations, and no human-judged study was done.
6. **Lance-native storage.** Vectors sit in Lance tables beside the graph data lance-csr already serves, so one store handles traversal, vector search and updates. A product-fit argument, not a measured one.

What the evidence does not support, and what a buyer running controls would find:
- **Better accuracy** for fraud or graph models: boosting on neighbour-aggregated features is ahead.
- **Low power or edge deployment:** the best HDC classifier (TrainableHD, D=256) is about 1 point less accurate than logistic regression and costs 10-45x the energy per inference on ISOLET and HAR.
- **HDC graph classification** on TU-style benchmarks: node count alone is within 0-2 F1 points of GraphHD on five of six.
- **LLM interpretability through an HDC probe:** 0.1% on word pairs not seen in training.
- **Incremental clustering in place of full clustering:** NMI 0.57-0.63 vs 0.82 on MNIST, and poor on late-arriving classes.
- **Entity resolution in place of blocking:** on four public benchmarks and 1M synthetic records, token blocking (structured records) and a small embedding model (product text) beat HDC on recall, latency and bytes once an index is used.

No item on this list is yet a product. If hypervectors are positioned at all, it should be as an experimental encoding for mixed-type records, never as "better accuracy", "lower power" or "better entity resolution".

Open items that need outside input: a buyer's own matching data, especially where blocking fails; buyer-demand interviews, real bank-style data (none public), cross-bank neighbour federation, and a privacy mechanism that keeps accuracy.

## 5. Pros and cons

| Pros | Cons |
|---|---|
| Sign codes + exact re-rank beat PQ/OPQ at equal bytes in three internal-data families (0.918 vs 0.718 at 64 B) | No accuracy advantage over boosting or a plain MLP on any real dataset |
| Fast approximate search: 7.6x over brute force at 2M records on Lance, overlap 0.988 (but HNSW is faster still on a public 128-d set) | Sum-only ridge trails boosting on every fraud table (e.g. YelpChi 61.7 vs 92.2) |
| Exact federation, deletion and streaming for the ridge; deletion about 20x faster than retraining | The federation/deletion mechanism is already published; differential privacy on it failed |
| Tiny, simple models; sums are easy to audit and merge | Level + pair encodings need large hash tables (16k buckets) to help, and still trail boosting |
| Exact per-fact attribution of match scores | Explainability advantage over EBM/trees not demonstrated; no human evaluation |
| Native fit with Lance tables and the lance-csr graph stack | Published hypervector graph results (HDGL) did not hold under equal label budgets |
| Additive code: upstream crates untouched, easy to rebase or drop | Own implementations only; not the benchmark authors' code; several splits inferred; the plain index methods still panic on a bad id (`try_*` variants return errors) |
| No catastrophic forgetting when classes arrive one at a time (0.89 vs 0.41 for SGD) | ...but a nearest-class-mean model without hypervectors shares it; robustness to corruption likewise comes from the centroid readout |
| Resonators factor composites with unknown roles; every field decodes back out of a stored record | Binary HDC was neither cheaper nor more accurate than an int8 linear model on ISOLET/HAR; the HDC LLM probe recalled memorised pairs (0.1% on unseen pairs) |
| One vector carries a field-match score faithfully: brute-force HDC ties the exact score on 1M person records | It indexes poorly (IVF loses 6-43 points); word or trigram blocking and a small embedding model beat it at entity resolution, including with every field corrupted |
| Graph context (neighbour averaging) helps every model, so the graph engine is the real asset | Real-data evidence is thin: AML results are synthetic; no buyer interviews; internal datasets cannot be published |

## 6. Recommendation

1. Keep the hypervector layer an experiment. The entity-resolution head-to-head (section 3.5) found no clear win in recall per byte or latency, the condition set before the test for keeping it experimental. For record matching in lance-csr, ship blocking plus a field-match score on structured records (word tokens for clean data, character trigrams where typos are common), and a small embedding model on text.
2. Do not revisit hypervectors for numeric matching: the last case where they were competitive closed once the baselines skipped missing fields and used finer bins. For numeric records, use binned field-pair blocking (20 bins) with an error-capped, missing-aware z-score distance to rank the candidates. For names in other scripts, invest in name-aware romanization per script; that limits every method tested.
3. Keep the federation and deletion pilot (two institutions sharing ridge sufficient statistics plus neighbour aggregates) as the remaining track. Where accuracy matters, ship boosting on neighbour-aggregated features.
4. Before claiming any HDC property, run the control without hypervectors: a centroid on raw features, a field-match score, node count, or a small linear model. In every test here, that control explained most or all of HDC's apparent advantage.

## 7. Caveats

- All splits follow GADBench's released masks where available; YelpChi / Amazon use my inferred 70/10/20 split (the official masks give the same MLP result).
- Published GADBench numbers are tuned by a 100-trial search (Table 4) or default settings (Table 11); mine pick among 3-4 boosting configs by validation.
- DGraph-Fin comes from a third-party Hugging Face copy because the official site was down; its licence is not stated, so the data itself is not redistributed.
- Single-run numbers carry noise of roughly 0.01 AUPRC on the temporal graph and up to a few points on small semi-supervised draws.
