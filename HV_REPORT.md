# Hypervectors on lance-csr: changes, test results, business case, pros and cons

Private fork `maxdemarzi/lance-csr`, branch `hv/sota`, as of 2026-12-04. Numbers that come from internal-use datasets (Elliptic, Elliptic++, WDC, the cleaned TU mirror, the Kaggle AMLworld page, the Hugging Face copy of DGraph-Fin) are left out or described without values; they must not leave this fork. Full evidence: `SCOREBOARD.md` (latest numbers), `HYPERVECTOR_PLAN.md` (append-only log), `RESULTS_SUMMARY.md` (one-page guide).

## 1. Bottom line

- No accuracy or explainability advantage for hypervectors was found on any real dataset. Against tuned gradient boosting, a plain MLP and an interpretable boosting model (EBM), the hypervector and sum-only ridge models tie or trail on the same features.
- The biggest accuracy lever in every graph experiment was not the model family but **neighbour averaging** (mean of neighbour features over 1-2 hops), which helps boosting just as much. The graph engine, not the hypervector layer, is the stronger asset.
- A follow-up (section 3.4) tested the properties HDC's own advocates claim, and checked our implementation against every HDC Labs research post. Two properties held up: learning new classes one after another without forgetting, and composing and decoding structured records (factoring bound vectors, schema-free analogy, exact field decoding). But each time, a control without hypervectors matched or beat HDC: a centroid on the raw features, or a plain field-match score. HDC's contribution is to pack that behaviour into one fixed-width vector. Four claims failed:
  - **Low power:** the best HDC classifier is about 1 point less accurate than a linear model and costs 10-45x the energy.
  - **Graph classification:** node count alone nearly matches GraphHD on five of six standard benchmarks.
  - **LLM interpretability:** a published HDC probe recalls memorised word pairs rather than reading the model.
  - **Incremental clustering (HDLouvain):** 3-7x faster, but about 20 points of cluster quality (NMI) lost.
- The business case is therefore operational: **fuzzy matching of mixed-type records inside a vector index, beside lance-csr's exact graph, with exact deletion and merging** (section 4). It does not rest on better predictions or lower power. It is plausible on public data and untested at scale or with buyers.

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

## 4. The business case for hypervectors

What a buyer would actually pay for, ranked by how well the evidence supports it:

1. **Fuzzy matching of mixed-type records inside a vector index** (entity resolution, deduplication, case and pattern matching), with lance-csr confirming candidates exactly. This follows HDC Labs' own design: hypervectors propose, the graph validates.
   - Evidence: encoded as raw sums (role-bound fields; graded levels for numbers), HDC found a stored Adult-census record from a corrupted copy better than exact nearest-neighbour search on the raw features: 0.766 vs 0.711 with 2 of 14 fields corrupted, 0.468 vs 0.430 with 4.
   - The plain field-match score that HDC approximates does slightly better (0.774 / 0.485). So the product is not better matching; it is that one fixed-width vector carries the field-match score into a standard vector index. Field matching otherwise needs a full scan or a hand-built blocking scheme.
   - The same vectors also answer multi-field and schema-free analogy queries, and decode every field back out (100%).
   - Gaps:
     - Compact sign codes lose about 7 points of recall against raw sums, so the cheap form and the accurate form are different products.
     - Raw sums at D=10,000 take about 10 KB per record in int8, against about 32 B for the raw row (smaller D untested).
     - Index speed and recall for raw-sum vectors at millions of records are untested; the Lance Hamming-index results in section 3.1 are for sign codes.
     - There is no head-to-head yet against a standard blocking-based entity-resolution pipeline.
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

Positioning should be "a fuzzy-matching layer that composes with an exact graph, with exact deletion", never "better accuracy" or "lower power".

Open items that need outside input: the entity-resolution head-to-head at scale (section 6), buyer-demand interviews, real bank-style data (none public), cross-bank neighbour federation, and a privacy mechanism that keeps accuracy.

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
| Graph context (neighbour averaging) helps every model, so the graph engine is the real asset | Real-data evidence is thin: AML results are synthetic; no buyer interviews; internal datasets cannot be published |

## 6. Recommendation

1. Position hypervectors as the fuzzy-matching layer beside lance-csr's exact graph: hypervectors propose candidates, graph traversal and field checks confirm them. Use raw-sum vectors where recall matters, and sign codes only where memory per record is the binding constraint.
2. Get one piece of evidence next: a head-to-head on public entity-resolution benchmarks (for example the Leipzig sets already used here) and on synthetic corrupted records at 1M+ rows. Compare raw-sum HDC in a Lance vector index against a standard blocking pipeline and against a plain field-match score, on recall, latency and bytes per record. Then repeat on a buyer's own data.
3. Keep the federation and deletion pilot (two institutions sharing ridge sufficient statistics plus neighbour aggregates) as the second track. Where accuracy matters, ship boosting on neighbour-aggregated features.
4. Before claiming any HDC property, run the control without hypervectors: a centroid on raw features, a field-match score, node count, or a small linear model. In every test here, that control explained most or all of HDC's apparent advantage.
5. If the entity-resolution head-to-head shows no clear win in recall per byte or in latency, keep the hypervector layer an experiment.

## 7. Caveats

- All splits follow GADBench's released masks where available; YelpChi / Amazon use my inferred 70/10/20 split (the official masks give the same MLP result).
- Published GADBench numbers are tuned by a 100-trial search (Table 4) or default settings (Table 11); mine pick among 3-4 boosting configs by validation.
- DGraph-Fin comes from a third-party Hugging Face copy because the official site was down; its licence is not stated. Internal use only.
- Single-run numbers carry noise of roughly 0.01 AUPRC on the temporal graph and up to a few points on small semi-supervised draws.
