# Plan: state-of-the-art hypervector branch vs. upstream baseline

Status: draft. Private fork of `hyperdimensionalcomputingai/lance-csr` (Apache-2.0).

## Key finding that shapes the plan

Upstream `lance-csr` contains **no hypervector code**. It is the exact-traversal half
(Cypher/SQL on DataFusion, CSR index, `CsrExpand`). Per their launch post, associative
search lives outside the engine, in the Python demo repos `graph-to-hypervectors` and
`intro-to-hdc`. Their encoding, as documented in those READMEs, is:

- MAP-style bipolar vectors, 4,096 dims (blog examples use 2,048)
- random deterministic codebooks for roles and values
- node = sum of bound (role x value) facts
- edge = source + (relationship shifted by 1) + (target shifted by 2)
- cosine similarity, then exact Cypher verification
- text embeddings projected up for some values

So "compare the two" means: (A) a faithful reimplementation of their published approach
(the baseline), against (B) an improved hypervector layer, both run over the same
lance-csr engine, plus (C) a dense-embedding control. I have not read their Python source;
step 0 must confirm the baseline matches it.

## Branches

| Branch | Purpose |
|---|---|
| `main` | Tracks upstream (`git fetch upstream && git merge --ff-only upstream/main`) |
| `hv/baseline` | Reimplementation of the published MAP/bipolar approach as a Rust crate (`crates/lance-csr-hv`) with Python bindings |
| `hv/sota` | Same crate plus the candidate improvements below, each behind a feature flag or config option |

Both branches share one interface (`Encoder`, `Codebook`, `HvIndex::topk`) so the harness
treats them identically. Keep the engine untouched; hypervector code is additive, so
upstream merges stay clean.

## Phase 0: Baseline fidelity (days)
- Read `graph-to-hypervectors` and `intro-to-hdc` source; list every encoding decision.
- Reproduce one published result (the "Maker Night" 26-person demo, and the bundling-capacity
  numbers, e.g. ~50% all-pairs false positives at 40,000 records / 2,048 dims).
- Exit criterion: baseline reproduces their numbers within noise. If not, record the gap.

**Baseline spec, confirmed from `graph-to-hypervectors/src/graph_to_hypervector` source**
(read 2026-11-19; the Rust baseline must match this exactly):
- TorchHD MAP, `DIMENSIONS = 4096`, `SEED = 2026`.
- Symbols (roles and values) are random bipolar vectors, deterministic per `(SEED, namespace, value)`
  via the first 8 bytes of SHA-256 seeding a torch Generator. Values are lower-cased with
  spaces replaced by underscores; synonyms are NOT merged.
- Fact = `bind(role, value)` (element-wise multiply). Node = unthresholded `multiset` sum of
  facts; list-valued `interests` binds each item to the singular `interest` role.
- Edge = `bundle([src, permute(rel, 1), permute(tgt, 2)])` (right cyclic shift).
- Path = 5 positions (node, edge, node, edge, node) shifted 0..4.
- Two-edge path at query time = `bundle([first, permute(second, 2)]) - permute(shared, 2)`
  (subtract the shared node once; exact only for unthresholded sums).
- Retrieval = cosine similarity. Optional semantic mode replaces the value vectors for the
  `interest` and `type` roles with projected text embeddings.
- Scale gap: the query path enumerates all connected edge pairs in Python
  (`to_arrow().to_pylist()`), with no index. It is a teaching implementation, so baseline
  latency numbers from it are not representative of what the Rust version can do. Report
  accuracy parity separately from speed.

### Phase 0b: Encoder sanity check (small, 1-2 days)
Purpose: validate that our HDC implementation is sound against the published HDC literature,
not to produce a headline result. Flat-vector classification (ISOLET, MNIST, UCI) is
deliberately excluded: it has no graph structure or per-fact explanation, so it does not
test the pitch, and the best published results use learned encoders that give up faithful
explanations.
- Use the graph-classification sets already in the plan (TUDataset: MUTAG, PROTEINS, DD, NCI1)
  because published HDC baselines exist: GraphHD, VS-Graph (arXiv 2512.03394), and HDGL
  (arXiv 2402.17073) for node classification. Verify each paper's exact protocol (splits,
  dimensions, metric) before comparing; I have not read their result tables.
- Run baseline MAP (10,000 and 4,096 dims) and compare to the published numbers.
- Optional: a MAP vs. BSC vs. FHRR comparison on the same sets, to choose the VSA model
  before the real evaluation. Extend `hrr-map-similarity` rather than rewriting it.
- Exit criterion: baseline lands within the published range, or the gap is explained.
  If it is far below, fix the implementation before any Phase 1 work.
- Not part of the Phase 3 decision rules.

## Phase 1: Evaluation harness (before any improvement)
Build this first so the comparison cannot be tuned after the fact.

**Datasets** (real data, not only synthetic). Terms below were checked on 2026-11-19 from
public pages; items marked UNVERIFIED must be confirmed before use. Keep a `DATASETS.md`
recording license, download date, and checksum for each.

| Role | Dataset | Terms found | Status |
|---|---|---|---|
| Explainable matching (primary) | Leipzig ER: Abt-Buy, DBLP-ACM, DBLP-Scholar, Amazon-Google | CC BY-4.0; cite website + VLDB 2010 paper; direct zip download, 3 CSVs each (two sources + perfect mapping) | OK |
| Explainable matching (harder) | WDC Products (11,715 offers / 2,162 products; 80/50/20% corner-case variants; 4,500-pair test sets) | No license or terms stated on the download page | UNVERIFIED: ask WDC group / check linked repo |
| Fraud / AML, synthetic | IBM AMLworld (6 datasets, ~5M to 180M transactions, ~1 in 800 to 1 in 1,950 laundering) | Data under CDLA-Sharing-1.0 (repo code Apache-2.0); hosted on Kaggle and Box | License confirmed by IBM repo; read the full CDLA-Sharing text (sharing obligations apply to redistributed data) |
| Fraud / AML, real | Elliptic (~204K nodes, 2.2% illicit) | Kaggle page did not load for me; no license found. A third-party mirror claims MIT, which is not the original's terms | UNVERIFIED: read the Kaggle license field |
| Fraud / AML, real subgraphs | Elliptic2 (122K labeled subgraphs) | Code repo Apache-2.0; dataset has no stated license or restrictions on the repo page; download via elliptic.co/elliptic2 | UNVERIFIED data terms |
| Graph learning vs. HDC/GNN literature | OGB ogbn-arxiv, ogbl-citation2 (2.93M nodes, 30.6M edges, MRR) | ODC-BY; official evaluators and leaderboards | OK |
| Graph classification | TUDataset (MUTAG, PROTEINS, DD, NCI1) | No license found; original data providers may set own terms; cite Morris et al. | UNVERIFIED: check graphlearning.io and PyG docs |
| Multi-hop retrieval (stress test only) | MetaQA 1/2/3-hop | Not checked | Not checked; saturated, do not use for headline claims |
| Index cost and recall | ANN-Benchmarks harness (MIT) + GloVe/SIFT/GIST; consider VIBE for modern embeddings | Harness MIT; dataset terms not stated (link to source sites) | Harness OK; dataset terms UNVERIFIED |
| Traversal speed | LDBC SNB SF1 IC1-14 via the forked harness | Apache-2.0 harness; LDBC/GDC fair-use policy; not official LDBC results | OK |
| Capacity / noise | Synthetic generator from `bundling-capacity` (Apache-2.0) | Apache-2.0 | OK |

Usage policy (decided 2026-11-19): this work is internal and for our own learning. Datasets
marked UNVERIFIED (WDC Products, Elliptic, Elliptic2, TUDataset, ANN-Benchmarks data) may be
used locally, but we will NOT publish, redistribute, or include them in any public repo,
release, paper, or blog post, and will not publish results derived from them, until their
terms are confirmed. Keep their raw data out of git (add to `.gitignore`) and record each in
`DATASETS.md`. Datasets with confirmed licenses (CC BY-4.0, ODC-BY, CDLA-Sharing, Apache-2.0)
still follow their own attribution and sharing terms if we ever publish. Note: this repo is a
private fork; keeping it private is part of this policy.

Notes
- Avoid WebQSP and CWQ for headline claims: a 2025 audit found only ~52% and ~49% of sampled
  examples factually correct.
- Published F1 for the same ER dataset differs across papers (e.g. Abt-Buy ~0.81-0.85 vs 0.93).
  Rerun every baseline ourselves on identical splits; never copy numbers from papers.
- ER gives ground-truth matches but not ground-truth reasons. Define the explanation metric
  as recovered contributing facts vs. actual attribute overlap, and state it is a proxy.
- Start with ER (Abt-Buy, DBLP-ACM), then AMLworld; add Elliptic only after its terms are confirmed.
- Hold out test queries and splits before looking at any results.

**Metrics**
- Accuracy: recall@k, MRR, precision at fixed recall, on labeled matches
- Robustness: accuracy under attribute noise, missing values, misspellings
- Capacity: false-positive rate vs. record count, dimension, match rule
- Explainability (measurable, not rhetorical): fraction of top-k matches where the
  recovered contributing facts equal the true shared facts (unbind/factorize accuracy)
- Cost: encode time, query latency p50/p99, index bytes per node, memory, build time
- Incremental update cost (add/remove a fact)

**Comparisons**: baseline HV, SOTA HV, dense embeddings (+ optional reranker), and
exact-only Cypher. Report every query, never cherry-pick, follow upstream CONTRIBUTING
rules on benchmarking (`memory` and `lazy` modes, release builds, no edited queries).

## Phase 2: Candidate improvements (`hv/sota`)
Each is an experiment with a hypothesis and an ablation. Ordered by expected value for the
"accurate and explainable" goal.

1. **Resonator-network factorization** for explanations. Unbind a match into its component
   facts instead of only scoring it. This is the principled route to faithful explanations
   and the biggest gap versus upstream. Hypothesis: factor recovery > 95% at the dimensions
   used.
2. **VSA model choice.** Compare MAP, BSC (binary, XOR/popcount, 32x smaller), HRR/FHRR
   (better for compositional structure), and sparse block codes. Hypothesis: BSC wins cost,
   FHRR wins accuracy on deep paths.
3. **Better codebooks.** Replace i.i.d. random with similarity-preserving encodings for
   numbers, dates, and categories (thermometer/fractional power encoding for ordinals;
   hierarchical codes for taxonomies). Hypothesis: large gain on numeric and ordinal
   attributes where random codes make 41 and 42 unrelated.
4. **Learned or hybrid encoders** (TrainableHD-style) only where explanation is not required.
   Treat as a separate "accuracy ceiling" variant; it trades away per-feature readability.
5. **Capacity-aware design.** Use the published capacity analysis to pick dimension and
   match rule per workload; add a bundling-capacity estimator that warns before false
   positives rise.
6. **Structure encoding.** Compare their shift-based hop encoding with role-filler path
   binding and with graph-signal (propagation-based) node encodings. Hypothesis: better
   multi-hop discrimination; must not lose the per-hop explanation.
7. **Retrieval index.** Hamming-distance index for binary models (popcount, SIMD/AVX-512,
   optional GPU), and approximate search (e.g. multi-index hashing). Required for scale
   beyond brute force.
8. **Ontology hook (optional, later).** Subclass-aware similarity via binding-based RDFS-style
   inheritance. Upstream has no ontology layer; treat as a separate stretch goal.

## Phase 3: Decision rules (set now)
- SOTA wins only if it beats baseline on accuracy **and** meets explainability >= baseline,
  at <= 2x cost, on at least two real datasets.
- If dense embeddings match SOTA accuracy on real data, say so. The explainability result
  then stands or falls on its own.
- Pre-register: dimensions, thresholds, seeds (>= 5), and test queries before running.
- Publish negative results.

## Risks
- No consolidated 2026 HDC leaderboard exists, so "state of the art" here means the best
  published techniques I could identify, not a certified top score.
- Real labeled graph data for explainable matching is scarce; dataset choice may dominate
  the outcome.
- Random hypervectors lack semantic knowledge; hybrid text-embedding projection (which
  upstream already uses) may be required, which blurs the "pure HDC" comparison.
- Upstream may add hypervector support itself; keep the layer additive and rebase often.

## Suggested order
Phase 0 -> Phase 1 harness -> baseline numbers -> items 1, 3, 2 -> re-measure -> items 7, 6 -> decide.

## Progress log

- 2026-11-19: Toolchain ready (uv, cargo 1.96.0, protoc 36.2 via winget). `cargo check -p lance-csr`
  passes (9m11s cold). Python 3.12 is system default; HDC repos need 3.13, which uv fetches itself.
- 2026-11-19: Baseline spec confirmed from `graph-to-hypervectors` source (see Phase 0).
- 2026-11-19: Reproduced `hrr-map-similarity` (20-record tea set, 5 seeds). Mean cosine agreement with
  the exact source similarity, by dimension (HRR / MAP): 512: 0.971 / 0.976; 1024: 0.985 / 0.987;
  2048: 0.993 / 0.994; 4096: 0.997 / 0.997; 8192: 0.998 / 0.999; 10000: 0.998 / 0.999.
  Gains flatten after about 4,096 dims, and MAP is slightly ahead of HRR at every size.
  Caveat: 20 records and one dataset; this measures fidelity to a source similarity, not retrieval
  accuracy on labeled matches. Windows note: scripts need `PYTHONUTF8=1` or the final table
  print crashes on cp1252 (data is written before the crash).
- 2026-11-19: Reproduced `bundling-capacity` scale study (about 6 min on CPU). `trials.csv`, i.e. every
  measured false-match count across all dimensions, sizes and trials, is identical to the published file.
  `summary.csv` differs only in theory columns at the ~1e-15 relative level (floating-point rounding), and
  `settings.json` differs only in the torch version string (`2.13.0+cpu`). So the 2,048-dim / 40,000-record
  result (about 50% of trials with a false pair, vs 58.9% predicted) is reproducible, and the capacity
  harness is a trustworthy base for our baseline. Windows note: `REPORT.md` generation crashes on cp1252
  (minus sign) and truncates the file; set `PYTHONUTF8=1` and keep the original report in git.
- Phase 0 status: reference reproductions done (`hrr-map-similarity`, `bundling-capacity`). Still open:
  reproduce the 26-person demo, which needs Ollama (`nomic-embed-text`) and Lance, and the TUDataset
  encoder sanity check (Phase 0b).
- 2026-11-19: Phase 0b run (`experiments/phase0b/graphhd_check.py`). GraphHD per arXiv 2205.07826
  (bipolar, PageRank-rank ids with 10 iterations, bind edges, majority-bundle graph, class bundle, cosine),
  10-fold stratified CV x 3 repeats, against our own 1-WL + linear SVM baseline (degree-initialised, 3 iterations).
  Mean accuracy (GraphHD at 1024 / 4096 / 10000 dims; WL-SVM; majority class):
  MUTAG 0.869 / 0.862 / 0.872; 0.865; 0.665.
  PROTEINS 0.715 / 0.727 / 0.727; 0.727; 0.596.
  IMDB-BINARY 0.665 / 0.663 / 0.668; 0.720; 0.500.
  Reading: the HDC encoder works (well above majority, near the kernel baseline on MUTAG and PROTEINS,
  below it on IMDB-BINARY) and gains from dimension are small beyond ~1,024-4,096, consistent with the
  Phase 0 sweep. Caveats: the GraphHD paper gives accuracy only in a figure (no table) and VS-Graph also
  gives none in text, so I could NOT compare against exact published numbers; the check is against our own
  baseline and the papers' qualitative claims (GraphHD comparable to GNNs/kernels, kernels better on NCI1/ENZYMES).
  Tie rule, rank tie-break and WL details are my choices. NCI1, DD and PTC_FM were not obtained (official
  host did not resolve; mirror lacks them). Datasets are Hugging Face mirrors with unknown license:
  internal only (see DATASETS.md).
- Phase 0b status: encoder sanity check passed on 3 of the 5 planned sets. Next: Rust baseline crate
  scaffold (`crates/lance-csr-hv`) and the Phase 1 harness skeleton.
- 2026-11-19: Scaffolded `crates/lance-csr-hv` (no dependencies): baseline MAP encoder per the confirmed spec
  (deterministic bipolar symbols, bind, unthresholded bundle, cyclic permute, cosine, edge/path/compose).
  9 unit tests pass, including exact equality of query-time `compose_edges` and direct 5-position path
  encoding (verifying the Python baseline's exactness claim), role-probe recovery, and quasi-orthogonality.
  `cargo fmt` and `clippy -D warnings` clean. Parity with the Python baseline is statistical, not bitwise
  (torch RNG cannot be reproduced). Not yet wired to lance-csr or Lance tables.
- Next: Phase 1 harness skeleton (ER loader + metrics) and a statistical parity test against the Python
  `hrr-map-similarity` tea results.
- 2026-11-19: Phase 1 first cut (`experiments/phase1/er_eval.py`), entity resolution on the Leipzig sets (CC BY-4.0),
  left record ranks all right records; recall@1 / recall@5 / MRR. Baseline MAP = each (field, token) fact bound and
  summed, cosine, no IDF weighting; control = word TF-IDF (lexical, NOT a dense-embedding control yet). 3 seeds.
  DBLP-ACM (2,224 matched): TF-IDF R@1 0.984, MRR 0.992; MAP D=1024/4096/10000 R@1 0.988/0.989/0.988,
  MRR 0.994/0.994/0.994. Saturated: all methods are within about 0.5 points, so it cannot discriminate.
  Abt-Buy (1,081 matched): TF-IDF R@1 0.662, R@5 0.883, MRR 0.761; MAP D=1024/4096/10000 R@1 0.568/0.584/0.596
  (sd up to 0.007), MRR 0.677/0.693/0.702. The unweighted baseline trails TF-IDF by about 7 to 10 points R@1:
  common tokens dilute the bundle with no IDF-style weighting, and gains from dimension are still rising at 10,000.
  Explanation proxy (correct top-1 pairs, first 500): recovered-shared facts vs true shared facts, precision 1.00
  and recall 1.00 on both sets. CAUTION: this is a weak test. Exact token overlap contributes about D to the dot
  product and unshared facts about 0, so a D/2 threshold separates them trivially; it confirms the decomposition
  is exact, not that explanations survive fuzzy or semantic matching. A meaningful explanation metric needs
  perturbed/semantic values (e.g. misspellings, synonyms) and thresholded or learned encoders.
  Reading: (1) Abt-Buy is the discriminating set, DBLP-ACM is not; (2) the first concrete improvement target is
  fact weighting (IDF) and token normalisation, which is cheap and should close most of the gap to TF-IDF;
  (3) no dense-embedding control yet (needs a local embedding model: sentence-transformers download or Ollama).
- 2026-11-19: Phase 1 second cut: added IDF-weighted MAP (weight = ln(N/df) per (field, token) fact, 3 seeds) and a
  dense-embedding control (`BAAI/bge-small-en-v1.5` via fastembed, ONNX, concatenated fields, cosine).
  Abt-Buy R@1 / R@5 / MRR: MAP baseline D=10000 0.596 / 0.840 / 0.702; TF-IDF 0.662 / 0.883 / 0.761;
  MAP+IDF D=4096 0.680 / 0.875 / 0.768 and D=10000 0.684 / 0.885 / 0.774; dense bge-small 0.781 / 0.956 / 0.857.
  DBLP-ACM (saturated): MAP+IDF 0.982-0.983 R@1, slightly below unweighted MAP (0.988); dense 0.982; TF-IDF 0.984.
  Reading: IDF weighting closes the whole lexical gap (MAP+IDF about equals or slightly beats TF-IDF on Abt-Buy),
  which is the expected result since a bound-token bundle with IDF weights is roughly a random projection of a
  TF-IDF vector. But a small dense model is clearly ahead on the discriminating set (+10 points R@1 over
  MAP+IDF), because it captures semantics that random symbols cannot. So on matching accuracy alone the
  hypervector approach does NOT beat dense embeddings here; that was the open question in the Phase 3 rules and
  this is the first real evidence on it. One model, one dataset pair, unweighted/untuned MAP, no semantic
  value projection, no reranker, single dense model size: treat as a first reading, not a verdict.
- Implication for the plan: the accuracy claim must come from structure the dense model cannot see (graph
  context, multi-hop, explainability), or from a hybrid (semantic projection into MAP, which upstream already
  does for some roles). Next experiments: (1) project dense embeddings into the MAP space for the free-text
  fields and keep role-bound categorical facts exact; (2) measure explanation under perturbation (typos,
  synonyms) where exact-token decomposition no longer holds; (3) move to AMLworld, where graph context exists.
- 2026-11-19: Phase 2 first cut (`experiments/phase2/aml_patterns.py`), IBM AMLworld HI-Small. Task: few-shot
  prediction of the laundering PATTERN TYPE (8 types, 370 ground-truth patterns: bipartite, cycle, fan-in, fan-out,
  gather-scatter, random, scatter-gather, stack) from the pattern's transaction graph; 20 random splits,
  macro-F1, chance 0.125. Class memory = sum of training hypervectors (same mechanism as the telecom study).
  k per class = 1 / 2 / 5 / 10 / 80%:
    GraphHD-style PageRank-rank ids (hdc_struct)  0.334 / 0.375 / 0.436 / 0.494 / 0.573
    role-bound edge attributes only (hdc_attr)    0.141 / 0.147 / 0.135 / 0.135 / 0.135 (about chance; sanity check)
    degree-based node ids, 1 hop (hdc_deg1)       0.391 / 0.523 / 0.634 / 0.666 / 0.705
    degree + neighbour-degree ids (hdc_deg2)      0.303 / 0.400 / 0.491 / 0.578 / 0.688
    logistic regression on 16 handcrafted stats   0.423 / 0.545 / 0.634 / 0.724 / 0.784
    directed 1-WL + linear SVM                    0.466 / 0.603 / 0.725 / 0.763 / 0.797
  Reading: the best hypervector variant (deg1) roughly ties logistic regression at 2 to 5 examples per class and
  falls behind from 10 per class; WL-SVM is ahead everywhere. The telecom study's "better at 1 example per class"
  advantage did NOT reproduce here (deg1 is below both baselines at k=1). Node-identity choice matters a lot
  (0.573 to 0.705 at 80%), so there is real room for a better structural encoder, but this is a topology-only
  task where graph-kernel baselines are strong. Caveats: patterns are synthetic and small; the label is a
  structural property, so topology-only methods are the natural fit; the amounts/currencies/format features carry
  no type signal (hdc_attr is at chance, and all patterns here use ACH); one seed for the codebook; no tuning of
  the baselines or HDC beyond the variants listed (all reported). This task does not test explainability.
- 2026-11-19: Phase 1 follow-ups on Abt-Buy (`experiments/phase1/er_hybrid.py`).
  (1) Hybrid = IDF-weighted role-bound token bundle + beta x (bge-small embedding randomly projected to D=4096,
  unit-normalised), 3 codebook seeds. R@1 / R@5 / MRR: beta 0.5: 0.713 / 0.910 / 0.800; beta 1: 0.757 / 0.936 / 0.837;
  beta 2: 0.793 / 0.958 / 0.863 (unsigned) vs dense alone 0.781 / 0.956 / 0.857 and a non-HDC score fusion
  (z(tfidf)+z(dense), untuned) 0.721 / 0.918 / 0.809. All three betas and both sign options are reported; beta
  was not chosen on held-out data, so the best row is optimistic. Reading: the hybrid reaches dense accuracy
  (about +1 point at beta 2, within what I'd expect from noise; no seed spread computed for dense) and does not
  clearly exceed it. A random projection is roughly cosine-preserving, so the hybrid is essentially a weighted
  concatenation of a lexical vector and a dense vector; hypervector algebra adds no accuracy here. The untuned
  fusion control is weaker than the hybrid, which mostly reflects weighting, not HDC.
  (2) Explanation under typos. Right-record tokens corrupted (adjacent-letter swap) at rate p; for pairs where
  both HDC+IDF and dense rank the true match first (150 sampled), top-3 attributed query tokens scored against the
  tokens shared in the UNPERTURBED pair. Top-3 precision, HDC exact decomposition vs dense leave-one-token-out
  occlusion: p=0.00 0.993 vs 0.907; p=0.15 0.989 vs 0.929; p=0.30 0.980 vs 0.880. Cost per pair: HDC 0.5 to 0.7 ms
  vs dense occlusion 610 to 1,160 ms (re-embeds the text once per token). Retrieval R@1 under p=0 / 0.15 / 0.30:
  HDC+IDF 0.684 / 0.588 / 0.569, dense 0.781 / 0.653 / 0.581, TF-IDF 0.662 / 0.579 / 0.551 (dense's lead shrinks
  to 1 point at p=0.30). Caveats that favour HDC: gold tokens are exact-overlap tokens, which an exact-token
  method naturally recovers; HDC attribution is IDF-weighted while the occlusion attribution is not (stopwords can
  rank high), so part of the gap is weighting, not method; occlusion is a slow generic attribution, and a
  gradient-based one would be much cheaper; only pairs both methods got right; single dataset, one typo model.
  Fair summary: exact, cheap, faithful-by-construction attribution is a real advantage of the bundle encoding,
  but this test does not show it is better than a well-weighted attribution on a dense model.
- Overall status (end of this session of work): on entity resolution the hypervector approach matches TF-IDF-class
  accuracy, does not beat a small dense model (hybrid ties it), and offers exact cheap attribution; on AMLworld
  pattern-type classification it trails graph-kernel and handcrafted baselines though it is competitive at 2 to 5
  examples per class with degree-based node ids. No result yet supports "hypervectors beat dense embeddings on
  accuracy". Remaining untested pieces of the pitch: graph-context retrieval where dense models see no structure
  (e.g. AMLworld account-level laundering detection with neighbourhood encodings), multi-hop, and incremental
  updates at scale.
- 2026-11-19: Phase 2b account-level AML detection (`experiments/phase2/aml_accounts.py`, HI-Small: 5,078,345
  transactions, 515,088 accounts, 6,357 positive = 1.23%; positive = account in any flagged transaction; stratified
  60/20/20 account split, 3 seeds, test only; metric = average precision, prevalence baseline 0.0123; recall in the
  top 1% of scores). Own features (10, from transactions only) are rank-bucketed into 10 bins; neighbourhood =
  bucket histograms of out-, in- and 2-hop-out neighbours (647,939 unique edges). The hypervector encoding
  (own facts + permuted neighbour facts) is exactly a structured random linear sketch of those histograms, so it
  is computed as histograms @ codebook. D = 2048.
    gbm_raw  (boosting on 10 raw log features)             AP 0.210   recall@1% 0.191
    gbm_own  (boosting on bucketed own features only)       AP 0.081   recall@1% 0.103
    gbm_hist (boosting on exact histograms, own+neighbours) AP 0.143   recall@1% 0.170
    lr_hist  (logistic regression on the histograms)        AP 0.086   recall@1% 0.121
    hdc_lr   (logistic regression on the hypervectors)      AP 0.062   recall@1% 0.088
    hdc_proto (class-memory prototype, native HDC readout)  AP 0.038   recall@1% 0.055
  Neighbourhood context HELPS: boosting goes 0.081 -> 0.143 AP when neighbour histograms are added (+77% relative).
  The hypervector readouts do not capture it as well: sketching costs about 28% relative AP at D=2048 for a linear
  readout (0.086 -> 0.062), and the prototype readout is much weaker still (0.038, about 3x the 0.0123 prevalence
  but far below boosting). Bucketing own features also throws away a lot (raw 0.210 vs bucketed 0.081). Level
  (similarity-preserving) value codes instead of independent random codes did not help (hdc_lr 0.063, hdc_proto
  0.030), so the weakness is not value similarity. Confounds: linear vs tree readout (the largest effect), 10-bin
  rank bucketing, one dimension, regularisation C=0.1 not tuned, 60k-negative subsample for hdc_lr. Reading: for
  neighbourhood detection the encoding is just a lossy random projection of features a tree model uses directly;
  the pitch's advantage cannot be accuracy here.
- 2026-11-19: Fact-recovery capacity (`experiments/phase1/recovery_capacity.py`, V=1000 values, role probe + cleanup,
  300 records per cell): exact recovery of every fact is 100% up to m facts per record of 20 (D=1024), 40 (D=2048),
  80 (D=4096) and 160+ (D=10000); at the edge it degrades quickly (D=1024: 0.956 at m=40, 0.623 at m=80, 0.259 at
  m=160; D=2048: 0.958 at m=80, 0.624 at m=160; D=4096: 0.961 at m=160). Rule of thumb from these runs: D of
  about 25 x m is safe for a 1,000-value codebook. Because roles are known, no resonator network is needed for
  the baseline encoding; resonators matter only for unknown multi-factor bindings. This item is dropped from the
  Phase 2 candidate list unless we adopt bindings of unknown factors.
- 2026-11-19: Rust search benchmark (`cargo run --release -p lance-csr-hv --example search_bench -- 100000 4096`,
  one thread, 100,000 random vectors, 20 queries, brute-force scan, Windows, default flags / `target-cpu=native`):
  i32 bundle dot scan 187.8 / 131.6 ms per query (about 1 M comparisons/s), packed-binary Hamming scan 8.7 / 6.4 ms
  per query (11 / 16 M comparisons/s): 22x / 21x faster; memory 1,638 MB vs 51 MB (32x smaller). Both found the
  query itself 20/20. Caveats: random data only (no accuracy information), naive unvectorised bundle scan, single
  thread, no ANN index. The binary variant loses the exact additive decomposition (thresholding a bundle), so it
  is a retrieval index, not an explanation engine; explanations would be recomputed from the stored bundle for the
  few returned candidates.
- 2026-11-19: Two-stage retrieval (`experiments/phase1/er_binary.py`): sign-threshold the IDF-weighted bundle, scan by
  Hamming, re-rank the top K with exact bundle cosine. Recall@1, mean of 3 seeds, full float scan / binary only /
  two-stage K=10 / K=50. Abt-Buy: D=1024 0.656 / 0.520 / 0.622 / 0.645; D=4096 0.680 / 0.624 / 0.675 / 0.678;
  D=10000 0.684 / 0.647 / 0.681 / 0.683. DBLP-ACM (saturated): all within 0.001 at every D. So binary alone costs
  about 6 points at D=4096 and 3.7 at 10,000, but two-stage with K=50 recovers to within 0.3 points of the float
  scan at D>=4096, while the first stage is about 21x faster and 32x smaller (Rust benchmark above). One dataset
  pair; K=50 of about 1,100 candidates is a small corpus, so the re-rank recall at scale is untested.

## Status against the Phase 3 decision rules (2026-11-19)

Rule: the new version must beat the baseline on accuracy AND explain at least as well, at no more than 2x cost, on
at least two real datasets; if dense embeddings match it, say so.

- Accuracy vs dense embeddings: NOT met. Abt-Buy: dense 0.781 R@1, best hypervector variant 0.684 (hybrid with
  dense weight 2 reaches 0.793, which is dense plus a projected copy of itself). DBLP-ACM saturated (all ~0.98).
  AMLworld accounts: boosting on raw features 0.210 AP vs best hypervector readout 0.062; AMLworld pattern types:
  best hypervector 0.705 vs WL-SVM 0.797 macro-F1 at 80% training.
- Accuracy vs the Python baseline: the baseline-vs-improved comparison has only started. IDF weighting is the one
  clear gain (Abt-Buy 0.596 -> 0.684 R@1), degree-based node ids helped on pattern types (0.573 -> 0.705); level
  codes gave nothing on AML accounts.
- Explanation: a genuine, measured advantage of the bundle encoding: exact decomposition, top-3 precision 0.98 to
  0.99 under typos at 0.5 ms/pair vs 0.88 to 0.93 at 600 to 1,160 ms/pair for dense occlusion (with caveats noted
  above), and 100% exact fact recovery up to a capacity of roughly D/25 facts per record.
- Cost: binary Hamming first stage is about 21x faster and 32x smaller than the bundle scan, with a two-stage
  re-rank recovering accuracy; exact additive decomposition needs the stored bundle.

Conclusion so far: the evidence does not support "hypervectors beat dense embeddings on accuracy". It supports a
narrower product claim: a cheap, faithful, exactly decomposable retrieval layer (binary index + bundle re-rank +
per-fact attribution) whose accuracy matches lexical/IDF-class methods and can match dense models only when it
carries a dense embedding itself. Recommended direction for `hv/sota`: build that two-stage layer on lance-csr
(binary column in Lance, Hamming scan, exact re-rank, attribution), keep the dense embedding as an optional bound
fact, and evaluate it on a task where the explanation is the requirement (audit/review workflows), not on raw
accuracy. Untested: multi-hop retrieval, incremental update cost at scale, real (non-synthetic) fraud data, and
larger corpora.
- 2026-11-19: Implemented the recommended two-stage layer in `crates/lance-csr-hv/src/index.rs`: `HvIndex` stores
  each record's exact bundle plus its packed-binary copy; `search(query, candidates, k)` does a Hamming scan for
  `candidates`, re-ranks them by exact cosine and returns the best `k` (equals an exact scan when
  `candidates >= len`); `attribute(id, facts)` returns per-fact dot-product contributions, which sum exactly to the
  query-record dot product. 18 unit tests pass (self-retrieval, exact equivalence, small-candidate-set retrieval of
  a partially specified record in a 2,000-record corpus at D=4096, attribution sum identity and shared-fact
  ranking, empty/zero-candidate safety); fmt and clippy clean. In-memory only: not yet persisted to Lance, not
  exposed to Cypher/SQL or Python, single-threaded, no ANN structure beyond the Hamming scan.
- Next steps, in order: (1) persist the binary and bundle columns in a Lance table and read them back (checks the
  one-copy-of-data story); (2) expose `search`/`attribute` through the PyO3 bridge; (3) reproduce the Abt-Buy
  numbers end to end through the Rust index to confirm parity with the Python harness; (4) scale test on a larger
  corpus (AMLworld accounts as records) for re-rank recall and latency; (5) only then consider a Cypher function.

## SOTA candidate tests (started 2026-11-19; goal: an improved version, not just a reproduction)

- VSA model comparison (`experiments/phase1/vsa_models.py`): identical IDF-weighted role-bound token facts, 3 seeds,
  dimensions in real degrees of freedom (FHRR D=2048 complex = 4096 floats). Abt-Buy R@1 / MRR at 1024 and 4096:
  MAP 0.656 / 0.744 and 0.680 / 0.768; FHRR 0.647 / 0.737 and 0.677 / 0.768; HRR 0.636 / 0.728 and 0.669 / 0.761;
  BSC (binary) 0.521 / 0.606 and 0.624 / 0.712; SBC (64-slot blocks, untuned) 0.434 / 0.513 and 0.468 / 0.553.
  DBLP-ACM (saturated) all 0.982 to 0.983 at both sizes. Reading: MAP is the best or tied-best algebra here, FHRR
  and HRR are within 0.3 to 2 points, native binary codes cost 4 to 13 points but are 32x smaller, and sparse block
  codes did poorly at this block size (not tuned; fewer facts per block or smaller blocks might help). So switching
  the algebra is not where accuracy comes from; MAP (what upstream uses) stays the default and binary is an index.
- Fractional power encoding (`experiments/phase2/aml_numeric_fpe.py`, AMLworld HI-Small accounts, same split and
  metric as before; FHRR space, D=512 complex per component, own + mean-out + mean-in = 3,072 real features; roles
  random phasors; value(x) = exp(i * sigma * theta * x) on standardised log features; logistic regression head with
  a 60k-negative subsample; 3 seeds). AP / recall@1%: sigma 0.5: 0.095 / 0.129; 1: 0.107 / 0.136; 2: 0.121 / 0.149;
  4: 0.140 / 0.168; 8: 0.165 / 0.183 (still rising at the widest setting; sigma 16 and 32 queued). Comparators:
  logistic regression on standardised log features with neighbour means (30 features) 0.070; boosting on own log
  features 0.209; boosting on own + neighbour-mean log features 0.284 / 0.245. Previous hypervector readouts:
  bucketed MAP + logistic regression 0.062, prototype 0.038. Reading: replacing quantised random codes with FPE
  roughly triples the hypervector linear-readout AP (0.062 to 0.165 at sigma=8) and beats a linear model on the raw
  features by 2.4x, because the random-phase features act as a random Fourier (kernel) expansion that gives a linear
  head non-linear capacity. That is a real, encoding-level improvement over upstream's categorical/bucket approach.
  But it still trails boosting on the same information (0.284), so the hypervector pipeline remains well behind a tree
  model for this task. Neighbour-mean features helped boosting too (0.209 to 0.284, +36%), confirming graph context
  matters, and confirming that a simple tabular model can use it.
- Learned encoder, TrainableHD-style ceiling (`experiments/phase2/aml_learned_encoder.py`, same account task, input =
  the 400 bucket-histogram features, encoder dim 1024, 60k-negative subsample, 3 seeds): frozen random encoder +
  prototype readout AP 0.036 / recall@1% 0.049; frozen encoder + logistic regression 0.081 / 0.115; learned encoder
  (one hidden tanh layer of 1024 trained jointly with the head, early stopping) 0.090 / 0.125. On the same inputs
  boosting gets 0.143 / 0.170. Reading: learning the encoder gains only about 1 point of AP over a frozen one here
  and does not close the gap to boosting, while it costs the exact fact-level decomposition. So on this task encoder
  learning is not worth its explainability price, and the problem is the model class, not the encoder.
- FPE bandwidth sweep finished (same setup, D=512 complex per component): sigma 8: AP 0.165 / recall@1% 0.183;
  sigma 16: 0.186 / 0.193; sigma 32: 0.181 / 0.196. So the gain saturates around sigma 16 (about 3x the 0.062 of the
  bucketed MAP readout and 2.7x the 0.070 of a linear model on raw features), but stays below boosting on the same
  neighbour-mean features (0.284 AP, 0.245 recall@1%). A very narrow kernel (large sigma) means near-exact value
  matching, so most of the benefit is probably from not quantising and from the random-feature expansion; a
  D=1024 run at sigma 16 is in progress to see how much more dimension buys.
- Lance persistence done (`crates/lance-csr-hv/src/store.rs`, cargo feature `lance`, optional deps lance 14.0.2 and
  arrow 58): `store::save(&HvIndex, uri)` writes one row per record with `id` (UInt64), `bundle`
  (FixedSizeList<Int32, dim>, the exact additive sum) and `binary` (FixedSizeBinary(dim/8), the thresholded copy);
  `store::load(uri)` reads them back, ordered by id, taking the stored binary column as written. Tests: a 300-record
  round trip asserts identical bundles, identical binary copies and identical `search` results before and after,
  and a 20,000-row write spans multiple batches and spot-checks the last rows. 20 tests pass with `--features
  lance`, clippy clean with `-D warnings`. Not yet done: persist next to other entity columns in an existing
  lance-csr graph table, use Lance's own vector index on the binary column, Python bindings, Cypher access.
- Rust end-to-end parity (`crates/lance-csr-hv/examples/er_eval.rs`, release build, D=4096, IDF weights scaled by 16
  and rounded to keep bundles integer, 3 codebook seeds): Abt-Buy exact scan R@1 0.681 / 0.674 / 0.669 (mean 0.675),
  MRR 0.768 / 0.767 / 0.762, vs the Python harness's 0.680 R@1, 0.768 MRR at D=4096; two-stage K=50 R@1 0.680 / 0.672
  / 0.668 (within 0.1 to 0.3 points of the exact scan; MRR 0.756 to 0.759 counts a gold record missing from the 50
  candidates as 0). DBLP-ACM: 0.9825 R@1, MRR 0.9907 for every seed and both modes, vs Python 0.9831 / 0.991. So the
  Rust encoder, index and re-rank reproduce the Python numbers (different RNG streams, so parity is statistical, and
  it agrees to about 0.5 points). Step 3 of the earlier next-steps list is done.
- Rust FPE encoder (`crates/lance-csr-hv/src/fpe.rs`): FHRR phasor vectors (`CVec`), per-role random phasors and
  frequency tables derived from (seed, role); `Fpe::value/fact/record/mean`. Tests (6): the inner product of two
  encoded values approximates exp(-sigma^2 d^2 / 2) within 0.04 at D=8192; nearby values beat distant ones;
  different roles at the same value are near-orthogonal; record similarity tracks feature similarity; the mean
  of records (a neighbourhood embedding) is closer to its members than to a stranger; determinism and seed
  dependence. Crate total 24 tests with default features; fmt and clippy clean. Not yet used by `HvIndex`
  (its bundles are integer MAP); a complex or real-valued index variant is the follow-up.
- Scale test of the two-stage index (`crates/lance-csr-hv/examples/scale_test.rs`, release, one thread, 200,000
  synthetic records of 8 role-bound facts from 5,000-value vocabularies, D=2048, 100 planted queries per setting,
  query = k true facts plus 2 distractor facts): recall@1 of the target is 1.00 (4 true facts), 1.00 (3 true facts)
  and 0.99 (2 true facts) for the exact scan AND for every candidate-set size tested (K = 10, 50, 200, 1000); the
  binary stage never lost the target. Latency per query: exact scan 399 to 408 ms, two-stage 11 to 18 ms (about
  35x faster; the Hamming pass over 200,000 x 256-byte codes dominates, so K barely matters). Build 3.6 s. Caveats:
  random independent facts (real data has correlated, popular values that make candidates harder), single thread,
  synthetic queries, one dimension. Re-rank recall at scale on real data is still untested.
- FPE refinements (AMLworld accounts, same split/metric). D=1024, sigma 16, additive (sum over roles): AP 0.187 /
  recall@1% 0.193, identical to D=512 (0.186 / 0.193), so sketch dimension is not the limit. The additive encoding is
  an ADDITIVE kernel over roles (no interactions between features). Binding all roles into one phasor instead
  (`mode prod`: exp(i * sum_r sigma*theta_r*x_r), i.e. random Fourier features of the joint RBF kernel; neighbour
  means are kernel mean embeddings of the neighbours' joint feature distribution), D=512, logistic regression head:
  sigma 0.25: AP 0.205 / recall@1% 0.201; sigma 0.5: 0.225 / 0.224; sigma 1.0: 0.200 / 0.214. Best 0.225 beats the
  additive FPE (0.186), beats boosting on own raw features only (0.209) and is 3.2x the linear raw-feature model
  (0.070); it still trails boosting on own + neighbour-mean features (0.284 AP, 0.245 recall@1%). Cumulative
  encoder-level progress on this task for a linear readout of hypervectors: bucketed MAP 0.062 -> additive FPE
  0.186 -> joint-RBF FPE 0.225 AP (3.6x), with the gap to the best tabular model narrowed from 4.6x to 1.3x.
- Joint-RBF FPE at D=1024 (AMLworld accounts, logistic head, 3 seeds): sigma 0.35: AP 0.226 / recall@1% 0.224;
  sigma 0.5: 0.235 / 0.232; sigma 0.7: 0.229 / 0.237. Doubling D from 512 to 1024 gains about 1 point of AP (0.225 to
  0.235), so the kernel approximation is nearly saturated; the plateau is about 0.23 AP against 0.284 for boosting
  on own + neighbour-mean features. A 2-hop run (out-out and in-in mean embeddings added) is in progress.
- Rust: `Fpe::joint` added to `crates/lance-csr-hv/src/fpe.rs` (2 more tests: product-kernel approximation and
  interaction capture: (a=0,b=1) vs (a=1,b=0) have identical marginals but cosine under 0.1 in the joint space).
  Crate: 26 tests pass, clippy clean.
- 2-hop joint-RBF (D=512, sigma 0.5; adds out-out and in-in mean embeddings, 5,120 real features): AP 0.226 /
  recall@1% 0.225 vs 0.225 / 0.224 with 1-hop only. Two-hop context adds nothing here, so the plateau (about 0.23
  AP) is not from missing graph depth; the remaining gap to boosting (0.284) is the readout/feature-interaction
  side (tree thresholds on heavy-tailed raw values vs a smooth RBF on clipped standardised logs).

## Improved-version summary vs upstream (2026-11-19)

Measured improvements over the upstream-style encoding (each with the evidence above):
1. IDF-weighted role-bound facts: Abt-Buy R@1 0.596 -> 0.684 (D=10000), with identical exactness of attribution.
2. Joint-kernel fractional power encoding for numeric features: AMLworld account AP 0.062 -> 0.235 (3.8x) for a
   linear readout (additive FPE 0.186, joint-RBF 0.225 to 0.235), the largest single gain.
3. Degree-based structural ids: pattern-type macro-F1 at 80% training 0.573 -> 0.705.
4. Two-stage binary + exact re-rank index: about 35x faster at 200,000 records (400 ms -> 11 to 18 ms per query),
   32x smaller scan data, no measured recall loss on synthetic planted queries, within 0.3 points on Abt-Buy.
5. Faithful attribution: top-3 precision 0.98 to 0.99 under typos at about 0.5 ms/pair; fact recovery exact up to
   about D/25 facts per record.
6. Persistence in Lance (bundle + binary columns, round trip verified) and a Rust implementation with parity to
   the Python harness (Abt-Buy R@1 0.675 vs 0.680).
Not improved / negative results: native alternative VSA models (FHRR/HRR/BSC/SBC) were not better than MAP;
level codes and learned encoders did not help; hybrid with a projected dense embedding only matches dense; no
configuration beats a small dense model on Abt-Buy or boosting on AMLworld accounts. Honest status: the improved
version is substantially better than the upstream-style baseline on the tasks tested, but it is not state of the
art on accuracy against dense embeddings or tree models; its defensible edge is explainable, exact, fast retrieval.

Open items: Python bindings for `HvIndex`; a complex/real-valued index variant so FPE records can use the two-stage
path; real (non-synthetic) fraud data; multi-hop retrieval; larger AMLworld variants; incremental-update cost at
scale; a user-facing example wiring `HvIndex` to a lance-csr graph table.
- 2026-11-19: Real-valued index variant done (`crates/lance-csr-hv/src/cindex.rs`, `ComplexIndex`; plus
  `Binary::from_signs`): FPE / FHRR records (`CVec`) now use the same two-stage path. First stage = Hamming scan over
  the sign bits of [re, im] (a SimHash of the real embedding, approximating the angle), second stage = exact complex
  cosine on the top K. 4 tests: a perturbed copy of a stored record is found (3,000 joint-FPE records, D=512, K=50,
  cosine > 0.9); full candidate set equals an exact scan; with K=20 over 5,000 records the target survives the binary
  stage in at least 49 of 50 perturbed queries; empty/zero-candidate safety. Crate: 30 tests pass, clippy clean.
  Not yet measured: speed and recall at scale for complex records, and persistence of `ComplexIndex` in Lance.
- 2026-11-19: Python bindings done (`crates/lance-csr-hv-python`, separate maturin/PyO3 0.28 abi3 package, excluded from
  the Cargo workspace like `lance-csr-python`, depends only on `lance-csr-hv`, so it builds in about 15 s). API:
  `HvIndex(dim)` with `add`, `add_many`, `get`, `search(query, candidates, k)`, `attribute(id, facts)`, `len`, `dim`;
  plus `fact(seed, dim, role, value)` and `encode_weighted(seed, dim, [(role, value, int weight)])`. Vectors cross the
  boundary as little-endian int32 bytes (no numpy build dependency). 6 pytest tests pass (roundtrip, partial-query
  search, exact-scan equivalence checked against numpy, attribution sum identity and shared-fact ranking, linear
  weighted encoding, input validation). End to end through the binding (`experiments/phase1/er_binding.py`, release
  build, D=4096, Abt-Buy): R@1 0.6809 / 0.6744 / 0.6688 exact scan and 0.6799 / 0.6716 / 0.6679 two-stage K=50 for
  seeds 0 / 1 / 2, identical to the Rust example (same codebook), ~4.1 ms/query exact vs ~0.24 ms/query two-stage
  (about 17x, 1,092 records). A debug build of the extension is far slower (the first attempt timed out), so use
  `maturin develop --release` for measurements.
- 2026-11-19: Graph demo (`crates/lance-csr-hv/examples/graph_demo.rs`, cargo feature `graph` = lance + the lance-csr
  Cypher engine; run with `cargo run --release -p lance-csr-hv --features graph --example graph_demo`). Three Lance
  datasets side by side (person, knows, hv with bundle + binary columns written by `store::save` and read back with
  `store::load`), 2,000 synthetic people, the engine reading the same person and knows tables. Output for target
  Person1234 described by name + city + job + a WRONG hobby: (1) exact Cypher on that description returns 0 rows;
  (2) two-stage hypervector search (Hamming top-100, exact re-rank) ranks the target first (cos 0.753 vs 0.523 for the
  runner-up) and attribution shows job=welder 4,304, name=Person1234 4,192, city=Osaka 4,136, hobby=jazz -156 (the wrong
  fact contributes negatively); (3) the engine expands the top candidates through exact KNOWS edges; (4) without the
  unique name, city + job alone match 22 people exactly. Honest note: my first version of this demo gave only city,
  job and a wrong hobby, which fits about 22 to 25 people equally well, so the target was NOT in the top 5; that was a
  badly designed description, not an index failure, and the demo was changed to include the name and to print the
  ambiguity count. Caveats: synthetic data, tiny scale, exact-value facts only; it shows the plumbing (one set of Lance
  tables serving exact Cypher and hypervector search) not accuracy. Default-feature tests (30) and clippy
  (`--features graph`, `-D warnings`) pass.
- 2026-11-19: `ComplexIndex` scale test (`crates/lance-csr-hv/examples/complex_scale.rs`, release, one thread, 100,000
  synthetic joint-FPE records of 4 uniform features in [-2.5, 2.5), complex dim 512 (409 MB of records), 100 queries =
  stored record's features plus uniform noise of scale 0.1; sigma 0.8): recall@1 of the source record is 0.85 for the
  exact scan AND 0.85 for every candidate-set size (K = 10, 50, 200, 1000); the sign-bit Hamming stage never dropped
  a record the exact scan found. Latency per query: exact scan 167.6 ms, two-stage 3.8 to 4.1 ms at K <= 200 (about
  41x faster), 7.5 ms at K=1000. Build 4.4 s. The 0.85 is below 1.0 because 100,000 points in a 4-D box are dense
  enough that noise of 0.1 sometimes makes another record the nearest one; it is a property of this synthetic
  setup, identical for exact and two-stage search, not index loss. Caveats: random independent features, 4 dims,
  synthetic noise, single thread, one record size; recall on real, clustered data is untested.

## Literature review round 2 (2026-11-19) and what it changed

Sources read (search snippets and abstract/summary pages only, not full papers; figures are the authors' claims):
- Kernel view of HDC encoders: Generalized HRR (Yeung, Zou, Imani, arXiv 2405.09689) and a 2026 Frontiers/PMC paper
  (PMC12929535) state that FPE with random phasors is equivalent to random Fourier features, with the kernel width as
  the key knob (small width for decoding/retrieval/factorisation, intermediate, about 0.5 in their experiments, for
  classification, sweep it rather than fix it). This independently supports our finding that sigma 0.5 was best.
- NysHD (Zhao et al., AAAI 2025, "Bridging the gap between HDC and kernel methods via the Nystrom method"): build the
  mapping from any PSD similarity with Nystrom landmarks (data-adaptive) instead of random features; claims about 11%
  and 17% higher accuracy on graph and string datasets over existing HDC encoders. An FPGA paper (arXiv 2512.08089)
  notes landmark redundancy from uniform sampling.
- VS-Graph (Poursiami et al., arXiv 2512.03394, NICE 2026): spike-diffusion node ranks + associative message passing
  in hypervector space, robust at reduced dimension, beats GraphHD, competitive with GNNs on small TU datasets.
- HDGL (Dalvi and Honavar, WSDM 2025, arXiv 2402.17073): HDC for node classification and link prediction, claimed
  competitive with GNNs at lower cost.
- PSP-HDC (arXiv 2605.07999): graph-structured binding where interactions exist only along graph edges, trainable
  scalar embeddings over a fixed random basis, class-prototype explanations at parameter and group level; tested on a
  58-sample materials dataset (0.910 accuracy vs SVM 0.885), so evidence is small-sample.
- SupHDC (arXiv 2609.32320, v1 preprint): superpose several keyed queries, encode once, recover with slot classifiers;
  claims 1.39x analytical and up to 2.01x measured speedup (Raspberry Pi 5) with 0 to 2.7 point accuracy loss.
- Gaps I found: no HDC paper on entity resolution / record linkage (privacy-preserving linkage uses Bloom filters and
  LSH); no 2025-2026 result showing HDC matching gradient boosting on tabular data; Hamming/sign-code first stages
  correspond to SimHash-style LSH, a well studied area.

Experiments run because of this review:
- VS-Graph-style encoding on AMLworld pattern types (`experiments/phase2/aml_patterns_vs.py`, my implementation from the
  paper's description, not the authors' code; D=4096; 20 splits, macro-F1, chance 0.125; the paper's undirected form
  vs a DIRECTED variant that diffuses and passes messages along out- and in-edges and concatenates). k per class
  1 / 2 / 5 / 10 / 80%:
    undirected            0.136 / 0.164 / 0.188 / 0.194 / 0.194  (fails: fan-in vs fan-out look identical)
    directed (K=2, L=2)   0.569 / 0.602 / 0.633 / 0.629 / 0.582
    directed K=1, L=1     0.605 / 0.613 / 0.615 / 0.618 / 0.596
    directed K=3, L=3     0.576 / 0.601 / 0.651 / 0.663 / 0.652
  versus the earlier results at the same k: degree-based HDC (deg1) 0.391 / 0.523 / 0.634 / 0.666 / 0.705; logistic
  regression on handcrafted stats 0.423 / 0.545 / 0.634 / 0.724 / 0.784; WL-SVM 0.466 / 0.603 / 0.725 / 0.763 / 0.797.
  Reading: directed VS-Graph is the best method at 1 example per class (0.605 vs 0.466 WL-SVM, 0.391 deg1) and ties at
  2 (0.613 vs 0.603), then falls behind WL-SVM from 5 per class and plateaus below deg1/WL at full data. So the
  few-shot advantage claimed for HDC reproduces here, but only at 1 to 2 examples per class. Direction is essential on
  this task; the paper's undirected formulation is near chance. Caveats: patterns are small and synthetic; my
  reading of the method may differ from the authors' code; alpha and the rank-tie handling are my choices.

## Evidence gaps closed in this round (2026-11-19). All datasets below are internal-use only; see DATASETS.md.

- Nystrom (NysHD-style) encoder vs random Fourier features (`experiments/phase2/aml_nystrom.py`, AMLworld accounts, same
  split/metric/readout as the FPE runs; kernel exp(-gamma ||x-y||^2) with gamma = sigma^2/2, sigma 0.5; M = 1,024
  landmarks = 1,024 real dims per component; 3 seeds). A first run without feature rescaling gave AP 0.122 (uniform
  landmarks) and 0.128 (k-means landmarks); that was a bug in my comparison, not a result: Nystrom features have unit
  norm while FPE features have norm sqrt(D), so the same logistic-regression C regularised them far more (the
  unscaled outputs are kept in `nystrom_unscaled.out`, not committed). After multiplying the features by sqrt(M):
  uniform landmarks AP 0.209 / recall@1% 0.216 (sd 0.010), k-means landmarks AP 0.221 / 0.223 (sd 0.003). The
  random-Fourier (FPE joint-RBF) result at the same real dims (D=512 complex) was AP 0.225 / 0.224. So the data-adaptive
  encoder TIES random features here (0.221 vs 0.225 within the seed spread) rather than beating them; at the literature's
  claimed scale of improvement (11% to 17% on graph and string data) we see none on this numeric task.
- WDC Products pair-wise matching (`experiments/phase3/wdc_eval.py`; terms not stated by WDC, internal only). Unsupervised
  similarity scorers with one threshold tuned on the validation set (valid_large, 4,500 pairs, 500 positive), test = the
  gold-standard sets (4,500 pairs, 500 positive each). F1 of the match class (precision, recall); hdc_idf and hybrid are
  means over 3 codebook seeds (D=4096):
    50pair, 0% unseen:   tfidf 0.381, hdc_idf 0.391, dense 0.414, hybrid 0.416
    50pair, 50% unseen:  tfidf 0.411, hdc_idf 0.408, dense 0.416, hybrid 0.428
    50pair, 100% unseen: tfidf 0.413, hdc_idf 0.414, dense 0.446, hybrid 0.451
    80pair, 0% unseen:   tfidf 0.318, hdc_idf 0.321, dense 0.359, hybrid 0.356
    80pair, 50% unseen:  tfidf 0.363, hdc_idf 0.355, dense 0.392, hybrid 0.407
    80pair, 100% unseen: tfidf 0.361, hdc_idf 0.364, dense 0.396, hybrid 0.405
  Reading: the IDF-weighted hypervector encoding is within 1 point of TF-IDF everywhere (it is essentially a sketch of it),
  dense embeddings lead by 3 to 5 points, and the hybrid is the best or tied-best in 5 of 6 sets (up by 0.5 to 1.5 points
  over dense, within noise on some). All values are low because WDC is built from hard corner cases and these scorers are
  not trained; fine-tuned matchers reach far higher, so these numbers are NOT comparable to published results. Same
  conclusion as Abt-Buy: hypervectors match lexical retrieval, dense models win on semantics.
- Elliptic (real Bitcoin fraud labels; `experiments/phase3/elliptic_eval.py`; terms unverified, internal only; the Kaggle CLI
  download worked with the existing credentials). 203,769 nodes, 234,355 edges; temporal protocol: train steps 1-29
  (26,381 labelled, 2,871 illicit), threshold on steps 30-34, test steps 35-49 (16,670 labelled, 1,083 illicit). Illicit-class
  F1 at the validation threshold / average precision:
    gbm_local (93 local features)              0.713 / 0.766
    gbm_all (165 shipped features)             0.762 / 0.790
    gbm_local_nb (+ in/out neighbour means)    0.710 / 0.787
    lr_local_nb (linear control)               0.365 / 0.420
    fpe_own   sigma 0.05 / 0.1 / 0.2           0.555 / 0.455 / 0.383 F1;  AP 0.312 / 0.390 / 0.549
    fpe_nb    sigma 0.05 / 0.1 / 0.2           0.499 / 0.481 / 0.471 F1;  AP 0.527 / 0.559 / 0.505
  Reading: on real fraud data the joint-RBF hypervector encoding with a linear head is far behind boosting (best F1 0.555,
  best AP 0.559 vs 0.762 / 0.790), although it is far above the linear control on the raw features (0.365 / 0.420), and
  neighbour embeddings lift AP substantially (sigma 0.05: 0.312 to 0.527, sigma 0.1: 0.390 to 0.559) while they barely help
  boosting (0.766 to 0.787). F1 at a validation-chosen threshold is noisy under Elliptic's known temporal shift, so AP is the
  steadier number. Caveats: one sigma grid (0.05, 0.1, 0.2) at D=1024, logistic head C=0.1 untuned, 93 standardised and
  clipped features; the 165-feature boosting number uses the aggregated-neighbour features Elliptic ships.
- Incremental updates (`crates/lance-csr-hv/src/index.rs`): `HvIndex::update`, `add_fact` (weighted add or retraction of one
  fact, exact for integer bundles so add-then-remove restores the record bit for bit), `remove` (tombstone), `compact`,
  `live_len`; `store::save` refuses an index with tombstones. 3 new tests pass (33 total, default features): exact restoration
  after add/remove of a fact with search following the edit, `update` replacement, removed records never returned and
  `compact` renumbering. Cost benchmark still to run.
- Incremental-update cost, Rust (`crates/lance-csr-hv/examples/update_bench.rs`, release, one thread, 50,000 random
  records of 30 facts, D=4096; full index build 5.6 s = 112 us per record). Per operation: `add_fact` (+1) 15.2 us,
  `add_fact` (-1, retract) 15.1 us, `update` (replace whole record) 15.7 us, re-encoding a 30-fact record from cached fact
  vectors 67.4 us, `remove` (tombstone) 0.002 us. Two-stage search (K=50) before edits 4.82 ms/query, after 100,000
  `add_fact` edits + 1,000 updates + 10,000 removals 7.36 ms/query: a rise of about 50% that I have not explained (tombstone
  filtering in the Hamming scan and machine noise are candidates; not investigated). Reading: one fact edit is about 4x
  cheaper than re-encoding the record and 5 orders of magnitude cheaper than rebuilding the index, and touches nothing else;
  the edit is exact for integer bundles (tested bit-for-bit). Caveats: synthetic records, single thread, no persistence cost
  (editing a Lance-backed row would add a write), cached fact vectors assumed.
- Learning-update cost, Python (`experiments/phase2/learning_update_cost.py`, AMLworld pattern types, 4096-dim degree
  hypervectors vs 16 handcrafted statistics, wall clock, one process): adding one labelled example to the HDC class memory
  takes 1.4 to 2.0 us (removing it again 1.3 to 3.5 us) regardless of how many examples are retained (8 to 320), while
  refitting logistic regression on the retained examples takes 14.7 / 15.3 / 18.0 / 27.2 ms and refitting a small MLP
  (64 hidden units) 104 / 117 / 132 / 258 ms for 8 / 40 / 160 / 320 retained examples. That is roughly 10^4 times cheaper per
  update than logistic regression and 10^5 times cheaper than the MLP, and the cost does not grow with retained data,
  consistent with the telecom study's claim. It must be read together with the accuracy results: the cheap update buys a model
  that is behind the refit models at 5+ examples per class on this task (see the AML pattern tables), and a tuned
  online learner (e.g. SGD or partial_fit) would narrow the cost gap; I did not test that.
- GraphHD on the missing TU datasets (`experiments/phase1/graphhd_tu.py`; the cleaned nd7141 mirror, NOT the standard
  TUDataset splits, see DATASETS.md; GraphHD protocol as before: 10-fold stratified CV x 3, mean accuracy, majority class in
  brackets). GraphHD D=4096 / D=10000 vs our 1-WL + linear SVM:
    PTC_FM (242 graphs)    0.596 / 0.602  vs 0.634  (majority 0.649: all three are at or below the majority class)
    NCI1 (3,785)           0.636 / 0.638  vs 0.749  (majority 0.529)
    DD (1,178)             0.741 / 0.752  vs 0.735  (majority 0.587)
    MUTAG cleaned (135)    0.844 / 0.842  vs 0.849  (majority 0.689)
    PROTEINS cleaned (975) 0.702 / 0.701  vs 0.730  (majority 0.648)
  Reading: GraphHD is competitive with the kernel baseline on DD (+1.7 points) and MUTAG (tie), behind by 2.8 points on
  PROTEINS, and far behind on NCI1 (-11 points), matching the GraphHD paper's own statement that kernels are better on NCI1.
  PTC_FM is not informative (no method beats the majority class after cleaning). Together with the earlier uncleaned MUTAG
  / PROTEINS / IMDB-BINARY runs, the encoder sanity check (Phase 0b) now covers all five planned sets plus one extra.
  Still not comparable to published numbers (cleaned data, our own WL baseline, no GNN baselines run).
- Persistence of `ComplexIndex` in Lance done and verified: `store::save_complex` / `store::load_complex` (id, re and im as
  FixedSizeList<Float32, dim>, sign code as FixedSizeBinary(2*dim/8)); the first attempt to build the test binary failed at
  the linker for lack of disk space (LNK1180 / LNK1140), so tests were rebuilt with debug info off (`CARGO_PROFILE_TEST_DEBUG=0`,
  separate `target/lean`). With `--features lance`: 36 tests pass, including a 500-record complex round trip that asserts
  identical records, identical sign codes and identical search results before and after.
- MetaQA / multi-hop retrieval on real data: NOT closed. The only source (Google Drive) returns 401 to the CLI and the
  Hugging Face copies lack the knowledge base. Multi-hop retrieval therefore remains untested on real data; the only
  evidence is the baseline's exact path-composition identity (unit-tested) and the pattern-type graph results.
- Elliptic, fairer tuning (`experiments/phase3/elliptic_tune.py`, `elliptic_gbm_tune.py`; internal use only; same temporal
  split train 1-29 / validate 30-34 / test 35-49; configuration chosen by VALIDATION average precision only). The earlier
  FPE numbers (best AP 0.559) used clipped z-scores on heavy-tailed features; with a quantile (rank-gauss) transform fitted on
  train steps, D=1024 complex, a sweep over sigma (0.03, 0.06, 0.1, 0.2) and logistic C (0.01, 0.1, 1) gives test AP between
  0.676 and 0.803. Selected by validation AP: fpe_nb (own + mean-in + mean-out neighbour embeddings), sigma 0.1, C 0.01:
  test AP 0.803, test illicit F1 0.674 (own-only best by validation: sigma 0.1, C 0.01: AP 0.781, F1 0.625). Boosting,
  tuned on the same validation split over an 8-point grid (learning rate 0.03/0.1, leaves 15/63, L2 0/10; 300 trees):
  local 93 features: selected (0.1, 63, 0): test AP 0.766, F1 0.751; all 165 shipped features (0.1, 15, 0): AP 0.797,
  F1 0.761; local + neighbour means of the quantile-transformed features (0.1, 63, 0): AP 0.796, F1 0.751 (untuned defaults
  earlier: 0.766 / 0.790 / 0.787 AP). Reading: with a rank-based input transform the hypervector encoder (random-Fourier
  kernel features + a plain linear head) reaches ranking quality (AP) equal to tuned boosting on the same information
  (0.803 vs 0.796 to 0.797; the 0.006 gap is within what a single split can resolve, and boosting's grid was small), and
  its neighbour embeddings add about 0.02 AP over own-only, but it is clearly worse at the thresholded decision
  (F1 0.674 vs 0.751 to 0.761): the logistic head's scores are less well calibrated across Elliptic's time shift, so a
  validation-chosen threshold transfers worse. Both are single temporal splits on one dataset with no seed variation for
  boosting; I did not tune the FPE side beyond sigma and C, nor try a class-weight or threshold-calibration fix.
  Lesson recorded for the encoder: heavy-tailed inputs need a monotone rank transform before kernel (FPE) encoding; this
  moved the AP by up to 0.44 on this dataset and is cheap, so the Rust `Fpe` pipeline should apply it by default.
- Clippy with `--features graph --all-targets -D warnings` (the graph demo and every example): clean.
- CORRECTION (same day): the line above that says clippy with `--features graph --all-targets` was clean was wrong when I
  wrote it. That run had failed on two `needless_range_loop` lints in `examples/update_bench.rs` (I read the task's last
  line, not its result, before logging). Fixed afterwards; `cargo clippy -p lance-csr-hv --all-targets -- -D warnings` now
  passes for the default features (verified), and the graph-feature run is repeated below.
- CORRECTION to the incremental-update benchmark: a repeat at n = 20,000 records (D=4096, 30 facts) gives add_fact 15.4 us,
  retract 15.6 us, update 15.5 us, re-encode 56.9 us, remove 0.001 us, and search 1.85 ms/query before vs 1.57 ms after
  100,000 edits + 1,000 updates + 10,000 removals, i.e. no slowdown. The 4.82 to 7.36 ms rise seen at n = 50,000 is
  therefore most likely noise or memory effects of that run, not a cost of editing or tombstones; I did not isolate it.
- Literature round 2b (search snippets only; vendor figures are the vendors' own claims). Binary first stage + full-precision
  rescoring is established vector-database practice, not a new idea: Qdrant documents oversampling plus rescoring (its
  benchmark reports 1-bit quantization recalling 0.605 of the exact results without rescoring, 0.977 Recall@10 at oversampling 2
  and 0.988 at 4), Azure AI Search and MongoDB describe the same pattern (MongoDB claims 96% less memory with up to 95% accuracy
  retained). This agrees with our measurements (binary alone loses 4 to 6 points on Abt-Buy; re-ranking 50 candidates recovers
  it) and means the index design is a re-derivation of standard practice. What the bundle adds is the exact additive
  decomposition used for attribution (a stored full-precision bundle serves both rescoring and explanation). Azure notes binary
  quantization works best on zero-centred embeddings, which holds for our bipolar/FPE bundles.
- Literature gap: no source found that combines vector-symbolic/hyperdimensional encodings with RAG, knowledge graphs and
  explainable retrieval; recent graph/hypergraph memory and RAG papers (HyperMem arXiv 2604.08256, HKVM-RAG 2606.07218,
  HVM-GraphRAG 2607.24861, a confidence/timestamp-aware embedding preprint 2604.20598) use dense embeddings or hypergraphs.
  That is an open niche for an exact, decomposable, edit-in-place retrieval layer, but also a warning that nobody has shown
  demand for it.
- AML accounts with the rank transform (`aml_numeric_fpe.py ... prod 1 quantile`; joint-RBF FPE, D=512 complex, logistic head,
  3 seeds; quantile-normal transform of the log features, fitted on all accounts without labels, then clipped to +-4): AP /
  recall@1% at sigma 0.35: 0.246 / 0.237; sigma 0.5: 0.244 / 0.238; sigma 0.7: 0.231 / 0.233, versus 0.225 / 0.224 with clipped
  z-scores (+9% relative AP). Baselines recomputed on the same transformed inputs: logistic regression on own + neighbour means
  0.081 (was 0.070), boosting own-only 0.210, boosting own + neighbour means 0.265 (it was 0.284 on the clipped z-scores, so
  the boosting reference moved down while FPE moved up; the gap to the best tabular result is now 0.246 vs 0.284, 87%, or vs 0.265,
  93%, on the same inputs; it was 79% before). So the rank transform helps the hypervector encoder on both real-label (Elliptic)
  and synthetic (AMLworld) data, by far more on Elliptic. Caveat: the transform is fitted on all accounts (unsupervised, no labels),
  not on the training split only; single split protocol of earlier runs; boosting not tuned here.
- Rust rank scaler (`crates/lance-csr-hv/src/scaler.rs`, `QuantileScaler`): fit on one feature's training values
  (`n_quantiles` knots, clip), `transform` maps a value through the empirical CDF (mid-rank for ties, linear interpolation
  between knots) and Acklam's inverse normal CDF, clipped; constant columns map to 0, non-finite inputs to 0. 5 tests: inverse
  normal against known values (0.975 -> 1.95996, 0.001 -> -3.0902), output of a heavy-tailed log-uniform input has mean within
  0.05 of 0 and std within 0.05 of 1, monotone with ties together, safe on constant/out-of-range/NaN, and a kernel test showing
  200 and 2,000 (log-uniform amounts) are separated after rank scaling (FPE cosine < 0.3 at sigma 2) but stay close under a plain
  z-score (> 0.6). One of my first versions of that last test used the wrong sigma and failed; I computed the expected cosine
  by hand (about 0.72) before changing it, rather than loosening the bound blindly. Crate: 38 tests with default features,
  clippy clean (`cargo clippy -p lance-csr-hv --all-targets -- -D warnings`).
- Verification note (same day): after the disk-full episode `target/debug` held a corrupt PDB file
  (`examples/er_eval.pdb`, LNK1285), so a plain `cargo test` in the default target directory failed at the linker and my
  first test-count line did not print; I only noticed after committing the scaler entry above. Re-verified in a clean separate
  directory (`target/lean`, debug info off): 38 tests pass with default features and 41 with `--features lance`, both as
  stated. I did not delete the corrupt file; use the lean directory (or delete `target/debug`) for test runs.
- AMLworld HI-Medium account detection (`aml_numeric_fpe.py 256 0.35,0.5 prod 1 quantile` with `AML_TRANS` pointing at the
  3.03 GB HI-Medium transactions; 2,077,023 accounts, 41,857 positive = 2.0%, 2,998,917 unique edges; same split, metric,
  readout and 3 seeds as HI-Small; D=256 complex per component to keep memory safe, rank-transformed log features). AP /
  recall@1%: FPE joint-RBF sigma 0.35: 0.291 / 0.213; sigma 0.5: 0.296 / 0.216; boosting own-only 0.281 / 0.205; boosting
  own + neighbour means 0.352 / 0.248; logistic regression own + neighbour means 0.113 / 0.102. So at 4x the accounts the
  hypervector linear readout reaches 84% of boosting's AP (0.296 vs 0.352) and beats own-features-only boosting (0.281)
  with only 256 complex dimensions per component; the ratio on HI-Small was 87% to 93%. Consistent picture across both
  scales: close to, not above, boosting. Synthetic data; boosting untuned; one dimension and two sigma values.
- Two-stage index recall on real, clustered vectors (`experiments/phase2/real_index_recall.py`; all 2,077,023 AMLworld HI-Medium
  accounts encoded as joint-RBF FPE vectors, D=256 complex = 512 real, sigma 0.5, rank-transformed features; 100 random query
  accounts, query excluded; ground truth = exact top-10 by cosine over all accounts; two-stage = sign-code (Hamming) top-K, then
  exact re-rank; one process, numpy, so latency is not comparable to the Rust numbers and is not reported). Top-1 recall
  (tie-tolerant: the best re-ranked candidate's cosine within 0.01 of the exact best) is 1.00 for K = 10, 50, 200, 1000, but the
  exact top-1 is a near duplicate (cosine >= 0.99) for 84 of the 100 queries, so top-1 is an easy target here. Overlap@10 with
  the exact top-10: K=10: 0.46, K=50: 0.74, K=200: 0.81, K=1000: 0.86. Reading: on clustered real feature vectors the binary
  first stage reliably keeps the single nearest neighbour but loses part of the top-10 set at small K, because many accounts are
  near-ties of one another and sign codes reorder near-equal cosines; the strict set-overlap metric penalises interchangeable
  ties, so 0.46 to 0.86 overstates how much usable recall is lost, but it also means K = 10 is too small and K >= 200 is needed to
  recover about 80% of the exact top-10. This partly qualifies the earlier synthetic result (recall 1.00 at K = 10 on random,
  well-separated planted records) and the Abt-Buy result (K = 50 within 0.3 points on top-1). Caveats: 100 queries, one dimension,
  synthetic transactions, ground truth by cosine on the encoding itself (not by downstream usefulness).

## Status after the evidence-gap and literature round (2026-11-19)

Closed since the previous open-items list: incremental updates (Rust API, tests, cost measured); Python bindings for `HvIndex`;
graph demo; `ComplexIndex` scale test and persistence; real-data fraud (Elliptic, with a fair tuning protocol); larger AMLworld
(HI-Medium, 2.08 million accounts); NCI1 / DD / PTC_FM (cleaned mirror versions only, not comparable to the literature); WDC
Products; two-stage recall on real clustered vectors; literature round 2 with four literature-driven experiments (Nystrom: tie;
directed VS-Graph: wins at 1 to 2 examples per class; quantile transform: large gain on Elliptic, +9% on AML; binary
quantization: already standard practice).

Still open or only partly closed:
1. Multi-hop retrieval on real data (MetaQA unobtainable here; Google Drive returns 401). Not tested.
2. Python bindings for `ComplexIndex`, `QuantileScaler` and the incremental-update methods (only `HvIndex` search / attribute /
   add are bound).
3. TUDataset standard splits (the official host does not resolve here; results use the cleaned mirror).
4. Thresholded decisions: the FPE encoder ties tuned boosting on AP on Elliptic but is behind on F1 (0.674 vs 0.751 to 0.761);
   calibration or threshold fixes were not tried.
5. Boosting and baselines on the AML tasks were not tuned (Elliptic's boosting was); the FPE side was tuned only over sigma and C.
6. GNN baselines were never run (the GraphHD / HDGL / VS-Graph papers compare against GCN / GAT / GIN; we compared against our own
   WL kernel and boosting only).
7. Real (non-synthetic) transaction data beyond Elliptic's Bitcoin graph; AMLworld is synthetic.
8. The Rust crate has no ANN structure (brute-force Hamming pass) and no persisted-update path (edits are in memory).
9. Quantile scaler is not yet wired into a Rust end-to-end example (the Python experiments use it; Rust only has the tested unit).
10. Licenses for Elliptic, WDC, the cleaned TU mirror and the Kaggle AMLworld page remain unverified; results from them are for
    internal use only (see DATASETS.md).

## Improvement-area research (2026-11-19, search snippets and abstracts only; I have not read the full papers or reproduced them)

Areas researched and what the sources say:
1. Binary first stage (our recall problem). RaBitQ (SIGMOD 2024, arXiv 2405.12497) is a 1-bit quantizer with a random rotation
   before the sign step and a provable O(1/sqrt(D)) error bound on the distance estimate, claimed to beat product quantization;
   Extended RaBitQ gives 2 to 4 bits per dimension with an asymptotically optimal bound (quantization slows at higher bit
   widths); LanceDB, our storage layer, already ships a RaBitQ index (feature blog). Sign-only codes lack the bound.
2. Thresholds under shift (our Elliptic F1 gap). Calibration papers (arXiv 2401.05240 on bank-account fraud) report isotonic and
   beta calibration holding up better than Platt scaling when training and test differ, recommend decoupling the threshold from the
   model so it can be re-set after deployment, and argue shift usually breaks the threshold rather than the signal. Elliptic
   papers (EvolveGCN arXiv 1902.10191, the original GCN study arXiv 1908.02591) document the step-43 darknet-market shutdown after
   which every method degrades, including a random forest retrained at every step; the one GitHub comparison I found shows trees
   matching or beating GNNs on this split (unverified).
3. Closing the gap to boosting on tabular data (our AML accounts). No source I found shows kernel or hypervector features beating
   tuned boosting; a 2026 benchmark roundup says boosting still leads on large tabular tasks and tabular foundation models on small
   ones; random-feature representation boosting (arXiv 2501.18283) combines random features with boosting-style training; I found
   nothing on random Fourier features with heavy-tailed inputs, so our rank-transform finding is not backed by a source here.
4. Matching accuracy (Abt-Buy, WDC). Rank fusion of lexical and dense retrieval (reciprocal rank fusion, k=60 by convention) is the
   standard hybrid; a fusion-function analysis (arXiv 2210.11934) found convex combination can beat RRF, so results are mixed; a
   product-linking paper argues blocking recall caps pipeline recall and cross-encoder re-ranking supplies precision. Our
   random-projection hybrid is a fusion variant; RRF and cross-encoder re-ranking were not tested.
5. Training the hypervector classifier (our few-shot and pattern results). Perceptron-style retraining, OnlineHD (similarity-weighted
   update, single pass), AdaptHD (learning-rate schedules), LeHDC and a 2026 margin-based variant (arXiv 2603.03830) all improve on
   plain prototype summing; a review notes no guidance for choosing the OnlineHD learning rate. Our class memories are plain sums.
6. Multi-hop. PathHD (arXiv 2512.09369) scores relation paths with block-diagonal GHRR hypervectors (non-commutative binding keeps
   order and direction), top-K by cosine, one LLM call per query; claims 40 to 60% lower latency and 3 to 5x lower GPU memory, on
   WebQSP, CWQ and GrailQA, with no independent replication found; two of those datasets were audited as roughly half incorrect.
7. Explanation evaluation. 2024 to 2026 papers criticise deletion/insertion and comprehensiveness/sufficiency faithfulness metrics
   for depending on the baseline and creating out-of-distribution inputs (arXiv 2512.11433, 2601.03089), and propose normalised AOPC
   (ACL 2025) and soundness/completeness (TMLR 2024). Our explanation test is a precision-of-top-3 proxy and has none of these
   controls.

Experiments run in response (this round):
- Elliptic ranking vs threshold diagnostic (`experiments/phase3/elliptic_diag.py`; same split and selected configurations as
  `elliptic_tune.py`). Test AP / F1 at the validation-chosen threshold / ORACLE best-threshold F1 on test (uses test labels, only to
  separate ranking from threshold): fpe_nb 0.803 / 0.674 / 0.795; boosting local + neighbour means 0.796 / 0.751 / 0.805. At the
  validation threshold fpe_nb flags 8.1% of test nodes (precision 0.607, recall 0.757) against 6.5% truly illicit; boosting flags
  6.2% (precision 0.771, recall 0.732). The validation window (steps 30-34) is 16.8% illicit and the test window 6.5%, a prior
  shift. So the encoders rank equally well (oracle F1 within 0.01) and the F1 deficit is entirely threshold transfer. A flag-rate
  rule (flag the top 16.8%, the validation prevalence) is worse for both (F1 0.464 / 0.447). Logistic head without class weights,
  same features: C=0.01: AP 0.802, F1 0.700 (flags 7.3%), oracle 0.800; C=0.1: AP 0.792, F1 0.590, oracle 0.791; C=1: AP 0.785,
  F1 0.538, oracle 0.779. Dropping the class weights narrows the F1 gap from 0.077 to 0.051 but does not close it, and less
  regularisation widens it. Not tried: isotonic or beta calibration with a re-set threshold, prior-shift correction with an
  estimated test prevalence, recency-weighted validation.
- RaBitQ-style first stage (`real_index_recall.py` with variants; 2,077,023 real account vectors, D=256 complex, 100 queries, same
  protocol as before). Overlap@10 with the exact top-10 at K = 10 / 50 / 200 / 1000 (top-1 recall is 1.00 throughout): raw sign
  codes 0.46 / 0.74 / 0.81 / 0.86; mean-centred sign codes 0.49 / 0.77 / 0.83 / 0.87; centred and randomly rotated (RaBitQ-style)
  0.47 / 0.76 / 0.82 / 0.86. Centring helps by about 0.02 to 0.03; the random rotation adds nothing here (our FPE coordinates are
  already near-random projections). The remaining loss looks intrinsic to 512 one-bit codes on clustered near-ties; multi-bit codes
  (Extended RaBitQ) or larger D are the untested next lever, and LanceDB's native RaBitQ index could replace our brute-force pass.

Ranked improvement leads (expected value for effort; none of these is verified beyond what is stated above):
1. Fix threshold transfer for the hypervector classifiers: since ranking quality already equals boosting on Elliptic, test isotonic
   or beta calibration with a re-set threshold, a prior-shift correction, and recency-weighted validation. Cheap, directly targets the
   largest measured deficit.
2. Replace plain class-memory sums with similarity-weighted (OnlineHD) or perceptron-style retraining and measure the few-shot gain
   against the cost advantage; this targets both the AML pattern task and the learning-cost claim.
3. Use LanceDB's RaBitQ index (or implement Extended RaBitQ) for the first stage instead of the brute-force sign scan, and add
   mean-centring now (a small, free gain).
4. Add rank fusion (RRF and a cross-encoder or dense re-rank) to the entity-resolution pipeline and compare against our random-
   projection hybrid on Abt-Buy and WDC.
5. Strengthen the explanation evidence with a normalised-AOPC style test against several baselines.
6. Multi-hop: PathHD-style non-commutative (GHRR) path binding is the only literature-backed route; it needs a dataset we can
   actually download and a benchmark with trustworthy labels.

## Multi-hop retrieval on real data: MetaQA (2026-11-19; dataset supplied by the user; CC BY 3.0, see DATASETS.md)

Setup (`experiments/phase3/metaqa_eval.py`, `metaqa_link.py`): knowledge base of 134,741 triples over 43,234 entities and 9 relations
(directed_by, written_by, starred_actors, has_genre, has_tags, in_language, release_year and two small rating relations); test
questions of 1, 2 and 3 hops with a topic entity in brackets; the relation path is the ORACLE path derived from the question-type
annotation (e.g. actor_to_movie_to_director), so no question parsing or relation prediction is evaluated, only retrieval and
traversal. Findings about the data: MetaQA's gold answers equal exact traversal with the topic entity removed at every step
(verified on 300 questions per hop count: exact match 1.000 at 2 and 3 hops, 0.940 exact match / 0.980 F1 at 1 hop; the 1-hop
set comes from WikiMovies and differs from the triple store in about 6% of questions). My first run scored the hypervector
memory against plain traversal (which includes the topic entity); that reference was wrong and its numbers are superseded
(kept as `metaqa_v1_superseded.out`, not committed); the corrected run below scores against the real gold answers.

(1) Pure hypervector graph memory (`metaqa_eval.py 1024,4096,16384 300`): M[e] = sum over outgoing and reverse edges of
relation_vector x entity_vector (MAP); one hop sums the memories of the current set, unbinds the relation and keeps entities
with score > 0.5; nothing else is consulted. Answer-set F1 (precision, recall; exact-set match), 300 questions per hop count
(100 at D=16384):
    D=1024:   1-hop 0.922 (P 0.907, R 1.000; EM 0.870); 2-hop 0.622 (P 0.596, R 0.979; EM 0.527); 3-hop 0.090 (P 0.080, R 0.847; EM 0.057)
    D=4096:   1-hop 0.980 (EM 0.940, equal to exact traversal); 2-hop 0.892 (P 0.883, R 0.996; EM 0.847); 3-hop 0.305 (P 0.290, R 0.939; EM 0.250)
    D=16384:  1-hop 0.975 (EM 0.930); 2-hop 0.969 (P 0.967, R 0.999; EM 0.960); 3-hop 0.590 (P 0.569, R 0.983; EM 0.500)
Reading: the memory never loses answers (recall 0.85 to 1.00) but its precision falls with depth because the number of bundled
terms grows with every hop and the noise per entity score is about sqrt(terms / D): at 3 hops a 16x larger D (1,024 to 16,384)
lifts F1 only from 0.09 to 0.59. Pure hypervector multi-hop therefore needs very large dimensions, and the memory is
43,234 x D integers (about 2.8 GB at D=16,384 in float32). Exact traversal is perfect (F1 1.000 at 2 and 3 hops) and far cheaper
when the path is known, so this experiment measures the capacity limit of a bundled graph memory; it is not an argument for using
one.
(2) Hypervector shortlist plus exact verification: the same memory with a permissive threshold (0.25), every candidate then checked
against the exact adjacency of the current set: 2-hop F1 0.997 (D=1024), 0.999 (4096), 1.000 (16384); 3-hop F1 0.928 / 0.981 / 0.997
(precision 0.98 to 1.00, recall 0.892 / 0.966 / 0.994). That is the shortlist recall of the memory, not a useful system: the
verification step uses the exact adjacency, which by itself already yields the answer when the path is known.
(3) Typo-robust entity linking in front of exact traversal (`metaqa_link.py`, one run, 300 questions per hop count, one codebook
seed): each topic mention is corrupted (every character replaced or swapped with probability p), linked to an entity, and the
answer is exact traversal from the linked entity. Answer F1 for 2-hop questions (1-hop and 3-hop are similar; the full tables are in
the run output) at p = 0 / 0.05 / 0.1 / 0.2: exact string lookup 0.99 / 0.55 / 0.31 / 0.11; character-trigram TF-IDF (sklearn)
0.99 / 0.94 / 0.84 / 0.60; hypervector trigram sketch (IDF-weighted, D=4096) 0.99 / 0.97 / 0.86 / 0.66; TF-IDF restricted to
the entity type of the oracle path 1.00 / 0.97 / 0.88 / 0.71; hypervector sketch restricted to that type 1.00 / 0.99 / 0.91 / 0.75.
Link accuracy tracks answer F1 closely (3-hop: sketch + type constraint 1.00 / 0.96 / 0.87 / 0.73 exact-match). With no typos
exact lookup links only 96% to 99% of mentions because some names are ambiguous, and the type constraint fixes that (to 1.00).
Reading: this is the one place where the fuzzy-front-end plus exact-back-end design pays off clearly on real multi-hop data:
exact lookup breaks with a few typos while a trigram index keeps answers correct, and the hypervector sketch is 3 to 6 points
better than the sklearn TF-IDF linker. Caveat: that gap is most likely due to my different trigram definition (whole-string
trigrams with padding, set-valued) rather than to hypervector algebra, since a bound-token sum with IDF weights is a random
projection of a TF-IDF vector; I did not test this, did not repeat over seeds, and the questions come from a template-based
benchmark with clean entity names.
Net for the multi-hop gap: closed on real data with the oracle path. It does not support a pure hypervector multi-hop memory at
practical dimensions; it does support hypervector fuzzy linking feeding an exact graph. Not tested: relation prediction from
the question text, PathHD-style non-commutative path scoring against candidate paths, the NTM-paraphrased questions.
- Correction (same day): the D=1024 1-hop figure above was originally left as a placeholder; it is 0.922 F1 (EM 0.870) from the run output. Also, with the 1-hop ceiling of exact traversal at EM 0.940 / F1 0.980, the D=4096 and D=16384 1-hop rows (0.980 and 0.975) are at the ceiling.

## Night session: improvement items (2026-11-19)

Literature round 3 (search snippets only). (a) Published Elliptic baselines under the temporal split: the original paper reports
random forest 0.788 illicit F1 and a GCN 0.628 (34 train steps / 15 test steps); several repos report GraphSAGE about 0.63 and
LightGBM about 0.79 and describe trees matching or beating GNNs; a preprint argues the GNN advantage rests on evaluation choices;
a leakage-resistant re-evaluation on Elliptic++ (a different variant) drops RF illicit F1 from 0.846 to 0.291. Our protocol differs
(29 train / 5 validation / 15 test steps), so none of these numbers is directly comparable. (b) Saerens EM prior-shift correction
is a standard label-free baseline; one 2026 preprint (an AI-alignment detection task, not fraud) found EM-corrected scores worse than
a threshold fitted on a few labelled items, so it was worth testing rather than assuming. (c) LanceDB now ships multi-bit
RaBitQ (IVF_RQ; its blog reports 96.2 to 96.8% recall@10 at 5 bits without refinement, vendor figures) and Extended RaBitQ is
SIGMOD 2025; an independent paper found no recall difference to a rival method at matched memory. (d) HDC n-gram text classifiers
are documented (HyperEmbed and others) but I found no direct accuracy comparison against TF-IDF plus logistic regression.

1. Elliptic threshold-transfer fixes (`experiments/phase3/elliptic_calib.py`; same split: train 1-29, validate 30-34, test 35-49;
   internal data). Test F1 under each threshold rule; the rules use only train/validation labels and UNLABELLED test scores
   (oracle uses test labels, upper bound only):
     fpe_nb (balanced, C=0.01):   AP 0.803 | val-F1 0.674 | val-recent (steps 33-34) 0.741 | iso+expF1 0.674 | iso+EM+expF1 0.742 | oracle 0.795
     fpe_nb (unweighted, C=0.01): AP 0.802 | 0.700 | 0.752 | 0.699 | 0.744 | oracle 0.800
     boosting (63 leaves):        AP 0.796 | 0.751 | 0.787 | 0.750 | 0.788 | oracle 0.805
   The Saerens EM prior estimate for the test window was 0.068 / 0.065 / 0.056 against a true 0.065 (validation window 0.168).
   Reading: isotonic calibration plus an expected-F1 threshold alone does nothing (monotone, so the decisions are identical); the
   prior-shift correction (EM) lifts the hypervector F1 from 0.674 to 0.742 (balanced) and from 0.700 to 0.744 (unweighted), and
   thresholding on the most recent validation steps works about as well (0.741 / 0.752). Boosting also benefits (0.751 to 0.788 with
   EM, 0.787 recent). The F1 gap to boosting shrinks from 0.077 to about 0.045 to 0.046 but does not close. Published GCN (0.628) and
   GraphSAGE (about 0.63) numbers are below all of these, random forest (0.788) is at the level of our boosting; protocols differ.
   Caveat: one temporal split and one dataset; EM worked here because the calibrated probabilities were informative (isotonic fitted on
   3,513 validation nodes), and the literature warns it can fail elsewhere; I did not run a labelled-few-shot threshold for comparison.
2. Retrained class memories (`experiments/phase2/aml_patterns_retrain.py`; AMLworld pattern types, 20 splits, macro-F1; centring with
   the training mean; the 'sum' column is not the same as the earlier uncentred tables, so compare within this table). Readouts sum /
   perceptron / OnlineHD, for degree-HDC and directed VS-Graph (K=3, L=3):
     k=1:  deg1 0.419 / 0.419 / 0.416;  vs 0.576 / 0.557 / 0.574
     k=2:  deg1 0.522 / 0.538 / 0.516;  vs 0.601 / 0.646 / 0.626
     k=5:  deg1 0.591 / 0.643 / 0.609;  vs 0.651 / 0.628 / 0.655
     k=10: deg1 0.617 / 0.660 / 0.629;  vs 0.663 / 0.612 / 0.654
     80%:  deg1 0.597 / 0.713 / 0.674;  vs 0.652 / 0.706 / 0.711
   Reading: retraining does nothing at 1 example per class (the examples are already classified correctly), gives mixed results at 2 to
   10 (perceptron beats the sum for deg1 at 5 and 10, loses for vs at 10), and helps clearly with more data (+0.05 to +0.12 at 80%).
   Best hypervector result at 80% is now 0.713 (deg1 perceptron) / 0.711 (vs OnlineHD) against WL-SVM 0.797; at k=5 the best is 0.655 vs
   WL-SVM 0.725. The cost advantage of sums is lost once retraining is used (needs stored vectors and passes over them).
3. MetaQA relation-path prediction (`experiments/phase3/metaqa_relpred.py`; closes the oracle-path caveat; topic mention given and
   masked, 3,000 training questions per hop count, 1,500 test questions; classifiers: TF-IDF 1-2 gram + logistic regression, hypervector
   n-gram class memory (sum) and the same retrained OnlineHD-style, bge-small + logistic regression). Question-type accuracy / answer F1
   after exact traversal from the known topic entity (vanilla questions: TF-IDF 1.000 at every hop; hdc sum 1.000 (1-hop), 0.989 (2),
   0.943 (3); hdc retrained 1.000, 0.998, 1.000; dense 1.000, 0.996, 1.000; F1 = type accuracy within about 0.01, since a wrong path gives
   an empty or wrong answer, so end-to-end F1 is 0.95 to 1.00). On the NTM-paraphrased versions of the same test questions (robustness):
     1-hop: TF-IDF 0.912 / F1 0.907; hdc 0.883 / 0.876; hdc retrained 0.883 / 0.876; dense 0.877 / 0.863
     2-hop: TF-IDF 0.751 / 0.782; hdc 0.647 / 0.690; hdc retrained 0.653 / 0.695; dense 0.762 / 0.785
     3-hop: TF-IDF 0.915 / 0.928; hdc 0.805 / 0.832; hdc retrained 0.853 / 0.869; dense 0.959 / 0.963
   Reading: on template text every classifier is near perfect, so templated MetaQA says little; on paraphrased questions the hypervector
   n-gram classifier is 3 to 10 points behind TF-IDF plus logistic regression and up to 11 behind the dense classifier, and retraining
   recovers only part of that (3-hop 0.805 to 0.853). Combined with the earlier results this completes a multi-hop pipeline with predicted
   relations: question text -> relation path (classifier) -> fuzzy entity link (trigram sketch) -> exact traversal; the weak link in the
   hypervector version is the text classifier, not the linking or traversal. Caveats: 3,000 training questions, one seed, topic entity
   given (not extracted), only the NTM paraphrases (no human paraphrases).

4. Centred sign codes in Rust and extended Python bindings (verified this session: Rust 40 tests pass with default features, 9 Python
   tests pass, clippy `-D warnings` clean on both crates; tests run in the lean target directory).
   - `ComplexIndex::new_centered(dim, center)` and `fit_center(records)`: sign codes are taken after subtracting a per-coordinate
     offset. A first version used the mean; a test showed the centred bit density was 0.563, not 0.5, because FPE cosines are
     skewed, so `fit_center` now returns the per-coordinate MEDIAN (balanced bits, test asserts density within 0.03 of 0.5 versus
     above 0.6 uncentred). On the 2,077,023 real account vectors the median variant gave overlap@10 of 0.49 / 0.77 / 0.82 / 0.86 at
     K = 10 / 50 / 200 / 1000, the same as the mean (0.49 / 0.77 / 0.83 / 0.87) and slightly above raw sign codes (0.46 / 0.74 / 0.81
     / 0.86); top-1 recall stays 1.00. So centring is a small, cheap gain (about 0.03 at small K), not a fix. A centred index cannot
     be persisted yet (the centre is not stored; `save_complex` refuses it rather than silently producing codes that would not match
     new queries).
   - Python bindings now also expose: `HvIndex.update / add_fact / remove / is_deleted / live_len / compact`; `ComplexIndex(dim,
     center=None)` with `add / add_many / search`; `fit_center`; `fpe_joint`; `QuantileScaler(values, n_quantiles, clip)` with
     `transform / transform_many`. Tests (3 new files-worth, 9 total) cover exact add/remove restoration, update, tombstones and
     compaction, scaler normality and monotonicity, complex-index recovery of noisy copies with and without centring, and input
     validation. This closes the "Python bindings for ComplexIndex, QuantileScaler and the incremental-update methods" item.

5. Entity-resolution rank fusion and cross-encoder re-rank, Abt-Buy (`experiments/phase1/er_fusion.py`; 3 codebook seeds for hypervector
   rows; cross-encoder = Xenova/ms-marco-MiniLM-L-6-v2, a general passage re-ranker not trained for product matching, applied to the
   hybrid's top 10). Recall@1 / MRR: dense 0.7808 / 0.8572; TF-IDF 0.6623 / 0.7610; hdc_idf 0.6799 / 0.7677; projected hybrid (beta 2)
   0.7925 / 0.8629; RRF(hdc_idf, dense) 0.7342 / 0.8189; RRF(tfidf, dense) 0.7317 / 0.8199; RRF(hdc_idf, tfidf, dense) 0.7228 / 0.8086;
   cross-encoder re-rank of the hybrid top-10 0.7428 / 0.8316. Reading: on Abt-Buy rank fusion is WORSE than dense alone (-4.7 to -5.8
   points) because it gives the weaker lexical retriever equal say, and the off-the-shelf cross-encoder hurts (-5 points versus the hybrid);
   the score-level random-projection hybrid is the only fusion that beats dense (+1.2 points, within noise). So the literature's
   'hybrid with RRF' default did not transfer to this dataset; DBLP-ACM (saturated at about 0.98) pending. A fine-tuned cross-encoder was not
   tried.
6. Deletion-curve explanation test (`experiments/phase1/explain_aopc.py`; Abt-Buy, 150 pairs where the dense model ranks the match first;
   delete the top-k query tokens, k = 1..5, measure the score drop; each curve scored under BOTH the hypervector cosine and the dense
   cosine; random order averaged over 5 permutations as the null). AOPC (mean drop over k) and multiple of the random baseline:
     scored by the hypervector model: hdc_exact 0.1724 (10.8x), idf_overlap 0.1632 (10.2x), dense_occlusion 0.1240 (7.8x), random 0.0160
     scored by the dense model:       dense_occlusion 0.1263 (5.6x), hdc_exact 0.0951 (4.2x), idf_overlap 0.0939 (4.2x), random 0.0225
   Reading: every attribution beats random by a wide margin, and each method does best under its own scorer. The hypervector exact
   decomposition is NOT better than a trivial lexical baseline (shared tokens ranked by IDF): 0.1724 vs 0.1632 under its own model and
   0.0951 vs 0.0939 under the dense model. So the earlier top-3-precision numbers (0.98 to 0.99 vs 0.88 to 0.93) overstated the benefit;
   what the decomposition buys is exactness by construction and near-zero cost (0.5 ms per pair against 600 to 1,160 ms for occlusion),
   not a more faithful ranking than a cheap baseline. Caveats: one dataset, 150 pairs, word-level deletion creates out-of-distribution
   text for the dense model, no normalisation against an oracle (greedy) deletion order, no human-judged explanations.
7. LanceDB native Hamming index as the first stage (`experiments/phase2/lance_hamming_index.py`; lancedb 0.41.0; 2,077,023 real account
   vectors, median-centred 512-bit codes packed to 64 bytes in a fixed-size uint8 vector column; IVF_FLAT, Hamming metric, 1,441
   partitions, build 146 s; K = 200 candidates re-ranked by exact cosine; 100 queries). Top-1 recall / overlap@10 / ms per query:
   exhaustive numpy scan 1.00 / 0.82 / 419.8; LanceDB nprobes=1 0.97 / 0.63 / 83.5; nprobes=5 1.00 / 0.82 / 89.7; nprobes=20 1.00 / 0.83 /
   120.5; nprobes=50 1.00 / 0.83 / 150.7. Reading: LanceDB's approximate index reproduces the exhaustive scan's candidate quality from 5
   probed partitions on, so the 'LanceDB RaBitQ or Hamming index as first stage' lead is viable with our existing binary column format.
   The latency comparison is NOT a fair measure of the benefit: the baseline is a numpy float matmul (our Rust brute-force Hamming pass is
   much faster, roughly 16 million comparisons per second per thread, i.e. around 100 to 200 ms for 2 million codes), the machine was shared
   with several other jobs, and LanceDB's latency includes its Python round trip. The honest reading is parity with a tuned brute-force
   pass at this scale and a better scaling story beyond it, not a 4.7x speedup. IVF_RQ (RaBitQ) was not tested because its docs recommend
   it for larger dimensions than our 512 bits.

Literature round 3b (search snippets only; most sources are vendor blogs or press releases):
- Explainable retrieval demand. Vendor and commentary sources (Squirro, Dataiku, CIO.com, CX Today, Progress, Sphere) say regulated teams
  are being asked for a record of what was RETRIEVED for an answer, not just what the model cited: logging of who asked, what was
  retrieved (including documents fetched and then discarded), model and configuration versions, tamper-evident storage, and
  retrieval-time access control. One finance guide ties this to the EU AI Act Article 12 logging duty and to GDPR Article 22 / ECOA
  adverse-action explanations, and reports high-risk obligations deferred from August 2026 to December 2027 pending formal adoption (I did
  not verify the timeline against an official source). Reading: the 'why was this record retrieved' need is plausible and is stated as an
  emerging expectation, but the evidence is marketing and commentary, not regulator guidance or measured buyer demand; and an audit
  trail (what was retrieved) is a different artefact from a per-fact attribution, which our layer provides.
- Hyperdimensional computing in industry: no HDC-specific company, product or production deployment found; results were about
  neuromorphic hardware in general (BrainChip AKD1500 availability claims conflict on dates; Innatera Series A; Intel and IBM no
  general-purpose commercial chip per one source; market-size figures from press releases are unreliable).
- LanceDB indexing facts: IVF_RQ is RaBitQ at 1 bit per dimension and needs dimension divisible by 8; its docs prefer IVF_PQ for
  dimension <= 256; Hamming search runs on packed fixed-size binary vectors through IVF_FLAT (dimension a multiple of 8); a July 2026
  post reports 5-bit IVF_RQ at 96.2% recall@10 without refinement (vendor figure). Our `binary` column already has the packed format.

8. Rust end-to-end numeric pipeline (`crates/lance-csr-hv/examples/fpe_pipeline.rs`; release build; clippy `-D warnings` clean).
   Synthetic data: 20,000 records of 6 log-normal features (scales exp(3+j), log-sd 1.2: heavy right tails); scalers fitted on the first
   10,000 records only; joint-kernel FPE (sigma 0.5, 512 complex dims); centred ComplexIndex (centre fitted on the same first half);
   200 queries per setting = a stored record with multiplicative log-normal noise on every feature. Recall@1 of the source record,
   exact scan and two-stage K=50 (identical in every row):
     z-score:  noise 0.02: 1.00;  0.05: 0.99;  0.10: 0.77
     quantile: noise 0.02: 1.00;  0.05: 1.00;  0.10: 0.99
   Reading: on skewed features the rank scaler keeps the kernel discriminative at noise levels where a z-score loses a quarter of the
   records (0.77 vs 0.99), and the two-stage search loses nothing to the exact scan here. Synthetic, independent features and one
   kernel width: it shows the integrated pipeline works and what the scaler does, not accuracy on real data (the real-data evidence is
   Elliptic and AMLworld above). This closes the "quantile scaler not wired into a Rust end-to-end example" item.

9. GNN baselines on Elliptic (`experiments/phase3/gnn_elliptic.py`; plain PyTorch CPU; same inputs and temporal protocol as the hypervector
   and boosting rows: 93 local features after the quantile-normal transform, train steps 1-29, validate 30-34 (epoch chosen by
   validation AP), test 35-49; transductive, undirected edges, 2 layers, hidden 128, dropout 0.3, Adam 0.01, positive-class weight
   8.19, 200 epochs, 3 seeds). Mean over seeds of test AP / illicit F1 at the validation threshold / F1 with the iso+EM+expected-F1
   rule / oracle F1:
     GCN (symmetric normalised):  0.704 / 0.619 / 0.669 / 0.708   (per seed AP 0.703, 0.699, 0.710)
     GraphSAGE (mean aggregator): 0.799 / 0.713 / 0.781 / 0.796   (per seed AP 0.800, 0.795, 0.803)
   Our rows on the same split: FPE own + neighbour embeddings with a logistic head AP 0.803 / F1 0.674 (0.742 with EM) / oracle 0.795;
   boosting on local + neighbour means AP 0.796 / F1 0.751 (0.788 with EM) / oracle 0.805.
   Reading: GraphSAGE and our hypervector encoder rank equally well (AP 0.799 vs 0.803, boosting 0.796); GCN is about 0.10 AP behind all of
   them, in line with the literature's finding that the original GCN trails random forests on this temporal split (published GCN 0.628
   F1, GraphSAGE about 0.63, RF 0.788: those used different features and protocols, and our GraphSAGE is much stronger than the
   published one, most likely because of the rank transform). After prior-shift correction the F1 order is boosting 0.788 > GraphSAGE
   0.781 > FPE 0.742 to 0.744 > GCN 0.669. So the hypervector encoder with a plain linear head is competitive with a trained GNN on
   ranking quality and about 0.04 F1 behind the better GNN, with no gradient training and far cheaper fitting (the GNN took about 230 s per
   seed alone; the FPE logistic head took seconds), but this is one dataset and one temporal split. GIN was not run on Elliptic. Note
   on process: the first GNN attempt ran concurrently with three other jobs and took 1,148 s per GCN seed (and a MUTAG fold took 1,167 s)
   because each PyTorch process used all 8 cores; alone, the same seed gave the identical result in 244 s, so concurrency affected time,
   not results.

10. GIN baseline on the cleaned TU graph sets (`experiments/phase3/gnn_tu.py`; plain PyTorch CPU; topology only with one-hot degree features
    capped at 10; 3 GIN layers, 32 hidden units, sum pooling of all layers, Adam 0.01, batch 64; a FIXED number of epochs per dataset
    (MUTAG 60, PTC_FM 60, PROTEINS 40, NCI1 30, DD 20; no early stopping on the test fold and no tuning); 10-fold stratified CV, ONE
    repeat). Mean accuracy (sd over folds), with the GraphHD (D=10,000, 3 repeats) and WL + linear SVM (3 repeats) numbers from earlier and the
    majority class:
      MUTAG cleaned (135 graphs)   GIN 0.874 (0.080)  GraphHD 0.842  WL-SVM 0.849  majority 0.689
      PTC_FM (242)                 GIN 0.599 (0.044)  GraphHD 0.602  WL-SVM 0.634  majority 0.649
      PROTEINS cleaned (975)       GIN 0.723 (0.048)  GraphHD 0.701  WL-SVM 0.730  majority 0.648
      NCI1 (3,785)                 GIN 0.671 (0.013)  GraphHD 0.638  WL-SVM 0.749  majority 0.529
      DD (1,178)                   GIN 0.727 (0.019)  GraphHD 0.752  WL-SVM 0.735  majority 0.587
    Reading: GraphHD (no gradient training, one pass) is within about 0.03 of an untuned GIN on four of five sets (ahead on DD by 0.025,
    behind on MUTAG by 0.032, PROTEINS by 0.022, NCI1 by 0.033, tied on PTC_FM where nothing beats the majority class), consistent with the
    papers' claim of comparable accuracy; the 1-WL kernel baseline beats both by 0.08 to 0.11 on NCI1 and is level with GIN elsewhere. The
    fold-to-fold spread (0.013 to 0.080) is larger than most of these gaps on the small sets, GIN got one repeat and no tuning, and the data
    are the cleaned mirror, not the standard splits, so none of this is comparable to published numbers. This completes the GNN-baseline
    gap on both a node task (Elliptic) and graph classification (TU sets); GNNs were not run on the AMLworld tasks.

11. Rank fusion on DBLP-ACM (same script; saturated set): recall@1 / MRR: dense 0.9825 / 0.9902; TF-IDF 0.9843 / 0.9918; hdc_idf 0.9831 / 0.9910;
    projected hybrid 0.9850 / 0.9922; RRF(hdc_idf, dense) 0.9850 / 0.9917; RRF(tfidf, dense) 0.9847 / 0.9916; RRF(all three) 0.9846 / 0.9917;
    cross-encoder re-rank of the hybrid top-10 0.9856 / 0.9921. Every method is within 0.0031 recall@1 of every other, so the set cannot
    separate the strategies; the Abt-Buy result above (fusion worse than dense, cross-encoder worse than the hybrid) stands as the only
    informative entity-resolution fusion evidence.

12. Centred ComplexIndex persistence (`store::save_complex` / `load_complex`, `ComplexIndex::from_parts_centered`, `center()`): the centre is
    written into the Arrow schema metadata of the Lance table (key hv_center_hex; each f32 as 8 hex digits of its bit pattern, so it is
    bit-exact) and read back on load; an uncentred index is stored without it. New test: a 400-record centred index round-trips with an
    identical centre, identical sign codes, identical records and identical search results, and an uncentred one reloads without a centre.
    With `--features lance`: 44 tests pass (lean target directory), clippy `-D warnings` clean for that configuration. This removes the
    earlier restriction that `save_complex` refused a centred index. Schema metadata survival through Lance was assumed from the API and
    is now confirmed by the passing test, but only for this Lance version (14.0.2).

13. Boosting tuned on validation AP for the AML account task (`experiments/phase2/aml_gbm_tune.py`; HI-Small, rank-transformed features, the same
    60/20/20 stratified split with the 20% validation block used for model selection; 8-point grid: learning rate 0.05 or 0.1 x max leaves
    31 or 127 x L2 0 or 10, 300 trees, class-weight balanced; 3 seeds, configuration chosen per seed by validation AP). Mean test AP (sd) /
    recall@top-1%:
      own features only:           0.215 (0.003) / 0.198   (untuned defaults earlier: 0.210 / 0.186)
      own + neighbour-mean features: 0.291 (0.008) / 0.257  (untuned defaults on the same features: 0.265 / 0.235)
    The grid always picked 127 leaves and L2 10 (learning rate 0.05 or 0.1). Against the FPE joint-RBF encoder with a logistic head (AP 0.246,
    recall@1% 0.238 on the same inputs) the encoder now reaches 85% of tuned boosting's AP (0.246 vs 0.291) and 93% of its recall@1%, not the
    '87% to 93%' I quoted when comparing with untuned boosting; tuning boosting helped it by about 10% on the neighbour features while I tuned
    the encoder only over sigma. CORRECTION to earlier statements in this file and in the crate README that put the encoder at 87 to 93% of
    boosting on AML accounts: against a tuned boosting baseline the figure is about 85% (HI-Small). HI-Medium with a reduced grid (2
    configurations, 1 seed) is running.
    HI-Medium result (2,077,023 accounts; reduced grid of 2 configurations, ONE seed; the script's summary line said 'mean over 3 seeds', which
    was wrong for this mode and is fixed in the script): tuned boosting own only AP 0.289 / recall@1% 0.210 (selected 0.05, 127 leaves,
    L2 10); own + neighbour means AP 0.391 / 0.279 (selected 0.1, 127, 10). The FPE encoder at D=256 reached 0.296 / 0.216, i.e. 76% of tuned
    boosting's AP and 77% of its recall@1% (it was 84% of the UNTUNED 0.352). So the gap to a tuned tree model grows with scale here (85% at
    HI-Small, 76% at HI-Medium), partly because the encoder ran at only D=256 complex per component on HI-Medium and was tuned only over
    sigma; a larger D or a nonlinear head might close some of it (D=1,024 gained about 0.01 AP on HI-Small). One seed, a 2-point grid, synthetic data.

## FINAL STATUS (end of the 2026-11-19 working session)

Executive summary. Against the upstream-style baseline (MAP bipolar vectors, random codes, cosine) the branch is clearly better on every task
tested, and it has new capabilities (exact attribution, two-stage search, incremental edits, persistence, bindings). It is NOT better than a
small dense model on matching, nor than tuned boosting on tabular detection; the closest results are rank quality on Elliptic (tie with tuned
boosting and with GraphSAGE) and few-shot graph classification at 1 to 2 examples per class. Details and caveats are in the entries above.

Measured gains over the upstream-style encoding: IDF weighting (Abt-Buy recall@1 0.596 to 0.684); joint-kernel FPE with a rank transform
(AML account AP 0.062 to 0.246, Elliptic AP 0.559 to 0.803); degree / directed VS-Graph structure encodings (pattern types 0.334 to 0.605 at one
example per class); two-stage binary + exact search (about 35x and 41x faster in synthetic tests; first-stage quality reproduced by LanceDB's
Hamming index); prior-shift threshold correction (Elliptic F1 0.674 to 0.742); typo-robust entity linking for multi-hop (2-hop answer F1 0.11 to
0.66 to 0.75 at a 20% character error rate).

Where it falls short, measured: dense model ahead on Abt-Buy and WDC by 3 to 10 points; tuned boosting ahead on AML accounts (the encoder reaches 85%
of its AP on HI-Small and 76% on HI-Medium at D=256); thresholded F1 on Elliptic 0.742 to 0.744 vs 0.781 (GraphSAGE) and 0.788 (boosting) after the
prior-shift fix; GCN baseline is below all of them (AP 0.704); a pure hypervector multi-hop memory degrades with depth (3-hop F1 0.59 even at
D=16,384) and exact traversal beats it; the hypervector attribution is no more faithful than a lexical IDF baseline in a deletion-curve test;
rank fusion and an off-the-shelf cross-encoder did not beat dense (Abt-Buy).

Items from the original plan that are CLOSED: Phase 0 reproductions; encoder sanity check on five TU sets (cleaned mirror); entity resolution
(Abt-Buy, DBLP-ACM, WDC); AMLworld pattern types and accounts (HI-Small and HI-Medium); Elliptic with fair tuning, calibration and GNN baselines;
GNN baselines on graph classification; incremental updates; Python bindings for every index type, the scaler, FPE and updates; persistence of both
index types including a centred complex index; scale tests; LanceDB Hamming index test; MetaQA multi-hop (oracle path, predicted path, typo-robust
linking); retrained class memories; rank fusion; deletion-curve explanation test; four literature rounds.

Items still OPEN or only partly closed (none is hidden elsewhere in this file):
1. PathHD-style non-commutative (GHRR) path scoring against candidate relation paths; our multi-hop pipeline uses a text classifier plus exact traversal.
2. Standard (non-cleaned) TUDataset splits (official host unreachable here); published-number comparisons remain impossible.
3. GNN baselines on the AMLworld tasks, and GIN on Elliptic; GNN seeds beyond 3 or hyperparameter tuning.
4. Real (non-synthetic) transaction data beyond Elliptic's Bitcoin graph; every AMLworld result is synthetic.
5. A tuned nonlinear head or larger D for the FPE encoder at HI-Medium scale; the encoder was tuned only over sigma and C.
6. Other threshold methods (beta calibration, a few-labelled-example threshold); EM worked on one dataset and the literature warns it can fail.
7. Integrating LanceDB's Hamming or RaBitQ index into the Rust crate (tested externally only); persisted incremental edits (edits are in memory).
8. Multi-seed repeats for several results (entity linking, the explanation test, MetaQA relation prediction), human-judged explanations, a greedy
   oracle deletion order, and normalised AOPC.
9. Licence verification for Elliptic, WDC, the cleaned TU mirror and the Kaggle AMLworld page (results from them stay internal), and attribution if
   anything built on Leipzig (CC BY 4.0), IBM AMLworld (CDLA-Sharing-1.0) or MetaQA (CC BY 3.0) is ever published.
10. Evidence of buyer demand: the explainability need is described by vendors, not measured, and no HDC commercial deployment was found.

## Open-item work, 2026-11-20

Item 7 (persisted edits) CLOSED for the dense index: `save` now writes a `deleted` column (tombstones persist, ids stay stable; old datasets without
the column load as all-live) and `append_new(index, uri, already_saved)` appends only new rows. Limits: `append_new` does not write tombstones or
in-place updates of rows already saved (use `save`), and the complex index has no equivalent yet; LanceDB's Hamming/RaBitQ index is still not
integrated. 45 tests pass (lance feature), clippy clean.

Item 6 (threshold rules) partly closed, Elliptic, `experiments/phase3/elliptic_thresh2.py`, one run, test F1 (oracle on test: FPE 0.795, boosting 0.805):
  FPE:      isotonic+EM 0.742-0.744 | Platt+EM 0.764 | beta+EM 0.764 | 50 / 200 / 1000 labelled test examples: 0.759 / 0.777 / 0.791
  boosting: isotonic+EM 0.788       | Platt+EM 0.789 | beta+EM 0.789 | 50 / 200 / 1000 labelled test examples: 0.768 / 0.785 / 0.800
So a smoother calibrator (Platt or beta) is better than isotonic for the encoder: the gap to boosting after thresholding narrows from about 0.045 to
0.025 F1. The few-label rule is a different information setting (needs labels in the deployment window); about 200 labels is enough to be within
0.02 of the oracle. Still one dataset and one split; EM can fail under other shifts.

Item 5 (nonlinear head / larger D), HI-Small, `experiments/phase2/aml_fpe_head.py`, joint-RBF FPE sigma 0.35, 2 seeds (0, 1), MLP epoch chosen on the
validation split (one hidden layer of 256, not otherwise tuned):
  D=256:  logistic head AP 0.236 / recall@1% 0.237 | MLP head AP 0.275 / 0.256
  D=1024: logistic head AP 0.254 / 0.245           | MLP head AP 0.280 / 0.259
Tuned boosting (own + neighbour means) is AP 0.291 on HI-Small, so the encoder with an MLP head reaches 94% (D=256) to 96% (D=1024) of it, up from
85% with the logistic head. Most of the gain comes from the head, not from D. Caveats: 2 seeds, the MLP had no hyperparameter search (the boosting
grid had 8 configurations), synthetic data, and HI-Medium has not been rerun with the MLP head.

Item 5 at HI-Medium (2,077,023 accounts), D=256, ONE seed (0), same MLP head: logistic AP 0.297 / recall@1% 0.216 | MLP AP 0.395 / 0.280. Tuned boosting
(reduced grid, one seed) was 0.391 / 0.279. So with a nonlinear head the encoder matches tuned boosting on HI-Medium within noise (a 0.004 AP difference
on a single seed is not a ranking), reversing the earlier 76% figure, which was a logistic-head limit. Caveats: one seed, untuned MLP versus a 2-point
boosting grid, synthetic data. A fair statement is "tied", not "better".

Item 3 (GNN baselines on AMLworld accounts), HI-Small, `experiments/phase2/aml_gnn.py`, same features and splits, 2 seeds, plain-PyTorch full-batch GraphSAGE
(2 layers, hidden 128, dropout 0.3, 150 epochs, epoch picked on validation AP, NOT otherwise tuned):
  GraphSAGE undirected mean aggregation: AP 0.077 / recall@1% 0.101
  GraphSAGE with separate out / in aggregation: AP 0.116 / recall@1% 0.151
For comparison, same task: tuned boosting 0.291, encoder + MLP head 0.28, encoder + logistic head 0.25. The GNNs are far behind everything else here;
direction-aware aggregation helps a lot (0.077 to 0.116), which matches the encoder keeping out/in separate. Caveat: one untuned configuration per GNN
and 2 seeds; a tuned or deeper/wider GNN, or one using edge features (amounts, timestamps), could do much better, so this shows only that a plain node-feature
GNN is not a strong baseline on this task, not that GNNs cannot do it. HI-Medium was not run (about 25 minutes per HI-Small model already).

Item 1 (PathHD-style compositional path scoring), MetaQA, `experiments/phase3/metaqa_pathhd.py`, vanilla template questions, topic given, 3 random draws holding
out 30% of question types (6 of 21 at 2-hop, 4 of 15 at 3-hop), 4,000 training and 2,000 test questions, candidates = all question types of that hop count.
Path accuracy (mean over draws):
                      2-hop seen  2-hop held-out | 3-hop seen  3-hop held-out
  pathhd (per-position hypervector memories, summed cosine)   0.953   0.389 | 0.907   0.567
  tfidf_pos (same factorisation, TF-IDF + logistic regression per position)   1.000   0.638 | 1.000   0.849
  whole_hdc (whole-path class memory)                          0.984   0.000 | 0.969   0.000
Reading: factorising the path by position does let a hypervector memory name paths it never saw whole (0 to 0.39 / 0.57), but a TF-IDF classifier with the
identical factorisation is clearly better (0.64 / 0.85) and perfect on seen types, and the whole-path hypervector classifier is better than the
factorised one on seen types. So the compositional benefit comes from the factorisation, not from hypervectors; this is NOT evidence for hypervectors here.
Caveats: template (vanilla) questions only, no paraphrase, no LLM-generated candidate paths as in the PathHD paper (candidates are the schema's types),
the position of a step is not marked in the text so a bag-of-n-grams memory is a weak position detector, 3 draws, one encoder setting (D=4096).

## Open-item work, continued (2026-11-20)

Item 9 CLOSED by decision: the user confirmed internal use only is sufficient; nothing built on Elliptic, WDC, the cleaned TU mirror or the Kaggle AMLworld
page will be published. The attribution duty for Leipzig (CC BY 4.0), AMLworld (CDLA-Sharing-1.0), MetaQA (CC BY 3.0) and OGB (ODC-BY) applies only if
anything is ever published.

Item 2 (official TUDataset files, supplied by the user as zips from the TU Dortmund collection, unzipped under experiments/phase1/data/tu_official,
git-ignored; structure only, no node labels; 10-fold stratified CV x 3 repeats; `TU_OFFICIAL=1 graphhd_tu.py`, all classes kept):
  dataset      graphs  majority | GraphHD D=4096 | GraphHD D=10000 | 1-WL + linear SVM
  MUTAG         188     0.665   |  0.862          |  0.872          |  0.865
  PROTEINS     1113     0.596   |  0.727          |  0.727          |  0.727
  NCI1         4110     0.500   |  0.630          |  0.632          |  0.758
  IMDB-BINARY  1000     0.500   |  0.663          |  0.668          |  0.720
  ENZYMES (6 classes) 600  0.167 |  0.241          |  0.241          |  0.391
So on the standard sets GraphHD ties 1-WL on MUTAG and PROTEINS and trails it by 5 to 15 points on NCI1, IMDB-BINARY and ENZYMES, a larger gap than on the
cleaned mirror. GNN baselines were not rerun on these files. These replace the "cleaned mirror, not comparable" caveat for the GraphHD vs 1-WL comparison only.

Item 4 (real bank-style AML data): Kaggle CLI search (queries: anti money laundering, money laundering transactions, bank transaction fraud labeled,
suspicious activity report). Every bank-style labelled AML set that came up is synthetic (IBM AMLworld, SAML-D, IBM AMLSim example, IBM credit-card
transactions, several 2025-26 uploads that describe themselves as synthetic). The real labelled ones are blockchain: Elliptic (already used) and Elliptic2
(about 25 GB, real Bitcoin subgraphs with labels; not downloaded). One dataset, haroldg/time-series-of-transactions-money-laundering (0.9 GB), has no
licence or description in its metadata, so its provenance is unverified and I did not download it. Item 4 therefore stays open: no real bank AML data found.

Complex index edits and persistence: `ComplexIndex` now has `update`, `remove` (tombstone, skipped by search), `live_len`, `compact` (keeps the centre),
persisted tombstones and `append_new_complex`, same semantics and limits as the dense index. 46 tests with the lance feature, 40 default, clippy clean.

Ensemble of the encoder and boosting (AML accounts, HI-Small, `experiments/phase2/aml_ensemble.py`, D=512, 3 seeds, test AP / recall@1%; boosting config chosen
on validation from 4 configurations; the stack is a 2-feature logistic regression fitted on the validation split only):
  encoder (MLP head)  0.274 (sd 0.006) / 0.252
  boosting            0.291 (sd 0.008) / 0.257
  rank average        0.295 (sd 0.010) / 0.260
  stack               0.315 (sd 0.008) / 0.277
The stack beats boosting alone on every seed (by +0.025, +0.024, +0.025 AP), so the encoder carries information the trees do not; the unfitted rank average
gains little (0.004), so most of the gain needs the validation-fitted weighting. Caveats: synthetic data, HI-Small only so far (HI-Medium and Elliptic
queued), the stack uses validation labels (20% of accounts) that boosting alone did not use for fitting, so a fair control is boosting retrained on
train + validation (not run yet), and the gain is 2 to 3 seed standard deviations, not a large effect.

Ensemble at HI-Medium (2,077,023 accounts, D=256, ONE seed, same protocol): encoder 0.395 / 0.280 | boosting 0.391 / 0.279 | rank average 0.408 / 0.288 |
stack 0.420 / 0.298. The stack is +0.029 AP over boosting, in line with HI-Small (+0.024), but this is a single seed and the train + validation control for
boosting has not been run at this scale. The HI-Small rerun with that control (3 seeds) is in progress.

Item 8 (repeats), seeds 1 to 4 added to seed 0 (env `SEED`; seed changes the sampled questions, the typo draws and the hypervector codebooks):

Entity linking before exact traversal (`metaqa_link.py`, 300 questions per hop, 20% character error rate), answer F1, seeds 1 to 4 (seed 0 was 0.66 to 0.75
for hdc and 0.11 for exact):
  exact lookup:      0.08 to 0.13 at every hop and seed
  tfidf:             0.53 to 0.66
  hdc:               0.65 to 0.75
  tfidf + type:      0.62 to 0.74
  hdc + type:        0.71 to 0.80
hdc + type beats tfidf + type at every hop in every seed (by 0.05 to 0.10 F1 at 1-hop, 0.06 to 0.11 at 2-hop, 0.07 to 0.10 at 3-hop) and plain hdc beats plain
tfidf in every cell. So the earlier single-seed linking result holds up; it is a robust, moderate advantage over a character-trigram TF-IDF linker, not over
a trained neural linker.

Explanation deletion test (`explain_aopc.py`, seeds 1 to 4, mean AOPC over pairs; higher = the removed tokens hurt the score more): scored by the hypervector
model, hdc_exact 0.165 to 0.184, idf_overlap 0.156 to 0.177, dense occlusion 0.117 to 0.131, random 0.014 to 0.019. Scored by the dense model, dense occlusion
0.125 to 0.130 is best and hdc_exact 0.093 to 0.099 equals idf_overlap 0.093 to 0.097. So the earlier conclusion stands across seeds: the exact attribution is
only marginally better than a lexical IDF baseline under its own model (about 5 to 8% higher AOPC) and ties it under the dense model.

Relation-path prediction (`metaqa_relpred.py`): seeds 2 and 4 completed first. Seeds 1 and 3 crashed on two question types (`imdbrating`, `imdbvotes`; 292 and
110 questions in the whole set) that were missing from the entity-to-relation map; they never appeared in the seed-0 sample. The map was fixed in
metaqa_eval.py and those seeds were rerun.

Relation-path prediction, seeds 1 to 4 (after the map fix), mean answer F1 on paraphrased (ntm) test questions: 1-hop tfidf 0.895, hdc_retrain 0.874, hdc_proto 0.868,
dense 0.856; 2-hop dense 0.797, tfidf 0.789, hdc_retrain 0.727, hdc_proto 0.724; 3-hop dense 0.954, tfidf 0.917, hdc_retrain 0.850, hdc_proto 0.835. On the
template (vanilla) questions all are 0.96 to 1.00. So the earlier conclusion holds across seeds: the hypervector classifier trails TF-IDF by 2 to 8 points
on paraphrased questions (hdc_retrain is 2 to 7 points behind), and trails the dense classifier by 6 to 10 points at 2 to 3 hops.

Ensemble control, HI-Small, 3 seeds: boosting retrained on train + validation (the control for the stack's extra labels) 0.299 (sd 0.005) / recall@1% 0.262;
stack 0.315 (sd 0.008) / 0.277; encoder 0.274; boosting on train only 0.291; rank average 0.295. The stack beats the train + validation boosting on every seed
(by 0.016, 0.012, 0.021 AP, about 2 seed standard deviations), so about 60% of the original +0.024 survives the control. A real but modest complementary
effect on synthetic data; the HI-Medium ensemble has no control run yet. Item 8 (repeats for linking, explanation test, relation prediction) is CLOSED.

Ensemble on Elliptic (`experiments/phase3/elliptic_ensemble.py`, temporal split, 3 seeds for the FPE frequencies and boosting, mean test AP | F1 at the Platt + EM
threshold | oracle F1):
  fpe 0.805 | 0.762 | 0.796      gbm (train) 0.796 | 0.789 | 0.805      gbm retrained on train + validation 0.802 | 0.810 | 0.817
  rank average 0.807 | 0.498 | 0.817      stack (validation-fitted) 0.802 | 0.804 | 0.815
The complementarity seen on AMLworld does NOT replicate here: ranking quality of the combinations (0.802 to 0.807) is within 0.005 of the best single model, and
the stack's thresholded F1 (0.804) is below boosting retrained on train + validation (0.810). The rank average's F1 of 0.498 is an artefact of the threshold
procedure, not a result: rank-normalised scores are not comparable between the validation and test windows, so the Platt + EM step is meaningless for
that system; its AP and oracle F1 are valid. Also note retraining boosting on train + validation alone lifts it from 0.796 to 0.802 AP and from 0.789 to 0.810 F1,
the largest effect here, because the later validation steps are closer in time to the test window. So: on real labelled data (Elliptic) the encoder and boosting are
not complementary in a way that beats the better single model; the AML gain (+0.016 over the control, synthetic data) is the only evidence for it, and it is modest.

### GIN on Elliptic (open item 3, remainder)
Sum-aggregation GIN (eps 0, unnormalised adjacency), same temporal protocol as the GCN/GraphSAGE runs, 3 seeds (`GNN_KINDS=gin python gnn_elliptic.py`).
Test AP 0.544 (0.529 / 0.564 / 0.540), F1 at validation threshold 0.528, F1 iso+EM+expected-F1 0.556, oracle F1 0.561. Validation AP is 0.93, so the drop
is the temporal shift, which sum aggregation amplifies. For comparison: GCN AP 0.704, GraphSAGE 0.799, FPE encoder 0.805, boosting 0.796-0.802.
GIN is the weakest graph model here. Plain GNN baselines do not beat the hypervector encoder on Elliptic.

### HI-Medium ensemble control (2026-11-28)
`AML_TRANS=data/medium/HI-Medium_Trans.csv SEEDS=0 python aml_ensemble.py 256` (2,077,023 accounts, D=256, ONE seed, 3083 s). Test AP (recall@1%):
encoder 0.395 (0.280) | boosting, train only 0.391 (0.279) | boosting retrained on train + validation (control) 0.398 (0.281) |
rank average 0.408 (0.288) | stack 0.420 (0.298).
Reading: the control moves boosting by only +0.007, so the stack's +0.022 over the control (+0.029 over boosting) is mostly not the extra labels. Same
direction and similar size as HI-Small (+0.016 over the control). Still synthetic data and one seed here, so treat the gain as small and unconfirmed;
Elliptic (real) shows no gain.

### Explanation test: greedy oracle and normalised AOPC (2026-11-28; Abt-Buy, seed 0, 150 pairs)
`explain_aopc.py` now also computes, for each scorer, a greedy-oracle deletion order (at each step delete the token that lowers that scorer most; an
upper bound for k <= 5) and the normalised AOPC (method - random) / (oracle - random). Un-normalised numbers are unchanged from the earlier seed-0 run.
Scored by the hypervector model: hdc_exact 0.98, idf_overlap 0.92, dense_occl 0.68 (oracle AOPC 0.176).
Scored by the dense model: dense_occl 0.94, hdc_exact 0.66, idf_overlap 0.65 (oracle AOPC 0.133).
Reading: exact hypervector attribution is essentially the optimal deletion order under its own model (0.98), but only 0.66 of the way to the oracle under the
dense model, level with the plain IDF-overlap baseline (0.65). Same conclusion as before, now with an upper bound: no faithfulness advantage over the lexical baseline.
Human-judged explanations remain undone (needs people).

### LanceDB Hamming index integrated into the Rust crate (open item 7, remainder; 2026-11-28)
`lance-csr-hv` (feature `lance`, lance 14.0.2): `save_complex` now also writes a `code` column (FixedSizeList<UInt8>, the same sign code as `binary`);
`store::build_hamming_index(uri, partitions)` builds a Lance IVF_FLAT index with the Hamming metric on it; `store::hamming_candidates(uri, code, n, nprobes)`
returns the nearest ids; `ComplexIndex::query_code_bytes` and `ComplexIndex::rerank(query, ids, k)` finish with the exact complex-cosine re-rank
(tombstoned ids skipped). Old datasets have no `code` column: `build_hamming_index` returns an error asking for a re-save; `load_complex` is unaffected.
Test `lance_hamming_index_first_stage_matches_in_memory_search` (2,000 synthetic records, D=256, 8 partitions, all probed, 100 candidates): the exact
query record is always first, and top-10 agreement with the in-memory two-stage search is above 90%. 47 tests with `--features lance`, 40 default; clippy -D warnings clean.
NOT done: no timing or scale test through this Rust path (the earlier Python test on 2,077,023 real vectors showed parity with a tuned brute-force scan at that
scale, not a speed-up); Lance's IVF_RQ (RaBitQ) is not wired in; the dense `HvIndex` has no Lance-index path yet; edits made after the index is built are not
reflected in it until it is rebuilt (tombstones are handled by rerank, new rows are not indexed).

### Research round 4 and the additive-attribution test against TreeSHAP (2026-11-28; AML HI-Small, seed 0, ONE seed, synthetic data)
Search snippets only (no full papers read). Findings: no source shows hyperdimensional computing beating gradient boosting on tabular data (a direct search found none; a
2026 comparison, "Beyond Accuracy", reports boosting gives the best balance of performance, calibration and interpretability); the HDC survey (arXiv 2308.00685) says RBF
or end-to-end learned encoders boost accuracy on continuous data, and THDC (arXiv 2602.00116) trains the item memory by backpropagation; a 2026 AML paper uses deletion curves to
show TreeSHAP is faithful on tabular AML models; KONTOGRAPH (arXiv 2608.22389) argues SHAP's many model evaluations per instance are costly under a 200 ms budget.
Structural point found while planning the test: the joint-kernel (product) FPE encoder cannot be split into exact per-feature terms, and the MLP head is non-additive, so
"exact attribution" does not hold on the encoder that matches boosting. The additive variant (per-feature random Fourier encoding, logistic head, 30 inputs; score is an exact sum
of per-feature terms) was tested in `experiments/phase2/aml_additive.py` against LightGBM (300 trees, 127 leaves, not tuned) + TreeSHAP (pred_contrib).
- Accuracy (test AP): additive Fourier model 0.192 (s=2.0, C=0.1) vs LightGBM 0.257 (tuned HistGB reference 0.291; product encoder + MLP head 0.275-0.280). The additive model gives up about 25% of AP.
- Deletion test (300 true-positive test accounts, delete the top 5 of 30 features to the training median; normalised AOPC = (method - random) / (greedy oracle - random)):
  scored by the additive model: additive exact 1.00 (by construction, it is the model's own decomposition, measured from the deletion reference), TreeSHAP 0.56;
  scored by the LightGBM model: additive exact 0.59, TreeSHAP 0.63.
- Cost per explained account: additive exact 5.7 us vs TreeSHAP 2,850 us (about 500x; LightGBM batch pred_contrib, one process).
Caveats: a first version measured the additive attribution from zero instead of from the deletion reference and understated it (0.40 / 0.19; kept as aml_additive_v1_zero_reference.out, untracked);
one seed; synthetic data; LightGBM untuned; median-replacement deletion is out of distribution; exactness holds only for the additive model, which is the less accurate one.
Reading: an explanation that is exact and about 500x cheaper exists, but only for a model about 25% worse in AP, and its explanations transfer to boosting about as well as TreeSHAP's
(0.59 vs 0.63). On this evidence explainability is a cost trade, not a faithfulness or accuracy win. TreeSHAP at 2.9 ms per account is not a blocker outside very tight latency budgets.

### Elliptic++ actors: real Bitcoin wallet addresses (item 4, partly; 2026-11-28; internal use only, not redistributed)
Data: Elliptic++ (git-disl/EllipticPP, Google Drive; licence not verified, so results stay internal; stored in the git-ignored `experiments/phase3/data/elliptic_pp`).
Script `experiments/phase3/elliptic_pp_actors.py 512`, 3 seeds. Nodes are (address, time step) rows with their own 55 features; classes 1 (illicit) and 2 (licit) only: 367,472 rows, 7.8% illicit.
Temporal split: train steps 1-29, validation 30-34, test 35-49 (121,805 rows, 114,345 of them new addresses). No neighbour features (the address graph has no time column).
Test AP, all rows / new addresses only / oracle F1: boosting 0.466 (sd 0.007) / 0.450 / 0.452 | encoder + MLP head (D=512) 0.436 (sd 0.034) / 0.439 / 0.406 |
encoder + logistic head 0.329 (sd 0.036) / 0.332 / 0.374.
Per-seed AP (all rows), boosting vs encoder + MLP: seed 0 0.456 vs 0.417, seed 1 0.467 vs 0.484 (encoder ahead), seed 2 0.474 vs 0.408.
Reading: on real data the encoder with an MLP head reaches 94% of boosting's AP (98% on new addresses) and is about one encoder sd (0.034) behind on average; it won one of three seeds,
so this is close to a tie with boosting steadier (sd 0.007). Three seeds, one split. Neighbour features were not tested. This is Bitcoin, not bank data, so item 4 (real bank-style data) stays open.

### Learned Fourier frequencies on Elliptic++ actors (2026-11-28; `experiments/phase3/elliptic_pp_learned.py 512`, 3 seeds; internal use only)
Same data, split and training subsample as `elliptic_pp_actors.py`; all networks trained identically (Adam, weighted BCE, up to 30 epochs, epoch picked on validation AP, MLP head 256 hidden).
Test AP, all rows / new addresses: boosting 0.466 (sd 0.007) / 0.450 | frozen random Fourier layer + MLP 0.436 (0.022) / 0.439 | learned frequencies + phase offsets + MLP 0.396 (0.096) / 0.397 |
plain MLP on the rank-normal features, no Fourier layer 0.494 (0.027) / 0.496.
Per seed (all rows): boosting 0.456 / 0.467 / 0.474; frozen 0.408 / 0.462 / 0.439; learned 0.458 / 0.470 / 0.261; plain MLP 0.487 / 0.465 / 0.530.
Reading: learning the frequencies is unstable (seed 2 collapsed to 0.261 while seeds 0 and 1 reached 0.458 and 0.470), so it does not reliably beat the frozen layer. The Fourier layer is not what
helps: a plain MLP beats boosting on two of three seeds (and ties on the third) and beats both Fourier variants on every seed except one tie. On this real dataset the best model is an ordinary neural network, so
the 'matches boosting' result for the encoder came from the MLP head, not from the hypervector encoding. An earlier two-seed reading in this session (learned beats frozen) was wrong; seed 2 reversed it.
Caveats: three seeds, one temporal split, own features only, no hyperparameter search for any of the networks (learning rate, width, sigma), and the collapse may be an optimisation problem
(learning rate for W) rather than a property of learned frequencies.

### Additive model with pairwise terms and an EBM baseline (2026-11-28; `experiments/phase2/aml_additive_pairs.py`; AML HI-Small, seed 0, ONE seed, synthetic)
Models on the 30 inputs: additive random-Fourier (add), add + 20 pairwise Fourier terms (add_pairs; the pairs are the interactions the EBM selected), Explainable Boosting Machine (interpret, 20 interactions),
LightGBM (300 trees, 127 leaves) + TreeSHAP. Test AP: add 0.192 | add_pairs 0.208 | EBM 0.238 | LightGBM 0.257 (tuned scikit-learn boosting 0.291).
Deletion test (300 true-positive test accounts, top-5 of 30 features deleted to the training median; normalised AOPC; a pair term's contribution is split equally between its two features):
  scored by add:       add_exact 1.00, add_pairs_exact 0.80, ebm_exact 0.85, treeshap 0.56
  scored by add_pairs: add_exact 0.85, add_pairs_exact 0.77, ebm_exact 0.79, treeshap 0.58
  scored by ebm:       add_exact 0.83, add_pairs_exact 0.67, ebm_exact 0.93, treeshap 0.68
  scored by gbm:       add_exact 0.59, add_pairs_exact 0.45, ebm_exact 0.59, treeshap 0.63
Reading: pairwise terms add 0.016 AP to the additive model but it stays behind the EBM (0.238) and boosting; the EBM's exact attributions are the strongest of the exact methods and match or beat TreeSHAP
under every additive scorer, and tie it-ish under the boosting scorer (0.59 vs 0.63). The pair-term attributions (equal split) are weaker than the plain additive ones, so adding pairs cost explanation
quality. The EBM, not TreeSHAP, is the baseline an explainable hypervector model has to beat, and on this evidence it does not: it is both more accurate and at least as faithful.
Correction: a first run of this script read the Fourier features in the wrong layout and produced meaningless deletion numbers for the two Fourier models (negative scores); fixed, rerun, and the old output kept
untracked as aml_additive_pairs_v1_bad_layout.out. Caveats: one seed, synthetic data, median-replacement deletion is out of distribution, EBM and LightGBM are not tuned.

## Six-hour autonomous session, 2026-11-28 (ideas generated after the explainability results; all internal-use data, nothing redistributed)

### Idea 1: sum-only ("sufficient statistic") learning on Elliptic++ actors (`experiments/phase3/suffstat_pp.py`, `suffstat_controls.py`, `suffstat_exact_dp.py`)
Model: class-balanced weighted ridge on random Fourier features phi(x) = [cos, sin](sigma W x) / sqrt(D) (+ constant), target +-1. Everything it needs is A = sum w phi phi^T and b = sum w phi y.
Accuracy (test AP, train steps 1-29, validation 30-34, test 35-49, all rows, lambda picked on validation AP): the bandwidth matters a lot: D=1024, sigma 0.35 -> 0.311, 0.2 -> 0.346, 0.1 -> 0.390,
0.05 -> 0.450 (sd 0.007), 0.02 -> 0.459 (sd 0.008, 3 seeds, lambda_rel 1e-5), 0.01 -> 0.393. The earlier logistic head used sigma 0.35 and reached 0.329, so the bandwidth, not the head, was the problem there.
Controls with the same ridge: linear [Z, 1] 0.226; quadratic [Z, Z^2, all Z_i Z_j, 1] (1,596 dims) 0.441. Reference: boosting 0.466 (sd 0.007), plain MLP 0.494, frozen-Fourier MLP 0.436.
Reading: the model is a smooth low-order kernel regression, not a mysterious hypervector effect (a quadratic feature map is within 0.02); it is within about 0.01 of boosting (inside the Fourier model's own seed spread) and 0.035 below the plain MLP.
Properties (float64 check, seed 0, D=1024, sigma 0.02):
- Federation EXACT: five banks (address-hash split of the training rows), sum of their A and b vs pooled: max |dA| 1.7e-13, max test-score difference 1.2e-11 to 3.7e-9, identical AP (0.3293 / 0.4571 at lambda_rel 1e-3 / 1e-5).
  The first run (float32 statistics, lambda_rel 1e-5) looked inexact (weights differed by 34, AP 0.453 vs 0.463): that was float32 accumulation in an ill-conditioned solve, not a property of the method (my first error; fixed by float64).
  BENEFIT of federation NOT shown: with a random 1/5 split of addresses each bank-only model scored 0.318-0.362 vs 0.329 federated at lambda_rel 1e-3, because an IID split contains no cross-institution structure. A non-IID or cross-bank-feature test is needed and was not run (the Elliptic++ table has no bank field).
- Unlearning EXACT: removing a random 5% of training rows by subtracting their statistics equals retraining on the rest (max score diff 2e-11 to 3.5e-9, identical AP). Update 2.4 s (re-reading the removed rows, then solving)
  vs 18.7 s to rebuild all statistics; boosting must retrain completely.
- Drift (test-then-train, labels for step t-2 arrive after scoring step t; fit on train + validation first; single seed): ridge static 0.576, with updates gamma 1.0 0.579, gamma 0.9 0.578, gamma 0.7 0.572 (forgetting does NOT help);
  boosting static 0.555, boosting retrained every 3 steps 0.579. So the streaming update equals periodic retraining in accuracy at millisecond cost per step (the add-and-solve is a few seconds at D=1024), and static ridge beats static boosting by 0.021 in this one-seed run.
- Differential privacy FAILS in this form: Gaussian noise on one release of (A, b), record-level add/remove sensitivity sqrt(2) w_max, lambda re-selected on validation: test AP 0.14-0.21 at every eps from 1 to 100
  (noise-free 0.456 at D=1024, 0.386 at D=256). With ~2,000 coefficients and 215k rows the noise swamps the small-eigenvalue directions the model relies on. Lower dimension, unweighted statistics or output perturbation were not tried.
Caveats: one split, one dataset (Bitcoin), federation benefit and DP untested beyond the above, drift run single-seed, the boosting reference is untuned, and the plain MLP is still the most accurate model.
Verdict on idea 1: real, exact, cheap properties (federation, unlearning, streaming) with accuracy within about 0.01 of boosting; but they belong to any fixed-feature ridge (a quadratic feature map has them too), privacy fails, and the federation benefit is unproven.

### Idea 2: few-shot typology hunt with an analyst in the loop (`experiments/phase2/aml_typology_hunt.py`; AMLworld HI-Small patterns, 370 patterns of 8 types, 8 types x 30 seed draws)
Rocchio updates (relevant mean minus 0.5 x non-relevant mean) on directed VS-Graph hypervectors, on a 1-WL histogram and on 16 handcrafted stats; plus a refit logistic regression on the WL histogram. Analyst labels the 10 top-ranked unlabelled patterns per round.
Initial ranking (round 0) average precision over the pool, k = 1 / 2 / 5 seeds: hypervector 0.624 / 0.628 / 0.635, WL 0.533 / 0.528 / 0.521, stats 0.453 / 0.506 / 0.584 (random 0.125).
Discovery: fraction of the type's remaining instances found after reviewing 10 / 20 / 30 patterns, k=1: hypervector 0.163 / 0.327 / 0.472, WL 0.137 / 0.286 / 0.425, stats 0.143 / 0.275 / 0.387, refit LR 0.137 / 0.216 / 0.370;
k=2: hypervector 0.482 at 30 vs WL 0.483; k=5: 0.525 vs 0.523 (stats 0.463). The refit logistic regression is worse than the simple Rocchio update at every point.
Reading: the hypervector encoding gives a clear initial-ranking edge over WL at every k (about +0.09 AP) but after a few review rounds the advantage is only about +0.05 discovery at k=1 and nothing at k >= 2.
Caveats: patterns are synthetic and small, no seed sd computed, WL and stats use the simplest similarity, and my first metric (AP over the still-unlabelled pool) fell for every method because the analyst removes the easy instances, so it was replaced by the discovery table.

### Idea 4: equal-bytes nearest-neighbour benchmark, sign codes vs product quantisation vs HNSW (`experiments/phase2/ann_bytes_bench.py`; real AMLworld account vectors; 200 random queries; ONE run each)
Vectors: joint-RBF Fourier features of the account features (D=256 complex = 512 real dims, sigma 0.5), as in the earlier scale test; ground truth = exact top-10 by cosine (FAISS flat). The vectors contain many near-duplicates, so the
exact top-10 is partly arbitrary among ties and overlap@10 is capped below 1 for every method (HNSW tops out at 0.85-0.88). Index bytes are what the first-stage index holds in RAM; all systems re-rank candidates with the exact float vectors.
HI-Medium, 2,077,023 vectors, single-thread query latency:
  sign codes (mean-centred, 512 bits = 64 B) + exact re-rank: brute-force Hamming scan K=50/200/1000: overlap 0.763 / 0.881 / 0.897, 13.8 / 12.0 / 14.2 ms (linear in N, 4.5-6 ms at 515k vectors);
  sign codes in FAISS binary IVF (1024 lists), top-200 re-ranked: nprobe 4 / 16 / 64: 0.868 / 0.880 / 0.880 at 0.2 / 0.4 / 1.0 ms (about 68 B per vector);
  sign codes in FAISS binary HNSW (M=32), top-200 re-ranked: ef 64 / 256 / 1024: 0.813 / 0.823 / 0.823 at 0.7 / 1.2 / 2.4 ms (about 320 B);
  IVF-PQ with 64 bytes per vector (64 sub-quantisers x 8 bits, 2048 lists) + re-rank: 0.42-0.69 at 1-8 ms (best 0.685 at K=1000);
  float HNSW (hnswlib, M=16, no quantisation): ef 50 / 200 / 800: 0.851 / 0.851 / 0.855 at 0.4 / 0.8 / 1.7 ms (about 2,176 B per vector).
HI-Small (515,088 vectors): sign + re-rank 0.796 / 0.917 / 0.922 (K = 50 / 200 / 1000, 4.5-6 ms), PQ 0.48-0.80, float HNSW 0.883.
Reading: at equal bytes the sign codes beat product quantisation by a wide margin on these vectors (about 0.88 vs 0.57-0.69), and binary IVF + exact re-rank matches or beats float HNSW in overlap at about 32x smaller index
and similar latency (0.4 ms). This is the first measured, cost-based advantage in this project that holds against a strong standard baseline, though only for this vector family.
Caveats: (1) re-ranking needs the full float vectors (about 2 KB each); the benchmark holds them in RAM, so the memory saving applies to the first-stage index only and a disk-resident re-rank adds about 200 random reads per query
(not measured); (2) tie-heavy ground truth; (3) one dataset, one query sample of 200, one run; (4) the sign-code scan is O(N) and only the IVF/HNSW variants are sublinear; (5) PQ and HNSW were not tuned beyond the listed settings
(no OPQ, no PQ with more sub-quantisers), and PQ on these clustered, near-duplicate vectors may be unusually weak; (6) the Lance IVF_FLAT Hamming index in the Rust crate was not part of this benchmark (FAISS was used).
Literature check (search snippets): one-shot federated ridge from sufficient statistics (arXiv 2601.08216), exact unlearning for ridge heads (arXiv 2603.12977), Fed3R (random-feature recursive ridge) and federated HDC with differential privacy (arXiv 2411.01140)
already exist, so the sum-only mechanism of idea 1 is not novel; this project only adds application evidence on fraud-style data.

### Idea 3: novelty from the memory as a drift and uncertainty signal (`experiments/phase3/novelty_pp.py`; Elliptic++ actors; boosting trained on steps 1-29, Platt on 30-34, scored on test steps 35-49; FAILED after controls)
Signals: mean Hamming distance to the 5 nearest stored sign codes (hypervector memory), mean Euclidean distance to the 5 nearest training rows (dense kNN), boosting's own closeness to p = 0.5, and a domain classifier (train vs test regime).
First result (looked strong): Spearman across test steps between a signal's step mean and boosting's per-step AP: Hamming -0.84 (p < 0.01), kNN -0.82, domain classifier -0.56 (raw margin), boosting confidence -0.08;
abstaining on the 20% / 50% most novel rows lifted the kept AP from 0.455 to 0.518 / 0.539.
Controls (added after noticing that 20 of the 55 features are block numbers that identify the time step): the plain time trend Spearman(step index, boosting AP) is -0.82, as strong as the novelty signals;
partial correlations controlling for step index fall to -0.30 (Hamming) and -0.16 (kNN); with the 20 block-number columns removed the correlations are -0.26 and -0.22 (p 0.35 and 0.43) and abstaining on the novel rows makes the kept AP WORSE than
no abstention (0.442 / 0.431 and 0.442 / 0.410 vs 0.455). The domain classifier is degenerate for ranking within the test period (it separates every test row, so abstention keeps everything; its raw margin has partial correlation -0.51, one dataset, 15 steps).
Verdict: the headline was an artefact of time-identifying features, not evidence that memory distance flags drift or errors. Boosting's own closeness to p = 0.5 is not a fair uncertainty measure for a rare-class ranking task (it removed the shifted positives and dropped AP to 0.02), so it is not a baseline worth beating.
The hypervector Hamming memory and dense kNN behaved the same throughout (no hypervector advantage). Not retried with other drift signals.

### Idea 5: graph context on Elliptic++ actors (`experiments/phase3/elliptic_pp_graph.py`; internal use only; 3 seeds; test AP over all rows, same temporal split)
Graph: the address-address edge list has no time column, so two address-step rows are linked when the addresses are connected AND both have a row in the same time step (9,327,030 links; 51% of rows have an out-neighbour, 64% an in-neighbour).
This is not guaranteed to be an interaction in that step, and the static edge list can carry information from later steps, so this is a leak-prone proxy for a time-resolved graph; the lift below should be treated as an upper estimate until reproduced with dated edges.
Inputs: own features, mean of out-neighbour features, mean of in-neighbour features, log in/out degree (167 in all).
  boosting 0.752 (sd 0.008)   [own features only: 0.466]
  plain MLP 0.806 (sd 0.006)  [own only: 0.494]
  ridge on Fourier features (sufficient statistics, best bandwidth 0.01, grid edge) 0.558 (sd 0.010)  [own only: 0.459]
Reading: neighbour context is worth far more than any encoder choice tried this session (+0.29 AP for boosting, +0.31 for the MLP). The sum-only ridge gains much less (+0.10), and the plain MLP is the best model, as before.
Not yet tested here: the hypervector-style context (bundling the neighbours' Fourier embeddings) instead of concatenating neighbour feature means, and the effect of the 20 time-identifying block columns.

### Time-identifying columns on Elliptic++ actors (`experiments/phase3/elliptic_pp_noblock.py`, 3 seeds, own features only, test AP over all rows; internal use only)
Of the 55 wallet features, 20 contain "block". Four are absolute time (first_block_appeared_in, last_block_appeared_in, first_sent_block, first_received_block); the other 16 are lifetimes and gaps between transactions (behavioural).
Test AP, all 55 features / without the 4 absolute-time columns / without all 20 block columns:
  boosting (fixed lr 0.1, 63 leaves, 300 rounds, untuned) 0.466 / 0.325 / 0.335
  ridge on Fourier features (sufficient statistics, sigma 0.02) 0.459 / 0.606 / 0.592
  plain MLP 0.494 / 0.602 / 0.589
Reading: the absolute-time columns hurt the smooth models by about 0.14 and help the untuned boosting by about the same, so every earlier Elliptic++ comparison depended on which of these feature sets was used (the earlier statements
'the encoder is 94% of boosting' and 'plain MLP beats boosting' were made on all 55 features). Without them the smooth models are far ahead of untuned boosting on the late test steps (0.60 vs 0.33).
This is NOT yet a fair statement about boosting: its configuration was fixed and not tuned (see the tuning grid result below, if present). The novelty experiment's 'no_block' control removed the 16 behavioural columns as well as the 4
absolute-time ones, so its conclusion needs that caveat (the time-trend correlation of -0.82 between step index and boosting AP is unaffected).

### Tuned boosting on Elliptic++ actors (`experiments/phase3/elliptic_pp_boost_tune.py`; own features; 8-configuration grid; boosting seed 0, one seed per config; internal use only)
Grid over learning rate, leaves, minimum samples per leaf, L2 and rounds (all class-balanced). Test AP: all 55 features: fixed config (lr 0.1, 63 leaves) 0.456; chosen by validation AP (lr 0.02, 15 leaves, min leaf 1000, L2 30, 500 rounds) 0.477; best of grid 0.506 (oracle, unknowable in practice).
Without the 4 absolute-time columns: fixed config 0.292; chosen by validation (lr 0.05, 7 leaves, min leaf 200, L2 10, 300 rounds) 0.479; best of grid 0.491.
Updated comparison on the late test steps (own features): ridge on Fourier features without absolute time 0.606 (sd 0.011, lambda chosen on validation) and plain MLP 0.602 vs tuned boosting 0.479-0.506 whichever feature set. The smooth models are ahead by about 0.10-0.12 AP;
heavy regularisation helps boosting a lot (0.29 -> 0.48) but not enough. Caveats: one dataset, one temporal split, only 8 boosting configurations (no feature subsampling, no depth sweep beyond leaves), boosting one seed per config, and the smooth models' bandwidth and lambda were also
chosen on a validation window one step after training. This is the first measured accuracy advantage over tuned boosting in the project, on real data, but it is specific to a strong temporal shift where boosting fits the training period too closely.

### Graph context on Elliptic++ actors, cleaned features and tuned boosting (`elliptic_pp_graph.py`, `elliptic_pp_graph_kme.py`; DROP_ABS_TIME=1, 155 inputs; 3 seeds; internal use only)
Same-step linking as above (undated edges; leak-prone proxy). Boosting uses the validation-chosen configuration of elliptic_pp_boost_tune.py (lr 0.05, 7 leaves, min leaf 200, L2 10, 300 rounds).
Concatenated neighbour feature means ([own, mean-out, mean-in, degrees]), test AP: plain MLP 0.779 (sd 0.009) | boosting 0.731 (sd 0.012) | ridge on Fourier features 0.694 (sd 0.009; best bandwidth 0.01 is the grid edge).
(All 55 features, untuned boosting, earlier run: MLP 0.806, boosting 0.752, ridge 0.558.)
Hypervector-style context (bundle the neighbours' Fourier embeddings, D=256 complex, sigma 0.02; the only bandwidth finished before I stopped the run, the slow MLP made it about 20 minutes per bandwidth): ridge 0.654 (sd 0.009), MLP 0.739 (sd 0.007),
i.e. WORSE than concatenating the neighbour feature means (0.694 / 0.779). Bandwidths 0.05 and 0.1 were not run.
Reading: with graph context the ranking is MLP > boosting > ridge, the reverse of the own-features-only result (ridge 0.606 vs tuned boosting 0.48). The sum-only ridge's advantage over tuned boosting is therefore specific to the own-features setting;
the hypervector bundle did not beat plain feature concatenation on this graph. Caveats: undated edges, two bandwidths untested for the bundle, MLP and boosting not tuned beyond the grid above.

### Replication on the original Elliptic transaction graph (`experiments/phase3/elliptic_ridge.py`; train 26,381 / validation 3,513 / test 16,670 labelled nodes; 279 inputs = own + mean-out + mean-in; internal use only)
Test AP: ridge on Fourier features (sum-only; sigma 0.02 chosen on validation, 3 seeds) 0.777 (sd 0.003) | boosting (8-configuration grid, chosen by validation = the fixed lr 0.1 / 63-leaf config) 0.795; best of grid 0.804 | plain MLP 0.801 (sd 0.005).
Reference from earlier sessions: FPE with bundled neighbour embeddings and a logistic head 0.805, GraphSAGE 0.799, GCN 0.704, GIN 0.544.
Reading: on this dataset the sum-only ridge is NOT ahead of boosting (0.777 vs 0.795), so the Elliptic++ own-features advantage (0.606 vs 0.48) does not generalise; and the hypervector-bundle form of graph context (0.805) was the best head here but the worst on Elliptic++ (0.654 / 0.739 vs 0.694 / 0.779 concatenated).
Conclusion across the two real datasets: no model family wins consistently; the plain MLP is first or tied first on both.

### Placebo checks for the graph-context lift (`experiments/phase3/elliptic_pp_placebo.py`; Elliptic++ actors; DROP_ABS_TIME=1; 3 seeds; test AP; boosting uses the validation-chosen config; internal use only)
Inputs: own features only / + log same-step degrees only / + neighbour means over RANDOM same-step rows with the same in/out degrees (placebo) / + neighbour means over the real same-step links.
  plain MLP: 0.602 / 0.565 / 0.648 / 0.779
  boosting:  0.480 / 0.513 / 0.522 / 0.731
Reading: degree information and random same-step neighbours explain only a small part of the lift (placebo recovers about 26% of the MLP's gain and 17% of boosting's); the real neighbours add 0.13 (MLP) and 0.21 (boosting) beyond the placebo, so most of the graph-context lift is neighbour information, not an artefact of same-step presence or degree.
What this does NOT rule out: the edge list has no dates, so a real link could encode information from steps after the row's own step (a leak a dated graph would remove); the placebo cannot test that. Treat 0.78 / 0.73 as an upper estimate of time-resolved graph performance.

### Robustness of the equal-bytes result across vector families (`experiments/phase3/ann_families.py`; 200 random queries each; one run; internal use only)
At d/8 bytes per vector (one bit per dimension for sign codes; d/8 sub-quantisers of 8 bits for PQ), overlap@10 with the exact cosine top-10 after exact re-ranking of the top-200 candidates (sign codes: exact Hamming scan; PQ/OPQ: IVF1024, nprobe 32, trained on 100k vectors):
  Fourier features of AML HI-Small accounts (515,088 x 512 dims, 64 B): sign 0.914 | IVF-PQ 0.735 | OPQ + IVF-PQ 0.742 | float HNSW (ef 200) 0.877
  dense Gaussian random projection of the same accounts (515,088 x 512, 64 B): sign 0.782 | PQ 0.612 | OPQ 0.680 | HNSW 0.813
  hidden activations of an MLP trained on Elliptic++ actors (367,472 x 256, 32 B): sign 0.875 | PQ 0.752 | OPQ 0.737 | HNSW 0.826
Reading: at equal bytes the sign codes beat PQ and OPQ in all three families (by 0.12-0.18), so the advantage is not specific to Fourier / hypervector vectors; versus float HNSW (about 2 KB per vector) the sign codes win in two of three families and lose slightly (0.782 vs 0.813) on the random projection.
The IVF-PQ at 515k here (0.735) is stronger than in the earlier HI-Medium run (0.57-0.69, larger candidate set not applied there), so PQ settings matter; PQ was not tuned beyond OPQ and nprobe 32.
Caveats: the data have many near-duplicate vectors (ground truth partly arbitrary among ties), only 1 bit per dimension was tested (no larger budgets such as 2-4 bits per dimension, where PQ and Extended RaBitQ normally pull ahead), the full float vectors are needed for re-ranking and were held in RAM,
the sign-code scan here is brute force (the earlier benchmark shows the binary IVF variant is sublinear), and none of this used the Rust crate or the Lance index.

### Idea 7: non-IID federation on AMLworld by bank (`experiments/phase2/aml_federated_banks.py`; HI-Small, 515,088 accounts, synthetic; own account features only; 3 stratified splits; internal use)
Clients = the 8 banks with the most laundering accounts plus one 'rest' client (5,878 laundering accounts; the 8 banks hold 32-87 each). Each client trains only on its own training accounts. Model: class-balanced ridge (sufficient statistics) on random Fourier features of the 10 own features (D=512, sigma and lambda chosen on the POOLED validation accounts for every model, so the local models get tuning they could not do alone; selected sigma 0.3, lambda_rel 0.01). Federated = sum of all clients' A and b (equal to pooling, see suffstat_exact_dp.py).
Per-client test AP on that client's own test accounts, local-only vs federated (training positives in brackets): bank 012 (52) 0.118 vs 0.150 | 020 (47) 0.188 vs 0.321 | 001 (39) 0.152 vs 0.212 | 010 (34) 0.171 vs 0.200 | 011 (34) 0.275 vs 0.357 | 023 (32) 0.294 vs 0.340 | 022 (27) 0.119 vs 0.371 | 00220 (19) 0.183 vs 0.459 | rest (3,526) 0.106 vs 0.107.
Macro mean over clients: local 0.178, federated 0.280 (+0.10).
Reading: with real non-IID clients the exact one-round federation clearly helps small institutions (every one of the eight small banks improves, by 0.03-0.28 AP), and the dominant client gains nothing. Closes the gap flagged under idea 1 (IID hash buckets showed no benefit).
Caveats: synthetic data; each small bank's test set holds only about 10-30 laundering accounts per split, so single-bank APs are noisy (only the consistent direction across banks is the evidence); own features only, so no cross-bank neighbour information (the case where federation would matter most is not tested);
local boosting was not compared (it would likely be worse with so few positives); no privacy mechanism applied (DP failed earlier). The mechanism itself (one-shot federated ridge from sufficient statistics) is already published (arXiv 2601.08216).

### Idea 8: investigator feedback loop on Elliptic++ actors (`experiments/phase3/review_loop.py`; own features, absolute-time columns dropped; ONE run, 15 test steps, review budget 200 rows per step; internal use only)
Each test step the policy scores the step's rows, 200 top-scored rows are 'reviewed' (labels revealed to that policy only), and the policy may update. Precision@200 (mean over steps) / total illicit found (reachable maximum 2,798):
  ridge with 0.9 decay on the old statistics 0.654 / 1,961 | ridge online (sufficient statistics, no decay) 0.644 / 1,931 | static ridge 0.607 / 1,821 | boosting retrained after every step on all reviewed rows 0.505 / 1,516 | static boosting 0.445 / 1,336 | random 0.074 / 223 | oracle 0.933 / 2,798.
Reading: feeding reviewed labels back improves both model types (ridge +0.04 to +0.05 precision, boosting +0.06), and the smooth sum-only model stays ahead of tuned boosting throughout (+0.14 to +0.15 precision). The ridge's update is the addition of the reviewed rows' statistics (1.3 s for both ridge variants over all 15 steps),
plus a 2,049-dimension solve per step at scoring time (not separately timed); boosting retraining took 52 s over the run.
Caveats: one run, no seeds or confidence intervals, per-step hit counts vary a lot (e.g. step 47: 10 to 16 hits out of 200); own features only; reviewed rows are biased toward the top scores; the boosting configuration was chosen once on validation and not re-tuned after updates; the ranking depends on the same Elliptic++ own-features setting where smooth models were already ahead statically.
So the feedback loop adds a modest, consistent gain for both and does not change the model ranking; the cost advantage of the ridge update is real but small in absolute terms at this scale.

### Time-resolved actor graph removes the undated-edge caveat (`experiments/phase3/elliptic_pp_dated_graph.py`; Elliptic++ actors; own + neighbour features + degrees, DROP_ABS_TIME=1; 3 seeds; internal use only)
Dated links: for every transaction t at step s (txs_features.csv gives the step), each input address of t links to each output address of t at step s (AddrTx and TxAddr edge lists, 202,608 transactions with at most 2,500 input x output pairs;
1,785,736 address links; 6,176,596 links between rows of the same step; 48% of rows have an out-neighbour, 44% an in-neighbour). No link uses another step's information.
Test AP: plain MLP 0.793 (sd 0.008), tuned boosting 0.722 (sd 0.010). For comparison: own features only 0.602 / 0.480; placebo random neighbours 0.648 / 0.522; undated same-step links 0.779 / 0.731.
Reading: the graph-context lift (+0.19 MLP, +0.24 boosting over own features) survives a strictly time-resolved graph, so the undated-edge leak did not drive it; the earlier caveat is retired. Graph context remains the largest effect measured in this project.
Still true: the MLP leads boosting; the hypervector bundle of neighbour embeddings and the sum-only ridge did not beat plain feature concatenation with an MLP on this graph. Not yet run on the dated graph: the ridge and the bundled-embedding form.

### Robustness of 'smooth models beat tuned boosting' across temporal cuts (`experiments/phase3/elliptic_pp_splits.py`; Elliptic++ actors; own features, absolute-time columns dropped; 3 seeds for ridge, MLP and boosting; internal use only)
Cuts: train <= a, validation a+1..a+5, test >= a+6. Boosting configuration chosen among 3 configurations by validation AP. Test AP:
  a=19 (test >= 25, 10.0% illicit): ridge 0.369 (sd 0.003) | MLP 0.370 (sd 0.014) | tuned boosting 0.298
  a=24 (test >= 30, 8.2%):          ridge 0.590 (sd 0.006) | MLP 0.559 (sd 0.029) | tuned boosting 0.435
  a=29 (test >= 35, 7.1%):          ridge 0.606 (sd 0.011) | MLP 0.602 (sd 0.010) | tuned boosting 0.480 (sd 0.007)
  a=34 (test >= 40, 5.7%):          ridge 0.428 (sd 0.008) | MLP 0.433 (sd 0.014) | tuned boosting 0.330 (sd 0.011)
Reading: at every cut the sum-only ridge and the plain MLP beat boosting by 0.07 to 0.16 AP, so the own-features advantage is not an artefact of one split; ridge and MLP are about level (ridge ahead at a=24 and a=29, MLP marginally at a=19 and a=34).
Caveats: one dataset, features chosen after seeing that absolute-time columns hurt smooth models, boosting selection from only 3 configurations here (a wider random search follows if present below), and the graph-context setting reverses the ridge's position (MLP > boosting > ridge).

### Broader boosting search on Elliptic++ actors (`experiments/phase3/elliptic_pp_boost_search.py`; own features, absolute-time columns dropped; 24 random configurations incl. feature subsampling; boosting seed 0; internal use only)
Rule A (fit on steps <= 29, select by AP on 30-34): test AP 0.466. Rule B (select by AP on 25-29 after a fit on steps <= 24, then refit the chosen configuration on steps <= 29): test AP 0.476. Oracle (best test AP over the 24 configurations, unknowable in practice): 0.522
(lr 0.066, 15 leaves, min leaf 2000, L2 10, 200 rounds, feature fraction 0.5).
Reading: a wider search and a selection rule that validates further from the training window do not close the gap: tuned boosting stays at 0.47-0.48 (oracle 0.52) vs ridge 0.606 and MLP 0.602 on the same split, so the smooth-model advantage on this dataset is not a tuning artefact of the earlier 8-configuration grid.
Caveats: one seed per configuration, 24 random configurations rather than a full Bayesian search, HistGradientBoosting only (no LightGBM or XGBoost tuning), one dataset.

### What explains the smooth-model advantage: controls on the cleaned features (`experiments/phase3/suffstat_controls.py` with DROP_ABS_TIME=1; Elliptic++ own features, 51 inputs; test AP; internal use only)
Ridge (sufficient statistics, lambda chosen on validation): linear 0.437 | quadratic ([x, x^2, all x_i x_j], 1,378 dims) 0.571 | random Fourier D=1024: sigma 0.01 0.537, 0.02 0.606 (sd 0.011), 0.05 0.591, 0.1 0.588. Tuned boosting 0.47-0.48 on the same split.
Reading: even a LINEAR ridge on the cleaned features is within 0.04 of tuned boosting, and a quadratic one is within 0.01 of the Fourier ridge's worst bandwidth; the Fourier layer adds about 0.035 over the quadratic map. So under this temporal shift the robustness comes from low-order smooth models in general,
not from anything specific to hypervector encoding; random Fourier features are simply the best of the smooth maps tried, with bandwidth mattering (0.02 vs 0.01 is a 0.07 swing).

### Sum-only ridge in the Rust crate (2026-11-29; `crates/lance-csr-hv/src/ridge.rs`)
`RidgeStats` (exported with `ridge_predict`, `RidgeError`): additive statistics A and b in f64 for class-weighted ridge on any fixed feature map; `add`, `remove` (exact unlearning), `merge` and `subtract` (federated aggregation, removing a client),
`decay` (forgetting), `solve(lambda_rel)` by Cholesky with lambda = lambda_rel * trace(A) / dim. Five unit tests (merged clients equal the pooled fit, removal equals retraining, subtracting a client, recovering a linear target, decay and the empty-model error).
Default-feature suite: 45 tests pass; clippy -D warnings clean. Not provided: privacy (noise on A and b destroyed accuracy in the Python experiments), a Python binding, persistence of the statistics in Lance, or a threaded/blocked solver (the solve is a naive O(dim^3) Cholesky; fine up to a few thousand dimensions).
The mechanism is the published one-shot federated ridge / exact-unlearning approach (arXiv 2601.08216, 2603.12977); this adds it next to the hypervector indexes so it can be used with the FPE feature maps.

### Sum-only ridge on the AML accounts task (`experiments/phase2/aml_ridge.py`; HI-Small, own + neighbour means = 30 inputs, 3 stratified splits; synthetic data; internal use)
Class-balanced ridge on random Fourier features (D=1024, lambda on validation AP), test AP by bandwidth: 0.02: 0.119 | 0.05: 0.131 | 0.1: 0.132 (sd 0.007) | 0.2: 0.132 | 0.35: 0.119. References on this task: tuned boosting 0.291, encoder + MLP head 0.275-0.280, product-kernel logistic head 0.246, stack 0.315.
Reading: the sum-only ridge reaches under half of boosting's AP here, below even the earlier logistic head; the smooth-model advantage seen on Elliptic++ own features does not transfer to this class-imbalanced synthetic task (positives 1.2% of accounts).
Likely contributors (untested): least-squares on +-1 targets with balanced weights is a poor objective at this imbalance versus the logistic or boosted losses, and AML positives are defined by graph patterns rather than smooth feature regions. The result is a single configuration sweep, not an exhaustive search.

### Two-hop context on the dated actor graph (`experiments/phase3/elliptic_pp_dated_ridge.py`, `elliptic_pp_dated_2hop.py`; Elliptic++ actors; DROP_ABS_TIME=1; 3 seeds; internal use only)
Inputs: 1-hop [own, mean-out, mean-in, log degrees] (155) and 2-hop [own, out, in, out-out, in-in, out-in, in-out, log degrees] (359) over the time-resolved same-step graph. Test AP:
  plain MLP:   1-hop 0.793 (sd 0.008) | 2-hop 0.809 (sd 0.002)
  tuned boosting: 0.722 (sd 0.010) | 0.763 (sd 0.010)
  sum-only ridge on random Fourier features (bandwidth chosen on validation AP): 0.702-0.706 (bandwidths 0.005-0.01; 0.692-0.696 at 0.003 and 0.02) | 0.739 (bandwidth 0.005; sd 0.013; 0.723 at 0.01, 0.731 at 0.003, 0.699 at 0.02)
Reading: a second hop helps every model (+0.016 MLP, +0.041 boosting, +0.033 ridge) and the ranking MLP > boosting > ridge is unchanged at both depths, so with graph context the sum-only ridge does NOT keep the own-features advantage it had over boosting (0.606 vs 0.48).
The best result of the whole project on real data remains a plain MLP on neighbour-aggregated features (0.809); the hypervector-style pieces (sum-only ridge, bundled neighbour embeddings) are close but not ahead.

## FINAL STATUS 2 (end of the 2026-11-28/29 autonomous session; supersedes the optimistic parts of the first FINAL STATUS)

Executive summary. The four ideas I proposed for beating dense models or boosting were run, then four more. No hypervector-specific accuracy advantage over a plain neural network or tuned boosting was found on any real dataset. What did hold up, in order of strength:
(1) an equal-bytes search result: 1-bit-per-dimension sign codes with exact re-ranking beat product quantisation and OPQ at the same bytes in three different vector families, and binary IVF + re-rank matched or beat float HNSW in overlap at about 32x smaller index on 2 million real vectors (caveats: tie-heavy ground truth, only 1 bit per dimension tested, re-ranking needs the float vectors);
(2) the sum-only ridge's properties are real and exact (federation, unlearning, streaming), and with non-IID bank clients federation clearly helps small banks (macro mean AP 0.178 local to 0.280 federated, synthetic AML), but the mechanism is published and differential privacy on it failed;
(3) on Elliptic++ own features, smooth models (sum-only ridge 0.606, plain MLP 0.602) beat tuned boosting (0.47-0.52 even in the best of 24 configurations) at four temporal cuts, but linear and quadratic ridge show this is a property of low-order smooth models under shift, not of hypervector encoding, and the advantage does not transfer to AML accounts (ridge 0.13 vs boosting 0.29) or to the original Elliptic graph (ridge 0.777 vs boosting 0.795);
(4) graph context is the largest effect measured: +0.19 to +0.24 AP from neighbour features on Elliptic++ actors, confirmed with a time-resolved graph and a placebo (random same-step neighbours recover only about a fifth of it); a plain MLP on neighbour-aggregated features is the best model found (0.809 with two hops); the hypervector forms of graph context (bundled neighbour embeddings, sum-only ridge) were close but not ahead.

What failed, with the reason: explainability is not an edge (an EBM matches or beats TreeSHAP-quality attribution and is more accurate; the exact attribution exists only for a model about 25% worse in AP); memory-distance novelty as a drift detector (artefact of time-identifying features; fails after controls); learned Fourier frequencies (unstable); the typology hunt (small edge at one example only); sum-only ridge on AML accounts; differential privacy on the sufficient statistics.

Corrections made during the session (so the record is straight): a deletion-curve bug that scrambled Fourier attributions (negative scores), a float32 accumulation that made federation look inexact, a wrong 'boosting ahead on all three seeds' sentence, a metric (AP over the still-unlabelled pool) that fell for every method in the typology test, a wrong dataset in a docstring, a degenerate domain-classifier baseline, a first novelty headline that was a time trend, and the discovery that 4 of the 55 Elliptic++ features are absolute time and flip the model ranking.

Tooling delivered in the Rust crate this session: Lance Hamming IVF_FLAT first stage for ComplexIndex (code column, build, candidates, rerank), persisted tombstones and appends for both index types, and RidgeStats (exact federated / unlearnable / streaming ridge).

Still OPEN or only partly closed:
1. Real bank-style transaction data (item 4): none public; Elliptic and Elliptic++ are Bitcoin. Every AML result is synthetic.
2. Buyer-demand evidence (item 10): needs interviews; nothing in this session addresses it, and the explainability case is now weaker.
3. Federation with cross-bank neighbour information (the case where it should matter most) and any privacy mechanism that keeps accuracy.
4. The equal-bytes result with more than 1 bit per dimension (where PQ and Extended RaBitQ normally win), with disk-resident re-ranking, and through the Rust / Lance path at the 2-million scale (a 300,000-record benchmark exists as an example; see the addendum if a result is recorded).
5. Elliptic++ licence not verified: all its results stay internal. The same applies to the other internal-use datasets.
6. Human-judged explanations (needs people); the hypervector bundle of neighbour embeddings on the dated graph; multi-seed confidence intervals for the review loop and the typology hunt.

What I would do next with another day: take the plain-MLP-on-aggregated-neighbours recipe as the real baseline everywhere (it beat or tied every alternative on both real datasets); build the product story around the three things that survived (equal-bytes sign-code search, exact federated/unlearnable/streaming ridge, and graph-context features), not around accuracy or explainability; and get real bank data or a design partner before any further modelling.

### Review loop over five seeds (`experiments/phase3/review_loop.py`, SEED env for the Fourier frequencies, the boosting seed and the random policy; same data and test steps, so the spread is model randomness only)
Mean precision@200 over seeds 0-4 (per-seed values in the run logs): ridge with 0.9 decay 0.656 (0.653-0.664) | ridge online 0.652 (0.644-0.661) | static ridge 0.612 (0.607-0.619) | boosting retrained after every step 0.508 (0.496-0.520) | static boosting 0.466 (0.442-0.487) | random 0.076.
The order is the same in every seed (ridge decay >= ridge online > static ridge > boosting retrained > static boosting), so the single-run caveat on the feedback-loop entry is retired for model randomness; the data split is still one temporal test window.

### Addendum to FINAL STATUS 2: Lance Hamming first stage at 300,000 records through the Rust path (`crates/lance-csr-hv/examples/lance_hamming_scale.rs`; release build; one run; synthetic data)
300,000 joint-FPE records (10 uniform features, D=256 complex, sigma 0.5), 100 planted noisy queries (noise 0.1), 512 IVF partitions. Encoding and indexing 13.3 s; `save_complex` 1.0 s; `build_hamming_index` 3.1 s.
Per query: exact scan with every record re-ranked 262.9 ms | in-memory Hamming scan, 200 candidates, 9.9 ms (recall@1 1.00, overlap@10 1.000) | Lance IVF_FLAT Hamming with 200 candidates: nprobes 4: 5.1 ms, overlap@10 0.802 | nprobes 16: 6.6 ms, 0.972 | nprobes 64: 12.2 ms, 0.997 (recall@1 1.00 in all).
Reading: the Rust / Lance integration works at this scale with a small recall cost at nprobes 16, about 1.5x faster than the brute-force Hamming scan at 300k records and the gap should grow with N; the exact scan is about 40x slower than the best two-stage setting.
Caveats: synthetic, independent features (not the clustered real vectors of the Python benchmarks), planted queries are easy (recall@1 is 1.00 everywhere), `hamming_candidates` reopens the dataset on every call so the Lance latency is overstated for a long-lived service, nothing was tuned (partitions, candidates), and the 2-million-record scale was not run through this path.

### Addendum: Lance Hamming first stage at 2,000,000 records through the Rust path (same example; 1,024 partitions; one run; synthetic data)
Encoding and indexing 87.2 s; `save_complex` 7.3 s; `build_hamming_index` 15.1 s. Per query: exact scan (all 2,000,000 re-ranked) 1,770.9 ms | in-memory Hamming scan with 200 candidates 60.4 ms (overlap@10 1.000) |
Lance IVF_FLAT Hamming with 200 candidates: nprobes 4: 5.9 ms, overlap@10 0.863 | nprobes 16: 7.9 ms, 0.988 | nprobes 64: 15.9 ms, 0.999 (recall@1 1.00 throughout).
Scaling from 300,000 to 2,000,000 records: the brute-force Hamming scan grew from 9.9 to 60.4 ms (6.1x) while Lance at nprobes 16 grew from 6.6 to 7.9 ms (1.2x), so at 2 million records the Lance first stage is about 7.6x faster than the in-memory scan at overlap@10 0.988,
and about 220x faster than the exact scan. Same caveats as the 300,000-record entry (synthetic independent features, easy planted queries, the dataset is reopened on every call, no tuning). The Rust / Lance path is now measured at the same 2-million scale as the Python benchmarks.

### Sign codes at 1 and 2 bits per dimension vs PQ at 64 and 128 bytes (`experiments/phase3/ann_2bit.py`; AML HI-Small Fourier vectors, 515,088 x 512 dims; 200 queries; one run; top-200 re-ranked exactly; the OPQ-128 training had not finished when this was written)
Overlap@10 with the exact cosine top-10: sign codes 1 bit/dim (64 B, Hamming scan) 0.918 | sign codes 2 bits/dim (128 B) 0.947 | IVF-PQ 64 B 0.718 | IVF-PQ 128 B 0.750.
Reading: doubling the byte budget lifts PQ by only 0.03 and sign codes by 0.03, so the 0.2 gap in favour of sign codes persists at 128 B; the caveat that PQ and Extended RaBitQ catch up at higher bit rates was tested up to 2 bits per dimension and did not materialise on these vectors.
Caveats: one vector family here (Fourier features), tie-heavy ground truth, the 2-bit code is my own simple construction (sign plus a magnitude bit, not an optimised multi-bit RaBitQ), PQ was not tuned beyond nprobe 32.
Completed run (the OPQ-128 training finished after the entry above was written): OPQ + IVF-PQ 128 B overlap@10 0.777 (vs 2-bit sign codes 0.947 and IVF-PQ 128 B 0.750), so the gap to sign codes at 128 B is 0.17-0.20 for both PQ variants.

## Second six-hour autonomous session (starts 2026-11-29 about 03:30): richer graph features on Elliptic++ and related ideas

### Data finding: Elliptic++ actor rows are not unique (found while building the full-graph features; affects every earlier Elliptic++ row-level number)
`wallets_features.csv` has 1,268,260 rows but only 920,691 distinct (address, time step) keys; among the labelled rows (class 1 or 2) 367,472 rows cover 291,419 keys, 46,608 keys repeat (122,661 rows, up to 393 copies of one key, median 2, 99th percentile 14), and the repeated rows are identical in the features checked.
Illicit share among rows in repeated keys is 19.0% vs 7.8% over all labelled rows, so heavily repeated actors are disproportionately illicit. The split is by time step, so train and test never share a copy: there is no label leak. But every earlier row-level AP weights an actor by its number of copies (up to 393),
and the dated-graph joins multiplied links across copies. Absolute Elliptic++ APs in this file are therefore not comparable to a per-actor evaluation; whether the model rankings survive deduplication is tested in the entries below (rows deduplicated by (address, step), first copy kept).

## Second session, results so far (internal-use datasets; nothing here is published)

### Elliptic++ graph-feature ablation on deduplicated rows (291,419 labelled distinct rows; train <=29, val 30-34, test >=35; test AP, mean over 3 seeds)
| inputs | n | MLP | boosting | ridge |
|---|---|---|---|---|
| own | 51 | 0.455 | 0.388 | 0.424 |
| own+nb (neighbour means) | 157 | 0.593 | 0.628 | 0.445 |
| own+cent (centralities) | 64 | 0.540 | 0.302 | - |
| own+tx (transaction-level aggregates) | 415 | 0.629 | 0.717 | - |
| own+lag (address history) | 105 | 0.476 | 0.396 | - |
| own+nb+cent | 170 | 0.553 | 0.651 | - |
| own+nb+tx | 521 | 0.632 | 0.723 | - |
| all | 588 | 0.653 | 0.722 | - |

Findings:
- Dedup shrank every number (earlier row-level figures were inflated by duplicate rows) but graph context is still the biggest lever: own -> own+nb is +0.14 (MLP) / +0.24 (boosting).
- **Boosting now beats the MLP once graph context is present** (0.628 vs 0.593, 0.723 vs 0.632). The earlier "smooth models beat boosting" result holds only for own features (MLP 0.455 > ridge 0.424 > boosting 0.388) and is the narrow case. Honest reversal of the earlier graph-context ranking (MLP 0.793 vs boosting 0.722 was before dedup).
- Centralities (PageRank, k-core, triangles, egonet, 2-hop counts...) are a mixed bag: they help the MLP (+0.085 on own) but HURT boosting on own (0.388 -> 0.302, probably overfits to degree-like proxies that shift over time), and add only +0.02 on top of neighbour means for boosting and -0.04 for the MLP. Centrality is not the useful graph signal; neighbour feature aggregation and the transaction-level features are.
- Transaction-level aggregates (the features of the transactions an address takes part in) are the largest single group (boosting 0.717).
- Address-history lags add almost nothing (+0.01-0.02). The ridge gains little from neighbours (0.424 -> 0.445), so the sum-only ridge is no longer competitive with graph features; its niche stays federation/unlearning, not accuracy.
- 'New address' AP is within 0.005 of overall AP, so almost all test rows are new addresses (94,199 of 97,756): address memorisation is not driving anything.

### Directed GraphSAGE on the dated graph (own features + log degrees, 3 seeds, epoch by validation AP)
2 layers 0.450 (sd 0.042), 3 layers 0.493 (sd 0.010). Best epoch was always the last (59 of 60): undertrained, full-batch with a 1e-3 learning rate, and a large validation-to-test gap (val AP 0.80-0.86 vs test 0.40-0.50, a temporal shift). Even so it is well below boosting on own+nb (0.628). A learned GNN did NOT beat hand-aggregated neighbour features + boosting here; caveat: not tuned (no longer schedule, no mini-batching), so this is "untuned GNN does not beat features + boosting", not a bound.

### AMLworld HI-Small accounts: structural / temporal / concentration features (3 seeds; boosting on base reference 0.288)
| inputs | boosting | MLP |
|---|---|---|
| base (own + neighbour means) | 0.288 | 0.231 |
| base+S (32 account features) | 0.416 | 0.382 |
| own+S | 0.392 | 0.363 |
| base+S+nbS | 0.462 | 0.400 |
Ablation (boosting, base + group): +graph 0.321, +time 0.359, +amount 0.290, +mix 0.395, all 0.416. Permutation importance (seed 0): out_ncur 0.091 (number of currencies sent), ego_boundary 0.035, in_ncur 0.029, core 0.029, ego_in 0.018.
- Lift is real across 3 seeds (+0.13 boosting, +0.15 MLP) and graph-centrality-type features contribute about +0.03, time about +0.07, concentration/mix about +0.11.
- CAVEAT (important): the largest single feature is the number of distinct currencies an account sends in. AMLworld is a synthetic generator whose laundering patterns involve currency conversion, so this is very likely a generator artefact and will not transfer to real bank data. Treat the AML lift as "the synthetic task is solvable with simple behavioural counts", not as evidence about real AML.

### Second feature set on Elliptic++ (deduplicated; added to own+nb, 3 seeds; reference own+nb: MLP 0.593, boosting 0.628)
| added | MLP | boosting |
|---|---|---|
| nlab (labels of past neighbours, guilt by association, LAG=3) | 0.642 | 0.641 |
| chain (pass-through / peeling-chain shares) | 0.622 | 0.637 |
| cent + chain | 0.632 | 0.634 |
| txs (two-level model score, interleaved cross-fit) | 0.700 | 0.717 |
- nlab helps the MLP (+0.05) and boosting only slightly (+0.013); only 0.3% / 0.1% of rows have a usable illicit out / in neighbour at lag 3, so the signal is rare. chain adds little (+0.01 boosting).
- txs lifts the MLP a lot (0.593 -> 0.700) but boosting ends at 0.717, the same as own+tx (0.717). Cross-fitted transaction scores are optimistic (transaction held-out-fold AP 0.986 vs 0.807 on test steps); the forward-chaining version (txsfc) is the honest one and is still running.
- Takeaway: no new feature family beats 'neighbour means + transaction-level aggregates' (boosting 0.72). Feature engineering has hit diminishing returns at about 0.72.

### AML: is the structural lift just the currency-count feature? (boosting, 3 seeds)
base 0.288 | base + all 32 S features 0.416 | base + S without the two currency-count features 0.376 (sd 0.002).
The currency-count features explain only about 0.04 of the 0.13 lift; about 0.09 survives without them. This corrects my earlier remark that the lift was probably a generator artefact: a part (0.04) is attributable to a feature that likely reflects the generator's currency-conversion laundering pattern, but timing, concentration and graph features still give +0.09 on their own. Still synthetic data; no claim about real banks.

### Can the sum-only ridge close the gap to boosting with graph features? (`experiments/phase3/ridge_graph.py`; Elliptic++ deduplicated, inputs own+nb+tx = 521; one run, test AP steps >= 35)
Fourier ridge D=1024 0.579 | D=4096 0.610 | tree-leaf + Fourier hybrid (100 trees x 8 leaves, 2,849 features) 0.622 | the 100-tree model alone 0.689 | MLP 0.632 | tuned boosting 0.723.
- Graph features lift the ridge from 0.445 (own+nb) to 0.61-0.62, but it stays about 0.10 below tuned boosting. The hybrid did not close the gap (0.622, below its own tree model 0.689): ridge on fixed leaves loses the trees' interactions and its penalty was chosen on validation, where this split is much easier (val AP 0.94-0.96 vs test 0.58-0.62; the validation steps 30-34 are not representative of the later test steps, so validation-chosen penalties are weak here).
- Conclusion: the 'accuracy is lower than boosting' objection to the sum-only ridge stands on real data, with or without graph features.

### Federation and deletion: sum-only ridge vs federated boosting (`experiments/phase3/fed_vs_boost.py`; Elliptic++ deduplicated, own+nb+tx inputs, training rows split at random into 5 banks; one run)
Test AP: pooled boosting 0.723 (fit 440 s) | federated boosting (each bank fits locally, rank-normalised scores averaged) 0.703 | local-only boosting, mean of 5 banks 0.695 | federated ridge (D=4096, sum of the banks' sufficient statistics) 0.609, identical to the pooled ridge (max |difference| 4.3e-8).
Deletion of a random 1% of training rows (1,694): ridge subtract 6.3 s vs refit from scratch 131 s, same solution to 4.5e-8, test AP 0.607; boosting refit 542 s, test 0.736.
- The boosting AP after deleting 1% of rows (0.736) is HIGHER than before (0.723): a run-to-run swing of about 0.013 from a 1% change in training rows (the refit also changes the row order and bagging-free tie-breaking), so boosting differences of about 0.01 in this file are within noise.
- Federation by score averaging costs boosting only 0.02 AP versus pooling (random bank split), and stays 0.09 above the federated ridge, so 'federation needs the sum-only ridge' is a weak argument for accuracy; the ridge's unique property is exact, cheap deletion (about 20x faster than its own refit and exact; boosting must refit, 542 s here) and exact streaming.
- Caveat: banks are split at random (IID); non-IID splits favour the pooled/federated ridge in the earlier synthetic-AML result.

### Forward-chaining transaction score (own+nb+txsfc; boosting 0.686, MLP 0.629) versus cross-fitted (own+nb+txs; boosting 0.717, MLP 0.700)
Replacing the optimistic cross-fitted transaction score by a forward-chaining one (trained only on transactions at least 6 steps earlier) drops boosting by 0.03 and the MLP by 0.07, so most of the cross-fitted lift was optimism from in-time information. A real gain of about 0.06 over own+nb (boosting 0.628) remains. Use txsfc as the honest two-level number. The `everything` variant was still running when this was written.

## FINAL STATUS 3 (second autonomous session, 2026-11-29; all Elliptic++ numbers are per distinct (address, step) row, internal use only; AMLworld is synthetic)

Executive summary. Graph context is again the biggest effect, but on deduplicated rows the ranking changed: with neighbour features, tuned boosting beats a plain MLP and the sum-only ridge. No new feature family or model type moved the best number beyond about 0.73.
1. Dedup: the Elliptic++ actor file has 1.27M rows but 920,691 distinct (address, step) keys, which inflated every earlier row-level AP. Re-run on distinct rows: own features MLP 0.455 > ridge 0.424 > boosting 0.388 (the old 'smooth beats boosting' order survives only here); with neighbour means boosting 0.628 > MLP 0.593 > ridge 0.445.
2. Best honest number: boosting on own + neighbour means + transaction-level aggregates, 0.72-0.73 (own+nb+tx 0.723; all groups 0.722; everything incl. forward-chaining transaction score, neighbour labels and chains 0.731, within the 0.013 run-to-run noise seen in the deletion test). MLP tops out at 0.65-0.68.
3. Centrality and other graph measures (PageRank, k-core, triangles, clustering, egonet, 2-hop counts, reciprocity, 3-cycles) are not the useful graph signal: +0.085 for the MLP on own features, but boosting on own FALLS 0.388 -> 0.302, and on top of neighbour means they add +0.02 (boosting) / -0.04 (MLP). Address-history lags add about +0.01. Pass-through chain features +0.01. Neighbour labels from the past: +0.05 MLP, +0.013 boosting (rare: 0.3% of rows have a usable illicit neighbour). Transaction-level aggregates are the largest group (+0.33 boosting on own).
4. Two-level transaction model: the cross-fitted score is optimistic (held-out AP 0.986 vs 0.807 on test steps); with forward chaining boosting 0.686 (cross-fit 0.717), MLP 0.629 (0.700).
5. Untuned directed GraphSAGE on the dated graph: 0.450 (2 layers), 0.493 (3 layers), below boosting on pre-aggregated features; caveat undertrained (best epoch always the last).
6. Sum-only ridge with graph features reaches 0.61-0.62 (D=4096 Fourier; tree-leaf hybrid 0.622), about 0.10 below boosting. The 'accuracy' objection to the ridge stands.
7. Federation: federated boosting by averaging local scores 0.703 vs pooled 0.723 (random banks) vs federated ridge 0.609. The ridge's unique property is exact, cheap deletion and streaming (1% deletion in 6 s vs 131 s refit, exact to 4.5e-8; boosting refit 542 s).
8. AMLworld accounts (synthetic): 32 structural/temporal/concentration features lift boosting 0.288 -> 0.416 (MLP 0.231 -> 0.382), 0.462 with neighbour means of those features. Without the two currency-count features 0.376, so about 0.04 of the 0.13 lift is that feature (likely a generator artefact), about 0.09 is timing, concentration and graph features. No claim about real banks.

Corrections to earlier statements: (a) 'smooth models beat tuned boosting' holds only for own features; (b) 'graph context: MLP best (0.793/0.809)' was inflated by duplicate rows and no longer holds; (c) 'currency-count lift is probably all artefact' was too strong (about a third).

Still open: real bank-style transaction data; buyer demand (interviews); federation with cross-bank neighbour information; non-IID federated boosting vs ridge on the real data; a tabular foundation model on the aggregated features (not run); tuned GNN (not run); dup-count shortcut feature (not run); a privacy mechanism that keeps accuracy.

What I would do next: treat boosting on neighbour + transaction-level aggregates as the baseline everywhere; build the product story on the equal-bytes sign-code search and exact deletion/streaming of the ridge, not on accuracy; get two or three conversations with fraud/AML practitioners before building more.

### Single centrality features on own features (`experiments/phase3/cent_single.py`; Elliptic++ deduplicated, boosting, seed 0, config chosen by validation AP among 2; own alone test 0.388; noise about +-0.01)
own + 2-hop out path count +0.074 (0.462) | reverse PageRank +0.065 (0.453) | PageRank +0.026 | 2-hop in paths +0.006 | triangles +0.003 | degree +0.002 (degree + hub flag +0.002) | egonet internal edges, reciprocity, hub flag 0.000 | clustering -0.006 | k-core -0.008 | neighbour degree -0.026 | egonet boundary edges -0.033.
- Degree centrality alone does nothing for boosting. Downstream-looking measures (2-hop out paths, reverse PageRank) help most; neighbour degree and egonet boundary edges raise validation AP (0.77) but lower test AP, i.e. they fit validation-period structure that does not carry to later steps.
- The full 13-feature bundle scored 0.302 (own+cent), below every single feature: the harm is a combination effect, not one bad feature. A follow-up with the helpful subset is in cent_combo.py.

Combinations (`experiments/phase3/cent_combo.py`, same setup; own alone 0.388): p2_out + pr_rev 0.454 (+0.066) | + pr 0.467 (+0.079, best) | + p2_in + tri 0.456 | p2_out + pr_rev + pr + ego_boundary + nb_deg 0.441 (val 0.871, the harmful pair costs 0.026 on test). Helpful centralities do not stack beyond about +0.08. The earlier 13-feature bundle (0.302) is NOT explained by these features; untested hypothesis: validation picked the larger (0.1, 63 leaves) configuration, which overfits under the shift, whereas this run offered only two smaller configurations. Validation AP is an unreliable selector on this split (val AP 0.7-0.96 vs test 0.3-0.7).

### Common-input cluster label features (`experiments/phase3/ellpp_coinput.py`, `coinput_eval.py`; Elliptic++ deduplicated; idea taken from the shared-key track record in the tabicl scaling fork, `maxdemarzi:scaling-upgrades`; one run, boosting with validation-chosen config)
Construction: addresses that are inputs of the same transaction (transactions with <= 100 inputs) are assumed to share an owner; clusters = connected components over all steps (502,733 addresses, 321,410 clusters, largest 14,885; 31% of labelled rows sit in a cluster of more than one address). For a row at step s: counts of illicit and licit OTHER addresses in its cluster whose label is usable (address first seen >= 3 steps before s), share illicit (NaN if none), log cluster size; own label excluded. Coverage: 22% of test rows have a labelled peer (vs 0.3% for the dated-neighbour version `nlab`).
Test AP (base = own+nb+tx 0.723): + cluster features, rolling label pool 0.770 (+0.047) | frozen pool (labels only from addresses first seen <= step 34) 0.730 (+0.007) | permuted-label control 0.721 (-0.002) | 4 random noise columns 0.720 (-0.003) | own+cluster only 0.491 vs own alone 0.388 (+0.103).
- Controls pass: permuted labels and noise columns do not help, so the feature is not leaking through its structure.
- The gain exists only under the rolling label pool, which uses labels of addresses first seen as late as 3 steps before the row, including addresses from the test period (steps >= 35). It assumes labels reach the model within about 3 steps (analyst feedback loop). With a pool frozen at step 34 the gain disappears. So this is value of live label feedback, not of static structure, and it must not be presented as a static-model accuracy gain.
- Cluster label homophily computed over all labelled address pairs: 0.995 vs chance 0.898, but pairs are dominated by a few huge clusters (87M pairs in 8,440 clusters), so this number overstates typical clusters; no per-cluster homophily was computed.
- Noise scale: adding four random columns moved boosting test AP by 0.003, so the 0.013 swing seen in the deletion test is from changing training rows, not from added columns.
- The common-input heuristic is a standard Bitcoin assumption, not verified on this dataset (coinjoin transactions can break it; transactions with > 100 inputs were skipped).

### Hops to the nearest known-illicit address (`experiments/phase3/ellpp_dist.py`, `dist_eval.py`; Elliptic++ deduplicated; the min-plus idea of the tabicl scaling fork; boosting fixed config (0.1, 63 leaves), one run per variant) - NEGATIVE
Directed address graph from transactions, cumulative over steps <= s (no future links), sources = addresses labelled illicit with first appearance >= 3 steps earlier, hops 1-3 forward and backward (4 = none), new-address rows only (repeat rows NaN so their own label cannot come back through a 2-cycle). 13-14% of test rows are within 3 hops of a source.
Test AP (base 0.723): + dist rolling 0.726 | + dist frozen 0.724 | + permuted-label control 0.730 | cluster features + dist 0.773 vs cluster features alone 0.770. The control scores higher than the real feature, so the +0.003 is noise (noise scale 0.003 from the noise-column control). Neighbour means and the common-input cluster features already carry this signal; distance to the nearest illicit address adds nothing.
Not run from the tabicl list: typed / temporal motif features (their own table gives +0.021 and +0.016 for motifs and the join engine, so low priority).

## Second session, open items closed (2026-11-29 afternoon; Elliptic++ deduplicated, internal use only; CPU only, the GPU was in use by another job)

### Why did the 13-feature centrality bundle collapse? (`experiments/phase3/cent_bundle_cfg.py`; every configuration fitted separately, no selection)
Test AP: own: (0.05, 7 leaves) 0.382 | (0.02, 15 leaves) 0.388 | (0.1, 63 leaves) 0.258. own + 13 centralities: 0.441 | 0.441 | 0.302.
- The large configuration (0.1, 63 leaves, 300 rounds) is bad on both inputs (0.258 on own alone); the collapse of own+cent to 0.302 in the ablation was the validation window choosing it (validation AP 0.873 vs 0.831-0.872 for the small configurations), not the centralities. Under the small configurations the 13-feature bundle helps boosting by +0.05-0.06 (0.388 -> 0.441). This corrects my earlier claim that centralities 'HURT boosting on own' and the plan entries that repeat it (ablation table finding and FINAL STATUS 3 item 3): the correct statement is that the bundle helps by about +0.05 when the configuration is small, and validation AP is an unreliable selector on this split.
- Note the large configuration is the one chosen for the base own+nb+tx runs (0.723); there it does not collapse (val 0.984), so the problem is specific to inputs with few columns.

### Directed triangle role features (`ellpp_motif.py`, `motif_eval.py`; 8 features: transitive source / middle / sink and 3-cycles, all-time and last-3-steps; hubs with > 1000 links removed)
Only 1-6% of rows have any triangle role. Base + motif: 0.723 (config 0.1, 63; base 0.723) and 0.702 (config 0.02, 15); own + motif 0.259 / 0.395 (own alone 0.258 / 0.388). No gain beyond the 0.003 noise scale. Negative, as the tabicl fork's own table (+0.021 for typed motifs) suggested.

### Non-IID federation on real data (`experiments/phase3/fed_noniid.py`; own+nb+tx, 5 banks; pooled boosting 0.723, pooled ridge D=1024 0.579)
| split | bank illicit shares | local-only boosting | federated boosting (rank / raw avg) | federated ridge |
|---|---|---|---|---|
| random | 0.045-0.048 | 0.696 | 0.704 / 0.704 | 0.579 |
| by common-input cluster | 0.040-0.065 | 0.675 | 0.680 / 0.685 | 0.579 |
| by degree quantile (feature skew) | 0.000-0.088 | 0.466 | 0.497 / 0.685 | 0.579 |
- The federated ridge equals the pooled ridge exactly (1e-8) under every split; it does not lose accuracy to non-IID banks, but it starts 0.10-0.14 below pooled boosting.
- Federated boosting degrades under skew only if scores are rank-normalised per bank (0.497 under degree skew, because the bank with no positives or very different base rates is mis-scaled); with raw scores averaged it keeps 0.685. Local-only collapses to 0.466. So the simple average of local boosting models is robust for cluster-type skew and for degree skew if raw scores are used, and still beats the federated ridge (0.579) in every setting.
- Conclusion: on this task federation does not need the sum-only ridge for accuracy; the ridge's advantage stays exact deletion and streaming.

### Tabular foundation model (`experiments/phase3/tabicl_ellpp.py`, `tabicl_prep.py`; TabICL 2.2.0 from PyPI on CPU, 4 estimators; context 10,000 class-balanced training rows; the 100 most important columns by LightGBM gain; 20,000 random test rows; one run)
TabICL test AP 0.558. Same test rows: HistGB full training set on all columns 0.731 (base) / 0.770 (with cluster features) / 0.739 (top-100 columns); HistGB trained on the SAME 10,000-row context, 100 columns: 0.737.
- TabICL loses to boosting by about 0.18 AP on identical data. Boosting on only 10,000 rows (0.737) matches boosting on all 169,438 (0.739), so the context size is not what holds TabICL back; the likely causes are that the 100 columns are heavy-tailed rank-normal features with a strong temporal shift and that TabICL's pretraining prior does not match this feature structure. Only one run, one context size, no tuning of the number of estimators; I did not test larger contexts or all 521 columns.
- Conclusion: a tabular foundation model is not a shortcut on these aggregated graph features.

### Tuned GNN (`experiments/phase3/gnn_ellpp.py`; directed GraphSAGE, 3 layers, hidden 128, lr 5e-3, 150 epochs, 2 seeds; env-var driven)
Test AP 0.653 (sd 0.011; seeds 0.664 and 0.642; new addresses 0.657); val AP 0.929 / 0.932; best epochs 139 and 149 of 150, so still undertrained. The untuned GNN's 0.493 understated what a GNN can do. A tuned GNN is roughly level with the MLP on aggregated features (0.65-0.68), below boosting on neighbour + transaction aggregates (0.723) and on the cluster-feature model (0.770, live labels). Correction: 'GNNs do not compete' was too strong; they get within about 0.07 of the best feature model. A 300-epoch single-seed run is in `gnn_long.out`.

## FINAL STATUS 3 addendum (later findings)
- Centralities: the bundle helps boosting by about +0.05 under small configurations (supersedes item 3 above and the ablation-table text claiming it hurts); PageRank-reverse and 2-hop out paths carry most of it; degree alone adds nothing.
- Common-input cluster labels: boosting 0.770 vs 0.723, but only with live label feedback (frozen pool 0.730). Cluster label homophily 0.995 within labelled pairs (chance 0.898).
- No gain: hops-to-nearest-illicit, triangle motifs, pass-through chains, TabICL (0.558).
- Federation: averaging raw boosting scores stays within 0.02-0.04 of pooled under non-IID splits; the ridge's distinct edge is exact cheap deletion.
- Tuned GNN: 0.653 (above).

### Longer GNN run (`gnn_long.out`; same model, 300 epochs, lr 5e-3, one seed)
Test AP 0.685 (new addresses 0.689), val AP 0.956, best epoch 299 of 300: still improving at the end. One seed, so the 0.011 seed sd of the 150-epoch run applies. This is level with the best MLP (0.65-0.68) and now within about 0.04 of boosting on aggregated features (0.723). Further epochs might help again; I did not run more. Correction to the previous entry: training length, not architecture, was the main limit, so 'GNNs trail feature models' is true only by a small margin that shrinks with training.

### Rust crate review (2026-11-29)
`lance-csr-hv`: clippy clean (default and `lance` feature), 48 tests (55 with `lance`) pass. Fixed: cargo fmt, `Binary::hamming` dimension check, empty-vector `permute` guard, 3 tests (commit a98d933). Python crate: input lengths and dims validated with PyValueError; 9 Python tests pass against the existing `_hv.pyd` (built Nov 19, older than the Rust source, so not rebuilt/retested against the new core). Not done: replacing public-API asserts with Result; bit-level `Binary::permute`; one-byte-per-dim `Bipolar`.

### TabICL licence check
Upstream `soda-inria/tabicl` is BSD 3-Clause (Copyright 2025 Soda team @ Inria; GitHub reports NOASSERTION only because of the file format). Copying code into the private fork is allowed if the copyright notice and licence text are kept with the copied code. Not done: no tabicl code has been copied; only the PyPI package was used for the TabICL test. A 600-epoch GNN run (`gnn_600.out`) is in progress.

### 600-epoch GNN (`gnn_600.out`; same setup, one seed)
Best epoch 593 (val AP 0.960, the highest yet) but test AP 0.612 (new addresses 0.615), LOWER than the 300-epoch run (0.685) and the 150-epoch runs (0.642, 0.664). Validation AP keeps rising with training while test AP does not: with the temporal split, validation (steps 30-34) is a poor guide to test (steps >= 35), and a longer run overfits to the past. So the 300-epoch 0.685 was not a trend; with seed sd about 0.011 plus this swing, the honest summary is a tuned GNN scores 0.61-0.69 on test, centred near 0.65, below boosting on aggregated features (0.723). Correction to the previous entry: 'training length was the main limit' is wrong.

### ogbn-arxiv (`experiments/phase3/ogbn_arxiv.py`; official OGB split; test accuracy; 3 seeds for the MLP; ODC-BY data)
Own features: ridge (sum-only Fourier, D=2048) 0.523, MLP 0.546 (published MLP 0.555). + 1-hop mean: 0.624 / 0.658. + 2-hop mean: 0.655 / 0.691. Same pattern as Elliptic++: neighbour averaging is the big lever (+0.13 ridge, +0.15 MLP) and the ridge trails the MLP by 0.03-0.04. My first GraphSAGE got 0.540 (sd 0.019), far below the published 0.715, and the cause is a bug of mine: it aggregated with the unnormalised adjacency (neighbour SUM, not MEAN). Rerun with the row-normalised adjacency, 500 epochs, one seed: `ogbn_arxiv_sage.out`. The 0.540 is not a valid GraphSAGE result.

### ogbn-arxiv GraphSAGE, corrected (`ogbn_arxiv_sage.out`; row-normalised adjacency, 500 epochs, hidden 256, lr 1e-2, one seed)
Val 0.7319, test 0.7201 (best epoch 324), vs the published 0.7149 (sd 0.0027 on the leaderboard): the corrected GraphSAGE reproduces the published level, which confirms the earlier 0.540 was my sum-aggregation bug. On the same split the plain MLP on own + 2-hop means reaches 0.691 and the sum-only ridge 0.655, so GraphSAGE leads by 0.03 over the MLP and 0.065 over the ridge.

### YelpChi and Amazon fraud graphs (`experiments/phase3/gad_fraud.py`; CARE-GNN .mat files, Apache-2.0 repo; GADBench fully-supervised protocol re-implemented: 40/20/40 stratified split, 3 seeds; AUPRC / AUROC)
YelpChi (45,954 nodes, 14.5% fraud): own features ridge 0.508/0.835, MLP 0.607/0.869, boosting 0.813/0.943; + per-relation neighbour means ridge 0.592/0.878, MLP 0.746/0.920, boosting 0.891/0.970; + 2-hop 0.896/0.971 (boosting). Amazon (11,944 nodes, 6.9%): own ridge 0.853/0.973, MLP 0.881/0.978, boosting 0.907/0.986; best boosting 0.918/0.986 with 1-hop means.
Reading: boosting wins everywhere here, by a wide margin on YelpChi (0.89 vs MLP 0.75 vs ridge 0.59 AUPRC) and a smaller one on Amazon. Neighbour means lift YelpChi strongly (boosting +0.08) and Amazon barely (+0.01). This is a third dataset where tuned boosting on aggregated features beats the hypervector-style ridge and the MLP. Caveats: own implementation of the protocol, no comparison with GADBench's published numbers, 3 splits, hyperparameters from 3 boosting configs.

### ogbg-molhiv (`experiments/phase3/ogbg_molhiv.py`; scaffold split; test ROC-AUC; one split; MoleculeNet data through OGB)
Graph vector = bundle (sum) of random +-1 codes of every Weisfeiler-Lehman subtree token (atom features only, bond types ignored), K=4096, sum-only ridge. WL 1/2/3 iterations: HV sketch + ridge 0.762 / 0.758 / 0.752; hashed counts + ridge 0.782 / 0.750 / 0.744; counts + boosting 0.769 / 0.751 / 0.730 (val AUC 0.79-0.81). Published GCN 0.7606, GIN 0.7558, GIN + virtual node 0.7707. Reading: the hypervector sketch of WL tokens ties with the published GNNs and with boosting/ridge on plain counts; the sketch loses nothing against the counts it approximates, and more WL iterations do not help (overfitting on 1,443 positives). Caveat: 4,113 test molecules with about 80 positives, so the sd of AUC is about 0.02 and no ordering here is established; one split, no seeds, no fingerprint (Morgan) baseline run.

### ogbg-molhiv follow-up (`experiments/phase3/ogbg_molhiv2.py`; same scaffold split; 95% percentile-bootstrap CIs over test molecules; RDKit Morgan counts radius 2, 2048 bits; 7 of 41,127 SMILES unparsable and left as zero vectors)
Test ROC-AUC: Morgan + random forest (500 trees, 3 seeds) 0.809 (0.765-0.849) | WL-1 counts + ridge 0.782 (0.735-0.829) | WL-1 counts + boosting 0.769 (0.718-0.816) | HV sketch + sum-only ridge 0.762 (0.708-0.813) | Morgan + ridge 0.747 | Morgan + boosting 0.746.
Reading: a plain fingerprint random forest is the best model here and is above the published GCN/GIN numbers (0.756-0.771); the hypervector sketch is at the GNN level but not ahead of any alternative, and the intervals (width about 0.1) overlap, so this benchmark cannot separate most of the methods. Correction to the previous molhiv entry: 'ties with GNNs' stands, but 'no fingerprint baseline was run' is now closed and the fingerprint forest wins.

### Cora / Citeseer / Pubmed vs HDGL (`experiments/phase3/planetoid_hd.py`; Planetoid splits; test accuracy; HDGL arXiv 2402.17073 Table 2 numbers)
Ridge on row-normalised features: 56.8 / 62.1 / 72.7. After 1 hop of symmetric-normalised propagation 78.1 / 69.6 / 78.0; after 2 hops 80.4 / 71.7 / 79.5 (published SGC 79.8 / 68.5 / 75.4, GCN 81.9 / 70.3 / 79.0, HDGL 79.5 / 70.0 / 76.8). My HV bundle (random-hyperplane +-1 codes D=10,000 of the features, bundled over self + K hops, ridge, 10 seeds) 2 hops: 77.0 / 70.6 / 77.1, i.e. at the published HDGL level, and below the plain propagated ridge on all three.
Reading: the linear ridge on propagated features (an SGC-like model with sum-only statistics) matches or beats the published SGC and HDGL on all three and the published GCN on Citeseer and Pubmed; the hypervector detour through sign codes loses about 3 points and adds nothing. Caveats: the standard single split, validation-selected penalty only, my HDGL-like bundle is not the authors' code, published numbers are from the paper not re-run, my random-Fourier variant was broken (17-37%) and is excluded.

### Planetoid gaps closed (`experiments/phase3/planetoid_hd2.py`; fixed random-Fourier ridge, my own GCN and SGC, 10 random splits)
Standard split (ridge 2-hop / Fourier / SGC / GCN): Cora 80.4 / 79.3 / 79.9 / 82.4; Citeseer 71.7 / 68.0 / 69.1 / 71.3; Pubmed 79.5 / 76.0 / 76.7 / 78.8. Published GCN 81.9 / 70.3 / 79.0 and SGC 79.8 / 68.5 / 75.4, so my GCN and SGC reproduce them within about 1 point (the harness is trustworthy). Ten random 20-per-class splits (mean ± sd): ridge 78.6 ± 1.2 / 70.1 ± 1.2 / 77.9 ± 2.3; Fourier 76.9 / 66.0 / 76.1; SGC 77.1 / 65.0 / 77.3; GCN 80.4 ± 1.3 / 69.3 ± 1.3 / 79.4 ± 2.3.
Reading: on random splits the linear ridge on propagated features is within about 1.5-2 points of GCN (ahead on Citeseer by 0.8), so the standard-split ridge advantage over GCN on Citeseer/Pubmed (71.7 vs 71.3, 79.5 vs 78.8) is inside the spread. The Fourier (kernel) version is 1-4 points BELOW the plain linear ridge here: the nonlinear lift does not help on propagated bag-of-words. The earlier broken Fourier numbers (17-37%) came from a scaling bug and are superseded. Sign-code bundling (77.0 / 70.6 / 77.1) was already below the plain ridge.

### ogbg-molhiv paired bootstrap (`experiments/phase3/ogbg_molhiv3.py`; 2,000 paired resamples of the 4,113 test molecules; same scaffold split)
AUC differences: HV sketch minus WL-1 counts ridge -0.020 (95% CI -0.055 to +0.015); HV sketch minus Morgan forest -0.047 (-0.087 to -0.005); WL-1 counts ridge minus Morgan forest -0.027 (-0.066 to +0.013). Only the sketch-vs-forest gap excludes zero. So the fingerprint forest is better than the hypervector sketch on this split (by about 0.03-0.09 AUC), and the sketch is not distinguishable from the plain counts it approximates. One fixed scaffold split remains the limit: the bootstrap covers test-molecule sampling, not split choice.

### YelpChi and Amazon, protocol corrected (`gad_fraud.py`; supersedes the 40/20/40 entry above, which is kept in `gad_fraud_run1_40_20_40.out`)
Two protocol gaps found by reading GADBench (arXiv 2306.12251): its Table 3 lists a 70% training ratio for Amazon and YelpChi (I used 40/20/40), and Amazon's first 3,305 nodes are unlabelled in the CARE-GNN/DGL files (I had counted them as benign; the paper's 9.5% fraud rate is for the labelled nodes only). Rerun with 70/10/20 stratified splits (the 10/20 validation/test split is my assumption) and Amazon restricted to labelled nodes.
AUPRC / AUROC (%): YelpChi boosting own 84.4/95.4, + per-relation + 2-hop 92.2/97.9; MLP 64.9 -> 80.0; ridge 52.7 -> 61.7. Amazon boosting own 93.6/98.6, best 94.5/99.0; MLP 91.7 -> 92.4; ridge 84.5 -> 89.3 best. Published GADBench (fully supervised, tuned, AUPRC %): XGBoost Yelp 84.00 / Amazon 91.88; XGB-Graph 91.11 / 93.33; RF 77.77 / 91.18; MLP 47.68 / 87.34; best GNNs on Yelp 46-62. Reading: my boosting reproduces the published tree results within 0-2 points, and the lesson of the benchmark is unchanged: trees on neighbour-aggregated features lead, GNNs and MLPs trail, and the sum-only ridge trails everything. My MLP (65-80) is much stronger than the published MLP (47.7) on Yelp; I did not investigate why (different splits, my relation-aware aggregation, their random search not reaching it are all possible).

## ogbn-arxiv GraphSAGE, 3 seeds (2026-11-30)
Seeds 1 and 2 finished (500 epochs, best epochs 219 and 344): test 0.7176 and 0.7187. With seed 0 (0.7201) the mean is 0.7188, sd 0.001. About 0.4 points above the published GraphSAGE 0.7149 (likely tuning/normalisation differences); the ordering GraphSAGE > MLP 0.691 > sum-only ridge 0.655 holds with seed spread far smaller than the gaps. Closes the one-seed caveat.

## Open items 1-3 closed (2026-11-30)
**1. HDGL authors' code (github.com/Abhishek-Dalvi410/HDGL, MIT; read, not run: `experiments/phase3/hdgl_port.py` is my numpy port of their notebook recipe; DGL not needed).** Recipe: row-normalised features, sign(xQ + lambda) with lambda~U(-2,2), D=50,000 (20,000 Pubmed), 11 one-hop / 21 two-hop neighbours sampled with replacement, bundle by sum-then-sign, rotate by 1 and 2, bind by product, class vectors = random bipolar start + bundle of fit nodes + 0.1 tie-break, nearest class by Hamming.
10 instantiations, standard splits (`hdgl_port.out`):
| | Cora | Citeseer | Pubmed |
|---|---|---|---|
| port, train+val nodes (authors' protocol) | 79.1 ± 1.0 | 70.9 ± 0.7 | 76.0 ± 0.6 |
| paper Table 2 | 79.5 ± 0.7 | 70.0 ± 0.6 | 76.8 ± 1.1 |
| port, train nodes only | 74.6 ± 1.3 | 61.9 ± 1.4 | 72.4 ± 1.4 |
| my plain ridge, 2-hop features, train only (140/120/60 labels) | 80.4 | 71.7 | 79.5 |
| same ridge, train+val (640/620/560 labels) (`planetoid_trval.py`) | 86.6 | 77.2 | 82.5 |
Findings: (a) the port reproduces the paper within about 1 point, so my earlier "my reading of HDGL" caveat is closed: my earlier bundle (1-3 points below ridge) was not a worse implementation, HDGL itself is below ridge. (b) The paper's HDGL uses train AND validation nodes for fitting (640 labels on Cora) while its GCN/GAT/SGC baselines train on 140; on equal labels HDGL falls 4-9 points. (c) Like for like (same labels) the plain 2-hop ridge beats HDGL by 6-7 points on all three datasets. HDGL's one-pass property is real, but a sum-only ridge is equally one-pass (sufficient statistics) and more accurate.
**2. ogbg-molhiv, more splits (`ogbg_molhiv4.py`, `ogbg_molhiv4.out`).** Official scaffold split plus 5 randomised scaffold splits (80/10/10, seeds 0-4), test AUC mean ± sd over the 5: HV sketch 0.804 ± 0.004, WL-1 counts 0.807 ± 0.005, Morgan + ridge 0.812 ± 0.017, Morgan + random forest 0.855 ± 0.008 (official split: 0.762 / 0.782 / 0.747 / 0.809). The forest is best on every one of the 6 splits, by 0.04-0.05 over the sketch; sketch ≈ WL counts on all. The one-split caveat is closed; the official split is simply harder than random scaffold splits for every model.
**3. Yelp/Amazon MLP vs published (`gad_mlp_check.py`, `gad_mlp_check.out`).** Own features, 3 seeds, AUPRC: Yelp 61.1 (mine), 57.7 raw inputs, 60.8 no pos_weight, 59.4 raw + no pos_weight, 58.7 GADBench-like (raw, no pos_weight, 64x2, 100 epochs, lr 0.01), 60.0 the same standardised; published MLP 47.7. Amazon 91.4 / 91.1 / 92.3 / 92.4 / 92.4 / 92.1 vs published 87.3. Input scaling, class weighting, width and training length do not explain the gap (all within about 3 points of each other); my MLP is stable at 58-61 on Yelp and 91-92 on Amazon. I cannot reproduce the published MLP, so I treat those two published MLP cells as not comparable (their MLP settings or split details differ in ways I cannot see) and keep the boosting comparison, which does match within 0-2 points.

## ogbn-arxiv: improving the sum-only ridge (2026-11-30, `arxiv_ridge2.py`, `arxiv_ridge2.out`)
Official split, test accuracy. Ridge on random Fourier features of SIGN-style multi-hop inputs (own + 1/2/3-hop means), then Correct-and-Smooth (Huang et al. 2021; residual propagation on train labels, then label smoothing; alpha and scale chosen on validation). Everything stays sum-only/parameter-free except two propagation passes, so federation and deletion of the ridge part is unchanged (C&S needs the graph and the train labels at inference).
| inputs, D | ridge | + C&S |
|---|---|---|
| own + 2-hop, 4096 | 0.671 | 0.697 |
| own + 2-hop, 8192 | 0.679 | 0.702 |
| own + 3-hop, 4096 | 0.679 | 0.699 |
| own + 3-hop, 8192 | 0.687 | **0.704** |
Before: 0.655 (own + 2-hop means, D=2048). So +3.2 points from multi-hop inputs and a wider feature map, +1.7 more from C&S; 0.704 is 1.5 points below tuned GraphSAGE (0.719 ± 0.001) and above MLP 0.691, with no gradient training. Single seed (feature map seed 0); validation 0.7235.

## Open item 4 closed: other GADBench datasets (2026-11-30, `gad_other.py`, `gad_other.out`)
Loaded GADBench's DGL files by converting them in WSL (`gad_convert.py`; PyPI dgl 2.1.0 with a stubbed graphbolt) and used the official masks inside them (columns 0-9 fully supervised, 10-19 semi-supervised with 100 train / 100 val). Amazon's mask confirms my earlier protocol exactly: 6,047 / 863 / 1,729 of the 8,639 labelled nodes = 70/10/20. Results and published comparison are in SCOREBOARD.md. Summary (AUPRC, fully supervised, boosting with own+1+2-hop means): Reddit 6.2 (noise level, as published), Tolokers 59.0 (published XGB-Graph 53.9), Questions 23.5 (published best 18.6), T-Finance 90.2 (published XGB-Graph 90.1). Caveats: 3 of 10 splits; 3 boosting configs vs their random search; semi-supervised published numbers not read; the released masks' train ratios differ from Table 3 for Tolokers/Questions/T-Finance. Ridge trails MLP and boosting on every dataset.

## Improving the sum-only model with level + binding encodings (2026-11-30)
Hypothesis: the ridge trails boosting on fraud tables because random Fourier features smooth over the sharp thresholds trees use; HDC's native encoding (level hypervectors per feature, bound pairs) should fit better while staying a sum-only model. Result (`gad_levels.py`, `gad_levels_yelp.py`): level ridge +1.7 to +4.7 over Fourier, level+pair ridge up to +8.3 (T-Finance 79.4 -> 87.7, YelpChi 61.7 -> 69.1, Tolokers 50.4 -> 54.5, Amazon 87.9 -> 89.5, Questions 11.6 -> 16.3 with level only). Table in SCOREBOARD.md. It now matches the MLP on Tolokers/T-Finance and the published XGBoost on T-Finance (82.6 published vs 87.7), but boosting stays ahead everywhere; Yelp is the widest gap (69 vs 92). Next: more pairs / triples, levels on neighbour aggregates beyond the mean.

## Level + pair encodings, follow-ups (2026-12-01)
- More pairs: YelpChi level+pair ridge 69.1 (4,000 pairs, 6,144 buckets) -> 73.5 (16,000 pairs, 16,384 buckets; `gad_levels_yelp_big.out`); Amazon 89.2 -> 89.3. Capacity is still limiting on Yelp; the cost is a 16k x 16k Gram matrix (1 GB), still sums only.
- **Negative on Elliptic++ (`ellpp_levels.py`, `ellpp_levels.out`, deduplicated rows, temporal split):** own+nb: level 0.431, level+pair 0.456 (Fourier ridge 0.445). own+nb+tx limited to the top 200 columns by training-row |correlation| (needed to keep the feature matrix tractable): level 0.492, level+pair 0.555, below the earlier Fourier ridge on all 521 columns (0.610) and boosting (0.723). Validation AP was 0.94 vs test 0.555: with this temporal shift the encoding overfits the past, and column reduction is a confound (the 0.610 baseline used all columns). So the gain from level+pair is real on the static GADBench tables and absent on the temporal Elliptic++ split.

## ogbg-molhiv: richer fingerprints (2026-12-01, `ogbg_molhiv5.py`, `ogbg_molhiv5.out`, `ogbg_molhiv5_grid_partial.out`)
Tried atom-pair, topological-torsion, Morgan r3, MACCS, RDKit 2D descriptors and combinations with RF / ExtraTrees (HistGradientBoosting was dropped after the first partial grid: 0.78-0.80 on the official split). Official split: Morgan r2 forest 0.809 -> atompair+Morgan ExtraTrees 0.842, all-features rank average 0.834. Random scaffold splits 0-2 (mean ± sd): all-features RF+ET 0.858 ± 0.011, atompair+Morgan 0.857 ± 0.011, atompair alone 0.846 ± 0.008; the earlier Morgan forest on the same three splits: 0.848, 0.865, 0.861 (mean 0.858). Conclusion: the gain on the official split (+2.5 to +3.3 points) does not carry over to random scaffold splits (+0.0), so richer fingerprints are not a robust improvement; the feature set for the official-split number was chosen after seeing test AUC, which inflates it. HV-sketch molhiv numbers are unchanged. Honest scoreboard entry: official 0.809 (Morgan forest, pre-registered) with 0.842 noted as a split-specific upper figure.

- Pair budget check (`gad_levels_big.out`): 16,000 pairs / 16,384 buckets give no gain on Tolokers (53.9 vs 54.5 at 4,000) or T-Finance (87.7 vs 87.7); only YelpChi benefits (69.1 -> 73.5). The pair budget is not a general lever.

## GADBench semi-supervised published numbers read (2026-12-01)
Read Table 11 of arXiv 2306.12251 (semi-supervised, default hyperparameters, 10 runs; AUPRC). Mine (3 of 10 masks, boosting on own+1+2hop): Reddit 4.2 vs XGBoost/NA 4.1; Tolokers 35.4 vs 31.0/31.2; Questions 7.0 vs 9.1/10.1 (below published; my 'own only' boosting got 9.0, so neighbour means hurt here); T-Finance 79.7 vs 70.9/73.9. Caveats: published numbers use default hyperparameters (not tuned), mine pick among 3 configs by validation; 3 masks not 10. Also noted: Table 12 (fully supervised, default hparams) lists MLP Yelp 47.7 / Amazon 88.0, so the published MLP cells I could not reproduce are default-hyperparameter MLPs on the benchmark's own pipeline.

## YelpChi level+pair follow-up: more pairs, triples, neighbour std (2026-12-01, `gad_levels_yelp2.py`, `gad_levels_yelp2.out`)
Sum-only level+binding ridge, YelpChi, 3 seeds, AUPRC %: 16k pairs / 8,192 buckets 70.3; 32k pairs / 12,288 buckets 71.6; 16k pairs + 16k triples (8,192 buckets each) 70.7; 16k pairs + neighbour std inputs 68.7 (worse, all 3 seeds). So triples add about 0.4 and the doubled pair budget about 1.3, both within seed noise (per-seed spread about 1 point); neighbour std hurts. The earlier 73.5 for 16k pairs used 16,384 buckets (`gad_levels_yelp_big.out`), so on this data the bucket count (hash collisions) matters more than the number of pairs or triples. Not tested: 32k pairs with 16k+ buckets. Boosting stays at 84-91 AUPRC, so the sum-only model remains well below it.

## YelpChi bucket-count check (2026-12-01, `gad_levels_yelp3.py`, `gad_levels_yelp3.out`)
3 seeds, AUPRC %: 16k pairs / 16,384 buckets 73.5 (74.0, 73.4, 73.2); 32k pairs / 16,384 buckets 73.0. Against 70.3 (16k pairs, 8,192 buckets) and 71.6 (32k pairs, 12,288 buckets) in the previous run, bucket count is what helps (fewer hash collisions); more pairs at the same bucket count do not. Not tested: more than 16,384 buckets (memory 4.5+ GB per matrix). Also: rebuilt the Python extension `_hv.pyd` against the current Rust core; its 9 Python tests pass (file is git-ignored).

## GADBench other datasets on all 10 + 10 masks (2026-12-01, `gad_other_rest.out` = masks 3-9 and 13-19; combined with `gad_other.out`)
Means over all 10 masks barely move from the 3-mask numbers (differences <= 0.5 on boosting): boosting own+1+2hop fully supervised AUPRC Reddit 6.6, Tolokers 58.2, Questions 23.6, T-Finance 89.9; semi: 4.2 / 36.0 / 6.8 / 77.9. The margins over published XGB-Graph (Tolokers 53.9, Questions 18.2, T-Finance 90.1) therefore stand, except T-Finance, which is level (89.9 vs 90.1). SCOREBOARD table updated to the 10-mask means. The semi-supervised Questions deficit (6.8 vs published XGBoost 9.1) stands too.

## GADBench Weibo, all 10 + 10 masks (2026-12-02, `gad_weibo.out`)
Weibo was already in the downloaded GADBench files (my earlier 'not present' was wrong); converted in WSL. AUPRC %, boosting own / +1hop / +1+2hop: fully supervised 96.0 / 97.6 / 98.0 (published XGBoost 94.49, XGB-Graph 97.06, RF-Graph 96.95); semi-supervised 67.4 / 87.1 / 85.7 (published default-hparam XGBoost 62.1, NA 69.3, GCN 86.0, BGNN 81.8, so neighbour means lift boosting from XGBoost-level to GCN-level; the 16-point gap to published NA is large, but NA uses its own aggregation of 5 neighbours with default hyperparameters, and my numbers are consistent with the published GCN). Ridge 92.2 and MLP 94.5 fully supervised. Elliptic: GADBench's own masks were not in the downloaded files, so no new run; my temporal-split Elliptic result (ridge 0.777, boosting 0.795 test AP, train steps 1-29 / test 35-49) is only a loose reference against published 76.9-78.9. Consolidated summary written to `RESULTS_SUMMARY.md`.

## DGraph-Fin (2026-12-02, `gad_dgraph.py`, `gad_dgraph.out`) and T-Social semi-supervised (`gad_tsocial.py`, `gad_tsocial.out`)
DGraph-Fin: dgraph.xinye.com was down; the official `dgraphfin.npz` is mirrored on Hugging Face (`dingyiz/fraud_detection_collections`, third-party upload without a stated licence; class counts match the official readme: 1,210,092 normal, 15,509 fraud, 1.62M + 0.85M background). Internal use only, git-ignored under `experiments/phase3/data/dgraph`. Official 70/15/15 masks (857,899 / 183,862 / 183,840 labelled nodes, fraud 1.27%), one run (single mask, no seeds). Test AUPRC %: boosting own 2.72 (published XGBoost 2.75), +1-hop 4.22, +1+2hop 4.38, +degree 4.40 (published XGB-Graph 3.79, NA 4.13, BWGNN 3.97); sum-only ridge 2.66 / 3.72 / 3.76 / 4.02. So boosting with neighbour means is again above published XGB-Graph by about 0.6 points, but on a single split where noise is probably of that size, and all DGraph numbers sit near the 1.3% base rate. T-Social semi-supervised (100 train / 100 val labels; test = all other 5.78M nodes; masks 10-12): boosting own 5.3 (published XGBoost 6.1), own+1+2hop 40.4 (34.8 / 53.0 / 33.4 per mask; published XGBoost 6.1, NA 6.4, BGNN 58.2); ridge 4.0 / 9.4. Neighbour means lift boosting 8x here; the ridge barely moves. Fully-supervised T-Social still running.

## T-Social fully supervised (2026-12-02, `gad_tsocial.out`)
Masks 0-2, 2,312,426 train / 2,312,426 test nodes, AUPRC %: boosting own 14.2 (published XGBoost 16.60), own+1+2hop means 92.7 (92.7 / 92.7 / 92.8); ridge 10.4 / 56.0. Published tree + neighbour aggregation: XGB-Graph 97.34, RF-Graph 97.63, NA 79.21. So my boosting is 4.6 points BELOW XGB-Graph on this dataset (the first time on GADBench): The cause is not established. I did not read how GADBench's XGB-Graph aggregates (a different or richer aggregation is a hypothesis, untested), and I used only 3 boosting configs at 300 iterations and no aggregation other than the mean (no max, sum or degree). Neighbour means lift boosting 6.5x (14.2 -> 92.7) and the sum-only ridge 5x.

## Elliptic under GADBench's own split protocol (2026-12-02, `gad_elliptic.py`, `gad_elliptic.out`; internal-use data)
Earlier I wrote that GADBench's Elliptic masks were unavailable; that was wrong, I had not looked. The GADBench repo's `preprocess.ipynb` builds them: labelled nodes only, 166 features (timestep kept as a feature), train = time step <= 25 (24,200 nodes), validation 26-34 (5,694), test > 34 (16,670); I rebuilt that split from my local copy. Fully supervised AUPRC %: boosting own 78.5 / +1hop 79.4 / +1+2hop 80.0 (published XGBoost 76.93, RF 78.42, XGB-Graph 77.78, RF-Graph 78.86); ridge 47.5 / 43.4 / 30.0 (falls as neighbour features are added). Semi-supervised (my own 10 random draws of 20+80 train and 20+80 validation labels; their draws were unseeded): boosting 80.4 (sd 3.2) / 80.1 / 78.7, ridge 57.5 / 46.0 / 42.3 (published default-hyperparameter RF 85.0, XGBoost 79.5). One fixed split for the full setting, so the 1-2 point lead over published XGB-Graph and RF-Graph is not established. Neighbour means add about 1.5 points to boosting fully supervised and nothing semi-supervised; they hurt the ridge. DGraph-Fin's masks are the official ones in the same notebook, identical to what `gad_dgraph.py` used (labelled nodes only, fraud = class 1). Not run: DGraph-Fin semi-supervised draws.

## T-Social gap investigation (2026-12-02, `gad_tsocial2.py`, `gad_tsocial2*.out`)
Fully supervised mask 0, boosting AUPRC %, standard 3-config search: base (own + 1-hop mean + 2-hop mean) 92.7; + log degree 96.4; + 1-hop max 95.8; + sum and degree 96.5; + neighbour std 95.0; all aggregations (own, mean, 2-hop mean, max, min, sum, std, degree; 71 columns) 96.7. One bigger config (lr 0.1, 127 leaves, min leaf 100, 500 iterations; defined in the script before the run, used on its own, not chosen on test): all 98.2 (mask 0), 98.3 (mask 1), 98.3 (mask 2). Controls with the big config on mask 0: base features 95.8, base + degree 98.0. So the 4.6-point gap to published XGB-Graph (97.34) / RF-Graph (97.63) came from two things: a stronger boosting config (about +3 on base features) and node degree (about +2); the other aggregations add about 0.2 on top. With both, boosting is 98.3 over 3 masks, 0.7 above published XGB-Graph, which is small and uses a config I tried once. Lesson for the rest of the tables: my 3-config boosting search was probably under-tuned everywhere, and degree was never given as a feature on the other GADBench datasets (only on DGraph-Fin, where it added 0.02). Not re-run on the other datasets.

## Bigger boosting search + degree on the other GADBench datasets (2026-12-02, `gad_other2.py`, `gad_other2.out`, `gad_other2_q.out`)
Follow-up to the T-Social finding (stronger config +3, degree +2). Inputs own + 1-hop + 2-hop means, boosting AUPRC %, mean over masks (sd): base with the 3 standard configs / base with a 4th bigger config / + log degree with 3 / + degree with 4. Tolokers full (10 masks) 58.2 (1.8) / 58.2 / 58.8 / 58.8; semi (10) 36.0 (2.8) / 36.0 / 36.1 / 36.1. T-Finance full (10) 89.9 (0.9) / 90.0 / 90.3 / 90.4; semi (10) 77.9 (3.2) / 77.9 / 78.8 / 78.8. Questions full (3 masks) 23.5 (1.1) / 23.3 / 23.7 / 23.5; semi (3) 7.0 (3.0) / 7.0 / 7.1 / 7.1. So the under-tuning seen on T-Social does not show on these datasets: gains are at most 0.9 points and inside the spread across masks; the bigger config is rarely or never picked by validation. The earlier margins over published numbers on Tolokers, Questions and T-Finance stand as reported. Weibo and Reddit were still running when this was written (appended below when done).

Weibo and Reddit finished (`gad_other2.out`, same columns): Weibo full 98.0 (0.5) / 98.0 / 98.1 / 98.1, semi 85.7 (4.8) in all four; Reddit full 6.6 (0.8) / 6.6 / 6.8 / 6.8, semi 4.2 (0.3) in all four. Conclusion over all five datasets: the bigger boosting config is practically never selected and degree adds at most 0.9 points, always inside the spread across masks. T-Social (5.8M nodes, 2.3M training rows) is the one dataset where the bigger config and degree mattered (+3 and +2); the margins on the other GADBench datasets in SCOREBOARD.md are not inflated by under-tuning.

## 2026-12-02 open items: DGraph-Fin semi-supervised draws and the Yelp/Amazon MLP gap

**DGraph-Fin semi-supervised** (`gad_dgraph_semi.py`, `gad_dgraph_semi.out`): 10 draws (20 fraud + 80 normal train, 20 + 80 validation, test = all other labelled nodes, rng 3407+10*i; base rate 1.26%). AUPRC %: boosting own 2.06 (sd 0.16), own+1+2hop 2.01, +degree 2.17 (sd 0.17); ridge 1.76 / 1.68 / 1.93. About 1.7x the base rate; neighbour means add nothing here, degree adds about 0.1. No published semi-supervised DGraph number was read, so nothing to compare.

**Yelp/Amazon MLP gap explained** (`gad_mlp_masks.py`, `gad_mlp_fullbatch.py`). (1) GADBench's official masks (converted `yelp.npz`; fully supervised masks 0-2 are identical, 32,167 / 4,595 / 9,192 on Yelp) leave my MLP unchanged (Yelp 60.6-61.4, Amazon 89.6), so the split is not the cause. (2) GADBench's `detector.py` trains full batch, one Adam step per epoch, default h_feats 16, lr 0.01, class-weighted cross entropy. My MLP in that style, official mask 0, 3 seeds, test AUPRC at best-validation epoch: Yelp h=16: 42.3 / 46.5 / 49.3 / 55.1 at 100 / 200 / 500 / 2000 steps; h=64: 48.2 / 52.7 / 57.3 / 58.6. Amazon h=16: 86.4 / 88.0 / 90.3 / 89.9; h=64: 88.3 / 89.8 / 90.2. The published 47.7 (Yelp) and 87.3 (Amazon) correspond to roughly 100-200 full-batch steps, so their MLP is under-trained compared with a normal minibatch MLP. Conclusion: not a bug on my side; the published MLP cells are low because of few optimisation steps, and the MLP-vs-boosting comparison should use my minibatch MLP (Yelp 61, Amazon 91) as the fair MLP. Caveat: I read `detector.py` but not their epoch/patience defaults for MLP, so 100-200 steps is inferred from matching numbers, not confirmed.

## 2026-12-02 adversarial review of the hypervector crates and fixes

Ran the single-loop adversarial repo review prompt from maxdemarzi/swan (`test/adversarial-repo-review-loop.prompt`) on `crates/lance-csr-hv`, `crates/lance-csr-hv-python` and the docs about them (report in untracked `tmp/`). Findings fixed: (P1) `store::append_new*` trusted the caller's row count, so a wrong value wrote duplicate or gapped ids that `load` accepted; now it checks `count_rows` and `load*` validate dense ids. (P2) `QuantileScaler` with `clip <= 0` or NaN panicked in `transform`; `fit_center` panicked on NaN; `encode_weighted` and `HvIndex::add_fact` wrapped on i32 overflow in release; all now return `ValueError` in Python or panic loudly in Rust, with regression tests (Rust 59 pass with `--features lance`, Python 10 pass). Stale docs corrected (SCOREBOARD line on the Yelp MLP, store module doc, crate README, `HvIndex::update` doc). Left open: id-taking mutators still panic (181 asserts), foreign-schema `load` panics, no CI job for the Python crate, root-directory clutter (27 wheels, stackdump, `.err` files, three tracked `hamming_scale*.out`) for the owner to decide.

## 2026-12-03 clean-up, open items and adversarial review pass 2

Removed the four untracked files (`bash.exe.stackdump`, three `.err` files) and moved three tracked build logs from the repo root to `experiments/phase3/`. The 27 wheel files in the root are git-ignored (`*.whl`), not untracked, so they were left alone. Open items from pass 1: id-taking index methods now have `try_*` variants returning `IndexError` (plain methods wrap them and still panic; the Python bindings use the `try_*` forms and raise `ValueError`); `load` and `load_complex` check columns, types and lengths and return errors on a foreign dataset; `RidgeStats` rejects non-finite inputs and a `decay` gamma outside (0, 1]; a CI workflow (`.github/workflows/hv-test.yml`) runs clippy and the Rust tests with the `lance` feature, and builds and tests the Python bindings; the Python `ComplexIndex` gained `remove`, `update`, `is_deleted`, `live_len` and `compact`. Pass 2 of the adversarial review found and fixed: an empty index saved without error but could not be loaded back (`save` now refuses it); my own pass-1 `add_fact` overflow fix was not atomic and could leave a record half updated (now computed first, assigned on success); stale statements in the crate README (Lance Hamming index said not wired in) and in `HV_REPORT.md` (test counts). Tests: Rust 64 with the `lance` feature, Python 12.

## 2026-12-03 sign codes vs HNSW on public vectors (`ann_public_hnsw.py`, `ann_public_hnsw.out`)

ogbn-arxiv node features (169,343 x 128, mean-centred, L2-normalised; ODC-BY), 500 queries, one thread, cosine ground truth = exact top-10. Overlap@10 / ms per query / index bytes per vector: exact scan 1.000 / 6.96 / 512; HNSW M32 ef 32-256: 0.987-0.998 / 0.21-0.73 / 768; HNSW over 8-bit scalar quantisation 0.976-0.986 (0.986-0.998 with exact re-rank of 100) / 0.30-1.74 / 384; IVF-PQ 16 B nprobe 16 0.516, with exact re-rank 200: 0.926 / 0.57; sign codes 128 bit (16 B) with re-rank 50 / 200 / 1000: 0.569 / 0.800 / 0.952 at 0.44 / 0.52 / 1.41 ms; sign codes 512 bit via random projection (64 B) with re-rank 50 / 200 / 1000: 0.849 / 0.976 / 0.998 at 1.9 / 2.1 / 2.8 ms. Reading: this is a negative result for the sign-code operational claim on this vector family. HNSW is faster (0.2 ms) at equal accuracy; at 16 bytes IVF-PQ with exact re-rank beats 128-bit sign codes (0.926 vs 0.800 at 200 candidates); sign codes win only on memory against HNSW, and their flat scan grows linearly with collection size. This contradicts the generalisation of the earlier PQ comparison (internal-data families of 256-512 dimensions, where sign codes won at 32-64 B); the difference is plausibly dimension (128 bits carry less than 512), which I did not isolate. All re-rank variants also need the float vectors (512 B each), not counted in the byte column. One run, one dataset, flat Hamming scan rather than the Lance IVF index.

## 2026-12-03 indexed sign codes vs float HNSW (`ann_public_binary_index.py`, `ann_public_binary_index.out`, `ann_public_multihash.py`)

Follow-up to the entry above, which had given sign codes only a flat scan. Same ogbn-arxiv vectors and queries, FAISS binary indexes, one thread, exact re-rank of 200 candidates, overlap@10 / ms per query / index bytes per vector. 512-bit codes (random projection): flat scan 0.976 / 1.21 / 64; binary IVF512 nprobe 4 / 16 / 64: 0.613 / 0.837 / 0.948 at 0.13 / 0.18 / 0.30 ms; binary HNSW ef 64 / 256: 0.962 / 0.975 at 0.32 / 0.71 ms, 192 B (code + graph). 128-bit codes: flat 0.800 / 0.36 / 16; IVF512 nprobe 4 / 16 / 64: 0.501 / 0.685 / 0.774 at 0.12-0.17 ms; binary HNSW 0.802-0.804 at 0.26-0.54 ms, 144 B. Float HNSW reference 0.995 / 0.28 / 768. Multi-index hashing (512-bit): 8 tables x 16 bits 0.075 (0 flips) / 0.340 (1 flip); 16 tables x 12 bits 0.343 / 0.837 (1.78 ms). Reading: the question was whether an index fixes the flat-scan speed problem. It does: 512-bit codes behind IVF or HNSW answer in about 0.3 ms, the speed of float HNSW, with a 64-192 B index against 768 B, at 3-5 points lower overlap (0.948-0.962 vs 0.995). 128-bit codes are not rescued (recall 0.77-0.80 at best, 0.91 only with 1000 candidates re-ranked). Multi-index hashing was not competitive. Net: sign codes are a memory-for-recall trade for long codes, not an accuracy or speed win; the earlier flat-scan 'sign codes are slow' reading was an artefact of giving them no index. The first multi-hash attempt crashed on a constructor signature (faiss 1.16.0 takes three arguments); `ann_public_multihash.py` is the corrected rerun. Caveats: float vectors are still needed for re-rank and are not counted in the byte column; one dataset, one run; FAISS indexes, not the Lance IVF index (which had 0.988 overlap at 2M on other vectors).

## 2026-12-03: can sign codes + exact re-rank tie float HNSW (0.995)? (`ann_public_tie.py`)
Same public data as `ann_public_hnsw.py` (ogbn-arxiv, 169,343 x 128, 500 queries, 1 thread). Float HNSW M32: 0.995 / 0.27 ms (ef64), 0.997 / 0.50 (ef128).
- **Accuracy: yes.** Random-projection codes with a flat Hamming scan: 512 bits + re-rank 500 = 0.995; 1024 bits + 200 = 0.997; 2048 bits + 200 = 0.999.
- **Speed: no.** Those flat scans cost 1.8-7 ms/query (timings noisy: the machine was busy, and the same 512-bit scan took 1.2 ms earlier). Behind a binary HNSW the best ties were 1024 bits ef256 + re-rank 500 = 0.995 at 1.28 ms (256 B index) and 2048 bits ef128 + re-rank 500 = 0.996 at 1.04 ms (384 B). That is about 4-5x HNSW's latency at the same overlap. Binary IVF topped out at 0.973.
- **Memory advantage mostly disappears.** The re-rank needs the 512 B float vectors, so 1024-bit index (256 B) + floats = 768 B, the same as float HNSW's 768 B.
- **My guess was wrong:** I expected a learned rotation to help. PCA-whitening followed by random projection or ITQ was much WORSE (512 bits + re-rank 500: 0.851 vs 0.995; ITQ at 128 bits: 0.73 vs about 0.9 for plain sign codes), since whitening distorts cosine. ITQ on non-whitened, rotation-only data was not tried, so "learned rotation" is untested, not refuted.
- Net: sign codes can match HNSW's accuracy, but not at HNSW's speed or memory on this data. One dataset, one run, FAISS indexes.

## 2026-12-04: the HDC Labs claims we had not tested (`experiments/phase4/`; all public data except where stated)

Context: HDC Labs (the upstream lance-csr authors) describe HDC as "highly interpretable, robust to noise/messiness, real-time learning, low power, hybrid data types, and composability". Earlier phases covered hybrid types and some of the rest. Four gaps were left: low power (never measured), interpretability of *another* model (their Hyperdimensional Probe review), composability of unknown structure, and real-time learning against real online learners. A fifth test asks for all properties at once.

### Real-time learning vs online learners (`online_learning.py`, `online_*.out`, `online_incremental*.out`)
Prequential (test-then-train), one pass, online standardisation, best of a small grid per method; isolet and har mean of 3 shuffles, electricity and covertype (first 100k rows) in time order. Accuracy over the whole stream / first 1% / first 10%:

| Stream | HDC class sums | OnlineHD | SGD softmax, raw | SGD on HDC features | Hoeffding adaptive tree | Adaptive random forest |
|---|---|---|---|---|---|---|
| isolet | 0.865 / 0.351 / 0.712 | 0.884 / 0.346 / 0.710 | **0.891** / 0.299 / 0.696 | 0.877 / 0.355 / 0.699 | 0.821 | 0.673 |
| har | 0.824 / **0.650** / 0.793 | 0.871 / 0.631 / **0.827** | **0.927** / 0.572 / 0.816 | 0.914 | 0.771 | 0.750 |
| electricity (drift) | 0.727 | 0.769 | 0.912 | **0.916** | 0.828 | 0.890 |
| covertype | 0.602 | 0.778 | 0.916 | **0.924** | 0.820 | 0.910 |

Update cost: SGD on raw features 14-38 us per sample, HDC 70-2,400 us (the 4,096-wide random encoder dominates; numpy, one thread). LightGBM refitted at 10 checkpoints was worse than every online learner on these streams (cold start). Reading: HDC prototype learners lose to plain SGD on every stream, by 2-20 points; their only edge is in the first 1% of har/isolet (+4 to +8 points), the same few-shot effect seen before.

Class-incremental, no replay (classes arrive in blocks; isolet 2 per block, har 1; held-out 30% test; 3 seeds), final test accuracy over all classes:

| Data | HDC sums | OnlineHD | SGD raw | SGD on HDC feats | HAT | ARF | Nearest class mean, raw (control) |
|---|---|---|---|---|---|---|---|
| isolet | 0.887 (= joint) | **0.899** (joint 0.907) | 0.413 (joint 0.929) | 0.501 | 0.849 | 0.072 | 0.864-0.881 |
| har | 0.822 (= joint) | **0.867** (joint 0.873) | 0.359 (joint 0.960) | 0.393 | 0.572 | 0.166 | 0.792-0.842 |

Reading: this is a real structural advantage over gradient learners and streaming trees, which forget catastrophically without replay. But it belongs to the centroid model class: a nearest-class-mean model on the raw features, with no hypervectors, also cannot forget and is within 0-2.5 points. When the class order is shuffled, SGD is 3-9 points better than any HDC learner.

### Composability of unknown structure (`composability.py`, `resonator_ols.py`, `composability_*.out`, `resonator_ols.out`)
- Resonator factorisation (F = 3 factors, M codewords each, bipolar MAP, 200 trials, GPU). Two bugs were fixed before these numbers: decoding must use |similarity| because (-x1)(-x2)x3 = s, and part B first used a tie-break vector shared by all records, which cancels in A*B. After the fixes, a converged resonator was always right (outer-product and OLS weights alike), and failures were non-convergence. All-factor accuracy, noiseless / 10% / 25% bits flipped: D=1,000, M=50 (125k combinations): 0.995 / 0.94 / 0.44; D=2,000, M=100 (1M): 0.93 / 0.66 / 0.08; D=4,000, M=100: 1.00 / 0.985 / 0.60; D=8,000, M=200 (8M): 0.965 / 0.805 / 0.11, at about 100,000 codebook dot products against 8,000,000 for exhaustive search. OLS weights did not beat outer-product weights here. Caveat: for 3 factors without noise, a hash-based meet-in-the-middle search needs only M^2 = 40,000 lookups, so the resonator's advantage is for more factors or noisy inputs.
- Analogy without a schema ("dollar of Mexico", answer = cleanup(A*B*a), 200 records, 2,000 queries): 100% up to 5 roles per record at D >= 4,000; at D = 10,000, 0.994 at 10 roles, 0.30 at 20 and 0.02 at 40. Half-overlapping role sets behave the same. Capacity falls fast because A*B has R^2 cross terms. A symbolic table answers exactly when the schemas are aligned; HDC needs no alignment but works only for small records.
- Sequences on a real task: language ID, 20 languages (papluca/language-identification, 70k train / 10k test), character trigrams. Accuracy with test characters replaced at rate p = 0 / 0.1 / 0.2 / 0.3: HDC D=10,000 0.954 / 0.935 / 0.898 / 0.843; D=1,000 0.913 / 0.871 / 0.788 / 0.679; trigram naive Bayes 0.995 / 0.992 / 0.962 / 0.790; trigram logistic 0.987 / 0.963 / 0.884 / 0.703; **trigram centroid without hypervectors 0.972 / 0.961 / 0.941 / 0.909**. Reading: HDC's robustness to corruption is real but comes from the centroid readout; the same centroid on exact trigram counts beats HDC at every noise level (HDC is a lossy sketch of those counts).

### Interpretability of another model: the Hyperdimensional Probe (`hyperprobe_controls.py`, `hyperprobe_controls.out`)
Small reproduction of Bronzini et al. (TMLR 2026; code and CC BY-NC-SA data read from a local clone, not copied here) on Llama-3.2-1B-Instruct: their analogy docs, their k-means layer pooling, their probe architecture and loss, D = 4,096, 60,000 training docs, 5,000 test docs. One fixed decoding query (unbind C, look up D), where the authors search several combinations.

| LLM | Probe | P@1 | P@1 when LLM right / wrong | P@1 seen / unseen pair | Sign accuracy |
|---|---|---|---|---|---|
| trained | VSA probe | 0.369 (P@5 0.398) | 0.382 / 0.362 | 0.525 / **0.001** | 0.789 |
| random-init | VSA probe | 0.003 | n/a / 0.003 | 0.004 / 0.001 | 0.741 |
| none | most frequent partner of C in training docs | 0.323 | | 0.460 / 0.000 | |

LLM's own top-1 accuracy: 0.341. Sign-accuracy references: random 0.500, constant -1 0.750 (torchhd sets ties to -1). 70% of test docs reuse a pair seen in training. Reading: the probe's hits do not depend on whether the LLM got the answer right, and on pairs not seen in training it gets 0.1%. It recalls memorised pairs, cued by the context words that the trained LLM's state encodes (the random-init control shows it needs that encoding). This supports the open question in the HDC Labs review: the probe extracts the input words, not the model's answer. A plain softmax probe trained the same way (full doc, output D) scores 0 on the partial doc, so the train/test shift is severe for any probe trained this way. Caveats: one small model, a 60k subsample (the probe hit the 40-epoch cap; sign accuracy 0.789 against the 0.927 reported in the review), one decoding query.

### Low power (`low_power.py`, `low_power.out`)
ISOLET and UCI-HAR, 80/20 split. Binary ID-level HDC (XOR + popcount, integer-only, 10 retraining passes) vs logistic regression, a 128-unit MLP (float and int8) and LightGBM. Test accuracy / analytic energy per inference on an edge accelerator (Horowitz 45 nm costs; HDC bit ops counted at 0.01 pJ; SRAM 1.25 pJ per byte):

| Model | ISOLET acc | ISOLET nJ | HAR acc | HAR nJ |
|---|---|---|---|---|
| HDC ID-level, D=1,024 | 0.690 | 228 | 0.721 | 204 |
| HDC ID-level, D=4,096 | 0.903 | 910 | 0.870 | 815 |
| HDC ID-level, D=10,000 | 0.910 | 2,222 | 0.910 | 1,990 |
| logistic, int8 | **0.967** | **25** | 0.979 | **5** |
| MLP 128, int8 | 0.944 | 128 | 0.973 | 113 |
| LightGBM 200 trees | 0.965 | 263 | **0.993** | 61 |

Measured CPU energy (RAPL through the Windows Energy Meter counters, picowatt-hours) is in `low_power.out` but mostly reflects implementation quality: my HDC encoder is a per-record numpy loop (2.6-7 ms per inference), int8 numpy matmul has no BLAS path, and the machine drew 65 W at "idle" (other load). By that measure float logistic regression used 10-43 uJ per inference and HDC 12,000-130,000. Reading: on these classic HDC benchmarks, binary HDC is neither more accurate nor cheaper than a quantised linear model. ID-level encoding must read f x D bits of item memory per inference (316 KB for ISOLET at D=4,096), which costs more than a 617 x 26 int8 weight matrix. HDC's energy case needs hardware where that memory traffic is free (in-memory or near-memory computing) or tasks where the alternative is a large network; neither was tested here.

### All at once (`bundle_test.py`, `bundle_test.out`)
One D = 10,000 encoding of UCI Adult (6 numeric + 8 categorical fields, 70/30 split) does every job; corrupted inputs replace k of 14 fields (half of the categorical ones become unseen typos).
- J1 classify income, AUC clean / 2 / 4 fields corrupted: HDC sums 0.845 / 0.820 / 0.805; OnlineHD 0.877 / 0.860 / 0.843; logistic 0.902 / 0.869 / 0.831; **LightGBM 0.927 / 0.892 / 0.861**. HDC's gap shrinks under corruption, and OnlineHD passes logistic at 4 fields, but LightGBM stays ahead.
- J2 find the stored record from a corrupted copy (10,000 stored, recall@1), k = 0 / 2 / 4 / 6: HDC Hamming 0.965 / 0.697 / 0.415 / 0.172; exact NN on raw 0.9995 / 0.711 / 0.430 / 0.168. A tie, at 1,250 B per record against about 32 B for the raw row.
- J3 decode every field from the stored 1,250-byte vector alone: 100% for all 14 fields (numeric within one of 32 levels). The raw row is also exact.
- J4 explanations: removing the top-2 attributed fields drops HDC's margin by 0.75 of its mean size (random 2 fields: 0.15). That fidelity is exact by construction: removing a field removes exactly its term. LightGBM + TreeSHAP: 0.33 vs -0.05 (missing-value routing is not the same as removing a SHAP term).
- J5 add or delete one record: HDC class sums, one vector add or subtract (exact); LightGBM, a 2.9 s refit.
Reading: one HDC memory does every job acceptably, and where its jobs are exact (decode, delete, additive explanation) that is built in. It wins none of the tasks a specialist can do: about 5 AUC points behind boosting, tied with raw nearest neighbour while using 40x more bytes per record. The case for HDC is one structure that can do many jobs, not better results on any one of them.

## 2026-12-04 (later): checking our work against every HDC Labs research post

All 13 posts under hyperdimensionalcomputing.ai/tags/research were read, plus four that define their encoding (property graph to associative search, why connected data needs associative search, durable memory / transient prototypes, turning feedback into learning). Already covered by earlier phases: bundling capacity (reproduced, phase 0), HRR vs MAP similarity (reproduced), cleanup and crosstalk, embedding projection, the graph-to-hypervectors path encoding (the Rust crate mirrors it, with raw-sum bundles), the Maker Night demo, the brief VSA history (no method). Hyperdimensional Probe: the review's first proposed extension (held-out key-value pairs) is what `hyperprobe_controls.py` ran (unseen pairs 0.001). The review also notes that the paper picks each prompt's unbinding query using the known target, so its precision is optimistic. Our single fixed key query (which the paper reports it chose 80% of the time) avoids that. Position and hardware-model posts (categorization, PhotoHDC, hardware-aware HDC, ApproxHDC) publish no code or data to rerun. Context-conditioned prototypes are 100% by construction in their own test, since the context is given. Four gaps were found and run:

### 1. Raw sums instead of sign (`rawsum_rerun.py`, `rawsum_control.py`)
Every HDC Labs post keeps bundles as raw sums. Phase 4's analogy and Adult tests had thresholded with sign(). With raw sums:
- Analogy capacity roughly doubles: D=4,000, 10 roles 0.999 (sign 0.650); D=10,000, 20 roles 0.907 (sign 0.318), 40 roles 0.10-0.12 (sign 0.01-0.02).
- Adult retrieval of a corrupted record (recall@1 at k = 0 / 2 / 4 / 6 fields corrupted): raw sums 0.996 / 0.766 / 0.468 / 0.194; sign 0.964 / 0.696 / 0.413 / 0.171; exact NN on one-hot + standardised numerics 0.9995 / 0.711 / 0.430 / 0.168. Raw sums now beat that NN under corruption. But control: the exact symbolic score HDC approximates (count of equal categorical fields + linear similarity of numeric levels, no hypervectors) gets 0.996 / **0.774 / 0.485 / 0.210**. The gain comes from the encoding design (equal field weights, graded numeric levels), not from hypervectors.
- Adult classification: raw sums change AUC by under 0.004 (OnlineHD 0.880 / 0.862 / 0.845).

### 2. TrainableHD (`trainablehd.py`; ISOLET / UCI-HAR, 80/20 split, 3 seeds)
Algorithm 1 as restated in the review (50 epochs, lambda 0.01, minibatch 32; our choice B ~ N(0, 1/f) so the tanh gate is not saturated; post-training int8 instead of QAT). Test accuracy (fp32 / int8) and analytic edge nJ per inference:

| D | ISOLET fixed encoder | ISOLET TrainableHD | HAR fixed | HAR TrainableHD | nJ ISOLET / HAR |
|---|---|---|---|---|---|
| 256 | 0.909 | **0.955 / 0.951** | 0.924 | **0.972 / 0.972** | 254 / 225 |
| 1,024 | 0.950 | 0.960 | 0.959 | 0.972 | 1,015 / 899 |
| 3,000 | 0.961 | 0.963 | 0.972 | 0.977 | 2,974 / 2,633 |
| 10,000 | 0.968 | 0.967 | 0.978 | 0.978 | 9,914 / 8,776 |

Logistic regression 0.962 / 0.982 at 25 / 5 nJ; MLP-128 0.959 / 0.974 at 128 / 112 nJ. Reading: the encoder-learning gain reproduces at small D (+4.6 / +4.8 points at D=256) and is gone by D=10,000 (paper: +3.6 average at 10,000). This CORRECTS the low-power entry above: my ID-level HDC (0.903 at 910 nJ) was a weak baseline. Trained HDC at D=256 is within 1 point of logistic regression, but it still needs about 10x (ISOLET) to 45x (HAR) the energy per inference. At D=10,000 the fixed-encoder HDC (a random-feature model) slightly beats logistic regression on ISOLET (0.968 vs 0.962) at about 400x the energy.

### 3. HDLouvain (`hdlouvain.py`; MNIST 70,000 images, labels used only for scoring)
The paper's pipeline (ID-level binary D=2,048, kNN graph with k=10 and w = 1 - normalised Hamming, Louvain on a bootstrap, majority representatives, threshold assignment), with our choices for k and the threshold (95th percentile of bootstrap member-to-representative distances). NMI / ARI / clusters / seconds:
- Static Louvain on all points: 0.817 / 0.791 / 13 / 205 s.
- HDLouvain 50% bootstrap, random arrival: majority representatives (the paper) 0.629 / 0.571 / 374 / 64 s; medoid 0.529 / 0.445 / 35; majority updated every 5,000 arrivals 0.603 / 0.509 / 206. At 30%: 0.574 / 0.504 / 419 / 29 s.
- Digits 7-9 arrive only after a bootstrap of digits 0-6 ('novel'): NMI on the new digits 0.19-0.29, against 0.67 for static Louvain.
Reading: the speed-up reproduces (3.2x at 50%, 7x at 30%), but quality falls by 19-24 NMI points and the fixed threshold splits the data into hundreds of small groups. Medoids are worse than majority vectors. Periodic updates trade fewer clusters for lower NMI. New classes that arrive later are clustered poorly. The paper reported modularity only (at most 8% below static), which hides this. Caveats: digits, not spectra; one seed; our threshold rule.

### 4. GraphHD-Order conformance (`graphhd_order.py`; official TUDataset, 100 shared 80/20 splits, Wilcoxon + Holm)
Weighted F1 of the published algorithms (D=10,000) and controls without hypervectors:

| Dataset | GraphHD (PageRank) | GraphHD-Order published (PageRank / degree) | Order as released (node count only) | log(node count), logistic |
|---|---|---|---|---|
| MUTAG | **0.866** | 0.856 / 0.225 | 0.846 | 0.848 |
| PTC_FM | 0.579 (degree 0.593) | 0.570 / 0.554 | 0.592 | 0.553 |
| ENZYMES | **0.242** | 0.144 / 0.101 | 0.201 | 0.147 |
| PROTEINS | **0.724** | 0.683 / 0.576 | 0.709 | 0.722 |
| NCI1 | **0.634** (degree 0.651) | 0.616 / 0.345 | 0.630 | 0.630 |
| DD | 0.752 (degree 0.758) | 0.735 / 0.577 | 0.755 | **0.760** |

Matched pairs with the same node count: the as-released encoding is identical in 100% of pairs (confirming the review's audit). The published Order encoding is identical in 21-64% of pairs, GraphHD in 0-11%. With sum-then-sign, the degree version of published GraphHD-Order collapses (every graph encodes nearly alike). The raw-sum variant avoids that on MUTAG and NCI1 but is worse elsewhere. Reading: GraphHD-Order is significantly worse than GraphHD in almost every cell (as the paper's own table says), and the paper's "near-equal" result is explained by something bigger: on DD, PROTEINS, NCI1, MUTAG and PTC_FM, node count alone is within 0-2 points of GraphHD. These benchmarks mostly measure graph size. Only ENZYMES needs structure. Our phase 0b GraphHD check never ran this control.

## 2026-12-05: entity-resolution head-to-head (public Leipzig sets + 1M synthetic; `experiments/phase4/er_prepare.py`, `er_search.py`, `er_search.out`)

The test recommendation 2 of HV_REPORT asked for. Each generator proposes 100 candidates per query; the same exact field-match score (trigram cosine per string field, graded level match per number, equality per category) then re-ranks them. Generators: an exact full scan with that score (the ceiling HDC approximates); HDC raw sums (role-bound fields, `sign(trigram TF @ item vectors)` per string, 32 quantile levels per number) in Lance at D = 1,024 and 4,096 (float16, cosine); sign bits of the same records (Lance Hamming); bge-small-en-v1.5 embeddings in Lance (cosine); schema-agnostic token blocking (word tokens, blocks above max(100, 1% of references) purged, weighted common-block ranking). Lance: brute force, plus IVF_FLAT with sqrt(N) partitions at nprobes 5% and 20% when there are 20k+ references. Data: DBLP-ACM, Abt-Buy, Amazon-Google, DBLP-Scholar (Leipzig, CC BY 4.0) and 1M Faker person records with 10,000 query copies carrying 2-4 corruptions each (typo, missing field, first/last swap, day/month swap, year +-1, zip or phone digit change).

Recall@1 of the generator's own ranking / candidate recall@100 / median ms per query / bytes per record in the index:

| Set (references) | Exact field-match scan | HDC raw-1024 | HDC sign-1024 | HDC sign-4096 | bge-small dense | Token blocking |
|---|---|---|---|---|---|---|
| DBLP-ACM (2.3k) | 0.991 / - / 0.2 | 0.994 / 1.000 / 19 / 1,024 | 0.991 / 1.000 / 3 / 128 | 0.993 / 1.000 / 4 / 512 | 0.989 / 1.000 / 9 / 768 | 0.969 / 1.000 / 1 / 155 |
| Abt-Buy (1.1k) | 0.566 / - / 0.1 | 0.515 / 0.857 / 12 | 0.266 / 0.560 / 3 | 0.310 / 0.550 / 3 | **0.718 / 0.998** / 6 | 0.599 / 0.996 / 1 / 102 |
| Amazon-Google (3.2k) | 0.467 / - / 0.7 | 0.528 / 0.974 / 26 | 0.236 / 0.797 / 3 | 0.302 / 0.837 / 4 | **0.642 / 0.996** / 11 | 0.480 / 0.928 / 1 / 247 |
| DBLP-Scholar (64k), brute force | 0.852 / - / 7 | 0.913 / 0.981 / 194 | 0.898 / 0.978 / 9 | 0.910 / 0.982 / 28 | **0.980 / 0.999** / 76 | 0.937 / 0.999 / 1 / 116 |
| DBLP-Scholar, IVF nprobes 5% / 20% | | 0.617 / 0.892 (8 / 15 ms) | 0.627 / 0.858 (3 ms) | 0.619 / 0.861 (3 ms) | 0.970 / 0.979 (5 / 7 ms) | |
| Synthetic 1M, brute force | 1.000 / - / 121 | 1.000 / 1.000 / 2,283 | 1.000 / 1.000 / 70 | 1.000 / 1.000 / 367 | 0.998 / 1.000 / 899 | **0.998 / 1.000 / 5 / 108** |
| Synthetic 1M, IVF nprobes 5% / 20% | | 0.935 / 0.979 (50 / 167 ms) | 0.905 / 0.918 (6 ms) | 0.917 / 0.969 (6 / 10 ms) | 0.944 / 0.971 (17 / 47 ms) | |

Recall@1 after re-ranking each generator's top 100 with the field-match score is capped by that score: 0.991 / 0.57 / 0.47-0.55 / 0.85-0.87 / 1.000 on the five sets. Token blocking reaches 0.9995 at 1M.

Reading:
- HDC raw sums carry the field-match score into one vector faithfully: brute-force HDC ties the exact scan on DBLP-ACM and the 1M set, and as a ranking it beats the scan on Amazon-Google (+6 points) and DBLP-Scholar (+6). The compression works.
- But HDC records cluster poorly. IVF at 5% of partitions loses 30 points on DBLP-Scholar and 6-9 at 1M, where dense embeddings lose 1 and 5. To hold recall, HDC needs brute force or a wide probe, which costs more time than the exact scan it replaces (raw-1024 at 1M: 167 ms at 20% vs 121 ms full scan).
- Plain token blocking, a 20-line inverted index, is the strongest candidate generator: candidate recall@100 of 0.93-1.000 on every set, 1-5 ms per query, 100-250 B per record, and 0.9995 at 1M after re-ranking. HDC beats it only on Amazon-Google (candidate recall 0.974 vs 0.928), where dense embeddings beat both (0.996).
- On product text, a small dense model is better than the field-match score itself (0.72 vs 0.57 on Abt-Buy), so HDC, which approximates that score, cannot win there.
- Sign codes lose 25-30 points against raw sums on product text but nothing on bibliographic or person records. Ties from even-count sums are not the cause (Amazon-Google has the fewest zero entries, 7%, and loses most). Sign-1024 at 1M plateaus at 0.92 under IVF; sign-4096 reaches 0.969 at 10 ms and 512 B, the best indexed HDC point, still below blocking at 5 ms and 108 B.
- Verdict for recommendation 5: no clear win in recall per byte or latency. Token blocking plus field-match re-ranking is better on structured records; a dense model is better on text.

Caveats: the synthetic corruptions leave most word tokens intact, which suits blocking; heavier corruption (a typo in every field, transliterated names) might change the ranking and was not tested. DBLP-ACM, Abt-Buy and Amazon-Google ran with Lance limited to one thread, DBLP-Scholar and the 1M set with Lance's default threads, so latencies compare within a set, not across sets. One seed of the synthetic set; IVF_FLAT only (no HNSW for HDC vectors). Brute-force rows at 1M used 500 queries, IVF rows 2,000, the exact scan 1,000.

### 2026-12-05, follow-up: heavier corruption on every field (`er_prepare.py synthetic-1m-heavy`, `qgram_sweep.py`)

Same 1M references and query sources; every query has every field corrupted: a 1-2 character typo in each word of first, last, street and city with probability 0.5 (at least one word per field); one digit changed in zip and phone, plus an adjacent swap half the time; date of birth always altered (day/month swap, year +-1 or one digit); state replaced or blanked half the time, gender blanked half the time; first/last swapped in 30%; any field blanked with probability 0.1. A trigram (q-gram) blocking baseline was added: character trigrams of all string fields as the tokens, same weighting.

Found after re-ranking (brute force / IVF at 5% / 20% probed):

| Method | Light corruption (earlier) | Heavy corruption |
|---|---|---|
| Exact field-match scan | 1.000 | 0.982 |
| HDC raw-1024 | 1.000 / 0.935 / 0.979 | 0.956 / 0.525 / 0.687 |
| HDC sign-1024 | 1.000 / 0.905 / 0.918 | 0.906 / 0.469 / 0.560 |
| HDC sign-4096 | 1.000 / 0.917 / 0.969 | 0.954 / 0.490 / 0.674 |
| bge-small dense | 1.000 / 0.944 / 0.971 | 0.416 / 0.260 / 0.339 |
| Word-token blocking (purge > 10k) | 0.9995 (5 ms) | 0.501 (5 ms) |
| Trigram blocking, purge > 10k / 30k / 100k | 0.971 at 10k | 0.749 / **0.994** / 0.997 (6 / 19 / 51 ms) |

Reading: heavy corruption is where word blocking (0.50) and the embedding model (0.42 even exhaustively) fail, and exhaustive HDC holds (0.956), as the HDC robustness claim predicts. But HDC still does not win: behind an IVF index it falls to 0.47-0.69, exhaustive search is slower than the exact scan, and trigram blocking with a looser purge threshold keeps 0.994 at 19 ms and 561 B per record, above even the exact field-match scan (its weighted rare-trigram ranking is a better score). The 30k threshold was picked on the test queries, so that row is tuned; the untuned 10k setting (0.749 at 6 ms) still beats every indexed HDC setting. Latencies of the heavy HDC and dense rows are inflated: other jobs were running on the machine (exact scan 169 ms then, 114 ms in a later rerun). The verdict stands: keep the hypervector layer an experiment.

### 2026-12-05, follow-up: names in other scripts (`er_multiscript_fetch.py`, `er_prepare.py multiscript-1m`)

Real name pairs from Wikidata (CC0): people by country of citizenship, with an English label and a label in the country's language (Arabic, Greek, Persian, Hebrew, Hindi, Japanese, Korean, Russian, Thai, Ukrainian, Chinese). After filtering (2-4 Latin words; native label in its own script; English names shared by two people dropped): 98,830 pairs, placed in random slots of the same 1M Faker population (name = English label; other fields synthetic). 11,000 queries (1,000 per language): the native label romanized by `unidecode`, with date of birth and gender each blank half the time and every other field blank. Added: multilingual-e5-small embeddings with the query read in its native script (no romanization), and trigram blocking at purge 1% and 3%.

Found after re-ranking (brute force on 500 queries, the rest on 2,000; exact scan on 1,000):

| Method | Brute force | IVF 5% / 20% probed |
|---|---|---|
| Exact field-match scan | **0.569** | |
| HDC raw-1024 | 0.530 | 0.090 / 0.230 |
| HDC sign-1024 | 0.370 | 0.027 / 0.123 |
| HDC sign-4096 | 0.534 | 0.038 / 0.209 |
| bge-small (romanized) | 0.322 | 0.255 / 0.278 |
| multilingual-e5-small (native script) | 0.454 | 0.160 / 0.271 |
| Word-token blocking | 0.215 (5 ms) | |
| Trigram blocking, purge 1% / 3% | 0.402 (8 ms) / **0.482 (10 ms)** | |

By language (exact scan / HDC raw brute force / multilingual e5 brute force / trigram blocking 3%): Greek 0.91 / 0.91 / 0.88 / 0.92; Russian 0.89 / 0.92 / 0.92 / 0.89; Chinese 0.88 / 0.86 / 0.18 / 0.79; Hindi 0.82 / 0.54 / 0.74 / 0.73; Ukrainian 0.75 / 0.70 / 0.77 / 0.68; Thai 0.60 / 0.35 / 0.22 / 0.52; Korean 0.49 / 0.45 / 0.10 / 0.37; Hebrew 0.34 / 0.40 / 0.42 / 0.17; Persian 0.26 / 0.33 / 0.39 / 0.13; Arabic 0.23 / 0.26 / 0.33 / 0.20; Japanese 0.11 / 0.16 / 0.22 / 0.06.

Reading:
- The bottleneck is romanization, not the search method. Every method is good on Greek, Russian and (except the embedding models) Chinese, and poor on Arabic, Persian, Hebrew (unidecode drops the vowels: "Youssef Fares" becomes "ywsf frs") and Japanese (kanji read as Chinese: "Kazuyoshi Nakamura" becomes "Zhong Cun Yi Yi").
- HDC searched exhaustively roughly ties the exact scan (0.530 vs 0.569) and is a few points above trigram blocking (0.482; the brute-force rows use 500 queries, so the gap is within about 2 standard errors), but it is unusable behind an index (0.09-0.23), and exhaustive search at 1M costs seconds per query in Lance (about 0.7 s even as an in-memory float32 scan) against 10 ms for trigram blocking.
- The multilingual model reading the native script is best on the abjad scripts (Arabic 0.33, Persian 0.39, Hebrew 0.42) but fails on Chinese, Korean and Thai (0.10-0.22): it does not map those scripts onto their Latin spellings.
- Verdict unchanged. Multi-script names are a transliteration problem (name-aware romanizers per script, or a model trained on name pairs), and an HDC encoding of romanized trigrams inherits the same failures.

Profiling with stax (`experiments/phase4/stax/`; WSL2): raw-sum brute-force latency is mostly Lance's float16 scan path, which reads float16 values one word at a time, recomputes reference norms each query and re-reads the table from disk; it runs at about 1 GB/s, 3x slower than an in-memory numpy scan (DBLP-Scholar 64k x 1024: Lance 134-165 ms, numpy 43 ms). Even at memory speed raw-sum HDC at 1M would take about 0.7 s per query, so the entity-resolution conclusions stand.

### 2026-12-05, follow-up: mostly numeric records (`er_prepare.py numeric-cover`)

Covertype (all 581,012 map cells; 10 numeric fields scaled to [0, 1], wilderness area, soil type). 10,000 queries copy a cell with Gaussian noise on every number (sd 0.5% of the field's 1-99% range; 2% made even the exact score near-useless, 0.38, because neighbouring cells are nearly identical), each number blanked with probability 0.15 or replaced by another cell's value with probability 0.05, and each category wrong or blank 10% of the time each. New baselines: the numbers themselves as a vector (z-scores, missing filled with the mean, plus one-hot categories; Lance L2), and numeric blocking on pairs of binned fields (10 bins over each field's 1-99% range, two grid offsets, all 45 field pairs; same weighting and purge thresholds as token blocking, the 3% threshold carried over from the heavy-corruption test, not tuned here).

| Method | Found after re-ranking | In top 100 | ms per query | Bytes per record |
|---|---|---|---|---|
| Exact field-match scan (1,000 q) | 0.629 | - | 153 | 0 |
| HDC raw-1024, brute force (500 q) | 0.626 | 0.934 | 1,700 | 2,048 |
| HDC raw-1024, IVF 5% / 20% | 0.642 / 0.643 | 0.932 / 0.933 | 29 / 99 | 2,048 |
| HDC sign-4096, brute force (500 q) | 0.620 | 0.904 | 312 | 512 |
| HDC sign-4096, IVF 5% / 20% | **0.641** / 0.643 | 0.901 / 0.905 | **4.5** / 8.6 | 512 |
| Numbers as z-scores, brute force / IVF 5% | 0.476 / 0.486 | 0.596 / 0.606 | 58 / 5.6 | 112 |
| Word-token blocking | 0.002 | 0.002 | 0.7 | 86 |
| Binned field-pair blocking, purge 1% / 3% | 0.550 / **0.731** | 0.693 / **0.961** | 3.6 / 12.5 | 720 |

Reading:
- This is HDC's best case. Its graded level encoding beats the numbers themselves by about 15 points (0.64 vs 0.49): a missing field simply contributes nothing and a gross error costs one field, where mean-filled z-scores are pulled away. And unlike text, numeric HDC records index well: IVF at 5% loses nothing.
- Sign-4096 behind IVF (0.641 at 4.5 ms, 512 B) beats binned blocking at the same latency (0.550 at 3.6 ms) and the exhaustive exact scan (0.629 at 153 ms).
- But binned field-pair blocking with a looser purge reaches 0.731 at 12.5 ms and 720 B, the best of every method, including the exact scan: its candidates exclude the near-identical neighbours that the coarse 32-level score confuses with the true cell. So HDC is a sound operating point on the recall/latency curve here, not a clear win.
- Untested, and could change the picture: a kNN baseline that skips missing fields instead of filling them (masked distance), more HDC levels than 32, other bin widths for blocking.

### 2026-12-05, follow-up: the three untested numeric factors (`experiments/phase4/numeric_followup.py`, output in `numeric_followup.out`)

Same data and the same 2,000 queries as above; every candidate list is re-ranked by the same 32-level field-match score. "Before" is the method's own first candidate; "after" is after re-ranking.

| Method | Before re-rank | Top 10 | In top 100 | After re-rank | ms per query | Bytes per record |
|---|---|---|---|---|---|---|
| Masked z-score kNN (query's present fields only) | 0.700 | 0.766 | 0.827 | 0.683 | 43 | 40 + 2 categories |
| Masked, each \|dz\| capped at 1 | 0.744 | 0.815 | 0.885 | 0.717 | 47 | same |
| Masked, cap 1, +1 per category mismatch | 0.751 | 0.843 | 0.931 | 0.712 | 51 | same |
| Masked, cap 0.5, +0.25 per category mismatch | **0.859** | **0.948** | 0.990 | 0.727 | 51 | same |
| Binned blocking, 5 bins, purge 1% / 3% | 0.069 / 0.147 | 0.176 / 0.381 | 0.270 / 0.548 | 0.214 / 0.428 | 1.8 / 4.7 | 720 |
| Binned blocking, 10 bins, purge 1% / 3% | 0.329 / 0.537 | 0.576 / 0.871 | 0.693 / 0.961 | 0.550 / 0.731 | 3.6 / 14.7 | 720 |
| Binned blocking, 20 bins, purge 1% / 3% | 0.774 / 0.799 | 0.970 / 0.980 | **0.996** / 0.999 | **0.755** / 0.753 | **6.7** / 10.7 | 720 |
| HDC sign-4096, 32 / 64 / 128 levels, IVF 5% | 0.532 / 0.597 / 0.617 | 0.807 / 0.820 / 0.823 | 0.904 / 0.906 / 0.901 | 0.636 / 0.668 / 0.675 | 4.7 / 4.5 / 6.0 | 512 |
| HDC raw-1024, 32 / 128 levels, IVF 5% | 0.601 / 0.686 | 0.851 / 0.864 | 0.933 / 0.928 | 0.641 / 0.687 | 33 / 36 | 2,048 |

The masked kNN is an exact single-threaded numpy scan of all 581k records (10 float32 z-scores each); a capped distance is not a metric a standard vector index supports, but at 10 dimensions an exact scan is about 23 MB per query.

Reading:
- All three factors move the comparison away from HDC. The numeric case is no longer a niche for it.
- Skipping missing fields was the big one. The masked kNN finds 0.683 after re-ranking against 0.486 when missing fields are mean-filled, already above every HDC setting. Capping each field's |z difference| so one wrong value cannot dominate, plus a small per-category cost, gives 0.859 as the method's own first answer, the best result in the test. The cap and cost were chosen from four settings fixed in advance, but the best was read off the test queries, so treat 0.859 as slightly optimistic.
- Narrower bins help blocking a lot: 20 bins at the 1% purge put the true cell in the candidates 99.6% of the time at 6.7 ms, and reach 0.755 after re-ranking, ahead of HDC at every setting.
- More HDC levels help a little (sign-4096: 0.636, 0.668, 0.675 at 32, 64, 128 levels; raw-1024: 0.641 to 0.687), but candidate recall stays at about 0.90-0.93 and HDC stays below both baselines.
- The re-ranker is now the bottleneck. The 32-level field-match score cannot separate the true cell from near-identical neighbours: with 99.9% of true cells among the candidates it still picks only about 0.75, and it lowers the capped kNN from 0.859 to 0.727. The earlier "exact ceiling" of 0.629 was a ceiling for that score, not for the task. Not tested: re-ranking blocking candidates with the capped masked distance, which would likely combine 6.7 ms with about 0.86.
- Verdict: for mostly numeric records, ship binned field-pair blocking (20 bins) or an exact masked, capped z-score scan; HDC has no remaining advantage here.

## 2026-12-14: HDC Labs' Lance-vs-Parquet post, checked independently (`experiments/phase4/lance_vs_parquet/`)

The post benchmarks 8,192-d float16 vectors for 119,988 wine reviews. The scripts are written from scratch; only the post's data file is read. `README.md` in that folder has the full table.
- Holds: Lance writes about 17x faster than Parquet at the same size, and random takes are 100x+ faster.
- Reverses: the vector-query claim. HNSW returning the vectors it already stores takes 45 ms per query, against 308–671 ms for Lance IVF_PQ. The 46% footprint figure compares lossy PQ codes with a full float16 copy.
- Mostly a baseline effect: the multi-hop Cypher gain. lance-csr is 2.8–5.7x faster than DuckDB reading Parquet files, but 0.7–1.5x against DuckDB with its tables in memory.
- The vectors are a random projection of a text embedding (384-d here, 768-d in the post), so they add no information. Their top 10 matches the embedding's 89.8% of the time. An HNSW index on the embedding is 110 MB and searches in 1.6 ms.
- The post measures storage and speed only; nothing in it depends on hyperdimensional computing. The author's 2026-12-15 reply conceded the vector-query and graph points; the README lists their new figures.
