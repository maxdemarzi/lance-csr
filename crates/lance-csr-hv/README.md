# lance-csr-hv

Private experiment (not published, not part of upstream `lance-csr`): a hypervector layer for entities stored in Lance
tables. It encodes records as role-bound sums of facts, searches them in two stages, and explains every match as an exact
sum of per-fact contributions. The full measurement record, with caveats, is in `HYPERVECTOR_PLAN.md` at the repository
root; this file is the short version.

## What is in the crate

| Module | What it does |
|---|---|
| `lib` (`Encoder`, `Bundle`, `Bipolar`, `Binary`) | MAP baseline: deterministic bipolar symbols, bind (multiply), unthresholded bundle (sum), permute (cyclic shift), cosine; packed binary variant (XOR/popcount, `from_signs` for real vectors) |
| `index::HvIndex` | Two-stage index over integer bundles: Hamming scan for `candidates`, exact cosine re-rank, `attribute` (per-fact contribution to the dot product), incremental `update` / `add_fact` / `remove` / `compact` |
| `cindex::ComplexIndex` | Same two-stage search for complex (FHRR / FPE) records, first stage = sign bits of `[re, im]` |
| `fpe::Fpe`, `CVec` | Fractional power encoding for numeric features: additive `record`, joint-kernel `joint` (random Fourier features of an RBF kernel), neighbourhood `mean` |
| `scaler::QuantileScaler` | Rank-to-normal feature scaler; use it before FPE on heavy-tailed features |
| `store` (feature `lance`) | `save` / `load` and `save_complex` / `load_complex`: bundle (or re/im) plus binary code columns in a Lance dataset |
| `examples/graph_demo` (feature `graph`) | Person and knows tables read by the lance-csr Cypher engine next to the hypervector columns in Lance |

Python bindings for `HvIndex`, `ComplexIndex`, `QuantileScaler` and the encoders live in `crates/lance-csr-hv-python` (a separate maturin package).

## Build and test

```sh
cargo test -p lance-csr-hv                       # default features
cargo test -p lance-csr-hv --features lance      # persistence
cargo run --release -p lance-csr-hv --features graph --example graph_demo
cargo clippy -p lance-csr-hv --all-targets -- -D warnings
```

`protoc` is needed for the `lance` and `graph` features. On Windows the lance-feature test binary is large; if the linker
runs out of disk or hits the PDB limit, build with `CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0` and a separate
`--target-dir`.

## What the measurements support (all single-machine, mostly synthetic or small public sets)

- Speed: the binary first stage plus exact re-rank is about 35x faster than an exact bundle scan at 200,000 records
  (11 to 18 ms vs about 400 ms per query, one thread) and about 41x for complex records at 100,000 (4 ms vs 168 ms), with no
  recall loss on planted synthetic queries and within 0.3 points on Abt-Buy. On 2 million real, clustered account vectors the
  nearest neighbour was always kept (recall 1.00 at K = 10 to 1000) but overlap with the exact top-10 was 0.46 at K = 10 and
  0.81 at K = 200, so use K of about 200 or more when the whole neighbour set matters. This is standard
  binary-quantization-plus-rescoring practice, not a new technique.
- Updates: one fact edit costs about 15 us at D=4096 (replace a record about 16 us, tombstone about 2 ns); adding one example
  to a class memory costs 1.4 to 2 us against 15 to 27 ms to refit logistic regression.
- Explanations: contributions sum exactly to the dot product and cost about 0.5 ms per pair, against 600 to 1,160 ms for leave-one-token-out
  occlusion of a dense model. In a deletion-curve test (150 Abt-Buy pairs, both scorers, random baseline) the exact attribution was 10.8x
  random under the hypervector model and 4.2x under the dense model, but a trivial lexical baseline (shared tokens ranked by IDF) was
  about as good (10.2x and 4.2x) and dense occlusion was best under the dense scorer: the benefit is exactness and cost, not a more
  faithful ranking than a simple baseline. (An earlier top-3-precision proxy that favoured exact-token methods overstated the gap.)
- Accuracy against baselines: IDF-weighted facts match TF-IDF-class retrieval, but a small dense model is 3 to 10 points ahead
  on product matching (Abt-Buy, WDC); on AMLworld accounts a rank-transformed FPE encoder with a linear head reaches about 85%
  of tuned boosting's average precision (0.246 vs 0.291 on HI-Small, 0.296 vs 0.391 at D=256 on 2 million accounts, i.e. 85% and 76%; 84 to 93% of untuned boosting); on Elliptic it ties tuned boosting on average precision (0.803 vs 0.796 to 0.797; a GraphSAGE baseline gets 0.799 and a GCN 0.704) but is
  behind on thresholded F1 (0.674 vs 0.751 to 0.761 at a validation-chosen threshold; 0.742 vs 0.788 after a Saerens-EM prior-shift
  correction, with equal oracle F1, so the gap is threshold transfer); on AMLworld pattern types directed VS-Graph-style encoding is the
  best method at 1 to 2 examples per class and behind the kernel baseline from 5.
- Not shown anywhere I tested: hypervectors beating a dense model or tuned boosting on accuracy.

## Known limits

- Synthetic data for the scale and AML results; the real-label evidence is Elliptic only (one temporal split).
- Multi-hop (MetaQA, oracle relation path): a pure hypervector graph memory is exact at 1 hop but loses precision with depth (3-hop F1 0.09 at
  D=1,024, 0.31 at 4,096, 0.59 at 16,384); exact traversal is perfect and cheaper. The design that works is a hypervector character-trigram
  entity linker feeding exact traversal (2-hop answer F1 0.66 to 0.75 at a 20% character error rate vs 0.11 for exact lookup). Predicting the
  relation path from question text is easy on templated questions but the hypervector classifier trails TF-IDF by 3 to 10 points on
  paraphrases.
- `search` is a brute-force Hamming pass. For complex records the Lance IVF_FLAT Hamming index is wired in through
  `store::build_hamming_index` and `store::hamming_candidates` (feed the ids to `ComplexIndex::rerank`); it reproduced its candidate
  quality from 5 probed partitions on 2 million codes and was 7.6x faster than the brute-force scan. `HvIndex` (integer bundles) has no
  Lance-index path. Memory holds full bundles for re-ranking and attribution.
- The binary copy loses the additive decomposition; explanations always come from the stored bundle.
- Several datasets used in the experiments have unverified licenses and are for internal use only (see `DATASETS.md`).
