# PurgedEpochKFold — chronological boundary audit (2026-12-13)

## Independent correctness and scaling check

A source-equivalent NumPy CPU audit compared the previous sorted-prefix overlap algorithm, the proposed one-sort boundary algorithm, and an independent dense interval-intersection oracle. It used randomized shuffled recordings (1–8), 2–8 folds, tied starts, nested/overlapping intervals and offsets near both int64 limits, without overflowing interval endpoints.

- 1,000 randomized input cases, 5,023 folds, 463,272 epoch/fold membership comparisons.
- All train and test index arrays agreed across all three algorithms.
- This isolates interval membership; it is not an execution of the full MOABB class (input parsing, class support checks, and public API integration are outside the local audit).

For 100,000 intervals and five folds, NumPy 2.3.5 CPU, nine alternating paired timings per recording count (median milliseconds; interval inputs already parsed):

| Recordings | Previous | Boundary | Speedup |
| ---: | ---: | ---: | ---: |
| 16 | 21.253 | 17.883 | 1.19x |
| 128 | 38.800 | 18.602 | 2.09x |
| 512 | 102.220 | 18.111 | 5.64x |

Each timed case first passed exact train/test equality. These synthetic, source-equivalent measurements exclude input parsing, are not native CI results, and do not guarantee a speedup on other recording distributions.

## Reproduction using the actual class

The existing `benchmarks/purged_epoch_kfold_scaling.py` script imports the checkout's implementation, checks exact fold equality, includes input parsing, and reports its own timings. Run separately at each recording count (the data generator and timing boundary differ from the independent audit above):

```bash
python benchmarks/purged_epoch_kfold_scaling.py --sizes 100000 --runs 16 --repeats 9
python benchmarks/purged_epoch_kfold_scaling.py --sizes 100000 --runs 128 --repeats 9
python benchmarks/purged_epoch_kfold_scaling.py --sizes 100000 --runs 512 --repeats 9
```

## Correctness and complexity

For a chronologically ordered held-out block, an earlier interval overlaps some held-out interval iff its stop is strictly greater than the first held-out start. A later interval overlaps iff its start is strictly less than the maximum held-out stop. The strict inequalities implement half-open intervals, including touching boundaries. Equal starts preserve stable ordering. One global lexicographic sort followed by fold boundary summaries and masks uses O(N log N + KN) time and O(N + RK) auxiliary memory, excluding materialized fold outputs (N epochs, R recordings, K folds).

This only addresses overlap of declared epoch extraction windows; it does not establish absence of continuous-signal preprocessing leakage.

## CI caveat

The most recent inspected PR head `971b817` has a failed Test workflow (run 49104841083). Python 3.13 with scikit-learn 1.10.0 reported 6,179 passed, 5 failed and 1,231 skipped. The failures are existing OAS grid-search and estimator repr-count tests in `test_evaluations.py`. The base commit's December 7 run passed under scikit-learn 1.9.1. Dependency drift is a plausible explanation, not a controlled same-version base comparison. The latest Link Check workflow also failed. No full green CI or maintainer approval is claimed.
