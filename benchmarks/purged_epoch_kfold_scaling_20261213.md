# PurgedEpochKFold scaling follow-up — 2026-12-13

A CPU-only source-equivalent benchmark compares the previous per-recording/per-fold split implementation with the new single-sort, fold-boundary purge implementation. Both use the same exact half-open overlap predicate and are required to produce identical train/test indices before timings are accepted.

## Local source-equivalent measurement

Environment: Python 3.13, NumPy 2.3.5, CPU backend, one pinned CPU core. Synthetic data uses 16 recordings, 5 folds, random integer sample starts, and interval lengths in [1, 512]. Each cell is the median of 15 alternating paired runs.

| Epochs | Previous implementation | New implementation | Speedup |
|---:|---:|---:|---:|
| 10,000 | 3.168 ms | 1.334 ms | 2.376x |
| 50,000 | 13.452 ms | 7.937 ms | 1.695x |
| 100,000 | 26.577 ms | 16.339 ms | 1.627x |
| 200,000 | 48.784 ms | 31.985 ms | 1.525x |

All four sizes produced identical train/test indices for all five folds. The measured advantage narrows as the dataset grows because the new algorithm still pays for one global lexicographic sort and materializes per-fold masks; the important result is that it avoids repeatedly sorting and searching the same recordings for each fold.

These timings are from source-equivalent local implementations, **not** from executing the added benchmark script inside the exact MOABB checkout. They are not CI timings and do not imply a universal speedup across machines or recording distributions.

## Reproduction in a MOABB checkout

Run:

```bash
python benchmarks/purged_epoch_kfold_scaling.py
```

The script imports the actual `PurgedEpochKFold` implementation from the checkout, runs the previous algorithm as a reference, asserts exact fold-index equality, and reports Python/NumPy versions plus paired timings. The default sizes are 10k, 50k, 100k, and 200k epochs.

## Correctness and complexity

- The old and new algorithms share the same exact half-open interval predicate.
- Per-recording chronological ordering is preserved, including equal-start stable ordering.
- Each fold's purge decision uses the first held-out start for earlier intervals and the maximum held-out stop for later intervals; this is sufficient because each train interval is constrained to one side of the chronological held-out block within its own recording.
- The implementation uses (O(N log N + K N)) time and (O(N + R K)) auxiliary memory for (N) epochs, (R) recordings and (K) folds; it does not materialize an (N 	imes N) overlap matrix.
- Randomized dense-oracle tests cover ties, nested intervals, multiple recordings, near-int64 coordinates, and exact touching boundaries.

## Current CI caveat

The 2026-12-13 full MOABB test job ran 6,179 tests successfully and 1,231 were skipped, but failed five existing evaluation tests under scikit-learn 1.10.0. The same base commit's 2026-12-07 test matrix passed with scikit-learn 1.9.1. The failures concern OAS grid-search behavior and estimator repr call counts in `tests/test_evaluations.py`; the new PurgedEpochKFold boundary tests passed. This is dependency-version drift outside the changed splitter files and should be independently triaged rather than hidden or attributed to this algorithm patch.
