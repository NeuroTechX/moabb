"""CPU scaling benchmark for PurgedEpochKFold's exact interval-purge algorithm.

Run from a MOABB checkout:
    python -m benchmarks.purged_epoch_kfold_scaling

The reference reproduces the previous per-recording/per-fold implementation.
Both paths use the same exact half-open interval overlap predicate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from moabb.evaluations.splitters import PurgedEpochKFold


def _overlap_mask(train_start, train_stop, test_start, test_stop):
    """Exact half-open intersection in O((N+M) log M), linear memory."""
    if not len(train_start) or not len(test_start):
        return np.zeros(len(train_start), dtype=bool)
    order = np.argsort(test_start, kind="stable")
    sorted_starts = test_start[order]
    max_stop = np.maximum.accumulate(test_stop[order])
    before = np.searchsorted(sorted_starts, train_stop, side="left")
    overlaps = before > 0
    overlaps[overlaps] = max_stop[before[overlaps] - 1] > train_start[overlaps]
    return overlaps


def reference_split(groups: np.ndarray, n_splits: int):
    """Previous implementation: split and sort each recording for each fold."""
    n_samples = len(groups)
    runs, starts, lengths = PurgedEpochKFold._parse_groups(groups, n_samples)
    stops = starts + lengths
    run_blocks = []
    for run in dict.fromkeys(runs.tolist()):
        indices = np.flatnonzero(runs == run)
        chronological = indices[np.argsort(starts[indices], kind="stable")]
        run_blocks.append((run, np.array_split(chronological, n_splits)))

    outputs = []
    for fold in range(n_splits):
        test = np.sort(np.concatenate([blocks[fold] for _, blocks in run_blocks]))
        testing = np.zeros(n_samples, dtype=bool)
        testing[test] = True
        purged = np.zeros(n_samples, dtype=bool)
        for _, blocks in run_blocks:
            local_test = blocks[fold]
            local_train = np.concatenate(
                [blocks[b] for b in range(n_splits) if b != fold]
            )
            purged[
                local_train[
                    _overlap_mask(
                        starts[local_train],
                        stops[local_train],
                        starts[local_test],
                        stops[local_test],
                    )
                ]
            ] = True
        train = np.flatnonzero(~testing & ~purged)
        outputs.append((train, test))
    return outputs


def make_groups(n_samples: int, n_runs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    runs = np.arange(n_samples, dtype=np.int64) % n_runs
    rng.shuffle(runs)
    starts = rng.integers(
        0, max(100, n_samples // n_runs * 5), size=n_samples, dtype=np.int64
    )
    lengths = rng.integers(1, 512, size=n_samples, dtype=np.int64)
    return np.column_stack((runs, starts, lengths))


def time_once(fn) -> float:
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1000


def benchmark_size(
    n_samples: int, n_runs: int, n_splits: int, repeats: int, seed: int
) -> dict:
    groups = make_groups(n_samples, n_runs, seed)
    X = np.empty(n_samples, dtype=np.uint8)

    def reference():
        return reference_split(groups, n_splits)

    def optimized():
        return list(PurgedEpochKFold(n_splits).split(X, groups=groups))

    expected = reference()
    actual = optimized()
    if len(expected) != len(actual):
        raise AssertionError("Fold count differs.")
    for fold, (left, right) in enumerate(zip(expected, actual)):
        for side, a, b in zip(("train", "test"), left, right):
            if not np.array_equal(a, b):
                raise AssertionError(f"Fold {fold} {side} indices differ.")

    reference()
    optimized()
    timings = [[], []]
    functions = (reference, optimized)
    for i in range(repeats):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        for index in order:
            timings[index].append(time_once(functions[index]))

    reference_ms = statistics.median(timings[0])
    optimized_ms = statistics.median(timings[1])
    return {
        "n_samples": n_samples,
        "n_runs": n_runs,
        "n_splits": n_splits,
        "repeats": repeats,
        "reference_ms": reference_ms,
        "optimized_ms": optimized_ms,
        "speedup": reference_ms / optimized_ms,
        "exact_fold_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[10_000, 50_000, 100_000, 200_000]
    )
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    result = {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "backend": "CPU / NumPy",
        "results": [
            benchmark_size(n, args.runs, args.splits, args.repeats, args.seed + i)
            for i, n in enumerate(args.sizes)
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
