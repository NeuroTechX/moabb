"""Check chronological boundary purging against direct interval intersection."""

import numpy as np
import pytest

from moabb.evaluations.splitters import PurgedEpochKFold


@pytest.mark.parametrize("shift", [-(2**63) + 200, 0, 2**63 - 400])
@pytest.mark.parametrize("n_splits", [2, 3, 5])
def test_chronological_boundary_purge_matches_dense_oracle(shift, n_splits):
    rng = np.random.default_rng(91824)
    groups = np.empty((73, 3), dtype=object)
    offset = 0
    for run, size in enumerate((19, 23, 31)):
        starts = np.sort(rng.integers(0, 100, size=size))
        lengths = rng.integers(1, 20, size=size)
        # Ties spanning a fold boundary and a long nested interval.
        starts[:8] = 0
        lengths[0] = 110
        for j in range(size):
            groups[offset + j] = (
                (run, "session", "run"),
                int(starts[j]) + shift,
                int(lengths[j]),
            )
        offset += size
    groups = groups[rng.permutation(len(groups))]
    # Independent reference: stable sorting of original indices per recording,
    # then compare every train/test pair using Python's exact integers.
    recordings = {}
    for i, (recording, _, _) in enumerate(groups):
        recordings.setdefault(recording, []).append(i)
    blocks = [
        np.array_split(sorted(indices, key=lambda i: groups[i, 1]), n_splits)
        for indices in recordings.values()
    ]
    actual = PurgedEpochKFold(n_splits).split(np.zeros(len(groups)), groups=groups)
    for fold in range(n_splits):
        expected_test = sorted(int(i) for block in blocks for i in block[fold])
        held_out = set(expected_test)
        expected_train = [
            i
            for i, (recording, start, length) in enumerate(groups)
            if i not in held_out
            and not any(
                recording == groups[j, 0]
                and start < groups[j, 1] + groups[j, 2]
                and groups[j, 1] < start + length
                for j in expected_test
            )
        ]
        if not expected_train:
            with pytest.raises(ValueError, match="entire train or test fold"):
                next(actual)
            return
        train, test = next(actual)
        np.testing.assert_array_equal(test, expected_test)
        np.testing.assert_array_equal(train, expected_train)
    with pytest.raises(StopIteration):
        next(actual)


def test_chronological_boundary_preserves_touching_windows():
    groups = np.array([["run", start, 10] for start in (30, 0, 20, 10)], dtype=object)
    folds = list(PurgedEpochKFold(2).split(np.zeros(4), groups=groups))
    np.testing.assert_array_equal(folds[0][0], [0, 2])
    np.testing.assert_array_equal(folds[0][1], [1, 3])
    np.testing.assert_array_equal(folds[1][0], [1, 3])
    np.testing.assert_array_equal(folds[1][1], [0, 2])
