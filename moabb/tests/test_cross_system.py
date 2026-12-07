"""Tests for the cross-system transfer classifiers.

The synthetic data here are covariance matrices on a five-channel union,
recorded by three devices with different montages. Each subject carries a
strong random shift of its covariance distribution, so a classifier that
ignores the subject fails on some held-out subjects while the recentred one
recovers the class signal. No dataset is downloaded.
"""

import numpy as np
import pytest
from pyriemann.geometry.mean import mean_riemann

from moabb.pipelines.cross_system import (
    MDMM,
    RecentredMDMM,
    TranscendedMDM,
    match_statistics_covariances,
    recenter_covariances,
    transcend_covariances,
)


MASKS = {
    "A": np.array([True, True, True, True, False]),
    "B": np.array([True, True, False, True, True]),
    "C": np.array([False, True, True, True, True]),
}


def _spd(rng, n, scale=1.0):
    a = rng.normal(size=(n, n)) * scale
    return a @ a.T + np.eye(n) * 0.5


def _make_trials(rng, subject, device, n_per_class=25):
    """Trials of one subject on one device, with a subject shift."""
    mask = MASKS[device]
    idx = np.flatnonzero(mask)
    shift = _spd(rng, len(idx), scale=3.0)
    shift_root = np.linalg.cholesky(shift)
    X, y = [], []
    for k in range(2):
        proto = np.eye(5)
        proto[1, 1] += 0.35 if k == 0 else -0.2
        proto[3, 3] += -0.2 if k == 0 else 0.35
        proto[1, 3] = proto[3, 1] = 0.15 if k == 0 else -0.15
        block_proto = proto[np.ix_(idx, idx)]
        for _ in range(n_per_class):
            noise = _spd(rng, len(idx), scale=0.4)
            block = shift_root @ block_proto @ shift_root.T + noise * 0.3
            cov = np.zeros((5, 5))
            cov[np.ix_(idx, idx)] = block
            X.append(cov)
            y.append(k)
    return np.array(X), np.array(y)


def _make_benchmark():
    """Train on devices A and B, test on unseen subjects on device C."""
    rng = np.random.default_rng(7)
    X_train, y_train, devices, subjects = [], [], [], []
    for subject, device in [(1, "A"), (2, "B"), (5, "A"), (6, "B")]:
        X, y = _make_trials(rng, subject, device)
        X_train.append(X)
        y_train.append(y)
        devices += [device] * len(y)
        subjects += [subject] * len(y)
    X_test, y_test, test_subjects = [], [], []
    for subject in (3, 4):
        X, y = _make_trials(rng, subject, "C")
        X_test.append(X)
        y_test.append(y)
        test_subjects += [subject] * len(y)
    return (
        np.concatenate(X_train),
        np.concatenate(y_train),
        np.array(devices),
        np.array(subjects),
        np.concatenate(X_test),
        np.concatenate(y_test),
        np.array(test_subjects),
    )


def _accuracy_per_subject(clf, X, y, subjects):
    return [
        (clf.predict(X[subjects == s]) == y[subjects == s]).mean()
        for s in sorted(set(subjects))
    ]


def test_recenter_covariances_mean_is_identity():
    X, _, devices, subjects, _, _, _ = _make_benchmark()
    masks = [MASKS[d] for d in devices]
    recentered = recenter_covariances(X, masks, subjects)
    assert recentered.shape == X.shape
    assert np.isfinite(recentered).all()
    for subject in sorted(set(subjects)):
        rows = subjects == subject
        device = devices[int(np.flatnonzero(rows)[0])]
        idx = np.flatnonzero(MASKS[device])
        blocks = recentered[rows][:, idx][:, :, idx]
        np.testing.assert_allclose(mean_riemann(blocks), np.eye(len(idx)), atol=1e-6)


def test_mdmm_fit_predict():
    X, y, devices, _, X_test, y_test, test_subjects = _make_benchmark()
    clf = MDMM(masks=MASKS).fit(X, y, device=devices)
    assert clf.predict(X_test[test_subjects == 3]).shape == (50,)
    assert set(np.unique(clf.predict(X_test))) <= {0, 1}


def test_mdmm_requires_device():
    X, y, _, _, _, _, _ = _make_benchmark()
    with pytest.raises(ValueError, match="device"):
        MDMM(masks=MASKS).fit(X, y)


def test_recentred_mdmm_requires_device_and_subject():
    X, y, devices, subjects, _, _, _ = _make_benchmark()
    with pytest.raises(ValueError, match="device"):
        RecentredMDMM(masks=MASKS).fit(X, y, subject=subjects)
    with pytest.raises(ValueError, match="subject"):
        RecentredMDMM(masks=MASKS).fit(X, y, device=devices)


def test_recentred_mdmm_beats_mdmm_under_subject_shift():
    X, y, devices, subjects, X_test, y_test, test_subjects = _make_benchmark()
    mdmm = MDMM(masks=MASKS).fit(X, y, device=devices)
    recentred = RecentredMDMM(masks=MASKS).fit(X, y, device=devices, subject=subjects)
    mdmm_acc = np.mean(_accuracy_per_subject(mdmm, X_test, y_test, test_subjects))
    recentred_acc = np.mean(
        _accuracy_per_subject(recentred, X_test, y_test, test_subjects)
    )
    assert recentred_acc >= 0.9
    assert recentred_acc > mdmm_acc


def test_transcend_covariances_is_isometric_and_spd():
    from pyriemann.geometry.distance import distance_riemann

    rng = np.random.default_rng(3)
    # Two trials of the same system: distances must be preserved exactly.
    blocks = np.stack([_spd(rng, 4) for _ in range(2)])
    covs = np.zeros((2, 5, 5))
    idx = np.flatnonzero(MASKS["A"])
    covs[:, idx[:, None], idx] = blocks
    transcended = transcend_covariances(covs, [MASKS["A"]] * 2)
    assert transcended.shape == covs.shape
    assert np.isfinite(transcended).all()
    for matrix, block in zip(transcended, blocks):
        assert np.linalg.eigvalsh(matrix).min() > 0
        # The recorded block is untouched, the missing channel is the identity.
        np.testing.assert_allclose(matrix[np.ix_(idx, idx)], block, atol=0)
        assert matrix[4, 4] == 1.0
    d_before = distance_riemann(blocks[0][None], blocks[1][None])[0]
    d_after = distance_riemann(transcended[0][None], transcended[1][None])[0]
    np.testing.assert_allclose(d_after, d_before, atol=1e-10)
    # Trials of different systems still land in one SPD space.
    X, _, devices, _, _, _, _ = _make_benchmark()
    first_a = int(np.flatnonzero(devices == "A")[0])
    first_b = int(np.flatnonzero(devices == "B")[0])
    mixed = transcend_covariances(X[[first_a, first_b]], [MASKS["A"], MASKS["B"]])
    assert np.isfinite(mixed).all()
    assert all(np.linalg.eigvalsh(matrix).min() > 0 for matrix in mixed)
    assert np.isfinite(distance_riemann(mixed[0][None], mixed[1][None])[0])


def test_match_statistics_covariances_mean_identity_dispersion_one():
    from pyriemann.geometry.distance import distance_riemann

    X, _, devices, subjects, _, _, _ = _make_benchmark()
    masks = [MASKS[d] for d in devices]
    transcended = transcend_covariances(X, masks)
    matched = match_statistics_covariances(transcended, subjects)
    assert matched.shape == transcended.shape
    assert np.isfinite(matched).all()
    for subject in sorted(set(subjects)):
        rows = subjects == subject
        blocks = matched[rows]
        np.testing.assert_allclose(mean_riemann(blocks), np.eye(5), atol=1e-6)
        squared = distance_riemann(blocks, np.eye(5)[None], squared=True)
        np.testing.assert_allclose(np.sqrt(squared.mean()), 1.0, atol=1e-6)


def test_transcended_mdm_requires_device():
    X, y, _, _, _, _, _ = _make_benchmark()
    with pytest.raises(ValueError, match="device"):
        TranscendedMDM(masks=MASKS).fit(X, y)


def test_transcended_mdm_fit_predict_without_subject():
    X, y, devices, _, X_test, y_test, test_subjects = _make_benchmark()
    clf = TranscendedMDM(masks=MASKS).fit(X, y, device=devices)
    assert clf.predict(X_test[test_subjects == 3]).shape == (50,)
    assert set(np.unique(clf.predict(X_test))) <= {0, 1}


def test_transcended_mdm_beats_mdmm_under_subject_shift():
    X, y, devices, subjects, X_test, y_test, test_subjects = _make_benchmark()
    mdmm = MDMM(masks=MASKS).fit(X, y, device=devices)
    transcended = TranscendedMDM(masks=MASKS).fit(X, y, device=devices, subject=subjects)
    mdmm_acc = np.mean(_accuracy_per_subject(mdmm, X_test, y_test, test_subjects))
    transcended_acc = np.mean(
        _accuracy_per_subject(transcended, X_test, y_test, test_subjects)
    )
    assert transcended_acc >= 0.9
    assert transcended_acc > mdmm_acc
