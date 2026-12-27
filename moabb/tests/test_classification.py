import unittest

import mne
import numpy as np
import pytest
from pyriemann.estimation import Covariances
from sklearn.base import is_classifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import NotFittedError, check_is_fitted

import moabb.pipelines
from moabb.datasets.fake import FakeDataset
from moabb.paradigms import SSVEP
from moabb.pipelines import (
    SSVEP_CCA,
    SSVEP_MSI,
    SSVEP_SSCOR,
    SSVEP_TDCA,
    SSVEP_TRCA,
    SSVEP_TRCA_R,
    SSVEP_eCCA,
    SSVEP_itCCA,
    SSVEP_MsetCCA,
)
from moabb.pipelines.csp import TRCSP
from moabb.pipelines.features import (
    FM,
    AugmentedDataset,
    Convert_Epoch_Array,
    ExtendedSSVEPSignal,
    LogVariance,
    Resampler_Epoch,
    StandardScaler_Epoch,
)
from moabb.pipelines.utils import FilterBank, filterbank


@pytest.mark.parametrize("metric", ["euclid", "riemann", "logeuclid"])
@pytest.mark.parametrize("nfilter", [1, 2, 3])
def test_trcsp_fit_transform(metric, nfilter):
    rng = np.random.default_rng(42)
    A = rng.standard_normal((8, 4, 4))
    X = A @ A.transpose(0, 2, 1) + np.eye(4)
    y = np.repeat([0, 1], 4)
    transformed = TRCSP(nfilter=nfilter, metric=metric).fit_transform(X, y)
    assert transformed.shape == (8, nfilter)
    assert np.isfinite(transformed).all()


def test_trcsp_odd_filter_selects_stronger_eigenvalue_and_validates():
    # Diagonal covariances: class 0 has ratio 10:1 on ch0, class 1 has ratio 3:1 on ch1.
    cov0 = np.diag([10.0, 1.0, 1.0])
    cov1 = np.diag([1.0, 3.0, 1.0])
    X = np.array([cov0, cov0, cov1, cov1])
    y = np.array([0, 0, 1, 1])
    trcsp = TRCSP(nfilter=1, metric="euclid").fit(X, y)
    assert trcsp.filters_.shape == (1, 3)
    # The single filter must select channel 0 (stronger class-0 ratio 10 vs 3).
    assert np.argmax(np.abs(trcsp.filters_[0])) == 0
    for bad in (0, -1, True, 1.5, 7):
        with pytest.raises(ValueError):
            TRCSP(nfilter=bad, metric="euclid").fit(X, y)


@pytest.mark.parametrize("method", ["riemann", "logeuclid"])
def test_trca_riemannian_covariance_mean(method):
    X = np.random.default_rng(42).standard_normal((5, 3, 100))
    S, Q = SSVEP_TRCA(method=method)._Q_S_estim_riemann(X)
    assert S.shape == Q.shape == (3, 3)
    assert np.isfinite(S).all()
    np.testing.assert_allclose(S, S.T, atol=1e-12)
    assert (np.linalg.eigvalsh(S) > 0).all()


def _trca_reference_S(X):
    n_trials, n_channels, _ = X.shape
    S = np.zeros((n_channels, n_channels))
    for i in range(n_trials - 1):
        for j in range(i + 1, n_trials):
            cov = np.cov(np.concatenate((X[i], X[j]), axis=0), bias=True)
            S += cov[:n_channels, n_channels:] + cov[n_channels:, :n_channels]
    return S


@pytest.mark.parametrize("samples, error", [(10, "padlen"), (256, "NaN")])
def test_filterbank_rejects_unusable_trials(samples, error):
    trials = np.ones((2, 3, samples))
    if samples == 256:
        trials[0, :, 128] = np.nan
    with pytest.raises(ValueError, match=error):
        filterbank(trials, 256, 0, [13, 17, 21])
    if samples == 256:
        trials[0, :, 128] = np.inf
        with pytest.raises(ValueError, match=error):
            filterbank(trials, 256, 0, [13, 17, 21])
        with pytest.raises(ValueError, match="idx_fb"):
            filterbank(np.ones((2, 3, 256)), 256, -1, [13, 17, 21])


def test_trca_q_s_estim_does_not_modify_input():
    X = np.random.default_rng(0).standard_normal((4, 3, 50)) + 5.0
    X_before = X.copy()
    SSVEP_TRCA()._Q_S_estim(X)
    np.testing.assert_array_equal(X, X_before)


def test_trca_q_s_estim_matches_reference():
    # A channel-wise offset that varies over time must not be removed
    # across channels: S is the sum of inter-trial covariances.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 3, 50))
    S, Q = SSVEP_TRCA()._Q_S_estim(X.copy())
    np.testing.assert_allclose(S, _trca_reference_S(X), atol=1e-10)
    # Q is the covariance of all trials concatenated in time
    Q_ref = np.cov(np.concatenate(list(X), axis=1), bias=True)
    np.testing.assert_allclose(Q, Q_ref, atol=1e-10)


@pytest.mark.parametrize("estimator", ["lwf", "oas"])
@pytest.mark.parametrize("shape", [(5, 3, 23), (4, 7, 3), (1, 3, 19), (4, 1, 17)])
def test_trca_shrinkage_matches_individual_trial_pairs(estimator, shape):
    n_trials, n_channels, n_samples = shape
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_trials, n_channels, 2 * n_samples))[:, :, ::2]
    X += X[:, :1] + rng.standard_normal((n_trials, n_channels, 1))
    S, Q = SSVEP_TRCA(estimator=estimator)._Q_S_estim(X[0] if n_trials == 1 else X)

    # Apply the existing TRCA weights to one full covariance matrix per pair.
    expected = np.zeros((n_channels, n_channels))
    centered = X - X.mean(axis=-1, keepdims=True)
    for i in range(n_trials):
        for j in range(i):
            pair = np.concatenate([centered[i], centered[j]])
            if n_channels == 1:
                expected += 2 * pair.var()
                continue
            cov = pair @ pair.T / n_samples
            p = len(cov)
            trace_squared = np.trace(cov) ** 2
            norm_squared = np.sum(cov**2)
            den = norm_squared - trace_squared / p
            if estimator == "oas":
                num = (1 - 2 / p) * norm_squared + trace_squared
                den *= (n_samples + 1 - 2 / p) * (p - 1)
                shrink = min(num / den, 1.0) if den else 1.0
            else:
                energy = np.sum(pair**2, axis=0)
                num = (np.mean(energy**2) - n_samples * norm_squared) / n_samples**2
                shrink = np.clip(num / den, 0.0, 1.0) if den else 0.0
            expected += (1 - shrink) * (
                cov[:n_channels, n_channels:] + cov[n_channels:, :n_channels]
            )

    pooled = X.transpose(1, 0, 2).reshape(1, n_channels, -1)
    np.testing.assert_allclose(S, expected, atol=1e-12)
    np.testing.assert_allclose(
        Q, Covariances(estimator=estimator).fit_transform(pooled).squeeze(), atol=1e-12
    )


@pytest.fixture(scope="module")
def ssvep_epochs_data():
    dataset = FakeDataset(
        n_sessions=1,
        n_runs=1,
        n_subjects=1,
        paradigm="ssvep",
        event_list=("13", "17", "21"),
        sfreq=256,
    )
    paradigm = SSVEP(n_classes=3)
    X, y, _ = paradigm.get_data(dataset, return_epochs=True)
    return X, np.asarray(y), paradigm.used_events(dataset)


def test_fbcca_weights_raw_correlations(ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    X = X.copy().crop(tmax=2)
    trial = np.random.default_rng(14).standard_normal((1, 3, 513))
    clf = SSVEP_CCA(n_fbands=3).fit(X, y)
    # From cosines of the smallest SciPy subspace angles. Band 1 picks
    # 13 Hz and equal weights pick 21 Hz.
    assert clf.predict(trial) == ["17"]
    np.testing.assert_allclose(
        clf.predict_proba(trial), [[0.17694789, 0.82305211, 0]], atol=1e-7
    )


@pytest.mark.parametrize("count", [0, True, 1.5, 4])
def test_fbcca_invalid_band_count(ssvep_epochs_data, count):
    X, y, _ = ssvep_epochs_data
    with pytest.raises(ValueError, match="n_fbands"):
        SSVEP_CCA(n_fbands=count).fit(X, y)


@pytest.mark.parametrize("freq", [13, 128])
def test_fbcca_distinct_frequencies(ssvep_epochs_data, freq):
    X, y, _ = ssvep_epochs_data
    with pytest.raises(ValueError, match="distinct"):
        SSVEP_CCA(n_fbands=3, freq_map={"13": 13, "17": freq, "21": 21}).fit(X, y)


def _build_ssvep_classifier(name):
    if name == "SSVEP_CCA":
        return SSVEP_CCA(n_harmonics=3)
    if name == "SSVEP_MsetCCA":
        return SSVEP_MsetCCA(n_filters=2)
    if name == "SSVEP_itCCA":
        return SSVEP_itCCA()
    if name == "SSVEP_eCCA":
        return SSVEP_eCCA(n_harmonics=3)
    raise ValueError(f"Unknown classifier {name}")


_CCA_STYLE_CLASSIFIERS = ("SSVEP_CCA", "SSVEP_MsetCCA", "SSVEP_itCCA", "SSVEP_eCCA")

_EXPECTED_FIT_ATTRIBUTES = {
    "SSVEP_CCA": ["classes_", "one_hot_", "slen_", "freqs_", "le_"],
    "SSVEP_MsetCCA": ["classes_", "one_hot_", "Ym", "freqs_", "le_"],
    "SSVEP_itCCA": ["classes_", "one_hot_", "templates_", "freqs_", "le_"],
    "SSVEP_eCCA": ["classes_", "one_hot_", "slen_", "freqs_", "le_", "templates_", "Yf"],
}


@pytest.mark.parametrize("clf_cls", [SSVEP_CCA, SSVEP_eCCA])
def test_cca_duplicate_channel_order(clf_cls):
    X, y = _correlated_noise_ssvep(9, 1e-6, seed=1)
    X_3 = X.copy().pick(X.ch_names[:3])
    data = X_3.get_data()
    # Fit on 3 channels where channel 0 and 1 are identical copies.
    X_dup_a = mne.EpochsArray(
        data[:, [0, 0, 1]], X_3.info.copy(), events=X_3.events, event_id=X_3.event_id
    )
    X_dup_b = mne.EpochsArray(
        data[:, [0, 1, 0]], X_3.info.copy(), events=X_3.events, event_id=X_3.event_id
    )
    clf_a = clf_cls(n_harmonics=2).fit(X_dup_a, y)
    clf_b = clf_cls(n_harmonics=2).fit(X_dup_b, y)
    trial = np.random.default_rng(1).normal(size=(1, 2, 128))
    # Mixed scales must not drop the smaller independent channel either.
    scaled = np.stack([trial[0, 0] * 1e6, trial[0, 1] * 1e-6])[None]
    for sample in (trial, scaled):
        np.testing.assert_allclose(
            clf_a.predict_proba(sample[:, [0, 0, 1]]),
            clf_b.predict_proba(sample[:, [0, 1, 0]]),
            atol=1e-10,
        )


@pytest.mark.parametrize("clf_name", _CCA_STYLE_CLASSIFIERS)
def test_ssvep_cca_style_fit_attributes(clf_name, ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    clf = _build_ssvep_classifier(clf_name).fit(X, y)
    check_is_fitted(clf, attributes=_EXPECTED_FIT_ATTRIBUTES[clf_name])


@pytest.mark.parametrize("clf_name", _CCA_STYLE_CLASSIFIERS)
def test_ssvep_cca_style_predict_contract(clf_name, ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    clf = _build_ssvep_classifier(clf_name).fit(X, y)
    y_pred = np.asarray(clf.predict(X))
    assert len(y_pred) == len(X)
    assert set(y_pred).issubset(set(clf.classes_))


@pytest.mark.parametrize("clf_name", _CCA_STYLE_CLASSIFIERS)
def test_ssvep_cca_style_predict_proba_contract(clf_name, ssvep_epochs_data):
    X, y, freqs = ssvep_epochs_data
    clf = _build_ssvep_classifier(clf_name).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape[0] == len(X)
    assert proba.shape[1] == len(freqs)

    y_pred = np.asarray(clf.predict(X))
    y_from_proba = clf.classes_[np.argmax(proba, axis=1)]
    assert np.array_equal(y_pred, y_from_proba)


@pytest.mark.parametrize("clf_name", _CCA_STYLE_CLASSIFIERS)
def test_ssvep_cca_style_raises_when_not_fitted(clf_name, ssvep_epochs_data):
    X, _, _ = ssvep_epochs_data
    clf = _build_ssvep_classifier(clf_name)
    with pytest.raises(NotFittedError):
        clf.predict(X)
    with pytest.raises(NotFittedError):
        clf.predict_proba(X)


def test_cca_trigger_labels_use_frequency_names(ssvep_epochs_data):
    X, _, _ = ssvep_epochs_data
    X = X.copy()
    X.events[:, -1] += 1
    X.event_id = {"13": 2, "17": 3, "21": 4}
    clf = SSVEP_CCA().fit(X, X.events[:, -1])
    assert clf.class_freqs_ == {2: 13, 3: 17, 4: 21}
    X.event_id = {"2": 2, "3": 3, "4": 4}
    with pytest.raises(ValueError, match="trigger codes"):
        SSVEP_CCA().fit(X, X.events[:, -1])


@pytest.mark.parametrize("clf_name", ("SSVEP_CCA", "SSVEP_eCCA"))
@pytest.mark.parametrize("events", [None, ["2", "3", "4"], ["left", "right", "up"]])
def test_ssvep_cca_frequency_mapping_required_for_encoded_labels(
    clf_name, ssvep_epochs_data, events
):
    X, y, _ = ssvep_epochs_data
    if events:
        X = X.copy()
        X.events[:, -1] += 1
        X.event_id = dict(zip(events, np.unique(X.events[:, -1])))
    y_encoded = LabelEncoder().fit_transform(y)
    clf = _build_ssvep_classifier(clf_name)
    with pytest.raises(ValueError):
        clf.fit(X, y_encoded)


@pytest.mark.parametrize("clf_name", ("SSVEP_CCA", "SSVEP_eCCA"))
def test_ssvep_cca_frequency_mapping_override_for_encoded_labels(
    clf_name, ssvep_epochs_data
):
    X, y, _ = ssvep_epochs_data
    y_encoded = LabelEncoder().fit_transform(y)
    freq_map = {0: 13.0, 1: 17.0, 2: 21.0}
    if clf_name == "SSVEP_CCA":
        clf = SSVEP_CCA(n_harmonics=3, freq_map=freq_map)
    else:
        clf = SSVEP_eCCA(n_harmonics=3, freq_map=freq_map)
    clf.fit(X, y_encoded)
    inferred_freqs = set(np.round(list(clf.class_freqs_.values()), 8))
    assert inferred_freqs == {13.0, 17.0, 21.0}
    y_pred = np.asarray(clf.predict(X))
    assert set(y_pred).issubset(set(clf.classes_))


def test_msi_counts_independent_synchronized_components(ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    clf = SSVEP_MSI(n_harmonics=1).fit(X.copy().crop(tmax=X.times[0] + 255 / 256), y)
    t = 2 * np.pi * np.arange(256) / 256
    # One matched direction at 13 Hz, two at 17 Hz, none at 21 Hz.
    trial = np.array([np.sin(13 * t), np.sin(13 * t), np.sin(17 * t), np.cos(17 * t)])
    np.testing.assert_allclose(
        clf.predict_proba(trial[None]), [[1 / 3, 2 / 3, 0]], atol=1e-9
    )
    assert clf.predict(trial[None]) == ["17"]


def test_ssvep_ecca_template_filter_reaches_canonical_correlation(ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    X = X.copy().load_data()
    X._data *= np.geomspace(1, 100, X._data.shape[1])[:, None]  # unequal channels
    clf = SSVEP_eCCA(n_harmonics=3).fit(X, y)
    for label in clf.classes_:
        template = clf.templates_[label].T
        Q_x, Q_y = (
            np.linalg.qr(M - M.mean(axis=0))[0] for M in (template, clf.Yf[label].T)
        )
        expected = np.linalg.norm(Q_x.T @ Q_y, ord=2)
        filtered = (template @ clf.w_template_[label]).ravel()
        filtered -= filtered.mean()
        r = np.linalg.norm(Q_y.T @ filtered) / np.linalg.norm(filtered)
        np.testing.assert_allclose(r, expected, rtol=0.01)


class TestSSVEP_TRCA(unittest.TestCase):
    def setUp(self):
        # Use moabb generated dataset for test with SSVEP frequencies as event names
        # and a higher sampling rate for proper filter design
        dataset = FakeDataset(
            n_sessions=1,
            n_runs=1,
            n_subjects=1,
            paradigm="ssvep",
            event_list=("13", "17", "21"),  # SSVEP frequencies in Hz
            sfreq=256,  # Higher sampling rate for filterbank
        )
        self.n_classes = 3
        paradigm = SSVEP(n_classes=self.n_classes)
        X, y, _ = paradigm.get_data(dataset, return_epochs=True)
        self.freqs = paradigm.used_events(dataset)
        self.n_fbands = 3
        self.X = X
        self.y = y
        self.clf = SSVEP_TRCA(n_fbands=self.n_fbands)

    def test_fit(self):
        for method in ["original", "riemann", "logeuclid"]:
            for estimator in ["scm", "lwf", "oas"]:
                self.clf = SSVEP_TRCA(
                    n_fbands=self.n_fbands, method=method, estimator=estimator
                )
                self.clf.fit(self.X, self.y)
                self.assertTrue(hasattr(self.clf, "freqs_"))
                self.assertTrue(hasattr(self.clf, "peaks_"))
                self.assertTrue(hasattr(self.clf, "classes_"))
                self.assertTrue(hasattr(self.clf, "n_classes"))
                self.assertTrue(hasattr(self.clf, "le_"))
                self.assertTrue(hasattr(self.clf, "one_hot_"))
                self.assertTrue(hasattr(self.clf, "one_inv_"))
                self.assertTrue(hasattr(self.clf, "sfreq_"))

    def test_predict(self):
        self.clf.fit(self.X, self.y)
        y_pred = self.clf.predict(self.X)
        self.assertEqual(len(y_pred), len(self.X))

    def test_predict_proba(self):
        self.clf.fit(self.X, self.y)
        P = self.clf.predict_proba(self.X)
        self.assertEqual(P.shape[0], len(self.X))
        self.assertEqual(P.shape[1], self.n_classes)

    def test_fit_predict_is_fitted(self):
        # Test that predict raises NotFittedError before fit
        self.assertRaises(NotFittedError, self.clf.predict, self.X)
        self.assertRaises(NotFittedError, self.clf.predict_proba, self.X)
        # Note: fit() testing is done in test_fit() which is xfail due to filterbank issues


def test_trca_r_reference_projection():
    from scipy.linalg import eigh

    X, y = _correlated_noise_ssvep(12, 1e-6, seed=1)
    clf = SSVEP_TRCA_R(n_fbands=1, n_harmonics=1).fit(X, y)
    trials = filterbank(X.get_data(copy=False), 128, 0, [9, 11, 13])
    for k, label in enumerate(clf.classes_):
        phase = 2 * np.pi * float(label) * X.times
        reference = np.array([np.sin(phase), np.cos(phase)])
        projection = np.linalg.pinv(reference) @ reference
        group = trials[y == label]
        group -= group.mean(axis=-1, keepdims=True)
        projected = group.sum(axis=0) @ projection
        _, filters = eigh(projected @ projected.T, sum(x @ x.T for x in group))
        np.testing.assert_allclose(
            abs(clf.weights_[0, k]), abs(filters[:, -1]), rtol=1e-6
        )


def test_trca_r_silent_class():
    X, y = _correlated_noise_ssvep(12, 1e-6, seed=1)
    X = _epochs_with(X, lambda data: data * (y != "11")[:, None, None])
    clf = SSVEP_TRCA_R(n_fbands=1).fit(X, y)
    assert "11" not in clf.predict(X[y != "11"])


def test_trca_r_freq_map_and_compat_warning():
    X, y = _correlated_noise_ssvep(9, 1e-6, seed=1)
    y_enc = LabelEncoder().fit_transform(y)
    freq_map = {i: float(f) for i, f in enumerate(sorted(set(y)))}
    clf = SSVEP_TRCA_R(n_fbands=1, freq_map=freq_map).fit(X, y_enc)
    assert len(clf.predict(X)) == len(X)
    with pytest.warns(UserWarning, match="ignored"):
        SSVEP_TRCA_R(n_fbands=1, method="riemann", freq_map=freq_map).fit(X, y_enc)


class TestSSVEP_TRCA_R(unittest.TestCase):
    def setUp(self):
        dataset = FakeDataset(
            n_sessions=1,
            n_runs=1,
            n_subjects=1,
            paradigm="ssvep",
            event_list=("13", "17", "21"),
            sfreq=256,
        )
        self.n_classes = 3
        paradigm = SSVEP(n_classes=self.n_classes)
        X, y, _ = paradigm.get_data(dataset, return_epochs=True)
        self.freqs = paradigm.used_events(dataset)
        self.n_fbands = 3
        self.X = X
        self.y = y
        self.clf = SSVEP_TRCA_R(n_fbands=self.n_fbands, n_harmonics=3)

    def test_fit(self):
        self.clf.fit(self.X, self.y)
        self.assertTrue(hasattr(self.clf, "freqs_"))
        self.assertTrue(hasattr(self.clf, "peaks_"))
        self.assertTrue(hasattr(self.clf, "classes_"))
        self.assertTrue(hasattr(self.clf, "n_classes"))
        self.assertTrue(hasattr(self.clf, "le_"))
        self.assertTrue(hasattr(self.clf, "one_hot_"))
        self.assertTrue(hasattr(self.clf, "one_inv_"))
        self.assertTrue(hasattr(self.clf, "sfreq_"))

    def test_predict(self):
        self.clf.fit(self.X, self.y)
        y_pred = self.clf.predict(self.X)
        self.assertEqual(len(y_pred), len(self.X))

    def test_predict_proba(self):
        self.clf.fit(self.X, self.y)
        P = self.clf.predict_proba(self.X)
        self.assertEqual(P.shape[0], len(self.X))
        self.assertEqual(P.shape[1], self.n_classes)

    def test_fit_predict_is_fitted(self):
        self.assertRaises(NotFittedError, self.clf.predict, self.X)
        self.assertRaises(NotFittedError, self.clf.predict_proba, self.X)


def test_ttcca_weights_source_subjects_equally():
    import pandas as pd

    X, y = _correlated_noise_ssvep(9, 1e-6, seed=1)
    test, _ = _correlated_noise_ssvep(3, 1e-6, seed=6)
    X.metadata = pd.DataFrame({"subject": [1] * 3 + [2] * 6})
    clf = moabb.pipelines.SSVEP_ttCCA(n_harmonics=2).fit(X, y)
    # MetaBCI TtCCA with one and two training trials per class respectively.
    np.testing.assert_allclose(
        clf.predict_proba(test)[0], [0.12336079, 0, 0.87663921], atol=1e-6
    )


class TestSSVEP_SSCOR(unittest.TestCase):
    def setUp(self):
        dataset = FakeDataset(
            n_sessions=1,
            n_runs=1,
            n_subjects=1,
            paradigm="ssvep",
            event_list=("13", "17", "21"),
            sfreq=256,
        )
        self.n_classes = 3
        paradigm = SSVEP(n_classes=self.n_classes)
        X, y, _ = paradigm.get_data(dataset, return_epochs=True)
        self.freqs = paradigm.used_events(dataset)
        self.n_fbands = 3
        self.X = X
        self.y = y
        self.clf = SSVEP_SSCOR(n_fbands=self.n_fbands)

    def test_fit(self):
        self.clf.fit(self.X, self.y)
        self.assertTrue(hasattr(self.clf, "freqs_"))
        self.assertTrue(hasattr(self.clf, "peaks_"))
        self.assertTrue(hasattr(self.clf, "classes_"))
        self.assertTrue(hasattr(self.clf, "n_classes"))
        self.assertTrue(hasattr(self.clf, "le_"))
        self.assertTrue(hasattr(self.clf, "one_hot_"))
        self.assertTrue(hasattr(self.clf, "one_inv_"))
        self.assertTrue(hasattr(self.clf, "sfreq_"))

    def test_predict(self):
        self.clf.fit(self.X, self.y)
        y_pred = self.clf.predict(self.X)
        self.assertEqual(len(y_pred), len(self.X))

    def test_predict_proba(self):
        self.clf.fit(self.X, self.y)
        P = self.clf.predict_proba(self.X)
        self.assertEqual(P.shape[0], len(self.X))
        self.assertEqual(P.shape[1], self.n_classes)

    def test_fit_predict_is_fitted(self):
        self.assertRaises(NotFittedError, self.clf.predict, self.X)
        self.assertRaises(NotFittedError, self.clf.predict_proba, self.X)


def test_msetcca_r_reference_scores():
    X, y = _correlated_noise_ssvep(9, 1e-6, seed=1)
    test, _ = _correlated_noise_ssvep(3, 1e-6, seed=6)
    # Two channels limit the template rank even with four reference signals.
    clf = moabb.pipelines.SSVEP_MsetCCA_R(n_harmonics=2).fit(X.pick([0, 1]), y)
    # Independent block-diagonal generalized eigensolver (MetaBCI MsetCCAR).
    np.testing.assert_allclose(
        clf.predict_proba(test.pick([0, 1]))[0], [0, 0.300256796, 0.699743204], atol=1e-7
    )


def test_tdca_within_class_scatter(ssvep_epochs_data, monkeypatch):
    from scipy import linalg

    from moabb.pipelines import classification

    epochs, labels, _ = ssvep_epochs_data
    model = SSVEP_TDCA(n_fbands=1, n_delay=3)
    monkeypatch.setattr(classification, "filterbank", lambda X, *args: X)
    trials = model._augment_data(epochs.get_data(copy=False))
    reg = 1e-6 * np.einsum("tcs,tcs->", trials, trials) / trials.shape[1]
    expected = reg * np.eye(trials.shape[1])
    for label in np.unique(labels):
        group = trials[labels == label]
        centered = group - group.mean(axis=0)
        expected += np.einsum("tcs,tds->cd", centered, centered)

    eig = linalg.eig

    def check_scatter(between, within, **kwargs):
        np.testing.assert_allclose(within, expected, rtol=1e-10, atol=1e-10 * reg)
        return eig(between, within, **kwargs)

    monkeypatch.setattr(classification.linalg, "eig", check_scatter)
    model.fit(epochs, labels)


def _correlated_noise_ssvep(n_trials, scale, seed):
    """Three-class SSVEP trials under strong noise shared by the channels."""
    freqs, sfreq, n_channels, n_times = ("9", "11", "13"), 128.0, 6, 128
    rng = np.random.RandomState(0)
    noise_mixing, pattern = 8 * rng.randn(n_channels, 2), rng.randn(n_channels, 1)
    rng = np.random.RandomState(seed)
    y = np.array([freqs[i % len(freqs)] for i in range(n_trials)])
    phases = 2 * np.pi * np.outer(y.astype(float), np.arange(n_times) / sfreq)
    X = noise_mixing @ rng.randn(n_trials, 2, n_times)
    X += 2 * rng.randn(n_trials, n_channels, n_times) + pattern * np.sin(phases)[:, None]
    event_id = {freq: code for code, freq in enumerate(freqs, start=1)}
    events = np.zeros((n_trials, 3), dtype=int)
    events[:, 0] = np.arange(n_trials) * n_times
    events[:, 2] = [event_id[label] for label in y]
    info = mne.create_info(n_channels, sfreq, "eeg")
    return mne.EpochsArray(
        X * scale, info, events=events, event_id=event_id, verbose="error"
    ), y


@pytest.mark.parametrize("n_train", [18, 3])
def test_tdca_does_not_depend_on_units(n_train):
    probas = []
    for scale in (1e-6, 1.0):  # microvolts stored in volts, as MNE does, or not
        X_train, y_train = _correlated_noise_ssvep(n_train, scale, seed=1)
        X_test, y_test = _correlated_noise_ssvep(60, scale, seed=2)
        clf = SSVEP_TDCA(n_fbands=2, n_delay=3).fit(X_train, y_train)
        probas.append(clf.predict_proba(X_test))
        if n_train > 3:
            assert np.mean(np.asarray(clf.predict(X_test)) == y_test) > 0.9
    np.testing.assert_allclose(probas[0], probas[1], atol=1e-6)


class TestSSVEP_TDCA(unittest.TestCase):
    def setUp(self):
        dataset = FakeDataset(
            n_sessions=1,
            n_runs=1,
            n_subjects=1,
            paradigm="ssvep",
            event_list=("13", "17", "21"),
            sfreq=256,
        )
        self.n_classes = 3
        paradigm = SSVEP(n_classes=self.n_classes)
        X, y, _ = paradigm.get_data(dataset, return_epochs=True)
        self.freqs = paradigm.used_events(dataset)
        self.n_fbands = 3
        self.X = X
        self.y = y
        self.clf = SSVEP_TDCA(n_fbands=self.n_fbands, n_components=1, n_delay=3)

    def test_fit(self):
        self.clf.fit(self.X, self.y)
        self.assertTrue(hasattr(self.clf, "freqs_"))
        self.assertTrue(hasattr(self.clf, "peaks_"))
        self.assertTrue(hasattr(self.clf, "classes_"))
        self.assertTrue(hasattr(self.clf, "n_classes"))
        self.assertTrue(hasattr(self.clf, "le_"))
        self.assertTrue(hasattr(self.clf, "one_hot_"))
        self.assertTrue(hasattr(self.clf, "one_inv_"))
        self.assertTrue(hasattr(self.clf, "sfreq_"))

    def test_predict(self):
        self.clf.fit(self.X, self.y)
        y_pred = self.clf.predict(self.X)
        self.assertEqual(len(y_pred), len(self.X))

    def test_predict_proba(self):
        self.clf.fit(self.X, self.y)
        P = self.clf.predict_proba(self.X)
        self.assertEqual(P.shape[0], len(self.X))
        self.assertEqual(P.shape[1], self.n_classes)

    def test_fit_predict_is_fitted(self):
        self.assertRaises(NotFittedError, self.clf.predict, self.X)
        self.assertRaises(NotFittedError, self.clf.predict_proba, self.X)


@pytest.mark.parametrize(
    "name,match", [("NotAPipeline", "no attribute"), ("KerasEEGNeX", "braindecode")]
)
def test_unknown_attribute_raises(name, match):
    with pytest.raises(AttributeError, match=match):
        getattr(moabb.pipelines, name)
    assert not hasattr(moabb.pipelines, name)


@pytest.mark.parametrize(
    "cls",
    [
        SSVEP_CCA,
        SSVEP_TRCA,
        SSVEP_MsetCCA,
        SSVEP_itCCA,
        SSVEP_eCCA,
        SSVEP_TRCA_R,
        SSVEP_SSCOR,
        SSVEP_TDCA,
    ],
)
def test_ssvep_classifiers_are_classifiers(cls):
    assert is_classifier(cls())


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(LogVariance(), id="LogVariance"),
        pytest.param(FM(), id="FM"),
        pytest.param(ExtendedSSVEPSignal(), id="ExtendedSSVEPSignal"),
        pytest.param(AugmentedDataset(), id="AugmentedDataset"),
        pytest.param(StandardScaler_Epoch(), id="StandardScaler_Epoch"),
        pytest.param(Resampler_Epoch(sfreq=256), id="Resampler_Epoch"),
        pytest.param(Convert_Epoch_Array(), id="Convert_Epoch_Array"),
    ],
)
def test_feature_transformers_have_transformer_tags(estimator):
    assert estimator.__sklearn_tags__().transformer_tags is not None


def test_filterbank_has_transformer_tags():
    estimator = FilterBank(estimator=LogVariance())
    assert estimator.__sklearn_tags__().transformer_tags is not None


def test_ssvep_cca_binary_evaluation(tmp_path):
    from moabb.evaluations import WithinSessionEvaluation

    dataset = FakeDataset(
        n_sessions=1,
        n_runs=2,
        n_subjects=1,
        paradigm="ssvep",
        event_list=("13", "17"),
        sfreq=256,
    )
    evaluation = WithinSessionEvaluation(
        paradigm=SSVEP(n_classes=2),
        datasets=[dataset],
        overwrite=True,
        return_epochs=True,
        mne_labels=True,
        hdf5_path=str(tmp_path),
    )
    results = evaluation.process({"CCA": SSVEP_CCA(n_harmonics=2)})
    assert len(results) == 1


_TRCA_FAMILY = (SSVEP_TRCA, SSVEP_TRCA_R, SSVEP_SSCOR, SSVEP_TDCA)


@pytest.mark.parametrize("clf_cls", _TRCA_FAMILY)
def test_ssvep_trca_family_predict_proba_contract_and_refit(clf_cls, ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    clf = clf_cls(n_fbands=2).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.min() >= 0
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    y_pred = np.asarray(clf.predict(X))
    assert np.array_equal(y_pred, clf.classes_[np.argmax(proba, axis=1)])

    keep = y != y[-1]
    clf.fit(X[keep], y[keep])
    assert clf.predict_proba(X[keep]).shape[1] == 2


def _epochs_with(epochs, transform):
    data = transform(epochs.get_data())
    info = mne.create_info(data.shape[1], epochs.info["sfreq"], "eeg")
    return mne.EpochsArray(
        data, info, events=epochs.events, event_id=epochs.event_id, tmin=0
    )


def _average_reference(data):
    return data - data.mean(axis=1, keepdims=True)


@pytest.mark.parametrize(
    "clf_cls,redundant,reduced",
    [
        (SSVEP_TRCA, _average_reference, lambda x: _average_reference(x)[:, :-1]),
        (SSVEP_TRCA_R, _average_reference, lambda x: _average_reference(x)[:, :-1]),
        # SSCOR scales each channel, so only a copy leaves its problem unchanged
        (SSVEP_SSCOR, lambda x: np.concatenate([x, x[:, :2]], axis=1), lambda x: x),
    ],
)
def test_ssvep_trca_family_ignores_redundant_channels(
    clf_cls, redundant, reduced, ssvep_epochs_data
):
    """Channels that depend linearly on the others must not change the scores."""
    X, y, _ = ssvep_epochs_data
    probas = []
    for transform in (redundant, reduced):
        X_t = _epochs_with(X, transform)
        clf = clf_cls(n_fbands=2, is_ensemble=False).fit(X_t[::2], y[::2])
        probas.append(clf.predict_proba(X_t[1::2]))
    np.testing.assert_allclose(probas[0], probas[1], atol=1e-6)


def test_reproducibility_filters_known_ratios():
    from moabb.pipelines.classification import _reproducibility_filters

    rng = np.random.default_rng(0)
    A = rng.standard_normal((5, 5))
    A = A + A.T
    # 5 sources in volts seen by 10 channels, so 5 directions are empty
    B = 1e-5 * rng.standard_normal((10, 5)) * np.logspace(0, -4, 5)
    B[0] *= 1e6  # one channel is not in volts
    S, Q = B @ A @ B.T, B @ B.T  # the ratios are the eigenvalues of A
    W = _reproducibility_filters(S, Q)
    ratios = np.diag(W.T @ S @ W) / np.diag(W.T @ Q @ W)
    np.testing.assert_allclose(ratios, np.linalg.eigvalsh(A)[::-1], rtol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(W, axis=0), 1)


@pytest.mark.parametrize("value", [0, 0.1])
@pytest.mark.parametrize("clf_cls", [SSVEP_TRCA, SSVEP_TRCA_R, SSVEP_SSCOR])
def test_ssvep_trca_family_ignores_flat_channel(clf_cls, value, ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    pad = ((0, 0), (0, 1), (0, 0))
    X = _epochs_with(X, lambda data: np.pad(data, pad, constant_values=value))
    clf = clf_cls(n_fbands=2).fit(X, y)
    np.testing.assert_allclose(clf.weights_[..., -1], 0, atol=1e-8)


@pytest.mark.parametrize("is_ensemble", [True, False])
@pytest.mark.parametrize("clf_cls", [SSVEP_TRCA, SSVEP_TRCA_R, SSVEP_SSCOR])
def test_ssvep_trca_family_single_channel(clf_cls, is_ensemble, ssvep_epochs_data):
    X, y, _ = ssvep_epochs_data
    X = _epochs_with(X, lambda data: data[:, :1])
    clf = clf_cls(n_fbands=2, is_ensemble=is_ensemble).fit(X, y)
    assert np.isfinite(clf.predict_proba(X)).all()
