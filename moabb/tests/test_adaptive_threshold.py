"""Tests for Congedo's adaptive threshold trial rejection (Issue #843)."""

import pickle
import subprocess
import sys
import warnings

import mne
import numpy as np
import pytest
from sklearn.base import clone

from moabb.datasets.bids_interface import StepType
from moabb.datasets.fake import FakeDataset
from moabb.datasets.preprocessing import (
    AdaptiveThresholdReject,
    adaptive_threshold_reject,
)
from moabb.paradigms import LeftRightImagery


def _reference_eegle_reject(X, upper_limit=1.2, lower_rank=10):
    """Independent reference matching Eegle.jl ERPs.jl:reject + Processing.jl:globalFieldRMS.

    Computes directly on the reshaped continuous (T, N) matrix using 1-based
    indexing formulas from Marco-Congedo/Eegle.jl commit 04c9d56.
    """
    n_trials, n_channels, wl = X.shape
    # Flatten trials into continuous (ns, ne) matrix as in Eegle.jl
    X_cont = np.transpose(X, (0, 2, 1)).reshape(n_trials * wl, n_channels)
    ns = X_cont.shape[0]
    gfp = np.sum(X_cont**2, axis=1)
    frms = np.log(np.sqrt(gfp / n_channels))
    v = np.sort(frms)
    # Julia 1-based: m = mean(v[ns÷2 - wl : ns÷2 + wl])
    m = float(np.mean(v[ns // 2 - wl - 1 : ns // 2 + wl]))
    # Julia 1-based: thrDown = v[10]
    thr_down = float(v[lower_rank - 1])
    thr_up = float(m + (m - thr_down) * upper_limit)

    keep = np.ones(n_trials, dtype=bool)
    for k in range(n_trials):
        seg = frms[k * wl : (k + 1) * wl]
        if np.mean(seg) < thr_down or np.max(seg) > thr_up:
            keep[k] = False
    return keep, m, thr_down, thr_up, frms.reshape(n_trials, wl)


def _synthetic_eeg(n_trials=30, n_channels=8, n_times=128, seed=0):
    """Stationary Gaussian EEG trials with realistic microvolt scale."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_trials, n_channels, n_times)) * 1e-5


def _make_epochs(X, sfreq=128.0):
    n_trials, n_channels, _ = X.shape
    info = mne.create_info(
        ch_names=[f"EEG{i + 1}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    events = np.column_stack(
        [
            np.arange(n_trials) * (X.shape[2] + 10),
            np.zeros(n_trials, dtype=int),
            (np.arange(n_trials) % 2) + 1,
        ]
    )
    return mne.EpochsArray(
        X.copy(), info, events=events, event_id={"left": 1, "right": 2}, verbose=False
    )


# ── Exact numerical verification against Eegle.jl ─────────────────────────────


@pytest.mark.parametrize("upper_limit", [1.0, 1.2, 1.5])
def test_matches_eegle_reference_numerically(upper_limit):
    """Output thresholds, log-FRMS, and rejected trials match Eegle.jl bit-for-bit."""
    X = _synthetic_eeg(n_trials=25, n_channels=6, n_times=100, seed=7)
    # Inject high-amplitude spike artifacts into trials 3 and 17
    X[3, 2, 40] = 5e-3
    X[17, :, 10:15] = 2e-3

    ref_keep, ref_m, ref_low, ref_high, ref_frms = _reference_eegle_reject(
        X, upper_limit=upper_limit
    )
    keep, details = adaptive_threshold_reject(
        X, upper_limit=upper_limit, return_details=True
    )

    np.testing.assert_array_equal(keep, ref_keep)
    np.testing.assert_allclose(details["log_frms"], ref_frms, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(details["center"], ref_m, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        details["lower_threshold"], ref_low, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        details["upper_threshold"], ref_high, rtol=1e-12, atol=1e-12
    )
    assert not keep[3] and not keep[17]
    np.testing.assert_array_equal(details["rejected_indices"], np.flatnonzero(~keep))


def test_detects_injected_high_amplitude_and_dead_zero_trials():
    """High-amplitude spikes and dead all-zero trials are both rejected cleanly."""
    X = _synthetic_eeg(n_trials=30, n_channels=8, n_times=128, seed=11)
    # Trial 5: dead / disconnected (all zeros)
    X[5] = 0.0
    # Trials 12 and 24: transient high-amplitude artifacts
    X[12, 0, 64] = 1e-2
    X[24, :, 30:35] = 5e-3

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, details = adaptive_threshold_reject(X, upper_limit=1.2, return_details=True)

    assert details["rejected_low"][5]
    assert details["rejected_high"][12] and details["rejected_high"][24]
    np.testing.assert_array_equal(details["rejected_indices"], [5, 12, 24])
    assert keep.sum() == 27
    assert np.isfinite(details["center"])
    assert np.isfinite(details["lower_threshold"])
    assert np.isfinite(details["upper_threshold"])


def test_upper_limit_monotonicity():
    """Smaller upper_limit produces a lower upper threshold and >= rejected trials."""
    X = _synthetic_eeg(n_trials=40, n_channels=8, n_times=100, seed=3)
    X[2, 0, 20] = 8e-5
    X[9, 0, 20] = 2e-4
    X[15, 0, 20] = 1e-3

    keep_strict, det_strict = adaptive_threshold_reject(
        X, upper_limit=0.8, return_details=True
    )
    keep_default, det_default = adaptive_threshold_reject(
        X, upper_limit=1.2, return_details=True
    )
    keep_loose, det_loose = adaptive_threshold_reject(
        X, upper_limit=2.0, return_details=True
    )

    assert (
        det_strict["upper_threshold"]
        < det_default["upper_threshold"]
        < det_loose["upper_threshold"]
    )
    assert keep_strict.sum() <= keep_default.sum() <= keep_loose.sum()


def test_clean_stationary_data_retains_all_trials():
    """Artifact-free stationary EEG retains all trials at default upper_limit=1.2."""
    X = _synthetic_eeg(n_trials=30, n_channels=8, n_times=128, seed=42)
    keep = adaptive_threshold_reject(X, upper_limit=1.2)
    assert keep.dtype == bool
    assert keep.shape == (30,)
    assert np.all(keep)


def test_scale_invariance():
    """Log-FRMS thresholding is invariant to positive global amplitude scaling."""
    X = _synthetic_eeg(n_trials=24, n_channels=6, n_times=100, seed=5)
    X[4, 1, 50] = 3e-3
    keep_v, det_v = adaptive_threshold_reject(X, return_details=True)
    keep_uv, det_uv = adaptive_threshold_reject(X * 1e6, return_details=True)

    np.testing.assert_array_equal(keep_v, keep_uv)
    # Scaling by 1e6 shifts log-FRMS and all thresholds by +ln(1e6)
    shift = np.log(1e6)
    np.testing.assert_allclose(det_uv["center"], det_v["center"] + shift, atol=1e-10)
    np.testing.assert_allclose(
        det_uv["lower_threshold"], det_v["lower_threshold"] + shift, atol=1e-10
    )
    np.testing.assert_allclose(
        det_uv["upper_threshold"], det_v["upper_threshold"] + shift, atol=1e-10
    )


def test_deterministic_and_non_mutating():
    """Repeated calls produce identical outputs and never mutate input arrays."""
    X = _synthetic_eeg(n_trials=20, n_channels=4, n_times=64, seed=9)
    X[1, 0, 10] = 5e-3
    X_orig = X.copy()

    keep1, det1 = adaptive_threshold_reject(X, return_details=True)
    keep2, det2 = adaptive_threshold_reject(X, return_details=True)

    np.testing.assert_array_equal(X, X_orig)
    np.testing.assert_array_equal(keep1, keep2)
    np.testing.assert_array_equal(det1["log_frms"], det2["log_frms"])


# ── mne.Epochs & AdaptiveThresholdReject transformer ──────────────────────────


def test_epochs_input_and_transformer_drop_log():
    """AdaptiveThresholdReject drops exact artifact trials on Epochs without mutating input."""
    X = _synthetic_eeg(n_trials=20, n_channels=6, n_times=100, seed=13)
    X[2, 1, 50] = 5e-3
    X[14] = 0.0
    epochs = _make_epochs(X)
    orig_len = len(epochs)
    orig_data = epochs.get_data().copy()

    mask_arr = adaptive_threshold_reject(X)
    mask_ep = adaptive_threshold_reject(epochs)
    np.testing.assert_array_equal(mask_arr, mask_ep)

    rej = AdaptiveThresholdReject(upper_limit=1.2)
    clean_epochs = rej.transform(epochs)

    # Original Epochs must remain untouched
    assert len(epochs) == orig_len
    np.testing.assert_array_equal(epochs.get_data(), orig_data)

    # Cleaned Epochs dropped trials 2 and 14 with reason ADAPTIVE_THRESHOLD
    assert isinstance(clean_epochs, mne.BaseEpochs)
    assert len(clean_epochs) == orig_len - 2
    np.testing.assert_array_equal(clean_epochs.get_data(), orig_data[mask_arr])
    assert clean_epochs.drop_log[2] == ("ADAPTIVE_THRESHOLD",)
    assert clean_epochs.drop_log[14] == ("ADAPTIVE_THRESHOLD",)
    assert clean_epochs.drop_log[0] == ()


def test_transformer_ndarray_input():
    """AdaptiveThresholdReject.transform returns a filtered copy for 3D ndarrays."""
    X = _synthetic_eeg(n_trials=16, n_channels=4, n_times=80, seed=19)
    X[7, 0, 20] = 4e-3
    X_orig = X.copy()

    rej = AdaptiveThresholdReject(upper_limit=1.2)
    X_clean = rej.fit_transform(X)

    assert isinstance(X_clean, np.ndarray)
    assert X_clean.shape == (15, 4, 80)
    np.testing.assert_array_equal(X, X_orig)
    assert not np.shares_memory(X, X_clean)


def test_transformer_sklearn_and_fixed_pipeline_contract():
    """AdaptiveThresholdReject satisfies sklearn clone/params/pickle/HTML repr."""
    from moabb.analysis.results import get_digest

    t = AdaptiveThresholdReject(upper_limit=1.5, lower_rank=8)
    assert t.__sklearn_is_fitted__() is True
    assert t.fit(None) is t
    assert t.get_params() == {"upper_limit": 1.5, "lower_rank": 8}

    cloned = clone(t)
    assert cloned.get_params() == t.get_params()

    unpickled = pickle.loads(pickle.dumps(t))
    assert unpickled.get_params() == t.get_params()

    assert "AdaptiveThresholdReject" in repr(t)
    assert t._sk_visual_block_() is not NotImplemented

    # Different hyperparameters must produce distinct cache digests
    assert get_digest(AdaptiveThresholdReject(1.2)) != get_digest(
        AdaptiveThresholdReject(1.5)
    )


@pytest.mark.parametrize("return_epochs", [False, True])
def test_integration_in_moabb_process_pipeline(return_epochs):
    """Inserting AdaptiveThresholdReject into paradigm process_pipeline keeps X/y/meta aligned."""
    dataset = FakeDataset(
        n_sessions=1, n_runs=1, n_subjects=1, event_list=("left_hand", "right_hand")
    )
    paradigm = LeftRightImagery()
    pipes = paradigm.make_process_pipelines(dataset, return_epochs=return_epochs)
    for pipe in pipes:
        pipe.insert_step(
            StepType.EPOCHS,
            AdaptiveThresholdReject(upper_limit=1.2),
            after=StepType.EPOCHS,
        )

    X, labels, metadata = paradigm.get_data(
        dataset, subjects=[1], return_epochs=return_epochs, process_pipelines=pipes
    )
    if return_epochs:
        assert isinstance(X, mne.BaseEpochs)
    else:
        assert X.ndim == 3
    assert len(X) == len(labels) == len(metadata)
    assert len(X) > 0


# ── Edge cases & validation ───────────────────────────────────────────────────


def test_constant_nonzero_trials_no_spurious_rejection():
    """Constant non-zero trials must not be spuriously rejected by float rounding."""
    X = np.full((12, 4, 64), 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, details = adaptive_threshold_reject(X, return_details=True)

    assert np.all(keep)
    expected = np.log(5.0)
    np.testing.assert_allclose(details["center"], expected, atol=1e-15)
    np.testing.assert_allclose(details["lower_threshold"], expected, atol=1e-15)
    np.testing.assert_allclose(details["upper_threshold"], expected, atol=1e-15)


def test_constant_background_with_dc_artifact_and_zero_trial():
    """Constant clean trials are retained while DC spike and all-zero trials are rejected."""
    X = np.full((15, 4, 64), 5.0)
    X[3] = 500.0
    X[10] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, details = adaptive_threshold_reject(X, return_details=True)

    assert details["rejected_high"][3]
    assert details["rejected_low"][10]
    np.testing.assert_array_equal(details["rejected_indices"], [3, 10])


def test_all_zero_data_handled_without_warnings_or_crash():
    """All-zero input emits no warnings and keeps all trials (no finite baseline)."""
    X = np.zeros((10, 4, 50))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, details = adaptive_threshold_reject(X, return_details=True)

    assert np.all(keep)
    assert details["lower_threshold"] == -np.inf
    assert details["upper_threshold"] == np.inf


@pytest.mark.parametrize("n_trials", [1, 2])
def test_small_trial_counts_do_not_crash(n_trials):
    """1 or 2 trials with >= lower_rank samples clamp the central window cleanly."""
    X = _synthetic_eeg(n_trials=n_trials, n_channels=4, n_times=64, seed=2)
    keep, details = adaptive_threshold_reject(X, upper_limit=1.2, return_details=True)
    assert keep.shape == (n_trials,)
    assert keep.dtype == bool
    assert np.isfinite(details["lower_threshold"])
    assert np.isfinite(details["center"])
    assert np.isfinite(details["upper_threshold"])
    assert details["lower_threshold"] <= details["center"] <= details["upper_threshold"]


def test_integer_input_does_not_overflow():
    """int16 trials with values > 181 must not overflow when computing squared FRMS."""
    rng = np.random.default_rng(17)
    X_int = rng.integers(-500, 500, size=(20, 4, 100), dtype=np.int16)
    X_int[3, 0, 50] = 30000
    keep_int = adaptive_threshold_reject(X_int)
    keep_float = adaptive_threshold_reject(X_int.astype(np.float64))
    np.testing.assert_array_equal(keep_int, keep_float)
    assert not keep_int[3]


def test_set_params_invalid_caught_on_transform():
    """Invalid parameters mutated via set_params are rejected at transform time."""
    X = _synthetic_eeg(n_trials=10, n_channels=4, n_times=50, seed=4)
    rej = AdaptiveThresholdReject(upper_limit=1.2)
    rej.set_params(upper_limit=-0.5)
    with pytest.raises(ValueError, match="upper_limit"):
        rej.transform(X)


@pytest.mark.parametrize(
    "shape, match",
    [
        ((0, 4, 50), "non-empty 3D"),
        ((5, 0, 50), "non-empty 3D"),
        ((5, 4, 0), "non-empty 3D"),
        ((1, 4, 5), "Not enough time samples"),
        ((1, 4, 10), "Not enough time samples"),
    ],
    ids=[
        "zero-trials",
        "zero-channels",
        "zero-times",
        "too-few-samples",
        "lower-rank-not-in-lower-half",
    ],
)
def test_invalid_shapes_and_too_few_samples_raise(shape, match):
    with pytest.raises(ValueError, match=match):
        adaptive_threshold_reject(np.ones(shape))


def test_lower_rank_above_half_samples_raises():
    """lower_rank > n_samples // 2 must raise rather than inverting thresholds."""
    X = _synthetic_eeg(n_trials=2, n_channels=4, n_times=10, seed=21)  # 20 samples
    with pytest.raises(ValueError, match="Not enough time samples"):
        adaptive_threshold_reject(X, lower_rank=11)


def test_mostly_dead_trials_thresholds_never_invert():
    """19 dead all-zero trials + 10 finite samples keep lower <= center <= upper."""
    X = np.zeros((20, 4, 50))
    rng = np.random.default_rng(23)
    # Only 10 finite samples in trial 0; remaining 19 trials are all zero
    X[0, :, :10] = rng.standard_normal((4, 10)) * 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, details = adaptive_threshold_reject(
            X, upper_limit=1.2, lower_rank=10, return_details=True
        )

    assert details["lower_threshold"] <= details["center"] <= details["upper_threshold"]
    # All 19 dead trials have -inf mean and are rejected
    assert np.all(details["rejected_low"][1:])
    assert not np.any(keep[1:])


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.ones((10, 4, 50), dtype=np.complex128) + 1j,
        np.ones((10, 4, 50), dtype=bool),
        np.full((10, 4, 50), "1.0"),
    ],
    ids=["complex128", "bool", "str"],
)
def test_non_real_numeric_dtypes_raise(bad_arr):
    """Complex, boolean, and non-numeric arrays must raise instead of silently coercing."""
    with pytest.raises(ValueError, match="real numeric array"):
        adaptive_threshold_reject(bad_arr)


def test_epochs_ignores_stim_eog_and_bad_channels():
    """log-FRMS on Epochs uses only good EEG channels, ignoring STIM, EOG, and info['bads']."""
    X_eeg = _synthetic_eeg(n_trials=20, n_channels=4, n_times=100, seed=31)
    X_eeg[6, 0, 50] = 5e-3  # real EEG artifact on trial 6
    expected_keep = adaptive_threshold_reject(X_eeg, upper_limit=1.2)
    assert not expected_keep[6]
    assert expected_keep.sum() == 19

    # Add a huge STIM pulse (1.0 V on every trial), huge EOG, and a poisoned bad EEG channel
    n_trials, _, n_times = X_eeg.shape
    stim = np.zeros((n_trials, 1, n_times))
    stim[:, 0, 0] = 1.0  # 1e5x larger than microvolt EEG
    eog = np.full((n_trials, 1, n_times), 1e-2)
    bad_eeg = np.full((n_trials, 1, n_times), 1e-1)
    X_full = np.concatenate([X_eeg, bad_eeg, eog, stim], axis=1)

    info = mne.create_info(
        ch_names=["EEG1", "EEG2", "EEG3", "EEG4", "EEG_BAD", "EOG1", "STI 014"],
        sfreq=100.0,
        ch_types=["eeg", "eeg", "eeg", "eeg", "eeg", "eog", "stim"],
    )
    info["bads"] = ["EEG_BAD"]
    epochs = mne.EpochsArray(X_full, info, verbose=False)

    keep_ep = adaptive_threshold_reject(epochs, upper_limit=1.2)
    np.testing.assert_array_equal(keep_ep, expected_keep)

    # AdaptiveThresholdReject keeps all channels aligned while dropping only trial 6
    cleaned = AdaptiveThresholdReject(upper_limit=1.2).transform(epochs)
    assert len(cleaned) == 19
    assert cleaned.ch_names == epochs.ch_names
    assert cleaned.drop_log[6] == ("ADAPTIVE_THRESHOLD",)


def test_epochs_non_preloaded_with_bad_annotations_not_mutated():
    """preload=False Epochs with BAD_ annotations is never mutated by helper or transformer."""
    rng = np.random.default_rng(37)
    sfreq = 100.0
    n_trials = 15
    raw_data = rng.standard_normal((4, 3000)) * 1e-5
    # Put a large EEG spike inside trial 5 (onset sample 1000 -> 10.0 s)
    raw_data[0, 1025] = 5e-3
    info = mne.create_info(
        ch_names=["EEG1", "EEG2", "EEG3", "EEG4"], sfreq=sfreq, ch_types="eeg"
    )
    raw = mne.io.RawArray(raw_data, info, verbose=False)
    # Mark trial 2 (onset sample 400 -> 4.0 s) with BAD_artifact annotation
    raw.set_annotations(mne.Annotations([4.0], [0.5], ["BAD_artifact"]))
    events = np.column_stack(
        [
            np.arange(n_trials) * 200,
            np.zeros(n_trials, dtype=int),
            np.ones(n_trials, dtype=int),
        ]
    )
    epochs = mne.Epochs(
        raw,
        events,
        event_id={"a": 1},
        tmin=0.0,
        tmax=0.99,
        baseline=None,
        preload=False,
        reject_by_annotation=True,
        verbose=False,
    )
    orig_selection = epochs.selection.copy()
    orig_drop_log = tuple(epochs.drop_log)

    # Direct helper call must not mutate non-preloaded Epochs
    keep = adaptive_threshold_reject(epochs, upper_limit=1.2)
    assert epochs.preload is False
    np.testing.assert_array_equal(epochs.selection, orig_selection)
    assert epochs.drop_log == orig_drop_log
    assert len(keep) == n_trials - 1  # trial 2 dropped by BAD_artifact in copy

    # Transformer call must not mutate input Epochs and must drop both trial 2 and trial 5
    cleaned = AdaptiveThresholdReject(upper_limit=1.2).transform(epochs)
    assert epochs.preload is False
    np.testing.assert_array_equal(epochs.selection, orig_selection)
    assert epochs.drop_log == orig_drop_log

    assert len(cleaned) == n_trials - 2
    assert cleaned.drop_log[2] == ("BAD_artifact",)
    assert cleaned.drop_log[5] == ("ADAPTIVE_THRESHOLD",)


@pytest.mark.parametrize("bad_ndim_shape", [(4, 64), (2, 4, 64, 2)])
def test_wrong_ndim_raises(bad_ndim_shape):
    with pytest.raises(ValueError, match="3D data"):
        adaptive_threshold_reject(np.ones(bad_ndim_shape))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nan_and_inf_inputs_raise(bad_value):
    X = _synthetic_eeg(n_trials=10, n_channels=4, n_times=50, seed=1)
    X[3, 1, 10] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        adaptive_threshold_reject(X)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"upper_limit": 0.0}, "upper_limit"),
        ({"upper_limit": -1.2}, "upper_limit"),
        ({"upper_limit": np.nan}, "upper_limit"),
        ({"upper_limit": np.inf}, "upper_limit"),
        ({"upper_limit": True}, "upper_limit"),
        ({"upper_limit": "1.2"}, "upper_limit"),
        ({"lower_rank": 0}, "lower_rank"),
        ({"lower_rank": -5}, "lower_rank"),
        ({"lower_rank": 2.5}, "lower_rank"),
        ({"lower_rank": True}, "lower_rank"),
    ],
)
def test_invalid_hyperparameters_raise(kwargs, match):
    X = _synthetic_eeg(n_trials=10, n_channels=4, n_times=50, seed=1)
    with pytest.raises(ValueError, match=match):
        adaptive_threshold_reject(X, **kwargs)
    with pytest.raises(ValueError, match=match):
        AdaptiveThresholdReject(**kwargs)


def test_lazy_pipeline_export():
    """moabb.pipelines lazily exposes AdaptiveThresholdReject and adaptive_threshold_reject."""
    code = """
import sys
import moabb.pipelines

assert "AdaptiveThresholdReject" in dir(moabb.pipelines)
assert "adaptive_threshold_reject" in dir(moabb.pipelines)
assert "moabb.datasets.preprocessing" not in sys.modules
from moabb.pipelines import AdaptiveThresholdReject, adaptive_threshold_reject
from moabb.datasets.preprocessing import (
    AdaptiveThresholdReject as DirectCls,
    adaptive_threshold_reject as direct_fn,
)
assert AdaptiveThresholdReject is DirectCls
assert adaptive_threshold_reject is direct_fn
assert "pyriemann" not in sys.modules
print("ok")
"""
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert res.stdout.strip() == "ok"
