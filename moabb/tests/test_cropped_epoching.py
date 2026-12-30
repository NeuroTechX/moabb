"""Tests for cropped epoching (Issue #450): RawToCroppedEvents and CroppedParadigm."""

import pickle

import mne
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from moabb.analysis.results import get_digest
from moabb.datasets.base import apply_step
from moabb.datasets.fake import FakeDataset
from moabb.datasets.preprocessing import (
    EventsToLabels,
    RawToCroppedEvents,
    RawToEpochs,
    RawToEvents,
    SetRawAnnotations,
)
from moabb.paradigms import CroppedParadigm, MotorImagery


def _make_raw(
    sfreq=100.0,
    n_channels=2,
    duration=20.0,
    stim_events=None,
    first_samp=0,
    ramp_signal=False,
):
    """Create a synthetic Raw with optional stim channel and known sample values."""
    n_times = int(round(sfreq * duration))
    ch_names = [f"EEG{i + 1}" for i in range(n_channels)]
    ch_types = ["eeg"] * n_channels
    if stim_events is not None:
        ch_names.append("STI 014")
        ch_types.append("stim")
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    if ramp_signal:
        eeg = np.vstack(
            [
                (np.arange(n_times, dtype=float) + ch_idx * 1e5) * 1e-6
                for ch_idx in range(n_channels)
            ]
        )
    else:
        eeg = np.random.RandomState(42).randn(n_channels, n_times) * 1e-6
    if stim_events is not None:
        stim = np.zeros((1, n_times), dtype=float)
        for rel_sample, code in stim_events:
            stim[0, rel_sample] = code
        data = np.vstack([eeg, stim])
    else:
        data = eeg
    return mne.io.RawArray(data, info, first_samp=first_samp, verbose=False)


# ── RawToCroppedEvents: crop counts, offsets, and rounding ────────────────────


@pytest.mark.parametrize(
    "interval, tmin, tmax, crop_length, crop_stride, expected_offsets_sec",
    [
        # Non-overlapping default (crop_stride=None -> crop_length)
        ((0.0, 4.0), 0.0, None, 2.0, None, [0.0, 2.0]),
        # Non-overlapping explicit (crop_stride == crop_length)
        ((0.0, 4.0), 0.0, 4.0, 2.0, 2.0, [0.0, 2.0]),
        # 50% overlap
        ((0.0, 4.0), 0.0, 4.0, 2.0, 1.0, [0.0, 1.0, 2.0]),
        # Remainder < crop_length must be dropped without overflowing trial end
        ((0.0, 3.5), 0.0, 3.5, 1.0, 1.0, [0.0, 1.0, 2.0]),
        # Remainder < stride with 50% overlap
        ((0.0, 3.4), 0.0, 3.4, 1.0, 0.5, [0.0, 0.5, 1.0, 1.5, 2.0]),
        # Exact full trial -> 1 crop
        ((0.0, 2.0), 0.0, 2.0, 2.0, 1.0, [0.0]),
        # Non-zero dataset interval with explicit tmin/tmax
        ((2.0, 6.0), 0.5, 3.5, 1.5, 0.75, [2.5, 3.25, 4.0]),
        # Negative tmin
        ((0.0, 3.0), -0.5, 1.5, 1.0, 1.0, [-0.5, 0.5]),
    ],
    ids=[
        "non-overlapping-default",
        "non-overlapping-explicit",
        "50pct-overlap",
        "remainder-dropped-non-overlapping",
        "remainder-dropped-overlap",
        "exact-full-trial",
        "nonzero-interval-subwindow",
        "negative-tmin",
    ],
)
def test_raw_to_cropped_events_counts_and_onsets(
    interval, tmin, tmax, crop_length, crop_stride, expected_offsets_sec
):
    """Exact number of crops and exact sample onsets per trial."""
    sfreq = 100.0
    triggers = [(200, 1), (1000, 2)]
    raw = _make_raw(sfreq=sfreq, duration=20.0, stim_events=triggers)

    step = RawToCroppedEvents(
        event_id={"left": 1, "right": 2},
        interval=interval,
        crop_length=crop_length,
        crop_stride=crop_stride,
        tmin=tmin,
        tmax=tmax,
    )
    events = step.transform(raw)

    expected_offsets = [int(round(t * sfreq)) for t in expected_offsets_sec]
    expected_rows = []
    for trial_idx, (trig, code) in enumerate(triggers):
        for off in expected_offsets:
            expected_rows.append([trig + off, trial_idx, code])
    expected = np.array(expected_rows, dtype="int32")

    assert events.dtype == np.int32
    np.testing.assert_array_equal(events, expected)


def test_raw_to_cropped_events_float_precision_and_rounding():
    """Avoid float subtraction false-rejects (0.3 - 0.1 < 0.2) and stride truncation (2.3 * 100)."""
    sfreq = 100.0
    raw = _make_raw(sfreq=sfreq, duration=20.0, stim_events=[(100, 1)])

    # 0.3 - 0.1 == 0.19999999999999998 in IEEE 754; must not raise ValueError
    ev_exact = RawToCroppedEvents(
        event_id={"a": 1}, interval=(0.0, 1.0), crop_length=0.2, tmin=0.1, tmax=0.3
    ).transform(raw)
    np.testing.assert_array_equal(ev_exact, [[110, 0, 1]])

    # 2.3 * 100 == 229.99999999999997; must round to 230, not truncate to 229
    ev_stride = RawToCroppedEvents(
        event_id={"a": 1}, interval=(0.0, 10.0), crop_length=1.0, crop_stride=2.3
    ).transform(raw)
    np.testing.assert_array_equal(ev_stride[:, 0], [100, 330, 560, 790])


# ── Boundary handling and raw.first_samp > 0 ──────────────────────────────────


def test_raw_to_cropped_events_first_samp_and_bounds():
    """Respect raw.first_samp > 0 and omit any crop extending outside raw."""
    sfreq = 100.0
    first_samp = 500
    n_times = 1000  # valid samples: [500, 1499]
    # Trigger 0 at rel=50 (abs=550) with tmin=-1.0 -> trial starts at 450 (< 500!)
    # Trigger 1 at rel=899 (abs=1399) with crop_length=1.0 (100 steps -> needs [1399, 1499]):
    #   crop 0 at 1399 fits (1399 + 100 == 1499); crop 1 at 1449 overflows!
    # Trigger 2 at rel=900 (abs=1400) -> 1400 + 100 == 1500 > 1499: all crops overflow!
    raw = _make_raw(
        sfreq=sfreq,
        duration=n_times / sfreq,
        stim_events=[(50, 1), (899, 2), (900, 1)],
        first_samp=first_samp,
    )

    step = RawToCroppedEvents(
        event_id={"left": 1, "right": 2},
        interval=(0.0, 2.0),
        crop_length=1.0,
        crop_stride=0.5,
        tmin=-1.0,
        tmax=1.0,
    )
    # Trial 0 (abs=550): candidates [450, 500, 550] -> 450 < 500 dropped; [500, 550] kept
    # Trial 1 (abs=1399): candidates [1299, 1349, 1399] -> all <= 1399 kept
    # Trial 2 (abs=1400): candidates [1300, 1350, 1400] -> 1400 > 1399 dropped; [1300, 1350] kept
    events = step.transform(raw)
    assert np.all(events[:, 0] >= first_samp)
    assert np.all(events[:, 0] + 100 <= first_samp + n_times - 1)
    # Exact check with non-negative tmin for tight end boundary
    step_end = RawToCroppedEvents(
        event_id={"left": 1, "right": 2},
        interval=(0.0, 2.0),
        crop_length=1.0,
        crop_stride=0.5,
        tmin=0.0,
        tmax=2.0,
    )
    ev_end = step_end.transform(raw)
    # Trial 0 (550): [550, 600, 650]
    # Trial 1 (1399): [1399] only (1449 and 1499 exceed max_onset=1399)
    # Trial 2 (1400): none (1400 > max_onset=1399)
    np.testing.assert_array_equal(
        ev_end, [[550, 0, 1], [600, 0, 1], [650, 0, 1], [1399, 1, 2]]
    )
    # Every emitted event must yield a valid MNE Epoch with zero drops
    epochs = RawToEpochs(
        event_id={"left": 1, "right": 2}, tmin=0.0, tmax=1.0, baseline=None
    ).transform({"raw": raw, "events": ev_end})
    assert len(epochs) == len(ev_end)


# ── Label preservation, list codes, and annotation-only raws ──────────────────


def test_raw_to_cropped_events_preserves_list_codes_and_labels():
    """List-of-codes event_id retains original integer trigger codes and labels."""
    raw = _make_raw(
        sfreq=100.0, duration=15.0, stim_events=[(100, 1), (500, 3), (900, 2)]
    )
    event_id = {"left": [1, 3], "right": 2}
    events = RawToCroppedEvents(
        event_id=event_id, interval=(0.0, 2.0), crop_length=1.0, crop_stride=1.0
    ).transform(raw)

    np.testing.assert_array_equal(events[:, 2], [1, 1, 3, 3, 2, 2])
    assert EventsToLabels(event_id).transform(events) == [
        "left",
        "left",
        "left",
        "left",
        "right",
        "right",
    ]


def test_raw_to_cropped_events_annotations_matches_stim():
    """Annotation-only raws (with non-zero interval) produce identical crops to stim raws."""
    sfreq = 100.0
    event_id = {"left": 1, "right": 2}
    interval = (2.0, 6.0)

    raw_stim = _make_raw(
        sfreq=sfreq, duration=20.0, stim_events=[(100, 1), (900, 2)], ramp_signal=True
    )
    raw_ann = _make_raw(sfreq=sfreq, duration=20.0, stim_events=None, ramp_signal=True)
    raw_ann.set_annotations(
        mne.Annotations(
            onset=[1.0, 9.0], duration=[0.0, 0.0], description=["left", "right"]
        )
    )
    SetRawAnnotations(event_id=event_id, interval=interval).transform(raw_ann)

    step = RawToCroppedEvents(
        event_id=event_id,
        interval=interval,
        crop_length=2.0,
        crop_stride=1.0,
        tmin=0.5,
        tmax=3.5,
    )
    ev_stim = step.transform(raw_stim)
    ev_ann = step.transform(raw_ann)
    np.testing.assert_array_equal(ev_ann, ev_stim)


# ── Sklearn compatibility & digest determinism ────────────────────────────────


def test_raw_to_cropped_events_sklearn_contract_and_digest():
    """RawToCroppedEvents supports get_params, clone, pickle, visual block, and deterministic digest."""
    est = RawToCroppedEvents(
        event_id={"left": 1, "right": 2},
        interval=(0.0, 4.0),
        crop_length=2.0,
        crop_stride=None,
        tmin=0.5,
        tmax=3.5,
    )
    params = est.get_params()
    assert params == {
        "event_id": {"left": 1, "right": 2},
        "interval": (0.0, 4.0),
        "crop_length": 2.0,
        "crop_stride": None,
        "tmin": 0.5,
        "tmax": 3.5,
    }
    cloned = clone(est)
    assert cloned.get_params() == params
    assert cloned.__sklearn_is_fitted__() is True
    assert est._sk_visual_block_() is not NotImplemented

    unpickled = pickle.loads(pickle.dumps(est))
    assert unpickled.get_params() == params

    # Deterministic digest, sensitive to parameter changes
    assert get_digest(est) == get_digest(cloned)
    assert get_digest(est) != get_digest(
        RawToCroppedEvents(
            event_id={"left": 1, "right": 2},
            interval=(0.0, 4.0),
            crop_length=2.0,
            crop_stride=0.5,
            tmin=0.5,
            tmax=3.5,
        )
    )
    assert get_digest(est) != get_digest(
        RawToCroppedEvents(
            event_id={"left": 1, "right": 2},
            interval=(0.0, 4.0),
            crop_length=1.0,
            crop_stride=None,
            tmin=0.5,
            tmax=3.5,
        )
    )


# ── Invalid parameters & empty/no-event handling ──────────────────────────────


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"crop_length": 0.0}, "crop_length must be strictly positive"),
        ({"crop_length": -1.0}, "crop_length must be strictly positive"),
        ({"crop_length": np.nan}, "crop_length must be strictly positive"),
        ({"crop_length": True}, "crop_length must be strictly positive"),
        ({"crop_length": np.complex128(1)}, "crop_length must be strictly positive"),
        (
            {"crop_length": 1.0, "crop_stride": 0.0},
            "crop_stride must be strictly positive",
        ),
        (
            {"crop_length": 1.0, "crop_stride": -0.5},
            "crop_stride must be strictly positive",
        ),
        (
            {"crop_length": 1.0, "crop_stride": np.inf},
            "crop_stride must be strictly positive",
        ),
        (
            {"crop_length": 1.0, "crop_stride": False},
            "crop_stride must be strictly positive",
        ),
        (
            {"crop_length": 1.0, "crop_stride": np.complex128(1)},
            "crop_stride must be strictly positive",
        ),
        ({"crop_length": 1.0, "tmin": True}, "tmin must be a finite real number"),
        ({"crop_length": 1.0, "tmin": np.nan}, "tmin must be a finite real number"),
        ({"crop_length": 1.0, "tmin": np.inf}, "tmin must be a finite real number"),
        ({"crop_length": 1.0, "tmin": -np.inf}, "tmin must be a finite real number"),
        ({"crop_length": 1.0, "tmax": False}, "tmax must be a finite real number"),
        ({"crop_length": 1.0, "tmax": np.nan}, "tmax must be a finite real number"),
        ({"crop_length": 1.0, "tmax": np.inf}, "tmax must be a finite real number"),
        ({"crop_length": 5.0}, "must not exceed trial duration"),
        (
            {"crop_length": 2.5, "tmin": 1.0, "tmax": 3.0},
            "must not exceed trial duration",
        ),
        ({"crop_length": 1.0, "tmin": 3.0, "tmax": 2.0}, "Trial duration"),
    ],
)
def test_raw_to_cropped_events_invalid_params_raise(kwargs, match):
    """Invalid crop_length, crop_stride, or trial window raises ValueError."""
    with pytest.raises(ValueError, match=match):
        RawToCroppedEvents(event_id={"a": 1}, interval=(0.0, 4.0), **kwargs)


def test_raw_to_cropped_events_transform_validation_errors():
    """Non-Raw input or sub-sample crop_length/crop_stride raises ValueError."""
    step = RawToCroppedEvents(event_id={"a": 1}, interval=(0.0, 4.0), crop_length=1.0)
    with pytest.raises(ValueError, match="mne.io.BaseRaw"):
        step.transform("not_a_raw")

    raw = _make_raw(sfreq=10.0, duration=10.0, stim_events=[(10, 1)])
    with pytest.raises(ValueError, match="at least 1 sample"):
        RawToCroppedEvents(
            event_id={"a": 1}, interval=(0.0, 4.0), crop_length=0.01
        ).transform(raw)
    with pytest.raises(ValueError, match="at least 1 sample"):
        RawToCroppedEvents(
            event_id={"a": 1}, interval=(0.0, 4.0), crop_length=1.0, crop_stride=0.01
        ).transform(raw)


def test_raw_to_cropped_events_empty_raw_and_pipeline_skip():
    """No-matching-events raw returns empty (0, 3) like RawToEvents, and apply_step yields None."""
    raw = _make_raw(sfreq=100.0, duration=10.0, stim_events=[(100, 99)])
    event_id = {"left": 1}

    ev_base = RawToEvents(event_id=event_id, interval=(0.0, 3.0)).transform(raw)
    ev_crop = RawToCroppedEvents(
        event_id=event_id, interval=(0.0, 3.0), crop_length=1.0, crop_stride=0.5
    ).transform(raw)
    assert ev_crop.shape == (0, 3)
    assert ev_crop.shape == ev_base.shape

    # Through apply_step (the paradigm pipeline boundary), empty events yield None cleanly
    paradigm = CroppedParadigm(crop_length=1.0, crop_stride=0.5, fmin=None, fmax=None)
    ds = FakeDataset(
        n_subjects=1,
        n_sessions=1,
        n_runs=2,
        n_events=[0, 6],
        duration=30,
        sfreq=128,
        seed=0,
    )
    pipe = paradigm.make_process_pipelines(ds)[0]
    empty_run = ds.get_data(subjects=[1])[1]["0"]["0"]
    assert apply_step(pipe, empty_run) is None

    # End-to-end get_data skips the empty run cleanly and keeps only run "1"
    X, y, meta = paradigm.get_data(ds, subjects=[1])
    assert (
        len(X) == len(y) == len(meta) == 6 * 5
    )  # 3s trial, 1s crop, 0.5s stride -> 5 crops
    assert set(meta["run"]) == {"1"}


# ── End-to-end CroppedParadigm tests ──────────────────────────────────────────


def test_cropped_paradigm_invalid_params_raise():
    """CroppedParadigm validates crop params at init and against dataset interval."""
    with pytest.raises(ValueError, match="crop_length"):
        CroppedParadigm(crop_length=0.0)
    with pytest.raises(ValueError, match="crop_length"):
        CroppedParadigm(crop_length=np.complex128(1))
    with pytest.raises(ValueError, match="crop_stride"):
        CroppedParadigm(crop_length=1.0, crop_stride=-0.5)
    with pytest.raises(ValueError, match="tmin must be a finite real number"):
        CroppedParadigm(crop_length=1.0, tmin=True)
    with pytest.raises(ValueError, match="tmin must be a finite real number"):
        CroppedParadigm(crop_length=1.0, tmin=np.nan)
    with pytest.raises(ValueError, match="tmax must be a finite real number"):
        CroppedParadigm(crop_length=1.0, tmax=np.inf)
    with pytest.raises(ValueError, match="tmax must be a finite real number"):
        CroppedParadigm(crop_length=1.0, tmax=True)
    with pytest.raises(ValueError, match="must not exceed trial duration"):
        CroppedParadigm(crop_length=4.0, tmin=0.0, tmax=3.0)
    with pytest.raises(ValueError, match="events"):
        CroppedParadigm(crop_length=1.0, events=[])

    # Dataset interval is [0, 3] (3s) < crop_length=4.0 -> ValueError in get_data
    ds = FakeDataset(n_subjects=1, n_sessions=1, n_runs=1, n_events=6, seed=0)
    with pytest.raises(ValueError, match="must not exceed trial duration"):
        CroppedParadigm(crop_length=4.0).get_data(ds, subjects=[1])


@pytest.mark.parametrize(
    "interval, tmin, tmax, crop_length, crop_stride, expected_crops",
    [
        ([0, 3], 0.0, None, 1.0, 0.5, 5),
        ([0, 3], 0.0, 3.0, 1.0, 1.0, 3),
        ([0, 3], 0.5, 2.5, 1.0, 0.5, 3),
        ([2, 6], 0.5, 3.5, 1.5, 0.75, 3),
    ],
    ids=[
        "default-3s-50pct",
        "non-overlapping-3s",
        "subwindow-0.5-2.5",
        "nonzero-interval-2-6",
    ],
)
def test_cropped_paradigm_sample_for_sample_alignment(
    interval, tmin, tmax, crop_length, crop_stride, expected_crops
):
    """Cropped epochs match slices of full epochs sample-for-sample and preserve labels."""
    sfreq = 128
    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=6,
        duration=60,
        sfreq=sfreq,
        seed=7,
    )
    ds.interval = interval

    full_paradigm = MotorImagery(fmin=None, fmax=None, tmin=tmin, tmax=tmax)
    cropped_paradigm = CroppedParadigm(
        crop_length=crop_length,
        crop_stride=crop_stride,
        fmin=None,
        fmax=None,
        tmin=tmin,
        tmax=tmax,
    )

    X_full, y_full, _ = full_paradigm.get_data(ds, subjects=[1])
    X_crop, y_crop, meta_crop = cropped_paradigm.get_data(ds, subjects=[1])

    n_trials, n_channels, _ = X_full.shape
    crop_len_samp = int(round(crop_length * sfreq))
    stride_samp = int(round(crop_stride * sfreq))

    assert X_crop.shape == (n_trials * expected_crops, n_channels, crop_len_samp + 1)
    assert len(y_crop) == len(meta_crop) == n_trials * expected_crops

    for trial_idx in range(n_trials):
        for k in range(expected_crops):
            row = trial_idx * expected_crops + k
            start = k * stride_samp
            stop = start + crop_len_samp + 1
            np.testing.assert_array_equal(X_crop[row], X_full[trial_idx, :, start:stop])
            assert y_crop[row] == y_full[trial_idx]
            assert meta_crop["trial"].iloc[row] == trial_idx


def test_cropped_paradigm_return_modes_filterbank_and_resample():
    """Verify return_epochs, return_raws, filter bank, and resample integration."""
    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=6,
        duration=30,
        sfreq=128,
        seed=3,
    )
    paradigm = CroppedParadigm(
        crop_length=1.0, crop_stride=0.5, fmin=8, fmax=32, resample=200
    )
    X, y, meta = paradigm.get_data(ds, subjects=[1])
    # 129 samples at 128 Hz upsampled to 200 Hz -> capped to 201 by _epoch_window(0, 1.0)
    assert X.shape == (6 * 5, 3, 201)
    assert len(y) == len(meta) == 30
    assert "trial" in meta.columns

    epochs, y_ep, meta_ep = paradigm.get_data(ds, subjects=[1], return_epochs=True)
    assert isinstance(epochs, mne.BaseEpochs)
    assert len(epochs) == 30
    assert len(epochs.times) == 201
    np.testing.assert_array_equal(y_ep, y)
    assert "trial" in epochs.metadata.columns
    np.testing.assert_array_equal(
        epochs.metadata["trial"].to_numpy(), meta["trial"].to_numpy()
    )

    raws, y_raw, meta_raw = paradigm.get_data(ds, subjects=[1], return_raws=True)
    assert len(raws) == 1 and isinstance(raws[0], mne.io.BaseRaw)
    assert len(y_raw) == 30
    assert len(meta_raw) == 1 and "trial" not in meta_raw.columns

    with pytest.raises(ValueError, match="not both"):
        paradigm.get_data(ds, subjects=[1], return_epochs=True, return_raws=True)

    # Multi-band filter bank
    fb_paradigm = CroppedParadigm(
        crop_length=1.0, crop_stride=1.0, filters=[(8, 12), (12, 30)]
    )
    X_fb, y_fb, meta_fb = fb_paradigm.get_data(ds, subjects=[1])
    assert X_fb.shape == (6 * 3, 3, 129, 2)
    assert len(y_fb) == len(meta_fb) == 18


def test_cropped_paradigm_trial_metadata_unique_and_group_cv_leak_free():
    """metadata['trial'] is globally unique across runs/sessions and prevents trial leakage in GroupCV."""
    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=2,
        n_runs=2,
        n_events=6,
        duration=30,
        sfreq=128,
        seed=11,
    )
    paradigm = CroppedParadigm(crop_length=1.0, crop_stride=0.5, fmin=8, fmax=32)
    X, y, meta = paradigm.get_data(ds, subjects=[1, 2])

    # 2 subjects * 2 sessions * 2 runs * 6 trials = 48 unique parent trials, 5 crops each = 240
    assert len(X) == 48 * 5
    assert meta["trial"].nunique() == 48
    assert (meta.groupby("trial").size() == 5).all()
    # Every crop sharing a parent trial ID has the same (subject, session, run, label)
    for _, grp in meta.groupby("trial"):
        assert grp[["subject", "session", "run"]].drop_duplicates().shape[0] == 1

    # StratifiedGroupKFold on metadata['trial'] keeps all crops of each parent trial together
    cv = StratifiedGroupKFold(n_splits=4)
    for train_idx, test_idx in cv.split(X, y, groups=meta["trial"]):
        train_trials = set(meta["trial"].iloc[train_idx])
        test_trials = set(meta["trial"].iloc[test_idx])
        assert train_trials.isdisjoint(test_trials)


def test_cropped_paradigm_trial_metadata_survives_bad_annotation_rejection():
    """Parent trial IDs stay aligned even when reject_by_annotation drops a subset of crops."""
    sfreq = 100.0
    raw = _make_raw(sfreq=sfreq, duration=15.0, stim_events=[(100, 1), (600, 2)])
    # Mark BAD span at 2.2..2.3s -> overlaps crop [1.5, 2.5] and [2.0, 3.0] of trial 0
    # Trial 0 at 1.0s has crops [1.0, 2.0], [1.5, 2.5], [2.0, 3.0]; only [1.0, 2.0] survives!
    # Trial 1 at 6.0s has crops [6.0, 7.0], [6.5, 7.5], [7.0, 8.0]; all 3 survive!
    raw.set_annotations(mne.Annotations([2.2], [0.1], ["BAD_blink"]))

    events = RawToCroppedEvents(
        event_id={"left": 1, "right": 2},
        interval=(0.0, 2.0),
        crop_length=1.0,
        crop_stride=0.5,
    ).transform(raw)
    epochs = RawToEpochs(
        event_id={"left": 1, "right": 2},
        tmin=0.0,
        tmax=1.0,
        baseline=None,
        reject_by_annotation=True,
    ).transform({"raw": raw, "events": events})

    assert len(epochs) == 4
    np.testing.assert_array_equal(epochs.events[:, 1], [0, 1, 1, 1])
    np.testing.assert_array_equal(epochs.events[:, 2], [1, 2, 2, 2])


def test_cropped_paradigm_is_valid_scoring_and_annotations_dataset():
    """Verify is_valid, scoring defaults, and annotation-only FakeDataset end-to-end."""
    ds_mi = FakeDataset(
        event_list=("left_hand", "right_hand"),
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=6,
        stim=False,
        annotations=True,
        seed=5,
    )
    ds_ssvep = FakeDataset(
        event_list=("13", "17", "21"),
        paradigm="ssvep",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=6,
        seed=5,
    )

    p_any = CroppedParadigm(crop_length=1.0, crop_stride=1.0)
    assert p_any.is_valid(ds_mi) is True
    assert p_any.is_valid(ds_ssvep) is True

    p_mi = CroppedParadigm(
        crop_length=1.0,
        crop_stride=1.0,
        events=["left_hand", "right_hand"],
        paradigm="imagery",
    )
    assert p_mi.is_valid(ds_mi) is True
    assert p_mi.is_valid(ds_ssvep) is False
    assert p_mi.scoring == "roc_auc"

    X, y, meta = p_mi.get_data(ds_mi, subjects=[1])
    assert X.shape == (6 * 3, 3, 129)
    assert set(y) == {"left_hand", "right_hand"}
    assert meta["trial"].nunique() == 6

    p_3class = CroppedParadigm(crop_length=1.0, crop_stride=1.0)
    p_3class.used_events(ds_ssvep)
    assert p_3class.scoring == "accuracy"


def test_cropped_paradigm_datasets_accounts_for_tmin():
    """When tmax is None, datasets property requires (interval[1] - interval[0]) - tmin >= crop_length."""
    paradigm = CroppedParadigm(crop_length=2.0, tmin=2.0, paradigm="imagery")
    datasets = paradigm.datasets
    assert len(datasets) > 0
    for d in datasets:
        assert (d.interval[1] - d.interval[0]) - 2.0 >= 2.0
