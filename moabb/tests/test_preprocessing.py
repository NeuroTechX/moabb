"""Tests for moabb.datasets.preprocessing module."""

import pickle
from unittest.mock import patch

import mne
import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FunctionTransformer, Pipeline

from moabb.datasets.bids_interface import StepType
from moabb.datasets.preprocessing import (
    _REST_LABEL,
    EpochsToEvents,
    EuclideanAlignment,
    EventsToLabels,
    FixedPipeline,
    FixedTransformer,
    ForkPipelines,
    NamedFunctionTransformer,
    RawToEpochs,
    RawToEvents,
    RawToEventsP300,
    RawToFixedIntervalEvents,
    SetRawAnnotations,
    _compute_events_desc,
    _generate_sliding_window_events,
    _get_event_id_values,
    _insert_rest_events,
    _is_none_pipeline,
    _is_preserved_annotation,
    _unsafe_pick_events,
    get_crop_pipeline,
    get_filter_pipeline,
    get_resample_pipeline,
    make_fixed_pipeline,
)


R, E, A = StepType.RAW, StepType.EPOCHS, StepType.ARRAY


# ── Helpers ───────────────────────────────────────────────────────────────────


class _Dummy(TransformerMixin, BaseEstimator):
    def __init__(self, name="dummy"):
        self.name = name

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        return X


def _pipe(*step_types):
    return FixedPipeline(
        [(st, _Dummy(f"{st.value}_{i}")) for i, st in enumerate(step_types)]
    )


def _raw(sfreq=250, n_channels=3, duration=10.0, stim_events=None, ch_names=None):
    if ch_names is None:
        ch_names = [f"EEG{i + 1}" for i in range(n_channels)]
    ch_types = ["eeg"] * len(ch_names)
    if stim_events is not None:
        ch_names = [*ch_names, "STI 014"]
        ch_types.append("stim")
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    data = np.random.RandomState(42).randn(len(ch_names), int(sfreq * duration)) * 1e-6
    if stim_events is not None:
        data[-1, :] = 0
        for sample, label in stim_events:
            if sample < data.shape[1]:
                data[-1, sample] = label
    return mne.io.RawArray(data, info, verbose=False)


def _ann_raw(descriptions, onsets, event_id):
    """Raw with annotations only (no stim channel)."""
    raw = _raw(stim_events=None)
    raw.set_annotations(
        mne.Annotations(
            onset=onsets, duration=[0.0] * len(onsets), description=descriptions
        )
    )
    return raw


# ── FixedPipeline & make_fixed_pipeline ───────────────────────────────────────


def test_fixed_pipeline_is_fitted():
    assert _pipe(R).__sklearn_is_fitted__() is True


@pytest.mark.parametrize("n_steps", [1, 3])
def test_make_fixed_pipeline(n_steps):
    pipe = make_fixed_pipeline(*[_Dummy() for _ in range(n_steps)])
    assert isinstance(pipe, FixedPipeline)
    assert len(pipe.steps) == n_steps


# ── find_steps ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "steps, search, expected_indices",
    [((R, E, R), R, [0, 2]), ((R, E, A), E, [1]), ((R, E), A, [])],
    ids=["multiple", "single", "none"],
)
def test_find_steps(steps, search, expected_indices):
    result = _pipe(*steps).find_steps(search)
    assert [i for i, _ in result] == expected_indices


def test_find_steps_returns_correct_transformers():
    pipe = _pipe(R, E)
    assert pipe.find_steps(E)[0][1] is pipe.steps[1][1]


# ── insert_step ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "steps, kwargs, expected_pos",
    [
        ((R, E, A), {"after": E}, 2),
        ((R, E, E, A), {"after": E}, 3),
        ((R, E, A), {"before": E}, 1),
        ((R, E, E, A), {"before": E}, 1),
        ((R, E), {"index": 0}, 0),
        ((R, E), {"index": 2}, 2),
    ],
    ids=["after", "after-last", "before", "before-first", "index-0", "index-end"],
)
def test_insert_step(steps, kwargs, expected_pos):
    pipe = _pipe(*steps)
    t = _Dummy("new")
    result = pipe.insert_step(A, t, **kwargs)
    assert pipe.steps[expected_pos] == (A, t)
    assert len(pipe.steps) == len(steps) + 1
    assert result is pipe  # chaining


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"after": A}, "No steps of type"),
        ({"before": A}, "No steps of type"),
        ({}, "Exactly one"),
        ({"after": R, "before": E}, "Exactly one"),
    ],
    ids=["after-missing", "before-missing", "no-arg", "multi-arg"],
)
def test_insert_step_errors(kwargs, match):
    pipe = _pipe(R, E)
    with pytest.raises(ValueError, match=match):
        pipe.insert_step(R, _Dummy(), **kwargs)


# ── remove_step ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "steps, kwargs, remaining_types",
    [
        ((R, E, A), {"index": 1}, [R, A]),
        ((R, E, A), {"step_type": E}, [R, A]),
        ((R, E, R, A), {"step_type": R}, [E, A]),
    ],
    ids=["by-index", "by-type-single", "by-type-multi"],
)
def test_remove_step(steps, kwargs, remaining_types):
    pipe = _pipe(*steps)
    result = pipe.remove_step(**kwargs)
    assert [st for st, _ in pipe.steps] == remaining_types
    assert result is pipe  # chaining


@pytest.mark.parametrize(
    "steps, kwargs, match",
    [
        ((R, E), {"step_type": A}, "No steps of type"),
        ((R, R), {"step_type": R}, "Cannot remove all"),
        ((R,), {"index": 0}, "Cannot remove all"),
        ((R, E), {}, "Exactly one"),
        ((R, E), {"index": 0, "step_type": R}, "Exactly one"),
    ],
    ids=["not-found", "empty-by-type", "empty-by-index", "no-arg", "multi-arg"],
)
def test_remove_step_errors(steps, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _pipe(*steps).remove_step(**kwargs)


def test_remove_then_insert_chaining():
    pipe = _pipe(R, E, A)
    t = _Dummy("new")
    pipe.remove_step(index=1).insert_step(E, t, index=1)
    assert pipe.steps[1] == (E, t) and len(pipe.steps) == 3


# ── _is_none_pipeline ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "obj, expected",
    [
        (Pipeline([("none", None)]), True),
        (Pipeline([("t", _Dummy())]), False),
        ("not a pipeline", False),
        (Pipeline([("none", None), ("t", _Dummy())]), False),
    ],
    ids=["none", "non-none", "not-pipeline", "multi-step"],
)
def test_is_none_pipeline(obj, expected):
    assert _is_none_pipeline(obj) is expected


# ── _unsafe_pick_events ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "labels, include, expected_count",
    [([1, 2, 1], [1], 2), ([1, 2], [99], 0), ([5, 5], [5], 2)],
    ids=["partial", "none", "all"],
)
def test_unsafe_pick_events(labels, include, expected_count):
    events = np.array([[i * 100, 0, lab] for i, lab in enumerate(labels)], dtype="int32")
    assert _unsafe_pick_events(events, include).shape[0] == expected_count


def test_unsafe_pick_events_reraises():
    with patch(
        "moabb.datasets.preprocessing.mne.pick_events", side_effect=RuntimeError("other")
    ):
        with pytest.raises(RuntimeError, match="other"):
            _unsafe_pick_events(np.array([[0, 0, 1]], dtype="int32"), [1])


# ── _insert_rest_events ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "onsets, task_dur, interval_start, min_rest",
    [
        ([0, 1000], 500, 0, 1),
        ([0, 500], 500, 0, 1),
        ([0, 2000], 500, 100, 1),
        ([0], 500, 0, 1),
        ([0, 50, 100], 500, 0, 1),
    ],
    ids=["gap", "contiguous", "interval-start", "single", "overlapping"],
)
def test_insert_rest_events(onsets, task_dur, interval_start, min_rest):
    events = np.array([[o, 0, i + 1] for i, o in enumerate(onsets)], dtype="int32")
    result = _insert_rest_events(events, task_dur, interval_start)
    assert np.sum(result[:, 2] == _REST_LABEL) >= min_rest
    assert np.all(result[:-1, 0] <= result[1:, 0])


# ── _generate_sliding_window_events ──────────────────────────────────────────


def test_sliding_window_empty():
    assert _generate_sliding_window_events(
        np.zeros((0, 3), dtype="int32"), 1.0, 50, 250, (0, 4)
    ).shape == (0, 3)


def test_sliding_window_zero_length_raises():
    with pytest.raises(ValueError, match="strictly positive"):
        _generate_sliding_window_events(
            np.array([[0, 0, 1]], dtype="int32"), 0, 50, 250, (0, 4)
        )


@pytest.mark.parametrize(
    "events, wl, overlap, interval, tmin",
    [
        (np.array([[0, 0, 1]], dtype="int32"), 1.0, 50, (0, 4), 0.0),
        (np.array([[0, 0, 1]], dtype="int32"), 1.0, 0, (0, 4), 0.0),
        (np.array([[0, 0, 1], [2000, 0, 2]], dtype="int32"), 1.0, 50, (0, 4), 0.0),
        (np.array([[0, 0, 1], [2000, 0, 2]], dtype="int32"), 1.0, 50, (0, 4), -0.5),
        (np.array([[0, 0, 1], [3000, 0, 2]], dtype="int32"), 1.0, 50, (2, 6), 0.0),
        (np.array([[500, 0, 1]], dtype="int32"), 1.0, 0, (0, 4), -3.0),
    ],
    ids=["basic", "no-overlap", "multi", "tmin", "nonzero-interval", "vote-before-first"],
)
def test_sliding_window_produces_events(events, wl, overlap, interval, tmin):
    result = _generate_sliding_window_events(events, wl, overlap, 250, interval, tmin)
    assert len(result) > 0


def test_sliding_window_max_start_too_small():
    events = np.array([[1000, 0, 1]], dtype="int32")
    assert _generate_sliding_window_events(events, 10.0, 0, 250, (0, 1)).shape == (0, 3)


# ── _get_event_id_values & _compute_events_desc ──────────────────────────────


@pytest.mark.parametrize(
    "event_id, expected", [({"left": 1, "right": 2}, [1, 2]), ({}, []), ({"a": 5}, [5])]
)
def test_get_event_id_values(event_id, expected):
    assert _get_event_id_values(event_id) == expected


def test_get_event_id_values_list():
    assert sorted(_get_event_id_values({"t": [1, 2], "n": [3]})) == [1, 2, 3]


@pytest.mark.parametrize(
    "event_id, expected",
    [
        ({"left": 1, "right": 2}, {1: "left", 2: "right"}),
        ({"t": [1, 2], "n": [3]}, {1: "t", 2: "t", 3: "n"}),
        ({}, {}),
    ],
)
def test_compute_events_desc(event_id, expected):
    assert _compute_events_desc(event_id) == expected


# ── ForkPipelines ─────────────────────────────────────────────────────────────


def test_fork_pipelines():
    fork = ForkPipelines([("a", _Dummy()), ("b", _Dummy())])
    result = fork.transform("X")
    assert list(result.keys()) == ["a", "b"] and result["a"] == "X"
    assert fork.fit("X") is fork
    assert fork.__sklearn_is_fitted__() is True
    assert fork._sk_visual_block_() is not NotImplemented


# ── FixedTransformer ──────────────────────────────────────────────────────────


def test_fixed_transformer():
    t = FixedTransformer()
    assert t._is_fitted is True
    assert t.fit("X") is t
    assert t.__sklearn_is_fitted__() is True
    assert t._sk_visual_block_() is not NotImplemented


# ── SetRawAnnotations ─────────────────────────────────────────────────────────


def test_set_raw_annotations_duplicate_raises():
    with pytest.raises(ValueError, match="Duplicate"):
        SetRawAnnotations(event_id={"a": 1, "b": 1}, interval=(0, 4))


@pytest.mark.parametrize(
    "stim, event_id, n_ann",
    [([(500, 1), (1500, 2)], {"left": 1, "right": 2}, 2), ([(500, 99)], {"left": 1}, 0)],
    ids=["found", "no-match"],
)
def test_set_raw_annotations_stim(stim, event_id, n_ann):
    raw = _raw(stim_events=stim)
    SetRawAnnotations(event_id=event_id, interval=(0, 4)).transform(raw)
    if n_ann:
        assert len(raw.annotations) == n_ann


def test_set_raw_annotations_from_annotations():
    raw = _ann_raw(["left", "right"], [1.0, 3.0], {"left": 1, "right": 2})
    SetRawAnnotations(event_id={"left": 1, "right": 2}, interval=(0, 4)).transform(raw)


def test_set_raw_annotations_no_stim_run_without_trial_annotations():
    raw = _ann_raw(["other"], [1.0], {"other": 1})
    result = SetRawAnnotations(event_id={"left": 1}, interval=(0, 4)).transform(raw)
    assert result is raw


def test_set_raw_annotations_none_annotations():
    raw = _raw(stim_events=None)
    raw._annotations = None
    result = SetRawAnnotations(event_id={"left": 1}, interval=(0, 4)).transform(raw)
    assert result is raw


def test_named_annotations_retain_grouped_labels_and_onsets():
    event_id = {"left": [3, 1], "right": 2, "unused": []}
    raw = _ann_raw(["left", "unknown", "right", "left"], [1, 2, 3, 4], event_id)
    interval = (0.25, 0.75)
    SetRawAnnotations(event_id, interval).transform(raw)
    events = RawToEvents(event_id, interval).transform(raw)
    np.testing.assert_array_equal(events[:, 0], [250, 750, 1000])
    np.testing.assert_array_equal(events[:, 2], [3, 2, 3])
    assert EventsToLabels(event_id).transform(events) == ["left", "right", "left"]


def test_set_raw_annotations_extras():
    raw = _raw(stim_events=None)
    ann = mne.Annotations(
        onset=[1.0, 3.0], duration=[0.0, 0.0], description=["left", "right"]
    )
    ann.extras = [{"s": "1"}, {"s": "2"}]
    raw.set_annotations(ann)
    SetRawAnnotations(event_id={"left": 1, "right": 2}, interval=(0, 4)).transform(raw)
    assert len(raw.annotations) >= 1


@pytest.mark.parametrize(
    "description, preserved",
    [
        ("BAD_artifact", True),
        ("bad_artifact", True),
        ("BAD boundary", True),
        ("bnci_artifact", True),
        ("left_hand", False),
        ("Target", False),
        ("rest", False),
    ],
)
def test_is_preserved_annotation(description, preserved):
    assert _is_preserved_annotation(description) is preserved


def test_set_raw_annotations_preserves_bad_artifact():
    """BAD_artifact survives event re-derivation (stim-channel dataset)."""
    raw = _raw(stim_events=[(500, 1), (1500, 1), (2500, 1)], duration=15.0)
    raw.set_annotations(
        mne.Annotations(
            onset=[6.0], duration=[1.0], description=["BAD_artifact"], extras=[{"t": 2}]
        )
    )
    SetRawAnnotations(event_id={"l": 1}, interval=(0, 1)).transform(raw)

    descs = list(map(str, raw.annotations.description))
    assert descs.count("l") == 3  # event annotations re-derived
    assert "BAD_artifact" in descs  # artifact flag kept
    # the preserved annotation still carries its extras
    bad_idx = descs.index("BAD_artifact")
    assert raw.annotations.extras[bad_idx] == {"t": 2}


def test_set_raw_annotations_preserves_bnci_artifact_no_stim():
    """Non-rejecting bnci_artifact survives for annotation-based datasets."""
    raw = _ann_raw(
        descriptions=["left", "right"],
        onsets=[1.0, 3.0],
        event_id={"left": 1, "right": 2},
    )
    raw.set_annotations(
        raw.annotations
        + mne.Annotations(onset=[2.0], duration=[0.0], description=["bnci_artifact"])
    )
    SetRawAnnotations(event_id={"left": 1, "right": 2}, interval=(0, 1)).transform(raw)
    assert "bnci_artifact" in list(map(str, raw.annotations.description))


def test_set_raw_annotations_then_reject_by_annotation():
    """End-to-end: SetRawAnnotations must keep BAD_artifact so RawToEpochs can drop it.

    This is the exact pipeline order (raw annotations -> events -> epochs) that
    silently dropped the artifact flags before the fix, making
    ``reject_by_annotation`` a no-op.
    """
    raw = _raw(stim_events=[(500, 1), (1500, 1), (2500, 1)], duration=15.0)
    # BAD span overlapping only the 2nd trial window (sample 1500 == 6.0 s)
    raw.set_annotations(mne.Annotations([6.0], [0.5], ["BAD_artifact"]))

    SetRawAnnotations(event_id={"l": 1}, interval=(0, 1)).transform(raw)
    events = RawToEvents(event_id={"l": 1}, interval=(0, 1)).transform(raw)

    kept = RawToEpochs(
        event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None, reject_by_annotation=False
    ).transform({"raw": raw, "events": events})
    dropped = RawToEpochs(
        event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None, reject_by_annotation=True
    ).transform({"raw": raw, "events": events})

    assert len(kept) == 3
    assert len(dropped) == 2  # the artifact-flagged trial is rejected


# ── RawToEvents ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "overlap, wl, error, match",
    [
        (50, None, ValueError, "window_length"),
        ("bad", 1.0, TypeError, "must be a number"),
        (100, 1.0, ValueError, "must be in"),
        (-1, 1.0, ValueError, "must be in"),
    ],
)
def test_raw_to_events_init_errors(overlap, wl, error, match):
    with pytest.raises(error, match=match):
        RawToEvents(event_id={"a": 1}, interval=(0, 4), overlap=overlap, window_length=wl)


def test_raw_to_events_valid_overlap():
    rte = RawToEvents(event_id={"a": 1}, interval=(0, 4), overlap=50, window_length=1.0)
    assert rte.overlap == 50.0


@pytest.mark.parametrize(
    "stim, event_id, use_overlap, min_events",
    [
        ([(500, 1), (1500, 2)], {"l": 1, "r": 2}, False, 2),
        ([(500, 99)], {"l": 1}, False, 0),
        ([(500, 1), (1500, 2)], {"l": 1, "r": 2}, True, 2),
        ([(500, 1), (1500, 3), (2000, 2)], {"l": [1, 3]}, False, 2),
        ([(500, 1), (1500, 3)], {"l": [1, 3]}, True, 2),
    ],
    ids=["stim-match", "stim-no-match", "with-overlap", "list-codes", "list-overlap"],
)
def test_raw_to_events_stim(stim, event_id, use_overlap, min_events):
    raw = _raw(stim_events=stim)
    kw = {"overlap": 50, "window_length": 1.0} if use_overlap else {}
    events = RawToEvents(event_id=event_id, interval=(0, 4), **kw).transform(raw)
    assert events.shape[1] == 3 and len(events) >= min_events


@pytest.mark.parametrize(
    "descs, event_id, n_expected",
    [(["left", "right"], {"left": 1, "right": 2}, 2), (["other"], {"left": 1}, 0)],
    ids=["match", "no-match"],
)
def test_raw_to_events_annotations(descs, event_id, n_expected):
    raw = _ann_raw(descs, [float(i + 1) for i in range(len(descs))], event_id)
    events = RawToEvents(event_id=event_id, interval=(0, 4)).transform(raw)
    assert len(events) == n_expected


def test_raw_to_events_reraises():
    raw = _ann_raw(["left"], [1.0], {"left": 1})
    rte = RawToEvents(event_id={"left": 1}, interval=(0, 4))
    with patch(
        "moabb.datasets.preprocessing.mne.events_from_annotations",
        side_effect=ValueError("other"),
    ):
        with pytest.raises(ValueError, match="other"):
            rte.transform(raw)


# ── RawToEventsP300 ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "event_id, ignore, expected_codes",
    [
        ({"Target": 1, "NonTarget": 2}, False, [1, 2]),
        ({"Target": [1, 3], "NonTarget": [2, 4]}, False, [1, 1, 0, 0]),
        ({"Target": [1, 3], "NonTarget": [2, 4]}, True, [1, 3, 2, 4]),
        ({"Target": [1], "NonTarget": [2, 4], "Other": 3}, False, [1, 3, 2, 4]),
    ],
    ids=["simple", "relabel", "ignore-relabel", "third-class"],
)
def test_raw_to_events_p300(event_id, ignore, expected_codes):
    stim = [(500, 1), (750, 3), (1000, 2), (1250, 4)]
    raw = _raw(stim_events=stim)
    events = RawToEventsP300(
        event_id=event_id, interval=(0, 1), ignore_relabelling=ignore
    ).transform(raw)
    assert events[:, 2].tolist() == expected_codes


# ── RawToFixedIntervalEvents ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "stop_offset, marker, expect_events",
    [(None, 1, True), (5.0, 1, True), (None, 42, True)],
    ids=["default", "stop-offset", "custom-marker"],
)
def test_raw_to_fixed_interval_events(stop_offset, marker, expect_events):
    raw = _raw(stim_events=[(0, 0)])
    t = RawToFixedIntervalEvents(
        length=1.0, stride=0.5, start_offset=0, stop_offset=stop_offset, marker=marker
    )
    events = t.transform(raw)
    assert events is not None and np.all(events[:, 2] == marker)


def test_raw_to_fixed_interval_stride_not_truncated():
    # 2.3 * 100 is 229.99999999999997 in floating point
    raw = _raw(sfreq=100, duration=60, stim_events=[(0, 0)])
    events = RawToFixedIntervalEvents(
        length=1.0, stride=2.3, start_offset=4.6, stop_offset=None
    ).transform(raw)
    np.testing.assert_array_equal(
        events[:, 0], raw.first_samp + 460 + 230 * np.arange(len(events))
    )


def test_raw_to_fixed_interval_not_raw_raises():
    with pytest.raises(ValueError):
        RawToFixedIntervalEvents(
            length=1.0, stride=0.5, start_offset=0, stop_offset=None
        ).transform("x")


def test_raw_to_fixed_interval_no_events():
    events = RawToFixedIntervalEvents(
        length=1.0, stride=0.5, start_offset=0, stop_offset=None
    ).transform(_raw(duration=0.1, stim_events=[(0, 0)]))
    assert events.shape == (0, 3)


# ── EpochsToEvents & EventsToLabels ──────────────────────────────────────────


def test_epochs_to_events():
    raw = _raw(stim_events=[(500, 1), (1500, 2)])
    ev = np.array([[500, 0, 1], [1500, 0, 2]], dtype="int32")
    epochs = mne.Epochs(
        raw,
        ev,
        event_id=[1, 2],
        tmin=0,
        tmax=0.5,
        baseline=None,
        preload=True,
        verbose=False,
    )
    assert np.array_equal(EpochsToEvents().transform(epochs), epochs.events)


@pytest.mark.parametrize(
    "event_id, codes, expected",
    [
        ({"left": 1, "right": 2}, [1, 2, 1], ["left", "right", "left"]),
        ({"t": [1, 3]}, [1, 3], ["t", "t"]),
    ],
)
def test_events_to_labels(event_id, codes, expected):
    events = np.array([[i * 100, 0, c] for i, c in enumerate(codes)], dtype="int32")
    assert EventsToLabels(event_id=event_id).transform(events) == expected


# ── RawToEpochs ──────────────────────────────────────────────────────────────


def test_raw_to_epochs_basic():
    raw = _raw(stim_events=[(500, 1), (1500, 1)])
    ev = np.array([[500, 0, 1], [1500, 0, 1]], dtype="int32")
    result = RawToEpochs(event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None).transform(
        {"raw": raw, "events": ev}
    )
    assert isinstance(result, mne.Epochs) and len(result) == 2


def test_raw_to_epochs_with_channels():
    raw = _raw(stim_events=[(500, 1)])
    ev = np.array([[500, 0, 1]], dtype="int32")
    result = RawToEpochs(
        event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None, channels=["EEG1", "EEG2"]
    ).transform({"raw": raw, "events": ev})
    assert len(result.ch_names) == 2


def test_raw_to_epochs_reject_by_annotation():
    raw = _raw(stim_events=[(500, 1), (1500, 1)])
    raw.set_annotations(mne.Annotations([6.0], [0.5], ["BAD_artifact"]))
    ev = np.array([[500, 0, 1], [1500, 0, 1]], dtype="int32")

    rejected = RawToEpochs(
        event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None, reject_by_annotation=True
    ).transform({"raw": raw, "events": ev})
    kept = RawToEpochs(
        event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None, reject_by_annotation=False
    ).transform({"raw": raw, "events": ev})

    assert len(rejected) == 1
    assert len(kept) == 2
    assert kept.annotations.description.tolist() == ["BAD_artifact"]


@pytest.mark.parametrize(
    "raw_val, events, match",
    [
        ("not_raw", np.array([[0, 0, 1]], dtype="int32"), "raw must be"),
        (None, np.zeros((0, 3), dtype="int32"), "No events"),
    ],
    ids=["not-raw", "no-events"],
)
def test_raw_to_epochs_errors(raw_val, events, match):
    raw_obj = raw_val if raw_val == "not_raw" else _raw(stim_events=[(500, 1)])
    with pytest.raises(ValueError, match=match):
        RawToEpochs(event_id={"l": 1}, tmin=0, tmax=0.5, baseline=None).transform(
            {"raw": raw_obj, "events": events}
        )


def test_raw_to_epochs_interpolate_missing():
    n_samples = int(250 * 10.0)
    info = mne.create_info(
        ch_names=["C3", "Cz", "C4", "STI 014"], sfreq=250, ch_types=["eeg"] * 3 + ["stim"]
    )
    data = np.random.RandomState(42).randn(4, n_samples) * 1e-6
    data[-1, :] = 0
    data[-1, 500] = 1
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(
        mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore"
    )
    ev = np.array([[500, 0, 1]], dtype="int32")
    result = RawToEpochs(
        event_id={"l": 1},
        tmin=0,
        tmax=0.5,
        baseline=None,
        channels=["C3", "Cz", "C4", "Fz"],
        interpolate_missing_channels=True,
    ).transform({"raw": raw, "events": ev})
    assert len(result.ch_names) == 4
    assert result.ch_names == ["C3", "Cz", "C4", "Fz"]
    fz = result.get_data(picks="Fz", units="uV")
    assert np.isfinite(fz).all() and fz.std() > 0


def test_raw_to_epochs_interpolate_missing_names_differing_in_case():
    # match_all(channel_merge_strategy="union") over datasets using Fz and FZ
    raw = _raw(ch_names=["C3", "Cz", "C4"], stim_events=[(500, 1)])
    raw.set_montage(
        mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore"
    )
    ev = np.array([[500, 0, 1]], dtype="int32")
    result = RawToEpochs(
        event_id={"l": 1},
        tmin=0,
        tmax=0.5,
        baseline=None,
        channels=["C3", "Cz", "C4", "Fz", "FZ"],
        interpolate_missing_channels=True,
    ).transform({"raw": raw, "events": ev})
    assert result.ch_names == ["C3", "Cz", "C4", "Fz", "FZ"]
    data = result.get_data(picks=["Fz", "FZ"], units="uV")
    assert np.isfinite(data).all() and data.std() > 0
    np.testing.assert_allclose(data[:, 0], data[:, 1])


@pytest.mark.parametrize("channels", [["C3", "Cz", "C4", "Fz"], ["C3", "Cz", "C4"]])
def test_raw_to_epochs_interpolate_missing_not_preloaded(tmp_path, channels):
    info = mne.create_info(ch_names=["C3", "Cz", "C4"], sfreq=250, ch_types=["eeg"] * 3)
    data = np.random.RandomState(42).randn(3, 2500) * 1e-6
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(
        mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore"
    )
    fname = tmp_path / "test_raw.fif"
    raw.save(fname, verbose=False)
    raw = mne.io.read_raw_fif(fname, preload=False, verbose=False)
    ev = np.array([[500, 0, 1]], dtype="int32")
    result = RawToEpochs(
        event_id={"l": 1},
        tmin=0,
        tmax=0.5,
        baseline=None,
        channels=channels,
        interpolate_missing_channels=True,
    ).transform({"raw": raw, "events": ev})
    assert result.ch_names == channels


# ── NamedFunctionTransformer & pipeline helpers ───────────────────────────────


@pytest.mark.parametrize(
    "display_name, expected_repr", [("My Transform", "My Transform"), (None, "my_func")]
)
def test_named_function_transformer(display_name, expected_repr):
    def my_func(x):
        return x

    t = NamedFunctionTransformer(my_func, display_name=display_name)
    assert repr(t) == expected_repr
    assert t._sk_visual_block_() is not NotImplemented


@pytest.mark.parametrize(
    "display_name, expected_name", [("My Transform", "My Transform"), (None, "my_func")]
)
def test_named_function_transformer_repr_html(display_name, expected_name):
    def my_func(x):
        return x

    t = NamedFunctionTransformer(my_func, display_name=display_name)
    html = t._repr_html_()
    assert expected_name in html
    assert "<style>" in html  # sklearn's full HTML repr includes CSS


@pytest.mark.parametrize(
    "factory, args, label",
    [
        (get_filter_pipeline, (8, 30), "Band Pass Filter"),
        (get_crop_pipeline, (0, 4), "Crop"),
        (get_resample_pipeline, (128,), "Resample"),
    ],
)
def test_pipeline_helpers(factory, args, label):
    t = factory(*args)
    assert isinstance(t, NamedFunctionTransformer) and label in repr(t)


@pytest.mark.parametrize("tmin", [0.0, 0.0625, 0.1, -0.2])
def test_resample_pipeline_keeps_the_epoch_window(tmin):
    """385 samples at 128 Hz give 602 at 200 Hz; the window holds 601.

    tmin=0.0625 puts the first sample half a 200 Hz sample off the grid of
    multiples of 1/200 s, where cropping by time is ambiguous.
    """
    info = mne.create_info(["C3", "C4"], 128.0, "eeg")
    data = np.random.RandomState(0).randn(4, 2, 385)
    t0 = round(tmin * 128) / 128
    epochs = mne.EpochsArray(data, info, tmin=t0, verbose=False)
    expected = epochs.copy().resample(200, verbose=False)
    assert len(expected.times) == 602

    step = get_resample_pipeline(200, tmin=tmin, tmax=tmin + 3)
    out = step.fit_transform(epochs.copy())

    assert out.info["sfreq"] == 200
    assert len(out.times) == 601
    np.testing.assert_array_equal(out.times, expected.times[:601])
    np.testing.assert_array_equal(out.get_data(), expected.get_data()[..., :601])


def test_resample_pipeline_leaves_epochs_inside_the_window():
    info = mne.create_info(["C3", "C4"], 160.0, "eeg")
    epochs = mne.EpochsArray(np.random.RandomState(1).randn(3, 2, 481), info)
    expected = epochs.copy().resample(200, verbose=False)
    out = get_resample_pipeline(200, tmin=0, tmax=3).fit_transform(epochs.copy())
    assert len(out.times) == 601
    np.testing.assert_array_equal(out.times, expected.times)
    np.testing.assert_array_equal(out.get_data(), expected.get_data())


def test_resample_pipeline_only_resamples_raw():
    raw = _raw(sfreq=128, duration=3.0)
    out = get_resample_pipeline(200, tmin=0, tmax=3).fit_transform(raw)
    assert out.info["sfreq"] == 200
    assert out.n_times == 600


def test_resample_pipeline_window_changes_the_cache_key():
    """Arrays cached with the previous resample step must not be reused."""
    from moabb.analysis.results import get_digest

    step = get_resample_pipeline(200, tmin=0.0, tmax=3.0)
    assert repr(step) == "Resample (200 Hz, at most 601 samples)"
    digests = {
        get_digest(FixedPipeline([("resample", s)]))
        for s in (get_resample_pipeline(200), step)
    }
    assert len(digests) == 2
    assert pickle.loads(pickle.dumps(step)).func.n_times == 601


def test_filter_pipeline_no_bandpass_is_noop():
    raw = _raw()
    data = raw.get_data().copy()
    transformer = get_filter_pipeline(None, None)

    transformed = transformer.fit_transform(raw)

    assert repr(transformer) == "No Filter"
    assert transformed is raw
    np.testing.assert_allclose(transformed.get_data(), data)


def test_fixed_pipeline_repr_html_with_steptype_keys():
    """FixedPipeline._repr_html_ must work with StepType enum keys."""
    pipeline = FixedPipeline(
        steps=[
            (StepType.RAW, FunctionTransformer()),
            (StepType.EPOCHS, FunctionTransformer()),
        ]
    )
    html = pipeline._repr_html_()
    assert "<style>" in html
    assert "FunctionTransformer" in html
    # StepType enums must not leak into the HTML output
    assert "StepType.RAW" not in html
    assert "StepType.EPOCHS" not in html


# ── EuclideanAlignment ────────────────────────────────────────────────────────


def _trials(seed=0, scale=1.0, n_trials=24, n_chans=4, n_times=128):
    """Random trials with a non-trivial spatial covariance (random mixing matrix)."""
    rng = np.random.RandomState(seed)
    mix = rng.randn(n_chans, n_chans) * scale
    return np.matmul(mix, rng.randn(n_trials, n_chans, n_times))


def _epochs_from_array(X):
    info = mne.create_info(
        ch_names=[f"EEG{i + 1}" for i in range(X.shape[1])], sfreq=128, ch_types="eeg"
    )
    return mne.EpochsArray(X, info, verbose=False)


def _euclid_mean_cov(X, estimator="lwf"):
    """Euclidean (arithmetic) mean of the per-trial covariances."""
    from pyriemann.geometry.covariance import covariances

    return covariances(X, estimator=estimator).mean(axis=0)


def test_euclidean_alignment_cov_whitens_exactly():
    """With the linear ``cov`` estimator, EA whitens exactly: the Euclidean mean
    covariance of the aligned trials is the identity."""
    X = _trials(seed=1)
    Xa = EuclideanAlignment(estimator="cov").fit_transform(X)
    assert Xa.shape == X.shape
    np.testing.assert_allclose(_euclid_mean_cov(Xa, "cov"), np.eye(X.shape[1]), atol=1e-8)


@pytest.mark.parametrize("estimator", ["lwf", "scm", "oas"])
def test_euclidean_alignment_reduces_covariance_shift(estimator):
    """For each covariance estimator, EA moves the mean covariance much closer to
    the identity than the raw trials, and stays finite."""
    X = _trials(seed=2)
    eye = np.eye(X.shape[1])
    orig = np.abs(_euclid_mean_cov(X, estimator) - eye).max()
    Xa = EuclideanAlignment(estimator=estimator).fit_transform(X)
    assert np.isfinite(Xa).all()
    aligned = np.abs(_euclid_mean_cov(Xa, estimator) - eye).max()
    assert aligned < orig


def test_euclidean_alignment_whitener_is_spd():
    W = EuclideanAlignment().fit(_trials(seed=3)).inv_sqrt_ref_
    assert W.shape == (4, 4)
    assert np.isfinite(W).all()
    np.testing.assert_allclose(W, W.T, atol=1e-8)  # symmetric
    assert np.all(np.linalg.eigvalsh(W) > 0)  # positive definite


def test_euclidean_alignment_inductive_no_leakage():
    """``transform`` reuses the train whitener; it must NOT re-fit on the test batch."""
    al = EuclideanAlignment().fit(_trials(seed=4, scale=1.0))
    test = _trials(seed=5, scale=3.0)  # different covariance from train
    out = al.transform(test)
    # transform is exactly the stored whitener applied to the test trials
    np.testing.assert_allclose(out, np.matmul(al.inv_sqrt_ref_, test))
    # and the train whitener does NOT whiten the (differently-scaled) test batch
    assert not np.allclose(_euclid_mean_cov(out), np.eye(4), atol=0.05)


def test_euclidean_alignment_fit_transform_is_transductive():
    """``fit_transform`` equals ``fit(X).transform(X)`` (the per-recording form)."""
    X = _trials(seed=6)
    a = EuclideanAlignment().fit_transform(X)
    b = EuclideanAlignment().fit(X).transform(X)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("calibrate", [False, True])
def test_euclidean_alignment_subjects(calibrate):
    """Align interleaved subjects without reordering trials or modifying the input."""
    from sklearn import config_context

    X = _trials(seed=8)
    subjects = np.where(np.arange(len(X)) % 3, "B", "A")
    X[subjects == "A"] *= 5
    original = X.copy()
    calib = _trials(seed=9, scale=3, n_trials=6)
    with config_context(enable_metadata_routing=True):
        ea = EuclideanAlignment("cov").set_fit_request(
            subjects=True, X_target_unlabeled=True
        )
        pipe = Pipeline([("ea", ea), ("identity", FunctionTransformer())])
        params = {"X_target_unlabeled": _epochs_from_array(calib)} if calibrate else {}
        aligned = pipe.fit_transform(X, subjects=subjects, **params)

    np.testing.assert_array_equal(X, original)
    for subject in np.unique(subjects):
        mask = subjects == subject
        expected = EuclideanAlignment("cov").fit_transform(X[mask])
        np.testing.assert_allclose(aligned[mask], expected)
        np.testing.assert_allclose(
            _euclid_mean_cov(aligned[mask], "cov"), np.eye(4), atol=1e-8
        )

    test = _trials(seed=10, n_trials=3)
    reference = EuclideanAlignment("cov").fit(calib if calibrate else X)
    np.testing.assert_allclose(pipe.transform(test), reference.transform(test))


def test_euclidean_alignment_target_only():
    """Target calibration must not change the training data or use test trials."""
    X, calib, test = _trials(), _trials(seed=1), _trials(seed=2)
    ea = EuclideanAlignment()
    train = ea.fit_transform(X, X_target_unlabeled=calib)
    np.testing.assert_allclose(train, EuclideanAlignment().fit_transform(X))
    expected = EuclideanAlignment().fit(calib).transform(test)
    np.testing.assert_allclose(ea.transform(test), expected)
    ea.fit(X, X_target_unlabeled=calib)
    np.testing.assert_allclose(ea.transform(test), expected)


def test_euclidean_alignment_ignores_metadata_requested_by_another_step():
    """A downstream request should leave the default pooled alignment unchanged."""
    from sklearn import config_context

    class Recorder(BaseEstimator):
        def fit(self, X, y=None, subjects=None):
            self.train_ = X
            return self

    X = _trials()
    with config_context(enable_metadata_routing=True):
        recorder = Recorder().set_fit_request(subjects=True)
        pipe = Pipeline([("ea", EuclideanAlignment()), ("recorder", recorder)])
        pipe.fit(X, subjects=np.arange(len(X)) % 2)
    np.testing.assert_allclose(recorder.train_, EuclideanAlignment().fit_transform(X))


def test_euclidean_alignment_invalid_metadata():
    X = _trials()
    with pytest.raises(ValueError, match="subjects"):
        EuclideanAlignment().fit_transform(X, subjects=[1, 2])
    with pytest.raises(ValueError, match="subjects"):
        EuclideanAlignment().fit_transform(X[:2], subjects=["A", np.nan])
    with pytest.raises(ValueError, match="channels"):
        EuclideanAlignment().fit(X, X_target_unlabeled=X[:, :2])
    with pytest.raises(ValueError, match="empty"):
        EuclideanAlignment().fit_transform(X, X_target_unlabeled=X[:0])


def test_euclidean_alignment_epochs_matches_ndarray():
    X = _trials(seed=7)
    from_arr = EuclideanAlignment().fit_transform(X)
    from_epochs = EuclideanAlignment().fit_transform(_epochs_from_array(X))
    np.testing.assert_allclose(from_arr, from_epochs, rtol=1e-6, atol=1e-9)


def test_euclidean_alignment_transform_before_fit_raises():
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        EuclideanAlignment().transform(_trials())


def test_euclidean_alignment_bad_ndim_raises():
    with pytest.raises(ValueError, match="n_trials, n_channels, n_times"):
        EuclideanAlignment().fit(np.random.RandomState(0).randn(4, 128))  # 2D, not 3D


def test_euclidean_alignment_is_clonable():
    """EuclideanAlignment follows the sklearn estimator contract (get_params / clone)."""
    from sklearn.base import clone

    al = EuclideanAlignment(estimator="scm")
    assert al.get_params() == {"estimator": "scm"}
    cloned = clone(al)
    assert cloned.get_params() == al.get_params()


def test_set_raw_annotations_with_first_samp_and_meas_date():
    """Trials stay at their trigger samples when ``first_samp > 0``."""
    import datetime

    first_samp, sfreq = 1280, 100.0
    data = np.zeros((2, 3000))
    triggers = [200, 600, 1000]
    data[1, triggers] = 1
    info = mne.create_info(["Cz", "STI"], sfreq, ["eeg", "stim"])
    raw = mne.io.RawArray(data, info, first_samp=first_samp, verbose=False)
    meas_date = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    raw.set_meas_date(meas_date)
    raw.set_annotations(
        mne.Annotations(
            [(first_samp + triggers[0]) / sfreq], [0.1], ["note"], orig_time=meas_date
        )
    )
    raw.annotations.extras = [{"k": "v"}]

    out = SetRawAnnotations({"x": 1}, (0, 1)).transform(raw)

    events, _ = mne.events_from_annotations(out, verbose=False)
    np.testing.assert_array_equal(events[:, 0] - first_samp, triggers)
    assert out.annotations.extras[0] == {"k": "v"}


@pytest.mark.parametrize("stim", [False, True])
def test_set_raw_annotations_cropped_without_meas_date(stim):
    """Keep trial metadata and reject the right trial after cropping."""
    info = mne.create_info(["Cz", "STI"], 100, ["eeg", "stim" if stim else "eeg"])
    data = np.zeros((2, 1000))
    if stim:
        data[1, [200, 600]] = 1
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(
        mne.Annotations(
            [2, 6, 6],
            [0, 0, 0.25],
            ["left", "left", "BAD_blink"],
            extras=[{"trial": 1}, {"trial": 2}, {"blink": 1}],
        )
    )
    raw.crop(tmin=1)
    event_id = {"left": 1}
    SetRawAnnotations(event_id, (0, 1)).transform(raw)
    events = RawToEvents(event_id, (0, 1)).transform(raw)
    epochs = RawToEpochs(
        event_id=event_id, tmin=0, tmax=0.5, baseline=None, reject_by_annotation=True
    ).transform({"raw": raw, "events": events})

    np.testing.assert_array_equal(epochs.events[:, 0], [200])
    np.testing.assert_array_equal(events[:, 0], [200, 600])
    trials = raw.annotations[raw.annotations.description == "left"]
    assert list(trials.extras) == [{"trial": 1}, {"trial": 2}]


def test_strip_non_preserved_annotations():
    from moabb.datasets.preprocessing import _strip_non_preserved_annotations

    raw = mne.io.RawArray(
        np.zeros((1, 200)),
        mne.create_info(["C3"], 100.0, ["eeg"]),
        first_samp=100,
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([0.1, 0.5], [0.1, 0.1], ["trial", "BAD_blink"]))
    _strip_non_preserved_annotations(raw)
    assert list(raw.annotations.description) == ["BAD_blink"]
    np.testing.assert_allclose(raw.annotations.onset, [1.5])
