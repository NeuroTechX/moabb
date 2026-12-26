"""Liu2024 loader tests (gh-1248, gh-1424).

Subjects 5, 15 and 49 are copies (EDF) or noise-added copies (raw MAT) of
subjects 4, 11 and 47. They are excluded unless ``include_derived_subjects=True``.
The event-array tests use synthetic STI channels. No data is downloaded.
"""

import warnings

import mne
import numpy as np
import pandas as pd
import pytest

from moabb.datasets import Liu2024
from moabb.datasets.liu2024 import LIU2024_DERIVED_SUBJECTS


SFREQ = 500.0
TRIAL_SAMPLES = int(8 * SFREQ)
MI_OFFSET = int(2 * SFREQ)  # value-2 trigger, 2 s after the instruction
BREAK_OFFSET = int(6 * SFREQ)  # value-3 trigger, 4 s after the MI trigger
N_TIMES = 40 * TRIAL_SAMPLES


def _completed_trial_pulses():
    """Triggers of 40 regular trials: 1 (instruction), 2 (MI), 3 (break)."""
    pulses = []
    for start in np.arange(40) * TRIAL_SAMPLES:
        pulses += [
            (int(start), 1),
            (int(start) + MI_OFFSET, 2),
            (int(start) + BREAK_OFFSET, 3),
        ]
    return pulses


def _completed_mi_samples():
    return [int(start) + MI_OFFSET for start in np.arange(40) * TRIAL_SAMPLES]


def _event_array(pulses, event_category=None, stim_values=None):
    data = np.zeros((1, N_TIMES))
    for sample, value in pulses:
        data[0, sample] = value
    raw = mne.io.RawArray(data, mne.create_info(["STI"], SFREQ, "stim"), verbose=False)
    if event_category is None:
        event_category = np.arange(1, 41)
    if stim_values is None:
        stim_values = {2}
    return Liu2024.create_event_array(raw, event_category, stim_values)


def test_create_event_array_uses_completed_mi_stages():
    events = _event_array(_completed_trial_pulses())
    assert events.shape == (40, 3)
    np.testing.assert_array_equal(events[:, 0], _completed_mi_samples())
    np.testing.assert_array_equal(events[:, 1], np.zeros(40))
    np.testing.assert_array_equal(events[:, 2], np.arange(1, 41))


def test_create_event_array_ignores_stray_value2_triggers():
    """sub-20: stray value-2 triggers inside a break shift the first-40 rule."""
    pulses = _completed_trial_pulses()
    pulses += [(20 * TRIAL_SAMPLES + 3101, 2), (20 * TRIAL_SAMPLES + 3103, 2)]
    # Trailing value-2 plateau after the last trial, as in sub-10 and sub-20.
    pulses += [(159_500 + k, 2) for k in range(100)]
    events = _event_array(pulses)
    np.testing.assert_array_equal(events[:, 0], _completed_mi_samples())
    np.testing.assert_array_equal(events[:, 2], np.arange(1, 41))


def test_create_event_array_ignores_interrupted_stage():
    """sub-43: a value-2 trigger cut by the next instruction is not a stage."""
    pulses = _completed_trial_pulses() + [(99_004, 1), (99_005, 2)]
    events = _event_array(pulses)
    np.testing.assert_array_equal(events[:, 0], _completed_mi_samples())


def test_create_event_array_requires_a_4s_mi_stage():
    """A value-3 trigger 2 s after the value-2 trigger does not complete it."""
    pulses = [
        (sample, value)
        for sample, value in _completed_trial_pulses()
        if not (sample == 10 * TRIAL_SAMPLES + BREAK_OFFSET and value == 3)
    ]
    pulses.append((10 * TRIAL_SAMPLES + MI_OFFSET + int(2 * SFREQ), 3))
    with pytest.raises(ValueError, match="completed motor-imagery stages"):
        _event_array(pulses)


@pytest.mark.parametrize(
    ("instr_events", "break_events"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_create_event_array_aligns_optional_stage_events(instr_events, break_events):
    dataset = Liu2024(instr_events=instr_events, break_events=break_events)
    events_df = pd.DataFrame(
        [(1 + i % 2, value) for i in range(40) for value in (1, 2, 3)],
        columns=["trial_type", "value"],
    )
    event_category, _, stim_values = dataset.encoding(events_df)
    pulses = _completed_trial_pulses()
    # sub-20: stray value-1 and value-2 triggers inside breaks, trailing plateau
    pulses += [(19_022, 1), (51_091, 2), (51_093, 2), (83_009, 1)]
    pulses += [(159_500 + k, 2) for k in range(100)]
    events = _event_array(pulses, event_category, stim_values)
    offset = {1: 0, 2: MI_OFFSET, 3: BREAK_OFFSET}
    expected = [
        int(trial * TRIAL_SAMPLES) + offset[value]
        for trial in range(40)
        for value in sorted(stim_values)
    ]
    np.testing.assert_array_equal(events[:, 0], expected)
    np.testing.assert_array_equal(events[:, 2], np.asarray(event_category))


def test_derived_mapping():
    assert LIU2024_DERIVED_SUBJECTS == {5: 4, 15: 11, 49: 47}


def test_default_excludes_derived_subjects():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dataset = Liu2024()
    assert len(dataset.subject_list) == 47
    assert dataset.subject_list == dataset.all_subjects
    assert not set(dataset.subject_list) & set(LIU2024_DERIVED_SUBJECTS)
    assert set(LIU2024_DERIVED_SUBJECTS.values()) <= set(dataset.subject_list)
    assert dataset.metadata.participants.n_subjects == len(dataset.subject_list)


@pytest.mark.parametrize("subject", sorted(LIU2024_DERIVED_SUBJECTS))
def test_requesting_derived_subject_without_flag_raises(subject):
    with pytest.raises(ValueError, match="include_derived_subjects=True"):
        Liu2024(subjects=[1, subject])


def test_opt_in_loads_all_50_and_warns():
    with pytest.warns(UserWarning, match=r"5 \(from 4\), 15 \(from 11\), 49 \(from 47\)"):
        dataset = Liu2024(include_derived_subjects=True)
    assert dataset.subject_list == list(range(1, 51))
    with pytest.warns(UserWarning):
        dataset = Liu2024(subjects=[5], include_derived_subjects=True)
    assert dataset.subject_list == [5]


def test_source_subjects_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dataset = Liu2024(subjects=[4, 11, 47])
    assert dataset.subject_list == [4, 11, 47]
