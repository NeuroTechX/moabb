"""Regression test for the GuttmannFlury2025 MI/ME epoch window (#1416).

The ``Trig`` channel marks fixation onset, about 2.18 s before the left/right
cue.  Epochs built from the Trig events must start at the cue and cover the
4 s task period, not the fixation cross.
"""

import mne
import numpy as np
import pytest

import moabb.datasets.guttmann_flury2025 as gf
from moabb.datasets import GuttmannFlury2025_ME, GuttmannFlury2025_MI
from moabb.datasets.preprocessing import SetRawAnnotations


_SFREQ = 1000.0
_N_TIMES = 16_000
_TRIG_SAMPLES = [1_000, 8_000]
_CUE_OFFSET = 2_180  # cue follows the Trig pulse by 2.18 s
_CUE_SAMPLES = [sample + _CUE_OFFSET for sample in _TRIG_SAMPLES]
_CLASSES = [1, 2]
# EEG + EOG + mastoid/cerebellar misc + the Trig stim channel of the BDF.
_CHANNELS = ["C3", "C4", "CZ", "HEO", "M1", "M2", "CB1", "CB2", "Trig"]
_CH_TYPES = ["eeg", "eeg", "eeg", "eog", "misc", "misc", "misc", "misc", "stim"]


def _synthetic_raw():
    """Fixation epoch (-1), 4 s task window (+1) and rest (0) per trial."""
    eeg = np.full(_N_TIMES, -1e-6)
    for i, cue in enumerate(_CUE_SAMPLES):
        eeg[cue : cue + 4001] = 1e-6  # [cue, cue + 4 s], tmax inclusive
        stop = _TRIG_SAMPLES[i + 1] if i + 1 < len(_TRIG_SAMPLES) else _N_TIMES
        eeg[cue + 4001 : stop] = 0.0
    data = np.tile(eeg, (len(_CHANNELS), 1))
    data[-1] = 0.0
    for trig, code in zip(_TRIG_SAMPLES, _CLASSES):
        data[-1, trig : trig + 2] = code
    info = mne.create_info(_CHANNELS, _SFREQ, _CH_TYPES)
    return mne.io.RawArray(data, info, verbose=False)


@pytest.mark.parametrize(
    "cls, paradigm",
    [(GuttmannFlury2025_MI, "MI"), (GuttmannFlury2025_ME, "ME")],
    ids=["MI", "ME"],
)
def test_epoch_window_starts_at_cue(cls, paradigm, tmp_path, monkeypatch):
    ds = cls()
    assert ds.interval == [2.18, 6.18]
    synth = _synthetic_raw()
    monkeypatch.setattr(gf, "_data_path_for_paradigm", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(mne.io, "read_raw_bdf", lambda *a, **k: synth.copy())
    bdf = tmp_path / "Sess01" / f"{paradigm}011.bdf"
    bdf.parent.mkdir(parents=True)
    bdf.write_bytes(b"")

    raw = ds._get_single_subject_data(1)["0"]["0"]

    # Events are still the Trig pulses at fixation onset.
    events = mne.find_events(raw, stim_channel="STIM", shortest_event=0, verbose=False)
    np.testing.assert_array_equal(events[:, 0], _TRIG_SAMPLES)
    np.testing.assert_array_equal(events[:, 2], _CLASSES)

    # The default epoch starts 2.18 s after the Trig pulse (at the cue) and
    # contains only the task window, never the preceding fixation cross.
    epochs = mne.Epochs(
        raw,
        events,
        tmin=ds.interval[0],
        tmax=ds.interval[1],
        baseline=None,
        picks="eeg",
        preload=True,
        verbose=False,
    )
    data = epochs.get_data()
    assert data.shape == (len(_TRIG_SAMPLES), 3, 4001)
    np.testing.assert_allclose(data, 1e-6)

    # The paradigm's SetRawAnnotations step shifts the annotations the same way.
    annotated = SetRawAnnotations(ds.event_id, ds.interval).transform(raw.copy())
    onsets = annotated.annotations.onset
    np.testing.assert_allclose(onsets, np.array(_CUE_SAMPLES) / _SFREQ)
    np.testing.assert_allclose(annotated.annotations.duration, 4.0)
    assert list(annotated.annotations.description) == ["left_hand", "right_hand"]
