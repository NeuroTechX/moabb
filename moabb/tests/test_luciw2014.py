"""Luciw2014 (WAY-EEG-GAL) loader on synthetic HS/AllLifts files; no download."""

import numpy as np
import pytest
import scipy.io as sio

from moabb.datasets import Luciw2014
from moabb.paradigms import CognitiveTask


SFREQ = 500
CHANNELS = ["C3", "Cz", "C4"]
# Series 1..9 block types as in participant 1 (1 weight, 2 friction, 3 mixed).
BLOCK_TYPES = [1, 2, 3, 1, 3, 2, 1, 1, 1]
COLUMNS = [
    "Run", "BlockType", "CurW", "CurS", "PrevW", "PrevS", "StartTime", "LEDOn",
    "LEDOff", "tHandStart", "tFirstDigitTouch", "tBothStartLoadPhase",
    "tLiftOff", "tReplace", "tBothReleased", "tHandStop",
]  # fmt: skip


def _lift(run, block, start, hand_start=2.3, hand_stop=8.0):
    # Times after StartTime are relative to a window starting LEDOn (2 s) before the cue.
    return [run, block, 4, 3, np.nan, np.nan, start, 2.0, 6.0, hand_start,
            3.2, 3.3, 3.5, 7.0, 7.3, hand_stop]  # fmt: skip


@pytest.fixture
def fake_files(tmp_path):
    rows = []
    for series, block in enumerate(BLOCK_TYPES, start=1):
        rows += [
            _lift(series, block, 2.0),
            # Previous hand stop (2.0 - 2 + 8.0 = 8.0 s) is 0.5 s before this
            # cue (8.5 s): no rest event.
            _lift(series, block, 8.5),
            # Hand starts 0.1 s before the cue: no rest event.
            _lift(series, block, 17.0, hand_start=1.9),
        ]
    lifts = tmp_path / "P1_AllLifts.mat"
    sio.savemat(
        lifts,
        {"P": {"AllLifts": np.array(rows), "ColNames": np.array(COLUMNS, dtype=object)}},
    )
    n_samples = 25 * SFREQ
    files = [str(lifts)]
    for series in range(1, 10):
        # Sample k of every channel holds k counts (0.1 uV each).
        sig = np.tile(np.arange(n_samples, dtype=np.float32)[:, None], (1, 3))
        names = np.array(CHANNELS, dtype=object)
        path = tmp_path / f"HS_P1_S{series}.mat"
        eeg = {"names": names, "sig": sig, "samplingrate": SFREQ}
        sio.savemat(path, {"hs": {"eeg": eeg}})
        files.append(str(path))
    return files


@pytest.fixture
def dataset(fake_files, monkeypatch):
    monkeypatch.setattr(Luciw2014, "data_path", lambda self, subject: fake_files)
    return Luciw2014(subjects=[1])


def test_runs_events_and_units(dataset):
    runs = dataset.get_data()[1]["0"]
    assert list(runs) == [
        "0weight", "1friction", "2mixed", "3weight", "4mixed",
        "5friction", "6weight", "7weight", "8weight",
    ]  # fmt: skip
    raw = runs["0weight"]
    # 1 count = 0.1 uV.
    np.testing.assert_allclose(raw.get_data()[0, :3], [0.0, 1e-7, 2e-7])

    ann = raw.annotations
    assert set(ann.description) == {"right_hand", "rest"}
    np.testing.assert_allclose(
        ann.onset[ann.description == "right_hand"], [2.3, 8.8, 16.9]
    )
    # Only the first lift has a movement-free second before its cue.
    np.testing.assert_allclose(ann.onset[ann.description == "rest"], [1.0])
    # The object labels survive get_data's annotation rebuild.
    assert ann.extras[0] == {
        "weight_g": 660,
        "surface": "sandpaper",
        "prev_weight_g": None,
        "prev_surface": None,
    }


def _write_lifts(tmp_path, rows):
    path = tmp_path / "P1_AllLifts.mat"
    sio.savemat(
        path,
        {
            "P": {
                "AllLifts": np.array(rows, dtype=float),
                "ColNames": np.array(COLUMNS, dtype=object),
            }
        },
    )
    return str(path)


def test_empty_series_raises_clear_error(fake_files, monkeypatch, tmp_path):
    rows = [_lift(s, b, 2.0) for s, b in enumerate(BLOCK_TYPES, start=1) if s != 9]
    files = [_write_lifts(tmp_path, rows)] + fake_files[1:]
    monkeypatch.setattr(Luciw2014, "data_path", lambda self, subject: files)
    with pytest.raises(ValueError, match="no lifts for series 9"):
        Luciw2014(subjects=[1]).get_data()


def test_missing_current_codes_are_tolerated(fake_files, monkeypatch, tmp_path):
    # One lift per series so every series still has rows; first lift lacks codes.
    rows = [[*_lift(s, b, 2.0)] for s, b in enumerate(BLOCK_TYPES, start=1)]
    rows[0][2] = np.nan
    rows[0][3] = np.nan
    files = [_write_lifts(tmp_path, rows)] + fake_files[1:]
    monkeypatch.setattr(Luciw2014, "data_path", lambda self, subject: files)
    runs = Luciw2014(subjects=[1]).get_data()[1]["0"]
    extras = runs["0weight"].annotations.extras
    assert extras[0]["weight_g"] is None
    assert extras[0]["surface"] is None


def test_cognitive_task_epochs_follow_hand_start(dataset):
    X, labels, meta = CognitiveTask(fmin=0.1, fmax=200).get_data(dataset, [1])
    assert sorted(labels) == ["rest"] * 9 + ["right_hand"] * 27
    assert X.shape[:2] == (36, 3)
    assert meta["run"].nunique() == 9
