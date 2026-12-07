"""BNCI2015_005 (covert shifts of attention) loader on a synthetic file; no download."""

import numpy as np
import pytest
import scipy.io as sio

from moabb.datasets import BNCI2015_005
from moabb.datasets.bnci import bnci_2015
from moabb.paradigms import CognitiveTask


SFREQ = 200
CHANNELS = ["PO7", "Oz", "PO8", "EOGv", "EOGh"]
# A 1 s file without trials, then two runs of 20 s and 15 s.
RUN_LENGTHS = [200, 4000, 3000]
# One row per cue: sample (counted from 1, as MATLAB does), cued direction, target
# latency (ms), valid cue, hit and response latency (ms). NaN means no response.
TRIALS = [
    (401, 1, 2145, 1, 1.0, 700.0),  # kept, 1 s into run 0
    (1401, 4, 645, 1, np.nan, np.nan),  # target too early
    (2401, 6, 2000, 0, 0.0, 950.0),  # kept, 11 s into run 0
    (4601, 2, 2150, 1, np.nan, np.nan),  # kept, 2 s into run 1
    (5601, 3, 1500, 1, 1.0, 800.0),  # target too early
    (6601, 0, 2200, 1, 1.0, 800.0),  # no trial information
]


def _write_file(path, run_lengths=RUN_LENGTHS):
    sample, cue, target_latency, valid_cue, hit, latency = map(np.array, zip(*TRIALS))
    n_samples = sum(RUN_LENGTHS)
    # Sample k of every channel holds k microvolts.
    signal = np.tile(np.arange(n_samples, dtype=float)[:, None], (1, len(CHANNELS)))
    mrk = {
        "event": {
            "target_latency": target_latency,
            "valid_cue": valid_cue,
            "ishit": hit,
            "latency": latency,
        }
    }
    if run_lengths is not None:
        mrk["T"] = np.array(run_lengths)
    data = {
        "X": signal,
        "fs": SFREQ,
        "clab": np.array(CHANNELS, dtype=object),
        "trial": sample,
        "y": cue,
    }
    sio.savemat(path, {"data": data, "mrk": mrk})
    return str(path)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    path = _write_file(tmp_path / "covert.mat")
    monkeypatch.setattr(bnci_2015, "data_path", lambda *args, **kwargs: [path])
    return BNCI2015_005(subjects=[1])


def test_runs_events_and_units(dataset):
    runs = dataset.get_data()[1]["0"]
    # The file without trials is not a run.
    assert list(runs) == ["0", "1"]
    raw = runs["0"]
    assert raw.info["sfreq"] == SFREQ
    assert raw.get_channel_types() == ["eeg", "eeg", "eeg", "eog", "eog"]
    assert raw.n_times == 4000
    # Run 0 starts at sample 200 of the file, and 1 uV is 1e-6 V.
    np.testing.assert_allclose(raw.get_data()[0, :3], [200e-6, 201e-6, 202e-6])

    # An event starts 0.5 s after its cue and lasts 1.5 s: the default window.
    ann = raw.annotations
    assert list(ann.description) == ["top", "upper_left"]
    np.testing.assert_allclose(ann.onset, [1.5, 11.5])
    np.testing.assert_allclose(ann.duration, 1.5)
    assert ann.extras[0] == {
        "target_latency_ms": 2145.0,
        "valid_cue": True,
        "hit": True,
        "response_latency_ms": 700.0,
    }
    assert ann.extras[1] == {
        "target_latency_ms": 2000.0,
        "valid_cue": False,
        "hit": False,
        "response_latency_ms": 950.0,
    }

    ann = runs["1"].annotations
    assert list(ann.description) == ["upper_right"]
    np.testing.assert_allclose(ann.onset, [2.5])
    # No response in this trial.
    assert ann.extras[0]["hit"] is None
    assert ann.extras[0]["response_latency_ms"] is None


@pytest.mark.parametrize("run_lengths", [None, [100, 100]])
def test_unusable_run_lengths_give_one_run(tmp_path, run_lengths):
    """Without ``mrk.T``, or when it does not add up, the file is one run."""
    path = _write_file(tmp_path / "covert.mat", run_lengths=run_lengths)
    raws, event_id = bnci_2015._convert_covert_attention(path)
    assert len(raws) == 1
    assert raws[0].n_times == sum(RUN_LENGTHS)
    np.testing.assert_allclose(raws[0].annotations.onset, [2.0, 12.0, 23.0])
    assert event_id == BNCI2015_005().event_id


def test_cognitive_task_epochs_follow_kept_cues(dataset):
    X, labels, meta = CognitiveTask().get_data(dataset, [1])
    assert list(labels) == ["top", "upper_left", "upper_right"]
    # The two EOG channels are left out.
    assert X.shape[:2] == (3, 3)
    assert list(meta["run"]) == ["0", "0", "1"]
