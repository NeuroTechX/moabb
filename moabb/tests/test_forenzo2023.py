"""Offline tests for the Forenzo2023 loader on small synthetic run files."""

import logging

import numpy as np
import pytest
from scipy.io import savemat

from moabb.datasets import Forenzo2023
from moabb.paradigms import LeftRightImagery, MotorImagery


SFREQ = 1000
CH_NAMES = ["C3", "CZ", "C4"]


def _write_run(root, name, targets, n_trials=None):
    """One run: a trial starts every 6 s, ``targets`` as coded in the release."""
    n_trials = len(targets) if n_trials is None else n_trials
    data = np.random.default_rng(0).normal(scale=10, size=(3, (6 * n_trials + 1) * SFREQ))
    event = [
        {"latency": float((6 * i + 1) * SFREQ), "duration": 3000.0, "type": "TrialStart"}
        for i in range(n_trials)
    ]
    folder = root / "Subject01"
    folder.mkdir(exist_ok=True)
    run = {
        "data": data,
        "labels": np.array(CH_NAMES, dtype=object),
        "targets": np.array(targets, dtype=float),
        "event": event,
        "fs": float(SFREQ),
    }
    savemat(folder / f"Subject01_{name}.mat", {"eeg": run})


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    monkeypatch.setattr(Forenzo2023, "data_path", lambda self, *a, **k: str(tmp_path))
    return tmp_path


def _names(dataset):
    raw = dataset.get_data([1])[1]["0"]["0"]
    return list(raw.annotations.description)


def test_left_right_follow_the_dataset_description(root):
    # KiltHub: "For LR: 1 is right, 2 is left".
    _write_run(root, "Session1_LR_MI_R01", [1, 1, 1, 2, 2])
    expected = ["right_hand"] * 3 + ["left_hand"] * 2
    dataset = Forenzo2023(subjects=[1])
    assert _names(dataset) == expected
    _, labels, _ = LeftRightImagery(resample=100).get_data(dataset, [1])
    assert list(labels) == expected
    assert dataset.metadata.experiment.events == dataset.event_id


def test_up_down_runs_have_no_hand_labels(root):
    # KiltHub: "For UD: 1 is up, 2 is down".
    _write_run(root, "Session1_LR_MI_R01", [2, 2, 2])
    _write_run(root, "Session1_UD_MI_R04", [1, 1, 1, 2, 2])
    dataset = Forenzo2023(subjects=[1], axis="UD")
    expected = ["both_hand"] * 3 + ["rest"] * 2
    assert _names(dataset) == expected
    paradigm = MotorImagery(events=["both_hand", "rest"], n_classes=2, resample=100)
    assert list(paradigm.get_data(dataset, [1])[1]) == expected
    assert not LeftRightImagery().is_valid(dataset)


@pytest.mark.parametrize("targets", [[2, 1, 2], [2]])
def test_trials_without_a_target_are_left_out(root, caplog, targets):
    _write_run(root, "Session1_LR_MI_R01", targets, n_trials=5)
    with caplog.at_level(logging.WARNING, logger="moabb.datasets.forenzo2023"):
        names = _names(Forenzo2023(subjects=[1]))
    assert names == [{1: "right_hand", 2: "left_hand"}[t] for t in targets]
    assert f"5 trials and {len(targets)} target codes" in caplog.text


def test_single_trial_run(root, caplog):
    _write_run(root, "Session1_LR_MI_R01", [2])
    with caplog.at_level(logging.WARNING, logger="moabb.datasets.forenzo2023"):
        assert _names(Forenzo2023(subjects=[1])) == ["left_hand"]
    assert "target codes" not in caplog.text
