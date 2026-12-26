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


def test_task_and_axis_have_separate_caches(root):
    config = {"use": True, "save_raw": True, "path": str(root / "cache")}
    for task, axis, targets, labels in [
        ("MI", "LR", [1, 2], ["right_hand", "left_hand"]),
        ("OSA", "LR", [2, 1], ["left_hand", "right_hand"]),
        ("MI", "UD", [1, 2], ["both_hand", "rest"]),
    ]:
        _write_run(root, f"Session1_{axis}_{task}_R01", targets)
        ds = Forenzo2023(task=task, axis=axis, subjects=[1])
        raw = ds.get_data([1], cache_config=config)[1]["0"]["0"]
        assert list(raw.annotations.description) == labels
        assert ds.metadata.experiment.events == ds.event_id
        assert set(ds.metadata.experiment.class_labels) == set(labels)
    assert Forenzo2023().metadata.experiment.events == {"left_hand": 2, "right_hand": 1}


def test_missing_target_inside_run_does_not_shift_following_labels(root, caplog):
    _write_run(root, "Session1_LR_MI_R01", [1, np.nan, 2])
    assert _names(Forenzo2023(subjects=[1])) == ["right_hand", "left_hand"]
    assert "target code" in caplog.text


def test_two_dimensional_targets(root):
    _write_run(root, "Session1_2D_MIOSA1_R01", [1, 2, 3, 4])
    ds = Forenzo2023(task="MIOSA1", axis="2D", subjects=[1])
    assert _names(ds) == ["right_hand", "left_hand", "both_hand", "rest"]
    assert ds.metadata.experiment.n_classes == 4


@pytest.mark.parametrize("option", [{"axis": "bad"}, {"task": "unknown"}])
def test_unknown_selection(option):
    with pytest.raises(ValueError, match="Unknown Forenzo2023"):
        Forenzo2023(**option)


def test_missing_latency_does_not_create_trial_at_zero(monkeypatch, caplog):
    run = {
        "data": np.zeros((3, 3000)),
        "labels": CH_NAMES,
        "targets": [1, 2],
        "event": [{}, {"latency": 1000}],
    }
    monkeypatch.setattr("moabb.datasets.forenzo2023.read_mat", lambda _: run)
    raw = Forenzo2023()._load_mat_run("test.mat")
    stim = raw.get_data(picks="stim")[0]
    np.testing.assert_array_equal(np.flatnonzero(stim), [1000])
    assert stim[1000] == 2
    assert "invalid trial latency" in caplog.text
