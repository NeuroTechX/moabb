"""Offline tests for the Sun2026 loader (OpenNeuro ds007221, Graz task).

A small BIDS tree with the release's layout replaces the download: BrainVision
files with 69 channels typed as EEG, event files that start with a byte order
mark, and recordings stored 1e6 times too large.
"""

import json
from unittest.mock import Mock

import numpy as np
import pybv
import pytest
from numpy.testing import assert_allclose

import moabb.datasets.sun2026 as sun2026
from moabb.datasets import Sun2026
from moabb.datasets.base import generate_summary_table
from moabb.paradigms import LeftRightImagery, MotorImagery


SFREQ = 100
LABELS = ["rest", "left_hand", "feet", "right_hand"]
EXTRA = ["M1", "M2", "CB1", "CB2", "HEO", "VEO", "EKG", "EMG", "Trigger"]
CH_NAMES = [ch.upper() for ch in sun2026._EEG_CHANNELS] + EXTRA


def _write_run(root, stem, seed, scale=1.0):
    """One run with four trials; ``scale=1`` writes microvolts as if volts."""
    folder, name = (root / stem).parent, stem.rsplit("/", 1)[1]
    folder.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(seed).normal(scale=10, size=(69, 40 * SFREQ))
    pybv.write_brainvision(
        data=data * scale,
        sfreq=SFREQ,
        ch_names=CH_NAMES,
        fname_base=f"{name}_eeg",
        folder_out=str(folder),
        unit="µV",
        fmt="binary_float32",
    )
    onsets = [3 + 8 * k for k in range(4)]
    events = "onset\tduration\ttrial_type\tvalue\tsample\n" + "".join(
        f"{onset}\t0.0\t{label}\t{sun2026._EVENTS[label]}\t{onset * SFREQ}\n"
        for onset, label in zip(onsets, LABELS)
    )
    (root / f"{stem}_events.tsv").write_text(events, encoding="utf-8-sig")
    channels = "name\ttype\tunits\n" + "".join(f"{ch}\tEEG\tV\n" for ch in CH_NAMES)
    (root / f"{stem}_channels.tsv").write_text(channels, encoding="utf-8-sig")
    (root / f"{stem}_eeg.json").write_text(
        json.dumps({"TaskName": "graz", "SamplingFrequency": SFREQ})
    )
    return data


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Subject 1 with one run in the ward and two in the laboratory."""
    monkeypatch.setattr(sun2026, "_N_RUNS", {(1, 1): 1, (1, 2): 2})
    monkeypatch.setattr(Sun2026, "_download_subject", lambda self, *a, **k: str(tmp_path))
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "ds007221", "BIDSVersion": "1.0.0"})
    )
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\tsex\tdominant_hand\tsource\nsub-01\t23\tM\tR\tgraz\n"
    )
    return tmp_path


@pytest.fixture
def signals(root):
    stems = Sun2026._run_stems(1)
    # The last run has a correct amplitude, as after a corrected release.
    return [_write_run(root, s, i, 1e-6 if i == 2 else 1) for i, s in enumerate(stems)]


def test_sessions_channels_events_and_unit(signals):
    data = Sun2026(subjects=[1]).get_data([1])[1]
    assert {session: list(runs) for session, runs in data.items()} == {
        "0ward": ["0"],
        "1lab": ["0", "1"],
    }
    raws = [data["0ward"]["0"], data["1lab"]["0"], data["1lab"]["1"]]
    for raw, signal in zip(raws, signals):
        eeg = raw.copy().pick("eeg")
        assert eeg.ch_names == sun2026._EEG_CHANNELS
        assert_allclose(eeg.get_data(), signal[:60] * 1e-6, atol=1e-11)
        assert np.isfinite([ch["loc"][:3] for ch in eeg.info["chs"]]).all()
        assert list(raw.annotations.description) == LABELS
        assert_allclose(raw.annotations.onset, [3, 11, 19, 27])


def test_other_channels(signals):
    raw = Sun2026(subjects=[1], return_all_modalities=True).get_data([1])[1]["0ward"]["0"]
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    assert {ch: t for ch, t in types.items() if t != "eeg"} == sun2026._CHANNEL_TYPES
    assert_allclose(raw.get_data(picks="eog"), signals[0][64:66] * 1e-6, atol=1e-11)


def test_paradigms(signals):
    dataset = Sun2026(subjects=[1])
    X, labels, metadata = MotorImagery(n_classes=4).get_data(dataset, [1])
    assert X.shape == (12, 60, 4 * SFREQ + 1)
    assert list(labels) == LABELS * 3
    assert metadata.groupby("session").size().to_dict() == {"0ward": 4, "1lab": 8}
    _, labels, metadata = LeftRightImagery().get_data(Sun2026([1], sessions=[1]), [1])
    assert list(labels) == ["left_hand", "right_hand"] * 2
    assert set(metadata["session"]) == {"1lab"}


def test_additional_metadata(signals):
    table = Sun2026(subjects=[1]).get_additional_metadata(1, "1lab", "1")
    assert list(table["trial_type"]) == LABELS
    assert set(table["session"]) == {"1lab"} and set(table["run"]) == {"1"}


def test_missing_run_raises(signals, root):
    (root / f"{Sun2026._run_stems(1)[1]}_eeg.vhdr").unlink()
    with pytest.raises(FileNotFoundError, match="ses-02_task-graz_run-01"):
        Sun2026(subjects=[1]).get_data([1])


def test_release_inventory():
    stems = {subject: Sun2026._run_stems(subject) for subject in range(1, 15)}
    assert Sun2026().subject_list == list(stems)
    for subject, runs in stems.items():
        assert len(runs) * 40 == (520 if subject in (4, 13) else 480)
    row = generate_summary_table("imagery", datasets=[Sun2026]).loc["Sun2026"]
    assert float(row["Total_trials"]) == 6800
    assert float(row["#Trials / class"]) == 121.43
    assert stems[4][-1] == "sub-04/ses-02/eeg/sub-04_ses-02_task-graz_run-07"
    assert "sub-13/ses-01/eeg/sub-13_ses-01_task-graz_run-07" in stems[13]
    assert Sun2026().metadata.experiment.events == Sun2026().event_id


def test_upstream_download(tmp_path, monkeypatch):
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    calls = []
    monkeypatch.setattr(
        sun2026, "data_dl", lambda url, sign, fname, **kw: calls.append((url, fname))
    )
    root = Sun2026()._download_subject(4, str(tmp_path), False, None, None)
    assert root == str(tmp_path / "MNE-sun2026-data")
    assert all(url == f"{sun2026._S3_BASE}/{fname}" for url, fname in calls)
    assert len(calls) == 3 + 13 * 7
    assert sum(fname.endswith("_eeg.eeg") for _, fname in calls) == 13


def test_nemar_download_fetches_only_the_graz_task(tmp_path, monkeypatch):
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")
    transport = Mock()
    monkeypatch.setattr("moabb.datasets.download.nemar.download", transport)
    Sun2026()._download_subject(3, tmp_path, True, False, "ERROR")
    transport.assert_called_once_with(
        dataset="on007221",
        target_dir=tmp_path / "MNE-sun2026-data" / "on007221",
        subject="03",
        trust_existing=False,
        scope="raw",
        datatype="eeg",
        task="graz",
    )
