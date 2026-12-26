"""Offline tests for the Ma2022 loader on a small synthetic BIDS tree."""

import json
import warnings
from unittest.mock import Mock

import mne
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from moabb.datasets import Ma2022
from moabb.datasets.download import NemarDownloadError
from moabb.datasets.ma2022 import (
    _EXCLUDED_SESSIONS,
    MA2022_CH_NAMES,
    MA2022_DUPLICATED_SESSIONS,
)
from moabb.paradigms import MotorImagery


N_SESSIONS = 5


def _write_subject(root, subject):
    """Five 12 s sessions; F3 is flagged bad in session 2."""
    signal = 20e-6 * np.sin(2 * np.pi * 10 * np.arange(3000) / 250)
    for session in range(1, N_SESSIONS + 1):
        folder = root / f"sub-{subject:03d}" / f"ses-{session:02d}" / "eeg"
        folder.mkdir(parents=True)
        stem = f"sub-{subject:03d}_ses-{session:02d}_task-motorimagery"
        raw = mne.io.RawArray(
            np.tile(signal, (32, 1)),
            mne.create_info(MA2022_CH_NAMES, 250, "eeg"),
            verbose=False,
        )
        mne.export.export_raw(folder / f"{stem}_eeg.edf", raw, verbose=False)
        rows = "".join(
            f"{ch}\tEEG\tµV\t{'bad' if ch == 'F3' and session == 2 else 'good'}\n"
            for ch in MA2022_CH_NAMES
        )
        (folder / f"{stem}_channels.tsv").write_text("name\ttype\tunits\tstatus\n" + rows)
        (folder / f"{stem}_events.tsv").write_text(
            "onset\tduration\ttrial_type\tvalue\tsample\n"
            "0\t4\tright_hand\t2\t0\n"
            "4\t4\tleft_hand\t1\t1000\n"
            "8\t4\tright_hand\t2\t2000\n"
        )


@pytest.fixture
def bids_root(tmp_path):
    """A BIDS tree with subject 3."""
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "Synthetic Ma2022", "BIDSVersion": "1.7.0"})
    )
    (root / "task-motorimagery_eeg.json").write_text(
        json.dumps(
            {
                "TaskName": "motorimagery",
                "RecordingType": "epoched",
                "EpochLength": 4.0,
                "SamplingFrequency": 250,
                "PowerLineFrequency": 50,
                "EEGReference": "M1",
            }
        )
    )
    (root / "participants.tsv").write_text("participant_id\tsex\tage\nsub-003\tF\t23\n")
    _write_subject(root, 3)
    return root


@pytest.fixture
def dataset(bids_root, monkeypatch):
    ds = Ma2022(subjects=[3])
    monkeypatch.setattr(ds, "_download_nemar", lambda *a, **k: str(bids_root))
    return ds


def test_metadata():
    ds = Ma2022()
    assert ds.code == "Ma-edf-clean2022"
    with pytest.warns(UserWarning, match="same recording"):
        assert Ma2022(include_duplicated_sessions=True).code == "Ma-edf2022"
    with pytest.raises(TypeError, match="include_duplicated_sessions"):
        Ma2022(include_duplicated_sessions="False")
    assert ds.nemar_id == "nm000288"
    assert ds.interval == [0, 3.996]
    assert ds.METADATA.file_format == "EDF"


def test_download_requests_raw_bids_for_the_subject(bids_root, monkeypatch):
    download = Mock(return_value=str(bids_root))
    monkeypatch.setattr("moabb.datasets.base.nemar_dl", download)
    ds = Ma2022(subjects=[3])
    paths = ds.data_path(3)
    assert download.call_args.args == ("nm000288", "Ma-edf2022")
    assert download.call_args.kwargs["subject"] == "003"
    assert download.call_args.kwargs["scope"] == "raw"
    assert [p.parent.parent.name for p in paths] == [
        f"ses-{i:02d}" for i in range(1, N_SESSIONS + 1)
    ]
    with pytest.raises(ValueError, match="Invalid subject"):
        ds.data_path(2)


def test_nemar_failure_is_raised(monkeypatch):
    ds = Ma2022(subjects=[3])
    monkeypatch.setattr(
        ds, "_download_nemar", Mock(side_effect=NemarDownloadError("unavailable"))
    )
    with pytest.raises(NemarDownloadError, match="unavailable"):
        ds.get_data([3], cache_config={"use": False})


@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_session_count_is_checked(bids_root, dataset, change):
    edf = next(bids_root.glob("sub-003/ses-01/eeg/*.edf"))
    if change == "missing":
        edf.unlink()
    else:
        edf.with_name(edf.name.replace("_eeg", "_run-02_eeg")).write_bytes(
            edf.read_bytes()
        )
    with pytest.raises(FileNotFoundError, match="five EDF sessions"):
        dataset.data_path(3)


@pytest.mark.parametrize("epoched", [True, False])
def test_get_data(dataset, bids_root, epoched):
    if epoched:
        # The session JSON inherits RecordingType from the task JSON.
        edf = next(bids_root.glob("sub-003/ses-01/eeg/*.edf"))
        edf.with_suffix(".json").write_text('{"RecordingDuration": 12}')
    else:
        sidecar = bids_root / "task-motorimagery_eeg.json"
        metadata = json.loads(sidecar.read_text())
        del metadata["RecordingType"], metadata["EpochLength"]
        sidecar.write_text(json.dumps(metadata))
    sessions = dataset.get_data([3], cache_config={"use": False})[3]
    assert list(sessions) == [str(i) for i in range(N_SESSIONS)]
    for session, runs in sessions.items():
        raw = runs["0"]
        edf = next(bids_root.glob(f"sub-003/ses-{int(session) + 1:02d}/eeg/*.edf"))
        with mne.io.read_raw_edf(edf) as original:
            assert_array_equal(raw.get_data(), original.get_data())
        edges = raw.annotations.description == "EDGE boundary"
        assert_array_equal(raw.annotations.onset[edges], [4, 8])
        assert raw.ch_names == MA2022_CH_NAMES
        assert raw.info["sfreq"] == 250
        assert raw.info["bads"] == (["F3"] if session == "1" else [])
        assert all(np.isfinite(ch["loc"][:3]).all() for ch in raw.info["chs"])
        assert_allclose(np.abs(raw.get_data(picks=["C3"])).max(), 20e-6, rtol=0.003)
        events, _ = mne.events_from_annotations(raw, event_id=dataset.event_id)
        assert_array_equal(events[:, 0], [0, 1000, 2000])
        assert_array_equal(events[:, 2], [2, 1, 2])


def test_incomplete_epochs_raise(dataset, bids_root):
    events = next(bids_root.glob("sub-003/ses-01/eeg/*events.tsv"))
    events.write_text(events.read_text().replace("2000", "2100"))
    with pytest.raises(ValueError, match="contiguous"):
        dataset.get_data([3], cache_config={"use": False})


def test_paradigm(dataset):
    channels = [ch for ch in MA2022_CH_NAMES if ch != "F3"]
    paradigm = MotorImagery(n_classes=2, channels=channels)
    X, y, metadata = paradigm.get_data(dataset, [3], cache_config={"use": False})
    assert X.shape == (3 * N_SESSIONS, len(channels), 1000)
    assert_array_equal(y, ["right_hand", "left_hand", "right_hand"] * N_SESSIONS)
    assert metadata["session"].nunique() == N_SESSIONS


def test_duplicated_sessions_are_well_formed():
    keys = [key for pair in MA2022_DUPLICATED_SESSIONS for key in pair]
    assert len(keys) == len(set(keys)) == 18
    assert {subject for subject, _ in keys} <= set(Ma2022().all_subjects)
    assert {session for _, session in keys} <= {str(i) for i in range(N_SESSIONS)}
    assert Ma2022().metadata.participants.n_subjects == 25
    # No recording may be loaded twice, and none under two subject numbers.
    for first, second in MA2022_DUPLICATED_SESSIONS:
        assert second in _EXCLUDED_SESSIONS
        assert (first in _EXCLUDED_SESSIONS) == (first[0] != second[0])


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize(
    "subject, kept", [(1, ["0", "1", "2", "4"]), (15, ["0", "1", "2"]), (16, ["4"])]
)
def test_duplicated_sessions_are_left_out(
    bids_root, tmp_path, monkeypatch, subject, kept, use_cache
):
    _write_subject(bids_root, subject)
    monkeypatch.setattr(Ma2022, "_download_nemar", lambda *a, **k: str(bids_root))
    config = {"use": use_cache, "save_raw": use_cache, "path": str(tmp_path / "cache")}
    everything = [str(i) for i in range(N_SESSIONS)]

    # The opt-in runs first: its cache must not bring the sessions back.
    with pytest.warns(UserWarning, match="same recording"):
        dataset = Ma2022(subjects=[subject], include_duplicated_sessions=True)
    assert list(dataset.get_data(cache_config=config)[subject]) == everything

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Ma2022 holds")
        dataset = Ma2022(subjects=[subject])
    assert list(dataset.get_data(cache_config=config)[subject]) == kept

    # ``sessions`` narrows the default selection and cannot widen it.
    dataset = Ma2022(subjects=[subject], sessions=[kept[0], 3])
    assert list(dataset.get_data(cache_config=config)[subject]) == kept[:1]


def test_requesting_only_duplicated_sessions_raises():
    with pytest.raises(ValueError, match="include_duplicated_sessions=True"):
        Ma2022(subjects=[16], sessions=[0, "1"])
    assert Ma2022(subjects=[3, 16], sessions=[0]).subject_list == [3, 16]


def test_saved_scores_respect_session_selection(bids_root, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier

    from moabb.evaluations import CrossSessionEvaluation
    from moabb.paradigms import LeftRightImagery

    _write_subject(bids_root, 1)
    monkeypatch.setattr(Ma2022, "_download_nemar", lambda *a, **k: str(bids_root))

    def sessions(dataset):
        evaluation = CrossSessionEvaluation(
            paradigm=LeftRightImagery(channels=["C3", "Cz", "C4"], scorer="accuracy"),
            datasets=[dataset],
            hdf5_path=tmp_path,
        )
        return sorted(evaluation.process({"dummy": DummyClassifier()}).session)

    with pytest.warns(UserWarning, match="same recording"):
        full = Ma2022(subjects=[1], include_duplicated_sessions=True)
    assert sessions(full) == ["0", "1", "2", "3", "4"]
    assert sessions(Ma2022(subjects=[1])) == ["0", "1", "2", "4"]
