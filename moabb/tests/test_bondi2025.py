"""Offline tests for Bondi2025 and its paced imagery marker parser."""

from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import mne
import numpy as np
import pandas as pd
import pytest

from moabb.datasets import Bondi2025
from moabb.datasets._bondi_events import group_imagery_trials
from moabb.datasets.download import NemarDownloadError
from moabb.paradigms import LeftRightImagery, MotorImagery


_CLASSES = [("left_hand", 4), ("right_hand", 2), ("right_foot", 6)]


def _write_run(folder, *, bids=True, fault=None):
    """Write synthetic BrainVision files and optional BIDS sidecars."""
    base = folder / ("test_eeg" if bids else "Subject01_task1_preproc")
    sensors = Bondi2025.METADATA.acquisition.sensors
    channels = "\n".join(f"Ch{i}={name},,,µV" for i, name in enumerate(sensors, 1))
    base.with_suffix(".vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={base.name}.eeg\nMarkerFile={base.name}.vmrk\n"
        "DataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        "NumberOfChannels=64\nSamplingInterval=4000\n"
        f"[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n{channels}\n",
        encoding="utf-8",
    )
    with base.with_suffix(".eeg").open("wb") as f:
        values = np.zeros(64, dtype="<f4")
        values[0], values[31] = 7.25, -12
        f.write(values.tobytes())
        f.truncate(64 * 4 * (302 * 250 - (fault == "truncated")))

    # Source uses 1-based BrainVision positions and 0-based BIDS samples.
    rows = [
        (0, "instruction_motor_execution", "S 32", "Stimulus", 1),
        (100, "fmri_volume_trigger", "R128", "Response", 1),
        (500, "right_hand_motor_execution", "S 1", "Stimulus", 1),
        (600, "bcg_r_peak", "R", "Pulse Artifact", 1),
        (700, "bad_interval", "Userdefined", "Bad Interval", 78),
    ]
    for i, (label, code) in enumerate(_CLASSES * 4):
        if i == 0 and fault == "block":
            continue
        cue = (5 + 25 * i) * 250
        rows.append((cue, "instruction_motor_imagery", "S 48", "Stimulus", 1))
        for j in range(4):
            for beat in range(6):
                if not (i or j) and beat == 2 and fault == "missing":
                    continue
                row = (
                    cue + 1000 + j * 1250 + beat * 125,
                    f"{label}_motor_imagery",
                    f"S {code}",
                    "Stimulus",
                    1,
                )
                rows.append(row)
                if not (i or j) and beat == 2 and fault == "duplicate":
                    rows.append(row)

    lines = [
        "Brain Vision Data Exchange Marker File, Version 1.0",
        "[Common Infos]\nCodepage=UTF-8",
        f"DataFile={base.name}.eeg\n[Marker Infos]",
    ]
    for i, (sample, _, value, kind, size) in enumerate(rows, 1):
        if kind == "Stimulus" and len(value) == 3:
            value = value.replace(" ", "  ")
        lines.append(f"Mk{i}={kind},{value},{sample + 1},{size},0")
    base.with_suffix(".vmrk").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if bids:
        if fault == "mismatch":
            rows[6] = (2251, *rows[6][1:])
        events = pd.DataFrame(
            rows, columns=["sample", "trial_type", "value", "marker_type", "size"]
        )
        events["onset"] = events["sample"] / 250
        if fault == "bad_onset":
            events.loc[6, "onset"] += 0.004
        events.to_csv(folder / "test_events.tsv", sep="\t", index=False)
        pd.DataFrame(
            {
                "name": sensors,
                "type": ["ECG" if ch == "ECG" else "EEG" for ch in sensors],
                "units": "V" if fault == "units" else "uV",
                "sampling_frequency": 250,
            }
        ).to_csv(folder / "test_channels.tsv", sep="\t", index=False)
    return base.with_suffix(".vhdr")


def _block(delay=914):
    rows = [
        (250, "instruction_motor_execution", "S 32"),
        (1250, "left_hand_motor_execution", "S  3"),
        (10840, "instruction_motor_imagery", "S 48"),
        (12000, "fmri_volume_trigger", "R128"),
        (12005, "bcg_r_peak", "R"),
    ]
    for trial in range(4):
        first = 10840 + delay + trial * 1250
        rows.extend(
            (first + 125 * beat, "left_hand_motor_imagery", "S  4") for beat in range(6)
        )
    return pd.DataFrame(rows, columns=["sample", "trial_type", "value"])


def test_bondi_metadata_and_paradigms():
    ds = Bondi2025()
    assert ds.subject_list == list(range(1, 18))
    assert ds.n_sessions == 1
    assert ds.event_id == dict(_CLASSES)
    assert ds.interval == [0, 2.996]
    assert MotorImagery(n_classes=3).is_valid(ds)
    assert LeftRightImagery().is_valid(ds)
    with pytest.raises(ValueError, match="Invalid subject"):
        ds.data_path(18)


def test_bondi_bids_and_original_are_equivalent(tmp_path):
    ds = Bondi2025()
    bids = ds._load_run(_write_run(tmp_path))
    upstream = ds._load_run(_write_run(tmp_path, bids=False))
    assert bids.annotations == upstream.annotations
    assert bids.get_channel_types().count("eeg") == 63
    assert bids.get_channel_types()[31] == "ecg"
    for raw in (bids, upstream):
        np.testing.assert_allclose(
            raw.get_data(picks=[0, 31], stop=1)[:, 0], [7.25e-6, -12e-6]
        )
        assert raw.annotations.description[0] == "BAD_interval"
        assert raw.annotations.onset[0] == pytest.approx(700 / 250)
        assert raw.annotations.duration[0] == pytest.approx(78 / 250)
        assert len(raw.annotations) == 49
        events, mapping = mne.events_from_annotations(raw, event_id=ds.event_id)
        assert mapping == ds.event_id
        assert events[:, 2].tolist() == ([4] * 4 + [2] * 4 + [6] * 4) * 4
        assert events[:4, 0].tolist() == [2250, 3500, 4750, 6000]
        assert np.all(np.diff(events[:, 0]) > 0)
        epochs = mne.Epochs(
            raw, events, mapping, *ds.interval, baseline=None, preload=True, verbose=False
        )
        assert len(epochs) == 48 and len(epochs.times) == 750


@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing", "missing_marker"),
        ("duplicate", "duplicate_marker"),
        ("block", "16 imagery trials per class"),
        ("mismatch", "TSV disagrees"),
        ("bad_onset", "onset and sample"),
        ("units", "units"),
        ("truncated", "Incomplete imagery trial"),
    ],
)
def test_bondi_corrupt_recording(tmp_path, fault, match):
    with pytest.raises(ValueError, match=match):
        Bondi2025._load_run(_write_run(tmp_path, fault=fault))


def test_bondi_missing_sidecar(tmp_path):
    header = _write_run(tmp_path)
    (tmp_path / "test_events.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="test_events.tsv"):
        Bondi2025._load_run(header)


def test_bondi_nemar_routing_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")
    monkeypatch.setenv("MNE_DATASETS_BONDI2025_PATH", str(tmp_path))
    transport = Mock()
    monkeypatch.setattr("moabb.datasets.download.nemar.download", transport)
    monkeypatch.setattr(
        "moabb.datasets.download.data_dl", Mock(side_effect=AssertionError)
    )
    ds = Bondi2025()
    monkeypatch.setattr(ds, "_load_run", lambda path: Path(path).name)
    runs = ds._get_single_subject_data(3)
    assert runs == {
        "0": {
            str(i): f"sub-03_task-motorexecutionimagery_run-{i + 1:02d}_eeg.vhdr"
            for i in range(3)
        }
    }
    transport.assert_called_once_with(
        dataset="nm001411",
        tag="v1.0.2",
        subject="03",
        task="motorexecutionimagery",
        datatype="eeg",
        scope="raw",
        trust_existing=True,
        target_dir=tmp_path / "MNE-bondi2025-data" / "nm001411",
    )

    # Complete pinned local copy avoids network; missing sidecar or force_update fetches.
    transport.reset_mock()
    root = tmp_path / "MNE-bondi2025-data" / "nm001411"
    eeg = root / "sub-17" / "eeg"
    eeg.mkdir(parents=True)
    desc = root / "dataset_description.json"
    desc.write_text('{"Version": "1.0.2", "DatasetDOI": "10.82901/nemar.nm001411"}')
    for run in range(1, 4):
        stem = f"sub-17_task-motorexecutionimagery_run-{run:02d}_"
        for suffix in ("eeg.vhdr", "eeg.eeg", "eeg.vmrk", "channels.tsv", "events.tsv"):
            (eeg / (stem + suffix)).touch()
    assert len(ds.data_path(17, path=tmp_path)) == 3
    transport.assert_not_called()
    (eeg / (stem + "events.tsv")).unlink()
    ds.data_path(17, path=tmp_path)
    assert transport.call_count == 1
    ds.data_path(17, path=tmp_path, force_update=True)
    assert transport.call_args.kwargs["trust_existing"] is False

    # Wrong NEMAR release raises; download error propagates when provider="nemar".
    desc.write_text('{"Version": "1.0.1", "DatasetDOI": "10.82901/nemar.nm001411"}')
    with pytest.raises(ValueError, match="Unexpected NEMAR dataset"):
        ds.data_path(1, path=tmp_path)
    desc.unlink()
    transport.side_effect = NemarDownloadError("unavailable")
    with pytest.raises(NemarDownloadError):
        ds.data_path(1, path=tmp_path)


def test_bondi_upstream_extracts_one_subject(tmp_path, monkeypatch):
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    monkeypatch.setattr(
        "moabb.datasets.download.nemar.download", Mock(side_effect=AssertionError)
    )
    local_zip = tmp_path / "input.zip"
    with ZipFile(local_zip, "w") as zf:
        for subject in (3, 4):
            for run in range(1, 4):
                for ext in ("eeg", "vhdr", "vmrk"):
                    zf.writestr(
                        f"preprocessed_eeg/Subject{subject:02d}_task{run}_preproc.{ext}",
                        "x",
                    )
    fetch = Mock(return_value=local_zip)
    monkeypatch.setattr("moabb.datasets.download.data_dl", fetch)
    ds = Bondi2025()
    paths = [Path(p) for p in ds.data_path(3, path=tmp_path)]
    assert [p.name for p in paths] == [
        f"Subject03_task{r}_preproc.vhdr" for r in (1, 2, 3)
    ]
    assert all(p.is_file() for p in paths) and len(list(paths[0].parent.iterdir())) == 9
    ds.data_path(3, path=tmp_path)
    assert fetch.call_count == 1
    assert fetch.call_args.args[0] == "https://ndownloader.figshare.com/files/55245263"
    assert fetch.call_args.kwargs["known_hash"] == "md5:b1038ce278028ec7fa8a452ee4ee0db8"


@pytest.mark.parametrize("delay", [909, 914, 983, 1000])
def test_same_class_consecutive_trials(delay):
    events = _block(delay)
    events.loc[7, "sample"] += 5  # 20 ms jitter
    result = group_imagery_trials(events.sample(frac=1, random_state=0))
    assert result["sample"].tolist() == [10840 + delay + i * 1250 for i in range(4)]
    assert result["label"].tolist() == ["left_hand"] * 4
    assert result["marker_count"].tolist() == [6] * 4
    assert result["reason"].tolist() == [""] * 4


@pytest.mark.parametrize(
    "remove, repeat, shift, count, reason",
    [
        ([7], [], None, 5, "missing_marker"),
        ([6, 7, 8, 9], [], None, 2, "missing_marker"),
        ([5], [], None, 5, "missing_first_marker"),
        ([], [8], None, 7, "duplicate_marker"),
        ([7], [8], None, 6, "missing_marker|duplicate_marker"),
        ([], [], (8, 42), 6, "off_grid_marker"),
    ],
)
def test_bad_train_does_not_move_later_trials(remove, repeat, shift, count, reason):
    events = _block()
    if shift is not None:
        events.loc[shift[0], "sample"] += shift[1]
    result = group_imagery_trials(pd.concat([events.drop(remove), events.loc[repeat]]))
    assert result["marker_count"].tolist() == [count, 6, 6, 6]
    assert result["reason"].tolist() == [reason, "", "", ""]
    assert result["sample"].tolist() == [
        11879 if 5 in remove else 11754,
        13004,
        14254,
        15504,
    ]


def test_separate_blocks_and_sorted_samples():
    first = _block()
    second = _block().replace(
        {"left_hand_motor_imagery": "right_hand_motor_imagery", "S  4": "S 2"}
    )
    second["sample"] += 19000
    result = group_imagery_trials(pd.concat([second, first]))
    assert result["sample"].is_monotonic_increasing
    assert result["label"].tolist() == ["left_hand"] * 4 + ["right_hand"] * 4


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda df: df.drop(range(11, 17)), "Missing entire"),
        (lambda df: df.drop(2), "without imagery cue"),
        (lambda df: df.assign(value=df["value"].mask(df.index == 5, "S 6")), "disagree"),
        (
            lambda df: df.assign(
                value=df["value"].mask(df.index == 5, "S 6"),
                trial_type=df["trial_type"].mask(
                    df.index == 5, "right_foot_motor_imagery"
                ),
            ),
            "Inconsistent",
        ),
        (
            lambda df: df.astype({"sample": float}).assign(
                sample=lambda d: d["sample"].mask(d.index == 5, None)
            ),
            "integer sample",
        ),
        (
            lambda df: df.astype({"sample": float}).assign(
                sample=lambda d: d["sample"].mask(d.index == 5, -1)
            ),
            "integer sample",
        ),
        (
            lambda df: df.astype({"sample": float}).assign(
                sample=lambda d: d["sample"].mask(d.index == 5, 123.5)
            ),
            "integer sample",
        ),
    ],
)
def test_invalid_paced_events(mutate, match):
    with pytest.raises(ValueError, match=match):
        group_imagery_trials(mutate(_block()))
