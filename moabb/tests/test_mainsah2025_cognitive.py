"""Offline tests for BigP3BCI (Mainsah2025) Level-2 cognitive ErrP feedback mode."""

import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pytest

import moabb.datasets.download as dl
import moabb.datasets.mainsah2025 as mainsah
from moabb.datasets import (
    Mainsah2025_A,
    Mainsah2025_B,
    Mainsah2025_C,
    Mainsah2025_C_ErrP,
    Mainsah2025_O,
    Mainsah2025_P,
    Mainsah2025_Q,
)
from moabb.datasets.base import BaseDataset
from moabb.paradigms import CognitiveTask


def _make_feedback_raw(
    *,
    trials,
    n_samples=2560,
    sfreq=256.0,
    disp_name="DisplayResults",
    include_fake_fb=True,
):
    """Build a synthetic BigP3BCI EDF-like Raw with PhaseInSequence & Level-2 channels.

    Each entry in ``trials`` is ``(p2_start, dr_onset, cur, sel, fake)``.
    During Phase 2 (``p2_start..dr_onset``), target/selected/fake are held; at
    ``dr_onset``, Phase switches to 3 and target/selected reset to 0, matching
    the real PhysioNet EDF+ recordings.
    """
    eeg_names = ["EEG_FP1", "EEG_Fz", "EEG_Cz", "EEG_Pz"]
    lvl2 = ["PhaseInSequence", "CurrentTarget", "SelectedTarget", disp_name]
    if include_fake_fb:
        lvl2.append("FakeFeedback")
    names = eeg_names + lvl2

    rng = np.random.default_rng(42 + n_samples + len(trials))
    data = np.zeros((len(names), n_samples), dtype=float)
    data[:4] = rng.standard_normal((4, n_samples)) * 1e-5

    idx = {name: i for i, name in enumerate(names)}
    for p2_start, dr_onset, cur, sel, fake in trials:
        data[idx["PhaseInSequence"], p2_start:dr_onset] = 2.0
        data[idx["PhaseInSequence"], dr_onset : dr_onset + 128] = 3.0
        data[idx["CurrentTarget"], p2_start:dr_onset] = float(cur)
        data[idx["SelectedTarget"], p2_start:dr_onset] = float(sel)
        data[idx[disp_name], dr_onset : dr_onset + 128] = 1.0
        if include_fake_fb and fake:
            data[idx["FakeFeedback"], p2_start : dr_onset + 128] = float(fake)

    info = mne.create_info(names, sfreq, "eeg")
    return mne.io.RawArray(data, info, verbose=False)


def test_load_edf_cognitive_extracts_error_correct_with_fake_feedback(monkeypatch):
    """FakeFeedback overrides SelectedTarget when evaluating Phase-2 vs DisplayResults."""
    # Trial 1: Cur=4, Sel=55, Fake=4 -> presented=4 == cur=4 -> correct (1)
    # Trial 2: Cur=9, Sel=9,  Fake=11 -> presented=11 != cur=9 -> error (2)
    # Trial 3: Cur=7, Sel=22, Fake=0 -> presented=22 != cur=7 -> error (2)
    trials = [
        (256, 640, 4, 55, 4),
        (900, 1280, 9, 9, 11),
        (1500, 1920, 7, 22, 0),
    ]
    raw_src = _make_feedback_raw(trials=trials)
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: raw_src.copy())

    raw = Mainsah2025_C_ErrP._load_edf("x/test01.edf", paradigm="cognitive")
    assert raw is not None
    assert raw.ch_names == ["Fp1", "Fz", "Cz", "Pz", "STI"]
    events = mne.find_events(raw, shortest_event=1, verbose=False)
    np.testing.assert_array_equal(events[:, 0], [640, 1280, 1920])
    np.testing.assert_array_equal(events[:, 2], [1, 2, 2])


def test_load_edf_cognitive_singular_display_result_without_fake_fb(monkeypatch):
    """Works with singular DisplayResult and without FakeFeedback channel."""
    trials = [
        (200, 500, 14, 14, 0),  # correct (1)
        (900, 1300, 14, 35, 0),  # error (2)
    ]
    raw_src = _make_feedback_raw(
        trials=trials, disp_name="DisplayResult", include_fake_fb=False
    )
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: raw_src.copy())

    raw = Mainsah2025_A._load_edf("x/test02.edf", paradigm="cognitive")
    events = mne.find_events(raw, shortest_event=1, verbose=False)
    np.testing.assert_array_equal(events[:, 0], [500, 1300])
    np.testing.assert_array_equal(events[:, 2], [1, 2])


def test_load_edf_cognitive_delayed_selected_target_in_phase3(monkeypatch):
    """Handles SelectedTarget rising 176 samples after DisplayResults onset."""
    raw_src = _make_feedback_raw(trials=[], n_samples=2560)
    data = raw_src.get_data()
    idx = {name: i for i, name in enumerate(raw_src.ch_names)}

    # Trial 1: Cur=5, Sel=5 (correct=1) rising at 640 + 176 = 816 inside DisplayResults
    data[idx["PhaseInSequence"], 256:640] = 2.0
    data[idx["PhaseInSequence"], 640:1024] = 3.0
    data[idx["CurrentTarget"], 256:640] = 5.0
    data[idx["DisplayResults"], 640:1024] = 1.0
    data[idx["SelectedTarget"], 816:1024] = 5.0

    # Trial 2: Cur=5, Sel=19 (error=2) rising at 1600 + 176 = 1776 inside DisplayResults
    data[idx["PhaseInSequence"], 1200:1600] = 2.0
    data[idx["PhaseInSequence"], 1600:2368] = 3.0
    data[idx["CurrentTarget"], 1200:1600] = 5.0
    data[idx["DisplayResults"], 1600:2368] = 1.0
    data[idx["SelectedTarget"], 1776:2368] = 19.0

    raw_delayed = mne.io.RawArray(data, raw_src.info.copy(), verbose=False)
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: raw_delayed.copy())

    raw = Mainsah2025_A._load_edf("x/test_delayed.edf", paradigm="cognitive")
    events = mne.find_events(raw, shortest_event=1, verbose=False)
    np.testing.assert_array_equal(events[:, 0], [816, 1776])
    np.testing.assert_array_equal(events[:, 2], [1, 2])


def test_load_edf_cognitive_skips_calibration_run_without_feedback(monkeypatch):
    """Train EDFs (DisplayResults all zero) return None without error."""
    raw_cal = _make_feedback_raw(trials=[])
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: raw_cal.copy())
    assert Mainsah2025_C_ErrP._load_edf("x/train01.edf", paradigm="cognitive") is None


def test_cognitive_task_valid_discovery_and_epoch_extraction(monkeypatch):
    """Mainsah2025_C_ErrP and Mainsah2025_<Study>(paradigm='cognitive') work in CognitiveTask."""
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    monkeypatch.setattr(BaseDataset, "_prefetch_nemar_sourcedata", lambda *a, **k: None)

    ds_c = Mainsah2025_C_ErrP(subjects=[1])
    ds_a = Mainsah2025_A(subjects=[1], paradigm="cognitive")
    assert ds_c.code == "Mainsah2025-C-ErrP"
    assert ds_a.code == "Mainsah2025-A-cognitive"
    assert ds_c.event_id == {"error": 2, "correct": 1}
    assert ds_a.event_id == {"error": 2, "correct": 1}
    assert ds_c._nemar_dataset_code == "Mainsah2025-C"
    assert ds_a._nemar_dataset_code == "Mainsah2025-A"

    # Excluded subjects with 0 Test files in B (sub 16) and O (sub 14)
    assert 16 not in Mainsah2025_B(paradigm="cognitive").subject_list
    assert 14 not in Mainsah2025_O(paradigm="cognitive").subject_list

    cog = CognitiveTask(fmin=1, fmax=20)
    assert cog.is_valid(ds_c)
    assert cog.is_valid(ds_a)
    assert "Mainsah2025_C_ErrP" in [d.__class__.__name__ for d in cog.datasets]

    train_raw = _make_feedback_raw(trials=[], n_samples=2560)
    test_raw = _make_feedback_raw(
        trials=[(256, 640, 4, 4, 4), (1024, 1536, 9, 12, 12)], n_samples=2560
    )

    def _fake_read(path, *a, **k):
        return train_raw.copy() if Path(path).name.startswith("train") else test_raw.copy()

    monkeypatch.setattr(mne.io, "read_raw_edf", _fake_read)
    monkeypatch.setattr(ds_c, "data_path", lambda *a, **k: [])
    monkeypatch.setattr(
        ds_c, "_get_subject_manifest", lambda s: {1: ["C/train01.edf", "C/test01.edf"]}
    )

    X, y, meta = cog.get_data(ds_c, subjects=[1])
    assert X.shape == (2, 4, 257)
    assert list(y) == ["correct", "error"]
    assert list(meta["run"]) == ["0", "0"]


def test_mainsah_invalid_paradigm_raises():
    with pytest.raises(ValueError, match="p300.*cognitive"):
        Mainsah2025_C(paradigm="ssvep")


@pytest.mark.parametrize("cls", [Mainsah2025_P, Mainsah2025_Q])
def test_mainsah_unsupported_cognitive_studies_raise(cls):
    with pytest.raises(ValueError, match="does not support paradigm='cognitive'"):
        cls(paradigm="cognitive")


def test_multi_study_manifest_cache_merges_from_stores(tmp_path, monkeypatch):
    """Querying two studies in one process with active NEMAR stores merges manifests."""
    monkeypatch.setattr(mainsah, "_manifest_cache", None)
    monkeypatch.setattr(
        dl,
        "download_if_missing",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected download")),
    )

    def _make_store(study, rel_in_store):
        store = tmp_path / f"store_{study}"
        p = store / rel_in_store
        p.parent.mkdir(parents=True)
        payload = b"dummy-edf"
        p.write_bytes(payload)
        prov = {
            "files": [
                {
                    "file": rel_in_store,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "subject": "1",
                }
            ]
        }
        (store / "sourcedata_provenance.json").write_text(json.dumps(prov))
        return store

    store_a = _make_store("A", "A_01/SE001/Test/CB/A_01_SE001_CB_Test01.edf")
    store_c = _make_store("C", "C_01/SE001/Test/CBERN/C_01_SE001_CBERN_Test05.edf")

    with dl.active_sourcedata_store(store_a):
        man_a = Mainsah2025_A()._get_subject_manifest(1)
    with dl.active_sourcedata_store(store_c):
        man_c = Mainsah2025_C_ErrP()._get_subject_manifest(1)

    assert 1 in man_a
    assert 1 in man_c
