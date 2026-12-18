"""Unit tests for Brandl2020 feedback run splitting and chronological ordering."""

import mne
import numpy as np

from moabb.datasets import brandl2020


def _fake_mat():
    sfreq = 100.0
    ch_names = ["C3", "Cz", "C4", "CCP1", "CFC3"]
    rng = np.random.default_rng(0)
    cal = {
        "x": rng.standard_normal((1200, len(ch_names))),
        "clab": ch_names,
        "fs": sfreq,
    }
    fb = {
        "x": rng.standard_normal((2000, len(ch_names))),
        "clab": ch_names,
        "fs": sfreq,
    }
    # Interleaved blocks of condition 1 (clean: 11/12) and condition 2 (eyesclosed: 21/22)
    mrk_cal = {
        "time": np.array([1000.0, 5000.0]),
        "event": {"desc": np.array([11, 12])},
    }
    mrk_fb = {
        "time": np.array([2000.0, 4000.0, 8000.0, 10000.0]),
        "event": {"desc": np.array([11, 22, 21, 12])},
    }
    return {"cnt_orig": [cal, fb], "mrk_orig": [mrk_cal, mrk_fb]}


def test_brandl2020_split_by_condition_option(monkeypatch):
    monkeypatch.setattr(brandl2020, "read_mat", lambda _p: _fake_mat())
    monkeypatch.setattr(brandl2020.Brandl2020, "data_path", lambda self, s: ["pp1.mat"])

    # Default (split_by_condition=True) keeps backward-compatible per-condition runs
    ds_split = brandl2020.Brandl2020()
    runs_split = ds_split._get_single_subject_data(1)["0"]
    assert set(runs_split) == {"0calibration", "1clean", "2eyesclosed"}
    ev_clean = mne.find_events(runs_split["1clean"], stim_channel="STI", verbose=False)
    ev_eyes = mne.find_events(
        runs_split["2eyesclosed"], stim_channel="STI", verbose=False
    )
    assert ev_clean[:, 2].tolist() == [1, 2]
    assert ev_eyes[:, 2].tolist() == [2, 1]

    # split_by_condition=False keeps one continuous feedback run in acquisition order
    ds_cont = brandl2020.Brandl2020(split_by_condition=False)
    runs_cont = ds_cont._get_single_subject_data(1)["0"]
    assert list(runs_cont) == ["0calibration", "1feedback"]
    ev_fb = mne.find_events(runs_cont["1feedback"], stim_channel="STI", verbose=False)
    assert ev_fb[:, 0].tolist() == [200, 400, 800, 1000]
    assert ev_fb[:, 2].tolist() == [1, 2, 1, 2]
