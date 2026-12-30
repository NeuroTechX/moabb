"""Regression tests for fixes discovered during the 209-dataset NEMAR validation."""

import json
import warnings
from pathlib import Path
from unittest.mock import Mock

import mne
import numpy as np
import pandas as pd
import pytest

from moabb.datasets import aguilera_rodriguez2025 as aguilera_mod
from moabb.datasets import alawieh2025 as alawieh_mod
from moabb.datasets import download as dl
from moabb.datasets import lee2021_mobile as lee_mod
from moabb.datasets import physionet_mi as pmi_mod
from moabb.datasets import thielen2021 as thielen2021_mod
from moabb.datasets.aguilera_rodriguez2025 import AguileraRodriguez2025
from moabb.datasets.alawieh2025 import Alawieh2025
from moabb.datasets.bnci.bnci_2015 import BNCI2015_009
from moabb.datasets.erpcore2021 import (
    ErpCore2021_ERN,
    ErpCore2021_LRP,
    ErpCore2021_MMN,
    ErpCore2021_N2pc,
    ErpCore2021_N170,
    ErpCore2021_N400,
    ErpCore2021_P3,
)
from moabb.datasets.kueper2024 import Kueper2024
from moabb.datasets.lee2021_mobile import Lee2021Mobile_ERP, Lee2021Mobile_SSVEP
from moabb.datasets.neurotumbci2025 import NeuroTUMBCI2025
from moabb.datasets.physionet_mi import PhysionetMI
from moabb.datasets.thielen2021 import Thielen2021


def test_nemar_dl_handles_incompatible_openneuro_description(tmp_path, monkeypatch):
    """Incompatible dataset_description.json is temporarily stashed so repeat calls pass."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    target_dir = tmp_path / "MNE-daly2020-data" / "on002720"
    target_dir.mkdir(parents=True)
    dd_path = target_dir / "dataset_description.json"
    dd_payload = {
        "Name": "Daly2020",
        "BIDSVersion": "1.6.0",
        "DatasetDOI": "10.82901/nemar.10.18112/openneuro.ds002720.v1.0.1",
    }
    dd_path.write_text(json.dumps(dd_payload), encoding="utf-8")

    saw_dd_during_download = []

    def _fake_download(*, dataset, target_dir, subject, trust_existing, **kwargs):
        # LocalTargetError would have triggered inside real nemar.download if dd_path remained.
        saw_dd_during_download.append(
            (Path(target_dir) / "dataset_description.json").exists()
        )

    monkeypatch.setattr(dl.nemar, "download", _fake_download)

    out = dl.nemar_dl("on002720", "Daly2020", path=tmp_path, subject="01")
    assert out == str(target_dir)
    assert saw_dd_during_download == [False]
    # Original sidecar is restored if nemar.download did not rewrite it.
    assert json.loads(dd_path.read_text(encoding="utf-8")) == dd_payload


def test_manifest_shared_files_includes_resources_and_deduplicates(tmp_path):
    """Shared resources/* assets are included even when tagged with another subject."""
    store = tmp_path / "MNE-thielen2015-data" / "nm000196"
    sdir = store / "sourcedata"
    (sdir / "resources").mkdir(parents=True)
    (sdir / "sub-01").mkdir(parents=True)
    (sdir / "resources" / "biosemi64.loc").write_text("loc")
    (sdir / "sub-01" / "sub-01.gdf").write_text("eeg")

    prov = {
        "upstream_cache_root": "/cache/MNE-thielen2015-data",
        "files": [
            {"file": "sub-01/sub-01.gdf", "subject": "1"},
            {"file": "resources/biosemi64.loc", "subject": "12"},
        ],
    }
    (store / dl.SOURCEDATA_PROVENANCE).write_text(json.dumps(prov), encoding="utf-8")

    assert dl._manifest_shared_files(prov) == ["resources/biosemi64.loc"]
    assert dl.nemar_sourcedata_is_local(store, 1)
    assert dl._sourcedata_files_for_subject(store, "nm000196", 1, False) == [
        "sourcedata/sub-01/sub-01.gdf",
        "sourcedata/resources/biosemi64.loc",
    ]
    placed = dl.seed_loader_cache(store, 1, path=tmp_path)
    assert placed == 2
    assert (tmp_path / "MNE-thielen2015-data" / "resources" / "biosemi64.loc").is_file()


def test_neurotumbci2025_nemar_subject_ids():
    """Session-numbered nm000308 maps both participant and session labels."""
    ds = NeuroTUMBCI2025()
    assert ds._nemar_subject_ids(1) == [1, "1", "2", "3", "4", "5"]
    assert ds._nemar_subject_ids(2) == [2, "1", "2", "3"]


def test_alawieh2025_nemar_subject_ids():
    """Alawieh2025 maps MOABB subjects to nm000312 token ids (including d3 fallback)."""
    ds = Alawieh2025()
    assert ds._nemar_subject_ids(1) == ["4"]
    assert ds._nemar_subject_ids(24) == ["504", "503"]
    assert ds._nemar_subject_ids(26) == ["1"]


def test_nemar_seed_cache_enabled_and_alawieh_checks_subject(tmp_path, monkeypatch):
    """Alawieh2025, Kueper2024, and Lee2021Mobile enable nemar_seed_cache."""
    assert Alawieh2025.nemar_seed_cache is True
    assert Kueper2024.nemar_seed_cache is True
    assert Lee2021Mobile_ERP.nemar_seed_cache is True
    assert Lee2021Mobile_SSVEP.nemar_seed_cache is True

    # Verify Lee2021Mobile shares the base flag on its subclass metadata too.
    assert issubclass(Lee2021Mobile_ERP, lee_mod.Lee2021Mobile)

    # Even if archive_root exists with Subject 4 only, Subject 2 triggers download.
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    data_dir = tmp_path / "MNE-alawieh2025-data"
    (tmp_path / "NEMAR" / "nm000312").mkdir(parents=True)
    s1_dir = data_dir / "d1_Main_Group_n20" / "Subject_004_Test_Offline"
    s1_dir.mkdir(parents=True)
    (s1_dir / "run1.gdf").write_bytes(b"s1")

    dl_calls = []

    def _fake_extract(url, code, ddir, path, force_update, verbose):
        dl_calls.append(url)
        s2_dir = ddir / "d1_Main_Group_n20" / "Subject_008_Test_Offline"
        s2_dir.mkdir(parents=True, exist_ok=True)
        (s2_dir / "run1.gdf").write_bytes(b"s2")

    monkeypatch.setattr(alawieh_mod, "download_and_extract_subject_zip", _fake_extract)
    paths = Alawieh2025().data_path(2, path=tmp_path)
    assert len(dl_calls) == 1
    assert len(paths) == 1 and "Subject_008" in paths[0]


def test_physionetmi_nemar_mirror_and_fallback(tmp_path, monkeypatch):
    """PhysionetMI reads on004362 raw BIDS under auto/nemar and strips TASK* prefixes."""
    import mne_bids

    from moabb.datasets import download as dl_mod

    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    ds = PhysionetMI(subjects=[1])
    assert ds._prefetch_nemar_sourcedata([1]) is None

    # Build a synthetic on004362 BIDS tree with TASK4 prefixes on annotations.
    mirror_root = tmp_path / "MNE-physionetmotorimagery-data" / "on004362"
    eeg_dir = mirror_root / "sub-001" / "eeg"
    eeg_dir.mkdir(parents=True)
    set_path = eeg_dir / "sub-001_task-motion_run-4_eeg.set"
    set_path.write_bytes(b"stub")

    ch_names = [
        "AFz",
        "Pz",
        "Fpz",
        "FCz",
        "Fp1",
        "Cz",
        "Oz",
        "POz",
        "Iz",
        "CPz",
        "Fp2",
        "Fz",
    ]
    raw_stub = mne.io.RawArray(
        np.zeros((len(ch_names), 320)),
        mne.create_info(ch_names, 160.0, ["eeg"] * len(ch_names)),
        verbose=False,
    )
    raw_stub.set_annotations(
        mne.Annotations(
            [0.0, 0.5, 1.0], [0.1, 0.1, 0.1], ["TASK4T0", "TASK4T1", "TASK4T2"]
        )
    )

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")
    monkeypatch.setattr(dl_mod, "_missing_companions", lambda *a, **k: set())
    monkeypatch.setattr(
        pmi_mod,
        "nemar_dl",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected nemar_dl")),
    )
    monkeypatch.setattr(mne_bids, "read_raw_bids", lambda *a, **k: raw_stub.copy())
    monkeypatch.setattr(raw_stub.__class__, "set_montage", lambda self, *a, **k: self)

    loaded = ds._load_one_run(1, 4)
    assert list(loaded.annotations.description) == ["T0", "T1", "T2"]

    # Missing NEMAR run: auto warns & falls back to upstream; nemar raises.
    monkeypatch.setattr(
        pmi_mod,
        "nemar_dl",
        lambda *a, **k: (_ for _ in ()).throw(dl.NemarDownloadError("down")),
    )
    with pytest.raises(dl.NemarDownloadError):
        ds._mirror_root(2, [4], path=tmp_path)

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "auto")
    with pytest.warns(RuntimeWarning, match="PhysioNet instead"):
        assert ds._mirror_root(2, [4], path=tmp_path) is None


@pytest.mark.parametrize(
    "imagined,executed,expected_runs",
    [
        (True, False, ["4", "8", "12", "6", "10", "14"]),
        (False, True, ["3", "7", "11", "5", "9", "13"]),
    ],
)
def test_physionetmi_nemar_run_filter_and_data_path(
    imagined, executed, expected_runs, tmp_path, monkeypatch
):
    """PhysionetMI filters NEMAR runs, prefetches once, and routes data_path to NEMAR."""
    import mne_bids

    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")
    calls = []

    def _fake_nemar_dl(nemar_id, code, **kwargs):
        calls.append(kwargs)
        root = tmp_path / f"MNE-{code.lower()}-data" / nemar_id
        eeg_dir = root / f"sub-{kwargs['subject']}" / "eeg"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        for r in kwargs.get("run", []):
            (
                eeg_dir / f"sub-{kwargs['subject']}_task-motion_run-{r}_eeg.set"
            ).write_bytes(b"stub")
        return str(root)

    ch_names = list(PhysionetMI.METADATA.acquisition.sensors)
    raw_stub = mne.io.RawArray(
        np.zeros((len(ch_names), 320)),
        mne.create_info(ch_names, 160.0, "eeg"),
        verbose=False,
    )
    raw_stub.set_annotations(mne.Annotations([0.0, 0.5], [0.1, 0.1], ["T0", "T1"]))
    monkeypatch.setattr(pmi_mod, "nemar_dl", _fake_nemar_dl)
    monkeypatch.setattr(dl, "_missing_companions", lambda *a, **k: set())
    monkeypatch.setattr(mne_bids, "read_raw_bids", lambda *a, **k: raw_stub.copy())
    monkeypatch.setattr(raw_stub.__class__, "set_montage", lambda self, *a, **k: self)

    ds = PhysionetMI(imagined=imagined, executed=executed, subjects=[1, 2])
    monkeypatch.setattr(ds, "_load_data", Mock(side_effect=AssertionError))

    sessions = ds._get_single_subject_data(1)
    assert len(calls) == 1
    assert calls[0]["task"] == "motion"
    assert calls[0]["run"] == expected_runs
    assert len(sessions["0"]) == len(expected_runs)

    calls.clear()
    paths = ds.data_path(2, path=tmp_path)
    assert len(calls) == 1
    assert calls[0]["task"] == "motion"
    assert calls[0]["run"] == ["1", "2"] + expected_runs
    assert len(paths) == 2 + len(expected_runs)
    assert all(p.endswith("_eeg.set") for p in paths)

    # Under provider='auto', a NEMAR error falls back and warns once per subject.
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "auto")
    monkeypatch.setattr(
        pmi_mod, "nemar_dl", Mock(side_effect=dl.NemarDownloadError("nemar offline"))
    )
    monkeypatch.setattr(pmi_mod, "read_raw_edf", lambda *a, **k: raw_stub.copy())
    ds3 = PhysionetMI(imagined=imagined, executed=executed, subjects=[3])
    monkeypatch.setattr(
        ds3,
        "_load_data",
        lambda subject, runs, **k: [f"S{subject:03d}R{r:02d}.edf" for r in runs],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds3._get_single_subject_data(3)
    assert len([w for w in caught if "PhysioNet instead" in str(w.message)]) == 1


@pytest.mark.parametrize(
    ("cls", "rows"),
    [
        (
            ErpCore2021_MMN,
            [
                ("STATUS", 1, 100),
                ("stimulus", 80, 200),
                ("stimulus", 70, 300),
                ("STATUS", 2, 400),
                ("stimulus", 180, 500),
            ],
        ),
        (
            ErpCore2021_N2pc,
            [
                ("STATUS", 1, 100),
                ("stimulus", 111, 200),
                ("response", 201, 250),
                ("stimulus", 121, 400),
            ],
        ),
        (
            ErpCore2021_P3,
            [
                ("STATUS", 1, 100),
                ("stimulus", 11, 200),
                ("response", 202, 250),
                ("stimulus", 21, 400),
            ],
        ),
        (
            ErpCore2021_N400,
            [
                ("stimulus", 111, 100),
                ("STATUS", 1, 150),
                ("stimulus", 211, 200),
                ("response", 201, 250),
                ("stimulus", 221, 400),
            ],
        ),
        (
            ErpCore2021_ERN,
            [
                ("response", 111, 50),
                ("response", 111, 80),
                ("STATUS", 1, 100),
                ("stimulus", 11, 150),
                ("response", 111, 300),
                ("response", 211, 500),
                ("response", 212, 700),
                ("response", 212, 750),
            ],
        ),
        (
            ErpCore2021_LRP,
            [
                ("response", 111, 50),
                ("STATUS", 1, 100),
                ("stimulus", 11, 150),
                ("response", 111, 300),
                ("stimulus", 11, 400),
                ("response", 212, 500),
            ],
        ),
    ],
)
def test_erpcore2021_subclasses_preserve_sample_alignment(tmp_path, cls, rows):
    """Dropping STATUS, prime, or response rows must not fail or misalign samples."""
    df = pd.DataFrame(rows, columns=["trial_type", "value", "sample"])
    path = tmp_path / "events.tsv"
    df.to_csv(path, sep="\t", index=False)

    raw = mne.io.RawArray(np.zeros((1, 2000)), mne.create_info(1, 1024.0), verbose=False)
    ds = cls()
    annotations = ds.handle_events_reading(path, raw).annotations
    assert len(annotations) >= 2
    expected_samples = (
        [200, 300, 500]
        if cls is ErpCore2021_MMN
        else (
            [300, 500, 700]
            if cls is ErpCore2021_ERN
            else (
                [200, 400]
                if cls in (ErpCore2021_N2pc, ErpCore2021_P3, ErpCore2021_N400)
                else [300, 500]
            )
        )
    )
    np.testing.assert_allclose(annotations.onset * 1024.0, expected_samples, atol=1e-2)
    assert issubclass(ErpCore2021_N170, object)


def test_aguilera_rodriguez2025_scales_to_volts(monkeypatch):
    """Session 1 unitless EDF and Session 2 XDF are scaled by 1e-6 to Volts."""
    ch_names = aguilera_mod._CH_NAMES
    data_uv = np.ones((len(ch_names), 500)) * 50.0  # 50 uV

    raw_edf = mne.io.RawArray(
        data_uv.copy(), mne.create_info(ch_names, 500.0, "eeg"), verbose=False
    )
    raw_edf._orig_units = dict.fromkeys(ch_names, "n/a")
    raw_edf.set_annotations(mne.Annotations([0.1], [0.0], ["AVANZAR_IMAGINADO"]))

    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: raw_edf.copy())
    monkeypatch.setattr(
        aguilera_mod,
        "read_xdf",
        lambda *a, **k: (
            [
                {
                    "info": {"type": ["EEG"]},
                    "time_series": data_uv.T.copy(),
                    "time_stamps": np.arange(500) / 500.0,
                },
                {
                    "info": {"type": ["Markers"]},
                    "time_series": [["avanzar"]],
                    "time_stamps": np.array([0.2]),
                },
            ],
            {},
        ),
    )
    ds = AguileraRodriguez2025(subjects=[1], sessions=[1, 2])
    monkeypatch.setattr(ds, "data_path", lambda *a, **k: ["s1.edf", "s2.xdf"])

    sessions = ds._get_single_subject_data(1)
    np.testing.assert_allclose(sessions["1"]["0"].get_data(picks="eeg"), 50e-6)
    np.testing.assert_allclose(sessions["2"]["0"].get_data(picks="eeg"), 50e-6)


def test_bnci2015_009_metadata_sampling_rate():
    """BNCI2015_009 metadata declares the distributed 250 Hz sampling rate."""
    assert BNCI2015_009.METADATA.acquisition.sampling_rate == 250.0


def test_thielen2021_montage_fpz_and_legacy_fz_fallback(tmp_path):
    """Thielen2021 aligns AF3->Fpz with nt_cap8.loc and falls back to Fz if needed."""
    assert "Fpz" in Thielen2021.METADATA.acquisition.sensors
    assert thielen2021_mod.ELECTRODE_MAPPING["AF3"] == "Fpz"

    coords = [
        (1, 0, 0.51111, "Fpz"),
        (2, -90, 0.51111, "T7"),
        (3, -162, 0.40000, "O1"),
        (4, 180, 0.30000, "POz"),
        (5, 180, 0.40000, "Oz"),
        (6, 180, 0.50000, "Iz"),
        (7, 162, 0.40000, "O2"),
        (8, 90, 0.51111, "T8"),
    ]
    fpz_loc = tmp_path / "nt_cap8_fpz.loc"
    fpz_loc.write_text("\n".join(f"{i}\t{a}\t{r}\t{n}" for i, a, r, n in coords) + "\n")
    fz_loc = tmp_path / "nt_cap8_fz.loc"
    fz_loc.write_text(
        "\n".join(f"{i}\t{a}\t{r}\t{'Fz' if n == 'Fpz' else n}" for i, a, r, n in coords)
        + "\n"
    )

    biosemi_chs = ["AF3", "F3", "FC5", "P7", "P8", "FC6", "F4", "AF4"]
    raw_fpz = mne.io.RawArray(
        np.zeros((8, 64)), mne.create_info(biosemi_chs, 512.0, "eeg"), verbose=False
    )
    Thielen2021._apply_montage(raw_fpz, mne.channels.read_custom_montage(fpz_loc))
    assert raw_fpz.ch_names == ["Fpz", "T7", "O1", "POz", "Oz", "Iz", "O2", "T8"]

    raw_fz = mne.io.RawArray(
        np.zeros((8, 64)), mne.create_info(biosemi_chs, 512.0, "eeg"), verbose=False
    )
    Thielen2021._apply_montage(raw_fz, mne.channels.read_custom_montage(fz_loc))
    assert raw_fz.ch_names == ["Fz", "T7", "O1", "POz", "Oz", "Iz", "O2", "T8"]


@pytest.mark.parametrize("provider", ["upstream", "nemar"])
def test_kalunga_independent_runs(monkeypatch, provider):
    from moabb.datasets import ssvep_exo

    def make_raw(scale=1e-5):
        rng = np.random.default_rng(0)
        return mne.io.RawArray(
            rng.standard_normal((1, 256)) * scale, mne.create_info(1, 256, "eeg")
        )

    seen_urls = []

    def fake_dl(url, *args, **kwargs):
        seen_urls.append(url)
        return url

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", provider)
    ds = ssvep_exo.Kalunga2016()
    monkeypatch.setattr(ds, "_seed_loader_cache", lambda subject: None)
    monkeypatch.setattr(ssvep_exo.dl, "data_dl", fake_dl)
    monkeypatch.setattr(ssvep_exo, "Raw", lambda *a, **kw: make_raw(1e-5))
    monkeypatch.setattr(
        ssvep_exo.BaseDataset,
        "_get_single_subject_data_from_nemar",
        lambda self, subject, path=None: {
            "0": {
                str(r - 1): make_raw(1e-5) for r in ssvep_exo.Kalunga2016._RUNS[subject]
            }
        },
    )
    data = ds.get_data([1, 3, 7], cache_config={"use": False})
    assert {s: list(v["0"]) for s, v in data.items()} == {
        1: ["0", "1"],
        3: ["0", "1"],
        7: ["1", "2"],
    }
    # Both providers must yield volt-scale EEG (~1e-5 SD), not v1's 1000x amplitudes.
    for subj_runs in data.values():
        for raw in subj_runs["0"].values():
            assert np.std(raw.get_data(picks="eeg")) < 1e-4
    if provider == "upstream":
        assert all(
            u.startswith("https://zenodo.org/records/25754646/files/") for u in seen_urls
        )
        assert any("subject03_run1_raw.fif" in u for u in seen_urls)
        assert not any("subject07_run1_raw.fif" in u for u in seen_urls)
        assert any("subject07_run2_raw.fif" in u for u in seen_urls)
        assert any("subject07_run3_raw.fif" in u for u in seen_urls)
    assert ds.code == "Kalunga-clean2016"
    assert ds._nemar_dataset_code == "Kalunga2016"


@pytest.mark.parametrize("provider", ["auto", "nemar"])
def test_kalunga_rejects_uncorrected_nemar_release(monkeypatch, provider):
    """NEMAR v1.x repeats subject 3's run as subject 7's, at 1000x amplitude."""
    from moabb.datasets import base, ssvep_exo

    def nemar_dl_without_v2(*args, tag=None, **kwargs):
        assert tag == "v2.0.0", "an unpinned download serves the uncorrected v1.0.3"
        raise dl.NemarDownloadError("v2.0.0 does not exist")

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", provider)
    monkeypatch.setattr(base, "nemar_dl", nemar_dl_without_v2)
    monkeypatch.setattr(ssvep_exo.dl, "data_dl", lambda url, *a, **k: url)
    monkeypatch.setattr(
        ssvep_exo,
        "Raw",
        lambda *a, **k: mne.io.RawArray(
            np.zeros((1, 256)), mne.create_info(1, 256, "eeg"), verbose=False
        ),
    )
    ds = ssvep_exo.Kalunga2016()
    if provider == "nemar":
        with pytest.raises(dl.NemarDownloadError):
            ds.get_data([7], cache_config={"use": False})
    else:
        with pytest.warns(RuntimeWarning, match="falling back"):
            data = ds.get_data([7], cache_config={"use": False})
        assert list(data[7]["0"]) == ["1", "2"]
