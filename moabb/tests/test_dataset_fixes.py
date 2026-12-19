"""Regression tests for dataset-loader fixes."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mne
import numpy as np
import pytest

from moabb.datasets import download as _dl
from moabb.datasets import schirrmeister2017
from moabb.datasets.bnci.bnci_2020 import _convert_attention_shift
from moabb.datasets.braininvaders import BI2015b
from moabb.datasets.brandl2020 import _BERLIN_TO_1005, Brandl2020
from moabb.datasets.fake import FakeDataset
from moabb.datasets.gao2026 import Gao2026
from moabb.datasets.kaneshiro2015 import Kaneshiro2015
from moabb.datasets.kojima2024a import Kojima2024A
from moabb.datasets.lenaig2026 import Lenaig2026
from moabb.datasets.mainsah2025 import _parse_manifest
from moabb.datasets.schirrmeister2017 import Schirrmeister2017
from moabb.datasets.ssvep_chen2017 import Chen2017SingleFlicker
from moabb.datasets.ssvep_mamem import MAMEM1
from moabb.datasets.yang2025 import Yang2025, _scale_unrecognized_signal_units


def _fake_bciexp(n_channels=3, n_samples=4, n_trials=5):
    rng = np.random.default_rng(0)
    data = np.asfortranarray(
        rng.standard_normal((n_channels, n_samples, n_trials)).astype(np.float64)
    )
    return SimpleNamespace(
        data=data,
        heog=rng.standard_normal((n_samples, n_trials)).astype(np.float64),
        veog=rng.standard_normal((n_samples, n_trials)).astype(np.float64),
        srate=250.0,
        label=[f"E{i + 1}" for i in range(n_channels)],
        intention=np.array(["yes", "no", "yes", "no", "yes"], dtype=object),
    )


def test_bnci2020_002_layout():
    bciexp = _fake_bciexp()
    with patch("moabb.datasets.bnci.bnci_2020.loadmat", return_value={"bciexp": bciexp}):
        raw, event_id = _convert_attention_shift("dummy.mat")

    n_channels, n_samples, n_trials = bciexp.data.shape
    expected = bciexp.data.transpose(0, 2, 1).reshape(n_channels, -1) * 1e-6
    np.testing.assert_allclose(
        raw.copy().pick("eeg").get_data(), expected, rtol=0, atol=1e-15
    )

    stim = raw.copy().pick("stim").get_data()[0]
    nonzero_idx = np.flatnonzero(stim)
    np.testing.assert_array_equal(nonzero_idx, np.arange(n_trials) * n_samples)
    assert event_id == {"NonTarget": 1, "Target": 2}
    np.testing.assert_array_equal(stim[nonzero_idx], [2, 1, 2, 1, 2])


def test_fs_get_file_list_caches():
    _dl.fs_get_file_list.cache_clear()
    side_effect = [
        [{"id": 1, "name": "a.mat", "supplied_md5": "0" * 32}],
        [{"id": 2, "name": "b.mat", "supplied_md5": "1" * 32}],
    ]
    with patch.object(_dl, "_fs_paginated_file_list", side_effect=side_effect) as page:
        first = _dl.fs_get_file_list(123456)
        second = _dl.fs_get_file_list(123456)
        third = _dl.fs_get_file_list(123456, version=2)
    assert page.call_count == 2
    assert first is second
    assert third is not first
    _dl.fs_get_file_list.cache_clear()


def test_mamem_filelist_disk_cache(tmp_path: Path):
    _dl.fs_get_file_list.cache_clear()
    ds = MAMEM1()
    sentinel = [{"id": 99, "name": "U001ai.mat", "supplied_md5": "0" * 32}]
    cache_path = Path(ds._filelist_cache_path(str(tmp_path)))

    with patch(
        "moabb.datasets.ssvep_mamem.fs_get_file_list", return_value=sentinel
    ) as api:
        assert ds._load_or_fetch_filelist(str(tmp_path)) == sentinel
    assert api.call_count == 1
    assert json.loads(cache_path.read_text()) == sentinel

    with patch(
        "moabb.datasets.ssvep_mamem.fs_get_file_list",
        side_effect=AssertionError("API hit when cache present"),
    ):
        assert ds._load_or_fetch_filelist(str(tmp_path)) == sentinel

    with patch(
        "moabb.datasets.ssvep_mamem.fs_get_file_list", return_value=sentinel
    ) as api:
        ds._load_or_fetch_filelist(str(tmp_path), force_update=True)
    assert api.call_count == 1
    _dl.fs_get_file_list.cache_clear()


def test_mamem_already_downloaded_does_not_ping_figshare(tmp_path: Path):
    _dl.fs_get_file_list.cache_clear()
    ds = MAMEM1()

    filelist = []
    for sub_id in (1, 2, 3):
        for run_letter in "ai":
            payload = f"S{sub_id:02d}{run_letter}".encode()
            file_id = sub_id * 100 + ord(run_letter)
            filelist.append(
                {
                    "id": file_id,
                    "name": f"U0{sub_id:02d}{run_letter}i.mat",
                    "supplied_md5": hashlib.md5(payload).hexdigest(),
                }
            )
            (tmp_path / str(file_id)).write_bytes(payload)

    Path(ds._filelist_cache_path(str(tmp_path))).write_text(json.dumps(filelist))

    with (
        patch.object(ds, "_dataset_root", return_value=str(tmp_path)),
        patch(
            "moabb.datasets.ssvep_mamem.fs_get_file_list",
            side_effect=AssertionError("API hit when dataset already downloaded"),
        ),
    ):
        for sub_id in (1, 2, 3):
            paths = ds.data_path(sub_id)
            assert paths
            assert all(Path(p).exists() for p in paths)
    _dl.fs_get_file_list.cache_clear()


def test_mainsah_manifest_includes_hyphenated_path_components(tmp_path: Path):
    manifest = tmp_path / "SHA256SUMS.txt"
    paths = [
        "bigP3BCI-data/StudyQ/Q_01/SE001/Train/Grey-to-White/run-1.edf",
        "bigP3BCI-data/StudyQ/Q_01/SE001/Train/Grey-to-Color/run-2.edf",
        "bigP3BCI-data/StudyQ/Q_01/SE001/Train/ColorIntensification/run-3.edf",
    ]
    manifest.write_text("\n".join(f"deadbeef  {path}" for path in reversed(paths)))

    parsed = _parse_manifest(manifest)

    assert parsed["Q"]["Q_01"][1] == sorted(paths)


def test_chen2017_data_path_finds_prefixed_xdf_files(tmp_path: Path, monkeypatch):
    dataset = Chen2017SingleFlicker()
    xdf_file = (
        tmp_path
        / "MNE-chen2017singleflicker-data"
        / "3.raw_data"
        / "1.training_data"
        / "sub_1_1.xdf"
    )
    xdf_file.parent.mkdir(parents=True)
    xdf_file.touch()
    monkeypatch.setattr(
        "moabb.datasets.ssvep_chen2017.dl.get_dataset_path", lambda *args: tmp_path
    )
    monkeypatch.setattr(
        "moabb.datasets.ssvep_chen2017.dl.data_dl",
        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected download")),
    )

    paths = dataset.data_path(1)

    assert paths == {"mat": [], "xdf": [str(xdf_file)]}


def test_yang2025_recognizes_extracted_bdf_files(tmp_path: Path, monkeypatch):
    data_file = (
        tmp_path
        / "MNE-yang2025-data"
        / "WBCIC_SHU Motor Imagery dataset"
        / "sourcedata"
        / "2C dataset"
        / "sub-001"
        / "ses-01"
        / "eeg"
        / "data.bdf"
    )
    data_file.parent.mkdir(parents=True)
    data_file.touch()
    monkeypatch.setattr(
        "moabb.datasets.yang2025.dl.get_dataset_path", lambda *args: tmp_path
    )
    monkeypatch.setattr(
        "moabb.datasets.yang2025.dl.data_dl",
        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected download")),
    )

    assert Yang2025().data_path(1) == str(tmp_path / "MNE-yang2025-data")


def test_bi2015b_data_path_returns_existing_mat_paths(tmp_path: Path, monkeypatch):
    group_dir = tmp_path / "zenodo" / "3268762" / "group_01"
    group_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "moabb.datasets.braininvaders.dl.data_dl",
        lambda *args, **kwargs: str(tmp_path / "zenodo" / "3268762" / "group_01_mat.zip"),
    )

    paths = BI2015b().data_path(1)

    assert all(path.endswith(".mat") for path in paths)


def test_kojima2024_removes_invalid_cached_manifest(tmp_path: Path, monkeypatch):
    dataset = Kojima2024A()
    manifest_path = tmp_path / f"MNE-{dataset.code}-data" / "kojima2024_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text("<html>upstream error</html>")
    monkeypatch.setattr(
        "moabb.datasets.kojima2024a.dl.download_if_missing", lambda *args, **kwargs: None
    )

    with pytest.raises(RuntimeError, match="invalid and has been removed"):
        dataset.download_by_subject(1, tmp_path)

    assert not manifest_path.exists()


def _recording_data_dl(calls):
    """Stand-in for ``data_dl`` that records every actual download.

    It reproduces the caching contract of the real function: the file is
    written to the location derived from the URL and reused on later calls.
    """

    def data_dl(url, sign, path=None, force_update=False, verbose=None):
        root = Path(_dl.get_dataset_path(sign, path)) / f"MNE-{sign.lower()}-data"
        destination = _dl._sanitize_path(_dl._normalize_destination(url, root))
        if destination.is_file() and not force_update:
            return str(destination)
        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"edf")
        return str(destination)

    return data_dl


def test_schirrmeister2017_does_not_redownload(tmp_path: Path, monkeypatch):
    """``data_path`` must fetch each recording only once (issue #851)."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    calls = []
    monkeypatch.setattr(schirrmeister2017.dl, "data_dl", _recording_data_dl(calls))

    dataset = Schirrmeister2017()
    first = dataset.data_path(1, path=str(tmp_path))
    assert len(calls) == 2

    for _ in range(2):
        assert dataset.data_path(1, path=str(tmp_path)) == first
    assert len(calls) == 2, "the recordings were downloaded more than once"

    # A single copy of each recording, not one per storage layout.
    assert len(list(tmp_path.rglob("1.edf"))) == 2


def test_schirrmeister2017_reuses_relocated_files(tmp_path: Path, monkeypatch):
    """A copy left by the old layout is reused instead of downloaded again."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    dataset_folder = tmp_path / "MNE-schirrmeister2017-data"
    relocated = []
    for split in ("train", "test"):
        path = dataset_folder / split / "1.edf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"edf")
        relocated.append(str(path))

    monkeypatch.setattr(
        schirrmeister2017.dl,
        "data_dl",
        lambda *args, **kwargs: pytest.fail("downloaded an already available file"),
    )

    dataset = Schirrmeister2017()
    assert dataset.data_path(1, path=str(tmp_path)) == relocated


def test_kaneshiro2015_valid_for_declared_paradigm():
    """Kaneshiro2015 is accepted by its declared paradigm (gh-1143): six object
    categories, no Target/NonTarget, so "imagery" routes it to n-class paradigms."""
    from moabb.paradigms import P300, Imagery, MotorImagery

    dataset = Kaneshiro2015()
    assert dataset.paradigm == "imagery"
    for paradigm in (MotorImagery(), Imagery(), MotorImagery(n_classes=6)):
        assert paradigm.is_valid(dataset)
        assert paradigm.used_events(dataset) == dataset.event_id
    # The old declaration was broken: P300 requires Target/NonTarget.
    assert not P300().is_valid(dataset)


def test_lenaig2026_data_path_accepts_wrapped_and_flat_layouts(tmp_path, monkeypatch):
    """data_path() assumed the extracted RAR always sits under an
    ``EEG_24Chan_AudioStim/`` wrapper directory, but the current Zenodo v2
    archive (record 21156618) extracts ``EXP1/``/``EXP2/`` directly at the
    root -- confirmed by direct inspection on Voyager. The loader must find
    the files either way, without touching events/labels."""
    import moabb.datasets.lenaig2026 as lenaig2026_mod

    def make_tree(root):
        for run in (1, 2):
            run_dir = root / "EXP1" / "S1" / f"R{run}"
            run_dir.mkdir(parents=True)
            (run_dir / f"01_R{run}.gdf").write_bytes(b"")

    # Flat layout: EXP1/ directly at the extraction root (current archive).
    flat_root = tmp_path / "flat" / "MNE-Lenaig2026-data"
    make_tree(flat_root)
    monkeypatch.setattr(
        lenaig2026_mod.dl, "get_dataset_path", lambda *a, **k: str(tmp_path / "flat")
    )
    paths = Lenaig2026(exp=1, run="both").data_path(1)
    assert [Path(p).name for p in paths] == ["01_R1.gdf", "01_R2.gdf"]
    assert all(Path(p).is_file() for p in paths)

    # Wrapped layout: EXP1/ under EEG_24Chan_AudioStim/ (what the loader
    # originally -- and exclusively -- assumed).
    wrapped_root = tmp_path / "wrapped" / "MNE-Lenaig2026-data"
    make_tree(wrapped_root / "EEG_24Chan_AudioStim")
    monkeypatch.setattr(
        lenaig2026_mod.dl, "get_dataset_path", lambda *a, **k: str(tmp_path / "wrapped")
    )
    paths2 = Lenaig2026(exp=1, run="both").data_path(1)
    assert [Path(p).name for p in paths2] == ["01_R1.gdf", "01_R2.gdf"]
    assert all(Path(p).is_file() for p in paths2)


def test_convert_to_bids_skips_subject_with_no_usable_data(tmp_path, monkeypatch, caplog):
    """gh: Schrag2026Pediatric subject 16 has a single game recording whose
    only run is dropped by the >10%% drift policy, leaving zero usable runs;
    _get_single_subject_data correctly raises FileNotFoundError for that one
    subject (a loader's own "nothing to write" signal). Before this fix,
    convert_to_bids's per-subject loop had no try/except around
    self.get_data(), so that single subject's FileNotFoundError aborted the
    whole multi-subject convert, losing every subject not yet processed.
    convert_to_bids must now skip that subject (with a warning) and keep
    converting the rest."""
    from moabb.datasets.base import BaseDataset

    dataset = FakeDataset(event_list=["fake1", "fake2"], n_sessions=1, n_subjects=3)
    real_get_data = BaseDataset.get_data

    def flaky_get_data(self, subjects=None, **kwargs):
        if subjects == [2]:
            raise FileNotFoundError("subject 2: no usable runs after drift policy")
        return real_get_data(self, subjects=subjects, **kwargs)

    monkeypatch.setattr(FakeDataset, "get_data", flaky_get_data)

    with caplog.at_level("WARNING"):
        bids_root = dataset.convert_to_bids(path=tmp_path, subjects=[1, 2, 3])

    assert any("skipping subject" in record.message for record in caplog.records), (
        "a warning naming the skipped subject must be logged"
    )
    subjects_found = {f.parent.parent.parent.name for f in bids_root.rglob("*.vhdr")}
    assert subjects_found == {"sub-1", "sub-3"}, "subject 2 must be skipped, not abort"


def test_lenaig2026_trials_per_class_builds_a_readme(tmp_path):
    """gh: METADATA.experiment.trials_per_class was a bare int (``10``),
    violating the schema's declared ``Dict[str, int]`` type. A real
    end-to-end convert crashed in ``bids_interface._build_readme`` with
    ``AttributeError: 'int' object has no attribute 'items'`` because
    ``_format_dict`` assumes a mapping. It is now a per-class dict; the
    README builder must run without crashing."""
    from moabb.datasets.bids_interface import _build_readme

    dataset = Lenaig2026(exp=1, run="both")
    assert isinstance(dataset.METADATA.experiment.trials_per_class, dict)
    readme = _build_readme(dataset)
    assert "Trials per class" in readme


def test_schrag2026_skips_run_with_zero_annotations_after_high_drift(
    tmp_path, monkeypatch, caplog
):
    """gh: subject 1's personal-stimulus game run has >10%% Trial/CSV drift,
    so ``_load_game_run``'s documented policy drops every label, returning a
    zero-annotation Raw. ``bids_interface._write_file`` hard-requires every
    Raw to carry annotations, so writing that Raw crashes the whole convert.
    ``_get_single_subject_data`` must skip (not return) a zero-annotation
    run, with a warning naming the subject and run, instead of crashing
    downstream."""
    import mne
    import numpy as np

    from moabb.datasets import schrag2026
    from moabb.datasets.schrag2026 import Schrag2026Pediatric

    eeg_dir = tmp_path / "P001" / "EEG"
    eeg_dir.mkdir(parents=True)
    std_name = "sub-P001_ses-S001_task-T2_acq-BW_M1_run-001_eeg.xdf"
    pers_name = "sub-P001_ses-S001_task-T3_acq-C3S1_M2_run-001_eeg.xdf"
    (eeg_dir / std_name).write_bytes(b"")
    (eeg_dir / pers_name).write_bytes(b"")

    info = mne.create_info(["Fz"], 256.0, "eeg")

    def fake_load_game_run(path):
        raw = mne.io.RawArray(np.zeros((1, 10)), info, verbose=False)
        if path.name == pers_name:
            return raw  # the >10%% drift run: zero annotations
        raw.set_annotations(
            mne.Annotations(onset=[0.0], duration=[5.0], description=["6.25"])
        )
        return raw

    monkeypatch.setattr(schrag2026, "_load_game_run", fake_load_game_run)
    dataset = Schrag2026Pediatric()
    monkeypatch.setattr(dataset, "data_path", lambda *a, **k: str(tmp_path / "P001"))

    with caplog.at_level("WARNING"):
        session = dataset._get_single_subject_data(1)

    runs = session["0"]
    assert set(runs) == {"0standard"}, "the zero-annotation run must be skipped"
    assert len(runs["0standard"].annotations) == 1
    assert any(
        "zero labelled trials" in record.message and "1personal" in record.message
        for record in caplog.records
    ), "a warning naming the subject/run must be logged"


def test_rozado2015_picks_scalp_channels_by_label_in_microvolts(monkeypatch):
    """Rozado2015 (#1070): channel 0 of the BioSemi stream is ``Trig1``.

    The loader took the first 32 channels by position (trigger served as Fp1,
    every label shifted, Cz dropped) and scaled microvolts as ADC counts.
    """
    from moabb.datasets import rozado2015
    from moabb.datasets.rozado2015 import Rozado2015

    scalp = list(Rozado2015._ch_names)
    labels = ["Trig1"] + scalp + [f"EX{i}" for i in range(1, 9)]
    n_times = 2048
    ts = 100.0 + np.arange(n_times) / 512.0
    # channel k (scalp k-1) holds a constant k microvolts; Trig1 a huge code
    data = np.tile(np.arange(len(labels), dtype=np.float32), (n_times, 1))
    data[:, 0] = 7697260.0
    channels = [{"label": [lab], "unit": ["microvolts"]} for lab in labels]
    eeg = {
        "info": {
            "type": ["EEG"],
            "nominal_srate": ["512"],
            "channel_count": [str(len(labels))],
            "desc": [{"channels": [{"channel": channels}]}],
        },
        "time_series": data,
        "time_stamps": ts,
    }
    markers = {
        "info": {"type": ["Markers"]},
        "time_series": [["229"], ["left"], ["nothing"], ["experiment_end"]],
        "time_stamps": np.array([100.1, 101.0, 102.0, 103.0]),
    }
    monkeypatch.setattr(rozado2015, "read_xdf", lambda path: ([markers, eeg], {}))

    raw = Rozado2015()._load_xdf_run("experiment.xdf")

    assert raw.ch_names == scalp + ["stim"]
    values = raw.get_data()
    np.testing.assert_allclose(values[:32, 0] * 1e6, np.arange(1, 33), rtol=1e-6)
    assert values[scalp.index("Cz"), 0] == pytest.approx(32e-6)
    stim = values[32]
    assert np.flatnonzero(stim).tolist() == [512, 1024]
    assert stim[512] == 1 and stim[1024] == 2

    channels[5]["unit"] = ["counts"]
    with pytest.raises(ValueError, match="Unexpected EEG units"):
        Rozado2015()._load_xdf_run("experiment.xdf")
    channels[5]["unit"] = ["microvolts"]
    channels[labels.index("Cz")]["label"] = ["A32"]
    with pytest.raises(ValueError, match="lacks channels"):
        Rozado2015()._load_xdf_run("experiment.xdf")


def _write_bdf(path, data_uv, status, sfreq, labels):
    """Write a 24-bit BDF the way the Gao2026 files are stored.

    The digital range is the 16-bit one (-32768..32767) and the physical
    range is set to the largest absolute sample of the file, so the stored
    counts fill the 16-bit range and the header scale is the true one.
    """
    n_sig, n_samp = data_uv.shape[0] + 1, data_uv.shape[1]
    n_rec = n_samp // int(sfreq)
    peak = float(np.abs(data_uv).max())
    counts = np.round(data_uv / peak * 32767).astype(np.int64)
    sigs = np.vstack([counts, status.astype(np.int64)])

    def field(values, width):
        return b"".join(str(v).ljust(width)[:width].encode("latin1") for v in values)

    names = list(labels) + ["Status"]
    head = b"\xffBIOSEMI" + b" " * 80 + b" " * 80 + b"01.01.25" + b"00.00.00"
    head += field([256 * (n_sig + 1)], 8) + b"24BIT".ljust(44) + field([n_rec], 8)
    head += field([1], 8) + field([n_sig], 4)
    head += field(names, 16) + field([""] * n_sig, 80) + field(["uV"] * n_sig, 8)
    head += field([-peak] * n_sig, 8) + field([peak] * n_sig, 8)
    head += field([-32768] * n_sig, 8) + field([32767] * n_sig, 8)
    head += field([""] * n_sig, 80) + field([int(sfreq)] * n_sig, 8)
    head += field([""] * n_sig, 32)
    spr = int(sfreq)
    rec = sigs[:, : n_rec * spr].reshape(n_sig, n_rec, spr).transpose(1, 0, 2)
    raw = (
        (rec.astype("<i4") & 0xFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3]
    )
    path.write_bytes(head + raw.tobytes())


def test_gao2026_keeps_bdf_header_amplitude_scale(tmp_path: Path, monkeypatch):
    """Gao2026 must return the amplitudes stored in the BDF, not 1/256 of them."""
    sfreq, n_samp = 1000.0, 4000
    labels = ["Fpz", "Fp1", "Fp2", "Oz"]
    rng = np.random.default_rng(0)
    data_uv = 20.0 * rng.standard_normal((len(labels), n_samp))  # EEG-sized, in uV
    status = np.zeros(n_samp)
    status[[500, 1500, 2500]] = [1, 2, 3]  # dog, bird, fish
    eeg_dir = tmp_path / "MNE-gao2026-data" / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    _write_bdf(eeg_dir / "sub-01_ses-01_task-AVI_eeg.bdf", data_uv, status, sfreq, labels)
    monkeypatch.setattr(
        "moabb.datasets.gao2026.dl.get_dataset_path", lambda *args: tmp_path
    )

    raw = Gao2026()._get_single_subject_data(1)["0"]["0"]

    step_uv = 2 * np.abs(data_uv).max() / 65535
    np.testing.assert_allclose(
        raw.get_data(picks=labels) * 1e6, data_uv, rtol=1e-3, atol=step_uv
    )
    assert len(raw.annotations) == 3


def test_brandl2020_places_berlin_labels_at_their_1005_sites():
    """Brandl2020 (#1364): CFC1-CFC8 and CCP1-CCP8 are Berlin labels for 10-5 sites.

    CFC1-CFC8, CCP7 and CCP8 had no position, and CCP1-CCP6 sat at the
    same-named 10-5 sites about 2 cm from their own (CCP1h-CCP6h).
    """
    labels = Brandl2020.METADATA.acquisition.sensors
    raw = Brandl2020()._make_raw(
        np.zeros((len(labels), 10)), labels, 1000.0, np.array([]), np.array([])
    )
    sites = [_BERLIN_TO_1005.get(ch, ch) for ch in labels]
    ref = mne.io.RawArray(
        np.zeros((len(sites), 10)), mne.create_info(sites, 1000.0, "eeg"), verbose=False
    )
    ref.set_montage("colin27_1005")

    placed = raw.get_montage().get_positions()["ch_pos"]
    expected = ref.get_montage().get_positions()["ch_pos"]
    assert sorted(placed) == sorted(labels)
    for ch, site in zip(labels, sites):
        np.testing.assert_allclose(placed[ch], expected[site], err_msg=ch)


def test_yang2025_scales_only_unrecognized_signal_units():
    """Convert unknown BDF microvolt units once, preserving recognized and stim channels."""
    info = mne.create_info(
        ["EEG_unknown", "ECG_unknown", "EOG_known", "STI 014"],
        sfreq=100.0,
        ch_types=["eeg", "ecg", "eog", "stim"],
    )
    data = np.full((4, 20), 5.0)
    raw = mne.io.RawArray(data.copy(), info, verbose=False)
    raw._orig_units = {
        "EEG_unknown": "n/a",
        "ECG_unknown": "n/a",
        "EOG_known": "µV",
        "STI 014": "n/a",
    }

    returned = _scale_unrecognized_signal_units(raw)

    assert returned is raw
    np.testing.assert_allclose(raw.get_data(picks=["EEG_unknown"]), 5e-6)
    np.testing.assert_allclose(raw.get_data(picks=["ECG_unknown"]), 5e-6)
    np.testing.assert_allclose(raw.get_data(picks=["EOG_known"]), 5.0)
    np.testing.assert_allclose(raw.get_data(picks=["STI 014"]), 5.0)


def test_find_intersecting_channels_keeps_original_case():
    import mne
    import numpy as np

    from moabb.datasets.utils import find_intersecting_channels

    class _D:
        return_all_modalities = False

        def __init__(self, names):
            info = mne.create_info(names, 100.0, "eeg")
            self.raw = mne.io.RawArray(np.zeros((len(names), 10)), info, verbose=False)

        def get_data(self, subjects):
            return {1: {"0": {"0": self.raw.copy()}}}

    d1 = _D(["Fp1", "Fpz", "Cz", "C3"])
    d2 = _D(["FP1", "FPZ", "CZ", "Pz"])
    chans, kept = find_intersecting_channels([d1, d2])
    assert sorted(chans) == ["Cz", "Fp1", "Fpz"]
    assert len(kept) == 2
