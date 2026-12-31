"""Offline unit tests for NEMAR lazy session/run downloads and static structure inspection."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from moabb.datasets import Zhou2016
from moabb.datasets import base as base_module
from moabb.datasets import download as dl
from moabb.datasets.base import BaseBIDSDataset
from moabb.datasets.braininvaders import BI2012, Cattan2019_VR
from moabb.datasets.erpcore2021 import ErpCore2021_P3
from moabb.datasets.fake import FakeDataset
from moabb.datasets.ma2022 import Ma2022
from moabb.datasets.nieto2022 import Nieto2022
from moabb.datasets.peters2026 import Peters2026
from moabb.datasets.physionet_mi import PhysionetMI
from moabb.datasets.sosulski2019 import Sosulski2019
from moabb.datasets.wang2026_handwriting import Wang2026Handwriting


@dataclass(frozen=True)
class _FakeFile:
    path: str
    size: int | None = None


class _FakeIndex:
    def __init__(self, dataset_id, latest="v1.1.0", versions=("v1.0.0", "v1.1.0")):
        self.dataset_id = dataset_id
        self.latest = latest
        self._versions = {v: SimpleNamespace(version=v) for v in versions}

    def resolve_version(self, tag=None):
        requested = self.latest if tag in (None, "latest") else tag
        if requested not in self._versions:
            raise dl.NemarError(f"Unknown version {requested}")
        return self._versions[requested]


class _FakeNEMARClient:
    """In-memory NEMARClient stub returning synthetic manifests without network."""

    def __init__(self, manifests_by_version, *, latest="v1.1.0"):
        self._manifests = manifests_by_version
        self._latest = latest
        self.calls = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True

    def fetch_index(self, dataset):
        self.calls.append(("fetch_index", dataset))
        return _FakeIndex(dataset, latest=self._latest, versions=tuple(self._manifests))

    def fetch_manifest(self, index, version):
        self.calls.append(("fetch_manifest", index.dataset_id, version.version))
        return SimpleNamespace(files=tuple(self._manifests[version.version]))


def _build_mixed_manifest():
    """Return a rich multi-subject, multi-session, multi-run BIDS manifest."""
    return [
        # Root metadata and dotfiles / non-raw scopes
        _FakeFile(".bidsignore", 20),
        _FakeFile(".nemar/metadata.json", 500),
        _FakeFile("dataset_description.json", 300),
        _FakeFile("participants.tsv", 200),
        _FakeFile("sourcedata/sub-1_orig.mat", 999999),
        _FakeFile("derivatives/prep/sub-1/eeg/sub-1_task-mi_eeg.set", 888888),
        _FakeFile("code/convert.py", 1000),
        # Subject 1, session 0train, BrainVision (vhdr + eeg + vmrk + sidecars)
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-1_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-1_eeg.eeg", 5000),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-1_eeg.vmrk", 200),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-1_events.tsv", 150),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-2_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-2_eeg.eeg", 6000),
        _FakeFile("sub-1/ses-0train/eeg/sub-1_ses-0train_task-mi_run-2_eeg.vmrk", 200),
        # Subject 1, session 1test, run 10 (verifies natural sorting: 1, 2, 10)
        _FakeFile("sub-1/ses-1test/eeg/sub-1_ses-1test_task-mi_run-10_eeg.EDF", 4000),
        _FakeFile("sub-1/ses-1test/eeg/sub-1_ses-1test_task-mi_run-10_eeg.json", None),
        # Subject 2, EEGLAB (.set + .fdt) and different task
        _FakeFile("sub-2/ses-0train/eeg/sub-2_ses-0train_task-p300_run-1_eeg.set", 1000),
        _FakeFile("sub-2/ses-0train/eeg/sub-2_ses-0train_task-p300_run-1_eeg.fdt", 12000),
        # Subject 10, BDF (verifies natural subject sorting: 1, 2, 10)
        _FakeFile("sub-10/ses-0train/eeg/sub-10_ses-0train_task-mi_run-1_eeg.bdf", 3000),
        # Non-EEG modality under raw tree
        _FakeFile("sub-1/ses-0train/nirs/sub-1_ses-0train_task-mi_run-1_nirs.snirf", 700),
    ]


# ---------------------------------------------------------------------------
# Part B: Static dataset structure analysis without downloading data
# ---------------------------------------------------------------------------


def test_get_nemar_dataset_structure_parses_mixed_formats_without_double_counting():
    """Sidecars (.eeg/.vmrk/.fdt/.tsv/.json) add to byte size but not n_recordings."""
    client = _FakeNEMARClient({"v1.1.0": _build_mixed_manifest()})

    struct = dl.get_nemar_dataset_structure("nm000999", client=client)

    assert struct["nemar_id"] == "nm000999"
    assert struct["version"] == "v1.1.0"
    assert struct["n_subjects"] == 3
    assert struct["subjects"] == ["1", "2", "10"]
    assert struct["sessions"] == ["0train", "1test"]
    assert struct["sessions_by_subject"] == {
        "1": ["0train", "1test"],
        "2": ["0train"],
        "10": ["0train"],
    }
    assert struct["tasks"] == ["mi", "p300"]
    assert struct["runs"] == ["1", "2", "10"]
    assert struct["runs_by_subject_session"] == {
        "1": {"0train": ["1", "2"], "1test": ["10"]},
        "2": {"0train": ["1"]},
        "10": {"0train": ["1"]},
    }
    # 2 BrainVision (.vhdr) + 1 EDF (.EDF) + 1 EEGLAB (.set) + 1 BDF (.bdf) = 5
    assert struct["n_recordings"] == 5
    assert struct["file_formats"] == [".bdf", ".edf", ".set", ".vhdr"]
    # Sum of all raw non-dotfile sizes (excludes .bidsignore, .nemar/*, sourcedata, derivatives, code)
    expected_bytes = (
        300
        + 200
        + 100
        + 5000
        + 200
        + 150
        + 100
        + 6000
        + 200
        + 4000
        + 1000
        + 12000
        + 3000
        + 700
    )
    assert struct["total_size_bytes"] == expected_bytes
    assert not client.closed  # Caller-supplied client is not closed.


def test_get_nemar_dataset_structure_filters_and_version_selection():
    """BIDS filters (task, acquisition, session, subject, datatype) scope counts and bytes."""
    manifest_v1 = [
        _FakeFile("sub-001/eeg/sub-001_task-P3_eeg.set", 1000),
        _FakeFile("sub-001/eeg/sub-001_task-P3_eeg.fdt", 9000),
        _FakeFile("sub-001/eeg/sub-001_task-N170_eeg.set", 2000),
        _FakeFile("sub-001/eeg/sub-001_task-N170_eeg.fdt", 18000),
        _FakeFile("sub-002/eeg/sub-002_task-P3_eeg.set", 1100),
        _FakeFile("sub-002/eeg/sub-002_task-P3_eeg.fdt", 9900),
    ]
    manifest_v2 = [
        *manifest_v1,
        _FakeFile("sub-003/eeg/sub-003_task-P3_eeg.set", 1200),
        _FakeFile("sub-003/eeg/sub-003_task-P3_eeg.fdt", 10800),
    ]
    client = _FakeNEMARClient({"v1.0.0": manifest_v1, "v1.1.0": manifest_v2})

    struct_v1 = dl.get_nemar_dataset_structure(
        "nm000132", filters={"task": "P3"}, version="v1.0.0", client=client
    )
    assert struct_v1["version"] == "v1.0.0"
    assert struct_v1["n_subjects"] == 2
    assert struct_v1["subjects"] == ["001", "002"]
    assert struct_v1["sessions"] == []
    assert struct_v1["sessions_by_subject"] == {"001": [], "002": []}
    assert struct_v1["runs"] == []
    assert struct_v1["runs_by_subject_session"] == {"001": {"": []}, "002": {"": []}}
    assert struct_v1["tasks"] == ["P3"]
    assert struct_v1["n_recordings"] == 2
    assert struct_v1["total_size_bytes"] == 1000 + 9000 + 1100 + 9900
    assert struct_v1["file_formats"] == [".set"]

    # Prefixed entity filter values ("sub-001") also match cleanly.
    struct_sub1 = dl.get_nemar_dataset_structure(
        "nm000132",
        filters={"task": "P3", "subject": "sub-001"},
        version="v1.1.0",
        client=client,
    )
    assert struct_sub1["n_subjects"] == 1
    assert struct_sub1["subjects"] == ["001"]
    assert struct_sub1["n_recordings"] == 1
    assert struct_sub1["total_size_bytes"] == 10000


def test_dataset_get_structure_respects_nemar_bids_filters_and_subjects(monkeypatch):
    """BaseDataset.get_structure applies nemar_bids_filters and _nemar_subject without mutating."""
    manifest = [
        _FakeFile("sub-001/eeg/sub-001_task-P3_eeg.set", 100),
        _FakeFile("sub-001/eeg/sub-001_task-P3_eeg.fdt", 400),
        _FakeFile("sub-001/eeg/sub-001_task-MMN_eeg.set", 200),
        _FakeFile("sub-002/eeg/sub-002_task-P3_eeg.set", 150),
        _FakeFile("sub-002/eeg/sub-002_task-P3_eeg.fdt", 450),
    ]
    created_clients = []

    def _make_client():
        c = _FakeNEMARClient({"v1.1.1": manifest}, latest="v1.1.1")
        created_clients.append(c)
        return c

    monkeypatch.setattr(dl.nemar, "NEMARClient", _make_client)

    ds = ErpCore2021_P3()
    original_filters = dict(ds.nemar_bids_filters)

    all_p3 = ds.get_structure()
    assert all_p3["nemar_id"] == "nm000132"
    assert all_p3["subjects"] == ["001", "002"]
    assert all_p3["tasks"] == ["P3"]
    assert all_p3["n_recordings"] == 2
    assert all_p3["total_size_bytes"] == 1100
    assert created_clients[-1].closed is True

    # Filtering to MOABB subject 1 uses nemar_subject_template "{subject:03d}" -> "001"
    sub1_p3 = ds.get_structure(subjects=[1])
    assert sub1_p3["subjects"] == ["001"]
    assert sub1_p3["n_recordings"] == 1
    assert sub1_p3["total_size_bytes"] == 500
    assert ds.nemar_bids_filters == original_filters


def test_dataset_get_structure_filters_by_acquisition(monkeypatch):
    """Acquisition-filtered datasets (e.g. BI2012 training-only) exclude other acquisitions."""
    manifest = [
        _FakeFile(
            "sub-1/ses-0/eeg/sub-1_ses-0_acq-training_task-p300_run-0_eeg.vhdr", 100
        ),
        _FakeFile(
            "sub-1/ses-0/eeg/sub-1_ses-0_acq-training_task-p300_run-0_eeg.eeg", 900
        ),
        _FakeFile("sub-1/ses-0/eeg/sub-1_ses-0_acq-online_task-p300_run-0_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-0/eeg/sub-1_ses-0_acq-online_task-p300_run-0_eeg.eeg", 9000),
    ]
    monkeypatch.setattr(
        dl.nemar,
        "NEMARClient",
        lambda: _FakeNEMARClient({"v1.2.0": manifest}, latest="v1.2.0"),
    )

    ds = BI2012(training=True, online=False)
    struct = ds.get_structure()
    assert struct["n_subjects"] == 1
    assert struct["n_recordings"] == 1
    assert struct["total_size_bytes"] == 1000
    assert struct["file_formats"] == [".vhdr"]


def test_get_structure_errors_on_missing_nemar_id_and_invalid_inputs():
    """Datasets without nemar_id and invalid arguments raise clear ValueError."""
    ds = FakeDataset(n_subjects=2)
    ds.nemar_id = None

    with pytest.raises(ValueError, match="declares no nemar_id"):
        ds.get_structure()

    with pytest.raises(ValueError, match="non-empty string"):
        dl.get_nemar_dataset_structure("")

    ds.nemar_id = "nm000139"
    with pytest.raises(ValueError, match="subjects must not be empty"):
        ds.get_structure(subjects=[])


def test_get_nemar_dataset_structure_wraps_client_errors():
    """Client/network errors are wrapped in NemarDownloadError."""

    class _FailingClient:
        def fetch_index(self, dataset):
            raise dl.NemarError("unreachable")

    with pytest.raises(dl.NemarDownloadError, match="Could not inspect NEMAR dataset"):
        dl.get_nemar_dataset_structure("nm000139", client=_FailingClient())


# ---------------------------------------------------------------------------
# Part A: Session/run-level lazy download
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "session", "run", "expected_sub", "expected_ses", "expected_run"),
    [
        pytest.param("sub-01", "ses-0train", "run-1", "01", "0train", "1", id="prefixed"),
        pytest.param(1, 2, 3, "1", "2", "3", id="integers"),
        pytest.param(
            ["sub-01", "02"],
            ["ses-01", "02", "ses-01"],
            ["run-1", 2],
            ["01", "02"],
            ["01", "02"],
            ["1", "2"],
            id="lists-and-dedup",
        ),
    ],
)
def test_nemar_dl_normalizes_entity_filters(
    tmp_path, monkeypatch, subject, session, run, expected_sub, expected_ses, expected_run
):
    """nemar_dl strips sub-/ses-/run- prefixes and normalizes ints/lists."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))

    dl.nemar_dl(
        "nm000139",
        "BNCI2014-001",
        path=tmp_path,
        subject=subject,
        session=session,
        run=run,
        scope="raw",
    )

    assert len(calls) == 1
    assert calls[0]["subject"] == expected_sub
    assert calls[0]["session"] == expected_ses
    assert calls[0]["run"] == expected_run
    assert calls[0]["scope"] == "raw"


def test_download_forwards_sessions_and_runs_without_mutating_filters(
    tmp_path, monkeypatch
):
    """dataset.download forwards session/run kwargs to nemar.download cleanly."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    ds = FakeDataset(n_subjects=3, n_sessions=2, n_runs=3)
    ds.nemar_id = "nm000260"
    ds.nemar_use_bids = True
    ds.nemar_bids_filters = {"task": "p300", "acquisition": "training"}
    before = dict(ds.nemar_bids_filters)

    ds.download(subject_list=[1, 2], path=tmp_path, sessions="ses-01", runs=["run-1", 2])

    assert len(calls) == 2
    assert [c["subject"] for c in calls] == ["1", "2"]
    for call in calls:
        assert call["dataset"] == "nm000260"
        assert call["scope"] == "raw"
        assert call["task"] == "p300"
        assert call["acquisition"] == "training"
        assert call["session"] == "01"
        assert call["run"] == ["1", "2"]
    assert ds.nemar_bids_filters == before


def test_download_intersects_sessions_with_dataset_bids_filter(tmp_path, monkeypatch):
    """Dataset-level session filter (e.g. Cattan2019_VR) is respected, never bypassed."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    ds = Cattan2019_VR(virtual_reality=True, screen_display=False)
    assert ds.nemar_bids_filters == {"session": ["0VR"]}

    ds.download(subject_list=[1], path=tmp_path, sessions="ses-0VR", runs="run-0")
    assert len(calls) == 1
    assert calls[0]["session"] == "0VR"
    assert calls[0]["run"] == "0"
    assert ds.nemar_bids_filters == {"session": ["0VR"]}

    with pytest.raises(ValueError, match="do not match dataset BIDS filter"):
        ds.download(subject_list=[1], path=tmp_path, sessions="1PC")


def test_download_sessions_runs_on_bids_datasets(tmp_path, monkeypatch):
    """Both OpenNeuroMirrorMixin (Zhou2016) and plain BaseBIDSDataset forward filters."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    monkeypatch.setattr(
        "moabb.datasets._openneuro_mirror.get_download_provider", lambda: "auto"
    )

    zhou = Zhou2016()
    zhou.download(subject_list=[1], path=tmp_path, sessions="ses-0", runs=1)
    assert len(calls) == 1
    assert calls[0]["dataset"] == "nm000115"
    assert calls[0]["subject"] == "1"
    assert calls[0]["session"] == "0"
    assert calls[0]["run"] == "1"

    calls.clear()

    class _DummyBIDS(BaseBIDSDataset):
        nemar_id = "nm000305"

        def __init__(self):
            super().__init__(
                subjects=[1, 2],
                sessions_per_subject=2,
                events={"left_hand": 1},
                code="DummyBIDS",
                interval=[0, 2],
                paradigm="imagery",
            )

        def _download_subject(self, subject, path, force_update, update_path, verbose):
            return str(tmp_path)

    bids_ds = _DummyBIDS()
    bids_ds.download(subject_list=[2], path=tmp_path, sessions="01", runs="02")
    assert len(calls) == 1
    assert calls[0]["dataset"] == "nm000305"
    assert calls[0]["subject"] == "2"
    assert calls[0]["session"] == "01"
    assert calls[0]["run"] == "02"


def test_download_sessions_runs_validation_errors(tmp_path, monkeypatch):
    """Clear errors when sessions/runs are invalid or unsupported by provider/dataset."""
    # 1. Upstream provider rejects session/run lazy download.
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "upstream")
    ds_bids = FakeDataset(n_subjects=1)
    ds_bids.nemar_id = "nm000120"
    ds_bids.nemar_use_bids = True
    with pytest.raises(ValueError, match="provider is 'upstream'"):
        ds_bids.download(subject_list=[1], path=tmp_path, sessions="01")

    # 2. Dataset without nemar_id rejects session/run lazy download.
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    ds_no_nemar = FakeDataset(n_subjects=1)
    ds_no_nemar.nemar_id = None
    with pytest.raises(ValueError, match="declares no nemar_id"):
        ds_no_nemar.download(subject_list=[1], path=tmp_path, runs="1")

    # 3. Non-BIDS dataset (nemar_use_bids=False) rejects session/run lazy download.
    ds_sourcedata = FakeDataset(n_subjects=1)
    ds_sourcedata.nemar_id = "nm000139"
    ds_sourcedata.nemar_use_bids = False
    with pytest.raises(ValueError, match="nemar_use_bids=False"):
        ds_sourcedata.download(subject_list=[1], path=tmp_path, sessions="0train")

    # 4. Empty or malformed filter values raise ValueError/TypeError.
    with pytest.raises(ValueError, match="must not be empty"):
        ds_bids.download(subject_list=[1], path=tmp_path, sessions=[])
    with pytest.raises(ValueError, match="Invalid empty"):
        ds_bids.download(subject_list=[1], path=tmp_path, sessions="ses-")
    with pytest.raises(TypeError, match="got bool"):
        ds_bids.download(subject_list=[1], path=tmp_path, runs=True)


def test_nemar_dl_omits_unset_session_and_run_kwargs(tmp_path, monkeypatch):
    """Calling nemar_dl without session/run does not inject None kwargs into nemar.download."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))

    dl.nemar_dl("nm000139", "BNCI2014-001", path=tmp_path, subject="1")

    assert len(calls) == 1
    assert "session" not in calls[0]
    assert "run" not in calls[0]


def test_download_lazy_fallback_policy(tmp_path, monkeypatch):
    """Lazy BIDS download falls back with warning in auto mode and raises in nemar mode."""

    def _boom(**kw):
        raise dl.NemarError("mirror down")

    monkeypatch.setattr(dl.nemar, "download", _boom)

    ds = FakeDataset(n_subjects=1)
    ds.nemar_id = "nm000120"
    ds.nemar_use_bids = True
    fallback_subjects = []
    monkeypatch.setattr(
        ds, "data_path", lambda subject, **k: fallback_subjects.append(subject)
    )

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    with pytest.warns(RuntimeWarning, match="session/run filters are not applied"):
        ds.download(subject_list=[1], path=tmp_path, sessions="01", runs="1")
    assert fallback_subjects == [1]

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")
    with pytest.raises(dl.NemarDownloadError):
        ds.download(subject_list=[1], path=tmp_path, sessions="01", runs="1")


# ---------------------------------------------------------------------------
# Regression tests for review blockers & edge cases
# ---------------------------------------------------------------------------


def test_download_accepts_generator_sessions_and_runs(tmp_path, monkeypatch):
    """Single-use generators for sessions/runs are materialized, not exhausted (Blocker 1)."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    monkeypatch.setattr(
        "moabb.datasets._openneuro_mirror.get_download_provider", lambda: "auto"
    )

    ds = FakeDataset(n_subjects=2, n_sessions=2, n_runs=2)
    ds.nemar_id = "nm000120"
    ds.nemar_use_bids = True

    ds.download(
        subject_list=[1, 2],
        path=tmp_path,
        sessions=(s for s in ["ses-01", "02"]),
        runs=(r for r in [1, "run-2"]),
    )
    assert len(calls) == 2
    assert all(c["session"] == ["01", "02"] and c["run"] == ["1", "2"] for c in calls)

    calls.clear()
    Zhou2016().download(
        subject_list=[1, 2],
        path=tmp_path,
        sessions=(s for s in ["ses-0"]),
        runs=(r for r in [0, 1]),
    )
    assert len(calls) == 2
    assert all(c["session"] == ["0"] and c["run"] == ["0", "1"] for c in calls)


def test_selection_error_never_falls_back_on_lazy_download(tmp_path, monkeypatch):
    """Mistyped session/run causing SelectionError raises instead of full fallback (Blocker 2)."""
    nemar_calls = []
    fallback_calls = []

    def _no_match(**kw):
        nemar_calls.append(kw)
        raise dl.SelectionError("no files matched")

    monkeypatch.setattr(dl.nemar, "download", _no_match)
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    monkeypatch.setattr(
        "moabb.datasets._openneuro_mirror.get_download_provider", lambda: "auto"
    )
    monkeypatch.setattr(
        "moabb.datasets.erpcore2021.get_download_provider", lambda: "auto"
    )
    monkeypatch.setattr(
        "moabb.datasets.physionet_mi.get_download_provider", lambda: "auto"
    )

    # 1. BaseDataset with nemar_use_bids=True
    ds = FakeDataset(n_subjects=1)
    ds.nemar_id = "nm000120"
    ds.nemar_use_bids = True
    monkeypatch.setattr(ds, "data_path", lambda *a, **k: fallback_calls.append("base"))
    with pytest.raises(dl.NemarSelectionError):
        ds.download(subject_list=[1], path=tmp_path, sessions="nonexistent")
    assert fallback_calls == []

    # 2. OpenNeuroMirrorMixin (Zhou2016)
    zhou = Zhou2016()
    monkeypatch.setattr(zhou, "data_path", lambda *a, **k: fallback_calls.append("zhou"))
    with pytest.raises(dl.NemarSelectionError):
        zhou.download(subject_list=[1], path=tmp_path, sessions="nonexistent")
    assert fallback_calls == []

    # 3. ErpCore2021_P3
    erp = ErpCore2021_P3()
    monkeypatch.setattr(
        erp, "download_by_subject", lambda *a, **k: fallback_calls.append("erp")
    )
    with pytest.raises(dl.NemarSelectionError):
        erp.download(subject_list=[1], path=tmp_path, runs="99")
    assert fallback_calls == []

    # 4. PhysionetMI
    pmi = PhysionetMI()
    monkeypatch.setattr(pmi, "data_path", lambda *a, **k: fallback_calls.append("pmi"))
    with pytest.raises(dl.NemarSelectionError):
        pmi.download(subject_list=[1], path=tmp_path, runs="99")
    assert fallback_calls == []


def test_openneuro_mirror_transport_fallback_does_not_call_nemar_twice(
    tmp_path, monkeypatch
):
    """Transport error in OpenNeuroMirrorMixin.download skips _mirror_root on fallback (Blocker 2)."""
    nemar_calls = []
    upstream_calls = []

    def _transport_fail(**kw):
        nemar_calls.append(kw)
        raise dl.NemarError("network timeout")

    monkeypatch.setattr(dl.nemar, "download", _transport_fail)
    monkeypatch.setattr(
        "moabb.datasets._openneuro_mirror.get_download_provider", lambda: "auto"
    )

    nieto = Nieto2022()
    monkeypatch.setattr(
        "moabb.datasets.nieto2022.dl.data_dl",
        lambda url, *a, **k: upstream_calls.append(url) or str(tmp_path / "f.bdf"),
    )
    with pytest.warns(RuntimeWarning, match="session/run filters are not applied"):
        nieto.download(subject_list=[1], path=tmp_path, sessions="ses-01")

    # Exactly ONE NEMAR attempt (not re-entered inside data_path/_mirror_root!)
    assert len(nemar_calls) == 1
    assert len(upstream_calls) == 3  # 3 sessions fetched from upstream OpenNeuro


def test_all_overriding_subclasses_support_sessions_and_runs(tmp_path, monkeypatch):
    """All 6 subclasses overriding download() accept sessions/runs cleanly (Blocker 3)."""
    calls = []
    monkeypatch.setattr(dl.nemar, "download", lambda **kw: calls.append(kw))
    for mod_path in (
        "moabb.datasets.base.get_download_provider",
        "moabb.datasets._openneuro_mirror.get_download_provider",
        "moabb.datasets.ma2022.get_download_provider",
        "moabb.datasets.erpcore2021.get_download_provider",
        "moabb.datasets.physionet_mi.get_download_provider",
    ):
        monkeypatch.setattr(mod_path, lambda: "auto")

    # 1. Nieto2022
    Nieto2022().download(subject_list=[1], path=tmp_path, sessions="ses-01", runs=1)
    assert calls[-1]["dataset"] == "on003626"
    assert calls[-1]["session"] == "01"
    assert calls[-1]["run"] == "1"

    # 2. Peters2026
    calls.clear()
    peters = Peters2026()
    orig_peters_filters = dict(peters.nemar_bids_filters)
    peters.download(subject_list=[1], path=tmp_path, sessions="ses-01", runs="run-1")
    assert calls[-1]["dataset"] == "on007720"
    assert calls[-1]["session"] == "01"
    assert calls[-1]["run"] == "1"
    assert peters.nemar_bids_filters == orig_peters_filters

    # 3. Ma2022
    calls.clear()
    Ma2022().download(subject_list=[1], path=tmp_path, sessions="ses-01", runs=1)
    assert calls[-1]["dataset"] == "nm000288"
    assert calls[-1]["session"] == "01"
    assert calls[-1]["run"] == "1"

    # 4. ErpCore2021_P3 (calls nemar.download for task + subject sidecars)
    calls.clear()
    ErpCore2021_P3().download(subject_list=[1], path=tmp_path, sessions="01", runs=1)
    assert calls[0]["dataset"] == "nm000132"
    assert calls[0]["task"] == "P3"
    assert calls[0]["session"] == "01"
    assert calls[0]["run"] == "1"

    # 5. PhysionetMI
    calls.clear()
    PhysionetMI().download(subject_list=[1], path=tmp_path, runs=4)
    assert calls[-1]["dataset"] == "on004362"
    assert calls[-1]["subject"] == "001"
    assert calls[-1]["task"] == "motion"
    assert calls[-1]["run"] == "4"

    # 6. Wang2026Handwriting (nemar_id=None) raises clear ValueError
    with pytest.raises(ValueError, match="declares no nemar_id"):
        Wang2026Handwriting().download(subject_list=[1], path=tmp_path, sessions="01")


def test_get_structure_include_exclude_and_sosulski2019(monkeypatch):
    """include/exclude globs work, fixing Sosulski2019(load_soa_60=False) (Blocker 4)."""
    manifest = [
        _FakeFile("sub-1/ses-0soa60/eeg/sub-1_ses-0soa60_acq-soa60_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-0soa60/eeg/sub-1_ses-0soa60_acq-soa60_eeg.eeg", 5000),
        _FakeFile("sub-1/ses-1soa120/eeg/sub-1_ses-1soa120_acq-soa120_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-1soa120/eeg/sub-1_ses-1soa120_acq-soa120_eeg.eeg", 6000),
        _FakeFile("sub-2/ses-1soa120/eeg/sub-2_ses-1soa120_acq-soa120_eeg.vhdr", 100),
        _FakeFile("sub-2/ses-1soa120/eeg/sub-2_ses-1soa120_acq-soa120_eeg.eeg", 7000),
    ]
    client = _FakeNEMARClient({"v1.0.0": manifest}, latest="v1.0.0")
    monkeypatch.setattr(dl.nemar, "NEMARClient", lambda: client)

    ds = Sosulski2019(load_soa_60=False)
    struct = ds.get_structure()
    assert struct["sessions"] == ["1soa120"]
    assert struct["n_recordings"] == 2
    assert struct["total_size_bytes"] == 100 + 6000 + 100 + 7000

    inc_struct = dl.get_nemar_dataset_structure(
        "nm000282", filters={"include": "sub-1/**"}, client=client
    )
    assert inc_struct["subjects"] == ["1"]
    assert inc_struct["n_recordings"] == 2


def test_get_structure_filter_validation_and_entity_forms():
    """Unknown keys, bad scope, and entity forms validate cleanly (Blocker 4)."""
    manifest = [
        _FakeFile("sub-1/ses-0/eeg/sub-1_ses-0_acq-training_task-p300_eeg.vhdr", 100),
        _FakeFile("sub-1/ses-0/eeg/sub-1_ses-0_acq-online_task-p300_eeg.vhdr", 200),
    ]
    client = _FakeNEMARClient({"v1.0.0": manifest}, latest="v1.0.0")

    with pytest.raises(ValueError, match="Unknown BIDS filter key"):
        dl.get_nemar_dataset_structure(
            "nm000260", filters={"sessions": "0"}, client=client
        )

    with pytest.raises(ValueError, match="Unknown BIDS scope"):
        dl.get_nemar_dataset_structure(
            "nm000260", filters={"scope": "bogus"}, client=client
        )

    # entity as iterable of "key=value" strings works
    res = dl.get_nemar_dataset_structure(
        "nm000260", filters={"entity": ["acq=training", "task=p300"]}, client=client
    )
    assert res["n_recordings"] == 1
    assert res["total_size_bytes"] == 100

    # Non-mapping/non-iterable or bare string entity raises TypeError; bad syntax raises ValueError
    with pytest.raises(TypeError, match="entity filter"):
        dl.get_nemar_dataset_structure("nm000260", filters={"entity": 123}, client=client)
    with pytest.raises(TypeError, match="entity filter"):
        dl.get_nemar_dataset_structure(
            "nm000260", filters={"entity": "acq=training"}, client=client
        )
    with pytest.raises(ValueError, match="key=value"):
        dl.get_nemar_dataset_structure(
            "nm000260", filters={"entity": ["badtoken"]}, client=client
        )


def test_fif_gz_and_path_parsing_edge_cases():
    """.fif.gz recordings, derivatives/README, nested eeg/ subdirs, whitespace prefix (Blockers 5 & Polish)."""
    manifest = [
        _FakeFile("derivatives/README", 50),
        _FakeFile("sub-1/ses-0/eeg/sub-1_ses-0_task-mi_run-1_eeg.fif.gz", 1500),
        _FakeFile("sub-1/ses-0/eeg/nested/sub-1_ses-0_task-mi_run-2_eeg.vhdr", 250),
    ]
    client = _FakeNEMARClient({"v1.0.0": manifest}, latest="v1.0.0")

    # derivatives/README must not treat "README" as a pipeline name
    parsed_deriv = dl._parse_bids_manifest_path("derivatives/README")
    assert parsed_deriv["scope"] == "derivatives"
    assert parsed_deriv["pipeline"] is None

    struct = dl.get_nemar_dataset_structure("nm000999", client=client)
    assert struct["n_recordings"] == 2
    assert struct["runs"] == ["1", "2"]
    assert struct["file_formats"] == [".fif.gz", ".vhdr"]
    assert struct["total_size_bytes"] == 1750

    # Whitespace after entity prefix is trimmed; blank after prefix raises ValueError
    assert dl._normalize_bids_entity_values("ses- 01", "ses", name="sessions") == "01"
    with pytest.raises(ValueError, match="Invalid empty"):
        dl._normalize_bids_entity_values("ses-   ", "ses", name="sessions")


def test_bytes_and_bool_list_validation_rejected(tmp_path):
    """bytes/bytearray and [bool] are rejected in entity filters and get_structure (Blocker 6)."""
    with pytest.raises(TypeError, match="got bytes"):
        dl._normalize_bids_entity_values(b"01", "ses", name="sessions")
    with pytest.raises(TypeError, match="got bytearray"):
        dl._normalize_bids_entity_values(bytearray(b"01"), "run", name="runs")

    ds = FakeDataset(n_subjects=2)
    ds.nemar_id = "nm000139"
    with pytest.raises(TypeError, match="got bytes"):
        ds.get_structure(subjects=b"1")
    with pytest.raises(TypeError, match="got bool"):
        ds.get_structure(subjects=[True])
    with pytest.raises(TypeError, match="got bytes"):
        ds.get_structure(subjects=[b"1"])
