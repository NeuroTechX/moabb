"""Offline unit tests for NEMAR lazy session/run downloads and static structure inspection."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from moabb.datasets import base as base_module
from moabb.datasets import download as dl
from moabb.datasets.base import BaseBIDSDataset
from moabb.datasets.braininvaders import BI2012, Cattan2019_VR
from moabb.datasets.erpcore2021 import ErpCore2021_P3
from moabb.datasets.fake import FakeDataset
from moabb.datasets.Zhou2016 import Zhou2016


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
    with pytest.warns(RuntimeWarning, match="falling back"):
        ds.download(subject_list=[1], path=tmp_path, sessions="01", runs="1")
    assert fallback_subjects == [1]

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")
    with pytest.raises(dl.NemarDownloadError):
        ds.download(subject_list=[1], path=tmp_path, sessions="01", runs="1")
