"""Offline tests for :class:`moabb.datasets.osf_bids.OsfDataset`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mne
import mne_bids
import numpy as np
import pytest
import requests

import moabb.datasets as moabb_datasets
from moabb.datasets import OsfDataset
from moabb.datasets.osf_bids import OsfDataset as OsfDatasetDirect
from moabb.datasets.utils import dataset_dict, dataset_list
from moabb.paradigms import MotorImagery


API_BASE = "https://api.osf.io/v2"
FILES_BASE = "https://files.osf.io/v1/resources"


def _build_mini_bids_dataset(
    root: Path,
    *,
    subject_labels: tuple[str, ...] = ("01", "02"),
    task: str = "imagery",
    fmt: str = "BrainVision",
) -> Path:
    """Create a real miniature BIDS EEG dataset on disk using MNE-BIDS."""
    sfreq = 128.0
    ch_names = ["C3", "Cz", "C4"]
    n_times = int(20 * sfreq)
    rng = np.random.default_rng(42)

    for idx, sub_label in enumerate(subject_labels, start=1):
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
        info.set_montage("colin27_1020")
        data = rng.standard_normal((len(ch_names), n_times)) * 1e-5 + idx * 1e-6
        raw = mne.io.RawArray(data, info, verbose=False)
        onsets = [1.0, 4.0, 7.0, 10.0, 13.0, 16.0]
        durations = [2.0] * len(onsets)
        descriptions = [
            "left_hand",
            "right_hand",
            "left_hand",
            "right_hand",
            "left_hand",
            "right_hand",
        ]
        raw.set_annotations(mne.Annotations(onsets, durations, descriptions))
        bids_path = mne_bids.BIDSPath(
            root=root,
            subject=sub_label,
            session="01",
            task=task,
            run="01",
            datatype="eeg",
            suffix="eeg",
        )
        mne_bids.write_raw_bids(
            raw, bids_path, format=fmt, allow_preload=True, overwrite=True, verbose=False
        )
    return root


class _FakeResponse:
    """Minimal HTTP response stub compatible with requests.Session.get."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_payload: Any = None,
        content: bytes = b"",
        url: str = "",
        stream_error: Exception | None = None,
    ):
        self.status_code = status_code
        self._json_payload = json_payload
        self._content = content
        self.url = url
        self._stream_error = stream_error
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Error for url: {self.url}", response=self
            )

    def json(self) -> Any:
        if self._json_payload is None:
            raise ValueError("No JSON payload")
        return self._json_payload

    def iter_content(self, chunk_size: int = 65536):
        if self._stream_error is not None:
            yield self._content[: max(1, len(self._content) // 2)]
            raise self._stream_error
        for start in range(0, len(self._content), chunk_size):
            yield self._content[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class _FakeOsfServer:
    """Offline OSF REST v2 API + file download server backed by a local tree."""

    def __init__(
        self,
        source_root: Path,
        *,
        project_id: str = "abc12",
        storage_provider: str = "osfstorage",
        page_size: int = 100,
    ):
        self.source_root = Path(source_root)
        self.project_id = project_id
        self.storage_provider = storage_provider
        self.page_size = page_size
        self.api_pages: dict[str, dict[str, Any]] = {}
        self.files: dict[str, Path] = {}
        self.listing_requests: list[str] = []
        self.download_requests: list[str] = []
        self.fail_urls: dict[str, int | Exception] = {}
        self._folder_counter = 0
        self._build_index()

    def _build_index(self) -> None:
        root_url = f"{API_BASE}/nodes/{self.project_id}/files/{self.storage_provider}/"
        self._register_dir(self.source_root, root_url, "/")

    def _register_dir(self, directory: Path, base_url: str, rel_prefix: str) -> None:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
        items = []
        for child in children:
            if child.is_dir():
                self._folder_counter += 1
                folder_url = (
                    f"{API_BASE}/nodes/{self.project_id}/files/"
                    f"{self.storage_provider}/folder{self._folder_counter}/"
                )
                sub_prefix = f"{rel_prefix}{child.name}/"
                self._register_dir(child, folder_url, sub_prefix)
                items.append(
                    {
                        "id": f"folder{self._folder_counter}",
                        "type": "files",
                        "attributes": {
                            "kind": "folder",
                            "name": child.name,
                            "materialized_path": sub_prefix,
                        },
                        "relationships": {
                            "files": {"links": {"related": {"href": folder_url}}}
                        },
                    }
                )
            else:
                rel_file = f"{rel_prefix}{child.name}"
                dl_url = (
                    f"{FILES_BASE}/{self.project_id}/providers/"
                    f"{self.storage_provider}{rel_file}"
                )
                self.files[dl_url] = child
                items.append(
                    {
                        "id": f"file-{len(self.files)}",
                        "type": "files",
                        "attributes": {
                            "kind": "file",
                            "name": child.name,
                            "materialized_path": rel_file,
                        },
                        "links": {"download": dl_url},
                    }
                )

        chunks = [
            items[i : i + self.page_size] for i in range(0, len(items), self.page_size)
        ] or [[]]
        first_url = f"{base_url}?page[size]=100"
        page_urls = [first_url] + [
            f"{first_url}&page={idx}" for idx in range(2, len(chunks) + 1)
        ]
        for idx, chunk in enumerate(chunks):
            next_url = page_urls[idx + 1] if idx + 1 < len(chunks) else None
            self.api_pages[page_urls[idx]] = {"data": chunk, "links": {"next": next_url}}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> _FakeOsfServer:
        server = self

        def fake_get(session_self, url, *args, **kwargs):
            if url in server.fail_urls:
                failure = server.fail_urls[url]
                if isinstance(failure, int):
                    return _FakeResponse(status_code=failure, url=url)
                if url in server.files:
                    server.download_requests.append(url)
                    return _FakeResponse(
                        status_code=200,
                        content=server.files[url].read_bytes(),
                        url=url,
                        stream_error=failure,
                    )
                raise failure

            if url in server.api_pages:
                server.listing_requests.append(url)
                return _FakeResponse(
                    status_code=200, json_payload=server.api_pages[url], url=url
                )
            if url in server.files:
                server.download_requests.append(url)
                return _FakeResponse(
                    status_code=200, content=server.files[url].read_bytes(), url=url
                )
            return _FakeResponse(status_code=404, url=url)

        monkeypatch.setattr(requests.Session, "get", fake_get)
        return self


@pytest.fixture
def bids_source(tmp_path: Path) -> Path:
    """Real miniature 2-subject BrainVision BIDS dataset plus an unrelated folder."""
    src = tmp_path / "remote_osf"
    _build_mini_bids_dataset(src, subject_labels=("01", "02"), fmt="BrainVision")
    # Unrelated sibling folder that lazy per-subject downloads must never touch.
    derivatives = src / "derivatives"
    derivatives.mkdir()
    (derivatives / "heavy_file.bin").write_bytes(b"do-not-download")
    return src


@pytest.mark.filterwarnings(
    "ignore:Converting data files to BrainVision.*:RuntimeWarning"
)
def test_end_to_end_get_data_and_paradigm_with_pagination(
    bids_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end OsfDataset + MotorImagery loads real BIDS files across paginated OSF listings."""
    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))

    # page_size=2 forces multi-page pagination at root and inside sub-01/ses-01/eeg.
    server = _FakeOsfServer(bids_source, project_id="abc12", page_size=2).install(
        monkeypatch
    )

    ds = OsfDataset(
        project_id="abc12",
        subjects=[1, 2],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )

    # Instantiating with explicit subjects must not touch the network.
    assert server.listing_requests == []
    assert server.download_requests == []

    data = ds.get_data(subjects=[1])
    assert list(data.keys()) == [1]
    assert list(data[1].keys()) == ["01"]
    assert list(data[1]["01"].keys()) == ["01"]
    raw = data[1]["01"]["01"]
    assert isinstance(raw, mne.io.BaseRaw)
    assert raw.ch_names == ["C3", "Cz", "C4"]
    assert raw.info["sfreq"] == 128.0

    # Verify pagination actually traversed subsequent pages.
    assert any("&page=2" in url for url in server.listing_requests)

    # Verify lazy subject scoping: sub-02 and derivatives were never downloaded.
    assert any("/sub-01/" in url for url in server.download_requests)
    assert not any("/sub-02/" in url for url in server.download_requests)
    assert not any("/derivatives/" in url for url in server.download_requests)
    local_root = cache_dir / "MNE-osfdataset-abc12-data"
    assert (local_root / "dataset_description.json").is_file()
    assert (local_root / "sub-01").is_dir()
    assert not (local_root / "sub-02").exists()
    assert not (local_root / "derivatives").exists()

    # Compare loaded signal values directly against the source BIDS file.
    expected_raw = mne_bids.read_raw_bids(
        mne_bids.BIDSPath(
            root=bids_source,
            subject="01",
            session="01",
            task="imagery",
            run="01",
            datatype="eeg",
            suffix="eeg",
            extension=".vhdr",
        ),
        verbose=False,
    )
    np.testing.assert_allclose(raw.get_data(), expected_raw.get_data())

    # End-to-end paradigm extraction (no extra downloads on cache hit).
    prev_downloads = len(server.download_requests)
    paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"])
    X, y, meta = paradigm.get_data(ds, subjects=[1])
    assert len(server.download_requests) == prev_downloads
    # MNE Epochs over [0, 2] s at 128 Hz includes both endpoints: 2 * 128 + 1 = 257.
    assert X.shape == (6, 3, 257)
    assert list(y) == [
        "left_hand",
        "right_hand",
        "left_hand",
        "right_hand",
        "left_hand",
        "right_hand",
    ]
    assert len(meta) == 6


def test_cache_hit_and_force_update(
    bids_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """force_update=False reuses local files (0 download GETs); force_update=True re-downloads."""
    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))
    server = _FakeOsfServer(bids_source, project_id="cache1").install(monkeypatch)

    ds = OsfDataset(
        project_id="cache1",
        subjects=[1, 2],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )

    paths1 = ds.data_path(1)
    assert len(paths1) == 1
    first_downloads = len(server.download_requests)
    first_listings = len(server.listing_requests)
    assert first_downloads > 0

    # Second call on the same instance makes 0 download GETs and 0 listing GETs.
    paths2 = ds.data_path(1, force_update=False)
    assert paths2 == paths1
    assert len(server.download_requests) == first_downloads
    assert len(server.listing_requests) == first_listings

    # Fresh instance pointing to the same cache directory makes 0 HTTP requests at all
    # (completely offline: 0 listing GETs and 0 file-download GETs).
    ds_fresh = OsfDataset(
        project_id="cache1",
        subjects=[1, 2],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    # _get_path_search_params resolves local sub-01 even before _download_subject runs.
    assert ds_fresh._get_path_search_params(1)["subjects"] == "01"

    paths3 = ds_fresh.data_path(1, force_update=False)
    assert paths3 == paths1
    assert len(server.download_requests) == first_downloads
    assert len(server.listing_requests) == first_listings

    # Also verify a brand-new instance works with network completely blocked.
    def fail_if_called(session_self, url, *args, **kwargs):
        raise AssertionError(f"Unexpected network request on cached subject: {url}")

    monkeypatch.setattr(requests.Session, "get", fail_if_called)
    ds_offline = OsfDataset(
        project_id="cache1",
        subjects=[1, 2],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    assert ds_offline.data_path(1, force_update=False) == paths1
    offline_data = ds_offline.get_data(subjects=[1])
    assert isinstance(offline_data[1]["01"]["01"], mne.io.BaseRaw)

    # Restore fake OSF server, mutate a cached file, and confirm force_update=True refreshes it.
    server.install(monkeypatch)
    dd_local = cache_dir / "MNE-osfdataset-cache1-data" / "dataset_description.json"
    original_bytes = dd_local.read_bytes()
    dd_local.write_bytes(b'{"stale": true}')

    ds_fresh.data_path(1, force_update=True)
    assert len(server.download_requests) == first_downloads * 2
    assert dd_local.read_bytes() == original_bytes


def test_nested_root_path_support(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """root_path locates a BIDS root nested inside an OSF storage subfolder."""
    remote_root = tmp_path / "remote_nested"
    nested_bids = remote_root / "study" / "bids_data"
    _build_mini_bids_dataset(nested_bids, subject_labels=("01",), fmt="BrainVision")
    unrelated = remote_root / "other_folder"
    unrelated.mkdir()
    (unrelated / "ignored.txt").write_text("ignored")

    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))
    server = _FakeOsfServer(remote_root, project_id="nest99").install(monkeypatch)

    ds = OsfDataset(
        project_id="nest99",
        subjects=[1],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
        root_path="/study/bids_data/",
    )
    assert ds.root_path == "study/bids_data"

    data = ds.get_data(subjects=[1])
    assert isinstance(data[1]["01"]["01"], mne.io.BaseRaw)
    assert not any("ignored.txt" in url for url in server.download_requests)

    # Missing root_path raises a clear ValueError.
    ds_missing = OsfDataset(
        project_id="nest99",
        subjects=[1],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
        root_path="study/does_not_exist",
    )
    with pytest.raises(ValueError, match="root_path"):
        ds_missing.data_path(1)


def test_auto_discover_subjects_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """subjects=None discovers and naturally sorts sub-* folders from the OSF root."""
    remote_root = tmp_path / "remote_auto"
    _build_mini_bids_dataset(
        remote_root, subject_labels=("10", "2", "1"), fmt="BrainVision"
    )
    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))
    server = _FakeOsfServer(remote_root, project_id="auto1", page_size=2).install(
        monkeypatch
    )

    ds = OsfDataset(
        project_id="auto1",
        subjects=None,
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    # Numeric BIDS labels sort numerically (1, 2, 10), not lexicographically.
    assert ds.subject_list == ["1", "2", "10"]
    # Discovery must list only the BIDS root (no downloads and no subject recursion).
    assert server.download_requests == []
    assert all("/folder" not in url for url in server.listing_requests)

    # Subsequent load of subject "2" reuses cached root listing and loads cleanly.
    data = ds.get_data(subjects=["2"])
    assert isinstance(data["2"]["01"]["01"], mne.io.BaseRaw)
    assert not any("/sub-1/" in url for url in server.download_requests)
    assert not any("/sub-10/" in url for url in server.download_requests)


def test_auto_discover_raises_when_no_subject_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """subjects=None raises ValueError if the OSF root has no sub-* folders."""
    remote_root = tmp_path / "empty_bids"
    remote_root.mkdir()
    (remote_root / "README.md").write_text("no subjects here")
    _FakeOsfServer(remote_root, project_id="empty1").install(monkeypatch)

    with pytest.raises(ValueError, match="No BIDS subject folders"):
        OsfDataset(
            project_id="empty1",
            subjects=None,
            events={"left_hand": 1},
            interval=[0, 1],
            paradigm="imagery",
        )


@pytest.mark.parametrize(
    ("sub_label", "requested_subject"), [("1", 1), ("01", 1), ("001", 1), ("01", "01")]
)
def test_subject_padding_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sub_label: str,
    requested_subject: int | str,
):
    """Both unpadded and zero-padded BIDS subject folders resolve and load cleanly."""
    remote_root = tmp_path / f"remote_{sub_label}"
    _build_mini_bids_dataset(remote_root, subject_labels=(sub_label,), fmt="BrainVision")
    cache_dir = tmp_path / f"cache_{sub_label}"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))
    _FakeOsfServer(remote_root, project_id=f"pad{sub_label}").install(monkeypatch)

    ds = OsfDataset(
        project_id=f"pad{sub_label}",
        subjects=[requested_subject],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    data = ds.get_data(subjects=[requested_subject])
    assert isinstance(data[requested_subject]["01"]["01"], mne.io.BaseRaw)


def test_ambiguous_zero_padded_subject_folders_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Having both sub-01 and sub-001 for integer subject 1 raises ValueError."""
    remote_root = tmp_path / "ambig"
    _build_mini_bids_dataset(remote_root, subject_labels=("01", "001"), fmt="BrainVision")
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    _FakeOsfServer(remote_root, project_id="ambig1").install(monkeypatch)

    ds = OsfDataset(
        project_id="ambig1",
        subjects=[1],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    with pytest.raises(ValueError, match="Ambiguous BIDS subject folders"):
        ds.data_path(1)


@pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
def test_edf_format_and_extra_params_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """EDF BIDS files load cleanly and path_search_params/read_extra_params are respected."""
    remote_root = tmp_path / "remote_edf"
    _build_mini_bids_dataset(remote_root, subject_labels=("01",), task="motor", fmt="EDF")
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    _FakeOsfServer(remote_root, project_id="edf01").install(monkeypatch)

    ds = OsfDataset(
        project_id="edf01",
        subjects=[1],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
        path_search_params={"tasks": "motor"},
        read_extra_params={"infer_types": False},
    )
    data = ds.get_data(subjects=[1])
    assert isinstance(data[1]["01"]["01"], mne.io.BaseRaw)
    assert ds._get_read_extra_params(1) == {"infer_types": False}

    # Filtering for a non-existent task returns no paths.
    ds_other_task = OsfDataset(
        project_id="edf01",
        subjects=[1],
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
        path_search_params={"tasks": "other"},
    )
    assert ds_other_task.data_path(1) == []


@pytest.mark.parametrize(
    "raw_id",
    [
        "abc12",
        " https://osf.io/abc12/ ",
        "http://osf.io/abc12",
        "https://www.osf.io/abc12/",
        "osf.io/abc12/",
    ],
)
def test_project_id_url_normalization_and_no_code_warning(raw_id: str, caplog):
    """OSF URLs normalize to the node ID and default code produces no BaseDataset warning."""
    with caplog.at_level(logging.WARNING, logger="moabb.datasets.base"):
        ds = OsfDataset(
            project_id=raw_id,
            subjects=[1],
            events={"left_hand": 1},
            interval=[0, 1],
            paradigm="imagery",
        )
    assert ds.project_id == "abc12"
    assert ds.code == "OsfDataset-abc12"
    assert caplog.records == []


@pytest.mark.parametrize(
    "bad_project_id",
    [
        "",
        "   ",
        "../evil",
        "abc/def",
        "abc de",
        "https://example.com/abcde",
        "https://osf.io/abcde/extra",
        "https://osf.io/abcde?foo=bar",
        "https://osf.io/abcde#frag",
        12345,
    ],
)
def test_invalid_project_id_raises(bad_project_id: Any):
    """Invalid project_id values fail fast with ValueError."""
    with pytest.raises(ValueError, match="project_id|OSF project"):
        OsfDataset(
            project_id=bad_project_id,
            subjects=[1],
            events={"left_hand": 1},
            interval=[0, 1],
            paradigm="imagery",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"storage_provider": "../bad"},
        {"storage_provider": ""},
        {"root_path": "../escape"},
        {"root_path": "a/../b"},
        {"root_path": "a\\b"},
        {"root_path": "C:/evil"},
        {"root_path": "C:evil"},
        {"root_path": "a/C:evil"},
        {"timeout": 0},
        {"timeout": -5},
        {"timeout": True},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": float("-inf")},
        {"sessions_per_subject": 0},
        {"subjects": []},
    ],
)
def test_invalid_constructor_arguments_raise(kwargs: dict[str, Any]):
    """Invalid storage_provider, root_path, timeout, sessions, or empty subjects raise ValueError."""
    base = {
        "project_id": "abc12",
        "subjects": [1],
        "events": {"left_hand": 1},
        "interval": [0, 1],
        "paradigm": "imagery",
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        OsfDataset(**base)


@pytest.mark.parametrize("bad_subjects", ["01", b"01"])
def test_bare_str_or_bytes_subjects_raises_type_error(bad_subjects: str | bytes):
    """Passing a bare string or bytes for subjects raises TypeError instead of iterating chars."""
    with pytest.raises(TypeError, match="subjects must be a sequence"):
        OsfDataset(
            project_id="abc12",
            subjects=bad_subjects,  # type: ignore[arg-type]
            events={"left_hand": 1},
            interval=[0, 1],
            paradigm="imagery",
        )


@pytest.mark.parametrize(
    "malicious_name",
    [
        "../evil.txt",
        "/etc/passwd",
        "sub-01/../../evil",
        "..",
        "C:evil.txt",
        "C:/evil",
        "C:\\evil",
        "C:",
    ],
)
def test_path_traversal_in_remote_osf_name_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malicious_name: str
):
    """Malicious remote OSF entry names raise ValueError and write nothing outside BIDS root."""
    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))

    root_url = f"{API_BASE}/nodes/evil1/files/osfstorage/?page[size]=100"
    payload = {
        "data": [
            {
                "id": "bad1",
                "type": "files",
                "attributes": {"kind": "file", "name": malicious_name},
                "links": {"download": f"{FILES_BASE}/evil1/providers/osfstorage/bad"},
            }
        ],
        "links": {"next": None},
    }

    def fake_get(session_self, url, *args, **kwargs):
        if url == root_url:
            return _FakeResponse(status_code=200, json_payload=payload, url=url)
        return _FakeResponse(status_code=200, content=b"pwned", url=url)

    monkeypatch.setattr(requests.Session, "get", fake_get)

    ds = OsfDataset(
        project_id="evil1",
        subjects=[1],
        events={"left_hand": 1},
        interval=[0, 1],
        paradigm="imagery",
    )
    with pytest.raises(ValueError, match="Unsafe remote OSF entry name"):
        ds.data_path(1)
    assert not (cache_dir / "evil.txt").exists()


def test_missing_subject_and_invalid_subject_errors(
    bids_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Missing subject folder on OSF or subject outside subject_list raises ValueError."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    _FakeOsfServer(bids_source, project_id="miss1").install(monkeypatch)

    ds = OsfDataset(
        project_id="miss1",
        subjects=[1, 99],
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    with pytest.raises(ValueError, match="Subject 99 not found"):
        ds.data_path(99)
    with pytest.raises(ValueError, match="Invalid subject"):
        ds.data_path(42)


@pytest.mark.parametrize("status_code", [404, 500])
def test_http_error_on_listing_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status_code: int
):
    """HTTP 404/500 while listing OSF raises RuntimeError."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))

    def fake_get(session_self, url, *args, **kwargs):
        return _FakeResponse(status_code=status_code, url=url)

    monkeypatch.setattr(requests.Session, "get", fake_get)

    ds = OsfDataset(
        project_id="err404",
        subjects=[1],
        events={"left_hand": 1},
        interval=[0, 1],
        paradigm="imagery",
    )
    with pytest.raises(RuntimeError, match="Failed to list OSF folder"):
        ds.data_path(1)


@pytest.mark.parametrize(
    "failure", [404, 500, requests.ConnectionError("connection dropped mid-stream")]
)
def test_download_failure_cleans_up_part_files_and_preserves_existing(
    bids_source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: int | Exception,
):
    """HTTP 404/500 or mid-stream error leaves no .part files and never corrupts existing files."""
    cache_dir = tmp_path / "mne_data"
    monkeypatch.setenv("MNE_DATA", str(cache_dir))
    server = _FakeOsfServer(bids_source, project_id="fail1").install(monkeypatch)

    ds = OsfDataset(
        project_id="fail1",
        subjects=[1],
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )

    # First succeed so we can verify an existing file survives a failed force_update.
    ds.data_path(1)
    local_root = cache_dir / "MNE-osfdataset-fail1-data"
    target_url = next(url for url in server.files if url.endswith(".eeg"))
    target_rel = target_url.split("/providers/osfstorage/", 1)[1]
    target_local = local_root / target_rel
    original_bytes = target_local.read_bytes()

    # Inject failure on the .eeg file during force_update=True.
    server.fail_urls[target_url] = failure
    with pytest.raises(RuntimeError, match="Failed to download OSF file"):
        ds.data_path(1, force_update=True)

    assert list(local_root.rglob("*.part")) == []
    assert target_local.read_bytes() == original_bytes

    # Also test a fresh failure when the local file does not yet exist.
    target_local.unlink()
    with pytest.raises(RuntimeError, match="Failed to download OSF file"):
        ds.data_path(1, force_update=False)

    assert list(local_root.rglob("*.part")) == []
    assert not target_local.exists()


def test_exports_and_excluded_from_benchmark_dataset_list():
    """OsfDataset is lazily exported from moabb.datasets but excluded from dataset_list."""
    assert OsfDataset is OsfDatasetDirect
    assert "OsfDataset" in dir(moabb_datasets)
    assert OsfDataset not in dataset_list
    assert "OsfDataset" not in dataset_dict


@pytest.mark.parametrize(
    ("kind", "bad_url"),
    [
        ("next", "http://api.osf.io/v2/nodes/ssrf1/files/osfstorage/?page=2"),
        ("next", "https://evil.example/v2/nodes/ssrf1/files/osfstorage/?page=2"),
        ("next", "https://api.osf.io.evil.example/v2/page=2"),
        ("next", "https://osf.io/not-api/"),
        ("next", "file:///etc/passwd"),
        ("next", r"https://evil.com\@api.osf.io/v2/nodes/ssrf1/files/osfstorage/"),
        ("next", "https://user:pass@api.osf.io/v2/nodes/ssrf1/files/osfstorage/"),
        ("next", "https://api.osf.io:8443/v2/nodes/ssrf1/files/osfstorage/"),
        ("next", "https://api.osf.io/v2/nodes/ssrf1/\r\nX-Injected: 1"),
        ("folder", "http://api.osf.io/v2/files/sub1/"),
        ("folder", "https://evil.example/v2/files/sub1/"),
        ("folder", "https://files.osf.io/v1/not-api/"),
        ("folder", r"https://evil.com\@api.osf.io/v2/files/sub1/"),
        ("folder", "https://api.osf.io:8443/v2/files/sub1/"),
        ("download", "http://files.osf.io/v1/resources/ssrf1/file"),
        ("download", "https://evil.example/file"),
        ("download", "https://osf.io.evil.example/file"),
        ("download", "file:///etc/passwd"),
        ("download", r"https://169.254.169.254\@files.osf.io/latest/meta-data/"),
        ("download", "https://user:pass@files.osf.io/v1/resources/ssrf1/file"),
        ("download", "https://.osf.io/v1/resources/ssrf1/file"),
        ("download", "https://..osf.io/v1/resources/ssrf1/file"),
        ("download", "https://files.osf.io:8443/v1/resources/ssrf1/file"),
        ("download", "https://files.osf.io/v1/resources/ssrf1/file\t"),
    ],
)
def test_untrusted_remote_osf_urls_rejected_before_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, bad_url: str
):
    """Untrusted remote schemes/hosts in OSF API payloads are rejected before session.get."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    root_url = f"{API_BASE}/nodes/ssrf1/files/osfstorage/?page[size]=100"

    if kind == "next":
        payload = {"data": [], "links": {"next": bad_url}}
    elif kind == "folder":
        payload = {
            "data": [
                {
                    "id": "sub1",
                    "type": "files",
                    "attributes": {"kind": "folder", "name": "sub-01"},
                    "relationships": {"files": {"links": {"related": {"href": bad_url}}}},
                }
            ],
            "links": {"next": None},
        }
    else:
        payload = {
            "data": [
                {
                    "id": "f1",
                    "type": "files",
                    "attributes": {"kind": "file", "name": "dataset_description.json"},
                    "links": {"download": bad_url},
                },
                {
                    "id": "sub1",
                    "type": "files",
                    "attributes": {"kind": "folder", "name": "sub-01"},
                    "relationships": {
                        "files": {
                            "links": {
                                "related": {
                                    "href": f"{API_BASE}/nodes/ssrf1/files/osfstorage/sub1/"
                                }
                            }
                        }
                    },
                },
            ],
            "links": {"next": None},
        }

    requested: list[str] = []

    def fake_get(session_self, url, *args, **kwargs):
        requested.append(url)
        if url == root_url:
            return _FakeResponse(status_code=200, json_payload=payload, url=url)
        raise AssertionError(f"Malicious URL must never be requested: {url}")

    monkeypatch.setattr(requests.Session, "get", fake_get)

    ds = OsfDataset(
        project_id="ssrf1",
        subjects=[1],
        events={"left_hand": 1},
        interval=[0, 1],
        paradigm="imagery",
    )
    with pytest.raises(ValueError, match="Unsafe|Invalid remote OSF URL"):
        ds.data_path(1)
    assert requested == [root_url]


@pytest.mark.parametrize(
    "payload",
    [
        {"data": ["not-a-dict"], "links": {"next": None}},
        {"data": [{"attributes": "not-a-dict"}], "links": {"next": None}},
        {
            "data": [
                {
                    "attributes": {"kind": "file", "name": "readme.txt"},
                    "links": "not-a-dict",
                }
            ],
            "links": {"next": None},
        },
        {
            "data": [
                {
                    "attributes": {"kind": "folder", "name": "sub-01"},
                    "relationships": {"files": {"links": {"related": "bad"}}},
                }
            ],
            "links": {"next": None},
        },
        {
            "data": [
                {
                    "attributes": {"kind": "folder", "name": "sub-01"},
                    "relationships": {"files": {"links": None}},
                }
            ],
            "links": {"next": None},
        },
        {"data": [], "links": {"next": 12345}},
    ],
)
def test_malformed_osf_json_payloads_raise_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
):
    """Malformed OSF API JSON shapes raise RuntimeError instead of AttributeError/TypeError."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    root_url = f"{API_BASE}/nodes/badj1/files/osfstorage/?page[size]=100"

    def fake_get(session_self, url, *args, **kwargs):
        assert url == root_url
        return _FakeResponse(status_code=200, json_payload=payload, url=url)

    monkeypatch.setattr(requests.Session, "get", fake_get)

    ds = OsfDataset(
        project_id="badj1",
        subjects=[1],
        events={"left_hand": 1},
        interval=[0, 1],
        paradigm="imagery",
    )
    with pytest.raises(RuntimeError):
        ds.data_path(1)


def test_auto_discover_mixed_alphanumeric_subjects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Mixed numeric and alphanumeric sub-* folders sort numerically then lexicographically."""
    remote_root = tmp_path / "remote_mixed"
    _build_mini_bids_dataset(
        remote_root, subject_labels=("xp101", "patientA", "10", "01"), fmt="BrainVision"
    )
    monkeypatch.setenv("MNE_DATA", str(tmp_path / "cache"))
    _FakeOsfServer(remote_root, project_id="mix01").install(monkeypatch)

    ds = OsfDataset(
        project_id="mix01",
        subjects=None,
        sessions_per_subject=1,
        events={"left_hand": 1, "right_hand": 2},
        interval=[0, 2],
        paradigm="imagery",
    )
    assert ds.subject_list == ["01", "10", "patientA", "xp101"]

    data = ds.get_data(subjects=["patientA"])
    assert isinstance(data["patientA"]["01"]["01"], mne.io.BaseRaw)
