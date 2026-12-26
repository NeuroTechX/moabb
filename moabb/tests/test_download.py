"""Tests to ensure that datasets download correctly using pytest."""

import contextlib
import hashlib
import inspect
import json
import os
import socket
import sys
import zipfile
from pathlib import Path, PurePath
from types import SimpleNamespace

import httpx
import mne
import numpy as np
import pytest
from mne import get_config, set_config
from mne_bids import BIDSPath
from pooch.downloaders import HTTPDownloader
from requests.exceptions import HTTPError

import moabb.datasets.brandl2020 as brandl
import moabb.datasets.download as dl
import moabb.datasets.dreyer2023 as dreyer2023_module
import moabb.datasets.romani_bf2025_erp as romani
from moabb.datasets import alex_mi, physionet_mi
from moabb.datasets import base as base_module
from moabb.datasets.bbci_eeg_fnirs import BaseShin2017
from moabb.datasets.dreyer2023 import Dreyer2023, Dreyer2023A, Dreyer2023B
from moabb.datasets.erpcore2021 import ErpCore2021_N170, ErpCore2021_P3
from moabb.datasets.fake import FakeDataset
from moabb.datasets.utils import dataset_list
from moabb.utils import set_download_dir


# Datasets that legitimately do not resolve their storage location through the
# shared ``get_dataset_path``/``MNE_DATA`` mechanism, so the config-change
# recovery guarantee does not apply to them:
#   * the fake datasets generate synthetic data and never download anything.
_PATH_RECOVERY_EXEMPT = {"FakeDataset", "FakeVirtualRealityDataset"}


def _get_events(raw):
    """Helper function to extract events from a raw object."""
    stim_channels = mne.utils._get_stim_channel(None, raw.info, raise_error=False)
    if len(stim_channels) > 0:
        events = mne.find_events(raw, shortest_event=0, verbose=False)
    else:
        events, _ = mne.events_from_annotations(raw, verbose=False)
    return events


@pytest.mark.download
@pytest.mark.parametrize(
    "dataset_class",
    [pytest.param(dataset, id=dataset.__name__) for dataset in dataset_list],
)
def test_nemar_download_equivalence(dl_data, tmp_path, dataset_class):
    if not dl_data:
        pytest.skip(
            "Skipping NEMAR download test by default. "
            "Run the test with option --dl-data to execute it."
        )

    kwargs = {}
    if "accept" in inspect.signature(dataset_class).parameters:
        kwargs["accept"] = True
    dataset = dataset_class(**kwargs)
    assert dataset.nemar_id is not None, (
        f"{dataset_class.__name__} has no NEMAR dataset ID"
    )
    subject = dataset.subject_list[0]
    # `download()` now fetches NEMAR's `sourcedata/` (the original pre-BIDS
    # distribution), so drive the BIDS copy explicitly to keep covering the
    # BIDS loader below.
    dataset._download_nemar(subject=subject, path=tmp_path)

    bids_root = tmp_path / f"MNE-{dataset.code.lower()}-data" / dataset.nemar_id
    description = bids_root / "dataset_description.json"
    assert description.is_file()
    assert dataset.nemar_id in description.read_text(encoding="utf-8")

    sessions = dataset._get_single_subject_data_from_nemar(subject, path=tmp_path)
    assert sessions
    for runs in sessions.values():
        assert runs
        for raw in runs.values():
            assert isinstance(raw, mne.io.BaseRaw)
            assert len(_get_events(raw)) > 0


@pytest.mark.parametrize("dataset", dataset_list)
def test_dataset_download(dl_data, dataset):
    """
    Test that a dataset downloads and returns data with the correct structure.

    For datasets of type BaseShin2017, we need to pass an "accept" flag.
    We then test that:

    - The returned data is a dict.
    - The keys of the dict match the subject list.
    - For each subject, sessions are provided as a dict and their number is at least as expected.
    - Each session contains runs that are dicts and each run is a valid MNE Raw object
      that contains at least one event.
    """
    if not dl_data:
        pytest.skip(
            "Skipping download tests by default. "
            "Run the test with option --dl-data to execute these tests."
        )

    # Some datasets (e.g., BaseShin2017) require explicit acceptance of terms.
    if isinstance(dataset(), BaseShin2017):
        obj = dataset(accept=True)
    else:
        obj = dataset()

    # Use only a subset of subjects for faster testing.
    subj = (0, 1)
    obj.subject_list = obj.subject_list[subj[0] : subj[1]]
    data = obj.get_data(obj.subject_list)

    # Check that the returned data is a dict.
    assert isinstance(data, dict), "Data returned by get_data is not a dict."

    # Check that the dictionary keys match the subject_list.
    assert list(data.keys()) == obj.subject_list, (
        "Data keys do not match the subject_list."
    )

    # For each subject, check the structure of sessions and runs.
    for subject, sessions in data.items():
        assert isinstance(sessions, dict), (
            f"Sessions for subject {subject} is not a dict."
        )
        assert len(sessions) >= obj.n_sessions, (
            f"Number of sessions for subject {subject} is less than expected."
        )

        for session, runs in sessions.items():
            assert isinstance(runs, dict), f"Runs for session {session} is not a dict."

            for run, raw in runs.items():
                assert isinstance(raw, mne.io.BaseRaw), (
                    f"Data for run {run} in session {session} is not an instance of mne.io.BaseRaw."
                )
                events = _get_events(raw)
                assert len(events) != 0, (
                    f"No events found in run {run} of session {session}."
                )


class _ProbeStop(Exception):
    """Sentinel raised to abort a download once the storage path is resolved."""

    def __init__(self, sign, resolved):
        super().__init__(sign)
        self.sign = sign
        self.resolved = resolved


@pytest.fixture
def _isolated_mne_config(tmp_path, monkeypatch):
    """Redirect MNE configuration writes to a temporary home directory."""
    fake_home = tmp_path / "mne-home"
    fake_home.mkdir()
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(fake_home))
    for key in tuple(os.environ):
        if key == "MNE_DATA" or key.startswith("MNE_DATASETS_"):
            monkeypatch.delenv(key)


# Dataset modules that did ``from .download import get_dataset_path`` hold their
# own reference to the original function, so the probe has to replace those
# bindings too. Which modules those are is static, so resolve it once at import
# instead of re-scanning all of ``dataset_list`` inside every parametrization.
_REBOUND_MODULES = tuple(
    module
    for module in {sys.modules[cls.__module__] for cls in dataset_list}
    if getattr(module, "get_dataset_path", None) is dl.get_dataset_path
)


def _install_path_probe(monkeypatch):
    """Replace ``get_dataset_path`` so it records the sign and aborts.

    The real ``get_dataset_path`` is still invoked, but a :class:`_ProbeStop`
    is raised immediately afterwards to avoid any network access.
    """
    real = dl.get_dataset_path

    def probe(sign, path):
        resolved = real(sign, path)
        raise _ProbeStop(sign, str(resolved))

    monkeypatch.setattr(dl, "get_dataset_path", probe)
    for module in _REBOUND_MODULES:
        monkeypatch.setattr(module, "get_dataset_path", probe)


def _resolve_dataset_path(dataset_class, download_dir):
    """Resolve a dataset's storage location for the given download directory."""
    set_download_dir(str(download_dir))
    kwargs = {}
    if "accept" in inspect.signature(dataset_class).parameters:
        kwargs["accept"] = True
    dataset = dataset_class(**kwargs)
    subject = dataset.subject_list[0]

    # Fill any required positional parameters that come before ``path`` in the
    # ``data_path`` signature (e.g. ``session`` or ``paradigm_type``) so that we
    # reach the path-resolution call for datasets with custom signatures.
    extra_args = []
    for name in inspect.signature(dataset.data_path).parameters:
        if name in ("self", "subject"):
            continue
        if name == "path":
            break
        # ``session``-like parameters need an integer (they are often used in
        # f-strings before the path is resolved); anything else only appears
        # after the probe fires, so an empty string is a safe placeholder.
        extra_args.append(1 if "session" in name else "")

    try:
        dataset.data_path(subject, *extra_args)
    except _ProbeStop as stop:
        return stop.resolved
    return None


@pytest.mark.parametrize(
    "dataset_class",
    [pytest.param(dataset, id=dataset.__name__) for dataset in dataset_list],
)
def test_download_dir_change_is_respected(
    dataset_class, tmp_path, monkeypatch, _isolated_mne_config
):
    """A change of download directory must be honoured by every dataset.

    Legacy MOABB releases persisted a ``MNE_DATASETS_<SIGN>_PATH`` config entry
    the first time a dataset was accessed. If that stale entry is not handled
    when the download directory changes, the dataset keeps pointing at the old
    location (see issue #1115). This integration test iterates over all
    datasets, mocks the download mechanism, and asserts that switching the
    download directory moves the resolved storage location.
    """
    if dataset_class.__name__ in _PATH_RECOVERY_EXEMPT:
        pytest.skip(
            f"{dataset_class.__name__} does not use the shared MNE_DATA path mechanism."
        )

    _install_path_probe(monkeypatch)

    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()

    resolved_old = _resolve_dataset_path(dataset_class, old_dir)
    if resolved_old is None:
        pytest.skip(
            f"{dataset_class.__name__} does not resolve its path through "
            "get_dataset_path with a subject-only call."
        )
    resolved_new = _resolve_dataset_path(dataset_class, new_dir)

    assert resolved_old.startswith(str(old_dir)), (
        f"{dataset_class.__name__} did not resolve under the configured directory."
    )
    assert resolved_new is not None
    assert resolved_new.startswith(str(new_dir)), (
        f"{dataset_class.__name__} did not follow the new download directory; "
        f"resolved {resolved_new!r} instead of a path under {new_dir}."
    )
    assert not resolved_new.startswith(str(old_dir)), (
        f"{dataset_class.__name__} reverted to the old download directory."
    )


def test_get_dataset_path_does_not_persist_shared_path(tmp_path, _isolated_mne_config):
    """Dataset paths should inherit ``MNE_DATA`` without copying its value."""
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    key = "MNE_DATASETS_WEIBO_PATH"

    set_download_dir(str(old_dir))
    assert dl.get_dataset_path("WEIBO", None) == old_dir
    assert get_config(key, use_env=False) is None
    assert key not in os.environ

    set_download_dir(str(new_dir))
    assert dl.get_dataset_path("WEIBO", None) == new_dir
    assert get_config(key, use_env=False) is None
    assert key not in os.environ


def test_set_download_dir_removes_only_legacy_mirrors(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """Changing ``MNE_DATA`` should remove stale mirrors, not explicit paths."""
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    custom_dir = tmp_path / "custom"
    env_dir = tmp_path / "environment-override"
    old_dir.mkdir()

    set_download_dir(str(old_dir))
    legacy_key = "MNE_DATASETS_WEIBO_PATH"
    set_config(legacy_key, str(old_dir) + os.sep)

    custom_key = "MNE_DATASETS_CUSTOM_PATH"
    set_config(custom_key, str(custom_dir))

    env_key = "MNE_DATASETS_BBCIFNIRS_PATH"
    set_config(env_key, str(old_dir), set_env=False)
    monkeypatch.setenv(env_key, str(env_dir))

    set_download_dir(str(new_dir))

    assert get_config("MNE_DATA") == str(new_dir)
    assert get_config(legacy_key, use_env=False) is None
    assert legacy_key not in os.environ
    assert dl.get_dataset_path("WEIBO", None) == new_dir

    assert get_config(custom_key, use_env=False) == str(custom_dir)
    assert get_config(custom_key) == str(custom_dir)

    assert get_config(env_key, use_env=False) is None
    assert get_config(env_key) == str(env_dir)
    assert os.environ[env_key] == str(env_dir)

    independent_dir = tmp_path / "independent"
    set_config(legacy_key, str(independent_dir), set_env=False)
    assert get_config(legacy_key) == str(independent_dir)


def test_romani_follows_download_dir_changes(tmp_path, monkeypatch, _isolated_mne_config):
    """Romani should use the shared path and forward ``force_update``."""
    calls = []

    def fake_fetch_dataset(
        *, dataset_params, path, processor, force_update, update_path=True
    ):
        calls.append(
            {
                "dataset_params": dataset_params,
                "path": path,
                "processor": processor,
                "force_update": force_update,
                "update_path": update_path,
            }
        )
        root = Path(path) if path is not None else tmp_path / "legacy-default"
        destination = root / romani.BF_folder_name
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    monkeypatch.setattr(romani, "fetch_dataset", fake_fetch_dataset)
    dataset = romani.RomaniBF2025ERP()
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"

    set_download_dir(str(old_dir))
    resolved_old = dataset.data_path(0)
    set_download_dir(str(new_dir))
    resolved_new = dataset.data_path(0, force_update=True)

    assert resolved_old == str(old_dir / romani.BF_folder_name)
    assert resolved_new == str(new_dir / romani.BF_folder_name)
    assert [Path(call["path"]) for call in calls] == [old_dir, new_dir]
    assert [call["force_update"] for call in calls] == [False, True]
    assert all(call["update_path"] is False for call in calls)
    assert all("config_key" not in call["dataset_params"] for call in calls)


def test_romani_extracts_into_dataset_directory(tmp_path, monkeypatch):
    """The archive's BIDS directory belongs inside the dataset cache."""
    archive_path = tmp_path / romani.BF_archive_name
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("BIDS/dataset_description.json", "{}")
        archive.writestr("BIDS/sub-P01/", "")
    monkeypatch.setitem(
        romani.BRAINFORM_dataset_params, "hash", dl.file_hash(archive_path)
    )

    root = Path(romani.RomaniBF2025ERP().data_path(0, path=tmp_path))

    assert root == tmp_path / romani.BF_folder_name / "BIDS"
    assert (root / "sub-P01").is_dir()


# --------------------------------------------------------------------------
# sourcedata/: NEMAR as a provider for the ORIGINAL, pre-BIDS distribution
# --------------------------------------------------------------------------


class _FakeNemar:
    """Stand-in for the ``nemar`` module that records calls and writes files.

    A recording function would be enough for the argument-forwarding checks,
    but the "published no sourcedata/" guard inspects the target directory, so
    the fake has to actually put files on disk. It honours ``include`` so a
    per-subject call that matches nothing behaves like the real client.
    """

    def __init__(self, files=("sourcedata/subject_01.mat",), subjects=None):
        self.files = files
        # {relative path -> subject}; None means the deposit predates the
        # subject field, which is the state every already-enriched deposit is
        # in today.
        self.subjects = subjects
        self.calls = []

    def download(self, **kwargs):
        self.calls.append(kwargs)
        target = Path(kwargs["target_dir"])
        include = kwargs.get("include")
        patterns = [include] if isinstance(include, str) else include
        for relative in self._served():
            if patterns is not None and not any(
                PurePath(relative).match(p) for p in patterns
            ):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if relative == dl.SOURCEDATA_PROVENANCE:
                destination.write_text(json.dumps(self._provenance()))
            else:
                destination.write_bytes(b"x")

    def _served(self):
        return (dl.SOURCEDATA_PROVENANCE, *self.files)

    def _provenance(self):
        entries = []
        for relative in self.files:
            name = relative[len("sourcedata/") :]
            entry = {"file": name, "bytes": 1, "sha256": "0" * 64}
            if self.subjects is not None:
                entry["subject"] = self.subjects[relative]
            entries.append(entry)
        return {"dataset": "nm000341", "files": entries}


@pytest.fixture
def fake_nemar(monkeypatch):
    """Install a :class:`_FakeNemar` in place of the real client."""

    def _install(files=("sourcedata/subject_01.mat",), subjects=None):
        fake = _FakeNemar(files, subjects)
        monkeypatch.setattr(dl, "nemar", fake)
        return fake

    return _install


@pytest.fixture
def nemar_calls(monkeypatch, tmp_path):
    """Record what ``base`` asks of NEMAR, for both entry points.

    Both are patched so a test can assert the BIDS copy was *not* fetched,
    which is the whole point of preferring ``sourcedata/``.
    """
    calls = SimpleNamespace(sourcedata=[], bids=[], path=tmp_path)
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    monkeypatch.setattr(
        base_module,
        "nemar_sourcedata_dl",
        lambda *a, **k: calls.sourcedata.append(k) or str(tmp_path),
    )
    monkeypatch.setattr(
        base_module, "nemar_dl", lambda *a, **k: calls.bids.append(k) or str(tmp_path)
    )
    return calls


@pytest.mark.parametrize(
    ("kwargs", "expected", "absent"),
    [
        pytest.param(
            {},
            {"dataset": "nm000341", "scope": "sourcedata"},
            ("include",),
            id="sourcedata-scope-without-include",
        ),
        pytest.param(
            {"include": "sourcedata/subject_01.*"},
            {"include": "sourcedata/subject_01.*"},
            (),
            id="include-forwarded",
        ),
        pytest.param(
            {"force_update": True},
            {"trust_existing": False},
            (),
            id="force-update-distrusts-existing",
        ),
    ],
)
def test_nemar_sourcedata_dl_forwards_arguments(
    tmp_path, fake_nemar, kwargs, expected, absent
):
    """The scope must be ``sourcedata`` -- ``raw`` would fetch the BIDS copy.

    ``include`` is omitted rather than passed as ``None``, which would filter
    everything out instead of selecting everything.
    """
    fake = fake_nemar()

    dl.nemar_sourcedata_dl("nm000341", "Cattan2019-PHMD", path=tmp_path, **kwargs)

    call = fake.calls[0]
    assert expected.items() <= call.items()
    assert not set(absent) & set(call)


def test_nemar_sourcedata_dl_returns_the_sourcedata_directory(tmp_path, fake_nemar):
    fake_nemar()

    root = dl.nemar_sourcedata_dl("nm000341", "Cattan2019-PHMD", path=tmp_path)

    assert Path(root).name == "sourcedata"
    assert Path(root).is_dir()


@pytest.mark.parametrize(
    ("files", "include", "match"),
    [
        pytest.param((), None, "no sourcedata/", id="deposit-has-none"),
        pytest.param(
            ("sourcedata/subject_01.mat",),
            "sourcedata/subject_99.*",
            "no sourcedata/",
            id="subject-not-in-deposit",
        ),
    ],
)
def test_nemar_sourcedata_dl_raises_when_nothing_was_fetched(
    tmp_path, fake_nemar, files, include, match
):
    """An empty result must fail here, not surface later as an empty cache.

    The second case matters because ``download()`` calls this once per subject
    into a shared directory, so "the directory is non-empty" is true from the
    second subject on even when this subject matched nothing.
    """
    fake_nemar(files)

    with pytest.raises(dl.NemarDownloadError, match=match):
        dl.nemar_sourcedata_dl("nm000115", "Zhou2016", path=tmp_path, include=include)


def test_sourcedata_path_requires_a_nemar_id():
    """A dataset NEMAR does not mirror cannot serve its original files."""
    dataset = FakeDataset()
    dataset.nemar_id = None

    with pytest.raises(ValueError, match="declares no nemar_id"):
        dataset.sourcedata_path()


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        pytest.param(1, ["sourcedata/sub-A/eeg/a.eeg"], id="letters"),
        pytest.param(2, ["sourcedata/session1/s2/x.mat"], id="nested-session-dir"),
        pytest.param(
            3,
            ["sourcedata/S3_Session_1.mat", "sourcedata/S3_Session_2.mat"],
            id="two-files-one-subject",
        ),
    ],
)
def test_sourcedata_selects_a_subject_from_the_provenance(
    tmp_path, fake_nemar, subject, expected
):
    """Selection is data-driven, so any upstream layout works.

    These three shapes are all real: ``sub-A`` (nm000193 labels subjects with
    letters), ``session1/s2/`` (nm000273 splits the subject across two path
    components), and two files per subject (nm000339). No glob template spans
    them, and at least one deposit encodes no subject in the path at all --
    which is why the deposit is asked instead of guessed at.
    """
    files = {
        "sourcedata/sub-A/eeg/a.eeg": "1",
        "sourcedata/session1/s2/x.mat": "2",
        "sourcedata/S3_Session_1.mat": "3",
        "sourcedata/S3_Session_2.mat": "3",
    }
    fake = fake_nemar(tuple(files), subjects=files)

    dl.nemar_sourcedata_dl("nm000341", "Cattan2019-PHMD", path=tmp_path, subject=subject)

    # First call fetches the manifest, second fetches that subject's files.
    assert fake.calls[0]["include"] == dl.SOURCEDATA_PROVENANCE
    assert sorted(fake.calls[-1]["include"]) == sorted(expected)


def test_sourcedata_reports_an_unknown_subject_with_the_known_ones(tmp_path, fake_nemar):
    """A subject the deposit does not carry must say so, and say what it has."""
    files = {"sourcedata/sub-A/eeg/a.eeg": "1"}
    fake_nemar(tuple(files), subjects=files)

    with pytest.raises(dl.NemarDownloadError, match="lists no sourcedata for subject"):
        dl.nemar_sourcedata_dl("nm000341", "Cattan2019-PHMD", path=tmp_path, subject=99)


def test_sourcedata_falls_back_to_the_whole_tree_without_subject_records(
    tmp_path, fake_nemar
):
    """Deposits enriched before the subject field still work, with a warning.

    Every deposit is in this state today, so this is the live path until the
    manifests are regenerated -- it must degrade to the whole tree rather than
    fail or silently fetch nothing.
    """
    fake = fake_nemar(("sourcedata/subject_01.mat",), subjects=None)

    with pytest.warns(RuntimeWarning, match="before its sourcedata manifest"):
        dl.nemar_sourcedata_dl("nm000341", "Cattan2019-PHMD", path=tmp_path, subject=1)

    assert "include" not in fake.calls[-1]


@pytest.mark.parametrize(
    ("n_subjects", "subject_list", "expected"),
    [
        pytest.param(2, None, [1, 2], id="all-subjects"),
        pytest.param(3, [1, 2], [1, 2], id="explicit-subject-list"),
    ],
)
def test_download_selects_sourcedata_not_the_bids_copy(
    nemar_calls, n_subjects, subject_list, expected
):
    """``download()`` pulls the ORIGINAL distribution, never the BIDS copy.

    The BIDS copy is a re-encoding whose events and session/run labels differ
    from what each dataset's own loader produces, so substituting it would
    change results rather than only change where the bytes come from.
    """
    dataset = FakeDataset(n_subjects=n_subjects)
    dataset.nemar_id = "nm000341"

    dataset.download(subject_list=subject_list, path=nemar_calls.path)

    assert [call.get("subject") for call in nemar_calls.sourcedata] == expected
    assert nemar_calls.bids == []


def test_download_provider_upstream_skips_nemar(nemar_calls, monkeypatch):
    """``upstream`` must not touch NEMAR even when a nemar_id exists."""
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "upstream")
    dataset = FakeDataset(n_subjects=1)
    dataset.nemar_id = "nm000341"

    dataset.download(path=nemar_calls.path)

    assert nemar_calls.sourcedata == []
    assert nemar_calls.bids == []


def test_download_provider_nemar_does_not_fall_back(monkeypatch, tmp_path):
    """Pinned to NEMAR, a failure surfaces instead of silently going upstream."""
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")

    def _boom(*args, **kwargs):
        raise dl.NemarDownloadError("nemar is down")

    monkeypatch.setattr(base_module, "nemar_sourcedata_dl", _boom)
    dataset = FakeDataset(n_subjects=1)
    dataset.nemar_id = "nm000341"

    with pytest.raises(dl.NemarDownloadError, match="nemar is down"):
        dataset.download(path=tmp_path)


def test_download_provider_nemar_rejects_unmirrored_dataset(monkeypatch, tmp_path):
    """Pinning to NEMAR must explain why an unmirrored dataset cannot work."""
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")
    dataset = FakeDataset(n_subjects=1)
    dataset.nemar_id = None

    with pytest.raises(dl.NemarDownloadError, match="pinned to 'nemar'"):
        dataset.download(path=tmp_path)


def test_download_falls_back_to_upstream_when_sourcedata_missing(monkeypatch, tmp_path):
    """A deposit without sourcedata/ must not block the download."""
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    def _no_sourcedata(*args, **kwargs):
        raise dl.NemarDownloadError("published no sourcedata/")

    monkeypatch.setattr(base_module, "nemar_sourcedata_dl", _no_sourcedata)
    dataset = FakeDataset(n_subjects=1)
    dataset.nemar_id = "nm000115"

    with pytest.warns(RuntimeWarning, match="falling back"):
        dataset.download(path=tmp_path)


def test_download_falls_back_per_subject(monkeypatch, tmp_path):
    """One failing subject falls back alone; the others stay on NEMAR."""
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    fallback_subjects = []

    def _sourcedata(*args, subject=None, **kwargs):
        if subject == 2:
            raise dl.NemarDownloadError("transfer failed")
        return str(tmp_path)

    monkeypatch.setattr(base_module, "nemar_sourcedata_dl", _sourcedata)
    dataset = FakeDataset(n_subjects=3)
    dataset.nemar_id = "nm000115"
    monkeypatch.setattr(
        dataset, "data_path", lambda subject, **k: fallback_subjects.append(subject)
    )

    with pytest.warns(RuntimeWarning, match="subject 2"):
        dataset.download(subject_list=[1, 2, 3], path=tmp_path)

    assert fallback_subjects == [2]


def test_nemar_use_bids_routes_to_raw_bids_with_fallback(monkeypatch, tmp_path):
    """nemar_use_bids fetches/reads raw BIDS and falls back cleanly on auto."""
    bids_calls = []
    sourcedata_calls = []
    monkeypatch.setattr(
        base_module,
        "nemar_sourcedata_dl",
        lambda *a, **k: sourcedata_calls.append(k) or str(tmp_path),
    )
    monkeypatch.setattr(
        base_module,
        "nemar_dl",
        lambda *a, **k: bids_calls.append((a, k)) or str(tmp_path),
    )

    dataset = FakeDataset(n_subjects=1, n_sessions=1, n_runs=1)
    dataset.nemar_id = "nm000120"
    dataset.nemar_use_bids = True
    fake_raw_data = dataset._get_single_subject_data(1)

    # 1. download() in auto mode fetches raw BIDS, never sourcedata/
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")
    dataset.download(path=tmp_path)
    assert sourcedata_calls == []
    assert len(bids_calls) == 1
    assert bids_calls[0][1].get("scope") == "raw"

    # 2. get_data() in auto mode delegates to _get_single_subject_data_from_nemar
    read_calls = []
    monkeypatch.setattr(
        dataset,
        "_get_single_subject_data_from_nemar",
        lambda subj, path=None: read_calls.append(subj) or fake_raw_data,
    )
    out = dataset.get_data(subjects=[1])
    assert read_calls == [1]
    assert "0" in out[1]

    # 3. provider="upstream" skips NEMAR entirely
    bids_calls.clear()
    read_calls.clear()
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "upstream")
    fallback_dl = []
    monkeypatch.setattr(dataset, "data_path", lambda *a, **k: fallback_dl.append(1))
    dataset.download(path=tmp_path)
    dataset.get_data(subjects=[1])
    assert bids_calls == []
    assert read_calls == []
    assert fallback_dl == [1]

    # 4. NemarDownloadError in auto mode warns and falls back to loader
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    def _fail(*a, **k):
        raise dl.NemarDownloadError("mirror offline")

    monkeypatch.setattr(dataset, "_get_single_subject_data_from_nemar", _fail)
    loader_calls = []
    monkeypatch.setattr(
        dataset,
        "_get_single_subject_data",
        lambda subj: loader_calls.append(subj) or fake_raw_data,
    )
    with pytest.warns(RuntimeWarning, match="falling back to the dataset's own loader"):
        dataset.get_data(subjects=[1])
    assert loader_calls == [1]


@pytest.mark.parametrize(
    ("manifest_subject", "expected_file"),
    [
        pytest.param("1", "subject_1.mat", id="raw-moabb-id"),
        pytest.param("001", "sub-001[a].mat", id="templated-label"),
    ],
)
def test_sourcedata_subject_aliases_match_the_manifest(
    tmp_path, manifest_subject, expected_file
):
    """A subject alias list matches manifests keyed by either convention.

    Also pins that manifest names reach the caller glob-escaped, so a
    filename containing ``[`` still selects and verifies.
    """
    target = tmp_path / "NEMAR" / "nm000001"
    provenance = target / dl.SOURCEDATA_PROVENANCE
    provenance.parent.mkdir(parents=True)
    provenance.write_text(
        json.dumps(
            {
                "dataset": "nm000001",
                "files": [
                    {"file": "subject_1.mat", "subject": "1"},
                    {"file": "sub-001[a].mat", "subject": "001"},
                    {"file": "subject_2.mat", "subject": "2"},
                ],
            }
        )
    )

    patterns = dl._sourcedata_files_for_subject(
        target, "nm000001", [1, "001"], force_update=False
    )

    import glob as glob_module

    assert patterns == [
        "sourcedata/" + glob_module.escape("subject_1.mat"),
        "sourcedata/" + glob_module.escape("sub-001[a].mat"),
    ]
    # Both conventions resolve; the parametrized entry is among the matches.
    assert "sourcedata/" + glob_module.escape(expected_file) in patterns


# Split-family regression data: each spec is one dataset published as a single
# combined store whose classes previously downloaded into per-class folders.
_FAMILY_MANIFESTS = {
    "erpcore_manifest.csv": (
        "component,participant_id,local_path,url\n"
        "N170,sub-001,erpcore/N170/sub-001/eeg/sub-001_task-N170_eeg.set,https://osf.example/n170-sub1\n"
        "N170,,erpcore/N170/dataset_description.json,https://osf.example/n170-desc\n"
        "P3,sub-001,erpcore/P3/sub-001/eeg/sub-001_task-P3_eeg.set,https://osf.example/p3-sub1\n"
        "P3,,erpcore/P3/dataset_description.json,https://osf.example/p3-desc\n"
    ),
    "dreyer2023_manifest.tsv": (
        "filename\turl\n"
        "sub-01.zip\thttps://osf.io/download/aaa01\n"
        "sub-61.zip\thttps://osf.io/download/aaa61\n"
        "montage.txt\thttps://osf.io/download/mont\n"
    ),
}

_FAMILIES = [
    pytest.param(
        {
            "classes": ((ErpCore2021_N170, 1), (ErpCore2021_P3, 1)),
            "root": "MNE-erpcore2021-data",
            "legacy": ("MNE-erpcoren1702021-data", "sub-001"),
            "expected": (
                "sub-001/eeg/sub-001_task-N170_eeg.set",
                "sub-001/eeg/sub-001_task-P3_eeg.set",
            ),
        },
        id="erpcore2021-task-entity",
    ),
    pytest.param(
        {
            "classes": ((Dreyer2023A, 1), (Dreyer2023B, 61)),
            "root": "MNE-dreyer2023-data",
            "legacy": ("MNE-Dreyer2023A-data", "sub-01"),
            # expected: dirs extracted from the per-subject zips
            "expected": ("sub-01", "sub-61"),
        },
        id="dreyer2023-subject-ranges",
    ),
]


@pytest.fixture
def _family_downloads(monkeypatch):
    """Serve fake manifests; materialize and record every other download."""
    recorded = []

    def _fake(file_path, url, warn_missing=True, verbose=True, force_update=False):
        target = Path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.name in _FAMILY_MANIFESTS:
            target.write_text(_FAMILY_MANIFESTS[target.name])
            return
        recorded.append(target)
        if target.suffix == ".zip":
            with zipfile.ZipFile(target, "w") as archive:
                archive.writestr(f"{target.stem}/dummy.edf", "x")
        else:
            target.touch()

    monkeypatch.setattr(dl, "download_if_missing", _fake)
    return recorded


@pytest.mark.parametrize("family", _FAMILIES)
def test_split_family_shares_one_root(tmp_path, _family_downloads, family):
    """Both classes resolve to one shared root holding both subjects' files."""
    (cls_a, subj_a), (cls_b, subj_b) = family["classes"]

    root_a = cls_a().download_by_subject(subject=subj_a, path=tmp_path)
    root_b = cls_b().download_by_subject(subject=subj_b, path=tmp_path)

    assert root_a == root_b == tmp_path / family["root"]
    assert all((root_a / relpath).exists() for relpath in family["expected"])


@pytest.mark.parametrize("family", _FAMILIES)
def test_split_family_reuses_legacy_download(tmp_path, _family_downloads, family):
    """A pre-existing per-class download is read as-is, not re-fetched."""
    (cls_a, subj_a), _ = family["classes"]
    legacy_name, subject_dir = family["legacy"]
    legacy_root = tmp_path / legacy_name
    (legacy_root / subject_dir).mkdir(parents=True)

    assert cls_a().download_by_subject(subject=subj_a, path=tmp_path) == legacy_root
    assert _family_downloads == []


# -- Dreyer2023 NEMAR sourcedata store ---------------------------------------
#
# nm000250's sourcedata/ mirrors each subject's 6 run EDFs under their
# upstream BIDS-style names (sub-01/eeg/sub-01_task-R1acquisition_eeg.edf,
# zero-padded), without a dataset_description.json or sidecars -- confirmed
# against the real deposit on Voyager (2026-10-06). ``data_path`` must prefer
# that store when the provider policy allows it, and ``get_subject_info``
# must prefer the store's ``performance.csv`` once it is added there.

_DREYER_STORE_TASKS = (
    "R1acquisition",
    "R2acquisition",
    "R3online",
    "R4online",
    "R5online",
    "R6online",
)


def _make_dreyer_store(tmp_path, subject, tasks=_DREYER_STORE_TASKS):
    """Create placeholder EDFs in the NEMAR sourcedata store layout."""
    store = tmp_path / "NEMAR" / "nm000250" / "sourcedata"
    eeg_dir = store / f"sub-{subject:02d}" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        (eeg_dir / f"sub-{subject:02d}_task-{task}_eeg.edf").touch()
    return store


def test_dreyer2023_data_path_reads_sourcedata_store(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """A store hit returns the subject's EDFs directly, never touching OSF."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER", raising=False)
    _make_dreyer_store(tmp_path, 1)

    def _boom(*a, **k):
        raise AssertionError("OSF path touched despite a store hit")

    monkeypatch.setattr(dl, "download_if_missing", _boom)

    files = Dreyer2023A().data_path(1, path=tmp_path)

    assert len(files) == 6
    assert all(isinstance(f, Path) and not isinstance(f, BIDSPath) for f in files)
    got_tasks = [f.name.split("task-", 1)[1].rsplit("_eeg.edf", 1)[0] for f in files]
    assert got_tasks == list(_DREYER_STORE_TASKS)


def test_dreyer2023_data_path_upstream_provider_skips_store(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """``upstream`` must reach OSF even when the store has this subject."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    _make_dreyer_store(tmp_path, 1)

    calls = []
    monkeypatch.setattr(
        Dreyer2023A,
        "download_by_subject",
        lambda self, subject, path=None, force_update=False: (
            calls.append(subject) or tmp_path
        ),
    )
    monkeypatch.setattr(
        dreyer2023_module, "get_entity_vals", lambda root, key: ["R1acquisition"]
    )

    files = Dreyer2023A().data_path(1, path=tmp_path)

    assert calls == [1]
    assert len(files) == 1
    assert isinstance(files[0], BIDSPath)


def test_dreyer2023_data_path_nemar_provider_missing_store_raises(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """Pinned to NEMAR, a subject absent from the store must not reach OSF."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")

    def _boom(self, subject, path=None, force_update=False):
        raise AssertionError("OSF path touched despite provider='nemar'")

    monkeypatch.setattr(Dreyer2023A, "download_by_subject", _boom)

    with pytest.raises(dl.NemarDownloadError, match="subject 1"):
        Dreyer2023A().data_path(1, path=tmp_path)


def _dreyer_tasks(files):
    """Return the BIDS task of each path returned by ``data_path``."""
    return [
        f.task
        if isinstance(f, BIDSPath)
        else f.name.split("task-", 1)[1].rsplit("_eeg.edf", 1)[0]
        for f in files
    ]


@pytest.mark.parametrize("dataset_class", [Dreyer2023, Dreyer2023A])
def test_dreyer2023_store_drops_subject13_run6(
    tmp_path, monkeypatch, _isolated_mne_config, dataset_class
):
    """Subject 13's R6online file holds subject 14's R3online EEG; skip it."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER", raising=False)
    _make_dreyer_store(tmp_path, 13)
    _make_dreyer_store(tmp_path, 14)

    def _boom(*a, **k):
        raise AssertionError("OSF path touched despite a store hit")

    monkeypatch.setattr(dl, "download_if_missing", _boom)

    dataset = dataset_class()

    assert _dreyer_tasks(dataset.data_path(13, path=tmp_path)) == list(
        _DREYER_STORE_TASKS[:5]
    )
    assert _dreyer_tasks(dataset.data_path(14, path=tmp_path)) == list(
        _DREYER_STORE_TASKS
    )


@pytest.mark.parametrize("dataset_class", [Dreyer2023, Dreyer2023A])
@pytest.mark.parametrize(
    "subject, expected",
    [
        (13, list(_DREYER_STORE_TASKS[:5])),
        (14, list(_DREYER_STORE_TASKS)),
        (59, list(_DREYER_STORE_TASKS[:4])),
    ],
)
def test_dreyer2023_osf_drops_subject13_run6(
    tmp_path, monkeypatch, _isolated_mne_config, dataset_class, subject, expected
):
    """The OSF path drops the same run and keeps subject 59's special case."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    monkeypatch.setattr(
        dataset_class,
        "download_by_subject",
        lambda self, subject, path=None, force_update=False: tmp_path,
    )
    monkeypatch.setattr(
        dreyer2023_module,
        "get_entity_vals",
        lambda root, key: ["CEbaseline", "OEbaseline", *_DREYER_STORE_TASKS, "rest"],
    )

    files = dataset_class().data_path(subject, path=tmp_path)

    assert all(isinstance(f, BIDSPath) for f in files)
    assert _dreyer_tasks(files) == expected


def test_dreyer2023_get_single_subject_data_reads_store(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """Store-sourced EDFs are read directly and keep the 769/770 semantics."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER", raising=False)
    _make_dreyer_store(tmp_path, 1, tasks=("R1acquisition",))

    ch_names = [
        "Fz", "FCz", "Cz", "CPz", "Pz", "C1", "C3", "C5", "C2", "C4", "C6",
        "EOG1", "EOG2", "EOG3", "EMGg", "EMGd", "F4", "FC2", "FC4", "FC6",
        "CP2", "CP4", "CP6", "P4", "F3", "FC1", "FC3", "FC5", "CP1", "CP3",
        "CP5", "P3",
    ]  # fmt: skip
    info = mne.create_info(ch_names, sfreq=512.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((len(ch_names), 300)), info, verbose=False)
    raw.set_annotations(
        mne.Annotations(onset=[0.1, 0.2], duration=[0, 0], description=["769", "770"])
    )

    monkeypatch.setattr(dreyer2023_module.mne.io, "read_raw_edf", lambda *a, **k: raw)

    sessions = Dreyer2023A()._get_single_subject_data(1)

    assert list(sessions) == ["0"]
    runs = sessions["0"]
    assert list(runs) == ["0R1acquisition"]
    got = runs["0R1acquisition"]
    assert sorted(got.annotations.description) == ["left_hand", "right_hand"]
    assert got.get_channel_types(picks=["EOG1"])[0] == "eog"
    assert got.get_channel_types(picks=["EMGg"])[0] == "emg"


def test_dreyer2023_get_subject_info_reads_store(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """``performance.csv`` is read from the store once it is added there."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER", raising=False)
    store = tmp_path / "NEMAR" / "nm000250" / "sourcedata"
    store.mkdir(parents=True)
    (store / "performance.csv").write_text("SUJ_ID;SUBDATASET\n1;A\n")

    def _boom(*a, **k):
        raise AssertionError("OSF path touched despite a store hit")

    monkeypatch.setattr(dl, "download_if_missing", _boom)

    metainfo = Dreyer2023A().get_subject_info(path=tmp_path)

    assert list(metainfo["SUJ_ID"]) == [1]


def test_dreyer2023_get_subject_info_falls_back_to_osf(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """A store without ``performance.csv`` falls back to the OSF copy."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "auto")

    def _no_performance(*a, **k):
        raise dl.NemarDownloadError("no sourcedata for performance.csv")

    monkeypatch.setattr(dreyer2023_module, "nemar_sourcedata_dl", _no_performance)

    def _fake_download_if_missing(file_path, url, **kwargs):
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_text("SUJ_ID;SUBDATASET\n1;A\n")

    monkeypatch.setattr(dl, "download_if_missing", _fake_download_if_missing)

    with pytest.warns(RuntimeWarning, match="falling back to the OSF copy"):
        metainfo = Dreyer2023A().get_subject_info(path=tmp_path)

    assert list(metainfo["SUJ_ID"]) == [1]


def test_dreyer2023_get_subject_info_nemar_provider_does_not_fall_back(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """Pinned to NEMAR, a missing ``performance.csv`` must not reach OSF."""
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")

    def _no_performance(*a, **k):
        raise dl.NemarDownloadError("no sourcedata for performance.csv")

    monkeypatch.setattr(dreyer2023_module, "nemar_sourcedata_dl", _no_performance)

    def _boom(*a, **k):
        raise AssertionError("OSF path touched despite provider='nemar'")

    monkeypatch.setattr(dl, "download_if_missing", _boom)

    with pytest.raises(dl.NemarDownloadError, match="no sourcedata for performance.csv"):
        Dreyer2023A().get_subject_info(path=tmp_path)


def _forbid_connect(self, address):
    raise AssertionError(f"network touched: {address}")


def _fake_retrieve(url, known_hash, fname, path, **kwargs):
    """Minimal pooch.retrieve: keep a hash-matching local file, else 'download'."""
    target = Path(path) / fname
    if known_hash and target.is_file() and dl.file_hash(str(target)) == known_hash:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("upstream")
    return str(target)


@pytest.mark.parametrize(
    ("cached", "stored", "force_update", "downloads"),
    [
        (None, None, False, 1),
        (b"release", None, False, 0),
        (b"damaged", None, False, 1),
        (b"release", b"release", True, 1),
        (None, b"release", False, 0),
        (None, b"damaged", False, 1),
    ],
)
def test_data_dl_uses_published_checksum(
    tmp_path, monkeypatch, cached, stored, force_update, downloads
):
    url = "https://example.com/file.edf"
    target = dl.data_dl_destination(url, "test", path=tmp_path)
    if cached is not None:
        target.parent.mkdir(parents=True)
        target.write_bytes(cached)
    store = tmp_path / "store"
    if stored is not None:
        store.mkdir()
        (store / target.name).write_bytes(stored)
    calls = []

    def download(self, url, filename, pooch):
        calls.append(url)
        if force_update:
            assert target.read_bytes() == cached
        Path(filename).write_bytes(b"release")

    monkeypatch.setattr(HTTPDownloader, "__call__", download)
    monkeypatch.setattr(dl, "file_hash", lambda *args: pytest.fail("hashed cache twice"))
    checksum = hashlib.sha256(b"release").hexdigest()
    with dl.active_sourcedata_store(store):
        result = dl.data_dl(
            url, "test", path=tmp_path, force_update=force_update, known_hash=checksum
        )
    assert calls == [url] * downloads
    assert Path(result) == target
    assert target.read_bytes() == b"release"
    if stored is not None:
        assert (store / target.name).read_bytes() == stored


@pytest.mark.parametrize(
    ("cached", "force_update"), [(b"damaged cache", False), (b"release", True)]
)
@pytest.mark.parametrize(
    "transfer_error", [None, ConnectionError], ids=["mismatch", "offline"]
)
def test_data_dl_keeps_cache_on_failed_replacement(
    tmp_path, monkeypatch, cached, force_update, transfer_error
):
    url = "https://example.com/file.edf"
    target = dl.data_dl_destination(url, "test", path=tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(cached)

    def fail(self, url, filename, pooch):
        assert target.read_bytes() == cached
        if transfer_error:
            raise transfer_error("offline")
        Path(filename).write_bytes(b"bad transfer")

    monkeypatch.setattr(HTTPDownloader, "__call__", fail)
    with pytest.raises(
        transfer_error or ValueError,
        match="offline" if transfer_error else "does not match",
    ):
        dl.data_dl(
            url,
            "test",
            path=tmp_path,
            force_update=force_update,
            known_hash=hashlib.sha256(b"release").hexdigest(),
        )
    assert target.read_bytes() == cached
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize(
    ("dataset_type", "module", "base_url", "first_hash"),
    [
        (
            alex_mi.AlexMI,
            alex_mi,
            "ALEX_URL",
            "8e2897c11600687e34e3719d41c369365f86f97f0c1399cc246730e4f816bd93",
        ),
        (
            physionet_mi.PhysionetMI,
            physionet_mi,
            "BASE_URL",
            "4743b736131a7e147c150e8b37711029b6cda5e356c4b3e8261a03cdcaaf8b0c",
        ),
    ],
)
def test_recording_checksums_apply_to_the_released_urls(
    tmp_path, monkeypatch, dataset_type, module, base_url, first_hash
):
    monkeypatch.setenv("MNE_DATA", str(tmp_path))
    hashes = []

    def retrieve(url, *, fname, path, known_hash, **kwargs):
        hashes.append(known_hash)
        return str(Path(path) / fname)

    monkeypatch.setattr(dl, "_retrieve_with_physionet_fallback", retrieve)
    dataset = dataset_type()
    dataset.data_path(1, path=tmp_path)
    assert hashes[0] == first_hash
    assert all(len(digest) == 64 for digest in hashes)

    monkeypatch.setattr(module, base_url, "https://example.com/local/")
    hashes.clear()
    dataset.data_path(1, path=tmp_path)
    assert set(hashes) == {None}


def test_physionet_without_mne_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(physionet_mi, "files", lambda package: tmp_path)
    assert physionet_mi._eegbci_checksums.__wrapped__() == {}


@pytest.mark.parametrize(
    ("active", "force_update", "expected"),
    [
        pytest.param(True, False, "mirrored", id="store-fills-missing-destination"),
        pytest.param(False, False, "upstream", id="no-active-store-downloads"),
        pytest.param(True, True, "upstream", id="force-update-refetches"),
    ],
)
def test_data_dl_source_resolution(tmp_path, monkeypatch, active, force_update, expected):
    """Where the bytes come from: the active NEMAR store or the upstream host."""
    store = tmp_path / "NEMAR" / "nm000900" / "sourcedata"
    store.mkdir(parents=True)
    (store / "foo.mat").write_text("mirrored")
    monkeypatch.setattr(dl, "retrieve", _fake_retrieve)

    context = dl.active_sourcedata_store(store) if active else contextlib.nullcontext()
    with context:
        result = dl.data_dl(
            "https://example.com/data/foo.mat",
            "fakestore",
            path=tmp_path,
            force_update=force_update,
        )

    assert Path(result).read_text() == expected
    assert not str(result).startswith(str(store))


def test_data_dl_store_survives_dataset_moves(tmp_path, monkeypatch):
    """gh-1147 regression: a dataset moving data_dl's return must not gut the store.

    The upstream host is down (sockets forbidden); two store files share a
    basename, so the URL-path tail picks the right one, twice in a row.
    """
    store = tmp_path / "NEMAR" / "nm000172" / "sourcedata"
    (store / "train").mkdir(parents=True)
    (store / "test").mkdir(parents=True)
    (store / "train" / "1.edf").write_text("train")
    (store / "test" / "1.edf").write_text("test")
    monkeypatch.setattr(socket.socket, "connect", _forbid_connect)

    url = "https://web.gin.g-node.org/robintibor/high-gamma-dataset/raw/master/data/train/1.edf"
    with dl.active_sourcedata_store(store):
        first = dl.data_dl(url, "SCHIRRMEISTER2017", path=tmp_path)
        Path(first).rename(tmp_path / "moved-away.edf")
        again = dl.data_dl(url, "SCHIRRMEISTER2017", path=tmp_path)

    assert Path(again).read_text() == "train"
    assert (store / "train" / "1.edf").read_text() == "train"


def test_data_path_store_fill_matches_pooch_layout(tmp_path, monkeypatch):
    """A store hit must land inside retrieve()'s wrapper directory.

    The deprecated ``data_path`` passes its destination to ``pooch.retrieve``
    as the *directory*, which stores ``<md5(url)>-<basename>`` inside it, and
    loaders such as Rodrigues2017's then ``os.listdir()`` that directory. A
    store hit written as a plain file at the destination shadows the wrapper
    directory and turns those loads into ``NotADirectoryError``.
    """
    from pooch.utils import unique_file_name

    store = tmp_path / "NEMAR" / "nm000221" / "sourcedata"
    store.mkdir(parents=True)
    # nm000221 stores the upstream basenames flat, as the real deposit does.
    (store / "subject_01.mat").write_text("mirrored")
    monkeypatch.setattr(socket.socket, "connect", _forbid_connect)

    url = "https://zenodo.org/record/2348892/files/subject_01.mat"
    with dl.active_sourcedata_store(store):
        returned = dl.data_path(url, "ALPHAWAVES", path=tmp_path)

    returned = Path(returned)
    assert returned.is_dir()
    wrapped = returned / unique_file_name(url)
    assert wrapped.is_file()
    assert wrapped.read_text() == "mirrored"
    assert os.listdir(returned) == [unique_file_name(url)]


def test_get_data_reads_the_nemar_store_end_to_end(tmp_path, monkeypatch):
    """The loader resolves and publishes the dataset's store down to data_dl."""
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER", raising=False)
    monkeypatch.setattr(socket.socket, "connect", _forbid_connect)
    resolved = []

    class _StoreBackedDataset(FakeDataset):
        nemar_id = "nm000901"

        def data_path(
            self, subject, path=None, force_update=False, update_path=None, verbose=None
        ):
            resolved.append(
                dl.data_dl("https://example.com/foo.mat", "fakestore", path=tmp_path)
            )
            return resolved[-1]

        def _get_single_subject_data(self, subject):
            self.data_path(subject)
            return super()._get_single_subject_data(subject)

    dataset = _StoreBackedDataset(n_subjects=1, paradigm="imagery")
    # Populate the store exactly where the dataset resolves it.
    store = Path(dataset._sourcedata_store())
    store.mkdir(parents=True, exist_ok=True)
    (store / "foo.mat").write_text("mirrored")

    dataset.get_data(subjects=[1])

    assert len(resolved) == 1
    assert Path(resolved[0]).read_text() == "mirrored"
    assert (store / "foo.mat").is_file()


def test_set_download_provider_round_trip(_isolated_mne_config, monkeypatch):
    """The provider switch validates, normalizes, resets, and honors the env var."""
    from moabb.utils import get_download_provider, set_download_provider

    # set_config writes the env var directly, so pin monkeypatch's recorded
    # original NOW (while the key is absent) to guarantee teardown removes it.
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "placeholder")
    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER")

    assert get_download_provider() == "auto"

    set_download_provider("NEMAR")
    assert get_download_provider() == "nemar"

    with pytest.raises(ValueError, match="Unknown download provider"):
        set_download_provider("ftp")

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "upstream")
    assert get_download_provider() == "upstream"

    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "carrier-pigeon")
    assert get_download_provider() == "auto"

    monkeypatch.delenv("MOABB_DOWNLOAD_PROVIDER")
    set_download_provider(None)
    assert get_download_provider() == "auto"


# -- Brandl2020 / DepositOnce -------------------------------------------------
#
# DepositOnce answers HTTP 200 with an HTML app shell for files it cannot serve,
# so a status-code-only downloader caches that page under the .mat name. These
# tests pin the two things that stop it: the download goes to the REST host that
# actually serves bytes, and the result is rejected unless it really is a MAT
# file.


@pytest.mark.parametrize(
    "filename, uuid",
    [
        ("pp1.mat", "15de7e5f-8e0c-4804-aac4-7452c38baee5"),
        ("pp16.mat", "358eef6d-bffe-4562-91fb-0173deafa0ed"),
        ("mnt.mat", "6bc4de0d-4c65-4bd8-96b2-1f921a800ace"),
    ],
)
def test_brandl_bitstream_url_targets_rest_api(filename, uuid, tmp_path, monkeypatch):
    """The bitstream URL must use the API host and the file's UUID."""
    seen = {}

    def fake_data_dl(url, sign, path=None, force_update=False, verbose=None, fname=None):
        seen["url"], seen["fname"] = url, fname
        dest = tmp_path / fname
        dest.write_bytes(b"MATLAB 5.0 MAT-file")
        return str(dest)

    monkeypatch.setattr(brandl.dl, "data_dl", fake_data_dl)
    brandl._download_bitstream(filename, str(tmp_path), False, None)

    assert seen["url"] == (
        f"https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/{uuid}/content"
    )
    # Without an explicit name every bitstream would be stored as "content".
    assert seen["fname"] == filename


@pytest.mark.parametrize(
    "body, reason",
    [
        (
            b"<!DOCTYPE html><html><head><title>DSpace",
            "the app shell served with HTTP 200",
        ),
        (b"", "an empty response"),
        (b"\x00\x01\x02\x03garbage", "an unrelated binary body"),
    ],
)
def test_brandl_rejects_and_removes_non_mat_download(body, reason, tmp_path, monkeypatch):
    """A non-MAT payload must raise and must not stay in the cache."""
    dest = tmp_path / "pp1.mat"

    def fake_data_dl(url, sign, path=None, force_update=False, verbose=None, fname=None):
        dest.write_bytes(body)
        return str(dest)

    monkeypatch.setattr(brandl.dl, "data_dl", fake_data_dl)

    # A dedicated type, so a benchmark sweeping datasets can tell "this upstream
    # is unavailable, skip it" from "moabb has a bug" without string-matching.
    with pytest.raises(dl.DatasetDownloadError, match="not a MATLAB file"):
        brandl._download_bitstream("pp1.mat", str(tmp_path), False, None)
    # A cached bad file would be served to every later call without a network hit.
    assert not dest.exists(), f"{reason} was left in the cache"


def test_brandl_bitstream_table_is_complete_and_unique():
    """The UUID table is hand-maintained; check its shape, not its formatting.

    Asserting that the module formats its own constants into a URL cannot fail
    for the reason the table exists to worry about. These two properties can.
    """
    table = brandl._BITSTREAM_UUIDS
    assert set(table) == {f"pp{i}.mat" for i in range(1, 17)} | {"mnt.mat"}
    # A copy-paste slip that repeats a UUID would silently download one
    # subject's recording under another subject's name.
    assert len(set(table.values())) == len(table), "duplicate bitstream UUID"


def test_brandl_stale_uuid_reports_how_to_regenerate(tmp_path, monkeypatch):
    """A re-ingest answers 404/JSON, which the MAT-magic check never sees."""

    def fake_data_dl(*a, **kw):
        raise HTTPError("404 Client Error: Not Found")

    monkeypatch.setattr(brandl.dl, "data_dl", fake_data_dl)
    with pytest.raises(dl.DatasetDownloadError, match=r"stale.*11303/10934\.2"):
        brandl._download_bitstream("pp1.mat", str(tmp_path), False, None)


def test_brandl_unknown_bitstream_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No DepositOnce bitstream UUID"):
        brandl._download_bitstream("pp99.mat", str(tmp_path), False, None)


@pytest.mark.parametrize(
    "fname, expected_parts",
    [
        ("pp1.mat", ("MNE-brandl2020-data", "pp1.mat")),
        ("mnt.mat", ("MNE-brandl2020-data", "mnt.mat")),
    ],
)
def test_data_dl_fname_overrides_url_derived_name(
    fname, expected_parts, tmp_path, monkeypatch
):
    """``fname`` names the destination for URLs that do not end in a filename."""
    captured = {}

    def fake_retrieve(url, known_hash, fname=None, path=None, **kwargs):
        captured["fname"], captured["path"] = fname, path
        dest = Path(path) / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"MATLAB")
        return str(dest)

    monkeypatch.setattr(dl, "retrieve", fake_retrieve)
    result = dl.data_dl(
        "https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/"
        "15de7e5f-8e0c-4804-aac4-7452c38baee5/content",
        "Brandl2020",
        path=str(tmp_path),
        fname=fname,
    )

    assert captured["fname"] == fname
    assert Path(result).parts[-2:] == expected_parts


# --------------------------------------------------------------------------
# get_data(): prefetching the NEMAR sourcedata store
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "expectation"),
    [
        pytest.param("upstream", "skipped", id="upstream-skips-nemar"),
        pytest.param("nemar", "raised", id="nemar-treats-failure-as-fatal"),
        pytest.param("auto", "warned", id="auto-warns-and-falls-back"),
    ],
)
def test_prefetch_follows_the_provider(monkeypatch, provider, expectation):
    dataset = FakeDataset()
    dataset.nemar_id = "nm000341"
    monkeypatch.setattr(base_module, "get_download_provider", lambda: provider)

    calls = []

    def failing_fetch(subject=None, verbose=None):
        calls.append(subject)
        raise dl.NemarDownloadError("mirror unavailable")

    monkeypatch.setattr(dataset, "sourcedata_path", failing_fetch)

    if expectation == "raised":
        with pytest.raises(dl.NemarDownloadError):
            dataset._prefetch_nemar_sourcedata([1, 2])
        assert calls == [1]
    elif expectation == "warned":
        with pytest.warns(RuntimeWarning, match="own downloader"):
            dataset._prefetch_nemar_sourcedata([1, 2])
        assert calls == [1, 2]  # per subject, not per batch
    else:
        dataset._prefetch_nemar_sourcedata([1, 2])
        assert calls == []


def test_prefetch_skips_datasets_without_a_nemar_id(monkeypatch):
    dataset = FakeDataset()
    assert dataset.nemar_id is None
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")

    def unexpected(**kwargs):  # pragma: no cover - the assertion is the test
        raise AssertionError("should not fetch without a nemar_id")

    monkeypatch.setattr(dataset, "sourcedata_path", unexpected)
    dataset._prefetch_nemar_sourcedata([1])


def test_get_data_prefetches_the_requested_subjects(monkeypatch):
    dataset = FakeDataset(n_subjects=3)
    dataset.nemar_id = "nm000341"
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    fetched = []
    monkeypatch.setattr(
        base_module, "nemar_sourcedata_is_local", lambda root, subject: subject in fetched
    )
    monkeypatch.setattr(
        dataset,
        "sourcedata_path",
        lambda subject=None, verbose=None: fetched.append(subject),
    )

    data = dataset.get_data(subjects=[1, 3])

    assert fetched == [1, 3]
    assert sorted(data) == [1, 3]


def test_get_data_auto_falls_back_from_nemar_proxy_error(
    tmp_path, monkeypatch, _isolated_mne_config
):
    dataset = FakeDataset(n_subjects=1)
    dataset.nemar_id = "nm000341"
    set_download_dir(str(tmp_path))
    monkeypatch.setattr(base_module, "get_download_provider", lambda: "auto")

    def fail(**kwargs):
        raise httpx.ProxyError("403 Forbidden")

    monkeypatch.setattr(dl.nemar, "download", fail)

    with pytest.warns(RuntimeWarning, match="own downloader"):
        data = dataset.get_data(subjects=[1])

    assert list(data) == [1]


def test_get_data_uses_cache_before_nemar_prefetch(tmp_path, monkeypatch):
    """A complete processing cache must remain usable while NEMAR is offline."""
    dataset = FakeDataset(n_subjects=1, n_sessions=1, n_runs=1)
    dataset.nemar_id = "nm000341"
    cache_config = {"save_raw": True, "use": True, "path": tmp_path}

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "upstream")
    dataset.get_data(subjects=[1], cache_config=cache_config)

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "nemar")
    monkeypatch.setattr(
        dataset,
        "sourcedata_path",
        lambda **kwargs: pytest.fail("NEMAR was contacted for cached data"),
    )

    assert list(dataset.get_data(subjects=[1], cache_config=cache_config)) == [1]


@pytest.mark.parametrize("provider", ["auto", "nemar"])
def test_get_data_rechecks_nemar_if_cache_disappears(tmp_path, monkeypatch, provider):
    """A concurrent cache removal must preserve NEMAR-first behavior."""
    dataset = FakeDataset(n_subjects=1, n_sessions=1, n_runs=1)
    dataset.nemar_id = "nm000341"
    cache_config = {"save_raw": True, "use": True, "path": tmp_path}

    monkeypatch.setattr(base_module, "get_download_provider", lambda: "upstream")
    dataset.get_data(subjects=[1], cache_config=cache_config)

    monkeypatch.setattr(base_module, "get_download_provider", lambda: provider)
    interface_class = base_module._interface_map[base_module.StepType.RAW]
    original_cache_paths = interface_class._cache_paths

    def remove_after_check(interface):
        paths = original_cache_paths(interface)
        if paths:
            interface.erase()
        return paths

    monkeypatch.setattr(interface_class, "_cache_paths", remove_after_check)

    class PrefetchCalled(Exception):
        pass

    def prefetch(subjects):
        if subjects:
            raise PrefetchCalled

    monkeypatch.setattr(dataset, "_prefetch_nemar_sourcedata", prefetch)

    with pytest.raises(PrefetchCalled):
        dataset.get_data(subjects=[1], cache_config=cache_config)


def test_store_lookup_prefers_deepest_matching_recording(tmp_path):
    relative = Path("cohort/site/visit/sub-01/run/eeg.set")
    shallow = tmp_path / "visit/sub-01/run/eeg.set"
    deep = tmp_path / relative
    for path in (shallow, deep):
        path.parent.mkdir(parents=True)
        path.touch()
    url = f"https://example.com/deposit/{relative.as_posix()}"
    with dl.active_sourcedata_store(tmp_path):
        assert dl._store_lookup(url) == str(deep)
        assert dl._store_lookup(url, fname="visit/sub-01/run/eeg.set") == str(shallow)


def test_store_lookup_falls_back_to_url_tails_when_fname_differs(tmp_path, monkeypatch):
    """gh-1151 review: fname names the destination (experiment prefix, padded
    subject), the store keeps upstream names -- the URL tails must still hit."""
    store = tmp_path / "store"
    (store / "Dat_sub08").mkdir(parents=True)
    (store / "Dat_sub08" / "sub8_Testing1.mat").write_text("mirrored")
    monkeypatch.setattr(socket.socket, "connect", _forbid_connect)

    url = (
        "https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset"
        "/main/Doorlock/Dat_sub08/sub8_Testing1.mat"
    )
    with dl.active_sourcedata_store(store):
        path = dl.data_dl(
            url,
            "lee2024erp",
            path=tmp_path,
            fname="Doorlock/Dat_sub08/sub08_Testing1.mat",
        )

    assert Path(path).read_text() == "mirrored"
    assert Path(path).name == "sub08_Testing1.mat"  # destination keeps fname


def _fake_store(tmp_path):
    root = dl.nemar_store("FAKE", "nm000902", str(tmp_path))
    (root / "sourcedata").mkdir(parents=True)
    return root


def _is_local(root, subject):
    return dl.nemar_sourcedata_is_local(root, subject)


def test_nemar_sourcedata_is_local_settles_presence_per_subject(
    tmp_path, _isolated_mne_config
):
    """One subject in the store must not vouch for the others."""
    root = _fake_store(tmp_path)
    (root / dl.SOURCEDATA_PROVENANCE).write_text(
        json.dumps(
            {
                "files": [
                    {"file": "sub-01/eeg.set", "subject": "1"},
                    {"file": "sub-02/eeg.set", "subject": "2"},
                ]
            }
        )
    )

    # The manifest lands inside the store, but it is not data.
    assert not _is_local(root, 1)
    assert not _is_local(root, 2)

    # Fetching subject 1 must not make subject 2 look present.
    (root / "sourcedata" / "sub-01").mkdir()
    (root / "sourcedata" / "sub-01" / "eeg.set").write_text("mirrored")
    assert _is_local(root, 1)
    assert not _is_local(root, 2)


def test_nemar_sourcedata_is_local_trusts_a_store_without_a_manifest(
    tmp_path, _isolated_mne_config
):
    """Without a manifest there is nothing to reason with, so trust the store."""
    root = _fake_store(tmp_path)
    assert not _is_local(root, 1)
    (root / "sourcedata" / "foo.mat").write_text("mirrored")
    assert _is_local(root, 1)


def test_sanitize_path_maps_tilde_components():
    """URL-path components starting with '~' must not become local dirs.

    https://lampx.tugraz.at/~bci/... mirrors the server's '~bci' user
    component verbatim into the cache, producing a literal '~bci' directory
    that shell expansion and '~'-aware tools misinterpret.
    """
    p = dl._sanitize_path(
        Path("/home/u/mne_data/MNE-bnci-data/~bci/database/013-2015/f.mat")
    )
    assert "~bci" not in p.parts
    assert "-bci" in p.parts


def test_data_dl_migrates_tilde_ghost_without_network(tmp_path):
    """A pre-fix '~bci' ghost file is migrated to the sanitized path in-place."""
    url = "https://lampx.tugraz.at/~bci/database/013-2015/Subject01_s1.mat"
    ghost = (
        tmp_path / "MNE-bnci-data" / "~bci" / "database" / "013-2015" / "Subject01_s1.mat"
    )
    ghost.parent.mkdir(parents=True)
    ghost.write_bytes(b"payload")

    out = dl.data_dl(url, "BNCI", path=str(tmp_path))

    out_path = Path(out[0] if isinstance(out, (list, tuple)) else out).resolve()
    assert out_path == (
        tmp_path.resolve()
        / "MNE-bnci-data"
        / "-bci"
        / "database"
        / "013-2015"
        / "Subject01_s1.mat"
    )
    assert out_path.read_bytes() == b"payload"
    assert not ghost.exists()


def test_data_dl_warm_hit_skips_file_hash(tmp_path, monkeypatch):
    url = "https://example.com/cached.edf"
    target = dl.data_dl_destination(url, "test", path=tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"cached")
    monkeypatch.setattr(dl, "file_hash", lambda *a: pytest.fail("file_hash called"))
    monkeypatch.setattr(
        HTTPDownloader, "__call__", lambda *a, **k: pytest.fail("HTTP called")
    )
    assert Path(dl.data_dl(url, "test", path=tmp_path)) == target


def test_seed_loader_cache_tolerates_concurrent_existing_and_samefile(
    tmp_path, monkeypatch, _isolated_mne_config
):
    """seed_loader_cache skips destinations created concurrently by another worker."""
    import shutil

    root = _fake_store(tmp_path)
    src_file = root / "sourcedata" / "sub-01" / "file.eeg"
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(b"eeg")
    (root / dl.SOURCEDATA_PROVENANCE).write_text(
        json.dumps({"files": [{"file": "sub-01/file.eeg", "subject": "1"}]})
    )
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(dl, "_loader_cache_root", lambda *a, **k: cache_root)

    def raise_exists(src, dst):
        raise FileExistsError(dst)

    monkeypatch.setattr(os, "link", raise_exists)
    assert dl.seed_loader_cache(root, 1, path=str(tmp_path)) == 1

    def raise_oserror(src, dst):
        raise OSError("cross-device link")

    def raise_samefile(src, dst):
        raise shutil.SameFileError(src, dst)

    monkeypatch.setattr(os, "link", raise_oserror)
    monkeypatch.setattr(shutil, "copy2", raise_samefile)
    assert dl.seed_loader_cache(root, 1, path=str(tmp_path)) == 1


def test_wave3_nemar_use_bids_guards_and_filters(tmp_path):
    """Verify Wave 3 nemar_use_bids total count, filters, and guard invariants offline."""
    from moabb.datasets import (
        Cattan2019_VR,
        Kaya2018,
        Mainsah2025_B,
        Mainsah2025_C,
        Mainsah2025_C_ErrP,
        Nakanishi2015,
        RomaniBF2025ERP,
        Schrag2026Pediatric,
        Shin2017A,
        Sosulski2019,
        Thielen2015,
        Yang2025,
    )
    from moabb.utils import aliases_list

    deprecated = {old for old, _, _ in aliases_list} if aliases_list else set()
    enabled = [
        cls
        for cls in dataset_list
        if "Fake" not in cls.__name__
        and cls.__name__ not in deprecated
        and getattr(cls, "nemar_use_bids", False) is True
    ]
    assert len(enabled) == 77

    with pytest.raises(dl.NemarDownloadError):
        Nakanishi2015()._get_single_subject_data_from_nemar(10)

    schrag_f = Schrag2026Pediatric(include_personalization=False)
    assert schrag_f.nemar_bids_filters == {"acquisition": ["standard", "personal"]}
    with pytest.raises(FileNotFoundError):
        schrag_f._get_single_subject_data_from_nemar(16)
    assert Schrag2026Pediatric(include_personalization=True).nemar_bids_filters is None

    with pytest.raises(AttributeError):
        Shin2017A(accept=False)._get_single_subject_data_from_nemar(1)
    shin_both = Shin2017A(accept=True, motor_imagery=True, mental_arithmetic=True)
    assert shin_both.nemar_bids_filters == {
        "datatype": "eeg",
        "session": [
            "0imagery",
            "2imagery",
            "4imagery",
            "1arithmetic",
            "3arithmetic",
            "5arithmetic",
        ],
    }

    assert Kaya2018().nemar_bids_filters == {"task": "imagery"}

    rom_def = RomaniBF2025ERP()
    assert rom_def.nemar_use_bids is True
    assert rom_def.nemar_bids_filters == {
        "session": ["0cb", "0grain", "1cb", "1grain"],
        "acquisition": "calib",
    }
    rom_ext = RomaniBF2025ERP(extra_runs=True, include_inference=True)
    assert rom_ext.nemar_use_bids is True
    assert rom_ext.nemar_bids_filters == {
        "session": ["0cb", "0grain", "1cb", "1grain", "2cbExtra", "2grainExtra"],
        "acquisition": ["calib", "inference"],
    }
    assert (
        RomaniBF2025ERP(
            data_folder=str(tmp_path / "absent"), load_failed=True
        ).nemar_use_bids
        is False
    )
    assert RomaniBF2025ERP(calibration_length=30).nemar_use_bids is False

    assert Thielen2015().nemar_use_bids is True
    assert Thielen2015(return_all_modalities=True).nemar_use_bids is False

    assert Cattan2019_VR(
        virtual_reality=True, screen_display=False
    ).nemar_bids_filters == {"session": ["0VR"]}
    assert Cattan2019_VR(
        virtual_reality=False, screen_display=True
    ).nemar_bids_filters == {"session": ["1PC"]}
    assert (
        Cattan2019_VR(virtual_reality=True, screen_display=True).nemar_bids_filters
        is None
    )
    assert (
        Cattan2019_VR(
            virtual_reality=False, screen_display=False
        )._get_single_subject_data_from_nemar(1)
        == {}
    )

    assert Sosulski2019(load_soa_60=False).nemar_bids_filters == {
        "exclude": ["*_acq-soa60_*"]
    }
    assert Sosulski2019(load_soa_60=True).nemar_bids_filters is None
    assert Sosulski2019(reject_non_iid=True).nemar_use_bids is False

    assert Yang2025(paradigm_type="2C").nemar_use_bids is True
    assert Yang2025(paradigm_type="3C").nemar_use_bids is False

    ms_c = Mainsah2025_C()
    assert ms_c.nemar_use_bids is True and ms_c.nemar_bids_filters == {"task": "p300"}
    ms_ce = Mainsah2025_C_ErrP()
    assert ms_ce.nemar_use_bids is True and ms_ce.nemar_bids_filters == {
        "task": "cognitive"
    }
    assert Mainsah2025_B(paradigm="cognitive").nemar_use_bids is False
