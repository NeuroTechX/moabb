"""Mainsah2025: build the file list from the store's provenance, not PhysioNet."""

import hashlib
import json
import os
import socket

import pytest

import moabb.datasets.download as dl
import moabb.datasets.mainsah2025 as mainsah
from moabb.datasets import Mainsah2025_B


@pytest.fixture
def mne_data(tmp_path, monkeypatch):
    fake_home = tmp_path / "mne-home"
    fake_home.mkdir()
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(fake_home))
    for key in tuple(os.environ):
        if key.startswith("MNE_DATASETS_"):
            monkeypatch.delenv(key)
    root = tmp_path / "mne_data"
    root.mkdir()
    monkeypatch.setenv("MNE_DATA", str(root))
    mainsah._manifest_cache = None
    yield root
    mainsah._manifest_cache = None


REL = "bigP3BCI-data/StudyB/B_05/SE001/Test/a.edf"


def test_manifest_from_store_provenance(mne_data, tmp_path, monkeypatch):
    store = tmp_path / "store"
    data = b"edf-bytes"
    (store / REL).parent.mkdir(parents=True)
    (store / REL).write_bytes(data)
    # Real deposit layout (nm000157): entries use ``file`` relative to
    # sourcedata/ and a ``subject`` field.
    (store / "B_05/SE001/Test/a.edf").parent.mkdir(parents=True, exist_ok=True)
    (store / "B_05/SE001/Test/a.edf").write_bytes(data)
    prov = {
        "files": [
            {
                "file": "B_05/SE001/Test/a.edf",
                "sha256": hashlib.sha256(data).hexdigest(),
                "subject": "5",
            }
        ]
    }
    (store / "sourcedata_provenance.json").write_text(json.dumps(prov))
    monkeypatch.setattr(
        socket.socket, "connect", lambda s, a: (_ for _ in ()).throw(AssertionError(a))
    )
    monkeypatch.setattr(
        dl,
        "download_if_missing",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("upstream manifest")),
    )
    with dl.active_sourcedata_store(store):
        manifest = Mainsah2025_B._get_manifest()
    assert manifest["B"]["B_05"][1] == [REL]


def test_manifest_from_store_privacy_corrected_deposit(mne_data, tmp_path, monkeypatch):
    """Deposits scrubbed in place carry pre-scrub sha256 plus privacy_correction."""
    store = tmp_path / "store"
    rel = "D_01/SE001/Test/Dyn/D_01_SE001_Dyn_Test01.edf"
    (store / rel).parent.mkdir(parents=True, exist_ok=True)
    (store / rel).write_bytes(b"scrubbed-edf-bytes")
    prov = {
        "privacy_correction": "2026-10-07: header fields scrubbed in place.",
        "files": [{"file": rel, "sha256": "0" * 64, "subject": "1"}],
    }
    (store / "sourcedata_provenance.json").write_text(json.dumps(prov))
    monkeypatch.setattr(
        socket.socket, "connect", lambda s, a: (_ for _ in ()).throw(AssertionError(a))
    )
    monkeypatch.setattr(
        dl,
        "download_if_missing",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("upstream manifest")),
    )
    with dl.active_sourcedata_store(store):
        manifest = Mainsah2025_B._get_manifest(study="D")
    assert manifest["D"]["D_01"][1] == ["bigP3BCI-data/StudyD/" + rel]
