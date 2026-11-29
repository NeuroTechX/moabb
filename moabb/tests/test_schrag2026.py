"""Offline extraction, retry and concurrency checks using real ZIP archives."""

import zipfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from moabb.datasets import schrag2026


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "MNE-schrag2026-data"
    root.mkdir()
    zip_path = root / "P001.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("P001/EEG/game.xdf", b"new EEG")
        zf.writestr("P001/Movements/game.csv", b"new movements")
        zf.writestr("P002/EEG/other.xdf", b"other subject")
    monkeypatch.setattr(schrag2026.dl, "get_dataset_path", lambda *args: tmp_path)
    download = Mock(return_value=str(zip_path))
    monkeypatch.setattr(schrag2026.dl, "data_dl", download)
    return root, download


def _assert_complete(root):
    subject = root / "P001"
    assert (subject / "EEG/game.xdf").read_bytes() == b"new EEG"
    assert (subject / "Movements/game.csv").read_bytes() == b"new movements"
    assert not (root / "P002").exists()


def test_failed_extraction_is_not_a_cache_hit_on_retry(archive, monkeypatch):
    root, download = archive
    extract = schrag2026.safe_extract_zip

    def fail_after_first_member(zf, dest, members):
        extract(zf, dest, members=members[:1])
        raise OSError("interrupted extraction")

    monkeypatch.setattr(schrag2026, "safe_extract_zip", fail_after_first_member)
    with pytest.raises(OSError, match="interrupted"):
        schrag2026.Schrag2026Pediatric().data_path(1)
    assert not (root / "P001/EEG").exists()
    monkeypatch.setattr(schrag2026, "safe_extract_zip", extract)
    schrag2026.Schrag2026Pediatric().data_path(1)
    _assert_complete(root)
    assert download.call_count == 2


@pytest.mark.parametrize(
    "refresh, second_refresh", [(False, False), (True, False), (True, True)]
)
def test_concurrent_call_waits_for_complete_extraction(
    archive, monkeypatch, refresh, second_refresh
):
    root, download = archive
    if refresh:
        (root / "P001/EEG").mkdir(parents=True)
        (root / "P001/EEG/game.xdf").write_bytes(b"old EEG")
    started, release, second_started = Event(), Event(), Event()
    extract = schrag2026.safe_extract_zip

    def pause_after_first_member(zf, dest, members):
        extract(zf, dest, members=members[:1])
        started.set()
        assert release.wait(5)
        extract(zf, dest, members=members)

    monkeypatch.setattr(schrag2026, "safe_extract_zip", pause_after_first_member)

    def second_call():
        second_started.set()
        return schrag2026.Schrag2026Pediatric().data_path(1, force_update=second_refresh)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            schrag2026.Schrag2026Pediatric().data_path, 1, force_update=refresh
        )
        try:
            assert started.wait(5)
            second = pool.submit(second_call)
            assert second_started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5)
    _assert_complete(root)
    assert download.call_count == 1 + int(second_refresh)


def test_seeded_cache_and_force_refresh_preserve_unrelated_files(archive):
    root, download = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    # A seeded store supplies the extracted tree without a local download.
    download.return_value = str((root / "P001.zip").rename(root.parent / "upstream.zip"))
    source = root / "seeded.xdf"
    source.write_bytes(b"seeded EEG")
    (eeg / "game.xdf").hardlink_to(source)
    (eeg / "user-notes.txt").write_text("keep me")
    (root / "unrelated.txt").write_text("also keep me")
    ds = schrag2026.Schrag2026Pediatric()
    assert ds.data_path(1) == str(eeg.parent)
    download.assert_not_called()
    ds.data_path(1, force_update=True)
    _assert_complete(root)
    assert source.read_bytes() == b"seeded EEG"
    assert (eeg / "user-notes.txt").read_text() == "keep me"
    assert (root / "unrelated.txt").read_text() == "also keep me"
    assert download.call_args.args[3] is True


@pytest.mark.parametrize("unsafe", ["P001/../../escaped.txt", "P001/EEG/link"])
def test_unsafe_archive_does_not_change_existing_cache(archive, unsafe):
    root, _ = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    (eeg / "game.xdf").write_bytes(b"old EEG")
    with zipfile.ZipFile(root / "P001.zip", "a") as zf:
        info = zipfile.ZipInfo(unsafe)
        if unsafe.endswith("link"):
            info.create_system = 3
            info.external_attr = 0o120777 << 16
        zf.writestr(info, b"outside")
    with pytest.raises(ValueError, match="Unsafe"):
        schrag2026.Schrag2026Pediatric().data_path(1, force_update=True)
    assert (eeg / "game.xdf").read_bytes() == b"old EEG"
    assert not (root.parent / "escaped.txt").exists()


def test_missing_subject_or_eeg_is_not_published(archive):
    root, _ = archive
    for name in ["P002/EEG/other.xdf", "P001/Movements/game.csv"]:
        with zipfile.ZipFile(root / "P001.zip", "w") as zf:
            zf.writestr(name, b"data")
        with pytest.raises(FileNotFoundError):
            schrag2026.Schrag2026Pediatric().data_path(1)
        assert not (root / "P001").exists()


def test_empty_legacy_cache_is_repaired(archive):
    root, download = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    (eeg / "game.xdf").touch()
    schrag2026.Schrag2026Pediatric().data_path(1)
    download.assert_called_once()
    _assert_complete(root)


@pytest.mark.parametrize("missing_or_short", ["EEG/second.xdf", "Movements/game.csv"])
def test_partial_legacy_recording_is_recovered(archive, missing_or_short):
    root, download = archive
    with zipfile.ZipFile(root / "P001.zip", "a") as zf:
        zf.writestr("P001/EEG/second.xdf", b"second EEG")
        zf.extractall(
            root, members=[i for i in zf.infolist() if i.filename.startswith("P001/")]
        )
    partial = root / "P001" / missing_or_short
    if missing_or_short.endswith(".xdf"):
        partial.write_bytes(b"cut")
    else:
        partial.unlink()
    (root / "P001/EEG/game.xdf").write_bytes(b"my data")
    ds = schrag2026.Schrag2026Pediatric()
    ds.data_path(1)
    _assert_complete(root)
    assert (root / "P001/EEG/second.xdf").read_bytes() == b"second EEG"
    ds.data_path(1)
    download.assert_called_once()
    (backup,) = root.glob(".P001-*/previous/EEG/game.xdf")
    assert backup.read_bytes() == b"my data"


def test_populated_read_only_cache_can_be_used_without_creating_lock(
    archive, monkeypatch
):
    import filelock

    root, download = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    (eeg / "game.xdf").write_bytes(b"seeded EEG")
    (root / "P001.zip").unlink()
    monkeypatch.setattr(schrag2026.os, "access", lambda path, mode: False)
    monkeypatch.setattr(
        filelock.FileLock,
        "acquire",
        lambda *args, **kwargs: pytest.fail("lock on read-only cache"),
    )
    assert schrag2026.Schrag2026Pediatric().data_path(1) == str(eeg.parent)
    download.assert_not_called()


def test_refresh_requires_an_eeg_recording_in_the_new_archive(archive):
    root, _ = archive
    ds = schrag2026.Schrag2026Pediatric()
    ds.data_path(1)
    with zipfile.ZipFile(root / "P001.zip", "w") as zf:
        zf.writestr("P001/EEG/notes.txt", "incomplete release")
    with pytest.raises(FileNotFoundError, match="EEG recording"):
        ds.data_path(1, force_update=True)
    _assert_complete(root)
    assert not (root / "P001/EEG/notes.txt").exists()


@pytest.mark.parametrize("failure", ["fetch", "extract", "publish"])
def test_failed_refresh_retains_old_tree_and_can_retry(archive, monkeypatch, failure):
    root, download = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    (eeg / "game.xdf").write_bytes(b"old EEG")
    extract = schrag2026.safe_extract_zip
    replace = schrag2026.os.replace

    def fail_extract(zf, dest, members):
        extract(zf, dest, members=members[:1])
        raise OSError("injected failure")

    def fail_publish(src, dst):
        if Path(src).name == "P001" and Path(src).parent.name.startswith(".P001-"):
            raise OSError("injected failure")
        return replace(src, dst)

    with monkeypatch.context() as patch:
        if failure == "fetch":
            download.side_effect = OSError("injected failure")
        elif failure == "extract":
            patch.setattr(schrag2026, "safe_extract_zip", fail_extract)
        else:
            patch.setattr(schrag2026.os, "replace", fail_publish)
        with pytest.raises(OSError, match="injected"):
            schrag2026.Schrag2026Pediatric().data_path(1, force_update=True)
    assert (eeg / "game.xdf").read_bytes() == b"old EEG"
    assert not (root / "P001/Movements").exists()
    assert not list(root.glob(".P001-*"))
    download.side_effect = None
    schrag2026.Schrag2026Pediatric().data_path(1, force_update=True)
    _assert_complete(root)


@pytest.mark.parametrize("local_dir", [True, False])
def test_refresh_keeps_local_files_on_file_directory_collision(archive, local_dir):
    root, _ = archive
    ds = schrag2026.Schrag2026Pediatric()
    ds.data_path(1)
    path = root / "P001/notes"
    if local_dir:
        path.mkdir()
    notes = path / "local.txt" if local_dir else path
    notes.write_text("my notes")
    with zipfile.ZipFile(root / "P001.zip", "a") as zf:
        zf.writestr("P001/notes" if local_dir else "P001/notes/index.txt", "new")
    with pytest.raises(FileExistsError):
        ds.data_path(1, force_update=True)
    assert notes.read_text() == "my notes"
    _assert_complete(root)


def test_refresh_preserves_file_at_subject_path(archive):
    root, _ = archive
    subject = root / "P001"
    subject.write_bytes(b"local file")
    with pytest.raises(NotADirectoryError):
        schrag2026.Schrag2026Pediatric().data_path(1, force_update=True)
    assert subject.read_bytes() == b"local file"


@pytest.mark.parametrize(
    "relative,fail_publish,link_eeg",
    [
        (True, True, False),
        (True, False, False),
        (False, False, False),
        (True, False, True),
    ],
)
def test_refresh_of_linked_subject_preserves_source(
    archive, monkeypatch, relative, fail_publish, link_eeg
):
    root, _ = archive
    cache = root / "P001"
    source = root / "seed"
    (source / "EEG").mkdir(parents=True)
    (source / "EEG/game.xdf").write_bytes(b"original")
    link = cache
    target = source.name if relative else source
    if link_eeg:
        cache.mkdir()
        link = cache / "EEG"
        target = Path("..") / source.name / "EEG"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating directory symlinks requires a Windows privilege")
        raise
    ds = schrag2026.Schrag2026Pediatric()
    if fail_publish:
        replace = schrag2026.os.replace

        def fail(src, dst):
            if Path(dst) == cache and Path(src).name == cache.name:
                raise OSError("publish interrupted")
            return replace(src, dst)

        monkeypatch.setattr(schrag2026.os, "replace", fail)
        with pytest.raises(OSError, match="publish interrupted"):
            ds.data_path(1, force_update=True)
        assert cache.is_symlink() and cache.samefile(source)
    else:
        ds.data_path(1, force_update=True)
        _assert_complete(root)
        assert not cache.is_symlink()
    assert (source / "EEG/game.xdf").read_bytes() == b"original"


def test_failed_rollback_retains_previous_data_for_recovery(archive, monkeypatch, caplog):
    root, _ = archive
    eeg = root / "P001/EEG"
    eeg.mkdir(parents=True)
    (eeg / "game.xdf").write_bytes(b"old EEG")
    replace = schrag2026.os.replace

    def fail_publish_and_restore(src, dst):
        if Path(dst) == root / "P001":
            raise OSError("cannot publish or restore")
        return replace(src, dst)

    monkeypatch.setattr(schrag2026.os, "replace", fail_publish_and_restore)
    with pytest.raises(OSError, match="cannot publish"):
        schrag2026.Schrag2026Pediatric().data_path(1, force_update=True)
    backups = list(root.glob(".P001-*/previous/EEG/game.xdf"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"old EEG"
    assert "Previous subject data retained at" in caplog.text
