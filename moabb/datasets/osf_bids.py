"""Generic BIDS dataset loader for datasets hosted on OSF."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import requests

from moabb.datasets.base import BaseBIDSDataset
from moabb.datasets.download import get_dataset_path, get_user_agent


log = logging.getLogger(__name__)

_OSF_API_BASE = "https://api.osf.io/v2"
_OSF_HOSTS = frozenset({"osf.io", "www.osf.io"})
_OSF_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9]+$")
_STORAGE_PROVIDER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_NUMERIC_SUB_RE = re.compile(r"^sub-(\d+)$")
_CHUNK_SIZE = 65536
_PAGE_SIZE = 100


@dataclass(frozen=True)
class _OsfEntry:
    name: str
    kind: str
    download_url: str | None = None
    children_url: str | None = None


def _normalize_project_id(project_id: str) -> str:
    """Validate and normalize an OSF project ID or OSF project URL."""
    if not isinstance(project_id, str):
        raise ValueError(
            f"project_id must be a non-empty string, got {type(project_id).__name__}."
        )
    raw = project_id.strip()
    if not raw:
        raise ValueError("project_id must be a non-empty string.")

    lower = raw.lower()
    if lower.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        if parsed.netloc.lower() not in _OSF_HOSTS:
            raise ValueError(
                f"Invalid OSF project URL {project_id!r}: expected host 'osf.io'."
            )
        if parsed.params or parsed.query or parsed.fragment:
            raise ValueError(
                f"Invalid OSF project URL {project_id!r}: unexpected query or fragment."
            )
        segments = [seg for seg in parsed.path.split("/") if seg]
        if len(segments) != 1:
            raise ValueError(
                f"Invalid OSF project URL {project_id!r}: expected a single project ID."
            )
        raw = segments[0]
    elif lower.startswith(("osf.io/", "www.osf.io/")):
        parsed = urlparse("https://" + raw)
        if parsed.params or parsed.query or parsed.fragment:
            raise ValueError(
                f"Invalid OSF project URL {project_id!r}: unexpected query or fragment."
            )
        segments = [seg for seg in parsed.path.split("/") if seg]
        if len(segments) != 1:
            raise ValueError(
                f"Invalid OSF project URL {project_id!r}: expected a single project ID."
            )
        raw = segments[0]

    if not _OSF_PROJECT_ID_RE.fullmatch(raw):
        raise ValueError(
            f"Invalid OSF project_id {project_id!r}: expected an alphanumeric OSF "
            "node ID (e.g. 'abcde') or OSF URL (e.g. 'https://osf.io/abcde/')."
        )
    return raw


def _normalize_storage_provider(storage_provider: str) -> str:
    """Validate an OSF storage provider slug (e.g. ``'osfstorage'``)."""
    if not isinstance(storage_provider, str):
        raise ValueError(
            "storage_provider must be a non-empty string, "
            f"got {type(storage_provider).__name__}."
        )
    provider = storage_provider.strip()
    if not provider or not _STORAGE_PROVIDER_RE.fullmatch(provider):
        raise ValueError(f"Invalid OSF storage_provider {storage_provider!r}.")
    return provider


def _normalize_root_path(root_path: str) -> tuple[str, ...]:
    """Validate and split an optional relative BIDS root path inside OSF storage."""
    if not isinstance(root_path, str):
        raise ValueError(f"root_path must be a string, got {type(root_path).__name__}.")
    if "\\" in root_path or "\x00" in root_path:
        raise ValueError(f"Invalid OSF root_path {root_path!r}.")
    stripped = root_path.strip().strip("/")
    if not stripped:
        return ()
    parts = stripped.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(f"Invalid OSF root_path {root_path!r}.")
    return tuple(parts)


def _validate_remote_name(name: Any) -> str:
    """Reject empty, absolute, multi-segment, or traversal remote entry names."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid remote OSF entry name: {name!r}.")
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or PurePosixPath(name).name != name
        or Path(name).is_absolute()
    ):
        raise ValueError(f"Unsafe remote OSF entry name: {name!r}.")
    return name


def _safe_dest_path(root: Path, *parts: str) -> Path:
    """Build a local destination path and verify it stays strictly within ``root``."""
    safe_parts = [_validate_remote_name(part) for part in parts]
    root_resolved = root.resolve()
    dest = root.joinpath(*safe_parts)
    dest_resolved = dest.resolve()
    if dest_resolved == root_resolved or not dest_resolved.is_relative_to(root_resolved):
        raise ValueError(
            f"Unsafe OSF destination path {parts!r} escapes {root_resolved}."
        )
    return dest


def _with_page_size(url: str, page_size: int = _PAGE_SIZE) -> str:
    """Append ``page[size]`` query parameter if not already present."""
    if "page[size]=" in url:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}page[size]={page_size}"


def _subject_sort_key(label: str) -> tuple[int, int, str]:
    """Sort numeric BIDS subject labels numerically, then lexicographically."""
    if label.isdigit():
        return (0, int(label), label)
    return (1, 0, label)


class OsfDataset(BaseBIDSDataset):
    """Generic BIDS dataset hosted on the Open Science Framework (OSF).

    Downloads BIDS root metadata files and only the requested subject's
    ``sub-<label>/`` subtree lazily using the public OSF REST v2 API.

    Parameters
    ----------
    project_id : str
        OSF project (node) identifier (e.g. ``"abcde"``) or OSF project URL
        (e.g. ``"https://osf.io/abcde/"``).
    subjects : sequence of int or str | None
        List of subjects in the dataset. If ``None``, subjects are discovered
        lazily from the ``sub-*`` folders at the BIDS root on OSF.
    sessions_per_subject : int
        Number of sessions per subject (minimum if varying). Defaults to ``1``.
    events : dict of str to int or list of int
        Mapping of event names in ``events.tsv`` to integer event codes.
    code : str | None
        Unique Camel-KebabCase identifier for the dataset. If ``None``,
        defaults to ``f"OsfDataset-{project_id.lower()}"``.
    interval : sequence of float
        Trial interval ``[tmin, tmax]`` in seconds.
    paradigm : str
        MOABB paradigm name (e.g. ``"imagery"``, ``"p300"``, ``"ssvep"``).
    doi : str | None
        Optional DOI for the dataset.
    storage_provider : str
        OSF storage provider name. Defaults to ``"osfstorage"``.
    root_path : str
        Optional relative subfolder inside OSF storage when the BIDS root is
        nested (e.g. ``"bids_data"``). Defaults to ``""`` (storage root).
    read_extra_params : dict[str, Any] | None
        Additional ``extra_params`` forwarded to :func:`mne_bids.read_raw_bids`.
    path_search_params : dict[str, Any] | None
        Additional kwargs forwarded to :func:`mne_bids.find_matching_paths`.
    timeout : float | None
        HTTP request timeout in seconds. Defaults to ``30``.
    unit_factor : float
        Factor to convert units to microvolts. Defaults to ``1e6``.
    selected_subjects : sequence of int or str | None
        Optional subset of subjects to expose in ``subject_list``.
    selected_sessions : sequence of int or str | None
        Optional subset of sessions to load.
    return_all_modalities : bool | dict
        Controls which channel modalities are retained. Defaults to ``False``.
    """

    def __init__(
        self,
        project_id: str,
        subjects: Sequence[int | str] | None = None,
        sessions_per_subject: int = 1,
        events: dict[str, int | list[int]] | None = None,
        code: str | None = None,
        interval: Sequence[float] | None = None,
        paradigm: str | None = None,
        doi: str | None = None,
        *,
        storage_provider: str = "osfstorage",
        root_path: str = "",
        read_extra_params: dict[str, Any] | None = None,
        path_search_params: dict[str, Any] | None = None,
        timeout: float | None = 30,
        unit_factor: float = 1e6,
        selected_subjects: Sequence[int | str] | None = None,
        selected_sessions: Sequence[int | str] | None = None,
        return_all_modalities: bool | dict[str, bool] = False,
    ):
        self.project_id = _normalize_project_id(project_id)
        self.storage_provider = _normalize_storage_provider(storage_provider)
        self._root_path_parts = _normalize_root_path(root_path)
        self.root_path = "/".join(self._root_path_parts)
        self.read_extra_params = read_extra_params
        self.path_search_params = path_search_params

        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise ValueError(
                f"timeout must be a positive number or None, got {timeout!r}."
            )
        self.timeout = timeout

        if (
            isinstance(sessions_per_subject, bool)
            or not isinstance(sessions_per_subject, int)
            or sessions_per_subject < 1
        ):
            raise ValueError(
                "sessions_per_subject must be a positive integer, "
                f"got {sessions_per_subject!r}."
            )
        if events is None:
            raise ValueError("events must be provided.")
        if interval is None:
            raise ValueError("interval must be provided.")
        if paradigm is None:
            raise ValueError("paradigm must be provided.")

        self._bids_root_entries: list[_OsfEntry] | None = None
        self._folder_cache: dict[str, list[_OsfEntry]] = {}
        self._subject_labels: dict[int | str, str] = {}

        if subjects is None:
            subjects = self._discover_subjects()
        else:
            subjects = list(subjects)
            if not subjects:
                raise ValueError("subjects must not be empty.")

        if code is None:
            code = f"OsfDataset-{self.project_id.lower()}"

        super().__init__(
            subjects=subjects,
            sessions_per_subject=sessions_per_subject,
            events=events,
            code=code,
            interval=interval,
            paradigm=paradigm,
            doi=doi,
            unit_factor=unit_factor,
            selected_subjects=selected_subjects,
            selected_sessions=selected_sessions,
            return_all_modalities=return_all_modalities,
        )

    def _make_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.setdefault("User-Agent", get_user_agent())
        return session

    def _storage_root_url(self) -> str:
        return f"{_OSF_API_BASE}/nodes/{self.project_id}/files/{self.storage_provider}/"

    def _list_folder(
        self, session: requests.Session, folder_url: str, *, force_update: bool = False
    ) -> list[_OsfEntry]:
        """List immediate children of an OSF folder URL across all pages."""
        if not force_update and folder_url in self._folder_cache:
            return self._folder_cache[folder_url]

        entries: list[_OsfEntry] = []
        next_url: str | None = _with_page_size(folder_url)
        visited_pages: set[str] = set()

        while next_url:
            if next_url in visited_pages:
                raise RuntimeError(
                    f"Detected pagination loop while listing OSF folder {folder_url}."
                )
            visited_pages.add(next_url)

            try:
                resp = session.get(next_url, timeout=self.timeout)
                resp.raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(
                    f"Failed to list OSF folder {next_url}: {exc}"
                ) from exc

            try:
                payload = resp.json()
            except ValueError as exc:
                raise RuntimeError(
                    f"Invalid JSON response from OSF API for {next_url}: {exc}"
                ) from exc

            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise RuntimeError(
                    f"Unexpected OSF API response structure for {next_url}."
                )

            for item in payload["data"]:
                if not isinstance(item, dict):
                    continue
                attrs = item.get("attributes") or {}
                kind = attrs.get("kind")
                if kind not in ("file", "folder"):
                    continue
                name = _validate_remote_name(attrs.get("name"))
                if kind == "file":
                    download_url = (item.get("links") or {}).get("download")
                    entries.append(
                        _OsfEntry(name=name, kind="file", download_url=download_url)
                    )
                else:
                    children_url = (
                        ((item.get("relationships") or {}).get("files") or {})
                        .get("links", {})
                        .get("related", {})
                        .get("href")
                    )
                    entries.append(
                        _OsfEntry(name=name, kind="folder", children_url=children_url)
                    )

            next_url = (payload.get("links") or {}).get("next")

        self._folder_cache[folder_url] = entries
        return entries

    def _get_bids_root_entries(
        self, session: requests.Session, *, force_update: bool = False
    ) -> list[_OsfEntry]:
        """Resolve ``root_path`` lazily and return the BIDS root folder entries."""
        if force_update:
            self._bids_root_entries = None
            self._folder_cache.clear()
        elif self._bids_root_entries is not None:
            return self._bids_root_entries

        current_url = self._storage_root_url()
        entries = self._list_folder(session, current_url, force_update=force_update)

        for idx, segment in enumerate(self._root_path_parts):
            match = next(
                (e for e in entries if e.kind == "folder" and e.name == segment), None
            )
            if match is None:
                traversed = "/".join(self._root_path_parts[: idx + 1])
                raise ValueError(
                    f"OSF root_path {self.root_path!r} not found in project "
                    f"{self.project_id!r} (missing folder {traversed!r})."
                )
            if not match.children_url:
                raise RuntimeError(
                    f"OSF folder {match.name!r} in project {self.project_id!r} "
                    "is missing its listing link."
                )
            entries = self._list_folder(
                session, match.children_url, force_update=force_update
            )

        self._bids_root_entries = entries
        return entries

    def _discover_subjects(self) -> list[str]:
        """Discover BIDS subject labels from ``sub-*`` folders at the OSF BIDS root."""
        with self._make_session() as session:
            entries = self._get_bids_root_entries(session, force_update=False)

        labels = sorted(
            {
                entry.name[4:]
                for entry in entries
                if entry.kind == "folder"
                and entry.name.startswith("sub-")
                and len(entry.name) > 4
            },
            key=_subject_sort_key,
        )
        if not labels:
            location = (
                f"{self.project_id}/{self.root_path}"
                if self.root_path
                else self.project_id
            )
            raise ValueError(
                f"No BIDS subject folders ('sub-*') found in OSF project {location!r}."
            )
        for label in labels:
            self._subject_labels[label] = label
        return labels

    def _match_subject_folder(
        self, root_entries: list[_OsfEntry], subject: int | str
    ) -> _OsfEntry:
        """Match a MOABB subject ID to its ``sub-<label>`` folder in ``root_entries``."""
        folders = [e for e in root_entries if e.kind == "folder"]
        exact_name = f"sub-{subject}"
        for folder in folders:
            if folder.name == exact_name:
                return folder

        target_num: int | None = None
        if isinstance(subject, int) and not isinstance(subject, bool):
            target_num = subject
        elif isinstance(subject, str) and subject.isdigit():
            target_num = int(subject)

        if target_num is not None:
            matches = []
            for folder in folders:
                match = _NUMERIC_SUB_RE.fullmatch(folder.name)
                if match and int(match.group(1)) == target_num:
                    matches.append(folder)
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"Ambiguous BIDS subject folders for subject {subject!r} in OSF "
                    f"project {self.project_id!r}: {[m.name for m in matches]}."
                )

        available = sorted(f.name for f in folders if f.name.startswith("sub-"))
        raise ValueError(
            f"Subject {subject!r} not found in OSF project {self.project_id!r} "
            f"(available subject folders: {available})."
        )

    def _download_file(
        self,
        session: requests.Session,
        url: str | None,
        dest: Path,
        *,
        force_update: bool,
    ) -> bool:
        """Atomically stream a single file from OSF to ``dest``."""
        if dest.is_file() and not force_update:
            return False
        if not url:
            raise RuntimeError(
                f"OSF file entry for {dest.name!r} is missing its download URL."
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".part"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "wb") as handle:
                resp = session.get(url, stream=True, timeout=self.timeout)
                try:
                    resp.raise_for_status()
                    for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                        if chunk:
                            handle.write(chunk)
                finally:
                    close = getattr(resp, "close", None)
                    if callable(close):
                        close()
            os.replace(tmp_path, dest)
        except requests.RequestException as exc:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to download OSF file {url} to {dest}: {exc}"
            ) from exc
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return True

    def _download_folder_tree(
        self,
        session: requests.Session,
        folder_url: str,
        bids_root: Path,
        rel_parts: tuple[str, ...],
        *,
        force_update: bool,
        visited_folders: set[str],
    ) -> None:
        """Recursively download an OSF folder subtree into ``bids_root``."""
        if folder_url in visited_folders:
            raise RuntimeError(
                f"Detected folder cycle while walking OSF folder {folder_url}."
            )
        visited_folders.add(folder_url)

        entries = self._list_folder(session, folder_url, force_update=force_update)
        for entry in entries:
            if entry.kind == "file":
                dest = _safe_dest_path(bids_root, *rel_parts, entry.name)
                self._download_file(
                    session, entry.download_url, dest, force_update=force_update
                )
            elif entry.kind == "folder":
                if not entry.children_url:
                    raise RuntimeError(
                        f"OSF folder {entry.name!r} is missing its listing link."
                    )
                sub_parts = (*rel_parts, entry.name)
                _safe_dest_path(bids_root, *sub_parts)
                self._download_folder_tree(
                    session,
                    entry.children_url,
                    bids_root,
                    sub_parts,
                    force_update=force_update,
                    visited_folders=visited_folders,
                )

    def _local_bids_root(self, path: str | Path | None) -> Path:
        base = Path(get_dataset_path(self.code, path)) / f"MNE-{self.code.lower()}-data"
        if self._root_path_parts:
            return base.joinpath(*self._root_path_parts)
        return base

    def _download_subject(self, subject, path, force_update, update_path, verbose) -> str:
        if subject not in self.subject_list:
            raise ValueError(
                f"Invalid subject {subject!r}. Valid subjects are: {self.subject_list}."
            )

        bids_root = self._local_bids_root(path)
        bids_root.mkdir(parents=True, exist_ok=True)

        with self._make_session() as session:
            root_entries = self._get_bids_root_entries(
                session, force_update=bool(force_update)
            )
            subject_entry = self._match_subject_folder(root_entries, subject)
            if not subject_entry.children_url:
                raise RuntimeError(
                    f"OSF subject folder {subject_entry.name!r} is missing its listing link."
                )

            bids_label = subject_entry.name.removeprefix("sub-")
            self._subject_labels[subject] = bids_label

            for entry in root_entries:
                if entry.kind == "file":
                    dest = _safe_dest_path(bids_root, entry.name)
                    self._download_file(
                        session, entry.download_url, dest, force_update=bool(force_update)
                    )

            self._download_folder_tree(
                session,
                subject_entry.children_url,
                bids_root,
                (subject_entry.name,),
                force_update=bool(force_update),
                visited_folders=set(),
            )

        return str(bids_root)

    def _get_path_search_params(self, subject):
        params = super()._get_path_search_params(subject)
        if subject is not None and subject in self._subject_labels:
            params["subjects"] = self._subject_labels[subject]
        if self.path_search_params:
            params.update(self.path_search_params)
        return params

    def _get_read_extra_params(self, subject):
        return self.read_extra_params
