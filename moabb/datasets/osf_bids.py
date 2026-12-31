"""Generic BIDS dataset loader for datasets hosted on OSF."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlparse

import requests

from moabb.datasets.base import BaseBIDSDataset
from moabb.datasets.download import get_dataset_path, get_user_agent


log = logging.getLogger(__name__)

_OSF_API_BASE = "https://api.osf.io/v2"
_OSF_API_HOST = "api.osf.io"
_OSF_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)*osf\.io$")
_OSF_HOSTS = frozenset({"osf.io", "www.osf.io"})
_OSF_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9]+$")
_STORAGE_PROVIDER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_NUMERIC_SUB_RE = re.compile(r"^sub-([0-9]+)$")
_CHUNK_SIZE = 65536
_PAGE_SIZE = 100


@dataclass(frozen=True)
class _OsfEntry:
    name: str
    kind: str
    download_url: str | None = None
    children_url: str | None = None


def _is_ascii_digits(value: str) -> bool:
    """Return True if ``value`` is a non-empty string of ASCII digits 0-9."""
    return bool(value) and value.isascii() and value.isdigit()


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


def _validate_remote_name(name: Any) -> str:
    """Reject empty, absolute, drive-prefixed, multi-segment, or traversal names."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid remote OSF entry name: {name!r}.")
    win_path = PureWindowsPath(name)
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or PurePosixPath(name).name != name
        or Path(name).is_absolute()
        or win_path.drive
        or win_path.root
        or win_path.name != name
    ):
        raise ValueError(f"Unsafe remote OSF entry name: {name!r}.")
    return name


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
        try:
            _validate_remote_name(part)
        except ValueError as exc:
            raise ValueError(f"Invalid OSF root_path {root_path!r}.") from exc
    return tuple(parts)


def _validate_osf_url(url: Any, *, api_only: bool = False) -> str:
    """Validate that a remote OSF URL uses HTTPS and an allowed OSF host."""
    if (
        not isinstance(url, str)
        or not url
        or "\\" in url
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url)
    ):
        raise ValueError(f"Invalid remote OSF URL: {url!r}.")
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Unsafe remote OSF URL {url!r}: invalid port.") from exc
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.netloc.lower() not in (host, f"{host}:443")
    ):
        raise ValueError(
            f"Unsafe remote OSF URL {url!r}: expected an https OSF URL without "
            "userinfo or non-443 port."
        )
    if api_only:
        if host != _OSF_API_HOST:
            raise ValueError(
                f"Unsafe OSF API URL {url!r}: expected host {_OSF_API_HOST!r}."
            )
    else:
        if not _OSF_HOST_RE.fullmatch(host):
            raise ValueError(
                f"Unsafe OSF download URL {url!r}: expected host on 'osf.io'."
            )
    return url


def _as_optional_dict(value: Any, *, field: str, url: str) -> dict[str, Any]:
    """Return ``value`` if dict, ``{}`` if None, else raise RuntimeError."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RuntimeError(
            f"Unexpected OSF API {field!r} value for {url}: "
            f"expected dict, got {type(value).__name__}."
        )
    return value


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
    """Sort ASCII-numeric BIDS subject labels numerically, then lexicographically."""
    if _is_ascii_digits(label):
        return (0, int(label), label)
    return (1, 0, label)


def _match_subject_folder_name(
    folder_names: Sequence[str], subject: int | str, project_id: str
) -> str | None:
    """Match a MOABB subject ID to a ``sub-<label>`` folder name, or None."""
    exact_name = f"sub-{subject}"
    for name in folder_names:
        if name == exact_name:
            return name

    target_num: int | None = None
    if isinstance(subject, int) and not isinstance(subject, bool):
        target_num = subject
    elif isinstance(subject, str) and _is_ascii_digits(subject):
        target_num = int(subject)

    if target_num is not None:
        matches = []
        for name in folder_names:
            match = _NUMERIC_SUB_RE.fullmatch(name)
            if match and int(match.group(1)) == target_num:
                matches.append(name)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous BIDS subject folders for subject {subject!r} in OSF "
                f"project {project_id!r}: {sorted(matches)}."
            )
    return None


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
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                f"timeout must be a finite positive number or None, got {timeout!r}."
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
            if isinstance(subjects, (str, bytes)):
                raise TypeError(
                    "subjects must be a sequence of subject identifiers, not "
                    f"{type(subjects).__name__}."
                )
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
        folder_url = _validate_osf_url(folder_url, api_only=True)
        if not force_update and folder_url in self._folder_cache:
            return self._folder_cache[folder_url]

        entries: list[_OsfEntry] = []
        next_url: str | None = _with_page_size(folder_url)
        visited_pages: set[str] = set()

        while next_url:
            next_url = _validate_osf_url(next_url, api_only=True)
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
                    raise RuntimeError(
                        f"Unexpected OSF API item for {next_url}: "
                        f"expected dict, got {type(item).__name__}."
                    )
                attrs = _as_optional_dict(
                    item.get("attributes"), field="attributes", url=next_url
                )
                kind = attrs.get("kind")
                if kind not in ("file", "folder"):
                    continue
                name = _validate_remote_name(attrs.get("name"))
                if kind == "file":
                    links = _as_optional_dict(
                        item.get("links"), field="links", url=next_url
                    )
                    raw_download_url = links.get("download")
                    download_url = (
                        _validate_osf_url(raw_download_url, api_only=False)
                        if raw_download_url is not None
                        else None
                    )
                    entries.append(
                        _OsfEntry(name=name, kind="file", download_url=download_url)
                    )
                else:
                    rels = _as_optional_dict(
                        item.get("relationships"), field="relationships", url=next_url
                    )
                    files_rel = _as_optional_dict(
                        rels.get("files"), field="relationships.files", url=next_url
                    )
                    files_links = _as_optional_dict(
                        files_rel.get("links"),
                        field="relationships.files.links",
                        url=next_url,
                    )
                    related = _as_optional_dict(
                        files_links.get("related"),
                        field="relationships.files.links.related",
                        url=next_url,
                    )
                    raw_children_url = related.get("href")
                    children_url = (
                        _validate_osf_url(raw_children_url, api_only=True)
                        if raw_children_url is not None
                        else None
                    )
                    entries.append(
                        _OsfEntry(name=name, kind="folder", children_url=children_url)
                    )

            page_links = _as_optional_dict(
                payload.get("links"), field="links", url=next_url
            )
            raw_next = page_links.get("next")
            if raw_next is None:
                next_url = None
            elif not isinstance(raw_next, str):
                raise RuntimeError(
                    f"Unexpected OSF API pagination 'next' value for {next_url}: "
                    f"expected str or None, got {type(raw_next).__name__}."
                )
            else:
                next_url = _validate_osf_url(raw_next, api_only=True)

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
        folders = {e.name: e for e in root_entries if e.kind == "folder"}
        matched_name = _match_subject_folder_name(list(folders), subject, self.project_id)
        if matched_name is not None:
            return folders[matched_name]

        available = sorted(name for name in folders if name.startswith("sub-"))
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
        url = _validate_osf_url(url, api_only=False)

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
        downloaded_rel_paths: list[tuple[str, ...]],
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
                file_parts = (*rel_parts, entry.name)
                dest = _safe_dest_path(bids_root, *file_parts)
                self._download_file(
                    session, entry.download_url, dest, force_update=force_update
                )
                downloaded_rel_paths.append(file_parts)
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
                    downloaded_rel_paths=downloaded_rel_paths,
                )

    def _local_storage_base(self, path: str | Path | None) -> Path:
        return Path(get_dataset_path(self.code, path)) / f"MNE-{self.code.lower()}-data"

    def _local_bids_root(self, path: str | Path | None) -> Path:
        base = self._local_storage_base(path)
        if self._root_path_parts:
            return _safe_dest_path(base, *self._root_path_parts)
        return base

    def _cache_state_path(self, path: str | Path | None) -> Path:
        base = self._local_storage_base(path)
        return base.parent / f".{base.name}.osf_state.json"

    def _cache_scope_key(self) -> str:
        return f"{self.project_id}:{self.storage_provider}:{self.root_path}"

    def _read_cache_state(self, state_path: Path) -> dict[str, Any]:
        if not state_path.is_file():
            return {}
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_subject_cache_state(
        self, state_path: Path, bids_label: str, rel_paths: Sequence[tuple[str, ...]]
    ) -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state = self._read_cache_state(state_path)
        scopes = state.get("scopes")
        if not isinstance(scopes, dict):
            scopes = {}
        scope = scopes.get(self._cache_scope_key())
        if not isinstance(scope, dict):
            scope = {}
        scope[bids_label] = [list(parts) for parts in rel_paths]
        scopes[self._cache_scope_key()] = scope
        payload = {"scopes": scopes}

        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=state_path.parent, prefix=f".{state_path.name}.", suffix=".part"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(tmp_path, state_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_local_subject_label(
        self, bids_root: Path, subject: int | str
    ) -> str | None:
        if not bids_root.is_dir():
            return None
        folder_names = [
            entry.name
            for entry in bids_root.iterdir()
            if entry.is_dir() and entry.name.startswith("sub-")
        ]
        matched = _match_subject_folder_name(folder_names, subject, self.project_id)
        return matched.removeprefix("sub-") if matched is not None else None

    def _is_subject_cached_locally(
        self, bids_root: Path, state_path: Path, subject: int | str
    ) -> str | None:
        """Return BIDS label if subject was completely downloaded and files exist."""
        bids_label = self._resolve_local_subject_label(bids_root, subject)
        if bids_label is None:
            return None
        state = self._read_cache_state(state_path)
        scopes = state.get("scopes")
        if not isinstance(scopes, dict):
            return None
        scope = scopes.get(self._cache_scope_key())
        if not isinstance(scope, dict):
            return None
        recorded = scope.get(bids_label)
        if not isinstance(recorded, list) or not recorded:
            return None
        for parts in recorded:
            if not isinstance(parts, list) or not parts:
                return None
            try:
                dest = _safe_dest_path(bids_root, *parts)
            except ValueError:
                return None
            if not dest.is_file():
                return None
        return bids_label

    def _download_subject(self, subject, path, force_update, update_path, verbose) -> str:
        if subject not in self.subject_list:
            raise ValueError(
                f"Invalid subject {subject!r}. Valid subjects are: {self.subject_list}."
            )

        bids_root = self._local_bids_root(path)
        state_path = self._cache_state_path(path)

        if not force_update:
            cached_label = self._is_subject_cached_locally(bids_root, state_path, subject)
            if cached_label is not None:
                self._subject_labels[subject] = cached_label
                return str(bids_root)

        bids_root.mkdir(parents=True, exist_ok=True)
        downloaded_rel_paths: list[tuple[str, ...]] = []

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
                    file_parts = (entry.name,)
                    dest = _safe_dest_path(bids_root, *file_parts)
                    self._download_file(
                        session, entry.download_url, dest, force_update=bool(force_update)
                    )
                    downloaded_rel_paths.append(file_parts)

            self._download_folder_tree(
                session,
                subject_entry.children_url,
                bids_root,
                (subject_entry.name,),
                force_update=bool(force_update),
                visited_folders=set(),
                downloaded_rel_paths=downloaded_rel_paths,
            )

        self._write_subject_cache_state(state_path, bids_label, downloaded_rel_paths)
        return str(bids_root)

    def _get_path_search_params(self, subject):
        params = super()._get_path_search_params(subject)
        if subject is not None:
            label = self._subject_labels.get(subject)
            if label is None:
                label = self._resolve_local_subject_label(
                    self._local_bids_root(None), subject
                )
                if label is not None:
                    self._subject_labels[subject] = label
            if label is not None:
                params["subjects"] = label
        if self.path_search_params:
            params.update(self.path_search_params)
        return params

    def _get_read_extra_params(self, subject):
        return self.read_extra_params
