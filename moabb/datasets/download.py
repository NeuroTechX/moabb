# Author: Alexandre Barachant <alexandre.barachant@gmail.com>
#         Sylvain Chevallier <sylvain.chevallier@uvsq.fr>
#         Bruno Aristimunha <b.aristimunha@gmail.com>
# License: BSD Style.

import contextlib
import contextvars
import fnmatch
import functools
import glob as glob_module
import json
import logging
import numbers
import os
import os.path as osp
import re
import shutil
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import pandas as pd
import requests
from mne import get_config, set_config
from mne.utils import _url_to_local_path, verbose, warn
from pooch import file_hash as file_hash
from pooch import retrieve
from pooch.downloaders import choose_downloader
from pooch.hashes import hash_matches
from pooch.utils import unique_file_name
from requests.exceptions import HTTPError


logger = logging.getLogger(__name__)


def _nemar_deps():
    g = globals()
    if "nemar" not in g or "NemarError" not in g:
        import nemar as _nemar
        from httpx import TransportError as _TransportError
        from nemar.errors import NemarError as _NemarError
        from nemar.errors import SelectionError as _SelectionError

        g.setdefault("nemar", _nemar)
        g.setdefault("NemarError", _NemarError)
        g.setdefault("SelectionError", _SelectionError)
        g.setdefault("TransportError", _TransportError)
    return g["nemar"], g["NemarError"], g["SelectionError"], g["TransportError"]


def __getattr__(name):
    if name in ("nemar", "NemarError", "SelectionError", "TransportError"):
        _nemar_deps()
        return globals()[name]
    if name == "_get_path":
        from mne.datasets.utils import _get_path as _mne_get_path

        globals()["_get_path"] = _mne_get_path
        return _mne_get_path
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Local directory mirroring the upstream files of the dataset whose loader is
#: currently executing (its NEMAR sourcedata store), or None. Set by
#: ``BaseDataset`` around ``_get_single_subject_data`` so the URL downloaders
#: below can serve prefetched files without threading a parameter through
#: every dataset's ``data_path``.
_ACTIVE_STORE = contextvars.ContextVar("moabb_active_sourcedata_store", default=None)


@contextlib.contextmanager
def active_sourcedata_store(store):
    """Declare the local store that mirrors upstream files for these downloads."""
    token = _ACTIVE_STORE.set(store)
    try:
        yield
    finally:
        _ACTIVE_STORE.reset(token)


def nemar_store(dataset_code, nemar_id, path=None):
    """The on-disk root of a NEMAR deposit -- shared by its writer and readers."""
    return Path(get_dataset_path(dataset_code, path)) / "NEMAR" / nemar_id


def _store_lookup(url, fname=None):
    """Serve ``url``'s file from the active local store, if present.

    The store keeps the upstream relative layout, so the file is probed by the
    trailing segments of the URL path, longest tail first. An explicit
    ``fname`` is probed first, but the URL tails remain fallbacks: a caller's
    ``fname`` names the *destination* (e.g. Lee2024 prefixes the experiment
    directory and zero-pads subject 8), while the store keeps the upstream
    names, so the two can legitimately differ. A tail of two or more segments
    whose file name has no extension also matches a single stored file that
    adds one: deposits keep some extension-less downloads under their content
    type (Mendeley's ``<uuid>/file_downloaded`` as ``file_downloaded.xdf``).
    A miss returns None and the caller downloads.
    """
    store = _ACTIVE_STORE.get()
    if store is None:
        return None
    url_parts = PurePosixPath(urlparse(url).path.lstrip("/")).parts
    tails = [url_parts[i:] for i in range(len(url_parts))]
    if fname is not None:
        tails.insert(0, PurePosixPath(fname).parts)
    for tail in tails:
        if not tail or ".." in tail or Path(*tail).anchor:
            continue
        candidate = Path(store).joinpath(*tail)
        if not candidate.is_file() and len(tail) > 1 and not candidate.suffix:
            variants = (
                [
                    path
                    for path in candidate.parent.glob(
                        glob_module.escape(candidate.name) + ".*"
                    )
                    if path.is_file()
                ]
                if candidate.parent.is_dir()
                else []
            )
            if len(variants) == 1:
                candidate = variants[0]
        if candidate.is_file():
            logger.info(
                "Filling %s from the local NEMAR store instead of downloading %s.",
                candidate.name,
                url,
            )
            return str(candidate)
    return None


class NemarDownloadError(RuntimeError):
    """Raised when a NEMAR download cannot be completed."""


class NemarSelectionError(NemarDownloadError):
    """Raised when a NEMAR BIDS filter matches no files in the deposit."""


def _is_nemar_selection_error(exc):
    """Whether ``exc`` represents an unmatched BIDS selection in NEMAR."""
    if isinstance(exc, NemarSelectionError):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is None:
        return False
    _nemar_mod, _NemarError, SelectionError, _TransportError = _nemar_deps()
    return isinstance(cause, SelectionError)


class DatasetDownloadError(RuntimeError):
    """Raised when a download completed but did not deliver the dataset's data.

    Distinct from a transport error: the request succeeded. Repositories
    increasingly answer a missing file with HTTP 200 and an HTML page, which a
    status-code check accepts and caches under the requested name. Callers that
    sweep many datasets need to tell "this upstream is unavailable, skip it"
    apart from "moabb has a bug", and a bare RuntimeError is indistinguishable
    from the ones raised for a missing unrar binary or an absent XDF stream.
    """


@functools.lru_cache(maxsize=1)
def get_user_agent():
    """Return a user agent string for outbound requests."""
    try:
        from importlib import metadata

        version = metadata.version("moabb")
        return f"moabb/{version} (https://github.com/NeuroTechX/moabb)"
    except Exception:
        return "moabb (https://github.com/NeuroTechX/moabb)"


def _set_user_agent(downloader):
    headers = downloader.kwargs.setdefault("headers", {})
    headers.setdefault("User-Agent", get_user_agent())


#: HTTPS mirror of PhysioNet's ``/files/`` tree on the AWS Open Data
#: registry. Verified byte-identical for ``eegmmidb`` and ``bigp3bci``
#: (spot-checked EDFs plus ``.event``/``SHA256SUMS.txt`` probes, Oct 2026).
#: ``s3://physionet-open/...`` and this HTTPS endpoint serve the same
#: objects; HTTPS is used because pooch only speaks http(s)/ftp/sftp/doi.
PHYSIONET_S3_MIRROR_BASE = "https://physionet-open.s3.amazonaws.com"
_PHYSIONET_UPSTREAM_PREFIX = "https://physionet.org/files/"


def _s3_mirror_enabled() -> bool:
    """Whether the PhysioNet S3 HTTPS mirror may be tried first.

    Enabled by default; set ``MOABB_S3_MIRROR=0`` (or ``false``/``off``/
    ``disabled``) to force direct upstream downloads.
    """
    return os.environ.get("MOABB_S3_MIRROR", "1").lower() not in (
        "0",
        "false",
        "off",
        "no",
        "disabled",
    )


def physionet_s3_mirror(url: str) -> str | None:
    """Return the AWS Open Data HTTPS mirror for a PhysioNet ``/files/`` URL.

    Only rewrites the ``https://physionet.org/files/<dataset>/...`` tree,
    which the ``physionet-open`` bucket mirrors 1:1. Returns ``None`` for
    any other URL (including ``archive.physionet.org``), so callers can
    fall back to the upstream host untouched.
    """
    if not isinstance(url, str):
        return None
    if not url.startswith(_PHYSIONET_UPSTREAM_PREFIX):
        return None
    rest = url[len(_PHYSIONET_UPSTREAM_PREFIX) :]
    if not rest or ".." in rest.split("/"):
        return None
    return PHYSIONET_S3_MIRROR_BASE + "/" + rest


# Set after the first mirror failure in this process: later files go straight
# upstream instead of paying one timeout and one warning per file.
_S3_MIRROR_FAILED = False


def _retrieve_with_physionet_fallback(
    url, *, fname, path, known_hash=None, progressbar=True, downloader=None
):
    """Retrieve ``url`` preferring the PhysioNet S3 mirror on failure-prone hosts.

    The destination is always ``path/fname`` (derived from the upstream URL
    by the caller), so a mirror hit lands exactly where the loader expects
    and pooch skips re-download afterwards. On any mirror transport failure
    this warns, retries the upstream URL and skips the mirror for the rest
    of the process; the upstream error (if it also fails) is the one raised.
    """
    global _S3_MIRROR_FAILED
    use_mirror = _s3_mirror_enabled() and not _S3_MIRROR_FAILED
    mirror = physionet_s3_mirror(url) if use_mirror else None
    if mirror is not None:
        # TLS verification stays on: the ``verify=False`` workaround the
        # callers apply is for upstream hosts with broken chains, not AWS.
        mirror_downloader = choose_downloader(mirror, progressbar=progressbar)
        _set_user_agent(mirror_downloader)
        try:
            return retrieve(
                mirror,
                known_hash,
                fname=fname,
                path=path,
                progressbar=progressbar,
                downloader=mirror_downloader,
            )
        except Exception as exc:
            _S3_MIRROR_FAILED = True
            # warnings.warn, not mne.utils.warn: the latter is silent when the
            # MNE log level is above WARNING, and users should see the fallback.
            warnings.warn(
                f"S3 mirror download failed for {mirror} ({exc!r}); "
                f"falling back to upstream {url} for this and later files. "
                "Set MOABB_S3_MIRROR=0 to skip the mirror.",
                RuntimeWarning,
                stacklevel=2,
            )
    return retrieve(
        url,
        known_hash,
        fname=fname,
        path=path,
        progressbar=progressbar,
        downloader=downloader,
    )


def _sanitize_path(path: Path) -> Path:
    path = Path(path)
    table = {ord(c): "-" for c in '~:*?"<>|'}

    if path.anchor:
        return Path(path.anchor, *(part.translate(table) for part in path.parts[1:]))

    return Path(*(part.translate(table) for part in path.parts))


def _normalize_destination(url: str, root: Path) -> Path:
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc == "zenodo.org":
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 4 and parts[0] in {"record", "records"} and parts[2] == "files":
            record_id = parts[1]
            fname = parts[-1]
            return root / "zenodo" / record_id / fname
        if len(parts) >= 5 and parts[0] == "api" and parts[1] == "records":
            record_id = parts[2]
            fname = parts[-1]
            return root / "zenodo" / record_id / fname
    return Path(_url_to_local_path(url, root))


_MNE_CONFIG_CACHE = (None, None, {})


def _fast_get_mne_config(key):
    """Read MNE config key from os.environ or mtime-cached mne-python.json."""
    global _MNE_CONFIG_CACHE
    if key in os.environ:
        return os.environ[key]
    try:
        from mne.utils.config import get_config_path

        cfg_path = get_config_path()
        st = os.stat(cfg_path)
        cache_key = (cfg_path, st.st_mtime_ns, st.st_size)
        if _MNE_CONFIG_CACHE[:2] != cache_key[:2] or _MNE_CONFIG_CACHE[1] != cache_key:
            with open(cfg_path, encoding="utf-8") as f:
                _MNE_CONFIG_CACHE = (cfg_path, cache_key, json.load(f))
        return _MNE_CONFIG_CACHE[2].get(key)
    except Exception:
        return get_config(key)


def get_dataset_path(sign, path):
    """Returns the dataset path allowing for changes in MNE_DATA config.

    Parameters
    ----------
    sign : str
        Signifier of dataset
    path : None | str
        Location of where to look for the data storing location.
        If None, the environment variable or config parameter
        ``MNE_DATASETS_(signifier)_PATH`` is used. If it doesn't exist, the
        "~/mne_data" directory is used. If the dataset
        is not found under the given path, the data
        will be automatically downloaded to the specified folder.

    Returns
    -------
        path : None | str
        Location of where to look for the data storing location
    """
    sign = sign.upper()
    key = f"MNE_DATASETS_{sign}_PATH"
    get_path_fn = globals().get("_get_path")
    if get_path_fn is None:
        from mne.datasets.utils import _get_path as get_path_fn

        globals()["_get_path"] = get_path_fn
    if path is not None:
        return get_path_fn(path, key, sign)

    resolved = _fast_get_mne_config(key) or _fast_get_mne_config("MNE_DATA")
    if resolved is None:
        path_def = Path.home() / "mne_data"
        logger.info(
            "MNE_DATA is not already configured. It will be set to "
            "default location in the home directory - "
            + str(path_def)
            + "\nAll datasets will be downloaded to this location, if anything is "
            "already downloaded, please move manually to this location"
        )
        if not path_def.is_dir():
            path_def.mkdir(parents=True)
        resolved = str(path_def)
        set_config("MNE_DATA", resolved)
    return get_path_fn(resolved, key, sign)


@verbose
def data_path(url, sign, path=None, force_update=False, update_path=True, verbose=None):
    """Get path to local copy of given dataset URL. **Deprecated**

    This is a low-level function useful for getting a local copy of a
    remote dataset. It is deprecated in favor of data_dl.

    Parameters
    ----------
    url : str
        Path to remote location of data
    sign : str
        Signifier of dataset
    path : None | str
        Location of where to look for the data storing location.
        If None, the environment variable or config parameter
        ``MNE_DATASETS_(signifier)_PATH`` is used. If it doesn't exist, the
        "~/mne_data" directory is used. If the dataset
        is not found under the given path, the data
        will be automatically downloaded to the specified folder.
    force_update : bool
        Force update of the dataset even if a local copy exists.
    update_path : bool | None, **Deprecated**
        Unused, kept for compatibility purpose.
    verbose : bool, str, int, or None
        If not None, override default verbose level (see :func:`mne.verbose`).

    Returns
    -------
    path : list of str
        Local path to the given data file. This path is contained inside a list
        of length one, for compatibility.
    """  # noqa: E501
    path = get_dataset_path(sign, path)
    key_dest = "MNE-{:s}-data".format(sign.lower())
    destination = _url_to_local_path(url, osp.join(path, key_dest))
    # retrieve() below treats `destination` as a directory and stores the file
    # inside it under pooch's unique name; several loaders then listdir() that
    # directory. Fill the store copy at the same wrapped path -- a plain file
    # at `destination` would shadow the directory and break those loaders.
    wrapped = osp.join(destination, unique_file_name(url))
    if not force_update and not osp.isfile(wrapped):
        mirror = _store_lookup(url)
        if mirror is not None:
            os.makedirs(destination, exist_ok=True)
            try:
                os.link(mirror, wrapped)
            except OSError:
                shutil.copy2(mirror, wrapped)
    # Fetch the file
    if not osp.isfile(destination) or force_update:
        if osp.isfile(destination):
            os.remove(destination)
        if not osp.isdir(osp.dirname(destination)):
            os.makedirs(osp.dirname(destination))
        retrieve(url, None, path=destination)
    return destination


@verbose
def data_dl(
    url, sign, path=None, force_update=False, verbose=None, fname=None, *, known_hash=None
):
    """Download file from url to specified path.

    This function should replace data_path as the MNE will not support the download
    of dataset anymore. This version is using Pooch.

    Parameters
    ----------
    url : str
        Path to remote location of data
    sign : str
        Signifier of dataset
    path : None | str
        Location of where to look for the data storing location.
        If None, the environment variable or config parameter
        ``MNE_DATASETS_(signifier)_PATH`` is used. If it doesn't exist, the
        "~/mne_data" directory is used. If the dataset
        is not found under the given path, the data
        will be automatically downloaded to the specified folder.
    force_update : bool
        Force update of the dataset even if a local copy exists.
    verbose : bool, str, int, or None
        If not None, override default verbose level (see :func:`mne.verbose`).
    fname : None | str
        Name to store the file under, relative to the dataset directory. By
        default the name is derived from ``url``, which assumes the URL ends in
        the filename. Pass this for APIs whose download URLs do not: DSpace
        serves every bitstream from ``.../bitstreams/<uuid>/content``, so
        URL-derived naming would store each one as ``content``.
    known_hash : str | None
        Published checksum for Pooch to verify on downloads and cache hits.
        Defaults to SHA-256 unless prefixed with an algorithm, e.g. ``md5:``.

    Returns
    -------
    path : str
        Absolute path to the local data file.
    """
    path = Path(get_dataset_path(sign, path))
    key_dest = "MNE-{:s}-data".format(sign.lower())
    root = path / key_dest
    if fname is not None:
        destination = _sanitize_path(root / fname)
    else:
        destination = _sanitize_path(_normalize_destination(url, root))
        # Raw (unsanitized) on purpose: this lookup exists to FIND
        # pre-sanitization files -- e.g. the literal '~bci' components
        # mirrored from https://lampx.tugraz.at/~bci/... URLs -- and
        # migrate them to the sanitized destination below.
        legacy_destination = Path(_url_to_local_path(url, root))
        if legacy_destination.exists() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                legacy_destination.replace(destination)
            except OSError:
                destination = legacy_destination

    # Fill a missing destination from the governed NEMAR store instead of the
    # network. Hardlinked so datasets that move their files cannot gut the
    # store; the normal flow below then validates and returns the destination.
    if not force_update and not destination.is_file():
        mirror = _store_lookup(url, fname=fname)
        if mirror is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(mirror, destination)
            except OSError:
                shutil.copy2(mirror, destination)

    downloader = choose_downloader(url, progressbar=True)
    if type(downloader).__name__ in ["HTTPDownloader", "DOIDownloader"]:
        downloader.kwargs.setdefault("verify", False)
    _set_user_agent(downloader)

    cached = destination.is_file()
    if not cached:
        destination.parent.mkdir(parents=True, exist_ok=True)
    elif not force_update:
        if known_hash is None or hash_matches(destination, known_hash):
            return str(destination.parent.resolve() / destination.name)
        force_update = True
    fetch = functools.partial(
        _retrieve_with_physionet_fallback,
        url,
        fname=destination.name,
        known_hash=known_hash,
        progressbar=True,
        downloader=downloader,
    )
    if force_update and cached:
        # Pooch's move may copy through a hard link on Windows. Replace the entry.
        parent = destination.parent.resolve()
        with TemporaryDirectory(dir=parent) as staging:
            refreshed = Path(fetch(path=staging))
            return str(refreshed.replace(parent / destination.name))
    return fetch(path=str(destination.parent))


def data_dl_destination(url, sign, path=None, fname=None):
    """Where :func:`data_dl` stores ``url``, computed without any network.

    Lets a loader locate the directory an archive extracts into before deciding
    whether the archive has to be downloaded at all.
    """
    root = Path(get_dataset_path(sign, path)) / "MNE-{:s}-data".format(sign.lower())
    if fname is not None:
        return _sanitize_path(root / fname)
    return _sanitize_path(_normalize_destination(url, root))


def fill_from_store(base_dir, files):
    """Place archive members from the active NEMAR store; True if all are there.

    NEMAR deposits mirror an archive's *extracted* members, not the archive, so
    a URL lookup for the archive (see :func:`data_dl`) never matches. A loader
    about to download an archive only to extract ``files`` below ``base_dir``
    asks here first: each file is looked up in the store under its path
    relative to ``base_dir`` -- the layout the deposit was taken from.

    All or nothing: files are linked only when the store (or the cache) holds
    every one of them, so a partial deposit never leaves a half-extracted tree
    that the loader would mistake for a complete one, and an archive extracted
    later never writes through a link into the store.

    Parameters
    ----------
    base_dir : str | pathlib.Path
        Directory the archive extracts into.
    files : list of str | pathlib.Path
        Absolute paths, below ``base_dir``, of the members the loader reads.

    Returns
    -------
    bool
        True when every file exists afterwards.
    """
    base_dir = Path(base_dir)
    store = _ACTIVE_STORE.get()
    pending = []
    for target in map(Path, files):
        if target.is_file():
            continue
        if store is None:
            return False
        try:
            member = target.relative_to(base_dir)
        except ValueError:
            return False
        source = Path(store, *PurePosixPath(member.as_posix()).parts)
        if not source.is_file():
            return False
        pending.append((source, target))
    for source, target in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    if pending:
        logger.info(
            "Filled %d archive member(s) in %s from the local NEMAR store.",
            len(pending),
            base_dir,
        )
    return True


def fill_tree_from_store(base_dir, member_dir):
    """Place a whole extracted directory from the active NEMAR store.

    :func:`fill_from_store` for loaders that read every file an archive
    extracts below one directory (e.g. one per subject) instead of a fixed
    list: the members are the files the store holds below ``member_dir``.
    Recordings whose headers name files the store lacks (a BrainVision
    ``.vhdr`` without its ``.eeg``/``.vmrk``, an EEGLAB ``.set`` without its
    ``.fdt``) mean the directory is incomplete, and nothing is placed.

    Parameters
    ----------
    base_dir : str | pathlib.Path
        Directory the archive extracts into.
    member_dir : str
        The directory, relative to ``base_dir``, the loader reads.

    Returns
    -------
    bool
        True when ``base_dir / member_dir`` holds every file the store has
        there afterwards; False without an active store or when the store
        does not hold a complete copy of the directory.
    """
    store = _ACTIVE_STORE.get()
    if store is None:
        return False
    store = Path(store)
    source_dir = store.joinpath(*PurePosixPath(Path(member_dir).as_posix()).parts)
    if not source_dir.is_dir():
        return False
    names = sorted(
        path.relative_to(store).as_posix()
        for path in source_dir.rglob("*")
        if path.is_file()
    )
    if not names or _missing_companions(store, names):
        return False
    return fill_from_store(base_dir, [Path(base_dir, name) for name in names])


def active_store():
    """The active local sourcedata store root, or None."""
    store = _ACTIVE_STORE.get()
    return Path(store) if store is not None else None


def store_glob(pattern):
    """Names in the active NEMAR store matching ``pattern``, relative to its root.

    For loaders that locate a member by pattern rather than by a fixed name
    (e.g. a subject directory named after its unknown recording date), before
    handing the match to :func:`fill_tree_from_store`. Empty without an active
    store.
    """
    store = _ACTIVE_STORE.get()
    if store is None:
        return []
    store = Path(store)
    return sorted(path.relative_to(store).as_posix() for path in store.glob(pattern))


def _incompatible_nemar_description(dd_path, nemar_id):
    """Whether an existing ``dataset_description.json`` would trigger LocalTargetError.

    Some OpenNeuro mirrors on NEMAR (``on*``) ship or synthesize a sidecar
    whose ``DatasetDOI`` uses the OpenNeuro DOI form rather than
    ``10.82901/nemar.<nemar_id>`` or omits ``Version``, causing ``nemar.download``
    to reject its own target directory on subsequent calls.
    """
    if not dd_path.is_file():
        return False
    try:
        payload = json.loads(dd_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return True
    if not isinstance(payload, dict):
        return True
    doi = str(payload.get("DatasetDOI", "")).strip().removeprefix("doi:")
    if not doi.startswith(f"10.82901/nemar.{nemar_id}"):
        return True
    version = payload.get("Version")
    return not isinstance(version, str) or not version.strip()


_EEG_RECORDING_EXTENSIONS = frozenset(
    {".vhdr", ".edf", ".bdf", ".set", ".fif", ".fif.gz"}
)
_COMPOUND_EXTENSIONS = (".nii.gz", ".tsv.gz", ".fif.gz")
_BIDS_SCOPES = frozenset({"raw", "derivatives", "sourcedata", "stimuli", "code"})
_BIDS_ENTITY_KEY_ALIASES = {"subject": "sub", "session": "ses", "acquisition": "acq"}
_KNOWN_BIDS_FILTER_KEYS = frozenset(
    {
        "subject",
        "sub",
        "session",
        "ses",
        "task",
        "run",
        "acquisition",
        "acq",
        "datatype",
        "suffix",
        "extension",
        "scope",
        "pipeline",
        "entity",
        "include",
        "exclude",
    }
)


def _normalize_bids_entity_values(values, prefix, *, name):
    """Normalize BIDS entity filter value(s) (str, int, or iterable) for NEMAR."""
    if values is None:
        return None
    if isinstance(values, (bool, bytes, bytearray)):
        raise TypeError(
            f"{name} must be a string, int, or iterable of them, "
            f"got {type(values).__name__}."
        )
    if isinstance(values, (str, numbers.Integral)):
        raw = [values]
        scalar = True
    elif isinstance(values, Iterable):
        raw = list(values)
        scalar = False
    else:
        raise TypeError(
            f"{name} must be a string, int, or iterable of them, "
            f"got {type(values).__name__}."
        )
    if not raw:
        raise ValueError(f"{name} filter must not be empty.")
    entity_prefix = f"{prefix}-"
    normalized = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (str, numbers.Integral)):
            raise TypeError(
                f"{name} entries must be str or int, got {type(item).__name__}: {item!r}."
            )
        label = str(item).strip()
        if label.startswith(entity_prefix):
            label = label[len(entity_prefix) :].strip()
        if not label:
            raise ValueError(f"Invalid empty {name} value: {item!r}.")
        normalized.append(label)
    deduped = list(dict.fromkeys(normalized))
    return deduped[0] if scalar else deduped


def _merge_bids_filter(existing, requested, *, prefix, name):
    """Merge a caller-requested BIDS entity filter with a dataset's existing filter."""
    req_norm = _normalize_bids_entity_values(requested, prefix, name=name)
    if existing is None:
        return req_norm
    existing_norm = _normalize_bids_entity_values(existing, prefix, name=name)
    existing_set = (
        {existing_norm} if isinstance(existing_norm, str) else set(existing_norm)
    )
    req_list = [req_norm] if isinstance(req_norm, str) else req_norm
    overlap = [v for v in req_list if v in existing_set]
    if not overlap:
        raise ValueError(
            f"Requested {name} {requested!r} do not match dataset BIDS filter "
            f"{existing!r}."
        )
    return overlap[0] if isinstance(req_norm, str) else overlap


def _natural_sort_key(value):
    """Sort numeric tokens numerically and text lexicographically."""
    return [
        (0, int(tok)) if tok.isdigit() else (1, tok)
        for tok in re.split(r"(\d+)", str(value))
        if tok
    ]


def _parse_bids_manifest_path(path):
    """Parse a relative POSIX path from a NEMAR manifest into BIDS components."""
    parts = PurePosixPath(path).parts
    if not parts or any(part.startswith(".") for part in parts):
        return None
    if parts[0] in ("derivatives", "sourcedata", "stimuli", "code"):
        scope = parts[0]
        if scope == "derivatives" and len(parts) > 2:
            pipeline = parts[1]
            semantic_parts = parts[2:]
        else:
            pipeline = None
            semantic_parts = parts[1:]
    else:
        scope = "raw"
        pipeline = None
        semantic_parts = parts

    filename = semantic_parts[-1] if semantic_parts else parts[-1]
    lower_name = filename.lower()
    extension = ""
    stem = filename
    for compound in _COMPOUND_EXTENSIONS:
        if lower_name.endswith(compound):
            extension = compound
            stem = filename[: -len(compound)]
            break
    else:
        if "." in filename:
            stem, ext = filename.rsplit(".", 1)
            extension = "." + ext.lower()

    entities = {}
    for dirname in semantic_parts[:-1]:
        if "-" in dirname:
            key, val = dirname.split("-", 1)
            if key and val and key.isalnum():
                entities[key] = val

    tokens = stem.split("_")
    for token in tokens[:-1]:
        if "-" in token:
            key, val = token.split("-", 1)
            if key and val and key.isalnum():
                entities[key] = val

    suffix = tokens[-1] if tokens and tokens[-1] else None
    datatype = None
    if len(semantic_parts) >= 2 and semantic_parts[0].startswith("sub-"):
        dt_idx = 2 if semantic_parts[1].startswith("ses-") else 1
        if dt_idx < len(semantic_parts) - 1 and "-" not in semantic_parts[dt_idx]:
            datatype = semantic_parts[dt_idx]
    return {
        "scope": scope,
        "pipeline": pipeline,
        "datatype": datatype,
        "entities": entities,
        "suffix": suffix,
        "extension": extension,
    }


def _glob_matches_path(path, patterns):
    """Return whether POSIX ``path`` matches any glob pattern in ``patterns``."""
    name = PurePosixPath(path).name
    for original in patterns:
        anchored = original.startswith("/")
        pattern = original.removeprefix("/")
        stripped = pattern.rstrip("/")
        if stripped and (path == stripped or path.startswith(stripped + "/")):
            return True
        if "/" not in stripped and not anchored:
            if fnmatch.fnmatchcase(name, pattern):
                return True
        elif fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def _normalize_bids_structure_filters(filters):
    """Normalize BIDS filters dict for manifest structure inspection."""
    entities = {}
    datatypes = ()
    suffixes = ()
    extensions = ()
    scopes = ("raw",)
    pipelines = ()
    include = ()
    exclude = ()

    if not filters:
        return {
            "entities": entities,
            "datatypes": datatypes,
            "suffixes": suffixes,
            "extensions": extensions,
            "scopes": scopes,
            "pipelines": pipelines,
            "include": include,
            "exclude": exclude,
        }

    def _as_tuple(val, *, name):
        if val is None:
            return ()
        if isinstance(val, (bool, bytes, bytearray)):
            raise TypeError(
                f"{name} must be a string or iterable of strings, "
                f"got {type(val).__name__}."
            )
        if isinstance(val, str):
            items = [val]
        elif isinstance(val, numbers.Integral):
            items = [str(val)]
        elif isinstance(val, Iterable):
            raw_items = list(val)
            for elem in raw_items:
                if isinstance(elem, (bool, bytes, bytearray)) or not isinstance(
                    elem, (str, numbers.Integral)
                ):
                    raise TypeError(
                        f"{name} entries must be str or int, "
                        f"got {type(elem).__name__}: {elem!r}."
                    )
            items = [str(v) for v in raw_items]
        else:
            raise TypeError(f"Unsupported filter type for {name}: {type(val).__name__}")
        if not items:
            raise ValueError(f"{name} filter must not be empty.")
        return tuple(items)

    for raw_key, raw_value in filters.items():
        if raw_key not in _KNOWN_BIDS_FILTER_KEYS:
            raise ValueError(
                f"Unknown BIDS filter key {raw_key!r}. "
                f"Supported keys: {', '.join(sorted(_KNOWN_BIDS_FILTER_KEYS))}."
            )
        if raw_value is None:
            continue
        if raw_key == "entity":
            if isinstance(raw_value, Mapping):
                for ek, ev in raw_value.items():
                    if ev is None:
                        continue
                    if not isinstance(ek, str) or not ek.strip():
                        raise ValueError(f"Invalid BIDS entity key: {ek!r}.")
                    nk = _BIDS_ENTITY_KEY_ALIASES.get(ek, ek)
                    norm = _normalize_bids_entity_values(ev, nk, name=ek)
                    entities[nk] = (norm,) if isinstance(norm, str) else tuple(norm)
            elif isinstance(raw_value, (str, bytes, bytearray, bool)) or not isinstance(
                raw_value, Iterable
            ):
                raise TypeError(
                    "entity filter must be a mapping or an iterable of "
                    f"'key=value' strings, got {type(raw_value).__name__}."
                )
            else:
                items = list(raw_value)
                if not items:
                    raise ValueError("entity filter must not be empty.")
                for item in items:
                    if not isinstance(item, str) or "=" not in item:
                        raise ValueError(
                            'BIDS entity filters must use "key=value" syntax, '
                            f"got {item!r}."
                        )
                    ek, ev = item.split("=", 1)
                    ek = ek.strip()
                    ev = ev.strip()
                    if not ek or not ev:
                        raise ValueError(
                            'BIDS entity filters must use "key=value" syntax, '
                            f"got {item!r}."
                        )
                    nk = _BIDS_ENTITY_KEY_ALIASES.get(ek, ek)
                    norm = _normalize_bids_entity_values(ev, nk, name=ek)
                    val_tuple = (norm,) if isinstance(norm, str) else tuple(norm)
                    entities[nk] = tuple(dict.fromkeys(entities.get(nk, ()) + val_tuple))
            continue
        if raw_key in (
            "subject",
            "sub",
            "session",
            "ses",
            "task",
            "run",
            "acquisition",
            "acq",
        ):
            nk = _BIDS_ENTITY_KEY_ALIASES.get(raw_key, raw_key)
            norm = _normalize_bids_entity_values(raw_value, nk, name=raw_key)
            entities[nk] = (norm,) if isinstance(norm, str) else tuple(norm)
        elif raw_key == "datatype":
            datatypes = _as_tuple(raw_value, name="datatype")
        elif raw_key == "suffix":
            suffixes = _as_tuple(raw_value, name="suffix")
        elif raw_key == "extension":
            extensions = tuple(
                v.lower() if v.startswith(".") else "." + v.lower()
                for v in _as_tuple(raw_value, name="extension")
            )
        elif raw_key == "scope":
            scopes = tuple(v.lower() for v in _as_tuple(raw_value, name="scope"))
            invalid_scopes = sorted(set(scopes) - _BIDS_SCOPES)
            if invalid_scopes:
                raise ValueError(
                    f"Unknown BIDS scope(s): {', '.join(invalid_scopes)}. "
                    f"Expected one of: {', '.join(sorted(_BIDS_SCOPES))}."
                )
        elif raw_key == "pipeline":
            pipelines = _as_tuple(raw_value, name="pipeline")
        elif raw_key == "include":
            include = _as_tuple(raw_value, name="include")
        elif raw_key == "exclude":
            exclude = _as_tuple(raw_value, name="exclude")
    return {
        "entities": entities,
        "datatypes": datatypes,
        "suffixes": suffixes,
        "extensions": extensions,
        "scopes": scopes,
        "pipelines": pipelines,
        "include": include,
        "exclude": exclude,
    }


def _matches_bids_filters(parsed, query, *, path):
    """Return whether a parsed manifest path satisfies ``query``."""
    if query["scopes"] and parsed["scope"] not in query["scopes"]:
        return False
    if query["pipelines"] and parsed["pipeline"] not in query["pipelines"]:
        return False
    if query["datatypes"] and parsed["datatype"] not in query["datatypes"]:
        return False
    if query["suffixes"] and parsed["suffix"] not in query["suffixes"]:
        return False
    if query["extensions"] and parsed["extension"] not in query["extensions"]:
        return False
    for key, values in query["entities"].items():
        if parsed["entities"].get(key) not in values:
            return False
    if query["include"] and not _glob_matches_path(path, query["include"]):
        return False
    if query["exclude"] and _glob_matches_path(path, query["exclude"]):
        return False
    return True


def get_nemar_dataset_structure(nemar_id, *, filters=None, version=None, client=None):
    """Inspect a NEMAR BIDS dataset's structure from its manifest without downloading data.

    Parameters
    ----------
    nemar_id : str
        NEMAR dataset identifier (e.g. ``"nm000139"``).
    filters : Mapping[str, Any] | None
        Optional BIDS filters (e.g. ``{"task": "P3"}``, ``{"subject": ["001"]}``,
        ``{"session": "0train"}``, ``{"acquisition": "training"}``). Defaults to
        ``scope="raw"`` when ``"scope"`` is omitted.
    version : str | None
        Specific NEMAR dataset version tag to inspect (e.g. ``"v1.0.3"``).
        Defaults to the latest published version.
    client : nemar.NEMARClient | None
        Optional reusable :class:`nemar.NEMARClient` instance. When ``None``,
        a client is created and closed automatically.

    Returns
    -------
    dict
        Structured summary containing ``nemar_id``, ``version``, ``n_subjects``,
        ``subjects``, ``sessions``, ``sessions_by_subject``, ``tasks``, ``runs``,
        ``runs_by_subject_session``, ``n_recordings``, ``total_size_bytes``, and
        ``file_formats``.

    Raises
    ------
    ValueError
        If ``nemar_id`` is empty or ``filters`` contain invalid values.
    NemarDownloadError
        If the NEMAR index or manifest cannot be fetched.
    """
    if not isinstance(nemar_id, str) or not nemar_id.strip():
        raise ValueError("nemar_id must be a non-empty string.")

    query = _normalize_bids_structure_filters(filters)
    nemar_mod, NemarError, _SelectionError, TransportError = _nemar_deps()

    def _fetch(active_client):
        index = active_client.fetch_index(nemar_id)
        dataset_version = index.resolve_version(version)
        manifest = active_client.fetch_manifest(index, dataset_version)
        return dataset_version.version, manifest

    try:
        if client is None:
            with nemar_mod.NEMARClient() as owned_client:
                resolved_version, manifest = _fetch(owned_client)
        else:
            resolved_version, manifest = _fetch(client)
    except (NemarError, TransportError, OSError, ValueError) as exc:
        raise NemarDownloadError(f"Could not inspect NEMAR dataset {nemar_id}.") from exc

    subjects = set()
    sessions = set()
    sessions_by_subject_sets = {}
    tasks = set()
    runs = set()
    runs_by_subject_session_sets = {}
    file_formats = set()
    n_recordings = 0
    total_size_bytes = 0

    for entry in manifest.files:
        parsed = _parse_bids_manifest_path(entry.path)
        if parsed is None or not _matches_bids_filters(parsed, query, path=entry.path):
            continue
        if entry.size is not None:
            total_size_bytes += int(entry.size)

        if (
            parsed["datatype"] == "eeg"
            and parsed["extension"] in _EEG_RECORDING_EXTENSIONS
        ):
            n_recordings += 1
            file_formats.add(parsed["extension"])
            entities = parsed["entities"]
            sub = entities.get("sub")
            ses = entities.get("ses")
            task = entities.get("task")
            run = entities.get("run")
            if sub is not None:
                subjects.add(sub)
                sessions_by_subject_sets.setdefault(sub, set())
                ses_key = ses if ses is not None else ""
                sub_runs = runs_by_subject_session_sets.setdefault(sub, {})
                run_set = sub_runs.setdefault(ses_key, set())
                if ses is not None:
                    sessions_by_subject_sets[sub].add(ses)
                if run is not None:
                    run_set.add(run)
            if ses is not None:
                sessions.add(ses)
            if task is not None:
                tasks.add(task)
            if run is not None:
                runs.add(run)

    sorted_subjects = sorted(subjects, key=_natural_sort_key)
    sorted_sessions = sorted(sessions, key=_natural_sort_key)
    sorted_tasks = sorted(tasks, key=_natural_sort_key)
    sorted_runs = sorted(runs, key=_natural_sort_key)

    sessions_by_subject = {
        sub: sorted(sessions_by_subject_sets[sub], key=_natural_sort_key)
        for sub in sorted_subjects
    }
    runs_by_subject_session = {
        sub: {
            ses_key: sorted(run_set, key=_natural_sort_key)
            for ses_key, run_set in sorted(
                runs_by_subject_session_sets[sub].items(),
                key=lambda item: _natural_sort_key(item[0]),
            )
        }
        for sub in sorted_subjects
    }

    return {
        "nemar_id": nemar_id,
        "version": resolved_version,
        "n_subjects": len(sorted_subjects),
        "subjects": sorted_subjects,
        "sessions": sorted_sessions,
        "sessions_by_subject": sessions_by_subject,
        "tasks": sorted_tasks,
        "runs": sorted_runs,
        "runs_by_subject_session": runs_by_subject_session,
        "n_recordings": n_recordings,
        "total_size_bytes": total_size_bytes,
        "file_formats": sorted(file_formats),
    }


@verbose
def nemar_dl(
    nemar_id,
    dataset_code,
    path=None,
    force_update=False,
    subject=None,
    verbose=None,
    *,
    session=None,
    run=None,
    **bids_filters,
):
    """Download a NEMAR dataset and return the local BIDS root.

    Parameters
    ----------
    nemar_id : str
        NEMAR dataset identifier.
    dataset_code : str
        MOABB dataset code used to choose the local dataset directory.
    path : None | str
        Base path where MOABB stores datasets.
    force_update : bool
        Remove an existing NEMAR download before downloading again.
    subject : str | int | list of str | None
        BIDS subject label(s) to pass to :func:`nemar.download`.
    verbose : bool, str, int, or None
        If not None, override default verbose level.
    session : str | int | list of str | None
        Optional BIDS session label(s) (with or without ``"ses-"`` prefix) to
        restrict the download to specific session(s).
    run : str | int | list of str | None
        Optional BIDS run label(s) (with or without ``"run-"`` prefix) to
        restrict the download to specific run(s).
    **bids_filters
        Additional BIDS filters forwarded to :func:`nemar.download`.

    Returns
    -------
    str
        Local BIDS root for the downloaded NEMAR dataset.

    Raises
    ------
    NemarDownloadError
        If nemar-py fails to download the selected files.
    """
    download_kwargs = dict(bids_filters)
    if subject is not None:
        subject = _normalize_bids_entity_values(subject, "sub", name="subject")
    if session is not None:
        download_kwargs["session"] = _normalize_bids_entity_values(
            session, "ses", name="session"
        )
    if run is not None:
        download_kwargs["run"] = _normalize_bids_entity_values(run, "run", name="run")

    root = Path(get_dataset_path(dataset_code, path))
    target_dir = root / f"MNE-{dataset_code.lower()}-data" / nemar_id

    # ``force_update`` is handled by ``trust_existing=False`` below, which makes
    # nemar-py re-fetch the requested subject. Do not delete ``target_dir``
    # here: it is the shared BIDS root, and ``download()`` calls this once per
    # subject, so removing it would wipe subjects fetched in earlier iterations.
    nemar_mod, NemarError, SelectionError, TransportError = _nemar_deps()
    dd_path = target_dir / "dataset_description.json"
    saved_dd = None
    if not force_update and _incompatible_nemar_description(dd_path, nemar_id):
        saved_dd = dd_path.read_bytes()
        dd_path.unlink()
    try:
        nemar_mod.download(
            dataset=nemar_id,
            target_dir=target_dir,
            subject=subject,
            trust_existing=not force_update,
            **download_kwargs,
        )
    except SelectionError as exc:
        raise NemarSelectionError(
            f"No matching files in NEMAR dataset {nemar_id}: {exc}"
        ) from exc
    except (NemarError, TransportError, OSError, ValueError) as exc:
        raise NemarDownloadError(f"Could not download NEMAR dataset {nemar_id}.") from exc
    finally:
        if saved_dd is not None and not dd_path.is_file():
            dd_path.parent.mkdir(parents=True, exist_ok=True)
            dd_path.write_bytes(saved_dd)
    return str(target_dir)


#: Name of the manifest every enriched deposit ships inside ``sourcedata/``.
SOURCEDATA_PROVENANCE = "sourcedata/sourcedata_provenance.json"


def _sourcedata_files_for_subject(target_dir, nemar_id, subject, force_update):
    """Return the ``sourcedata/`` paths belonging to one subject, or ``None``.

    Reads the deposit's ``sourcedata_provenance.json``, which records every
    file's upstream name, size, SHA-256 and -- for deposits enriched after the
    subject field was added -- which subject it came from.

    This is deliberately data-driven rather than pattern-driven. ``sourcedata/``
    preserves whatever layout the authors published, and across the catalogue
    that is genuinely arbitrary: subjects appear as ``sub-A`` (letters),
    ``subject_01``, ``sub1``, ``S10_Session_1``, ``session1/s1/sess01_subj01``
    (subject split across two components), ``subject_01_PC`` / ``_VR`` (two
    files per subject) -- and in at least one deposit the path carries no
    subject at all, just an upstream file id. No glob template spans that, so
    asking the deposit is the only approach that generalises.

    Returns
    -------
    list of str | None
        Include patterns for that subject, or ``None`` when the provenance
        predates the subject field, in which case the caller should fall back
        to fetching the whole tree.
    """
    provenance = target_dir / SOURCEDATA_PROVENANCE
    if force_update or not provenance.is_file():
        nemar_mod, NemarError, SelectionError, TransportError = _nemar_deps()
        try:
            nemar_mod.download(
                dataset=nemar_id,
                target_dir=target_dir,
                scope="sourcedata",
                include=SOURCEDATA_PROVENANCE,
                trust_existing=not force_update,
            )
        except SelectionError as exc:
            # The deposit lists no sourcedata_provenance.json at all -- either
            # it publishes no sourcedata/ or it predates provenance enrichment.
            raise NemarDownloadError(
                f"NEMAR dataset {nemar_id} publishes no sourcedata manifest -- "
                "the original distribution is not mirrored there."
            ) from exc
        except (NemarError, TransportError, OSError, ValueError) as exc:
            raise NemarDownloadError(
                f"Could not fetch the sourcedata manifest for {nemar_id}: {exc}"
            ) from exc
    try:
        record = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NemarDownloadError(
            f"NEMAR dataset {nemar_id} has an unreadable sourcedata manifest."
        ) from exc
    files = _manifest_subject_files(record, subject)
    if files is None:
        return None
    if not files:
        known = sorted(
            {
                label
                for entry in record.get("files") or []
                if isinstance(entry, dict)
                for label in _entry_subjects(entry)
            }
        )
        raise NemarDownloadError(
            f"NEMAR dataset {nemar_id} lists no sourcedata for subject "
            f"{subject!r}. Known subjects: {known}."
        )
    # Files the manifest attributes to no subject (or shared ``resources/``
    # assets) are read by every subject's load, so they belong to every
    # subject's selection.
    files = list(dict.fromkeys(files + _manifest_shared_files(record)))
    # Manifest names are literal file paths, but they are consumed as glob
    # patterns (nemar's include and the local verification below) -- escape
    # them so names containing [, ], * or ? still match.
    return ["sourcedata/" + glob_module.escape(name) for name in files]


def _sourcedata_store_holds_data(target_dir):
    """Whether a deposit's ``sourcedata/`` holds anything besides its manifest.

    The manifest lands inside the store, so it does not count: a store holding
    only a manifest is not a fetched one.

    Uses :func:`os.walk` and looks only at ``filenames``. ``Path.rglob`` would
    also match directories, so an interrupted fetch that left empty ``sub-*``
    directories behind would count as a fetched store.
    """
    manifest_name = PurePosixPath(SOURCEDATA_PROVENANCE).name
    for _root, _dirs, filenames in os.walk(target_dir / "sourcedata"):
        if any(name != manifest_name for name in filenames):
            return True
    return False


def _entry_records_subjects(entry):
    """Whether a provenance entry carries a subject field at all."""
    return "subject" in entry or "subjects" in entry


def _entry_subjects(entry):
    """The subject labels a provenance entry is filed under, as strings.

    A file is usually one subject's (``"subject": "3"``), but some upstream
    files hold several subjects' recordings -- Zheng2020's ``G{g}D{1,2}.mat``
    each carry both members of pair ``g`` (MOABB subjects ``2g-1`` and
    ``2g``). Such an entry lists them all, either in ``"subjects"`` (the form
    deposits use, see below) or as a list in ``"subject"``; the file then
    belongs to the selection of every subject listed.

    Deposits write the list in ``"subjects"`` and leave ``"subject"`` out of
    those entries: MOABB releases up to 1.7.2 read only ``"subject"``, so a
    manifest whose entries have no ``"subject"`` key at all is, for them, one
    that predates the field and is fetched whole -- what they already did for
    such a deposit. A list in ``"subject"`` (or ``"subject": null`` on every
    entry) would instead match no subject there and fail the NEMAR fetch.

    An empty set means the entry belongs to no subject: shared by every
    subject's load.
    """
    labels = set()
    for key in ("subject", "subjects"):
        value = entry.get(key)
        values = value if isinstance(value, (list, tuple)) else [value]
        labels.update(str(v) for v in values if v not in (None, ""))
    return labels


def _manifest_subject_files(record, subject):
    """The files a provenance record attributes to ``subject``.

    ``None`` when the manifest predates the ``subject`` field and so cannot
    answer per subject; an empty list when it can answer but knows nothing
    about this subject. An entry filed under several subjects (see
    :func:`_entry_subjects`) belongs to each of them. Names are returned raw --
    callers that feed them to a glob escape them themselves.
    """
    entries = [entry for entry in (record.get("files") or []) if isinstance(entry, dict)]
    if not any(_entry_records_subjects(entry) for entry in entries):
        return None
    candidates = subject if isinstance(subject, (list, tuple, set)) else [subject]
    wanted = {str(candidate) for candidate in candidates}
    return [
        entry["file"]
        for entry in entries
        if entry.get("file") and _entry_subjects(entry) & wanted
    ]


def _manifest_shared_files(record):
    """The files a per-subject provenance record attributes to no subject.

    Only meaningful once the manifest records subjects at all: then an entry
    whose ``subject`` is missing or empty (and that lists no ``subjects``), or
    that lives under ``resources/``, is shared by every subject's load
    (Brandl2020's ``mnt.mat`` montage, Dreyer2023's ``performance.csv``, or
    Thielen's ``resources/*`` cap/codebook files). Names are returned raw.
    """
    entries = [entry for entry in (record.get("files") or []) if isinstance(entry, dict)]
    if not any(_entry_records_subjects(entry) for entry in entries):
        return []
    return [
        entry["file"]
        for entry in entries
        if entry.get("file")
        and (
            not _entry_subjects(entry)
            or PurePosixPath(entry["file"]).parts[:1] == ("resources",)
        )
    ]


def _is_stored_file(sourcedata_dir, name):
    """Whether ``name`` from a manifest names a real file inside the store.

    Manifest names are data, so they are not trusted to stay relative: an
    absolute one would make ``/`` discard the store root entirely, and a
    directory must not pass for a downloaded file.
    """
    return not Path(name).is_absolute() and (sourcedata_dir / name).is_file()


def nemar_sourcedata_is_local(target_dir, subject):
    """Whether a subject's ``sourcedata/`` is already on disk, without any network.

    Answering per subject is what lets a caller loading one subject at a time
    skip only what it really has; when the manifest cannot answer, a store that
    already holds data is trusted as-is.

    This has to settle offline because ``nemar.download`` walks index, version,
    metadata and manifest before it ever consults ``trust_existing`` -- a call
    with nothing to do still costs four round-trips.

    Parameters
    ----------
    target_dir : pathlib.Path
        The deposit's local root, as returned by :func:`nemar_store`. Taken
        already resolved because resolving it re-reads MNE's config file, which
        a per-subject caller would otherwise pay for on every subject.
    subject : int | str | list
        Subject identifier, or the identifiers a deposit may file it under.
    """
    target_dir = Path(target_dir)
    try:
        record = json.loads(
            (target_dir / SOURCEDATA_PROVENANCE).read_text(encoding="utf-8")
        )
        files = _manifest_subject_files(record, subject)
    except (OSError, ValueError, AttributeError, TypeError):
        # Unreadable, or a manifest whose schema has drifted -- either way it
        # cannot answer, so degrade to the whole-store rule rather than raising
        # out of get_data().
        files = None
    if files is None:
        return _sourcedata_store_holds_data(target_dir)
    if not files:
        return False
    sourcedata_dir = target_dir / "sourcedata"
    return all(
        _is_stored_file(sourcedata_dir, name)
        for name in dict.fromkeys(files + _manifest_shared_files(record))
    )


_LOADER_CACHE_DIR = re.compile(r"MNE-(.+)-data")


def _loader_cache_root(record, path=None):
    """Where, on this machine, the loader keeps the files a deposit mirrors.

    A deposit's ``sourcedata/`` is a snapshot of the loader's own cache after
    ``data_path()`` ran -- archives already extracted, opaque download URLs
    already resolved to file names -- and its provenance records that cache
    directory as ``upstream_cache_root``, e.g.
    ``/scratch/.../mne_data/MNE-Simoes2020-data/BCIAUT_P300``. The manifest
    names files relative to it. Rebase everything from the ``MNE-<sign>-data``
    component on this machine's dataset path for that sign.

    Returns None when the manifest records no such root, or one that would
    leave the dataset directory.
    """
    root = record.get("upstream_cache_root")
    if not isinstance(root, str) or not root:
        return None
    parts = PurePosixPath(root.replace("\\", "/")).parts
    for index in range(len(parts) - 1, -1, -1):
        match = _LOADER_CACHE_DIR.fullmatch(parts[index])
        if match is None:
            continue
        tail = parts[index:]
        if any(part in ("..", ".") for part in tail):
            return None
        return Path(get_dataset_path(match.group(1), path)).joinpath(*tail)
    return None


_BRAINVISION_COMPANION = re.compile(r"^\s*(?:DataFile|MarkerFile)\s*=\s*(.+?)\s*$", re.M)


def _eeglab_data_file(header):
    """The ``.fdt`` an EEGLAB ``.set`` stores its samples in, or None if embedded.

    Raises when the file cannot be read as a MATLAB v5 ``.set``.
    """
    from scipy.io import loadmat, whosmat

    names = {name for name, _shape, _cls in whosmat(header)}
    if "data" in names:  # EEGLAB >= 2019 saves the EEG fields at top level
        data = loadmat(header, variable_names=["data"], squeeze_me=True)["data"]
    else:
        eeg = loadmat(
            header, variable_names=["EEG"], squeeze_me=True, struct_as_record=False
        )["EEG"]
        data = eeg.data
    return data if isinstance(data, str) else None


def _missing_companions(sourcedata_dir, files):
    """Files that the store's recording headers name but the store lacks.

    Some deposits mirror only part of a recording: the ``.vhdr`` of a
    BrainVision set without the ``.eeg``/``.vmrk`` it points to, an EEGLAB
    ``.set`` without its ``.fdt``, or Curry ``.cdt`` samples without their
    ``.cdt.dpa``/``.cdt.dpo`` header. An EEGLAB header that cannot be read
    counts as incomplete.
    """
    missing = set()
    for name in files:
        if name.lower().endswith(".cdt"):
            # Curry 8 keeps the header next to the samples (.cdt.dpa/.cdt.dpo).
            data = sourcedata_dir / name
            if data.is_file() and not any(
                Path(f"{data}{suffix}").is_file() for suffix in (".dpa", ".dpo")
            ):
                missing.add(f"{name}.dpa")
            continue
        if name.lower().endswith(".set"):
            header = sourcedata_dir / name
            if header.with_suffix(".fdt").is_file() or not header.is_file():
                continue
            try:
                data_file = _eeglab_data_file(header)
            except Exception:  # noqa: BLE001 - unreadable header: do not place it
                missing.add(str(PurePosixPath(name).with_suffix(".fdt")))
                continue
            if data_file and not (header.parent / data_file).is_file():
                missing.add(str(PurePosixPath(name).parent / data_file))
            continue
        if not name.lower().endswith(".vhdr"):
            continue
        header = sourcedata_dir / name
        try:
            text = header.read_text(encoding="latin-1")
        except OSError:
            continue
        for companion in _BRAINVISION_COMPANION.findall(text):
            if (header.parent / companion).is_file():
                continue
            # Some deposits rename the recordings to BIDS names but leave the
            # header naming the pre-rename file (Thapa2025 subject 9). The
            # loaders that read such deposits override the data/marker file
            # names with the header's own stem, so a same-suffix companion
            # under that stem satisfies the reference.
            stem = PurePosixPath(name).stem
            if any(
                PurePosixPath(f).parent == PurePosixPath(name).parent
                and PurePosixPath(f).stem == stem
                and PurePosixPath(f).suffix == PurePosixPath(companion).suffix
                for f in files
            ):
                continue
            missing.add(str(PurePosixPath(name).parent / companion))
    return missing


def seed_loader_cache(target_dir, subject, path=None):
    """Link a subject's NEMAR sourcedata into the loader's own cache tree.

    :func:`_store_lookup` serves a download only when the store holds the file
    under the URL's trailing segments. Loaders that download an archive and
    extract it, or that fetch opaque URLs (OSF file ids, DSpace bitstream
    uuids, figshare ``ndownloader`` ids), never match: the store holds the
    extracted or resolved files instead. Those loaders do check their cache
    before downloading, so placing the store's files where the loader itself
    would have left them -- the layout the deposit was snapshotted from -- lets
    them load without contacting the upstream host.

    Files are hard-linked (copied across filesystems), never overwrite an
    existing cache file, and are confined to the rebased cache root.

    Parameters
    ----------
    target_dir : pathlib.Path
        The deposit's local root, as returned by :func:`nemar_store`.
    subject : int | str | list
        Subject identifier, or the identifiers a deposit may file it under.
    path : None | str
        Base path where MOABB stores datasets.

    Returns
    -------
    int
        Number of files placed in the cache.
    """
    target_dir = Path(target_dir)
    try:
        record = json.loads(
            (target_dir / SOURCEDATA_PROVENANCE).read_text(encoding="utf-8")
        )
        entries = [e for e in record.get("files") or [] if isinstance(e, dict)]
        files = _manifest_subject_files(record, subject)
        if files is None:
            files = [entry["file"] for entry in entries if entry.get("file")]
        else:
            # Files no subject owns (montages, shared tables) serve every
            # subject's load; placed whenever the store holds them.
            files = list(dict.fromkeys(files + _manifest_shared_files(record)))
        cache_root = _loader_cache_root(record, path)
    except (OSError, ValueError, AttributeError, TypeError):
        return 0
    if cache_root is None:
        return 0
    sourcedata_dir = target_dir / "sourcedata"
    resolved_store = sourcedata_dir.resolve()
    resolved_root = cache_root.resolve()
    pending = []
    for name in files:
        if not _is_stored_file(sourcedata_dir, name):
            continue
        destination = cache_root / name
        # Manifest names are data: keep both ends inside their trees.
        if not (sourcedata_dir / name).resolve().is_relative_to(resolved_store):
            continue
        if not destination.resolve().is_relative_to(resolved_root):
            continue
        if not destination.exists():
            pending.append((sourcedata_dir / name, destination))
    if not pending:
        return 0
    # A partial recording in the cache is worse than none: a loader that only
    # tests "is the extracted tree there?" would skip its own download and then
    # load a fraction of the subject, or fail on an absent file.
    missing = _missing_companions(sourcedata_dir, files)
    if missing:
        logger.warning(
            "Not placing NEMAR store files in %s: the deposit lacks %s, which "
            "its headers reference; the dataset's own downloader is used.",
            cache_root,
            ", ".join(sorted(missing)[:3]) + (" ..." if len(missing) > 3 else ""),
        )
        return 0
    for source, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except FileExistsError:
            continue
        except OSError:
            try:
                shutil.copy2(source, destination)
            except shutil.SameFileError:
                continue
    logger.info(
        "Placed %d file(s) from the local NEMAR store in %s.", len(pending), cache_root
    )
    return len(pending)


@verbose
def nemar_sourcedata_dl(
    nemar_id,
    dataset_code,
    path=None,
    force_update=False,
    subject=None,
    include=None,
    verbose=None,
):
    """Download a NEMAR dataset's ``sourcedata/`` and return its local root.

    ``sourcedata/`` holds the **original, pre-BIDS distribution** as published
    by the dataset authors, stored under the upstream filenames. It is
    therefore a drop-in mirror of whatever :meth:`BaseDataset.data_path` would
    otherwise fetch from the upstream host — useful when that host is slow,
    rate-limited, behind a bot gate, or gone.

    Parameters
    ----------
    nemar_id : str
        NEMAR dataset identifier.
    dataset_code : str
        MOABB dataset code used to choose the local dataset directory.
    path : None | str
        Base path where MOABB stores datasets.
    force_update : bool
        Re-fetch even when a local copy is already present.
    subject : int | str | list | None
        Restrict the download to one subject, resolved through the deposit's
        ``sourcedata_provenance.json`` rather than by guessing at the layout.
        A list is treated as aliases for the same subject (e.g. the raw MOABB
        id and its ``nemar_subject_template`` form) and matches any of them.
        Falls back to fetching the whole tree, with a warning, when the deposit
        was enriched before that manifest recorded subjects.
    include : str | list of str | None
        Explicit path glob(s) relative to the dataset root, for callers that
        know the layout. Overrides ``subject``. Without either, the whole
        ``sourcedata/`` tree is downloaded.
    verbose : bool, str, int, or None
        If not None, override default verbose level.

    Returns
    -------
    str
        Local path to the downloaded ``sourcedata`` directory.

    Raises
    ------
    NemarDownloadError
        If the download fails or the deposit publishes no ``sourcedata/``
        at all.
    """
    # Keyed on the NEMAR id, not the MOABB code: one deposit backs several
    # classes (nm000132 is shared by all seven ErpCore2021 subclasses, nm000250
    # by four Dreyer2023 ones), and a per-code path would download the same
    # tree once per class.
    target_dir = nemar_store(dataset_code, nemar_id, path)

    if include is None and subject is not None:
        include = _sourcedata_files_for_subject(
            target_dir, nemar_id, subject, force_update
        )
        if include is None:
            # warnings.warn, not mne.utils.warn: the latter emits a given
            # warning once per session, which makes it order-dependent for
            # anything asserting on it -- and matches what base.py already does
            # for the sibling upstream fallback.
            warnings.warn(
                f"NEMAR dataset {nemar_id} was enriched before its sourcedata "
                "manifest recorded subjects, so one subject cannot be selected; "
                "downloading the whole sourcedata/ tree instead.",
                RuntimeWarning,
                stacklevel=2,
            )

    kwargs = {"include": include} if include is not None else {}
    sourcedata_dir = target_dir / "sourcedata"
    what = f"sourcedata/ matching {include!r}" if include else "sourcedata/"
    missing = (
        f"NEMAR dataset {nemar_id} published no {what} -- the original "
        "distribution is not mirrored there."
    )
    nemar_mod, NemarError, SelectionError, TransportError = _nemar_deps()
    try:
        nemar_mod.download(
            dataset=nemar_id,
            target_dir=target_dir,
            scope="sourcedata",
            trust_existing=not force_update,
            **kwargs,
        )
    except SelectionError as exc:
        # nemar-py raises SelectionError when the scope or the include glob
        # matches nothing, so "this deposit has no sourcedata/" and "this
        # subject is not in it" both arrive here rather than as a successful
        # empty download.
        raise NemarDownloadError(missing) from exc
    except (NemarError, TransportError, OSError, ValueError) as exc:
        # Transport, verification, or S3 failures are not evidence that the
        # deposit publishes no sourcedata -- report them as what they are.
        raise NemarDownloadError(
            f"Could not download {what} for NEMAR dataset {nemar_id}: {exc}"
        ) from exc

    # Ask about the subset this call requested, not the whole tree. `download()`
    # calls this once per subject into a shared directory, so "the directory has
    # something in it" is true from the second subject on even when this
    # subject's fetch matched nothing -- and a before/after diff of the tree
    # would walk every file twice per subject to find that out.
    if include is not None:
        patterns = [include] if isinstance(include, str) else include
        fetched = any(next(target_dir.glob(p), None) is not None for p in patterns)
    else:
        # The manifest does not count: a deposit that publishes only its
        # provenance has no original distribution to offer.
        fetched = _sourcedata_store_holds_data(target_dir)
    if not fetched:
        raise NemarDownloadError(missing)
    return str(sourcedata_dir)


# This function is from https://github.com/cognoma/figshare (BSD-3-Clause)
def fs_issue_request(method, url, headers, data=None, binary=False):
    """Wrapper for HTTP request.

    Parameters
    ----------
    method : str
        HTTP method. One of GET, PUT, POST or DELETE
    url : str
        URL for the request
    headers: dict
        HTTP header information
    data: dict
        Figshare article data
    binary: bool
        Whether data is binary or not

    Returns
    -------
    response_data: dict
        JSON response for the request returned as python dict
    """
    if data is not None and not binary:
        data = json.dumps(data)

    response = requests.request(method, url, headers=headers, data=data)

    try:
        response.raise_for_status()
        try:
            response_data = json.loads(response.text)
        except ValueError:
            response_data = response.content
    except HTTPError as error:
        logger.error("Caught an HTTPError: {}".format(error))
        logger.error("Body:\n{}".format(response.text))
        raise

    return response_data


def _fs_paginated_file_list(base_url, headers, page_size=1000):
    files = []
    page = 1

    while True:
        page_url = f"{base_url}?page={page}&page_size={page_size}"
        response = fs_issue_request("GET", page_url, headers=headers)

        if isinstance(response, dict):
            page_files = response.get("files", [])
        else:
            page_files = response

        if not page_files:
            break

        files.extend(page_files)
        page += 1

    return files


@functools.lru_cache(maxsize=None)
def fs_get_file_list(article_id, version=None):
    """List all the files associated with a given article.

    Cached in-process by ``(article_id, version)`` to avoid Figshare's 403
    rate limit when callers iterate (clear with ``cache_clear()``).

    Parameters
    ----------
    article_id : str or int
        Figshare article ID
    version : str or int, default is None
        Figshare article version. If None, selects the most recent version.

    Returns
    -------
    response : dict
        HTTP request response as a python dict
    """
    fsurl = "https://api.figshare.com/v2"
    headers = {"Content-Type": "application/json"}

    if version is None:
        url = fsurl + "/articles/{}/files".format(article_id)
    else:
        url = fsurl + "/articles/{}/versions/{}/files".format(article_id, version)

    return _fs_paginated_file_list(url, headers=headers)


def fs_get_file_hash(filelist):
    """Returns a dict associating figshare file id to MD5 hash.

    Parameters
    ----------
    filelist : list of dict
        HTTP request response from fs_get_file_list

    Returns
    -------
    response : dict
        keys are file_id and values are md5 hash
    """
    return {str(f["id"]): "md5:" + f["supplied_md5"] for f in filelist}


def fs_get_file_id(filelist):
    """Returns a dict associating filename to figshare file id.

    Parameters
    ----------
    filelist : list of dict
        HTTP request response from fs_get_file_list

    Returns
    -------
    response : dict
        keys are filename and values are file_id
    """
    return {f["name"]: str(f["id"]) for f in filelist}


def fs_get_file_name(filelist):
    """Returns a dict associating figshare file id to filename.

    Parameters
    ----------
    filelist : list of dict
        HTTP request response from fs_get_file_list

    Returns
    -------
    response : dict
        keys are file_id and values are file name
    """
    return {str(f["id"]): f["name"] for f in filelist}


def download_if_missing(
    file_path, url, warn_missing=True, verbose=True, force_update=False
):
    """Download file from url to a specified path if it is not already there.

    If ``force_update`` is True, an existing local copy is deleted and
    downloaded again. Like :func:`data_dl`, a missing file is first taken
    from the active NEMAR store when it holds it under the URL's trailing
    path segments (e.g. a ``SHA256SUMS.txt`` index at the root of the
    deposit's ``sourcedata/``).
    """

    folder_path = osp.dirname(file_path)

    # Ensure the folder exists
    if not osp.exists(folder_path):
        if warn_missing:
            warn(f"Directory {folder_path} not found. Creating directory.")
        os.makedirs(folder_path)

    if force_update and osp.exists(file_path):
        os.remove(file_path)

    if not force_update and not osp.exists(file_path):
        mirror = _store_lookup(url)
        if mirror is not None:
            try:
                os.link(mirror, file_path)
            except OSError:
                shutil.copy2(mirror, file_path)
            return str(file_path)

    # Check if file exists, if not download it
    if not osp.exists(file_path):
        if warn_missing:
            warn(f"{file_path} not found. Downloading from {url}")

        downloader = choose_downloader(url, progressbar=verbose)
        if type(downloader).__name__ in ["HTTPDownloader", "DOIDownloader"]:
            downloader.kwargs.setdefault("verify", False)
        _set_user_agent(downloader)

        path = _retrieve_with_physionet_fallback(
            url,
            fname=osp.basename(file_path),
            path=osp.dirname(file_path),
            downloader=downloader,
        )

        return path


def create_metainfo_osf(osf_code: str) -> pd.DataFrame:
    """List every file of an OSF project's OSF storage.

    Parameters
    ----------
    osf_code : str
        OSF project (node) id, e.g. ``"r7s9b"``.

    Returns
    -------
    metainfo : pandas.DataFrame
        One row per file with columns ``filename`` (bare file name), ``url``
        (download link) and ``path`` (the file's full path inside the
        project, e.g. ``/sourcedata/sub-01/ses-01/eeg/sub-01_eeg.vhdr``).
        A project can hold several files with the same name in different
        folders; ``path`` tells them apart, ``filename`` does not. The row
        order follows the OSF listing and is not guaranteed.
    """
    # OSF API base URL for the project's OSF storage

    base_url = f"https://api.osf.io/v2/nodes/{osf_code}/files/osfstorage/"

    files = []  # to collect (name, url, path) tuples
    # (listing URL, folder path) pairs; start with the root, up to 100 results.
    # The folder path is a fallback for items without ``materialized_path``.
    stack = [(base_url + "?page[size]=100", "/")]

    while stack:
        url, folder_path = stack.pop()
        try:
            response = requests.get(url)
            data = response.json()
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {e}")
            continue

        # Loop through items in this page
        for item in data.get("data", []):
            attrs = item.get("attributes", {})
            kind = attrs.get("kind")
            name = attrs.get("name")
            item_path = attrs.get("materialized_path")
            if kind == "folder":
                # If folder, add its listing URL to stack for later retrieval
                rel = item.get("relationships", {})
                files_rel = rel.get("files", {}) if rel else {}
                folder_url = files_rel.get("links", {}).get("related", {}).get("href")
                if folder_url:
                    sub_path = item_path or f"{folder_path}{name}/"
                    if not sub_path.endswith("/"):
                        sub_path += "/"
                    # Append page[size]=100 to folder URL as well for efficiency
                    stack.append((folder_url + "?page[size]=100", sub_path))
            elif kind == "file":
                download_url = item.get("links", {}).get("download")
                if name and download_url:
                    files.append(
                        (name, download_url, item_path or f"{folder_path}{name}")
                    )

        # If there's a next page, add it to stack to continue pagination
        next_url = data.get("links", {}).get("next")
        if next_url:
            stack.append((next_url, folder_path))

    metainfo = pd.DataFrame(files, columns=["filename", "url", "path"])

    return metainfo
