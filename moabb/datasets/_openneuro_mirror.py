"""Provider routing for loaders that already consume an OpenNeuro BIDS release.

Unlike converted deposits, these public mirrors store the loader's input in
raw BIDS, not sourcedata. Keep native parsing and subject/run selection intact.
"""

import contextvars
import warnings

from moabb.datasets.download import (
    NemarDownloadError,
    _is_nemar_selection_error,
    _normalize_bids_entity_values,
)
from moabb.utils import get_download_provider


_SKIP_MIRROR = contextvars.ContextVar("moabb_skip_openneuro_mirror", default=False)


class OpenNeuroMirrorMixin:
    """Fetch a verified NEMAR raw mirror, with explicit upstream fallback."""

    nemar_bids_filters = {"scope": "raw", "datatype": "eeg"}
    #: Name of the upstream host, used in the fallback warning.
    upstream_source = "OpenNeuro"

    def _prefetch_nemar_sourcedata(self, subjects, verbose=None):
        # data_path/_download_subject fetch the actual raw BIDS input instead.
        return None

    def _fallback_upstream_download(
        self, subject, path, force_update, update_path, verbose
    ):
        """Run the dataset's upstream downloader for one subject."""
        self.data_path(subject, path, force_update, update_path, verbose)

    def download(
        self,
        subject_list=None,
        path=None,
        force_update=False,
        update_path=None,
        accept=False,
        verbose=None,
        sessions=None,
        runs=None,
    ):
        subjects = self.subject_list if subject_list is None else subject_list
        if sessions is None and runs is None:
            for subject in subjects:
                self.data_path(subject, path, force_update, update_path, verbose)
            return
        if sessions is not None:
            sessions = _normalize_bids_entity_values(sessions, "ses", name="sessions")
        if runs is not None:
            runs = _normalize_bids_entity_values(runs, "run", name="runs")
        provider = get_download_provider()
        if provider == "upstream":
            raise ValueError(
                "Session/run-level lazy download is not supported when "
                "download provider is 'upstream'."
            )
        if self.nemar_id is None:
            raise ValueError(
                f"{self.code} declares no nemar_id; session/run-level lazy "
                "download requires a NEMAR BIDS dataset."
            )
        for subject in subjects:
            if subject not in self.subject_list:
                raise ValueError("Invalid subject number")
            extra_kwargs = {}
            if sessions is not None:
                extra_kwargs["session"] = sessions
            if runs is not None:
                extra_kwargs["run"] = runs
            try:
                self._download_nemar(
                    subject, path, force_update, update_path, verbose, **extra_kwargs
                )
            except NemarDownloadError as exc:
                if provider == "nemar" or _is_nemar_selection_error(exc):
                    raise
                warnings.warn(
                    f"Could not fetch {self.nemar_id}; using its "
                    f"{self.upstream_source} source (session/run filters are "
                    f"not applied on upstream fallback): {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                token = _SKIP_MIRROR.set(True)
                try:
                    self._fallback_upstream_download(
                        subject, path, force_update, update_path, verbose
                    )
                finally:
                    _SKIP_MIRROR.reset(token)

    def _mirror_root(self, subject, path, force_update, update_path, verbose):
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")
        if _SKIP_MIRROR.get():
            return None
        provider = get_download_provider()
        if provider == "upstream":
            return None
        try:
            return self._download_nemar(subject, path, force_update, update_path, verbose)
        except NemarDownloadError as exc:
            if provider == "nemar":
                raise
            warnings.warn(
                f"Could not fetch {self.nemar_id}; using its {self.upstream_source} "
                f"source: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
