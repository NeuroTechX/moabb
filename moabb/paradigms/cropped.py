"""Cropped epoching paradigm (in the sense of Braindecode)."""

from __future__ import annotations

from typing import List, Optional, Tuple

from moabb.datasets import utils
from moabb.datasets.preprocessing import RawToCroppedEvents, _validate_crop_params
from moabb.paradigms.base import BaseParadigm


class CroppedParadigm(BaseParadigm):
    """Paradigm for cropped epoching of labeled trials.

    Expands each labeled parent trial ``[interval[0] + tmin, tmax]`` into
    fixed-length sub-windows of duration ``crop_length`` advancing by
    ``crop_stride`` seconds, preserving the parent trial's label on every
    crop.

    The returned ``metadata`` DataFrame includes a ``"trial"`` column with a
    unique integer parent-trial ID across runs, sessions, and subjects so
    cross-validation splitters (e.g. :class:`~sklearn.model_selection.GroupKFold`
    or :class:`~sklearn.model_selection.StratifiedGroupKFold`) can group crops
    by parent trial and avoid train/test leakage.

    Parameters
    ----------
    crop_length : float
        Length of each cropped sub-window in seconds. Must be strictly positive
        and not exceed the parent trial duration. Defaults to ``2.0``.
    crop_stride : float or None
        Step between consecutive crop starts in seconds. Must be strictly
        positive if given. If ``None``, defaults to ``crop_length``
        (non-overlapping crops). Defaults to ``None``.
    fmin : float or None
        Low cutoff frequency (Hz) for the bandpass filter when ``filters`` is
        ``None``. Defaults to ``8``.
    fmax : float or None
        High cutoff frequency (Hz) for the bandpass filter when ``filters`` is
        ``None``. Defaults to ``32``.
    filters : list of tuple of (float | None, float | None) or None
        Optional bank of bandpass filters ``[(fmin_1, fmax_1), ...]``. When
        provided, overrides ``fmin`` and ``fmax``. Defaults to ``None``.
    events : list of str or None
        Event names to include. If ``None``, uses all events defined on the
        dataset. Defaults to ``None``.
    tmin : float
        Start of the parent trial window (in seconds) relative to
        ``dataset.interval[0]``. Defaults to ``0.0``.
    tmax : float or None
        End of the parent trial window (in seconds) relative to
        ``dataset.interval[0]``. If ``None``, uses ``dataset.interval[1]``.
        Defaults to ``None``.
    baseline : tuple of (float, float) or None
        Baseline correction interval (in seconds) relative to each crop start.
        Defaults to ``None``.
    channels : list of str or None
        List of channels to select. If ``None``, uses all EEG channels.
        Defaults to ``None``.
    resample : float or None
        Target sampling frequency (Hz). Defaults to ``None``.
    scorer : str, callable, dict, list, or None
        Sklearn-compatible scoring specification. Defaults to ``None``
        (``"roc_auc"`` for 2 classes, ``"accuracy"`` otherwise).
    reject_by_annotation : bool
        If ``True``, reject crops overlapping annotations whose description
        starts with ``"bad"``. Defaults to ``True``.
    paradigm : str or None
        Optional dataset paradigm tag to restrict compatibility (e.g.
        ``"imagery"``, ``"ssvep"``, ``"p300"``). If ``None``, accepts any
        labeled dataset with matching events. Defaults to ``None``.
    """

    _include_trial_metadata: bool = True

    def __init__(
        self,
        crop_length: float = 2.0,
        crop_stride: Optional[float] = None,
        fmin: Optional[float] = 8,
        fmax: Optional[float] = 32,
        filters: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
        events: Optional[List[str]] = None,
        tmin: float = 0.0,
        tmax: Optional[float] = None,
        baseline: Optional[Tuple[float, float]] = None,
        channels: Optional[List[str]] = None,
        resample: Optional[float] = None,
        scorer=None,
        reject_by_annotation: bool = True,
        paradigm: Optional[str] = None,
    ):
        if events is not None and len(events) == 0:
            raise ValueError("events must be None or a non-empty list of event names")
        trial_duration = (tmax - tmin) if tmax is not None else None
        _validate_crop_params(crop_length, crop_stride, trial_duration=trial_duration)

        resolved_filters = [[fmin, fmax]] if filters is None else filters
        super().__init__(
            filters=resolved_filters,
            events=events,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            channels=channels,
            resample=resample,
            scorer=scorer,
            reject_by_annotation=reject_by_annotation,
        )
        self.crop_length = crop_length
        self.crop_stride = crop_stride
        self.paradigm = paradigm
        self._n_classes = len(events) if events is not None else None

    def is_valid(self, dataset):
        if not dataset.event_id:
            return False
        if self.paradigm is not None and dataset.paradigm != self.paradigm:
            return False
        if self.events and not set(self.events) <= set(dataset.event_id.keys()):
            return False
        return True

    def used_events(self, dataset):
        if self.events is None:
            out = dict(dataset.event_id)
        else:
            out = {ev: dataset.event_id[ev] for ev in self.events}
        self._n_classes = len(out)
        return out

    @property
    def datasets(self):
        min_interval = (
            max(self.crop_length, self.tmax - self.tmin)
            if self.tmax is not None
            else self.crop_length
        )
        return utils.dataset_search(
            paradigm=self.paradigm,
            events=self.events,
            interval=min_interval,
            has_all_events=bool(self.events),
        )

    @property
    def scoring(self):
        if self.scorer is not None:
            return self.scorer
        if self._n_classes == 2:
            return "roc_auc"
        return "accuracy"

    def _interval_offset(self, dataset):
        # Cropped event onsets already account for dataset.interval[0] + self.tmin.
        return 0

    def _epoch_window(self, dataset):
        return 0.0, self.crop_length

    def _get_events_pipeline(self, dataset):
        return RawToCroppedEvents(
            event_id=self._epoch_event_id(dataset),
            interval=dataset.interval,
            crop_length=self.crop_length,
            crop_stride=self.crop_stride,
            tmin=self.tmin,
            tmax=self.tmax,
        )
