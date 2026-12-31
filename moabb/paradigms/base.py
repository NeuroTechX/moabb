from __future__ import annotations

import abc
import logging
import warnings
from itertools import chain
from operator import methodcaller
from typing import List, Literal, Optional, Tuple

import mne
import numpy as np
import pandas as pd
from sklearn.metrics import check_scoring, make_scorer
from sklearn.pipeline import Pipeline

from moabb.datasets.base import BaseDataset, CacheConfig, apply_step
from moabb.datasets.bids_interface import StepType
from moabb.datasets.preprocessing import (
    EpochsToEvents,
    EventsToLabels,
    FixedPipeline,
    ForkPipelines,
    NamedFunctionTransformer,
    RawToEpochs,
    RawToEvents,
    SetRawAnnotations,
    _get_stim_channels,
    _identity,
    _keep_first_samples,
    _strip_non_preserved_annotations,
    get_crop_pipeline,
    get_filter_pipeline,
    get_resample_pipeline,
    make_fixed_pipeline,
)
from moabb.utils import MoabbMetaClass


log = logging.getLogger(__name__)


def _cut_to_shortest(X, sfreq):
    """Cut resampled epochs of several recordings to their shortest length.

    Resampled epochs keep the window's number of samples, but a recording
    downsampled by more than a factor of two can have one sample less (MNE
    rounds the resampled length). Every epoch is then cut to the shortest
    length so the recordings can be stacked: nothing is padded or invented.
    """
    if isinstance(X[0], mne.BaseEpochs):
        n_times = [len(x.times) for x in X]
    elif all(isinstance(x, np.ndarray) and x.ndim >= 3 for x in X):
        n_times = [x.shape[2] for x in X]
    else:  # e.g. features from a postprocess_pipeline: no time axis
        return X
    n_min = min(n_times)
    if n_min == max(n_times):
        return X
    log.warning(
        "Epochs resampled to %s Hz have %s samples, depending on the native "
        "sampling rate of each recording; keeping the first %d samples of "
        "every epoch so that they can be stacked.",
        sfreq,
        sorted(set(n_times)),
        n_min,
    )
    return [
        (
            _keep_first_samples(x, n_min)
            if isinstance(x, mne.BaseEpochs)
            else x[:, :, :n_min]
        )
        for x in X
    ]


def _stack_trials(X):
    """Stack the trial arrays of several recordings.

    Recordings with the same channels and number of samples give one regular
    array. Otherwise (e.g. datasets with different montages or sampling rates
    pooled in a :class:`~moabb.datasets.compound_dataset.CompoundDataset`) the
    result is a nested object array of shape ``(n_trials,)`` whose elements
    are the ``(n_channels, n_times)`` arrays of each trial, as recorded.
    """
    shapes = {x.shape[1:] for x in X}
    if len(shapes) == 1:
        return np.concatenate(X, axis=0)
    log.warning(
        "Recordings have different trial shapes %s: returning an object array "
        "of shape (n_trials,) with one array per trial. Pipelines must accept "
        "trials of different shapes.",
        sorted(shapes),
    )
    return np.fromiter(chain.from_iterable(X), dtype=object, count=sum(map(len, X)))


def _normalize_scorer(scorer):
    """Normalize scorer, converting list-style scorers to a dict.

    This handles lists of metric functions or scorer objects and converts
    them to a dict format that sklearn's check_scoring can handle.

    Parameters
    ----------
    scorer : str, callable, dict, list, or None
        The scoring specification. Can be:
        - None: returns None (use default)
        - str: returns as-is
        - callable: returns as-is
        - dict: returns as-is
        - list of str: returns as-is (sklearn handles this)
        - list of callable/scorer/tuple: converts to dict with metric names as keys.
          Each element can be:
          - a callable metric function (assumes greater_is_better=True)
          - a scorer object (e.g., make_scorer/get_scorer output), passed through
          - a tuple of (callable, greater_is_better)
          - a tuple of (callable, scorer_kwargs) where scorer_kwargs is a dict
            (e.g., needs_proba/needs_threshold; may include greater_is_better)
          - a tuple of (callable, greater_is_better, scorer_kwargs)

    Returns
    -------
    normalized_scorer : str, callable, dict, list, or None
        The normalized scorer specification.

    Raises
    ------
    ValueError
        If list is empty or contains invalid types.

    Examples
    --------
    >>> from sklearn.metrics import accuracy_score, mean_squared_error
    >>> # Simple list of metrics (all assume higher is better)
    >>> scorer = [accuracy_score, balanced_accuracy_score]
    >>> # Mix of metrics with explicit greater_is_better control
    >>> scorer = [
    ...     accuracy_score,  # greater_is_better=True (default)
    ...     (mean_squared_error, False),  # greater_is_better=False (loss)
    ... ]
    >>> # Metrics needing probability/threshold based scoring
    >>> scorer = [(roc_auc_score, {"needs_threshold": True})]
    """
    if scorer is None or isinstance(scorer, (str, dict)):
        return scorer

    if isinstance(scorer, list):
        if len(scorer) == 0:
            raise ValueError("scorer list cannot be empty")
        if all(isinstance(s, str) for s in scorer):
            # List of strings - sklearn handles this natively
            return scorer

        def _is_scorer_object(obj):
            # Detect sklearn scorer objects (e.g., make_scorer/get_scorer output)
            return callable(obj) and hasattr(obj, "_score_func") and hasattr(obj, "_sign")

        # Check if list contains valid scorer items
        def _is_valid_scorer_item(item):
            if _is_scorer_object(item):
                return True
            if callable(item):
                return True
            if isinstance(item, tuple):
                if len(item) == 2:
                    func, second = item
                    return callable(func) and (
                        isinstance(second, bool) or isinstance(second, dict)
                    )
                if len(item) == 3:
                    func, greater, kwargs = item
                    return (
                        callable(func)
                        and isinstance(greater, bool)
                        and isinstance(kwargs, dict)
                    )
            return False

        if all(_is_valid_scorer_item(s) for s in scorer):
            # Convert list of metric functions/tuples to dict
            result = {}
            seen = {}
            for i, item in enumerate(scorer):
                # Pass through scorer objects unchanged
                if _is_scorer_object(item):
                    scorer_obj = item
                    func = getattr(item, "_score_func", None)
                else:
                    scorer_kwargs = {}
                    # Extract function and greater_is_better/kwargs
                    if isinstance(item, tuple):
                        if len(item) == 2:
                            func, second = item
                            if isinstance(second, bool):
                                greater_is_better = second
                            else:
                                scorer_kwargs = dict(second)
                                greater_is_better = scorer_kwargs.pop(
                                    "greater_is_better", True
                                )
                        else:
                            func, greater_is_better, scorer_kwargs = item
                            if "greater_is_better" in scorer_kwargs:
                                raise ValueError(
                                    "greater_is_better should not be provided in "
                                    "scorer_kwargs when passed as a separate argument"
                                )
                    else:
                        func = item
                        greater_is_better = True

                    # Handle deprecated parameters for sklearn 1.4+ and 1.6+
                    if "needs_threshold" in scorer_kwargs and scorer_kwargs.pop(
                        "needs_threshold"
                    ):
                        scorer_kwargs.setdefault(
                            "response_method", ("decision_function", "predict_proba")
                        )
                    if "needs_proba" in scorer_kwargs and scorer_kwargs.pop(
                        "needs_proba"
                    ):
                        scorer_kwargs.setdefault("response_method", "predict_proba")

                    scorer_obj = make_scorer(
                        func, greater_is_better=greater_is_better, **scorer_kwargs
                    )

                # Generate unique name
                name = getattr(func, "__name__", f"scorer_{i}")
                if name == "<lambda>":
                    name = f"scorer_{i}"
                if name in seen:
                    seen[name] += 1
                    name = f"{name}_{seen[name]}"
                else:
                    seen[name] = 0

                result[name] = scorer_obj
            return result

        raise ValueError(
            "scorer list must contain all strings, all callables/scorers, "
            "or all tuples with (callable, bool), (callable, kwargs), "
            "or (callable, bool, kwargs)"
        )

    # callable passes through
    return scorer


class BaseProcessing(metaclass=MoabbMetaClass):
    """Base Processing.

    Please use one of the child classes


    Parameters
    ----------
    filters : list of list
        Bank of bandpass filter to apply. Defaults to ``[[7, 35]]``.
    tmin : float
        Start time (in second) of the epoch, relative to the dataset specific
        task interval e.g. tmin = 1 would mean the epoch will start 1 second
        after the beginning of the task as defined by the dataset.
        Defaults to ``0.0``.
    tmax : float or None
        End time (in second) of the epoch, relative to the beginning of the
        dataset specific task interval. tmax = 5 would mean the epoch will end
        5 second after the beginning of the task as defined in the dataset. If
        None, use the dataset value. Defaults to ``None``.
    baseline : None or tuple of length 2
        The time interval to consider as “baseline” when applying baseline
        correction. If None, do not apply baseline correction.
        If a tuple (a, b), the interval is between a and b (in seconds),
        including the endpoints.
        Correction is applied by computing the mean of the baseline period
        and subtracting it from the data (see mne.Epochs).
    channels : list of str or None
        List of channel to select. If None, use all EEG channels available in
        the dataset. Defaults to ``None``.
    resample : float or None
        If not None, resample the eeg data with the sampling rate provided.
        Resampled epochs have the number of samples :class:`mne.Epochs` gives
        for the epoch window at that rate (e.g. 601 for 0-3 s at 200 Hz),
        whatever the native sampling rate: samples that resampling places
        after the window are dropped. Downsampling by more than a factor of
        two can give one sample less (MNE rounds the resampled length); when
        the recordings of one ``get_data`` call differ in this way, all epochs
        are cut to the shortest length. Defaults to ``None``.
    overlap : float or None
        Overlap percentage (0-100) for the sliding window approach used in
        pseudo-online evaluation. If None, no overlap is applied. When overlap
        is used, windows may cross event boundaries; such windows are kept and
        labeled using a majority vote over the events they cover.
        Defaults to ``None``.
    reject_by_annotation : bool
        If True, reject epochs overlapping annotations whose description starts
        with ``bad``. Defaults to ``True``.
    """

    _include_trial_metadata: bool = False

    def __init__(
        self,
        filters: List[Tuple[float, float]],
        tmin: float = 0.0,
        tmax: Optional[float] = None,
        baseline: Optional[Tuple[float, float]] = None,
        channels: Optional[List[str]] = None,
        resample: Optional[float] = None,
        overlap: Optional[float] = None,
        reject_by_annotation: bool = True,
    ):
        if tmax is not None:
            if tmin >= tmax:
                raise (ValueError("tmax must be greater than tmin"))
        self.filters = filters
        self.channels = channels
        self.baseline = baseline
        self.resample = resample
        self.tmin = tmin
        self.tmax = tmax
        self.interpolate_missing_channels = False
        self.overlap = overlap
        self.reject_by_annotation = reject_by_annotation

    @property
    @abc.abstractmethod
    def datasets(self):
        """Property that define the list of compatible datasets."""
        pass

    @abc.abstractmethod
    def is_valid(self, dataset):
        """Verify the dataset is compatible with the paradigm.

        This method is called to verify dataset is compatible with the
        paradigm.

        This method should raise an error if the dataset is not compatible
        with the paradigm. This is for example the case if the
        dataset is an ERP dataset for motor imagery paradigm, or if the
        dataset does not contain any of the required events.

        Parameters
        ----------
        dataset : :class:`~moabb.datasets.base.BaseDataset`
            The dataset to verify.
        """
        pass

    def prepare_process(self, dataset):
        """Prepare processing of raw files.

        This function allows to set parameter of the paradigm class prior to
        the preprocessing (process_raw). Does nothing by default and could be
        overloaded if needed.

        Parameters
        ----------
        dataset : :class:`~moabb.datasets.base.BaseDataset`
            The dataset corresponding to the raw file. mainly use to access
            dataset specific information.
        """
        if dataset is not None:
            pass

    @abc.abstractmethod
    def used_events(self, dataset):
        pass

    def _epoch_event_id(self, dataset):
        """Event codes emitted by the event extraction step."""
        return self.used_events(dataset)

    def make_process_pipelines(
        self, dataset, return_epochs=False, return_raws=False, postprocess_pipeline=None
    ):
        """Create pre-processing pipelines for the data.

        Return the pre-processing pipelines corresponding to this paradigm (one per frequency band).

        Parameters
        ----------
        dataset : BaseDataset
            The dataset instance.
        return_epochs : bool
            Specify if needed to return epochs instead of ndarray.
            Defaults to ``False``.
        return_raws : bool
            Specify if needed to return raws instead of ndarray.
            Defaults to ``False``.
        postprocess_pipeline : :class:`sklearn.pipeline.Pipeline` or None
            Optional pipeline to apply to the data after the preprocessing.
            Defaults to ``None``.
            This pipeline will either receive :class:`mne.io.BaseRaw`, :class:`mne.Epochs`
            or :class:`numpy.ndarray` as input, depending on the values of ``return_epochs``
            and ``return_raws``.
            This pipeline must return a :class:`numpy.ndarray`.
            This pipeline must be "fixed" because it will not be trained,
            i.e. no call to ``fit`` will be made.
        """
        if return_epochs and return_raws:
            message = "Select only return_epochs or return_raws, not both"
            raise ValueError(message)

        self.prepare_process(dataset)

        raw_pipelines = self._get_raw_pipelines()
        epochs_pipeline = self._get_epochs_pipeline(return_epochs, return_raws, dataset)
        array_pipeline = self._get_array_pipeline(
            return_epochs, return_raws, dataset, postprocess_pipeline
        )

        if array_pipeline is not None:
            events_pipeline = (
                self._get_events_pipeline(dataset) if return_raws else EpochsToEvents()
            )
        else:
            events_pipeline = None

        if events_pipeline is None and array_pipeline is not None:
            log.warning(
                f"event_id not specified, using all the dataset's "
                f"events to generate labels: {dataset.event_id}"
            )
            events_pipeline = (
                RawToEvents(dataset.event_id, interval=dataset.interval)
                if epochs_pipeline is None
                else EpochsToEvents()
            )

        process_pipelines = []
        for raw_pipeline in raw_pipelines:
            steps = []
            steps.append(
                (
                    StepType.RAW,
                    SetRawAnnotations(dataset.event_id, interval=dataset.interval),
                )
            )
            if raw_pipeline is not None:
                steps.append((StepType.RAW, raw_pipeline))
            if epochs_pipeline is not None:
                steps.append((StepType.EPOCHS, epochs_pipeline))
            if array_pipeline is not None:
                array_events_pipeline = ForkPipelines(
                    [("X", array_pipeline), ("events", events_pipeline)]
                )
                steps.append((StepType.ARRAY, array_events_pipeline))
            process_pipelines.append(FixedPipeline(steps))
        return process_pipelines

    def make_labels_pipeline(self, dataset, return_epochs=False, return_raws=False):
        """Returns the pipeline that extracts the labels from the
        output of the postprocess_pipeline.
        Refer to the arguments of :func:`get_data` for more information."""
        if return_epochs:
            labels_pipeline = make_fixed_pipeline(
                EpochsToEvents(), EventsToLabels(event_id=self._epoch_event_id(dataset))
            )
        elif return_raws:
            labels_pipeline = make_fixed_pipeline(
                self._get_events_pipeline(dataset),
                EventsToLabels(event_id=self._epoch_event_id(dataset)),
            )
        else:  # return array
            labels_pipeline = EventsToLabels(event_id=self._epoch_event_id(dataset))
        return labels_pipeline

    def get_data(  # noqa: C901
        self,
        dataset,
        subjects=None,
        return_epochs=False,
        return_raws=False,
        cache_config=None,
        postprocess_pipeline=None,
        process_pipelines=None,
        additional_metadata: Literal["all"] | list[str] = None,
        n_jobs=1,
        concatenate: bool = True,
    ):
        """
        Return the data for a list of subject.

        return the data, labels and a dataframe with metadata. the dataframe
        will contain at least the following columns

        - subject : the subject indice
        - session : the session indice
        - run : the run indice

        Parameters
        ----------
        dataset : :class:`~moabb.datasets.base.BaseDataset`
            A dataset instance.
        subjects : list of int
            List of subject number
        return_epochs: boolean
            This flag specifies whether to return only the data array or the
            complete processed mne.Epochs. Epochs keep the MNE unit, volts
            for EEG.
        return_raws: boolean
            To return raw files and events, to ensure compatibility with braindecode.
            Mutually exclusive with return_epochs. Raw objects keep the MNE
            unit, volts for EEG.
        cache_config: dict | :class:`~moabb.datasets.base.CacheConfig`
            Configuration for caching of datasets. See :class:`~moabb.datasets.base.CacheConfig` for details.
        postprocess_pipeline: :class:`sklearn.pipeline.Pipeline` | None
            Optional pipeline to apply to the data after the preprocessing.
            This pipeline will either receive :class:`mne.io.BaseRaw`, :class:`mne.Epochs`
            or :class:`numpy.ndarray` as input, depending on the values of ``return_epochs``
            and ``return_raws``.
            This pipeline must return a :class:`numpy.ndarray`.
            This pipeline must be "fixed" because it will not be trained,
            i.e. no call to ``fit`` will be made.
        process_pipelines: :class:`sklearn.pipeline.Pipeline` | None
            Optional pipeline to apply to the data after the preprocessing.
            You must set the ``return_epochs`` and ``return_raws`` parameters
            accordingly, i.e., if your custom pipeline returns raw objects,
            you must also set ``return_raws=True``, otherwise you will get unexpected results.
            Only use it if you know what you are doing.
        additional_metadata: Literal["all"] | list[str] | None
            Additional metadata to be loaded from the dataset.
            If None, the default metadata will be loaded containing
            `subject`, `session` and `run`. If "all", all columns of the `events.tsv`
            file will be loaded. A list of column names can be passed to just
            select these columns in addition to the three default values mentioned
            before. This parameter works regardless of the return type
            (epochs, raws, or array).
        n_jobs: int
            Number of jobs to run in parallel over subjects when loading and
            preprocessing the data. Default ``1`` (sequential). Per-subject
            processing is independent, so this gives a near-linear speedup for
            datasets with many subjects, with identical numerical results.
        concatenate: bool
            If ``True`` (default), concatenate epochs across runs, sessions,
            and subjects into a single :class:`mne.Epochs` object when
            ``return_epochs=True``. If ``False``, return a list of per-run
            :class:`mne.BaseEpochs` objects without calling
            :func:`mne.concatenate_epochs` (or a list of per-filterbank lists
            when ``len(self.filters) > 1``, matching ``return_raws=True``).
            This preserves ``preload=False`` on epochs loaded from disk cache,
            while ``labels`` and ``metadata`` remain concatenated across runs
            in matching order. Only supported when ``return_epochs=True``;
            raises :class:`ValueError` otherwise.

        Returns
        -------
        X : :class:`numpy.ndarray` | :class:`mne.Epochs` | list
            The data that will be used as features for the model.
            By default this is a :class:`numpy.ndarray` in microvolts:
            the array from ``Epochs.get_data()`` is multiplied by
            ``dataset.unit_factor`` (``1e6`` unless the dataset sets
            another value), because MNE stores EEG in volts. Its shape
            is ``(n_trials, n_channels, n_times)``, unless the recordings
            have different channels or numbers of samples, in which case
            it is an object array of shape ``(n_trials,)`` holding one
            ``(n_channels, n_times)`` array per trial.
            If ``return_epochs=True`` and ``concatenate=True``, this is a single
            :class:`mne.Epochs` in volts, with no such scaling. If
            ``return_epochs=True`` and ``concatenate=False``, this is a list of
            per-run :class:`mne.BaseEpochs` objects (or a list of per-filter
            lists of :class:`mne.BaseEpochs` when ``len(self.filters) > 1``),
            keeping ``preload=False`` for epochs read from disk cache.
            If return_raws=True, this holds the
            :class:`mne.io.BaseRaw` objects in volts. Do not compare
            values across these return types without converting units.
        labels: :class:`numpy.ndarray`
            the labels for training / evaluating the model
        metadata: :class:`pandas.DataFrame`
            A dataframe containing the metadata.
        """

        if process_pipelines is not None:
            assert isinstance(process_pipelines, list)
            assert isinstance(process_pipelines[0], Pipeline)
            output_step_type, _ = process_pipelines[0].steps[-1]
            if (
                (output_step_type == StepType.ARRAY and (return_epochs or return_raws))
                or (output_step_type == StepType.EPOCHS and not return_epochs)
                or (output_step_type == StepType.RAW and not return_raws)
            ):
                raise ValueError(
                    f"process_pipeline output step type {output_step_type} incompatible with "
                    f"arguments {return_epochs=} and {return_raws=}."
                )

        if not concatenate and not return_epochs:
            raise ValueError(
                "concatenate=False is only supported when return_epochs=True."
            )

        if not self.is_valid(dataset):
            message = f"Dataset {dataset.code} is not valid for paradigm"
            raise AssertionError(message)

        if subjects is None:
            subjects = dataset.subject_list

        if (
            return_epochs
            and concatenate
            and (
                len(self.filters) > 1
                if process_pipelines is None
                else len(process_pipelines) > 1
            )
        ):
            raise ValueError(
                "return_epochs=True with concatenate=True is not supported with "
                "several filters: the concatenated epochs would not match the "
                "labels. Use return_epochs=False to get one array with a filter "
                "axis, or concatenate=False to get a list of Epochs per run."
            )

        default_pipelines = process_pipelines is None
        if default_pipelines:
            process_pipelines = self.make_process_pipelines(
                dataset, return_epochs, return_raws, postprocess_pipeline
            )

        labels_pipeline = self.make_labels_pipeline(dataset, return_epochs, return_raws)

        resolved_cache = CacheConfig.make(cache_config)
        can_share_raw = (
            (
                (default_pipelines and (n_jobs in (1, None) or len(subjects) <= 1))
                or len(process_pipelines) > 1
            )
            and not return_raws
            and not hasattr(dataset, "subjects_list")
            and not resolved_cache.use
            and not any(
                [
                    resolved_cache.save_raw,
                    resolved_cache.save_epochs,
                    resolved_cache.save_array,
                    resolved_cache.overwrite_raw,
                    resolved_cache.overwrite_epochs,
                    resolved_cache.overwrite_array,
                ]
            )
            and all(
                len(p.steps) >= 2
                and isinstance(p.steps[0][1], SetRawAnnotations)
                and p.steps[0][1].event_id == process_pipelines[0].steps[0][1].event_id
                and p.steps[0][1].interval == process_pipelines[0].steps[0][1].interval
                for p in process_pipelines
            )
        )
        streamed_fb = False
        if can_share_raw:
            skip_set_ann = not return_epochs and all(
                type(p.steps[0][1]) is SetRawAnnotations for p in process_pipelines
            )
            head_step = (
                (
                    StepType.RAW,
                    NamedFunctionTransformer(_identity, display_name="Passthrough"),
                )
                if skip_set_ann
                else process_pipelines[0].steps[0]
            )
            raw_data = dataset.get_data(
                subjects=subjects,
                cache_config=cache_config,
                process_pipeline=FixedPipeline([head_step]),
                n_jobs=n_jobs,
            )
            fast_array = (
                default_pipelines
                and not return_epochs
                and postprocess_pipeline is None
                and type(self).make_process_pipelines
                is BaseProcessing.make_process_pipelines
                and type(self)._get_array_pipeline is BaseProcessing._get_array_pipeline
                and all(
                    len(p.steps) >= 3 and p.steps[-1][0] is StepType.ARRAY
                    for p in process_pipelines
                )
            )
            tail_pipelines = [
                FixedPipeline(p.steps[1:-1] if fast_array else p.steps[1:])
                for p in process_pipelines
            ]
            n_bands = len(tail_pipelines)
            streamed_fb = n_bands > 1 and not return_epochs
            unit_factor = dataset.unit_factor
            data = [
                {
                    subj: {sess: {} for sess in sessions}
                    for subj, sessions in raw_data.items()
                }
                for _ in (range(1) if streamed_fb else tail_pipelines)
            ]
            for subj, sessions in raw_data.items():
                for sess, runs in sessions.items():
                    for run_id, raw in runs.items():
                        if raw is None:
                            for d_i in data:
                                d_i[subj][sess][run_id] = None
                            continue
                        if not getattr(raw, "preload", False):
                            raw.load_data()
                        if skip_set_ann:
                            if len(_get_stim_channels(raw.info)) > 0:
                                _strip_non_preserved_annotations(raw)
                            else:
                                process_pipelines[0].steps[0][1].transform(raw)
                        fb_x = fb_events = None
                        any_none = False
                        for idx, tail in enumerate(tail_pipelines):
                            r = raw.copy() if idx < n_bands - 1 else raw
                            out = apply_step(tail, r)
                            if fast_array and out is not None:
                                arr = out.get_data(copy=False)
                                if unit_factor != 1 and not streamed_fb:
                                    if np.can_cast(
                                        type(unit_factor), arr.dtype, casting="same_kind"
                                    ):
                                        arr *= unit_factor
                                    else:
                                        arr = arr * unit_factor
                                out = {"X": arr, "events": out.events}
                            if not streamed_fb:
                                data[idx][subj][sess][run_id] = out
                            elif out is None:
                                any_none = True
                            else:
                                if fb_x is None:
                                    dt = (
                                        out["X"].dtype
                                        if unit_factor == 1
                                        else np.result_type(out["X"].dtype, unit_factor)
                                    )
                                    fb_x = np.empty((*out["X"].shape, n_bands), dtype=dt)
                                    fb_events = out["events"]
                                else:
                                    assert fb_x.shape[:-1] == out["X"].shape
                                    assert np.array_equal(fb_events, out["events"])
                                if fast_array and unit_factor != 1:
                                    np.multiply(out["X"], unit_factor, out=fb_x[..., idx])
                                else:
                                    fb_x[..., idx] = out["X"]
                        if streamed_fb:
                            if any_none:
                                assert fb_x is None
                                data[0][subj][sess][run_id] = None
                            else:
                                data[0][subj][sess][run_id] = {
                                    "X": fb_x,
                                    "events": fb_events,
                                }
        else:
            data = [
                dataset.get_data(
                    subjects=subjects,
                    cache_config=cache_config,
                    process_pipeline=process_pipeline,
                    n_jobs=n_jobs,
                )
                for process_pipeline in process_pipelines
            ]

        X = []
        labels = []
        metadata = []
        meta_subjects = []
        meta_sessions = []
        meta_runs = []
        meta_datasets = []
        meta_devices = []
        meta_counts = []
        meta_trials = []
        trial_offset = 0
        include_trial = self._include_trial_metadata and not return_raws
        use_fast_meta = not additional_metadata and not return_epochs
        n_runs_total = 0

        for subject, sessions in data[0].items():
            src_code = dataset._source_code(subject)
            for session, runs in sessions.items():
                dev_name = dataset._device(subject, session)
                for run in runs.keys():
                    n_runs_total += 1
                    proc = [data_i[subject][session][run] for data_i in data]

                    if any(obj is None for obj in proc):
                        # this mean the run did not contain any selected event
                        # or all epochs were dropped; go to next
                        assert all(obj is None for obj in proc)  # sanity check
                        continue

                    if additional_metadata:
                        dm = dataset.get_additional_metadata(
                            subject=subject, session=session, run=run
                        )
                        if isinstance(dm, pd.DataFrame):
                            # keep only the trials the paradigm epochs
                            dm = dm[dm["trial_type"].isin(self.used_events(dataset))]
                            dm = dm.reset_index(drop=True)
                            if isinstance(additional_metadata, list):
                                dm = dm[
                                    ["session", "subject", "run"] + additional_metadata
                                ]
                        ext_metadata = [dm] * len(process_pipelines)
                    else:
                        ext_metadata = [None] * len(process_pipelines)

                    if return_epochs:
                        assert all(len(proc[0]) == len(p) for p in proc[1:])
                        n = len(proc[0])
                        if n == 0:
                            continue
                        lbs = labels_pipeline.transform(proc[0])
                        x = proc[0] if len(proc) == 1 else proc

                    elif return_raws:
                        assert all(len(proc[0]) == len(p) for p in proc[1:])
                        n = 1
                        lbs = labels_pipeline.transform(
                            proc[0]
                        )  # XXX does it make sense to return labels for raws?
                        x = proc[0] if len(self.filters) == 1 else proc
                    else:  # return array
                        if not streamed_fb:
                            assert all(
                                proc[0]["X"].shape == p["X"].shape for p in proc[1:]
                            )
                            assert all(
                                np.array_equal(proc[0]["events"], p["events"])
                                for p in proc[1:]
                            )
                        n = proc[0]["X"].shape[0]
                        if n == 0:
                            continue
                        events = proc[0]["events"]
                        lbs = labels_pipeline.transform(events)
                        x = (
                            proc[0]["X"]
                            if (len(self.filters) == 1 or streamed_fb)
                            else np.stack([p["X"] for p in proc], axis=-1)
                        )

                    if include_trial:
                        run_events = (
                            proc[0].events if return_epochs else proc[0]["events"]
                        )
                        local_trials = run_events[:, 1]
                        run_trials = trial_offset + local_trials
                        if len(local_trials):
                            trial_offset += int(local_trials.max()) + 1

                    if use_fast_meta:
                        meta_subjects.append(subject)
                        meta_sessions.append(session)
                        meta_runs.append(run)
                        meta_datasets.append(src_code)
                        meta_devices.append(dev_name)
                        meta_counts.append(n)
                        if include_trial:
                            meta_trials.append(run_trials)
                    else:
                        met = pd.DataFrame(index=range(n))
                        met["subject"] = subject
                        met["session"] = session
                        met["run"] = run
                        met["dataset"] = src_code
                        met["device"] = dev_name
                        if include_trial:
                            met["trial"] = run_trials

                        metadata.append(met)

                        # overwrite if additional is required
                        if additional_metadata:
                            # extend the metadata according to the filters

                            # datasets without extra metadata keep the default columns
                            if isinstance(ext_metadata[0], pd.DataFrame):
                                if len(ext_metadata[0]) != len(met):
                                    raise ValueError(
                                        f"additional metadata of {subject}/{session}/{run} "
                                        f"has {len(ext_metadata[0])} rows for "
                                        f"{len(met)} trials."
                                    )
                                metadata[-1] = ext_metadata[0].copy()
                                if include_trial and "trial" not in metadata[-1].columns:
                                    metadata[-1]["trial"] = run_trials

                        if return_epochs:
                            if len(proc) == 1:
                                x.metadata = metadata[-1].copy()
                            else:
                                for ep in x:
                                    ep.metadata = metadata[-1].copy()

                    X.append(x)
                    labels.append(lbs)

        if not X:
            used_events = self.used_events(dataset)
            event_names = list(used_events.keys()) if used_events else []
            if n_runs_total == 0:
                selected_sessions = getattr(dataset, "_selected_sessions", None)
                session_hint = (
                    f" with selected sessions={selected_sessions!r}"
                    if selected_sessions is not None
                    else ""
                )
                raise ValueError(
                    f"No recordings were loaded for dataset {dataset.code!r} "
                    f"(subjects={subjects!r}{session_hint}). "
                    "Check that the requested subjects and sessions exist in the dataset."
                )
            raise ValueError(
                f"No trials survived preprocessing for dataset {dataset.code!r} "
                f"(subjects={subjects!r}, events={event_names!r}, "
                f"tmin={self.tmin!r}, tmax={self.tmax!r}, "
                f"dataset interval={dataset.interval!r}, "
                f"reject_by_annotation={self.reject_by_annotation!r}) across "
                f"{n_runs_total} run(s). "
                "Possible causes: recordings contain none of the requested events, "
                "all epochs fell outside recording bounds for the [tmin, tmax] window, "
                "or all epochs were rejected by bad annotations."
            )

        if use_fast_meta:
            if meta_counts:
                counts = np.asarray(meta_counts, dtype=np.intp)
                meta_dict = {
                    "subject": np.repeat(meta_subjects, counts),
                    "session": np.repeat(meta_sessions, counts),
                    "run": np.repeat(meta_runs, counts),
                    "dataset": np.repeat(meta_datasets, counts),
                    "device": np.repeat(meta_devices, counts),
                }
                if include_trial:
                    meta_dict["trial"] = np.concatenate(meta_trials)
                metadata = pd.DataFrame(meta_dict)
            else:
                cols = ["subject", "session", "run", "dataset", "device"]
                if include_trial:
                    cols.append("trial")
                metadata = pd.DataFrame(columns=cols)
        else:
            metadata = pd.concat(metadata, ignore_index=True)
        labels = np.concatenate(labels)
        if (
            self.resample is not None
            and postprocess_pipeline is None
            and not return_raws
            and concatenate
            and len(X) > 1
        ):
            X = _cut_to_shortest(X, self.resample)
        if return_epochs and concatenate:
            if len({(tuple(ep.ch_names), ep.info["sfreq"]) for ep in X}) > 1:
                raise ValueError(
                    "Recordings have different channels or sampling rates, which "
                    "mne.Epochs cannot hold together; use return_epochs=False to get "
                    "one array per trial."
                )
            for ep in X:
                ep.set_annotations(None)
            with warnings.catch_warnings():
                # Epochs were resampled to a common rate above (info sfreqs
                # verified equal by the check just above); the original raw
                # rates may still differ, which MNE warns about spuriously.
                warnings.filterwarnings(
                    "ignore", "original raw sampling rate of the Epochs does not match"
                )
                X = mne.concatenate_epochs(X)
        elif return_epochs or return_raws:
            pass
        else:
            X = _stack_trials(X)
        return X, labels, metadata

    def _get_raw_pipelines(self):
        return [get_filter_pipeline(fmin, fmax) for fmin, fmax in self.filters]

    def _interval_offset(self, dataset):
        return dataset.interval[0]

    def _epoch_window(self, dataset):
        offset = self._interval_offset(dataset)
        tmin = self.tmin + offset
        if self.tmax is None:
            tmax = dataset.interval[1]
        else:
            tmax = self.tmax + offset
        return tmin, tmax

    def _get_epochs_pipeline(self, return_epochs, return_raws, dataset):
        if return_raws:
            return None

        offset = self._interval_offset(dataset)
        tmin, tmax = self._epoch_window(dataset)

        baseline = self.baseline
        if baseline is not None:
            baseline = (self.baseline[0] + offset, self.baseline[1] + offset)
            bmin = baseline[0] if baseline[0] < tmin else tmin
            bmax = baseline[1] if baseline[1] > tmax else tmax
        else:
            bmin = tmin
            bmax = tmax
        steps = []
        steps.append(
            (
                "epoching",
                FixedPipeline(
                    [
                        (
                            "extract events",
                            ForkPipelines(
                                [
                                    ("raw", make_fixed_pipeline(None)),
                                    ("events", self._get_events_pipeline(dataset)),
                                ]
                            ),
                        ),
                        (
                            "create epochs",
                            RawToEpochs(
                                event_id=self._epoch_event_id(dataset),
                                tmin=bmin,
                                tmax=bmax,
                                baseline=baseline,
                                channels=self.channels,
                                interpolate_missing_channels=self.interpolate_missing_channels,
                                return_all_modalities=dataset.return_all_modalities,
                                reject_by_annotation=self.reject_by_annotation,
                            ),
                        ),
                    ]
                ),
            )
        )
        if bmin < tmin or bmax > tmax:
            steps.append(("crop", get_crop_pipeline(tmin=tmin, tmax=tmax)))
        if self.resample is not None:
            steps.append(
                ("resample", get_resample_pipeline(self.resample, tmin=tmin, tmax=tmax))
            )
        if return_epochs:  # needed to concatenate epochs
            # MNE: mne.Epochs.load_data (preload epochs arrays into memory)
            steps.append(
                (
                    "load_data",
                    NamedFunctionTransformer(
                        methodcaller("load_data"), display_name="Load Data"
                    ),
                )
            )
        return FixedPipeline(steps)

    def _get_array_pipeline(
        self, return_epochs, return_raws, dataset, processing_pipeline
    ):
        steps = []
        if not return_epochs and not return_raws:
            # MNE: mne.Epochs.get_data → (n_epochs, n_channels, n_times) ndarray
            steps.append(
                (
                    "get_data",
                    NamedFunctionTransformer(
                        methodcaller("get_data"), display_name="Epochs to Array"
                    ),
                )
            )
            steps.append(
                (
                    "scaling",
                    NamedFunctionTransformer(
                        methodcaller("__mul__", dataset.unit_factor),
                        display_name=f"Scale (x{dataset.unit_factor:g})",
                    ),
                )
            )
        if processing_pipeline is not None:
            steps.append(("postprocess_pipeline", processing_pipeline))
        if len(steps) == 0:
            return None
        return FixedPipeline(steps)

    def match_all(
        self,
        datasets: List[BaseDataset],
        shift=-0.5,
        channel_merge_strategy: str = "intersect",
        ignore=None,
    ):
        """
        Initialize this paradigm to match all datasets in parameter:

        - `self.resample` is set to match the minimum frequency in all datasets, minus `shift`.
          If the frequency is 128 for example, then MNE can return 128 or 129 samples
          depending on the dataset, even if the length of the epochs is 1s
          Setting `shift=-0.5` solves this particular issue.
        - `self.channels` is initialized with the channels which are common to all datasets.

        Parameters
        ----------
        datasets : list of :class:`~moabb.datasets.base.BaseDataset`
            List of dataset instances.
        shift : float
            Shift the sampling frequency by this value
            E.g.: if sampling=128 and shift=-0.5, then it returns 127.5 Hz
        channel_merge_strategy : str
            Accepts two values (defaults to ``'intersect'``):
            - 'intersect': keep only channels common to all datasets
            - 'union': keep all channels from all datasets, removing duplicate
        ignore: List[string]
            A list of channels to ignore

        ..versionadded:: 0.6.0
        """
        if ignore is None:
            ignore = ["stim"]
        resample = None
        channels: set = None
        for dataset in datasets:
            first_subject = dataset.subject_list[0]
            data = dataset.get_data(subjects=[first_subject])[first_subject]
            first_session = list(data.keys())[0]
            session = data[first_session]
            first_run = list(session.keys())[0]
            X = session[first_run]
            info = X.info
            sfreq = info["sfreq"]
            ch_names = info["ch_names"]
            # get the minimum sampling frequency between all datasets
            resample = sfreq if resample is None else min(resample, sfreq)
            # get the channels common to all datasets
            if channels is None:
                channels = set(ch_names)
            elif channel_merge_strategy == "intersect":
                channels = channels.intersection(ch_names)
                self.interpolate_missing_channels = False
            else:
                channels = channels.union(ch_names)
                self.interpolate_missing_channels = True
        # If resample=128 for example, then MNE can returns 128 or 129 samples
        # depending on the dataset, even if the length of the epochs is 1s
        # `shift=-0.5` solves this particular issue.
        self.resample = resample + shift

        # exclude ignored channels
        self.channels = list(channels.difference(ignore))

    @abc.abstractmethod
    def _get_events_pipeline(self, dataset):
        pass


class BaseParadigm(BaseProcessing):
    """Base class for paradigms.

    Parameters
    ----------

    events : list of str or None
        Events to use for epoching. If None, default to all events defined in
        the dataset. Defaults to ``None``.

    scorer : str, callable, or None
        Sklearn-compatible string or a compatible sklearn scorer.
        If None, and n_classes==2 use the roc_auc, else use accuracy.
        Defaults to ``None``.
    """

    def __init__(
        self,
        filters,
        events: Optional[List[str]] = None,
        tmin=0.0,
        tmax=None,
        baseline=None,
        channels=None,
        resample=None,
        overlap=None,
        scorer=None,
        reject_by_annotation=True,
    ):
        super().__init__(
            filters=filters,
            channels=channels,
            baseline=baseline,
            resample=resample,
            tmin=tmin,
            tmax=tmax,
            overlap=overlap,
            reject_by_annotation=reject_by_annotation,
        )
        self.events = events

        # Normalize scorer (convert list of callables to dict)
        scorer = _normalize_scorer(scorer)

        if scorer is not None:
            try:
                check_scoring(None, scoring=scorer)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid scorer: {e}") from e

        self.scorer = scorer

    @property
    @abc.abstractmethod
    def scoring(self):
        """Property that defines scoring metric (e.g. ROC-AUC or accuracy
        or f-score), given as a sklearn-compatible string or a compatible
        sklearn scorer.
        """
        pass

    def _get_events_pipeline(self, dataset):
        event_id = self.used_events(dataset)
        if self.overlap is not None:
            tmax = (
                self.tmax
                if self.tmax is not None
                else (dataset.interval[1] - dataset.interval[0])
            )
            window_length = tmax - self.tmin
            return RawToEvents(
                event_id=event_id,
                interval=dataset.interval,
                overlap=self.overlap,
                window_length=window_length,
                tmin=self.tmin,
            )
        return RawToEvents(event_id=event_id, interval=dataset.interval)
