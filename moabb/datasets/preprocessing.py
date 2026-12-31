import logging
import os
from collections import OrderedDict
from enum import Enum
from operator import methodcaller
from typing import Dict, List, Tuple, Union

import mne
import numpy as np
from mne._fiff.constants import FIFF
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FunctionTransformer, Pipeline, _name_estimators
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from moabb.datasets._channel_pick import pick_channels_for_modalities


# Handle different scikit-learn versions for _VisualBlock import
# sklearn >= 1.6 moved _VisualBlock to sklearn.utils._repr_html.estimator
# sklearn < 1.6 has it in sklearn.utils._estimator_html_repr
try:
    from sklearn.utils._repr_html.estimator import _VisualBlock
except (ImportError, ModuleNotFoundError):
    try:
        from sklearn.utils._estimator_html_repr import _VisualBlock
    except (ImportError, ModuleNotFoundError):
        # Fallback: create a dummy _VisualBlock for older sklearn versions
        # that don't have HTML representation support
        _VisualBlock = None


log = logging.getLogger(__name__)


class FixedPipeline(Pipeline):
    """A Pipeline that is always considered fitted.

    This is useful for pre-processing pipelines that don't require fitting,
    as they only apply fixed transformations (e.g., filtering, epoching).
    This avoids the FutureWarning from sklearn 1.8+ about unfitted pipelines.
    """

    def __sklearn_is_fitted__(self):
        """Return True to indicate this pipeline is always considered fitted."""
        return True

    def __repr__(self):
        step_names = [
            f"{self._step_label(n)}: {e.__class__.__name__}" for n, e in self.steps
        ]
        return f"FixedPipeline([{' -> '.join(step_names)}])"

    @staticmethod
    def _step_label(name):
        """Convert a step name (possibly a StepType enum) to a display string."""
        key = name.value if isinstance(name, Enum) else str(name)
        return key.capitalize()

    @property
    def named_steps(self):
        """Access the steps by name, converting non-string keys to strings.

        Overrides :attr:`sklearn.pipeline.Pipeline.named_steps` so that
        :class:`~moabb.datasets.bids_interface.StepType` enum keys (used
        instead of plain strings) don't crash sklearn's ``Bunch(**dict(steps))``.
        """
        return Bunch(**{self._step_label(k): v for k, v in self.steps})

    def get_params(self, deep=True):
        # Temporarily convert enum keys to strings so super().get_params()
        # generates consistent deep keys (e.g. "Raw__param" not "StepType.RAW__param").
        orig_steps = self.steps
        self.steps = [(self._step_label(n), e) for n, e in orig_steps]
        try:
            params = super().get_params(deep=deep)
        finally:
            self.steps = orig_steps
        return params

    def _sk_visual_block_(self):
        if _VisualBlock is None:
            return NotImplemented

        # Flatten single-step wrappers: if this pipeline has exactly one step
        # and that step is itself a pipeline, delegate to the inner pipeline's
        # visual block so we don't show an empty nesting level.
        if len(self.steps) == 1:
            _, only_step = self.steps[0]
            if isinstance(only_step, Pipeline) and hasattr(
                only_step, "_sk_visual_block_"
            ):
                return only_step._sk_visual_block_()

        def _step_short_name(est):
            """One-line name for a step estimator."""
            if est is None or est == "passthrough":
                return "passthrough"
            if hasattr(est, "_display_name"):
                return est._display_name
            return est.__class__.__name__

        names = []
        for n, e in self.steps:
            label = self._step_label(n)
            names.append(f"{label}: {_step_short_name(e)}")

        estimators = [e for _, e in self.steps]
        name_details = [_step_short_name(e) for e in estimators]
        return _VisualBlock(
            "serial",
            estimators,
            names=names,
            name_details=name_details,
            dash_wrapped=False,
        )

    def find_steps(self, step_type):
        """Return ``(index, transformer)`` tuples for all steps matching *step_type*.

        Parameters
        ----------
        step_type : StepType
            The step type to search for.

        Returns
        -------
        list of (int, transformer)
            Matching steps. Empty list if none found.
        """
        return [
            (i, transformer)
            for i, (st, transformer) in enumerate(self.steps)
            if st == step_type
        ]

    def insert_step(self, step_type, transformer, *, after=None, before=None, index=None):
        """Insert a new step into the pipeline.

        Exactly one of *after*, *before*, or *index* must be given.

        Parameters
        ----------
        step_type : StepType
            The type tag for the new step.
        transformer : estimator
            The transformer to insert.
        after : StepType, optional
            Insert after the **last** step of this type.
        before : StepType, optional
            Insert before the **first** step of this type.
        index : int, optional
            Insert at this position (same semantics as ``list.insert``).

        Returns
        -------
        self
            For chaining.

        Raises
        ------
        ValueError
            If zero or more than one positioning argument is given, or if
            the referenced *after*/*before* StepType is not found.
        """
        n_pos = sum(x is not None for x in (after, before, index))
        if n_pos != 1:
            raise ValueError(
                "Exactly one of 'after', 'before', or 'index' must be given."
            )

        if after is not None:
            matches = self.find_steps(after)
            if not matches:
                raise ValueError(f"No steps of type {after!r} found in pipeline.")
            pos = matches[-1][0] + 1
        elif before is not None:
            matches = self.find_steps(before)
            if not matches:
                raise ValueError(f"No steps of type {before!r} found in pipeline.")
            pos = matches[0][0]
        else:
            pos = index

        self.steps.insert(pos, (step_type, transformer))
        return self

    def remove_step(self, *, index=None, step_type=None):
        """Remove one or more steps from the pipeline.

        Exactly one of *index* or *step_type* must be given.

        Parameters
        ----------
        index : int, optional
            Remove the step at this position.
        step_type : StepType, optional
            Remove **all** steps of this type.

        Returns
        -------
        self
            For chaining.

        Raises
        ------
        ValueError
            If zero or more than one argument is given, if the referenced
            *step_type* is not found, or if removal would empty the pipeline.
        """
        n_pos = sum(x is not None for x in (index, step_type))
        if n_pos != 1:
            raise ValueError("Exactly one of 'index' or 'step_type' must be given.")

        if step_type is not None:
            matches = self.find_steps(step_type)
            if not matches:
                raise ValueError(f"No steps of type {step_type!r} found in pipeline.")
            if len(matches) == len(self.steps):
                raise ValueError("Cannot remove all steps from the pipeline.")
            for i, _ in reversed(matches):
                del self.steps[i]
        else:
            if len(self.steps) == 1:
                raise ValueError("Cannot remove all steps from the pipeline.")
            if not isinstance(index, int):
                raise ValueError(f"'index' must be an int, got {type(index).__name__}.")
            n_steps = len(self.steps)
            if not -n_steps <= index < n_steps:
                raise ValueError(
                    f"'index' {index} out of range for pipeline with {n_steps} steps."
                )
            del self.steps[index]

        return self


def make_fixed_pipeline(*steps, memory=None, verbose=False):
    """Create a FixedPipeline that is always considered fitted.

    This is a drop-in replacement for sklearn's make_pipeline that creates
    a pipeline marked as fitted, suitable for fixed transformations.

    Parameters
    ----------
    *steps : list of estimators
        List of (name, transform) tuples that are chained in the pipeline.
    memory : str or object with the joblib.Memory interface, default=None
        Used to cache the fitted transformers of the pipeline.
    verbose : bool, default=False
        If True, the time elapsed while fitting each step will be printed.

    Returns
    -------
    p : FixedPipeline
        A FixedPipeline object.
    """

    return FixedPipeline(_name_estimators(steps), memory=memory, verbose=verbose)


def _is_none_pipeline(pipeline):
    """Check if a pipeline is the result of make_pipeline(None)"""
    return (
        isinstance(pipeline, Pipeline)
        and pipeline.steps[0][1] is None
        and len(pipeline) == 1
    )


def _unsafe_pick_events(events, include):
    try:
        return mne.pick_events(events, include=include)
    except RuntimeError as e:
        if str(e) == "No events found":
            return np.zeros((0, 3), dtype="int32")
        raise e


_REST_LABEL = -1


def _insert_rest_events(events, task_duration_samples, interval_start_samples=0):
    """Insert rest events in gaps between consecutive task trials.

    Adds rest events between trials and after the last trial so that
    the sliding window can cover the trial timeline.

    Parameters
    ----------
    events : ndarray of shape (n_events, 3)
        Task events sorted by onset (cue onsets).
    task_duration_samples : int
        Duration of each task trial in samples.
    interval_start_samples : int
        Offset from cue onset to actual task start, in samples.
        For datasets where ``interval[0] != 0`` (e.g. ``interval=(2, 6)``),
        this shifts the task segment to ``[cue + offset, cue + offset + duration]``.

    Returns
    -------
    all_events : ndarray of shape (n_all_events, 3)
        Merged task + rest events, sorted by onset.
    """
    rest = []
    for i in range(len(events)):
        # Task segment starts at cue + interval_start_samples
        task_start = events[i, 0] + interval_start_samples
        task_end = task_start + task_duration_samples

        # Pre-task rest: from cue onset to task start (if interval_start > 0)
        if interval_start_samples > 0:
            rest.append([events[i, 0], 0, _REST_LABEL])

        # Post-task rest: from task end to next trial's task start
        if i + 1 < len(events):
            next_task_start = events[i + 1, 0] + interval_start_samples
        else:
            next_task_start = task_end + 1
        if next_task_start > task_end:
            rest.append([task_end, 0, _REST_LABEL])

    # Move task event onsets to actual task start positions
    events = events.copy()
    events[:, 0] += interval_start_samples

    if not rest:
        return events
    rest = np.array(rest, dtype=events.dtype)
    merged = np.vstack([events, rest])
    return merged[merged[:, 0].argsort()]


def _generate_sliding_window_events(
    events, window_length, overlap, sfreq, interval, tmin=0.0
):
    """Generate sliding window events from original trial events.

    Simulates a pseudo-online BCI scenario by sliding a fixed-size window
    across the trial timeline starting from the first event onset (task + rest
    periods). Each window
    is assigned the label of whichever class occupies the majority of the
    window. Rest-labeled windows are kept in the output and expected to be
    filtered out downstream by ``_unsafe_pick_events``.

    The timeline is reconstructed as a continuous sequence of segments::

        [task_1] [rest] [task_2] [rest] ... [task_N] [rest]

    where rest periods are inferred from the gaps between consecutive
    task trials using the dataset ``interval``.

    Parameters
    ----------
    events : ndarray of shape (n_events, 3)
        Original MNE-style events array (task events only, sorted by onset).
    window_length : float
        Window length in seconds (typically ``tmax - tmin``).
    overlap : float
        Overlap percentage (0-100). Controls how much consecutive windows
        overlap. For example, 50 means each window shares half its length
        with the previous one.
    sfreq : float
        Sampling frequency in Hz.
    interval : tuple of (float, float)
        Dataset interval ``(tmin, tmax)`` in seconds, used to compute task
        trial duration and infer where rest periods fall.
    tmin : float
        Start time of the epoch relative to the dataset interval, in seconds.
        Used together with ``interval[0]`` to compute the epoch offset so that
        the label voting window aligns with the actual extracted data.

    Returns
    -------
    events_new : ndarray of shape (n_new_events, 3)
        New events array with sliding window onsets and majority-vote labels.
        Contains both task-labeled and rest-labeled (``_REST_LABEL``) windows.
    """
    if len(events) == 0:
        return np.zeros((0, 3), dtype="int32")

    window_samples = int(round(window_length * sfreq))
    if window_samples <= 0:
        raise ValueError("Window length must be strictly positive")

    # Compute task trial duration from the dataset interval and determine
    # the end of the last trial (used to bound the sliding window range).
    task_duration_samples = int(round((interval[1] - interval[0]) * sfreq))
    interval_start_samples = int(round(interval[0] * sfreq))

    # The epoch offset accounts for the fact that epoch extraction uses
    # tmin + interval[0] as the actual start time. This offset aligns the
    # label voting window with the data that will actually be extracted.
    epoch_offset_samples = int(round((tmin + interval[0]) * sfreq))

    last_task_end = int(events[-1, 0]) + interval_start_samples + task_duration_samples

    # Insert synthetic rest events in the gaps between trials (and after
    # the last trial) so the sliding window can traverse rest periods too.
    events = _insert_rest_events(events, task_duration_samples, interval_start_samples)

    # Stride = how far the window advances each step.
    # overlap=50 with a 750-sample window gives stride=375.
    stride_samples = int(round(window_samples * (1.0 - overlap / 100.0)))
    stride_samples = max(1, stride_samples)

    # Generate all candidate window start positions. Windows are allowed
    # to start anywhere from the first event up to one stride before the
    # last task trial ends, so the last trial is fully covered.
    first_onset = int(events[0, 0])
    max_start = last_task_end - stride_samples
    if max_start < first_onset:
        return np.zeros((0, 3), dtype="int32")

    onsets = np.arange(first_onset, max_start + 1, stride_samples, dtype="int32")

    # Build arrays of segment boundaries (transitions) and their labels.
    # Each event marks the start of a new segment that extends until the
    # next event. Example: transitions=[0, 1000, 1500, 2500] means
    # segment 0 runs from sample 0 to 999, segment 1 from 1000 to 1499, etc.
    transitions = events[:, 0].astype(np.int64, copy=False)
    labels = events[:, 2].astype(np.int32, copy=False)
    n_trans = len(transitions)

    vote_starts = onsets.astype(np.int64) + epoch_offset_samples
    vote_ends = vote_starts + window_samples
    start_segs = np.searchsorted(transitions, vote_starts, side="right") - 1
    end_segs = np.searchsorted(transitions, vote_ends, side="left") - 1

    out_labels = np.empty(len(onsets), dtype="int32")
    same_seg_mask = (start_segs >= 0) & (start_segs == end_segs)
    out_labels[same_seg_mask] = labels[start_segs[same_seg_mask]]

    multi_indices = np.flatnonzero(~same_seg_mask)
    for idx in multi_indices:
        vote_start = int(vote_starts[idx])
        vote_end = int(vote_ends[idx])
        seg_idx = int(start_segs[idx])
        durations_by_label = {}

        if seg_idx < 0:
            # vote_start is before the first transition -- treat as rest
            pre_samples = int(transitions[0]) - vote_start
            durations_by_label[_REST_LABEL] = pre_samples
            seg_start = int(transitions[0])
            seg_idx = 0
        else:
            seg_start = vote_start

        # Walk through all segment boundaries that fall inside this window,
        # accumulating how many samples each label occupies.
        while seg_idx + 1 < n_trans and transitions[seg_idx + 1] < vote_end:
            current_label = int(labels[seg_idx])
            next_transition = int(transitions[seg_idx + 1])
            durations_by_label[current_label] = durations_by_label.get(
                current_label, 0
            ) + (next_transition - seg_start)
            seg_start = next_transition
            seg_idx += 1

        # Account for the final segment (from last transition to window end).
        last_label = int(labels[seg_idx])
        durations_by_label[last_label] = durations_by_label.get(last_label, 0) + (
            vote_end - seg_start
        )

        # Pick the label that occupies the most samples in this window.
        # On ties, favor task labels over rest so that boundary windows
        # are more likely to retain a meaningful class label.
        out_labels[idx] = max(
            durations_by_label,
            key=lambda lbl: (durations_by_label[lbl], lbl != _REST_LABEL),
        )

    events_new = np.zeros((len(onsets), 3), dtype="int32")
    if len(onsets) > 0:
        events_new[:, 0] = onsets
        events_new[:, 2] = out_labels

    return events_new


class ForkPipelines(TransformerMixin, BaseEstimator):
    def __init__(self, transformers: List[Tuple[str, Union[Pipeline, TransformerMixin]]]):
        for _, t in transformers:
            assert hasattr(t, "transform")
        self.transformers = transformers
        self._is_fitted = True

    def __repr__(self):
        branches = ", ".join(n for n, _ in self.transformers)
        return f"ForkPipelines([{branches}])"

    def transform(self, X, y=None):
        return OrderedDict([(n, t.transform(X)) for n, t in self.transformers])

    def fit(self, X, y=None):
        for _, t in self.transformers:
            t.fit(X)
        return self

    def __sklearn_is_fitted__(self):
        """Return True to indicate this transformer is always considered fitted."""
        return True

    def _sk_visual_block_(self):
        """Tell sklearn's diagrammer to lay us out in parallel."""
        if _VisualBlock is None:
            return NotImplemented
        names, estimators = zip(*self.transformers)
        clean_estimators = []
        display_names = []
        for n, e in zip(names, estimators):
            if _is_none_pipeline(e):
                clean_estimators.append("passthrough")
                display_names.append(f"{n} (passthrough)")
            else:
                clean_estimators.append(e)
                display_names.append(n)
        return _VisualBlock(
            kind="parallel",
            estimators=clean_estimators,
            names=display_names,
            name_caption=self.__class__.__name__,
            dash_wrapped=True,
        )


class FixedTransformer(TransformerMixin, BaseEstimator):
    def __init__(self):
        self._is_fitted = True
        # fixing transformers that are not fitted
        # to avoid the warning "This estimator has not been fitted yet"
        # when using the pipeline

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        """Return True to indicate this transformer is always considered fitted."""
        return True

    def _get_visual_name(self):
        """Short display name for sklearn pipeline diagrams."""
        return self.__class__.__name__

    def _get_visual_details(self):
        """One-line summary for sklearn pipeline diagrams (shown below the name)."""
        return None

    def _sk_visual_block_(self):
        if _VisualBlock is None:
            return NotImplemented
        name = self._get_visual_name()
        details = self._get_visual_details()
        if details:
            name = f"{name}\n{details}"
        return _VisualBlock(
            kind="single",
            estimators=self,
            names=name,
            name_details=str(self.get_params()),
            dash_wrapped=False,
        )


def _event_codes(value):
    return value if isinstance(value, (list, tuple, np.ndarray)) else (value,)


def _get_event_id_values(event_id):
    if not event_id:
        return []
    return [int(code) for value in event_id.values() for code in _event_codes(value)]


def _annotation_event_id(event_id):
    # A class-name annotation carries no information about its original trigger.
    # Use the first configured code to represent the class in MNE's events array.
    mapping = {}
    for name, value in event_id.items():
        codes = _event_codes(value)
        if len(codes):
            if not isinstance(codes[0], (int, np.integer)):
                raise ValueError("Annotation event codes must be integers.")
            mapping[name] = int(codes[0])
    return mapping


def _get_stim_channels(info):
    """Fast-path stim channel lookup avoiding MNE config file lock when possible."""
    if "MNE_STIM_CHANNEL" in os.environ or "MNE_STIM_CHANNEL_1" in os.environ:
        return mne.utils._get_stim_channel(None, info, raise_error=False)
    chs = [ch["ch_name"] for ch in info["chs"] if ch["kind"] == FIFF.FIFFV_STIM_CH]
    if chs:
        return chs
    if "STI 014" in info["ch_names"]:
        return ["STI 014"]
    return []


def _format_event_names(event_id):
    """Return a comma-separated string of event names from an event_id dict."""
    return ", ".join(event_id.keys())


def _compute_events_desc(event_id):
    return {
        code: name for name, value in event_id.items() for code in _event_codes(value)
    }


def _is_preserved_annotation(description) -> bool:
    """Return True for annotations that must survive event re-derivation.

    :class:`SetRawAnnotations` rebuilds annotations from the trial triggers and
    therefore drops every annotation already present on the raw. Some
    annotations, however, carry information that is *not* encoded in the
    triggers and must be kept:

    - any "bad" segment (description starting with ``"bad"``, case-insensitive),
      which is MNE's convention for spans excluded by ``reject_by_annotation``
      (e.g. ``"BAD_artifact"`` from the BNCI loaders, ``"BAD boundary"`` from
      run concatenation);
    - zero-duration ``"EDGE boundary"`` markers (case-insensitive), which
      loaders put at the joins between stored trials so that filtering does
      not cross them;
    - the non-rejecting ``"bnci_artifact"`` marker added in ``annotate`` mode,
      kept so downstream code can still inspect flagged trials.
    """
    desc = str(description)
    return (
        desc.lower().startswith("bad")
        or desc.lower() == "edge boundary"
        or desc == "bnci_artifact"
    )


def _strip_non_preserved_annotations(raw):
    """Drop non-preserved annotations in place, keeping BAD/EDGE/bnci_artifact."""
    anns = raw._annotations
    if anns is None or len(anns) == 0:
        return
    descs = set(anns.description)
    if not any(_is_preserved_annotation(d) for d in descs):
        raw.set_annotations(None)
    elif not all(_is_preserved_annotation(d) for d in descs):
        drop = [
            i for i, d in enumerate(anns.description) if not _is_preserved_annotation(d)
        ]
        anns.delete(drop)


class SetRawAnnotations(FixedTransformer):
    """Derive trial markers on ``Raw`` and set them as MNE :class:`mne.Annotations`.

    Uses :func:`mne.find_events` or :func:`mne.events_from_annotations` to read triggers,
    then :func:`mne.annotations_from_events` and :meth:`mne.io.BaseRaw.set_annotations`.
    If no events remain after filtering, annotations are not set (see implementation).
    """

    def __init__(self, event_id, interval: Tuple[float, float]):
        super().__init__()
        assert isinstance(event_id, dict)  # not None
        self.event_id = event_id
        values = _get_event_id_values(self.event_id)
        if len(np.unique(values)) != len(values):
            raise ValueError("Duplicate event code")
        self.interval = interval

    @property
    def event_desc(self):
        # Derived on access: CompoundDataset reassigns ``event_id`` per subject.
        return _compute_events_desc(self.event_id)

    def __repr__(self):
        events = _format_event_names(self.event_id)
        return f"SetRawAnnotations([{events}])"

    def _get_visual_details(self):
        events = _format_event_names(self.event_id)
        return f"events: [{events}] | interval: {list(self.interval)}"

    def transform(self, raw, y=None):
        duration = self.interval[1] - self.interval[0]
        sfreq = float(raw.info["sfreq"])
        offset = int(self.interval[0] * sfreq)
        stim_channels = _get_stim_channels(raw.info)
        has_annotation_extras = False

        # Check for annotation extras before events extraction potentially
        # destroys the original annotations.  This works regardless of
        # whether a stim channel is present.
        orig_time = raw.annotations.orig_time if raw.annotations else None
        orig_extras = (
            getattr(raw.annotations, "extras", None) if raw.annotations else None
        )
        if orig_extras is not None and any(orig_extras):
            has_annotation_extras = True
            # Match mne.events_from_annotations: undated onsets already
            # include the first sample of the recording.
            samples = raw.time_as_index(
                raw.annotations.onset, use_rounding=True, origin=orig_time
            )
            if orig_time is not None:
                samples += raw.first_samp
            extras_by_sample = {
                int(sample): extra
                for sample, extra, desc in zip(
                    samples, orig_extras, raw.annotations.description
                )
                if extra and not _is_preserved_annotation(desc)
            }

        # Preserve artifact / bad-segment annotations (e.g. per-trial BNCI
        # artifact flags). ``set_annotations`` below replaces every annotation
        # with the event-derived ones, so capture these first (keeping their
        # onset, duration, description and extras) and re-attach them afterwards
        # so ``reject_by_annotation`` still sees them at epoching time.
        preserved = None
        if raw.annotations:
            keep_idx = [
                i
                for i, desc in enumerate(raw.annotations.description)
                if _is_preserved_annotation(desc)
            ]
            if keep_idx:
                preserved = raw.annotations[keep_idx]

        if len(stim_channels) == 0:
            if raw.annotations is None:
                log.warning(
                    "No stim channel nor annotations found, skipping setting annotations."
                )
                return raw
            try:
                events, _ = mne.events_from_annotations(
                    raw, event_id=_annotation_event_id(self.event_id), verbose=False
                )
            except ValueError as e:
                if str(e) != "Could not find any of the events you specified.":
                    raise
                events = np.zeros((0, 3), dtype="int32")
        else:
            events = mne.find_events(
                raw, stim_channel=stim_channels, shortest_event=0, verbose=False
            )
        events = _unsafe_pick_events(events, include=_get_event_id_values(self.event_id))
        events[:, 0] += offset
        if len(events) != 0:
            onsets = (events[:, 0] - raw.first_samp) / sfreq
            durations = np.full(len(events), duration, dtype=float)
            event_desc = self.event_desc
            descriptions = [event_desc[int(c)] for c in events[:, 2]]
            # Onsets are relative to the first sample, as with ``orig_time=None``.
            annotations = mne.Annotations(onsets, durations, descriptions)

            # Transfer extras from original annotations to new ones
            if has_annotation_extras:
                new_extras = []
                for event in events:
                    orig_sample = event[0] - offset
                    new_extras.append(extras_by_sample.get(orig_sample, {}))
                annotations.extras = new_extras

            if preserved is not None:
                # Combine onsets relative to the start of the raw before
                # set_annotations adds first_time.
                annotations.append(
                    preserved.onset - raw.first_time,
                    preserved.duration,
                    preserved.description,
                    ch_names=preserved.ch_names,
                    extras=preserved.extras,
                )
            raw.set_annotations(annotations)
        else:
            log.warning("No events found, skipping setting annotations.")
        return raw


class RawToEvents(FixedTransformer):
    """
    Extract an ``(n_events, 3)`` MNE events array from ``Raw`` via :func:`mne.find_events`
    or :func:`mne.events_from_annotations` (see ``_find_events``).

    Always returns an array for shape (n_events, 3), even if no events found.

    When ``overlap`` and ``window_length`` are provided, generates overlapping
    sliding window events from the original trial events instead.

    Parameters
    ----------
    event_id : dict
        Mapping of event names to a code or a list of codes. A stimulus
        channel retains the recorded code. When only a class-name annotation
        is available, its first configured code represents the class.
    interval : tuple of (float, float)
        Dataset interval.
    overlap : float | None
        Overlap percentage (0-100). If None, no sliding window is applied.
    window_length : float | None
        Window length in seconds. Required when overlap is not None.
    """

    def __init__(
        self,
        event_id: dict[str, Union[int, List[int]]],
        interval: Tuple[float, float],
        overlap=None,
        window_length=None,
        tmin=0.0,
    ):
        super().__init__()
        assert isinstance(event_id, dict)  # not None
        self.event_id = event_id
        self.interval = interval
        self.overlap = overlap
        self.window_length = window_length
        self.tmin = tmin
        if self.overlap is not None and self.window_length is None:
            raise ValueError("window_length must be provided when overlap is set")
        if self.overlap is not None:
            try:
                overlap_value = float(self.overlap)
            except (TypeError, ValueError) as err:
                raise TypeError(
                    f"overlap must be a number in [0, 100), got {self.overlap!r}"
                ) from err
            if not (0.0 <= overlap_value < 100.0):
                raise ValueError(f"overlap must be in [0, 100), got {self.overlap!r}")
            self.overlap = overlap_value

    def __repr__(self):
        extra = f", overlap={self.overlap}%" if self.overlap is not None else ""
        return f"RawToEvents({list(self.interval)}{extra})"

    def _get_visual_details(self):
        events = _format_event_names(self.event_id)
        parts = [f"[{events}]", f"interval: {list(self.interval)}"]
        if self.overlap is not None:
            parts.append(f"overlap: {self.overlap}%")
            parts.append(f"window: {self.window_length}s")
        return " | ".join(parts)

    def _find_events(self, raw):
        stim_channels = _get_stim_channels(raw.info)
        if len(stim_channels) > 0:
            # returns empty array if none found
            events = mne.find_events(
                raw, stim_channel=stim_channels, shortest_event=0, verbose=False
            )
        else:
            try:
                events, _ = mne.events_from_annotations(
                    raw, event_id=_annotation_event_id(self.event_id), verbose=False
                )
                offset = int(self.interval[0] * raw.info["sfreq"])
                events[:, 0] -= offset  # return the original events onset
            except ValueError as e:
                if str(e) == "Could not find any of the events you specified.":
                    return np.zeros((0, 3), dtype="int32")
                raise e
        return events

    def transform(self, raw, y=None):
        events = self._find_events(raw)
        include = _get_event_id_values(self.event_id)
        events = _unsafe_pick_events(events, include)
        if self.overlap is not None and len(events) >= 1:
            sfreq = raw.info["sfreq"]
            events = _generate_sliding_window_events(
                events,
                self.window_length,
                self.overlap,
                sfreq,
                self.interval,
                tmin=self.tmin,
            )
            events = _unsafe_pick_events(events, include)
        return events


def _is_binary_p300(event_id):
    return (
        event_id.keys() == {"Target", "NonTarget"}
        and isinstance(event_id["Target"], list)
        and isinstance(event_id["NonTarget"], list)
    )


class RawToEventsP300(RawToEvents):
    """Extract P300 events and optionally merge target and non-target trigger codes."""

    def __init__(self, event_id, interval, ignore_relabelling=False):
        self.ignore_relabelling = ignore_relabelling
        super().__init__(event_id, interval)

    def __repr__(self):
        return f"RawToEventsP300({list(self.interval)})"

    def transform(self, raw, y=None):
        events = self._find_events(raw)
        if self.ignore_relabelling or not _is_binary_p300(self.event_id):
            return _unsafe_pick_events(events, _get_event_id_values(self.event_id))
        target = np.isin(events[:, 2], self.event_id["Target"])
        keep = target | np.isin(events[:, 2], self.event_id["NonTarget"])
        events = events[keep]
        events[:, 2] = target[keep]
        return events


class RawToFixedIntervalEvents(FixedTransformer):
    """Build synthetic events on a fixed grid (no MNE event finder); output is standard MNE ``events``."""

    def __init__(self, length, stride, start_offset, stop_offset, marker=1):
        super().__init__()
        self.length = length
        self.stride = stride
        self.start_offset = start_offset
        self.stop_offset = stop_offset
        self.marker = marker

    def __repr__(self):
        return f"RawToFixedIntervalEvents(length={self.length}, stride={self.stride})"

    def _get_visual_details(self):
        return f"length={self.length}s | stride={self.stride}s"

    def transform(self, raw: mne.io.BaseRaw, y=None):
        if not isinstance(raw, mne.io.BaseRaw):
            raise ValueError
        sfreq = raw.info["sfreq"]
        length_samples = int(round(self.length * sfreq))
        stride_samples = int(round(self.stride * sfreq))
        start_offset_samples = int(round(self.start_offset * sfreq))
        stop_offset_samples = (
            raw.n_times
            if self.stop_offset is None
            else int(round(self.stop_offset * sfreq))
        )
        stop_samples = stop_offset_samples - length_samples + raw.first_samp
        onset = np.arange(
            raw.first_samp + start_offset_samples, stop_samples, stride_samples
        )
        if len(onset) == 0:
            # no window fits: RawToEpochs raises "No events found" and the run is skipped
            return np.zeros((0, 3), dtype=int)
        events = np.empty((len(onset), 3), dtype=int)
        events[:, 0] = onset
        events[:, 1] = length_samples
        events[:, 2] = self.marker
        return events


class EpochsToEvents(FixedTransformer):
    """Pass through :attr:`mne.Epochs.events` (the ``(n_epochs, 3)`` integer event array)."""

    def __init__(self):
        super().__init__()

    def __repr__(self):
        return "EpochsToEvents"

    def _get_visual_name(self):
        return "Extract Labels (y)"

    def transform(self, epochs, y=None):
        return epochs.events


class EventsToLabels(FixedTransformer):
    """Map event type column ``events[:, 2]`` to string labels using ``event_id`` (pure Python / NumPy)."""

    def __init__(self, event_id):
        super().__init__()
        self.event_id = event_id

    def __repr__(self):
        return "EventsToLabels"

    def _get_visual_details(self):
        return _format_event_names(self.event_id)

    def transform(self, events, y=None):
        inv_events = _compute_events_desc(self.event_id)
        return [inv_events[e] for e in events[:, -1]]


class RawToEpochs(FixedTransformer):
    """Cut trials from continuous ``Raw`` using the :class:`mne.Epochs` constructor.

    ``transform`` calls :class:`mne.Epochs` with the given ``tmin``/``tmax``/``baseline``,
    channel picks, and optional bad-channel interpolation (:meth:`mne.io.BaseRaw.interpolate_bads`).
    """

    def __init__(
        self,
        event_id: Dict[str, Union[int, List[int]]],
        tmin: float,
        tmax: float,
        baseline: Tuple[float, float],
        channels: List[str] = None,
        interpolate_missing_channels: bool = False,
        return_all_modalities=False,
        reject_by_annotation: bool = True,
    ):
        super().__init__()
        assert isinstance(event_id, dict)  # not None
        self.event_id = event_id
        self.tmin = tmin
        self.tmax = tmax
        self.baseline = baseline
        self.channels = channels
        self.interpolate_missing_channels = interpolate_missing_channels
        self.return_all_modalities = return_all_modalities
        self.reject_by_annotation = reject_by_annotation

    def __repr__(self):
        return f"RawToEpochs(tmin={self.tmin}, tmax={self.tmax})"

    def _get_visual_details(self):
        events = _format_event_names(self.event_id)
        parts = [f"[{events}]", f"tmin={self.tmin}", f"tmax={self.tmax}"]
        if self.baseline is not None:
            parts.append(f"baseline={self.baseline}")
        if self.channels is not None:
            parts.append(f"{len(self.channels)} ch")
        return " | ".join(parts)

    def transform(self, X, y=None):
        raw = X["raw"]
        events = X["events"]
        if len(events) == 0:
            raise ValueError("No events found")
        if not isinstance(raw, mne.io.BaseRaw):
            raise ValueError("raw must be a mne.io.BaseRaw")

        if self.channels is None:
            picks = pick_channels_for_modalities(raw.info, self.return_all_modalities)
        else:
            available_channels = raw.info["ch_names"]
            missing_channels = list(set(self.channels).difference(available_channels))
            if self.interpolate_missing_channels and missing_channels:
                # add_reference_channels and interpolate_bads need loaded data
                raw.load_data()

                # Remove montage before adding channels to avoid
                # "Location for this channel is unknown" warning,
                # then re-apply it after.
                existing_montage = raw.get_montage()
                raw.set_montage(None)

                try:
                    raw.add_reference_channels(missing_channels)
                except IndexError:
                    # Index error can occurs if the channels we add are not part of this epoch montage
                    # Then log a warning
                    montage = raw.info["dig"]
                    log.warning(
                        f"Montage disabled as one of these channels, {missing_channels}, is not part of the montage {montage}"
                    )
                    # and disable the montage
                    raw.info.pop("dig")
                    existing_montage = None
                    # run again with montage disabled
                    raw.add_reference_channels(missing_channels)

                # Re-apply montage so channels that exist in it get positions
                if existing_montage is not None:
                    raw.set_montage(existing_montage, on_missing="ignore")

                # Trick: mark these channels as bad
                raw.info["bads"].extend(missing_channels)
                # ...and use mne bad channel interpolation to generate the value of the missing channels
                try:
                    raw.interpolate_bads(origin="auto", on_bad_position="ignore")
                except ValueError:
                    # use default origin if montage info not available
                    raw.interpolate_bads(origin=(0, 0, 0.04), on_bad_position="ignore")
                # update the name of the available channels
                available_channels = self.channels

            picks = mne.pick_channels(
                available_channels, include=self.channels, ordered=True
            )
            assert len(picks) == len(self.channels)

        raw_annotations = raw._annotations
        reject_by_annotation = bool(
            self.reject_by_annotation
            and raw_annotations is not None
            and len(raw_annotations) > 0
            and any(
                str(desc).lower().startswith("bad")
                for desc in raw_annotations.description
            )
        )

        epochs = mne.Epochs(
            raw,
            events,
            event_id=_get_event_id_values(self.event_id),
            tmin=self.tmin,
            tmax=self.tmax,
            proj=False,
            baseline=self.baseline,
            preload=True,
            verbose=False,
            picks=picks,
            event_repeated="drop",
            on_missing="ignore",
            reject_by_annotation=reject_by_annotation,
        )
        if len(epochs) == 0:
            reasons = sorted(
                {
                    reason
                    for entry in epochs.drop_log
                    for reason in entry
                    if reason and reason != "IGNORED"
                }
            )
            detail = f" ({', '.join(reasons)})" if reasons else ""
            raise ValueError(f"All epochs were dropped{detail}")
        epochs.reject_by_annotation = self.reject_by_annotation
        return epochs


class NamedFunctionTransformer(FunctionTransformer):
    """Like :class:`sklearn.preprocessing.FunctionTransformer` but with a readable ``repr``.

    Used here mainly to wrap **MNE** methods on ``BaseRaw`` (e.g. ``filter``, ``crop``,
    ``resample``) passed via :class:`operator.methodcaller`, so pipeline diagrams stay legible.
    """

    def __init__(self, func, *, display_name=None, validate=False, **kwargs):
        super().__init__(func=func, validate=validate, **kwargs)
        self.display_name = display_name
        self._display_name = display_name or getattr(func, "__name__", "<func>")
        self._kwargs = {"name": getattr(func, "__name__", "<func>")}

    def __repr__(self):
        return self._display_name

    def _sk_visual_block_(self):
        if _VisualBlock is None:
            return NotImplemented
        return _VisualBlock(
            kind="single",
            estimators=self,
            names=self._display_name,
            name_details=str(self._kwargs),
            dash_wrapped=False,
        )


def _identity(raw):
    return raw


def get_filter_pipeline(fmin, fmax):
    """Return a pipeline step that applies MNE band-pass filtering to ``Raw``.

    At transform time this invokes :meth:`mne.io.BaseRaw.filter` on the object
    (via :class:`operator.methodcaller`), i.e. ``raw.filter(l_freq=fmin, h_freq=fmax, ...)`` —
    not a sklearn or numpy implementation.

    Parameters
    ----------
    fmin : float
        Low cutoff frequency (Hz) passed as ``l_freq``.
    fmax : float
        High cutoff frequency (Hz) passed as ``h_freq``.
    """
    if fmin is None and fmax is None:
        return NamedFunctionTransformer(func=_identity, display_name="No Filter")

    # methodcaller: forwards to mne.io.BaseRaw.filter when the pipeline passes a Raw.
    return NamedFunctionTransformer(
        func=methodcaller(
            "filter", l_freq=fmin, h_freq=fmax, method="iir", picks="data", verbose=False
        ),
        display_name=f"Band Pass Filter ({fmin}–{fmax} Hz)",
    )


def get_crop_pipeline(tmin, tmax):
    """Return a pipeline step that applies MNE temporal cropping: :meth:`mne.io.BaseRaw.crop`."""
    return NamedFunctionTransformer(
        func=methodcaller("crop", tmin=tmin, tmax=tmax, verbose=False),
        display_name=f"Crop ({tmin}–{tmax} s)",
    )


def _n_times_in_window(tmin, tmax, sfreq):
    """Number of samples :class:`mne.Epochs` gives for ``[tmin, tmax]`` at ``sfreq``.

    MNE rounds both ends of the window to the nearest sample.
    """
    return int(round(tmax * sfreq)) - int(round(tmin * sfreq)) + 1


def _keep_first_samples(epochs, n_times):
    """Keep the first ``n_times`` samples of preloaded epochs (in place).

    :meth:`mne.Epochs.crop` selects samples by time, rounded on the grid of
    multiples of ``1 / sfreq``. When the first sample lies half a sample off
    that grid (e.g. ``tmin=0.0625`` s at 128 Hz resampled to 200 Hz) the
    rounding can keep or drop a sample at either end, so the first sample is
    moved to 0 s for the crop and the original times are restored after it.
    """
    if len(epochs.times) <= n_times:
        return epochs
    t0 = epochs.times[0]
    epochs.shift_time(0.0, relative=False)
    epochs.crop(
        tmax=(n_times - 1) / epochs.info["sfreq"], include_tmax=True, verbose=False
    )
    epochs.shift_time(t0, relative=False)
    return epochs


class _ResampleInWindow:
    """Resample, then keep at most ``n_times`` samples per epoch.

    A module-level class (not a closure) so that the pipeline can be pickled
    for parallel loading.
    """

    def __init__(self, sfreq, n_times):
        self.sfreq = sfreq
        self.n_times = n_times

    def __call__(self, inst):
        inst = inst.resample(sfreq=self.sfreq, verbose=False)
        if isinstance(inst, mne.BaseEpochs):
            inst = _keep_first_samples(inst, self.n_times)
        return inst

    def __repr__(self):
        return f"resample(sfreq={self.sfreq}, max_n_times={self.n_times})"


def get_resample_pipeline(sfreq, tmin=None, tmax=None):
    """Return a pipeline step that applies MNE resampling: ``inst.resample(sfreq)``.

    MNE gives ``round(n * sfreq / native_sfreq)`` samples for ``n`` samples
    at the native rate, so epochs of one window recorded at different native
    rates can differ in length, and upsampled epochs can end after the window:
    a 0-3 s epoch has 481 samples at 160 Hz and 601 at 200 Hz, but 385 samples
    at 128 Hz give 602 at 200 Hz, the last one at 3.005 s.

    Parameters
    ----------
    sfreq : float
        New sampling frequency (Hz).
    tmin, tmax : float | None
        Time window of the epochs (s). If both are given, resampled epochs keep
        at most ``round(tmax * sfreq) - round(tmin * sfreq) + 1`` samples, the
        number :class:`mne.Epochs` gives for this window at ``sfreq``: samples
        that resampling placed after the window are dropped. Downsampling by
        more than a factor of two can give one sample less (MNE rounds the
        resampled length down); nothing is padded. A ``Raw`` is only resampled.
    """
    if tmin is not None and tmax is not None:
        n_times = _n_times_in_window(tmin, tmax, sfreq)
        return NamedFunctionTransformer(
            func=_ResampleInWindow(sfreq, n_times),
            display_name=f"Resample ({sfreq} Hz, at most {n_times} samples)",
        )
    return NamedFunctionTransformer(
        func=methodcaller("resample", sfreq=sfreq, verbose=False),
        display_name=f"Resample ({sfreq} Hz)",
    )


class EuclideanAlignment(TransformerMixin, BaseEstimator):
    r"""Euclidean Alignment of trials (He & Wu, 2020).

    Euclidean Alignment (EA) removes the per-domain (subject / session /
    recording) covariance shift that makes a model trained on one set of
    recordings transfer poorly to another. It is the simplest member of a
    larger family of trial-alignment methods — others recenter on the
    Riemannian or log-Euclidean mean — and is the one most used with deep
    networks because it is cheap, label-free, and leaves the data as raw trials
    a network can ingest [He2020]_ [Junqueira2024]_.

    Each trial is whitened by the inverse square root of a single reference
    covariance,

    .. math::

        \bar{C} = \frac{1}{N} \sum_{i=1}^{N} C_i, \qquad
        \tilde{X}_i = \bar{C}^{-1/2} X_i ,

    where :math:`C_i` is the spatial covariance of trial :math:`X_i` and
    :math:`\bar{C}` is their **arithmetic (Euclidean) mean**. After alignment
    the trials share an identity-like average covariance, so the domain shift
    that lived in the second-order statistics is gone.

    The transformer is **inductive** by default: :meth:`fit` learns
    :math:`\bar{C}^{-1/2}` from the *training* trials and :meth:`transform`
    re-applies that same whitener to unseen trials, so no test information leaks
    into the alignment (the leakage that the transductive, fit-on-everything
    form silently introduces). Calling :meth:`fit_transform` on a single
    recording recovers the usual transductive, per-recording EA people
    hand-roll — same object, no second class.

    For leave-one-subject-out evaluation, request the training subject IDs
    and, optionally, unlabeled target calibration trials. Put EA first in
    the pipeline because :class:`~moabb.evaluations.CrossSubjectEvaluation`
    routes the raw calibration trials::

        from sklearn import config_context

        with config_context(enable_metadata_routing=True):
            ea = EuclideanAlignment().set_fit_request(
                subjects=True, X_target_unlabeled=True
            )

    During pipeline fitting, :meth:`fit_transform` whitens each training
    subject separately. Subsequent calls to :meth:`transform` use a single
    reference estimated from the target calibration trials (for example,
    with ``cv_kwargs={"calibration_size": 0.2}``). Without calibration, the
    reference for unseen trials comes from the pooled training data. Full
    target calibration is transductive because the same trials are scored.
    Use a distinct pipeline step name when comparing against pooled EA
    so the two configurations have separate results cache entries.

    Unlike :class:`pyriemann.transfer.TLCenter` (with ``metric="euclid"``),
    which recenters covariance *matrices* for a Riemannian classifier, this
    operates directly on the ``(n_trials, n_channels, n_times)`` trials, so it
    drops in front of any time-series model (CSP, EEGNet, ...).

    Parameters
    ----------
    estimator : str, default "lwf"
        Covariance estimator passed to
        :func:`pyriemann.geometry.covariance.covariances`. The shrinkage default
        ``"lwf"`` (Ledoit-Wolf) keeps the per-trial covariances symmetric
        positive-definite — and hence the reference mean invertible — even on
        short or noisy trials, where the plain sample covariance (``"scm"`` /
        ``"cov"``) can be ill-conditioned.

    Attributes
    ----------
    inv_sqrt_ref_ : ndarray, shape (n_channels, n_channels)
        Inverse square root :math:`\bar{C}^{-1/2}` of the reference mean
        covariance learned in :meth:`fit`; the whitening matrix applied in
        :meth:`transform`.

    See Also
    --------
    pyriemann.transfer.TLCenter

    Notes
    -----
    Accepts an :class:`mne.BaseEpochs` (read via ``get_data``) or an ndarray of
    shape ``(n_trials, n_channels, n_times)``; :meth:`transform` returns an
    ndarray of the same shape. ``pyriemann >= 0.11`` is already a hard moabb
    dependency, so this adds no new requirement.

    References
    ----------
    .. [He2020] He, H., & Wu, D. (2020). Transfer learning for brain-computer
       interfaces: A Euclidean space data alignment approach. *IEEE
       Transactions on Biomedical Engineering*, 67(2), 399-410.
       https://doi.org/10.1109/TBME.2019.2913914
    .. [Junqueira2024] Junqueira, B., Aristimunha, B., Chevallier, S., &
       de Camargo, R. Y. (2024). A systematic evaluation of Euclidean alignment
       with deep learning for EEG decoding. *Journal of Neural Engineering*,
       21(3), 036038. https://doi.org/10.1088/1741-2552/ad4f18
    """

    # Other pipeline steps can request transfer metadata without opting EA in.
    __metadata_request__fit = {"subjects": False, "X_target_unlabeled": False}

    def __init__(self, estimator="lwf"):
        self.estimator = estimator

    @staticmethod
    def _array(X):
        """Return trials as a float ``(n_trials, n_channels, n_times)`` ndarray."""
        if hasattr(X, "get_data"):  # mne Epochs
            X = X.get_data(copy=False)
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(
                "EuclideanAlignment expects trials shaped "
                f"(n_trials, n_channels, n_times), got a {X.ndim}D input."
            )
        return X

    def fit(self, X, y=None, *, subjects=None, X_target_unlabeled=None):
        """Learn the reference for unseen trials.

        Parameters
        ----------
        X : ndarray or Epochs, shape (n_trials, n_channels, n_times)
            Training trials.
        y : ignored
            Unused.
        subjects : array-like of shape (n_trials,), optional
            Training subject IDs. Grouping only affects the training output
            of `fit_transform`.
        X_target_unlabeled : ndarray or Epochs, optional
            Calibration trials from one target subject, with the same channels
            in the same order as X. If omitted, use all training trials.

        Returns
        -------
        self : EuclideanAlignment
            Fitted transformer.
        """
        self._fit(X, subjects, X_target_unlabeled, return_train=False)
        return self

    def fit_transform(self, X, y=None, *, subjects=None, X_target_unlabeled=None):
        """Fit as in :meth:`fit` and return aligned training trials.

        Each subject gets its own training reference when ``subjects`` is
        supplied. Otherwise all training trials share one reference. Target
        calibration trials never contribute to the training output.
        """
        return self._fit(X, subjects, X_target_unlabeled, return_train=True)

    def _fit(self, X, subjects, X_target_unlabeled, *, return_train):
        from pyriemann.geometry.base import invsqrtm
        from pyriemann.geometry.covariance import covariances

        X = self._array(X)
        if subjects is not None:
            import pandas as pd

            subjects = np.asarray(subjects, dtype=object)
            if subjects.shape != (len(X),) or pd.isna(subjects).any():
                raise ValueError("subjects must contain one subject ID per trial.")

        target = X
        if X_target_unlabeled is not None:
            target = self._array(X_target_unlabeled)
            if not len(target) or target.shape[1] != X.shape[1]:
                raise ValueError(
                    "X_target_unlabeled must be non-empty and have the same "
                    "number of channels as X."
                )

        ref = covariances(target, estimator=self.estimator)
        self.inv_sqrt_ref_ = invsqrtm(ref.mean(axis=0))
        if not return_train:
            return
        if subjects is None and X_target_unlabeled is None:
            return self.transform(X)

        # Reuse the training covariances if we already computed the pooled mean.
        covs = (
            ref
            if X_target_unlabeled is None
            else covariances(X, estimator=self.estimator)
        )
        if subjects is None:
            return invsqrtm(covs.mean(axis=0)) @ X

        aligned = np.empty_like(X)
        for subject in pd.unique(subjects):
            mask = subjects == subject
            aligned[mask] = invsqrtm(covs[mask].mean(axis=0)) @ X[mask]
        return aligned

    def transform(self, X):
        check_is_fitted(self, "inv_sqrt_ref_")
        # (n_chans, n_chans) @ (n_trials, n_chans, n_times) -> (n_trials, n_chans, n_times)
        return np.matmul(self.inv_sqrt_ref_, self._array(X))


def _validate_adaptive_threshold_params(upper_limit, lower_rank):
    """Validate hyperparameters for adaptive threshold trial rejection."""
    if isinstance(upper_limit, bool) or not isinstance(
        upper_limit, (int, float, np.number)
    ):
        raise ValueError(
            f"upper_limit must be a positive finite number, got {upper_limit!r}."
        )
    upper_limit_f = float(upper_limit)
    if not np.isfinite(upper_limit_f) or upper_limit_f <= 0.0:
        raise ValueError(
            f"upper_limit must be a positive finite number, got {upper_limit!r}."
        )

    if isinstance(lower_rank, bool) or not isinstance(lower_rank, (int, np.integer)):
        raise ValueError(f"lower_rank must be an integer >= 1, got {lower_rank!r}.")
    lower_rank_i = int(lower_rank)
    if lower_rank_i < 1:
        raise ValueError(f"lower_rank must be an integer >= 1, got {lower_rank!r}.")
    return upper_limit_f, lower_rank_i


def adaptive_threshold_reject(
    X, upper_limit: float = 1.2, lower_rank: int = 10, return_details: bool = False
):
    r"""Identify clean vs. artifacted EEG trials using Congedo's adaptive threshold.

    Implements the automatic amplitude thresholding method from ``Eegle.jl``
    (``Eegle.ERPs.reject`` / ``Eegle.Processing.globalFieldRMS``) and
    [Hajhassani2025]_.

    For each time sample :math:`t` of each trial :math:`k` across :math:`N`
    channels, the natural logarithm of the Global Field Root Mean Square
    (log-FRMS) is computed as

    .. math::

        \text{log-FRMS}_{k, t}
        = \ln \sqrt{\frac{1}{N} \sum_{c=1}^{N} X_{k, c, t}^2} .

    Let :math:`v` be the finite values of :math:`\text{log-FRMS}` across all
    trials sorted in ascending order (length :math:`n_s`), and :math:`w_l` be
    the trial length ``n_times``. The thresholds are defined as:

    - **Lower threshold** :math:`l`: the ``lower_rank``-th smallest value of
      :math:`v` (default 10th, i.e. ``v[9]``, a robust minimum estimator).
    - **Central tendency** :math:`m`: the mean of the :math:`2 w_l + 1` values
      of :math:`v` centered around :math:`\lfloor n_s / 2 \rfloor`.
    - **Upper threshold** :math:`h = m + (m - l) \cdot u`, where :math:`u` is
      ``upper_limit`` (default ``1.2``; values in ``[1.0, 1.6]`` are typical).

    A trial :math:`k` is rejected if either:

    1. :math:`\frac{1}{w_l}\sum_t \text{log-FRMS}_{k, t} < l` (flat / near-zero
       signal across the trial), or
    2. :math:`\max_t \text{log-FRMS}_{k, t} > h` (at least one high-amplitude
       artifact sample in the trial).

    Parameters
    ----------
    X : mne.BaseEpochs or array-like of shape (n_trials, n_channels, n_times)
        Epoched EEG data. Input is never mutated.
    upper_limit : float, default=1.2
        Positive multiplier :math:`u` controlling the upper threshold
        :math:`h = m + (m - l) u`. Smaller values reject more aggressively.
    lower_rank : int, default=10
        1-based rank into the ascending sorted finite log-FRMS values used as
        the robust lower threshold :math:`l`. Matches ``Eegle.jl``'s 10th order
        statistic by default.
    return_details : bool, default=False
        If ``True``, return ``(keep_mask, details)`` where ``details`` is a
        dictionary holding ``rejected_indices``, ``log_frms``, ``center``,
        ``lower_threshold``, ``upper_threshold``, ``rejected_low``, and
        ``rejected_high``.

    Returns
    -------
    keep_mask : ndarray of shape (n_trials,), dtype=bool
        Boolean mask where ``True`` indicates an accepted (clean) trial and
        ``False`` indicates a rejected trial.
    details : dict, optional
        Returned only when ``return_details=True``.

    See Also
    --------
    AdaptiveThresholdReject

    References
    ----------
    .. [Hajhassani2025] Hajhassani, D., Barthélemy, Q., Mattout, J., &
       Congedo, M. (2025). Improved Riemannian potato field: an Automatic
       Artifact Rejection Method for EEG. *Biomedical Signal Processing and
       Control*, 108505. https://doi.org/10.1016/j.bspc.2025.108505
       (HAL: hal-05248416).
    """
    upper_limit_f, lower_rank_i = _validate_adaptive_threshold_params(
        upper_limit, lower_rank
    )
    if isinstance(X, mne.BaseEpochs):
        ep = X if X.preload else X.copy()
        picks = "eeg" if "eeg" in ep.get_channel_types() else "data"
        arr = ep.get_data(picks=picks, exclude="bads", copy=False, verbose=False)
    else:
        arr = np.asarray(X)

    if arr.ndim != 3:
        raise ValueError(
            "adaptive_threshold_reject expects 3D data shaped "
            f"(n_trials, n_channels, n_times), got a {arr.ndim}D input."
        )
    if (
        np.iscomplexobj(arr)
        or arr.dtype == np.bool_
        or not np.issubdtype(arr.dtype, np.number)
    ):
        raise ValueError(
            f"Input data must be a real numeric array, got dtype {arr.dtype!r}."
        )

    arr = np.asarray(arr, dtype=np.float64)
    n_trials, n_channels, n_times = arr.shape
    if n_trials == 0 or n_channels == 0 or n_times == 0:
        raise ValueError(
            "adaptive_threshold_reject requires non-empty 3D data shaped "
            f"(n_trials, n_channels, n_times), got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input data contains NaN or infinite values.")

    n_samples = n_trials * n_times
    if n_samples < 2 * lower_rank_i:
        raise ValueError(
            f"Not enough time samples ({n_samples}) for lower_rank={lower_rank_i}; "
            f"need at least {2 * lower_rank_i} samples "
            "(n_trials * n_times >= 2 * lower_rank)."
        )

    frms = np.sqrt(np.mean(arr * arr, axis=1))
    with np.errstate(divide="ignore"):
        log_frms = np.log(frms)

    sorted_log_frms = np.sort(log_frms.ravel())
    finite_sorted = sorted_log_frms[np.isfinite(sorted_log_frms)]
    n_finite = len(finite_sorted)

    if n_finite == 0:
        center = -np.inf
        lower_threshold = -np.inf
        upper_threshold = np.inf
        rejected_low = np.zeros(n_trials, dtype=bool)
        rejected_high = np.zeros(n_trials, dtype=bool)
    else:
        lower_idx = min(lower_rank_i - 1, (n_finite - 1) // 2)
        lower_threshold = float(finite_sorted[lower_idx])

        # Matches Julia 1-based inclusive slice [ns÷2 - wl : ns÷2 + wl].
        mid = n_finite // 2
        start = max(0, mid - n_times - 1)
        stop = min(n_finite, mid + n_times)
        central = finite_sorted[start:stop]
        if central[0] == central[-1]:
            center = float(central[0])
        else:
            center = float(np.mean(central))

        lower_threshold = min(lower_threshold, center)
        upper_threshold = float(center + (center - lower_threshold) * upper_limit_f)

        trial_min = np.min(log_frms, axis=1)
        trial_max = np.max(log_frms, axis=1)
        trial_mean = np.where(
            trial_min == trial_max, trial_min, np.mean(log_frms, axis=1)
        )

        rejected_low = trial_mean < lower_threshold
        rejected_high = trial_max > upper_threshold

    keep_mask = ~(rejected_low | rejected_high)
    if not return_details:
        return keep_mask

    details = {
        "rejected_indices": np.flatnonzero(~keep_mask),
        "log_frms": log_frms,
        "center": center,
        "lower_threshold": lower_threshold,
        "upper_threshold": upper_threshold,
        "rejected_low": rejected_low,
        "rejected_high": rejected_high,
    }
    return keep_mask, details


class AdaptiveThresholdReject(FixedTransformer):
    """Reject artifacted EEG trials using Congedo's adaptive log-FRMS threshold.

    A :class:`FixedTransformer` wrapper around
    :func:`adaptive_threshold_reject` designed to plug directly into a MOABB
    :class:`FixedPipeline` as a :attr:`~moabb.datasets.bids_interface.StepType.EPOCHS`
    step (after epoching and before ``EpochsToEvents``) so that dropped trials
    stay aligned with labels and metadata::

        pipes = paradigm.make_process_pipelines(dataset)
        for pipe in pipes:
            pipe.insert_step(
                StepType.EPOCHS,
                AdaptiveThresholdReject(upper_limit=1.2),
                after=StepType.EPOCHS,
            )

    When given an :class:`mne.BaseEpochs`, thresholds are computed on good EEG
    channels (excluding ``info["bads"]`` and non-EEG channels such as ``stim``
    or ``eog``; falling back to ``"data"`` channels if no EEG channels are
    present) and :meth:`transform` returns a copy with rejected epochs dropped
    across all channels (recording ``"ADAPTIVE_THRESHOLD"`` in ``drop_log``).
    When given a 3D :class:`numpy.ndarray` of shape
    ``(n_trials, n_channels, n_times)``, it returns a copy containing only the
    kept trials; to filter matching labels ``y`` on already-extracted arrays,
    call :func:`adaptive_threshold_reject` directly to obtain the boolean mask.

    Notes
    -----
    Use this step with single-band paradigms. Inserting it independently into
    each branch of a multi-band ``FilterBank`` paradigm can reject different
    trials in different frequency bands.

    Parameters
    ----------
    upper_limit : float, default=1.2
        Positive multiplier controlling the upper threshold
        :math:`h = m + (m - l) u`. Reasonable values lie in ``[1.0, 1.6]``.
    lower_rank : int, default=10
        1-based rank into the ascending sorted finite log-FRMS values used as
        the lower threshold :math:`l`.

    See Also
    --------
    adaptive_threshold_reject

    References
    ----------
    .. [Hajhassani2025] Hajhassani, D., Barthélemy, Q., Mattout, J., &
       Congedo, M. (2025). Improved Riemannian potato field: an Automatic
       Artifact Rejection Method for EEG. *Biomedical Signal Processing and
       Control*, 108505. https://doi.org/10.1016/j.bspc.2025.108505
       (HAL: hal-05248416).
    """

    def __init__(self, upper_limit: float = 1.2, lower_rank: int = 10):
        _validate_adaptive_threshold_params(upper_limit, lower_rank)
        super().__init__()
        self.upper_limit = upper_limit
        self.lower_rank = lower_rank

    def __repr__(self):
        return (
            f"AdaptiveThresholdReject("
            f"upper_limit={self.upper_limit}, lower_rank={self.lower_rank})"
        )

    def _get_visual_details(self):
        return f"upper_limit={self.upper_limit} | lower_rank={self.lower_rank}"

    def transform(self, X, y=None):
        if isinstance(X, mne.BaseEpochs):
            out = X.copy()
            if not out.preload:
                out.drop_bad(verbose=False)
            _, details = adaptive_threshold_reject(
                out,
                upper_limit=self.upper_limit,
                lower_rank=self.lower_rank,
                return_details=True,
            )
            rejected = details["rejected_indices"]
            if len(rejected) > 0:
                out.drop(rejected, reason="ADAPTIVE_THRESHOLD", verbose=False)
            return out
        keep_mask = adaptive_threshold_reject(
            X, upper_limit=self.upper_limit, lower_rank=self.lower_rank
        )
        return np.asarray(X)[keep_mask].copy()
