import inspect
import json
import logging
from dataclasses import dataclass
from typing import Optional, Union
from warnings import warn

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    BaseCrossValidator,
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.model_selection._split import GroupsConsumerMixin
from sklearn.utils import check_random_state

from moabb.evaluations.protocols import validate_transfer_protocol


log = logging.getLogger(__name__)

# Numpy ArrayLike is only available starting from Numpy 1.20 and Python 3.8
Vector = Union[list, tuple, np.ndarray]


@dataclass(frozen=True)
class _ResolvedCV:
    """Resolved inner-CV kwargs with their caller-supplied provenance."""

    inner_kwargs: dict
    explicit_keys: frozenset[str]


_RESOLVED_CV_KEY = "_moabb_resolved_cv"


def _cv_keyword_capability(cv_class, name):
    """Return whether ``cv_class`` is known to accept ``name`` as a keyword."""
    try:
        parameters = inspect.signature(cv_class).parameters
    except (TypeError, ValueError):
        return None

    parameter = parameters.get(name)
    if parameter is not None:
        return parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _is_metadata_splitter(cv_class):
    """Return whether ``cv_class`` is a metadata-aware top-level splitter.

    Such a splitter declares ``metadata_columns`` and implements
    ``split(self, y, metadata)``. It owns the whole fold (including rows it
    leaves out of both train and test), so it is called directly instead of
    being wrapped as the inner groups-CV.
    """
    if not hasattr(cv_class, "metadata_columns"):
        return False
    try:
        parameters = inspect.signature(cv_class.split).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    return "metadata" in parameters


def _check_groups_unused(cv_class, groups, default):
    """Reject a non-default ``groups`` for a metadata-aware ``cv_class``.

    Such a splitter owns the whole fold and is called as
    ``split(y, metadata)``, so ``groups`` would be silently ignored.
    """
    if _is_metadata_splitter(cv_class) and not (
        isinstance(groups, str) and groups == default
    ):
        raise ValueError(
            f"groups={groups!r} is not used when cv_class "
            f"({getattr(cv_class, '__name__', cv_class)}) is a metadata-aware "
            "splitter: it receives the full metadata and defines the folds "
            "itself. Remove the groups argument."
        )


def _resolved_inner_kwargs(cv_class, direct_kwargs, resolved, control_keys):
    """Combine direct and evaluation-routed kwargs without losing provenance."""
    inner_kwargs = dict(direct_kwargs)
    if resolved is None:
        return inner_kwargs

    for name, value in resolved.inner_kwargs.items():
        is_known_wrapper_only = (
            name in resolved.explicit_keys
            and name in control_keys
            and _cv_keyword_capability(cv_class, name) is False
        )
        if not is_known_wrapper_only:
            inner_kwargs[name] = value
    return inner_kwargs


def _public_cv_kwargs(direct_kwargs, resolved, control_keys):
    """Preserve visible non-wrapper kwargs without exposing the envelope."""
    public_kwargs = dict(direct_kwargs)
    if resolved is not None:
        public_kwargs.update(
            {
                name: value
                for name, value in resolved.inner_kwargs.items()
                if name not in control_keys
            }
        )
    return public_kwargs


def _copy_random_state(random_state):
    """Copy an RNG state without advancing the caller-owned stream."""
    source = check_random_state(random_state)
    copied = np.random.RandomState()
    copied.set_state(source.get_state())
    return copied


def _splitter_metadata(splitter):
    """Return metadata from an inner splitter when available."""
    if hasattr(splitter, "get_metadata"):
        return splitter.get_metadata()
    return None


def _resolve_groups(groups, metadata):
    """Turn a ``groups`` spec into a per-sample group-label array.

    ``groups`` may be a metadata column name, a list of column names (combined
    into a compound key, e.g. ``["subject", "session"]`` for
    leave-one-(subject, session)-out), or a callable ``metadata -> array`` for
    fully custom grouping. This is the single hook that lets any stock
    scikit-learn group cross-validator be driven from the metadata.
    """
    if callable(groups):
        return np.asarray(groups(metadata))
    if isinstance(groups, (list, tuple)):
        values = metadata[list(groups)].astype(str)
        return np.asarray(
            [
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                for row in values.itertuples(index=False, name=None)
            ]
        )
    return metadata[groups].to_numpy()


def _materialize_cv_kwargs(cv_kwargs, metadata):
    """Resolve any callable ``cv_kwargs`` against the metadata.

    Lets a stock CV whose configuration is per-sample be parameterised from
    metadata, e.g. a single-target fold with
    ``cv_class=PredefinedSplit,
    cv_kwargs={"test_fold": lambda md: np.where(<predicate>, 0, -1)}``.
    """
    return {
        key: (np.asarray(value(metadata)) if callable(value) else value)
        for key, value in cv_kwargs.items()
    }


def _inner_n_splits(splitter, metadata):
    """Count the inner folds that ``split`` yields for one partition."""
    inner = splitter.cv_class(**_materialize_cv_kwargs(splitter._cv_kwargs, metadata))
    kwargs = {"X": metadata}
    if splitter.groups is not None and splitter._cv_uses_groups:
        kwargs["groups"] = _resolve_groups(splitter.groups, metadata)
    try:
        return inner.get_n_splits(**kwargs)
    except (TypeError, ValueError):
        return splitter.n_folds


class WithinSessionSplitter(BaseCrossValidator):
    """Data splitter for within session evaluation.

    Within-session evaluation uses k-fold cross_validation to determine train
    and test sets for each subject in each session. This splitter
    assumes that all data from all subjects is already known and loaded.

    .. image:: https://raw.githubusercontent.com/NeuroTechX/moabb/refs/heads/develop/docs/source/images/withinsess.png
        :alt: The schematic diagram of the WithinSession split
        :align: center

    The inner cross-validation strategy can be changed by passing the
    `cv_class` and `cv_kwargs` arguments. By default, it uses StratifiedKFold.

    Parameters
    ----------
    n_folds : int
        Number of folds. Must be at least 2. Defaults to ``5``.
    shuffle : bool
        Whether to shuffle each class's samples before splitting into batches.
        Note that the samples within each split will not be shuffled.
        Defaults to ``True``.
    random_state : int or None
        Controls the randomness of splits. Only used when `shuffle` is True.
        Pass an int for reproducible output across multiple function calls.
        Defaults to ``None``.
    cv_class : type
        Inner cross-validation strategy for splitting the sessions.
        Defaults to ``StratifiedKFold``.
    groups : str, list of str, callable, or None
        Optional grouping passed to a group-aware ``cv_class`` (one that
        consumes ``groups``). Resolved per (subject, session) partition as a
        metadata column name, a list of column names, or a callable
        ``metadata -> array``. ``None`` (the default) reproduces the legacy
        behaviour (no ``groups`` argument is forwarded to the inner cv).
    cv_kwargs : dict
        Additional arguments to pass to the inner cross-validation strategy.
        An explicit ``n_splits`` provided here takes precedence over the
        ``n_folds`` argument. A callable value is resolved against each
        partition's metadata slice.

    """

    def __init__(
        self,
        n_folds: int = 5,
        shuffle: bool = True,
        random_state: int = None,
        cv_class: type[BaseCrossValidator] = StratifiedKFold,
        groups=None,
        **cv_kwargs,
    ):
        resolved_cv = cv_kwargs.pop(_RESOLVED_CV_KEY, None)
        if resolved_cv is not None:
            if "shuffle" in resolved_cv.explicit_keys:
                shuffle = resolved_cv.inner_kwargs["shuffle"]
            if "random_state" in resolved_cv.explicit_keys:
                random_state = resolved_cv.inner_kwargs["random_state"]
        self.cv_class = cv_class
        self.n_folds = n_folds
        self.shuffle = shuffle
        # ``groups`` is only forwarded to a group-aware inner cv; ``None`` keeps
        # the legacy (StratifiedKFold on labels) behaviour.
        self.groups = groups
        control_keys = {"shuffle", "random_state"}
        self.cv_kwargs = _public_cv_kwargs(cv_kwargs, resolved_cv, control_keys)
        self._cv_kwargs = _resolved_inner_kwargs(
            cv_class, cv_kwargs, resolved_cv, control_keys
        )

        # Normalize RandomState to int seed so check_random_state() always
        # creates independent instances in split().
        if isinstance(random_state, np.random.RandomState):
            self.random_state = int(random_state.randint(0, 2**31))
        else:
            self.random_state = random_state
        self._rng = check_random_state(self.random_state) if shuffle else None

        if not shuffle and random_state is not None:
            raise ValueError("random_state should be None when shuffle is False")

        self._random_state_capability = _cv_keyword_capability(
            self.cv_class, "random_state"
        )
        for p, v in [
            ("n_splits", n_folds),
            ("shuffle", shuffle),
            ("random_state", self._rng),
        ]:
            capability = _cv_keyword_capability(self.cv_class, p)
            if capability is True and p not in self._cv_kwargs:
                self._cv_kwargs[p] = v
            elif (
                resolved_cv is None
                and p == "random_state"
                and capability is None
                and random_state is not None
                and p not in self._cv_kwargs
            ):
                self._cv_kwargs[p] = random_state
        # Detect whether the cv_class consumes the groups parameter
        self._cv_uses_groups = issubclass(self.cv_class, GroupsConsumerMixin)
        self._last_split_metadata = None

    def get_n_splits(self, metadata):
        partitions = metadata.groupby(["subject", "session"], sort=False)
        return sum(_inner_n_splits(self, part) for _, part in partitions)

    def split(self, y, metadata):
        all_index = metadata.index.to_numpy()
        subject_col = metadata["subject"].to_numpy()
        session_col = metadata["session"].to_numpy()
        self._last_split_metadata = None
        needs_meta = (self.groups is not None and self._cv_uses_groups) or any(
            callable(v) for v in self._cv_kwargs.values()
        )

        # Shuffle subjects if required
        subjects = np.array(pd.unique(subject_col), copy=True)
        if self.shuffle:
            # Use a separate RNG for shuffling to avoid advancing the
            # per-session RNG state, which would make folds depend on the
            # number of subjects/sessions.
            shuffle_rng = check_random_state(self.random_state)
            shuffle_rng.shuffle(subjects)

        for subject in subjects:
            subject_mask = subject_col == subject
            subject_indices = all_index[subject_mask]
            subject_sessions = session_col[subject_mask]
            y_subject = y[subject_mask]
            subject_metadata = metadata[subject_mask] if needs_meta else None

            # Shuffle sessions if required
            sessions = np.array(pd.unique(subject_sessions), copy=True)

            if self.shuffle:
                shuffle_rng.shuffle(sessions)

            for session in sessions:
                session_mask = subject_sessions == session
                indices = subject_indices[session_mask]
                y_session = y_subject[session_mask]
                partition_metadata = (
                    subject_metadata[session_mask] if needs_meta else None
                )

                # Create a fresh, independent RNG per session so that fold
                # splits are deterministic and independent of how many
                # subjects/sessions exist (matching legacy per-subject behavior).
                cv_kwargs = dict(self._cv_kwargs)
                if self._random_state_capability is True and self.shuffle:
                    cv_kwargs["random_state"] = check_random_state(self.random_state)

                # Instantiate a new internal splitter for each session, resolving
                # any callable cv_kwargs against this partition's metadata.
                if needs_meta:
                    cv_kwargs = _materialize_cv_kwargs(cv_kwargs, partition_metadata)
                splitter = self.cv_class(**cv_kwargs)

                # Forward groups only to a group-aware cv_class when requested;
                # otherwise reproduce the legacy StratifiedKFold-on-labels split.
                split_kwargs = {}
                if self.groups is not None and self._cv_uses_groups:
                    split_kwargs["groups"] = _resolve_groups(
                        self.groups, partition_metadata
                    )

                for train_ix, test_ix in splitter.split(
                    indices, y_session, **split_kwargs
                ):
                    self._last_split_metadata = _splitter_metadata(splitter)
                    yield indices[train_ix], indices[test_ix]

    def get_metadata(self):
        """Return metadata for the most recent split."""
        return self._last_split_metadata


class WithinSubjectSplitter(BaseCrossValidator):
    """Data splitter for within subject evaluation.

    Within-subject evaluation uses k-fold cross-validation to determine train
    and test sets for each subject across all their sessions. This splitter
    assumes that all data from all subjects is already known and loaded.

    Unlike WithinSessionSplitter which performs cross-validation within each session,
    this splitter performs cross-validation across all sessions within each subject.

    The inner cross-validation strategy can be changed by passing the
    `cv_class` and `cv_kwargs` arguments. By default, it uses StratifiedKFold.

    Parameters
    ----------
    n_folds : int
        Number of folds. Must be at least 2. Defaults to ``5``.
    shuffle : bool
        Whether to shuffle each class's samples before splitting into batches.
        Note that the samples within each split will not be shuffled.
        Defaults to ``True``.
    random_state : int or None
        Controls the randomness of splits. Only used when `shuffle` is True.
        Pass an int for reproducible output across multiple function calls.
        Defaults to ``None``.
    cv_class : type
        Inner cross-validation strategy for splitting within each subject.
        Defaults to ``StratifiedKFold``.
    groups : str, list of str, callable, or None
        Optional grouping passed to a group-aware ``cv_class`` (one that
        consumes ``groups``). Resolved per subject as a metadata column name,
        a list of column names, or a callable ``metadata -> array``. ``None``
        (the default) reproduces the legacy behaviour (no ``groups`` argument
        is forwarded to the inner cv).
    cv_kwargs : dict
        Additional arguments to pass to the inner cross-validation strategy.
        An explicit ``n_splits`` provided here takes precedence over the
        ``n_folds`` argument. A callable value is resolved against each
        subject's metadata slice.

    """

    def __init__(
        self,
        n_folds: int = 5,
        shuffle: bool = True,
        random_state: int = None,
        cv_class: type[BaseCrossValidator] = StratifiedKFold,
        groups=None,
        **cv_kwargs,
    ):
        resolved_cv = cv_kwargs.pop(_RESOLVED_CV_KEY, None)
        if resolved_cv is not None:
            if "shuffle" in resolved_cv.explicit_keys:
                shuffle = resolved_cv.inner_kwargs["shuffle"]
            if "random_state" in resolved_cv.explicit_keys:
                random_state = resolved_cv.inner_kwargs["random_state"]
        self.cv_class = cv_class
        self.n_folds = n_folds
        self.shuffle = shuffle
        # ``groups`` is only forwarded to a group-aware inner cv; ``None`` keeps
        # the legacy (StratifiedKFold on labels) behaviour.
        self.groups = groups
        control_keys = {"shuffle", "random_state"}
        self.cv_kwargs = _public_cv_kwargs(cv_kwargs, resolved_cv, control_keys)
        self._cv_kwargs = _resolved_inner_kwargs(
            cv_class, cv_kwargs, resolved_cv, control_keys
        )

        # Normalize RandomState to int seed so check_random_state() always
        # creates independent instances in split().
        if isinstance(random_state, np.random.RandomState):
            self.random_state = int(random_state.randint(0, 2**31))
        else:
            self.random_state = random_state
        self._rng = check_random_state(self.random_state) if shuffle else None

        if not shuffle and random_state is not None:
            raise ValueError("random_state should be None when shuffle is False")

        self._random_state_capability = _cv_keyword_capability(
            self.cv_class, "random_state"
        )
        for p, v in [
            ("n_splits", n_folds),
            ("shuffle", shuffle),
            ("random_state", self._rng),
        ]:
            capability = _cv_keyword_capability(self.cv_class, p)
            if capability is True and p not in self._cv_kwargs:
                self._cv_kwargs[p] = v
            elif (
                resolved_cv is None
                and p == "random_state"
                and capability is None
                and random_state is not None
                and p not in self._cv_kwargs
            ):
                self._cv_kwargs[p] = random_state
        # Detect whether the cv_class consumes the groups parameter
        self._cv_uses_groups = issubclass(self.cv_class, GroupsConsumerMixin)
        self._last_split_metadata = None

    def get_n_splits(self, metadata):
        """
        Return the number of splits for the cross-validation.

        The number of splits is the number of subjects times the number of folds.

        We try to keep the same behaviour as the sklearn cross-validation classes.

        Parameters
        ----------
        metadata: :class:`pandas.DataFrame`
            The metadata containing the subject and session information.

        Returns
        -------
        n_splits: int
            The number of splits for the cross-validation
        """
        partitions = metadata.groupby("subject", sort=False)
        return sum(_inner_n_splits(self, part) for _, part in partitions)

    def split(self, y, metadata):
        all_index = metadata.index.to_numpy()
        subject_col = metadata["subject"].to_numpy()
        self._last_split_metadata = None
        needs_meta = (self.groups is not None and self._cv_uses_groups) or any(
            callable(v) for v in self._cv_kwargs.values()
        )

        # Shuffle subjects if required
        subjects = np.array(pd.unique(subject_col), copy=True)
        # Reseed the RNG at each split() call so repeated calls are
        # reproducible. A single RNG is shared across subjects (instead of a
        # fresh per-subject one) to keep the fold sequence identical to the
        # legacy within-subject behaviour.
        rng = check_random_state(self.random_state) if self.shuffle else None
        if self.shuffle:
            rng.shuffle(subjects)

        for subject in subjects:
            subject_mask = subject_col == subject
            subject_indices = all_index[subject_mask]
            subject_metadata = metadata[subject_mask] if needs_meta else None
            y_subject = y[subject_mask]

            # Instantiate a new internal splitter for each subject, resolving any
            # callable cv_kwargs against this subject's metadata slice and
            # sharing the reseeded RNG (reproducible across subjects, per #1107).
            cv_kwargs = (
                _materialize_cv_kwargs(self._cv_kwargs, subject_metadata)
                if needs_meta
                else dict(self._cv_kwargs)
            )
            if self.shuffle and self._random_state_capability is True:
                cv_kwargs["random_state"] = rng
            splitter = self.cv_class(**cv_kwargs)

            # Forward groups only to a group-aware cv_class when requested.
            split_kwargs = {}
            if self.groups is not None and self._cv_uses_groups:
                split_kwargs["groups"] = _resolve_groups(self.groups, subject_metadata)

            # Split using the cross-validation strategy across all sessions of the subject
            for train_ix, test_ix in splitter.split(
                subject_indices, y_subject, **split_kwargs
            ):
                self._last_split_metadata = _splitter_metadata(splitter)
                yield subject_indices[train_ix], subject_indices[test_ix]

    def get_metadata(self):
        """Return metadata for the most recent split."""
        return self._last_split_metadata


class CrossSessionSplitter(BaseCrossValidator):
    """Data splitter for cross session evaluation.

    This splitter enables cross-session evaluation by performing a Leave-One-Session-Out (LOSO)
    cross-validation on data from each subject.

    It assumes that the entire metainformation across all subjects is already loaded.

    Unlike the `CrossSessionEvaluation` class from `moabb.evaluation`, which manages
    the complete evaluation process end-to-end, this splitter is solely responsible
    for dividing the data into training and testing sets based on sessions.

    .. image:: https://raw.githubusercontent.com/NeuroTechX/moabb/refs/heads/develop/docs/source/images/crosssess.jpg
        :alt: The schematic diagram of the CrossSession split
        :align: center

    The inner cross-validation strategy can be changed by passing the
    `cv_class` and `cv_kwargs` arguments. By default, it uses LeaveOneGroupOut,
    which performs Leave-One-Session-Out cross-validation.

    Parameters
    ----------
    cv_class : type
        Inner cross-validation strategy for splitting the sessions of one subject.
        LeaveOneGroupOut is the most common default.
        Defaults to ``LeaveOneGroupOut``. A metadata-aware splitter (with
        ``metadata_columns`` and ``split(y, metadata)``) is called directly on
        the metadata it is given; note that
        :class:`~moabb.evaluations.CrossSessionEvaluation` loads one subject at
        a time, so such a splitter only ever sees one subject's rows there.
    shuffle : bool
        Whether to shuffle the session order for each subject. It can only be
        used when changing the `cv_class` to a class compatible with `shuffle`.
        Defaults to ``False``.
    random_state : int or None
        Controls the randomness of the inner cross-validation when `shuffle` is True.
        Pass an int for reproducible output across multiple function calls.
        For `cv_class` accepting `random_state`, they are provided with a shared rng.
        Defaults to ``None``.
    groups : str, list of str, or callable
        What defines the held-out axis within each subject: a metadata column
        name (``"session"``), a list of column names combined into a compound
        key, or a callable ``metadata -> array``. Resolved against each
        subject's metadata slice and passed to the stock scikit-learn
        ``cv_class``. Defaults to ``"session"``.
    cv_kwargs : dict
        Additional arguments to pass to the inner cross-validation strategy.
        A callable value is resolved against each subject's metadata slice.

    Yields
    ------
    train : ndarray
        The training set indices for that split.

    test : ndarray
        The testing set indices for that split.
    """

    def __init__(
        self,
        cv_class: type[BaseCrossValidator] = LeaveOneGroupOut,
        shuffle: bool = False,
        random_state: int = None,
        groups="session",
        **cv_kwargs,
    ):
        resolved_cv = cv_kwargs.pop(_RESOLVED_CV_KEY, None)
        if resolved_cv is not None:
            if "shuffle" in resolved_cv.explicit_keys:
                shuffle = resolved_cv.inner_kwargs["shuffle"]
            if "random_state" in resolved_cv.explicit_keys:
                random_state = resolved_cv.inner_kwargs["random_state"]
        self.cv_class = cv_class
        # ``groups`` is the within-subject held-out axis (default: sessions),
        # resolved per subject and fed to the stock sklearn cv_class.
        _check_groups_unused(cv_class, groups, default="session")
        self.groups = groups
        control_keys = {"shuffle", "random_state"}
        self.cv_kwargs = _public_cv_kwargs(cv_kwargs, resolved_cv, control_keys)
        self._cv_kwargs = _resolved_inner_kwargs(
            cv_class, cv_kwargs, resolved_cv, control_keys
        )

        self.shuffle = shuffle
        self.random_state = random_state

        shuffle_capability = _cv_keyword_capability(self.cv_class, "shuffle")
        random_state_capability = _cv_keyword_capability(self.cv_class, "random_state")

        if shuffle and shuffle_capability is False and random_state_capability is False:
            raise ValueError(
                f"Shuffling is not supported for {cv_class.__name__}. "
                "Choose a different `cv_class` or use `shuffle=False`. "
                "Example of `cv_class`: `GroupShuffleSplit`: "
                "CrossSessionSplitter(shuffle=True, random_state=42, cv_class=GroupShuffleSplit)"
            )

        if not shuffle and shuffle_capability is True and random_state is not None:
            raise ValueError(
                "`random_state` should be None when `shuffle` is False for {cv_class.__name__}"
            )

        self._need_rng = random_state_capability is True and (
            shuffle or shuffle_capability is False
        )

        if shuffle_capability is True and "shuffle" not in self._cv_kwargs:
            self._cv_kwargs["shuffle"] = shuffle
        if (
            resolved_cv is None
            and random_state_capability is None
            and random_state is not None
            and "random_state" not in self._cv_kwargs
        ):
            self._cv_kwargs["random_state"] = random_state

        # Detect whether the cv_class uses the groups parameter
        self._cv_uses_groups = issubclass(cv_class, GroupsConsumerMixin)
        self._last_split_metadata = None

    def get_n_splits(self, metadata):
        """
        Return the number of splits for the cross-validation.

        The number of splits is the number of subjects times the number of splits
        of the inner cross-validation strategy.

        We try to keep the same behaviour as the sklearn cross-validation classes.

        Parameters
        ----------
        metadata: :class:`pandas.DataFrame`
            The metadata containing the subject and session information.

        Returns
        -------
        n_splits: int
            The number of splits for the cross-validation
        """
        if _is_metadata_splitter(self.cv_class):
            return self.cv_class(**self._cv_kwargs).get_n_splits(metadata)
        subjects = metadata["subject"].unique()
        n_splits = 0
        for subject in subjects:  # noqa: B007 — referenced via @subject in pandas query below
            subject_metadata = metadata.query("subject == @subject")
            sessions = subject_metadata["session"].unique()

            if len(sessions) <= 1:
                continue  # Skip subjects with only one session

            splitter = self.cv_class(
                **_materialize_cv_kwargs(self._cv_kwargs, subject_metadata)
            )
            get_n_splits_kwargs = {"X": subject_metadata}
            if self._cv_uses_groups:
                get_n_splits_kwargs["groups"] = _resolve_groups(
                    self.groups, subject_metadata
                )
            n_splits += splitter.get_n_splits(**get_n_splits_kwargs)
        return n_splits

    def split(self, y, metadata):
        # here, I am getting the index across all the subject
        all_index = metadata.index.to_numpy()
        self._last_split_metadata = None

        # To make sure that when I shuffle the subject, I shuffle the same way
        # the session when the object is created
        cv_kwargs = {**self._cv_kwargs}  # Copy the original kwargs
        if self._need_rng:
            cv_kwargs["random_state"] = check_random_state(self.random_state)

        if _is_metadata_splitter(self.cv_class):
            # A metadata-aware splitter owns the whole fold: call it directly.
            splitter = self.cv_class(**cv_kwargs)
            for train_idx, test_idx in splitter.split(y, metadata):
                self._last_split_metadata = _splitter_metadata(splitter)
                yield all_index[train_idx], all_index[test_idx]
            return

        subject_col = metadata["subject"].to_numpy()
        session_col = metadata["session"].to_numpy()
        subjects = pd.unique(subject_col)
        needs_meta = (self.groups != "session" and self._cv_uses_groups) or any(
            callable(v) for v in cv_kwargs.values()
        )

        # For each subject I am creating the mask to select the subject metainformation.
        for subject in subjects:
            subject_mask = subject_col == subject
            subject_indices = all_index[subject_mask]
            subject_sessions = session_col[subject_mask]
            y_subject = y[subject_mask]
            sessions = pd.unique(subject_sessions)

            if len(sessions) <= 1:
                log.info(
                    f"Skipping subject {subject}: Only one session available. "
                    f"Cross-session evaluation requires at least two sessions."
                )
                continue  # Skip subjects with only one session

            subject_metadata = metadata[subject_mask] if needs_meta else None
            splitter = self.cv_class(
                **(
                    _materialize_cv_kwargs(cv_kwargs, subject_metadata)
                    if needs_meta
                    else cv_kwargs
                )
            )

            # Only pass groups to cv_classes that actually use them
            # (detected via GroupsConsumerMixin). This avoids the
            # "The groups parameter is ignored" warning from e.g. TimeSeriesSplit.
            split_kwargs = {"X": subject_indices, "y": y_subject}
            if self._cv_uses_groups:
                split_kwargs["groups"] = (
                    _resolve_groups(self.groups, subject_metadata)
                    if needs_meta
                    else subject_sessions
                )

            for train_session_idx, test_session_idx in splitter.split(**split_kwargs):
                self._last_split_metadata = _splitter_metadata(splitter)
                yield (
                    subject_indices[train_session_idx],
                    subject_indices[test_session_idx],
                )

    def get_metadata(self):
        """Return metadata for the most recent split."""
        return self._last_split_metadata


class CrossSubjectSplitter(BaseCrossValidator):
    """Data splitter for cross subject evaluation.

    This splitter enables cross-subject evaluation by performing a Leave-One-Session-Out (LOSO)
    cross-validation on the dataset.

    It assumes that the entire metainformation across all subjects is already loaded.

    Unlike the `CrossSubjectEvaluation` class from `moabb.evaluation`, which manages
    the complete evaluation process end-to-end, this splitter is solely responsible
    for dividing the data into training and testing sets based on subjects.

    .. image:: https://raw.githubusercontent.com/NeuroTechX/moabb/refs/heads/develop/docs/source/images/crosssubj.png
        :alt: The schematic diagram of the CrossSubject split
        :align: center

    The splitting strategy for the subjects can be changed by passing the
    `cv_class` and `cv_kwargs` arguments. By default, it uses LeaveOneGroupOut,
    which performs Leave-One-Subject-Out cross-validation.

    Parameters
    ----------
    cv_class : type
        Cross-validation strategy for splitting the subjects between train and test sets.
        By default, use LeaveOneGroupOut, which keeps one subject as a test.
        Defaults to ``LeaveOneGroupOut``.
    groups : str, list of str, or callable
        What defines a fold: a metadata column name (``"subject"``), a list of
        column names combined into a compound key (``["subject", "session"]``),
        or a callable ``metadata -> array``. Passed straight to the stock
        scikit-learn ``cv_class``. Defaults to ``"subject"``.
    random_state : int or None
        Controls the randomness of the cross-validation.
        Pass an int for reproducible output across multiple calls.
        Defaults to ``None``.
    calibration_size : float, default=0.0
        Fraction of each held-out subject/session pair reserved for
        calibration. Values in ``(0, 1)`` yield
        ``(train, calibration, test)``; ``0`` keeps the ordinary
        ``(train, test)`` split, and ``1`` uses the full target block both for
        unlabeled adaptation and scoring.
    calibration_labeled : bool, default=False
        If True, route labels with the calibration slice. Labeled calibration
        is limited to at most half of the target trials.
    cv_kwargs : dict
        Additional arguments to pass to the inner cross-validation strategy.
        A callable value is resolved against the metadata at ``split`` time
        (e.g. ``cv_class=PredefinedSplit`` with a ``test_fold`` callable).

    Yields
    ------
    train : ndarray
        The training set indices for that split.

    calibration : ndarray
        The held-out calibration indices, yielded only when
        ``calibration_size`` is greater than zero.

    test : ndarray
        The testing set indices for that split.
    """

    def __init__(
        self,
        cv_class: type[BaseCrossValidator] = LeaveOneGroupOut,
        groups="subject",
        random_state: int = None,
        calibration_size: float = 0.0,
        calibration_labeled: bool = False,
        **cv_kwargs,
    ):
        resolved_cv = cv_kwargs.pop(_RESOLVED_CV_KEY, None)
        if resolved_cv is not None and "random_state" in resolved_cv.explicit_keys:
            random_state = resolved_cv.inner_kwargs["random_state"]
        validate_transfer_protocol(calibration_size, calibration_labeled)

        self.cv_class = cv_class
        # ``groups`` selects what defines a fold: a metadata column ("subject"),
        # a list of columns (["subject", "session"]), or a callable
        # ``metadata -> array``. Fed straight to the stock sklearn cv_class.
        _check_groups_unused(cv_class, groups, default="subject")
        self.groups = groups
        self.calibration_size = calibration_size
        self.calibration_labeled = calibration_labeled
        self.random_state = random_state
        control_keys = {"random_state"}
        self.cv_kwargs = _public_cv_kwargs(cv_kwargs, resolved_cv, control_keys)
        self._cv_kwargs = _resolved_inner_kwargs(
            cv_class, cv_kwargs, resolved_cv, control_keys
        )

        random_state_capability = _cv_keyword_capability(self.cv_class, "random_state")
        # GroupKFold accepts ``random_state`` but rejects it while ``shuffle`` is False.
        unshuffled = (
            issubclass(cv_class, GroupKFold)
            and random_state_capability is True
            and not (
                self._cv_kwargs["shuffle"]
                if "shuffle" in self._cv_kwargs
                else getattr(
                    inspect.signature(cv_class).parameters.get("shuffle"),
                    "default",
                    False,
                )
            )
        )
        if (
            random_state_capability is True
            and "random_state" not in self._cv_kwargs
            and not unshuffled
        ):
            self._cv_kwargs["random_state"] = random_state
        elif (
            resolved_cv is None
            and random_state_capability is None
            and random_state is not None
            and "random_state" not in self._cv_kwargs
        ):
            self._cv_kwargs["random_state"] = random_state

        # Detect whether the cv_class uses the groups parameter
        self._cv_uses_groups = issubclass(cv_class, GroupsConsumerMixin)
        self._last_split_metadata = None

    def get_n_splits(self, metadata):
        """
        Return the number of splits for the cross-validation.

        The number of splits is the number of subjects times the number of splits
        of the inner cross-validation strategy.

        We try to keep the same behaviour as the sklearn cross-validation classes.

        Parameters
        ----------
        metadata: :class:`pandas.DataFrame`
            The metadata containing the subject and session information.

        Returns
        -------
        n_splits: int
            The number of splits for the cross-validation
        """

        if _is_metadata_splitter(self.cv_class):
            return self.cv_class(**self._cv_kwargs).get_n_splits(metadata)
        splitter = self.cv_class(**_materialize_cv_kwargs(self._cv_kwargs, metadata))
        get_n_splits_kwargs = {"X": metadata.index}
        if self._cv_uses_groups:
            get_n_splits_kwargs["groups"] = _resolve_groups(self.groups, metadata)
        n_splits = splitter.get_n_splits(**get_n_splits_kwargs)
        return n_splits

    def split(self, y, metadata):
        # here, I am getting the index across all the subject
        all_index = metadata.index.to_numpy()
        subject_col = (
            metadata["subject"].to_numpy() if 0 < self.calibration_size < 1 else None
        )
        session_col = (
            metadata["session"].to_numpy() if 0 < self.calibration_size < 1 else None
        )

        self._last_split_metadata = None
        if _is_metadata_splitter(self.cv_class):
            # A metadata-aware splitter owns the whole fold (it may leave rows
            # out of both train and test): call it directly.
            splitter = self.cv_class(**self._cv_kwargs)
            folds = splitter.split(y, metadata)
        else:
            splitter = self.cv_class(**_materialize_cv_kwargs(self._cv_kwargs, metadata))
            # Only pass groups to cv_classes that actually use them
            # (detected via GroupsConsumerMixin). This avoids the
            # "The groups parameter is ignored" warning from e.g. TimeSeriesSplit.
            split_kwargs = {"X": all_index, "y": y}
            if self._cv_uses_groups:
                split_kwargs["groups"] = _resolve_groups(self.groups, metadata)
            folds = splitter.split(**split_kwargs)

        for train_session_idx, test_session_idx in folds:
            self._last_split_metadata = _splitter_metadata(splitter) or {}
            self._last_split_metadata.update(
                {
                    "calibration_size": self.calibration_size,
                    "calibration_labeled": self.calibration_labeled,
                }
            )
            train_idx = all_index[train_session_idx]
            target_idx = all_index[test_session_idx]

            if self.calibration_size > 0:
                if self.calibration_size == 1:
                    calib_idx = test_idx = target_idx
                else:
                    target_subjects = subject_col[test_session_idx]
                    target_sessions = session_col[test_session_idx]
                    calibration_mask = np.zeros(len(target_idx), dtype=bool)
                    for subject in np.unique(target_subjects):
                        for session in np.unique(
                            target_sessions[target_subjects == subject]
                        ):
                            positions = np.flatnonzero(
                                (target_subjects == subject)
                                & (target_sessions == session)
                            )
                            n_calib = int(
                                np.floor(self.calibration_size * len(positions))
                            )
                            n_calib = min(max(n_calib, 1), len(positions) - 1)
                            calibration_mask[positions[:n_calib]] = True
                    calib_idx = target_idx[calibration_mask]
                    test_idx = target_idx[~calibration_mask]
                yield train_idx, calib_idx, test_idx
            else:
                yield train_idx, target_idx

    def get_metadata(self):
        """Return metadata for the most recent split."""
        return self._last_split_metadata


class CrossDatasetSplitter(BaseCrossValidator):
    """Data splitter for leave-dataset-out style evaluation.

    This splitter works like CrossSubjectSplitter, but defaults to grouping by
    the ``"dataset"`` metadata column to define train/test groups. Paradigms
    fill that column with each trial's dataset code (for a
    :class:`~moabb.datasets.compound_dataset.CompoundDataset`, the dataset the
    subject comes from). Within an evaluation, use
    ``CrossSubjectEvaluation(cv_class=LeaveOneGroupOut, groups="dataset")``,
    or ``groups="device"`` to hold out recording devices instead.

    Parameters
    ----------
    cv_class : type
        Cross-validation strategy for splitting train/test dataset groups.
        Defaults to ``LeaveOneGroupOut``.
    groups : str, list of str, or callable
        What defines a fold: a metadata column name (``"dataset"``), a list of
        column names combined into a compound key, or a callable
        ``metadata -> array``. Passed straight to the stock scikit-learn
        ``cv_class``. Defaults to ``"dataset"``.
    group_column : str or None
        Deprecated alias for ``groups``. If provided, it overrides ``groups``.
        Defaults to ``None``.
    random_state : int or None
        Controls randomness for ``cv_class`` when supported.
        Defaults to ``None``.
    cv_kwargs : dict
        Additional arguments passed to ``cv_class``. A callable value is
        resolved against the metadata at ``split`` time.

    Yields
    ------
    train : ndarray
        Training indices for the split.
    test : ndarray
        Test indices for the split.
    """

    metadata_columns = ("test_dataset", "train_datasets")

    def __init__(
        self,
        cv_class: type[BaseCrossValidator] = LeaveOneGroupOut,
        groups="dataset",
        group_column: str = None,
        random_state: int = None,
        **cv_kwargs,
    ):
        self.cv_class = cv_class
        # ``group_column`` is the legacy name for ``groups``. When supplied it
        # takes precedence so existing callers keep working.
        if group_column is not None:
            warn(
                "`group_column` is deprecated in favor of `groups`; "
                "pass groups=<column/list/callable> instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            groups = group_column
        self.groups = groups
        # Preserve the historical attribute for backward compatibility.
        self.group_column = groups if isinstance(groups, str) else group_column
        self.cv_kwargs = cv_kwargs
        self._cv_kwargs = dict(**cv_kwargs)
        self.random_state = random_state
        self._last_split_metadata = None

        random_state_capability = _cv_keyword_capability(self.cv_class, "random_state")
        if random_state_capability is True:
            self._cv_kwargs["random_state"] = random_state
        elif random_state_capability is None and random_state is not None:
            self._cv_kwargs["random_state"] = random_state

        # Detect whether the cv_class uses the groups parameter
        self._cv_uses_groups = issubclass(cv_class, GroupsConsumerMixin)

    def _resolve_checked_groups(self, metadata):
        """Resolve ``self.groups`` against the metadata, validating columns.

        Keeps the historical ``ValueError`` (rather than a raw ``KeyError``)
        when a requested metadata column is missing.
        """
        groups = self.groups
        if isinstance(groups, str):
            if groups not in metadata.columns:
                raise ValueError(f"Column '{groups}' was not found in metadata.")
        elif isinstance(groups, (list, tuple)):
            missing = [c for c in groups if c not in metadata.columns]
            if missing:
                raise ValueError(f"Column(s) {missing} were not found in metadata.")
        return _resolve_groups(groups, metadata)

    def get_n_splits(self, metadata):
        """Return number of splits for cross-validation."""
        groups = self._resolve_checked_groups(metadata)
        splitter = self.cv_class(**_materialize_cv_kwargs(self._cv_kwargs, metadata))
        get_n_splits_kwargs = {"X": metadata.index}
        if self._cv_uses_groups:
            get_n_splits_kwargs["groups"] = groups
        return splitter.get_n_splits(**get_n_splits_kwargs)

    def split(self, y, metadata):
        # here, I am getting the index across all entries
        all_index = metadata.index.to_numpy()
        groups = self._resolve_checked_groups(metadata)
        splitter = self.cv_class(**_materialize_cv_kwargs(self._cv_kwargs, metadata))
        self._last_split_metadata = None
        unique_groups, group_codes = np.unique(groups, return_inverse=True)
        n_groups = len(unique_groups)

        # Only pass groups to cv_classes that actually use them
        split_kwargs = {"X": all_index, "y": y}
        if self._cv_uses_groups:
            split_kwargs["groups"] = groups

        for train_group_idx, test_group_idx in splitter.split(**split_kwargs):
            train_groups = unique_groups[
                np.bincount(group_codes[train_group_idx], minlength=n_groups) > 0
            ].tolist()
            test_groups = unique_groups[
                np.bincount(group_codes[test_group_idx], minlength=n_groups) > 0
            ].tolist()

            split_metadata = {
                "train_datasets": tuple(train_groups),
                "test_dataset": (
                    test_groups[0] if len(test_groups) == 1 else tuple(test_groups)
                ),
            }
            inner_metadata = _splitter_metadata(splitter)
            if inner_metadata:
                split_metadata.update(inner_metadata)
            self._last_split_metadata = split_metadata
            yield all_index[train_group_idx], all_index[test_group_idx]

    def get_metadata(self):
        """Return metadata for the most recent split."""
        return self._last_split_metadata


def _stratified_order(y):
    """Order positions of ``y`` so that every prefix is class-stratified.

    Each sample gets the key ``rank_within_its_class / class_size``; a stable
    sort on this key places one sample of every class first (all keys 0), then
    interleaves classes in proportion to their size. Within a class the input
    order is kept, so the randomness of a shuffled pool is preserved.
    """
    y = np.asarray(y)
    keys = np.empty(len(y), dtype=float)
    for label in np.unique(y):
        positions = np.flatnonzero(y == label)
        keys[positions] = np.arange(len(positions)) / len(positions)
    return np.argsort(keys, kind="stable")


class LearningCurveSplitter(GroupsConsumerMixin, BaseCrossValidator):
    """Learning curve splitter following sklearn CV interface.

    This splitter creates train/test splits for learning curve evaluation,
    where the training set is progressively subsampled to different sizes
    while the test set remains fixed within each permutation.

    Can be used as cv_class for WithinSessionSplitter, CrossSessionSplitter, etc.

    Parameters
    ----------
    data_size : dict
        Dictionary with 'policy' (either 'ratio' or 'per_class') and 'value'
        (array of sizes). For 'ratio', values should be floats between 0 and 1
        representing the fraction of training data to use. For 'per_class',
        values should be integers representing the number of samples per class.
    n_perms : int or list
        Number of permutations per data_size value. If an int, the same number
        of permutations is used for all data sizes. If an array, it should have
        the same length as data_size['value'] and values should be monotonically
        decreasing (more permutations for smaller data sizes).
    test_size : float
        Fraction of data to use for testing. Defaults to ``0.2``.
    random_state : int, :class:`numpy.random.RandomState`, or None
        Controls the randomness of the permutations. Pass an int for
        reproducible output across multiple function calls. A shared
        ``RandomState`` is stateful and advances only as its base folds are
        consumed. ``None`` uses NumPy's process-global random state. Defaults
        to ``None``.
    on_few_trials : str
        What to do when a ``per_class`` size is larger than the smallest class
        in the training pool. ``"raise"`` raises a ``ValueError``, which stops
        the evaluation. ``"clip"`` lowers the size to the smallest class and
        warns; the requested size stays in ``data_size_value``. Several sizes
        clipped to the same value give repeated splits. Defaults to
        ``"raise"``.

    Attributes
    ----------
    n_splits_ : int
        Total number of splits (permutations x data_size steps).
    _current_perm : int
        Current permutation index (set during split iteration).
    _current_data_size : int
        Current data size (set during split iteration).

    Examples
    --------
    Using LearningCurveSplitter with WithinSessionSplitter:

    >>> from moabb.evaluations.splitters import (
    ...     WithinSessionSplitter,
    ...     LearningCurveSplitter,
    ... )
    >>> import numpy as np
    >>> splitter = WithinSessionSplitter(
    ...     n_folds=1,  # LearningCurveSplitter handles its own permutations
    ...     cv_class=LearningCurveSplitter,
    ...     data_size={"policy": "ratio", "value": np.array([0.1, 0.5, 1.0])},
    ...     n_perms=10,
    ...     test_size=0.2,
    ... )

    Notes
    -----
    The splitter yields (train_indices, test_indices) pairs where:
    - The test set is fixed for each permutation
    - The training set is subsampled according to data_size policy

    This replicates the old _evaluate_learning_curve behavior from
    WithinSessionEvaluation.
    """

    VALID_POLICIES = ["per_class", "ratio"]
    metadata_columns = ("data_size", "permutation", "data_size_value")

    def __init__(
        self,
        data_size: dict,
        n_perms: Union[int, Vector],
        test_size: float = 0.2,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
        # The following are accepted but not used (for compatibility with parent splitters)
        n_splits: Optional[int] = None,
        shuffle: bool = True,
        on_few_trials: str = "raise",
    ):
        self.data_size = data_size
        self.test_size = test_size
        self.random_state = random_state
        self.on_few_trials = on_few_trials

        # Validate and process data_size
        if data_size is None:
            raise ValueError("data_size must be provided")

        if "policy" not in data_size or "value" not in data_size:
            raise ValueError("data_size must have 'policy' and 'value' keys")

        if data_size["policy"] not in self.VALID_POLICIES:
            raise ValueError(
                f"{data_size['policy']} is not valid. "
                f"Please use one of {self.VALID_POLICIES}"
            )

        if on_few_trials not in ("raise", "clip"):
            raise ValueError(
                f"on_few_trials must be 'raise' or 'clip', got {on_few_trials!r}"
            )

        data_size_values = np.asarray(data_size["value"])
        if not np.all(np.diff(data_size_values) > 0):
            raise ValueError(
                "data_size['value'] must be sorted in strictly "
                "monotonically increasing order."
            )

        # Validate and process n_perms
        if n_perms is None:
            raise ValueError("n_perms must be provided")

        if isinstance(n_perms, int):
            self.n_perms = np.full_like(data_size_values, n_perms, dtype=int)
        else:
            self.n_perms = np.asarray(n_perms, dtype=int)
            if len(self.n_perms) != len(data_size_values):
                raise ValueError(
                    "Number of elements in n_perms must be equal "
                    "to number of elements in data_size['value']"
                )
            if not np.all(np.diff(self.n_perms) <= 0):
                raise ValueError(
                    "If n_perms is passed as an array, it has to be "
                    "monotonically decreasing"
                )

        # Calculate total number of splits
        self.n_splits_ = int(np.sum(self.n_perms))

        # Store metadata about current split (updated during iteration)
        self._current_perm = None
        self._current_data_size = None
        self._current_data_size_value = None

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return total number of splits.

        Parameters
        ----------
        X : object
            Ignored.
        y : object
            Ignored.
        groups : object
            Ignored.

        Returns
        -------
        n_splits : int
            Total number of splits (upper bound; can be lower if some splits
            are skipped due to single-class training sets).
        """
        return self.n_splits_

    def _get_data_size_subsets(self, y):
        """Get indices for each data size step.

        Parameters
        ----------
        y : :class:`numpy.ndarray`
            Target labels for the training set.

        Returns
        -------
        indices : list of arrays
            List of index arrays, one for each data size step.
        """
        if self.data_size["policy"] == "ratio":
            vals = np.array(self.data_size["value"])
            if np.any(vals < 0) or np.any(vals > 1):
                raise ValueError("Data subset ratios must be in range [0, 1]")
            upto = np.ceil(vals * len(y)).astype(int)
            # Prefixes of a class-interleaved ordering of the (already shuffled)
            # pool: sizes and nesting are unchanged, but small subsets keep
            # every class instead of whatever an unstratified prefix holds.
            order = _stratified_order(y)
            indices = [order[:i] for i in upto]
        elif self.data_size["policy"] == "per_class":
            classwise_indices = {}
            n_smallest_class = np.inf
            for cl in np.unique(y):
                cl_i = np.where(cl == y)[0]
                classwise_indices[cl] = cl_i
                n_smallest_class = (
                    len(cl_i) if len(cl_i) < n_smallest_class else n_smallest_class
                )
            indices = []
            for ds in self.data_size["value"]:
                if self.on_few_trials == "clip" and ds > n_smallest_class:
                    warn(f"Clipping {ds} per class to {n_smallest_class}.", stacklevel=2)
                    ds = n_smallest_class
                if ds > n_smallest_class:
                    raise ValueError(
                        f"Smallest class has {n_smallest_class} samples. "
                        f"Desired samples per class {ds} is too large."
                    )
                indices.append(
                    np.concatenate(
                        [classwise_indices[cl][:ds] for cl in classwise_indices]
                    )
                )
        else:
            raise ValueError(f"Unknown policy {self.data_size['policy']}")
        return indices

    def split(self, X, y, groups=None):
        """Generate train/test indices for learning curve evaluation.

        Parameters
        ----------
        X : :class:`numpy.ndarray`
            Training data, of shape ``(n_samples, n_features)``.
        y : :class:`numpy.ndarray`
            Target labels, of shape ``(n_samples,)``.
        groups : :class:`numpy.ndarray` or None
            Group labels, of shape ``(n_samples,)``. If provided, splits are
            made on groups (no group appears in both train and test).

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        y = np.asarray(y)
        if groups is not None:
            groups = np.asarray(groups)

        # Create base train/test splits
        # Use StratifiedShuffleSplit when no groups are provided, otherwise
        # split by groups to avoid session/subject leakage.
        max_perms = int(np.max(self.n_perms))
        if groups is None:
            splitter = StratifiedShuffleSplit(
                n_splits=max_perms,
                test_size=self.test_size,
                random_state=self.random_state,
            )
            base_splits = splitter.split(X, y)
        else:
            # The grouped base splitter owns the caller/global RNG stream.
            # Copy its initial state for subsampling so requesting one result
            # neither consumes future base folds nor changes their test sets.
            subsample_rng = _copy_random_state(self.random_state)
            splitter = GroupShuffleSplit(
                n_splits=max_perms,
                test_size=self.test_size,
                random_state=self.random_state,
            )
            base_splits = splitter.split(X, y, groups=groups)

        # Generate all permutations
        for perm_i, (train_idx_full, test_idx) in enumerate(base_splits):
            if groups is not None:
                # `_get_data_size_subsets` takes a prefix, while
                # GroupShuffleSplit returns ascending training indices.
                train_idx_full = subsample_rng.permutation(train_idx_full)
            # For this permutation, get the training data labels
            y_train_full = y[train_idx_full]

            # Get subset indices for each data size step
            data_size_steps = self._get_data_size_subsets(y_train_full)
            has_two_classes = False

            # Iterate over data size steps
            for di, subset_indices in enumerate(data_size_steps):
                # Skip if we've exceeded n_perms for this data size
                if perm_i >= self.n_perms[di]:
                    continue

                # Get the actual training indices (subset of the full training set)
                train_idx = train_idx_full[subset_indices]

                # Skip splits where training set collapses to single class
                # (can happen with small data_size values or imbalanced datasets;
                # subsets are nested so once >= 2 classes are present, larger steps keep them)
                if not has_two_classes:
                    y_sub = y[train_idx]
                    if len(y_sub) < 2 or np.all(y_sub == y_sub[0]):
                        warn(
                            "Skipping split: training set has only one class "
                            f"(data_size={len(subset_indices)}, perm={perm_i + 1})",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue
                    has_two_classes = True

                # Update current split metadata
                self._current_perm = perm_i + 1  # 1-indexed for user display
                self._current_data_size = len(subset_indices)
                self._current_data_size_value = self.data_size["value"][di]

                yield train_idx, test_idx

    def get_metadata(self):
        """Get metadata about the current split.

        Returns
        -------
        metadata : dict
            Dictionary with 'permutation', 'data_size' and 'data_size_value' keys.
            Only valid during or after iteration.
        """
        return {
            "permutation": self._current_perm,
            "data_size": self._current_data_size,
            "data_size_value": self._current_data_size_value,
        }


class PurgedEpochKFold(GroupsConsumerMixin, BaseCrossValidator):
    """Contiguous within-recording CV without overlapping raw epoch windows.

    Pass groups with three columns: (recording_id, event_sample,
    epoch_n_samples). Recording IDs must distinguish reused run names across
    subjects and sessions. Sample starts and lengths must be exact integers;
    windows are half-open [start, start + length).

    This prevents direct overlap of declared raw epoch extraction windows,
    *not* leakage through preprocessing of the continuous signal: an IIR
    filter applied before epoching can couple non-overlapping windows.
    No automatic paradigm/evaluation integration is performed.
    """

    def __init__(self, n_splits=5):
        if (
            isinstance(n_splits, (bool, np.bool_))
            or not isinstance(n_splits, (int, np.integer))
            or n_splits < 2
        ):
            raise ValueError("n_splits must be an integer >= 2.")
        self.n_splits = int(n_splits)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    @staticmethod
    def _parse_groups(groups, n_samples):
        if groups is None:
            raise ValueError("PurgedEpochKFold requires explicit epoch timing groups.")
        values = np.asarray(groups, dtype=object)
        if values.shape != (n_samples, 3):
            raise ValueError(
                "groups must be an (n_epochs, 3) array of "
                "(recording_id, event_sample, epoch_n_samples)."
            )
        # Normalize hashable recording identities to integer codes. Comparing
        # a NumPy object array against a tuple-valued ID broadcasts the tuple
        # instead of comparing each complete recording identity.
        identities = values[:, 0].tolist()

        def missing_identity(value):
            if value is None:
                return True
            if isinstance(value, (float, np.floating)):
                return bool(np.isnan(value))
            if isinstance(value, tuple):
                return any(missing_identity(part) for part in value)
            return False

        if any(missing_identity(value) for value in identities):
            raise ValueError("recording_id must not be missing.")
        recording_codes = {}
        try:
            runs = np.fromiter(
                (
                    recording_codes.setdefault(value, len(recording_codes))
                    for value in identities
                ),
                dtype=np.intp,
                count=n_samples,
            )
        except TypeError as error:
            raise ValueError("recording_id must be hashable.") from error
        limits = np.iinfo(np.int64)
        min_i64, max_i64 = int(limits.min), int(limits.max)
        int_types = (int, np.integer)
        bool_types = (bool, np.bool_)
        parsed = []
        for column in (values[:, 1], values[:, 2]):
            ints = []
            for raw in column.tolist():
                if isinstance(raw, bool_types) or not isinstance(raw, int_types):
                    raise ValueError("Epoch sample coordinates must be integers.")
                value = int(raw)
                if not min_i64 <= value <= max_i64:
                    raise ValueError("Epoch sample coordinate exceeds int64 range.")
                ints.append(value)
            parsed.append(np.asarray(ints, dtype=np.int64))
        starts, lengths = parsed
        if np.any(lengths <= 0):
            raise ValueError("epoch_n_samples must be strictly positive.")
        if np.any(starts > max_i64 - lengths):
            raise ValueError("Epoch interval stop exceeds int64 range.")
        return runs, starts, lengths

    @staticmethod
    def _overlap_mask(train_start, train_stop, test_start, test_stop):
        """Exact half-open intersection in O((N+M) log M), linear memory."""
        if not len(train_start) or not len(test_start):
            return np.zeros(len(train_start), dtype=bool)
        order = np.argsort(test_start, kind="stable")
        sorted_starts = test_start[order]
        max_stop = np.maximum.accumulate(test_stop[order])
        before = np.searchsorted(sorted_starts, train_stop, side="left")
        overlaps = before > 0
        overlaps[overlaps] = max_stop[before[overlaps] - 1] > train_start[overlaps]
        return overlaps

    def split(self, X, y=None, groups=None):
        n_samples = len(X)
        if n_samples < self.n_splits:
            raise ValueError("Not enough epochs for requested folds.")
        runs, starts, lengths = self._parse_groups(groups, n_samples)
        y = None if y is None else np.asarray(y)
        if y is not None and len(y) != n_samples:
            raise ValueError("y must contain one label per epoch.")

        stops = starts + lengths
        # Chronological blocks within each recording. No class-balanced DP:
        # fail closed if a contiguous fold cannot support every class.
        # Group recordings once, retaining the stable order for equal starts.
        order = np.lexsort((starts, runs))
        counts = np.bincount(runs)
        if np.any(counts < self.n_splits):
            raise ValueError("Each recording needs at least n_splits epochs.")
        offsets = np.cumsum(counts) - counts
        size, remainder = np.divmod(counts, self.n_splits)
        folds = np.arange(self.n_splits)
        # Same block sizes as np.array_split, including the remainder.
        boundaries = (
            offsets[:, None]
            + size[:, None] * folds
            + np.minimum(remainder[:, None], folds)
        ).ravel()
        first_start = starts[order[boundaries]].reshape(-1, self.n_splits)
        max_stop = np.maximum.reduceat(stops[order], boundaries).reshape(
            -1, self.n_splits
        )
        fold_ids = np.empty(n_samples, dtype=np.intp)
        fold_ids[order] = np.repeat(
            np.tile(folds, len(counts)), np.diff(np.append(boundaries, n_samples))
        )

        n_required = len(np.unique(y)) if y is not None else 0
        for fold in range(self.n_splits):
            testing = fold_ids == fold
            test = np.flatnonzero(testing)
            # Every earlier window starts no later than every test window;
            # it overlaps iff it ends after the first test start. Conversely,
            # a later window overlaps iff it starts before the last test stop.
            purged = ((fold_ids < fold) & (stops > first_start[runs, fold])) | (
                (fold_ids > fold) & (starts < max_stop[runs, fold])
            )
            train = np.flatnonzero(~testing & ~purged)
            if not len(train) or not len(test):
                raise ValueError("Purging removed an entire train or test fold.")
            if y is not None:
                if (
                    len(np.unique(y[train])) != n_required
                    or len(np.unique(y[test])) != n_required
                ):
                    raise ValueError("A purged fold lacks a class in train or test.")
            yield train, test
