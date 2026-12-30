import logging
import math
import sys
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from copy import deepcopy
from hashlib import sha256
from itertools import chain
from pickle import PicklingError, dumps
from time import perf_counter
from typing import Optional, Union
from uuid import uuid4
from warnings import warn

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.metadata_routing import get_routing_for_object

from moabb.analysis import Results
from moabb.analysis.results import _RESULT_HOOKS, _EvaluationPipelines, get_string_rep
from moabb.datasets.base import (  # noqa: F401 - CacheConfig used in type hints
    BaseDataset,
    CacheConfig,
)
from moabb.evaluations.splitters import (
    _cv_keyword_capability,
    _resolve_groups,
    _ResolvedCV,
)
from moabb.evaluations.utils import (
    SENSOR_METADATA_KEYS,
    Emissions,
    _carbonfootprint,
    _convert_sklearn_params_to_optuna,
    _copy_sensor_value,
    _create_save_path,
    _create_scorer,
    _DictScorer,
    _ensure_fitted,
    _get_nchan,
    _pipeline_predict_sensor_requests,
    _pipeline_requests_sensor_info,
    _pipeline_requires_epochs,
    _prefix_param_grid,
    _save_model_cv,
    _score_and_update,
    _SensorMetadataWrapper,
    _unwrap_sensor_search,
    _update_result_with_scores,
    _wrap_scoring_estimator,
    check_search_available,
    extract_sensor_info,
)
from moabb.paradigms.base import BaseParadigm, BaseProcessing
from moabb.utils import verbose


search_methods, optuna_available = check_search_available()

log = logging.getLogger(__name__)

# Columns every result row already carries; a splitter's metadata_columns that
# name one of them (e.g. "subject", "session") must not be stored a second time
# as an extra column, which Results cannot write for string values.
RESULT_COLUMNS = frozenset(
    {
        "dataset",
        "pipeline",
        "subject",
        "session",
        "score",
        "time",
        "samples",
        "samples_test",
        "n_classes",
        "channels",
        "n_sessions",
    }
)


def _validate_postprocess_pipeline(postprocess_pipeline):
    """Validate that postprocess_pipeline is None or a scikit-learn transformer."""
    if postprocess_pipeline is None:
        return
    if not (
        isinstance(postprocess_pipeline, BaseEstimator)
        and callable(getattr(postprocess_pipeline, "transform", None))
    ):
        raise TypeError(
            "postprocess_pipeline must be a scikit-learn transformer "
            "(a BaseEstimator implementing 'transform') or None, "
            f"got {type(postprocess_pipeline).__name__}."
        )


def _dataset_result_rows(frame, dataset):
    """Select this evaluation's cohort from a shared results store."""
    if frame.empty or "dataset" not in frame:
        return frame
    keep = frame["dataset"] == dataset.code
    if "subject" in frame:
        keep &= frame["subject"].astype(str).isin(map(str, dataset.subject_list))
    return frame.loc[keep]


def _score_trialwise(estimator, X, y, scoring):
    """Score a fitted estimator from isolated, one-trial predictions.

    Calls the prediction method on single-trial slices ``X[i : i + 1]`` so
    every prediction sees exactly one target trial without refitting.
    """
    if scoring not in ("accuracy", "roc_auc"):
        raise TypeError(
            "Trialwise scoring supports the built-in 'accuracy' and 'roc_auc' "
            "metrics. Set one of them on the paradigm or use a blockwise "
            "CrossSubjectMode for a custom scorer."
        )

    if scoring == "accuracy":
        fn = estimator.predict
    elif hasattr(estimator, "decision_function"):
        fn = estimator.decision_function
    else:
        fn = estimator.predict_proba

    n_trials = len(X)
    response = (
        np.concatenate([fn(X[i : i + 1]) for i in range(n_trials)], axis=0)
        if n_trials
        else np.empty(0)
    )
    if scoring == "accuracy":
        score = accuracy_score(y, response)
    else:
        if response.ndim == 2:
            response = response[:, 1]
        score = roc_auc_score(y, response)
    return {"score": score}


# Making the optuna soft dependency


def _validate_inner_cv(inner_cv):
    """Validate ``inner_cv`` eagerly so invalid values fail at init time."""
    if inner_cv is None:
        return
    if isinstance(inner_cv, bool):
        raise TypeError(
            "inner_cv must be a cross-validation splitter instance, an integer "
            ">= 2, a reusable iterable of splits, or None, not bool."
        )
    if isinstance(inner_cv, (int, np.integer)):
        if inner_cv < 2:
            raise ValueError(f"inner_cv integer must be >= 2; got {int(inner_cv)}.")
        return
    if isinstance(inner_cv, type):
        raise TypeError(
            "inner_cv must be a cross-validation splitter instance, int, or "
            "None, not a class (e.g. pass GroupKFold(3) instead of GroupKFold)."
        )
    if isinstance(inner_cv, (str, bytes)):
        raise TypeError(
            "inner_cv must be a cross-validation splitter, int >= 2, reusable "
            f"iterable of splits, or None; got {type(inner_cv).__name__}."
        )
    if isinstance(inner_cv, Iterator):
        raise TypeError(
            "inner_cv cannot be a single-use iterator/generator because it is "
            "reused across outer folds; pass a splitter instance or a reusable "
            "iterable instead."
        )
    if callable(getattr(inner_cv, "split", None)) and callable(
        getattr(inner_cv, "get_n_splits", None)
    ):
        return
    if isinstance(inner_cv, Iterable):
        return
    raise TypeError(
        "inner_cv must be a cross-validation splitter (with split and "
        "get_n_splits methods), an integer >= 2, a reusable iterable of "
        f"splits, or None; got {type(inner_cv).__name__}."
    )


def _resolve_inner_cv(inner_cv, random_state):
    """Return the inner CV splitter for hyperparameter search.

    When ``inner_cv`` is ``None``, defaults to a 3-fold shuffled
    :class:`~sklearn.model_selection.StratifiedKFold`. Otherwise returns an
    isolated copy so stateful splitters are not mutated across folds.
    """
    if inner_cv is None:
        return StratifiedKFold(3, shuffle=True, random_state=random_state)
    return clone(inner_cv, safe=False)


def _inner_cv_uses_groups(inner_cv):
    """Return whether ``inner_cv`` consumes a ``groups`` array in ``split``."""
    if inner_cv is None or isinstance(inner_cv, (bool, int, np.integer)):
        return False
    try:
        with config_context(enable_metadata_routing=True):
            return "groups" in get_routing_for_object(inner_cv).consumes(
                "split", {"groups"}
            )
    except Exception:
        return False


def _resolve_inner_groups(inner_cv, group_spec, metadata, train_idx=None):
    """Resolve the training-fold group array when ``inner_cv`` consumes groups."""
    if group_spec is None or not _inner_cv_uses_groups(inner_cv):
        return None
    train_metadata = metadata if train_idx is None else metadata.iloc[train_idx]
    return _resolve_groups(group_spec, train_metadata)


def _grid_search_static(
    param_grid, name, grid_clf, inner_cv, scoring, n_jobs, optuna, time_out
):
    """Wrap a classifier in grid/optuna search if param_grid has an entry for name.

    Returns (wrapped_clf, is_search). Pure function for use in parallel workers.
    """
    extra_params = {}
    if param_grid is not None:
        if name in param_grid:
            if optuna:
                search = search_methods["optuna"]
                param_grid[name] = _convert_sklearn_params_to_optuna(param_grid[name])
                extra_params["timeout"] = time_out
            else:
                search = search_methods["grid"]

            refit = True
            if isinstance(scoring, (dict, list, tuple)):  # multi-metric
                primary = next(iter(scoring))  # dict key or first metric name
                if optuna:
                    # OptunaSearchCV takes one scorer: optimise the primary.
                    scoring = scoring[primary] if isinstance(scoring, dict) else primary
                else:
                    refit = primary  # GridSearchCV refits on the primary metric

            search = search(
                grid_clf,
                param_grid[name],
                refit=refit,
                cv=inner_cv,
                n_jobs=n_jobs,
                scoring=scoring,
                return_train_score=True,
                **extra_params,
            )
            return search, True
        else:
            return grid_clf, False
    else:
        return grid_clf, False


def _share_oas_grid_covariances(search):
    """Move fixed per-trial OAS outside a fold's inner hyperparameter search.

    Each epoch determines its own covariance. CSP and tangent space learn from
    multiple epochs and must still fit on each inner training split.
    """
    if (
        type(search) is not GridSearchCV
        or not isinstance(search.scoring, str)
        or search.scoring not in ("accuracy", "roc_auc")
        or not isinstance(search.param_grid, dict)
        or "pyriemann.estimation" not in sys.modules
    ):
        return search
    pipe = search.estimator
    if (
        type(pipe) is not Pipeline
        or len(pipe) != 3
        or pipe.memory is not None
        or pipe.verbose
        # Default is None before scikit-learn 1.10 and ("X_val",) from 1.10.
        or pipe.transform_input != Pipeline.__init__.__kwdefaults__["transform_input"]
    ):
        return search

    from pyriemann.estimation import Covariances

    (name, cov), (spatial_name, spatial), (clf_name, clf) = pipe.steps
    if (
        type(cov) is not Covariances
        or not isinstance(cov.estimator, str)
        or cov.estimator != "oas"
        or cov.kwds
        or not all(
            isinstance(k, str) and k.startswith((f"{spatial_name}__", f"{clf_name}__"))
            for k in search.param_grid
        )
    ):
        return search

    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    if type(spatial) not in (CSP, TangentSpace) or type(clf) not in (
        SVC,
        LogisticRegression,
    ):
        return search

    # Keep step-name validation and the learned transforms inside the search.
    search.estimator = Pipeline([(name, "passthrough"), *pipe.steps[1:]])
    return make_pipeline(cov, search)


def _evaluate_fold(
    X,
    y,
    metadata,
    config,
    dataset,
    pipeline_name,
    pipeline,
    train_idx,
    test_idx,
    subject,
    session,
    cv_ind,
    split_metadata=None,
    calib_idx=None,
    score_subjects=None,
):
    """Evaluate a single CV fold. Pure function, no shared mutable state.

    Parameters
    ----------
    X : :class:`numpy.ndarray` or :class:`mne.Epochs`
        Full data.
    y : :class:`numpy.ndarray`
        Labels.
    metadata : :class:`pandas.DataFrame`
        Metadata.
    config : dict
        Evaluation-wide settings (scoring, error_score, random_state, etc.).
    dataset : :class:`~moabb.datasets.base.BaseDataset`
        Dataset instance.
    pipeline_name : str
        Pipeline name.
    pipeline : :class:`sklearn.base.BaseEstimator`
        Sklearn pipeline.
    train_idx, test_idx : :class:`numpy.ndarray`
        Indices for train/test split.
    subject, session : int|str, str
        Subject and session identifiers.
    cv_ind : int
        Cross-validation fold index.
    split_metadata : dict | None
        Extra metadata from the splitter.
    score_subjects : sequence | None
        Held-out subjects whose results are still missing for this pipeline.
        When provided, the fold is fitted once and scored separately for these
        subjects.

    Returns
    -------
    list of dict
    """
    scoring = config["scoring"]
    error_score = config["error_score"]
    random_state = config["random_state"]
    param_grid = config["param_grid"]
    additional_columns = config["additional_columns"]
    score_per_session = config["score_per_session"]
    score_per_subject = config["score_per_subject"]
    mne_labels = config["mne_labels"]
    codecarbon_config = config["codecarbon_config"]
    trialwise = config.get("trialwise", False)

    # Fit the encoder on source labels only. Target labels never influence the
    # training representation.
    if not mne_labels:
        le = LabelEncoder()
        y_train = le.fit_transform(y[train_idx])
        y_test = le.transform(y[test_idx])
    else:
        y_train = y[train_idx]
        y_test = y[test_idx]

    sensor_info = config.get("sensor_info")

    cloned_pipe = clone(pipeline)
    inner_groups = None
    wrapped_sensor_search = False
    if param_grid is not None and pipeline_name in param_grid:
        inner_cv = _resolve_inner_cv(config.get("inner_cv"), random_state)
        search_pipe = cloned_pipe
        search_param_grid = param_grid
        if sensor_info is not None and _pipeline_requests_sensor_info(cloned_pipe):
            search_pipe = _SensorMetadataWrapper(cloned_pipe, sensor_info)
            search_param_grid = {
                pipeline_name: _prefix_param_grid(param_grid[pipeline_name])
            }
            wrapped_sensor_search = True
        cvclf, is_search = _grid_search_static(
            param_grid=search_param_grid,
            name=pipeline_name,
            grid_clf=search_pipe,
            inner_cv=inner_cv,
            scoring=scoring,
            n_jobs=config["n_jobs_grid"],
            optuna=config["optuna"],
            time_out=config["time_out"],
        )
        if is_search:
            inner_groups = _resolve_inner_groups(
                inner_cv, config.get("inner_groups"), metadata, train_idx
            )
    else:
        cvclf, is_search = cloned_pipe, False

    nchan = config.get("nchan")
    if nchan is None:
        nchan = _get_nchan(X)

    # Set up emissions tracker
    tracker = None
    if _carbonfootprint and codecarbon_config is not None:
        emissions_obj = Emissions(codecarbon_config=codecarbon_config)
        tracker = emissions_obj.create_tracker()
        tracker.start()

    # Optional transfer-learning calibration slice (raw). The protocol decides
    # whether it is offered as unlabeled or labeled target metadata.
    X_calib = y_calib = None
    if calib_idx is not None and len(calib_idx):
        X_calib = X[calib_idx]
        calibration_labeled = split_metadata is not None and split_metadata.get(
            "calibration_labeled", False
        )
        if calibration_labeled:
            y_calib = y[calib_idx] if mne_labels else le.transform(y[calib_idx])

    # Any metadata column (``device``, ``dataset``, ``subject``...) of the
    # training trials — as well as sensor metadata (``ch_names``, ``ch_pos``,
    # ``info``) — can be requested as fit metadata, e.g.
    # ``step.set_fit_request(device=True)`` or
    # ``step.set_fit_request(ch_names=True)``; only requested keys are passed.
    # When ``wrapped_sensor_search`` is True, sensor metadata is bound inside
    # ``_SensorMetadataWrapper`` so GridSearchCV never slices or indexes it.
    requested = config.get("requested_fit_params")
    if requested is None or is_search:
        candidate_keys = set(metadata.columns)
        if sensor_info is not None and not wrapped_sensor_search:
            candidate_keys.update(SENSOR_METADATA_KEYS.intersection(sensor_info))
        if split_metadata is not None and "calibration_size" in split_metadata:
            candidate_keys.add("subjects")
            if X_calib is not None:
                if y_calib is None:
                    candidate_keys.add("X_target_unlabeled")
                else:
                    candidate_keys.update(("X_target_labeled", "y_target_labeled"))
        with config_context(enable_metadata_routing=True):
            requested = get_routing_for_object(cvclf).consumes("fit", candidate_keys)

    fit_params = {}
    if requested:
        for col in metadata.columns:
            if col in requested:
                fit_params[col] = metadata[col].to_numpy()[train_idx]
        if sensor_info is not None and not wrapped_sensor_search:
            for key in SENSOR_METADATA_KEYS:
                if key in requested and key in sensor_info:
                    fit_params[key] = _copy_sensor_value(key, sensor_info[key])
        if split_metadata is not None and "calibration_size" in split_metadata:
            if "subjects" in requested:
                fit_params["subjects"] = metadata["subject"].to_numpy()[train_idx]
            if X_calib is not None:
                if y_calib is None:
                    if "X_target_unlabeled" in requested:
                        fit_params["X_target_unlabeled"] = X_calib
                else:
                    if "X_target_labeled" in requested:
                        fit_params["X_target_labeled"] = X_calib
                    if "y_target_labeled" in requested:
                        fit_params["y_target_labeled"] = y_calib

    if (
        is_search
        and not config["save_model"]
        and not fit_params
        and inner_groups is None
        and isinstance(X, np.ndarray)
        and X.ndim == 3
        and X.shape[1] <= X.shape[2]  # The covariance fits within the epoch's shape.
    ):
        cvclf = _share_oas_grid_covariances(cvclf)

    # Fit model
    task_name = None
    emissions = math.nan
    if tracker is not None:
        task_name = str(uuid4())
        tracker.start_task(task_name)
    fit_failed = False
    t_start = perf_counter()
    try:
        if fit_params:
            fit_kwargs = dict(fit_params)
            if inner_groups is not None:
                fit_kwargs["groups"] = inner_groups
            with config_context(enable_metadata_routing=True):
                cvclf.fit(X[train_idx], y_train, **fit_kwargs)
        elif inner_groups is not None:
            cvclf.fit(X[train_idx], y_train, groups=inner_groups)
        else:
            cvclf.fit(X[train_idx], y_train)
    except Exception:
        if error_score == "raise":
            raise
        log.warning(
            "Fitting %s failed on %s, subject %s, session %s, its score is set to %s",
            pipeline_name,
            dataset.code,
            np.unique(metadata["subject"].to_numpy()[test_idx]),
            np.unique(metadata["session"].to_numpy()[test_idx]),
            error_score,
            exc_info=True,
        )
        fit_failed = True
    duration = perf_counter() - t_start
    if tracker is not None:
        emissions_data = tracker.stop_task()
        emissions = emissions_data.emissions if emissions_data else math.nan
    if not fit_failed:
        if wrapped_sensor_search:
            _unwrap_sensor_search(cvclf, cloned_pipe)
        _ensure_fitted(cvclf)

    if tracker is not None:
        tracker.stop()

    # Optionally save model. A multi-subject cross-subject fold still trains
    # exactly one model, but each held-out subject owns its result/cache path.
    hdf5_path = config["hdf5_path"]
    eval_type = config["eval_type"]
    result_subjects = (
        list(score_subjects)
        if score_per_subject and score_subjects is not None
        else [subject]
    )
    if hdf5_path is not None and config["save_model"] and not fit_failed:
        for save_subject in result_subjects:
            model_save_path = _create_save_path(
                hdf5_path=hdf5_path,
                code=dataset.code,
                subject=save_subject,
                session="" if score_per_session else session,
                name=pipeline_name,
                grid=is_search,
                eval_type=eval_type,
                paradigm=config["paradigm"],
                suffix=config["suffix"],
            )
            _save_model_cv(model=cvclf, save_path=model_save_path, cv_index=str(cv_ind))

    scoring_clf = cvclf
    if not fit_failed and sensor_info is not None:
        scoring_clf = _wrap_scoring_estimator(
            cvclf, sensor_info, requested_predict=config.get("requested_predict_params")
        )

    scorer = None if trialwise else _create_scorer(scoring_clf, scoring)

    # Build score groups. Cross-subject folds can contain multiple held-out
    # subjects when using GroupKFold or another custom grouped splitter.
    score_groups = []

    if score_per_subject or score_per_session:
        test_meta = metadata.iloc[test_idx]
        test_sessions = test_meta["session"].to_numpy()
        if score_per_subject:
            test_subjects = test_meta["subject"].to_numpy()
            selected_subjects = (
                np.asarray(score_subjects)
                if score_subjects is not None
                else np.unique(test_subjects)
            )
            for group_subject in selected_subjects:
                subject_mask = test_subjects == group_subject
                if score_per_session:
                    for group_session in np.unique(test_sessions[subject_mask]):
                        mask = subject_mask & (test_sessions == group_session)
                        score_groups.append(
                            (test_idx[mask], y_test[mask], group_subject, group_session)
                        )
                else:
                    score_groups.append(
                        (
                            test_idx[subject_mask],
                            y_test[subject_mask],
                            group_subject,
                            session,
                        )
                    )
        else:
            for group_session in np.unique(test_sessions):
                mask = test_sessions == group_session
                score_groups.append(
                    (test_idx[mask], y_test[mask], subject, group_session)
                )
    else:
        score_groups = [(test_idx, y_test, subject, session)]

    results = []
    for group_idx, group_y, group_subject, group_session in score_groups:
        is_error = fit_failed
        try:
            if fit_failed:
                pass
            elif trialwise:
                score = _score_trialwise(scoring_clf, X[group_idx], group_y, scoring)
            else:
                score = scorer(scoring_clf, X[group_idx], group_y)
        except ValueError as err:
            if error_score == "raise":
                raise err
            is_error = True
        if is_error:
            # a multi-metric scorer reports one score per metric
            metrics = getattr(scorer, "_scorers", None) or ("score",)
            score = dict.fromkeys(metrics, error_score)

        res = {
            "time": duration,
            "dataset": dataset,
            "subject": group_subject,
            "session": group_session,
            "n_samples": len(train_idx),
            "n_samples_test": len(group_y),
            "n_samples_total": len(train_idx) + len(test_idx),
            "n_classes": len(np.unique(group_y)),
            "n_channels": nchan,
            "pipeline": pipeline_name,
            "is_error": is_error,
        }
        for col in additional_columns:
            if col not in res:
                if split_metadata and col in split_metadata:
                    res[col] = split_metadata[col]
                else:
                    res[col] = math.nan
        _update_result_with_scores(res, score)
        if _carbonfootprint:
            res["carbon_emission"] = 1000 * emissions
            res["codecarbon_task_name"] = task_name
        results.append(res)

    return results


class BaseEvaluation(ABC):
    """Base class that defines necessary operations for an evaluation.
    Evaluations determine what the train and test sets are and can implement
    additional data preprocessing steps for more complicated algorithms.

    Parameters
    ----------
    paradigm : :class:`~moabb.paradigms.base.BaseParadigm`
        The paradigm to use.
    datasets : list of :class:`~moabb.datasets.base.BaseDataset`
        The list of dataset to run the evaluation. If none, the list of
        compatible dataset will be retrieved from the paradigm instance.
    random_state : int or None
        If not None, can guarantee same seed for shuffling examples.
        Defaults to ``None``.
    n_jobs : int
        Number of jobs for fitting of pipeline. Defaults to ``1``.
    overwrite : bool
        If true, overwrite the results. Defaults to ``False``.
    error_score : str or float
        Value to assign to the score if an error occurs in estimator fitting. If set to
        ``’raise’``, the error is raised. Defaults to ``"raise"``.
    suffix : str
        Suffix for the results file.
    hdf5_path : str
        Specific path for storing the results.
    additional_columns : None
        Adding information to results.
    return_epochs : bool
        Use MNE epoch to train pipelines. Defaults to ``False``.
    return_raws : bool
        Use MNE raw to train pipelines. Defaults to ``False``.
    mne_labels : bool
        If returning MNE epoch, use original dataset label if True.
        Defaults to ``False``.
    n_splits : int or None
        Number of splits for cross-validation. If None, the number of splits
        is equal to the number of subjects. Defaults to ``None``.
    cv_class : type or None
        Optional cross-validation class to override the evaluation’s default
        splitter behavior. Defaults to ``None``.
    cv_kwargs : dict or None
        Keyword arguments passed to cv_class when constructing the splitter.
        Defaults to ``None``.
    groups : str, list of str, callable, or None
        What defines the cross-validation folds, forwarded to the evaluation's
        splitter as its ``groups`` argument: a metadata column name, a list of
        column names combined into a compound key, or a callable
        ``metadata -> array``. The metadata of
        :meth:`~moabb.paradigms.base.BaseParadigm.get_data` has the columns
        ``"subject"``, ``"session"``, ``"run"``, ``"dataset"`` (the code of the
        dataset each trial comes from, also inside a
        :class:`~moabb.datasets.compound_dataset.CompoundDataset`) and
        ``"device"`` (the recording device, see
        :func:`~moabb.datasets.metadata.devices.canonical_device`). With
        ``CrossSubjectEvaluation``, ``cv_class=LeaveOneGroupOut`` and
        ``groups="dataset"`` holds out one dataset at a time, ``groups="device"``
        one device at a time. A dataset is not a device: one dataset can use
        several devices and several datasets can share one. When ``None`` (the default), the splitter's own default grouping
        applies (e.g. ``"subject"`` / ``"session"`` / labels).
        Defaults to ``None``.
    save_model : bool
        Save model after training, for each fold of cross-validation if needed.
        Defaults to ``False``.
    cache_config : :class:`~moabb.datasets.base.CacheConfig` or None
        Configuration for caching of datasets. See :class:`moabb.datasets.base.CacheConfig` for details.
        Defaults to ``None``.
    optuna : bool
        If optuna is enable it will change the GridSearch to a RandomizedGridSearch with 15 minutes of cut off time.
        This option is compatible with list of entries of type None, bool, int, float and string.
        Defaults to ``False``.
    time_out : int
        Cut off time for the optuna search expressed in seconds.
        Only used with optuna equal to True. Defaults to ``60*15`` (15 minutes).
    verbose : bool, str, int, or None
        If not None, override the default MOABB logging level used by this evaluation
        (see ``moabb.utils.verbose`` for more information on how this is handled).
        If used, it should be passed as a keyword-argument only.
        Defaults to ``None``.
    codecarbon_config : dict or None
        Allow CodeCarbon script level configurations.
        Can use combination of CodeCarbon environment variable and configuration files.
        See CodeCarbon developer documentation for more information.
        Defaults to ``dict(output_methods=[], log_level="error")``.
    n_jobs_data : int
        Number of jobs used to load the subjects' data in parallel. It is
        forwarded as ``n_jobs`` to
        :meth:`~moabb.paradigms.base.BaseParadigm.get_data`, which reads
        subjects concurrently. Independent of ``n_jobs`` (loading happens
        before the folds are evaluated). Useful when reading is
        latency-bound, e.g. raw files on a network filesystem. Defaults to
        ``1`` (sequential, the previous behavior).
    inner_cv : int, cross-validation generator, or None
        Cross-validation splitting strategy used inside hyperparameter search
        (when ``param_grid`` is passed to :meth:`process` or :meth:`evaluate`).
        When ``None`` (the default), uses a 3-fold shuffled
        :class:`~sklearn.model_selection.StratifiedKFold` seeded with
        ``random_state``. When a group-aware splitter (e.g.
        :class:`~sklearn.model_selection.GroupKFold`,
        :class:`~sklearn.model_selection.StratifiedGroupKFold`, or
        :class:`~sklearn.model_selection.LeaveOneGroupOut`) is supplied, the
        training fold's group labels are forwarded automatically via
        ``groups`` using ``self.groups`` if set, or the evaluation's default
        grouping (``"subject"`` in :class:`CrossSubjectEvaluation`,
        ``"session"`` in :class:`CrossSessionEvaluation`, ``"run"`` in
        :class:`WithinSessionEvaluation`, and ``("session", "run")`` in
        :class:`WithinSubjectEvaluation`). Custom group-aware splitters should
        inherit from :class:`~sklearn.model_selection._split.GroupsConsumerMixin`
        or declare ``__metadata_request__split = {"groups": True}``.
        Defaults to ``None``.

    Notes
    -----
    Pipelines can opt into sensor metadata via scikit-learn metadata routing
    (``set_fit_request``, ``set_predict_request``, ``set_transform_request``,
    etc.) for any of ``ch_names`` (ordered ``tuple[str, ...]`` matching the
    channel axis of ``X``), ``ch_pos`` (``dict[str, np.ndarray]`` of 3D head
    coordinates or ``None`` when no montage is available), and ``info``
    (:class:`mne.Info`). Custom ``TransformerMixin`` steps that use
    ``set_transform_request(...)`` inside a :class:`~sklearn.pipeline.Pipeline`
    should also implement ``fit_transform(self, X, y=None, ...)`` so
    scikit-learn forwards metadata during ``fit_transform``. Pipelines that do
    not request these keys incur no overhead.

    .. versionadded:: 1.1.0
       n_splits, save_model, cache_config parameters.
    .. versionadded:: 1.1.1
       optuna, time_out parameters.
    .. versionadded:: 1.5
       verbose parameter.
    .. versionadded:: 1.8
       n_jobs_data parameter.
    """

    search = False
    _eval_type = None
    _default_inner_groups: Optional[Union[str, tuple[str, ...]]] = None
    _score_per_session = False
    _score_per_subject = False
    _needs_all_subjects = False
    _aggregate_folds = False

    @verbose
    def __init__(
        self,
        paradigm: "BaseParadigm",
        datasets: Optional[list["BaseDataset"]] = None,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        overwrite: bool = False,
        error_score: Union[str, float] = "raise",
        suffix: str = "",
        hdf5_path: Optional[str] = None,
        additional_columns: Optional[list[str]] = None,
        return_epochs: bool = False,
        return_raws: bool = False,
        mne_labels: bool = False,
        n_splits: Optional[int] = None,
        cv_class: Optional[type] = None,
        cv_kwargs: Optional[dict] = None,
        groups=None,
        save_model: bool = False,
        cache_config: Optional["CacheConfig"] = None,
        optuna: bool = False,
        time_out: int = 60 * 15,
        verbose: Optional[Union[bool, str, int]] = None,
        codecarbon_config: Optional[dict] = None,
        n_jobs_data: int = 1,
        inner_cv=None,
    ):
        _validate_inner_cv(inner_cv)
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.error_score = error_score
        self.hdf5_path = hdf5_path
        self.suffix = suffix
        self.return_epochs = return_epochs
        self.return_raws = return_raws
        self.mne_labels = mne_labels
        self.n_splits = n_splits
        self.cv_class = cv_class
        self.cv_kwargs = {} if cv_kwargs is None else cv_kwargs
        self._cv_internal_keys = frozenset()
        self._cv_explicit_keys = frozenset(self.cv_kwargs)
        self.groups = groups
        self.save_model = save_model
        self.cache_config = cache_config
        self.optuna = optuna
        self.time_out = time_out
        self.verbose = verbose
        self.emissions = Emissions(codecarbon_config=codecarbon_config)
        self.n_jobs_data = n_jobs_data
        self.inner_cv = inner_cv

        # Copy, because columns are added below and the list belongs to the caller.
        self.additional_columns = list(additional_columns or [])

        if self.cv_class is not None and hasattr(self.cv_class, "metadata_columns"):
            for col in self.cv_class.metadata_columns:
                if col not in self.additional_columns and col not in RESULT_COLUMNS:
                    self.additional_columns.append(col)

        if self.optuna and not optuna_available:
            raise ImportError("Optuna is not available. Please install it first.")
        if (self.time_out != 60 * 15) and not self.optuna:
            warn(
                "time_out parameter is only used when optuna is enabled. "
                "Ignoring time_out parameter.",
                stacklevel=2,
            )
        # check paradigm
        if not isinstance(paradigm, BaseParadigm):
            raise (ValueError("paradigm must be an Paradigm instance"))
        self.paradigm = paradigm
        scorer = _create_scorer(None, self.paradigm.scoring)
        if not isinstance(scorer, _DictScorer):
            scoring_keys = [f"score_{key}" for key in scorer._scorers.keys()]
            self.additional_columns.extend(scoring_keys)

        # check labels
        if self.mne_labels and not self.return_epochs:
            raise (ValueError("mne_labels could only be set with return_epochs"))

        # if no dataset provided, then we get the list from the paradigm
        # Auto-selected datasets are filtered quietly (INFO); datasets the user
        # passed explicitly keep the WARNING when dropped (#862).
        user_selected = datasets is not None
        if datasets is None:
            datasets = self.paradigm.datasets

        if not isinstance(datasets, list):
            if isinstance(datasets, BaseDataset):
                datasets = [datasets]
            else:
                raise (ValueError("datasets must be a list or a dataset instance"))

        for dataset in datasets:
            if not (isinstance(dataset, BaseDataset)):
                raise (ValueError("datasets must only contains dataset instance"))
        kept, reasons = [], []
        report = log.warning if user_selected else log.info
        for dataset in datasets:
            valid_for_paradigm = self.paradigm.is_valid(dataset)
            valid_for_eval = self.is_valid(dataset)
            if not valid_for_paradigm:
                reasons.append(f"{dataset} not compatible with paradigm")
            elif not valid_for_eval:
                # Get specific reason for incompatibility
                eval_type = self.__class__.__name__
                reason = self._get_incompatibility_reason(dataset)
                reasons.append(f"{dataset} not compatible with {eval_type}: {reason}")
            else:
                kept.append(dataset)
                continue
            report(f"{reasons[-1]}. Removing this dataset from the list.")

        # A new list, so that the caller can pass theirs to another evaluation.
        if len(kept) > 0:
            self.datasets = kept
        else:
            # The per-dataset reasons may have been logged at INFO only.
            raise Exception(
                "No datasets left after paradigm and evaluation checks: "
                + "; ".join(reasons)
            )

        self.results = Results(
            type(self),
            type(self.paradigm),
            overwrite=overwrite,
            suffix=suffix,
            hdf5_path=self.hdf5_path,
            additional_columns=self.additional_columns,
        )

        self._set_score_context(None)

    def _set_score_context(self, param_grid, dataset=None):
        if dataset is None and len(self.datasets) == 1:
            dataset = self.datasets[0]
        cv = (self.n_splits, self.cv_class, self.cv_kwargs, self.groups)
        protocol = (getattr(self, "splitter", None), getattr(self, "cs_mode", None))
        sessions = None if dataset is None else dataset._selected_sessions
        cohort = (
            dataset.subject_list
            if dataset is not None and self._needs_all_subjects
            else None
        )
        filters = getattr(self.paradigm, "filters", None)
        excluded = {
            "hdf5_path",
            "save_model",
            "codecarbon_config",
            "suffix",
            "param_grid",
            "inner_groups",
        }
        if self.inner_cv is None or not param_grid:
            excluded.add("inner_cv")
        config = {
            k: v
            for k, v in self._build_eval_config(param_grid).items()
            if k not in excluded
        }
        scoring = config["scoring"]
        if isinstance(scoring, dict):
            scorers = scoring.values()
        elif isinstance(scoring, (list, tuple, set)):
            scorers = scoring
        else:
            scorers = (scoring,)
        try:
            # Pickle stores a function's name, which can outlive its implementation.
            if any(map(callable, scorers)):
                raise PicklingError("Callable scorer")
            settings = (config, cv, protocol, sessions, cohort, filters)
            self.results._score_key = sha256(dumps(settings)).hexdigest()
        except (PicklingError, TypeError, AttributeError):
            self.results._score_key = uuid4().hex  # Never reuse unidentifiable settings.
        self.results._score_grids = param_grid or {}

    def _resolve_cv(self, default_class, default_kwargs=None):
        """Resolve the cross-validation class and kwargs for a splitter."""
        cv_class = default_class if self.cv_class is None else self.cv_class
        cv_kwargs = {} if default_kwargs is None else dict(default_kwargs)
        if self.cv_class is not None:
            cv_kwargs = {
                name: value
                for name, value in cv_kwargs.items()
                if _cv_keyword_capability(cv_class, name) is True
            }
        cv_kwargs.update(self.cv_kwargs)
        explicit_keys = frozenset(self.cv_kwargs) - self._cv_internal_keys
        self._cv_explicit_keys = explicit_keys
        return cv_class, _ResolvedCV(cv_kwargs, explicit_keys)

    def _load_data(
        self, dataset, run_pipes, process_pipeline, postprocess_pipeline, subjects=None
    ):
        """Load data for an evaluation, handling epoch requirements.

        Parameters
        ----------
        dataset : BaseDataset
            The dataset to load.
        run_pipes : dict
            Pipelines to run (used to check epoch requirements).
        process_pipeline : :class:`sklearn.pipeline.Pipeline`
            The processing pipeline.
        postprocess_pipeline : :class:`sklearn.pipeline.Pipeline` | None
            Optional post-processing pipeline.
        subjects : list | None
            List of subjects to load. If None, loads all subjects.

        Returns
        -------
        X : :class:`numpy.ndarray` or :class:`mne.Epochs`
            The loaded data.
        y : :class:`numpy.ndarray`
            The labels.
        metadata : DataFrame
            The metadata.
        """
        requires_epochs = any(
            _pipeline_requires_epochs(clf) for clf in run_pipes.values()
        )
        return_epochs = True if requires_epochs else self.return_epochs
        if requires_epochs:
            process_pipelines = None
        else:
            # A filter-bank paradigm builds one processing pipeline per band and
            # ``get_data`` stacks their outputs on a last axis. ``process_pipeline``
            # is only the first of them (it keys the results), so passing it alone
            # trained and scored filter-bank pipelines on the first band only.
            process_pipelines = self.paradigm.make_process_pipelines(
                dataset,
                return_epochs=return_epochs,
                return_raws=self.return_raws,
                postprocess_pipeline=postprocess_pipeline,
            )
            if len(process_pipelines) <= 1:
                process_pipelines = [process_pipeline]
        kwargs = {
            "dataset": dataset,
            "return_epochs": return_epochs,
            "return_raws": self.return_raws,
            "cache_config": self.cache_config,
            "postprocess_pipeline": postprocess_pipeline,
            "process_pipelines": process_pipelines,
        }
        if subjects is not None:
            kwargs["subjects"] = subjects
        if self.n_jobs_data != 1:  # keep custom get_data without n_jobs working
            kwargs["n_jobs"] = self.n_jobs_data
        return self.paradigm.get_data(**kwargs)

    def _probe_sensor_info(self, dataset, subjects, verify_all=False):
        """Extract post-paradigm sensor info from recordings of ``dataset``."""
        probe_pipeline = self.paradigm.make_process_pipelines(
            dataset, return_epochs=True, return_raws=False
        )[0]
        probe_subjects = subjects if subjects else dataset.subject_list
        first_info = None
        for subject in probe_subjects:
            data = dataset.get_data(subjects=[subject], process_pipeline=probe_pipeline)
            for sessions in data.values():
                for runs in sessions.values():
                    for epochs in runs.values():
                        if epochs is None:
                            continue
                        extracted = extract_sensor_info(epochs)
                        if first_info is None:
                            first_info = extracted
                            if not verify_all:
                                return first_info
                        elif extracted["ch_names"] != first_info["ch_names"]:
                            raise ValueError(
                                "Sensor metadata routing requires a consistent channel "
                                "set across recordings; specify `channels` on the "
                                "paradigm to harmonize recordings."
                            )
        return first_info

    def _load_data_with_sensor_info(
        self, dataset, run_pipes, process_pipeline, postprocess_pipeline, subjects=None
    ):
        """Load data and, when requested by any pipeline, extract sensor info."""
        needs_sensor_info = any(
            _pipeline_requests_sensor_info(clf) for clf in run_pipes.values()
        )
        if not needs_sensor_info:
            X, y, metadata = self._load_data(
                dataset,
                run_pipes,
                process_pipeline,
                postprocess_pipeline,
                subjects=subjects,
            )
            return X, y, metadata, None

        requires_epochs = any(
            _pipeline_requires_epochs(clf) for clf in run_pipes.values()
        )
        effective_return_epochs = True if requires_epochs else self.return_epochs
        resolved_cache = CacheConfig.make(self.cache_config)
        filters = getattr(self.paradigm, "filters", None)
        can_single_pass_epochs = (
            not effective_return_epochs
            and not self.return_raws
            and postprocess_pipeline is None
            and filters is not None
            and len(filters) == 1
            and type(self.paradigm).make_process_pipelines
            is BaseProcessing.make_process_pipelines
            and type(self.paradigm)._get_array_pipeline
            is BaseProcessing._get_array_pipeline
            and type(self.paradigm).get_data is BaseProcessing.get_data
            and not (
                resolved_cache.use
                or resolved_cache.save_array
                or resolved_cache.overwrite_array
            )
        )
        if can_single_pass_epochs and process_pipeline is not None:
            default_pipelines = self.paradigm.make_process_pipelines(
                dataset, return_epochs=False, return_raws=False, postprocess_pipeline=None
            )
            can_single_pass_epochs = len(default_pipelines) == 1 and get_string_rep(
                process_pipeline
            ) == get_string_rep(default_pipelines[0])
        single_pass_channel_mismatch = False
        if can_single_pass_epochs:
            kwargs = {
                "dataset": dataset,
                "return_epochs": True,
                "return_raws": False,
                "cache_config": self.cache_config,
                "postprocess_pipeline": None,
                "process_pipelines": None,
            }
            if subjects is not None:
                kwargs["subjects"] = subjects
            if self.n_jobs_data != 1:
                kwargs["n_jobs"] = self.n_jobs_data
            try:
                epochs, y, metadata = self.paradigm.get_data(**kwargs)
            except ValueError as err:
                # Cross-run MNE Info differences (e.g., dev_head_t, bads) or
                # heterogeneous recordings prevent concatenating Epochs; fall
                # back to the array path and validate channel consistency there.
                single_pass_channel_mismatch = "different channels" in str(err)
            else:
                sensor_info = extract_sensor_info(epochs)
                X = epochs.get_data(copy=True)
                unit_factor = dataset.unit_factor
                if unit_factor != 1:
                    if np.can_cast(type(unit_factor), X.dtype, casting="same_kind"):
                        X *= unit_factor
                    else:
                        X = X * unit_factor
                return X, y, metadata, sensor_info

        X, y, metadata = self._load_data(
            dataset, run_pipes, process_pipeline, postprocess_pipeline, subjects=subjects
        )
        if effective_return_epochs:
            sensor_info = extract_sensor_info(X)
        elif self.return_raws and X:
            raws = [item[0] if isinstance(item, list) else item for item in X]
            sensor_info = extract_sensor_info(raws[0])
            if self.paradigm.channels is None and len(raws) > 1:
                expected_ch = sensor_info["ch_names"]
                for raw in raws[1:]:
                    if tuple(raw.ch_names) != expected_ch:
                        raise ValueError(
                            "Sensor metadata routing requires a consistent channel "
                            "set across recordings; specify `channels` on the "
                            "paradigm to harmonize recordings."
                        )
        else:
            if (
                isinstance(X, np.ndarray)
                and X.dtype == object
                and len({trial.shape[0] for trial in X}) > 1
            ):
                raise ValueError(
                    "Sensor metadata routing requires a consistent channel set "
                    "across recordings; specify `channels` on the paradigm to "
                    "harmonize recordings."
                )
            sensor_info = self._probe_sensor_info(
                dataset,
                subjects,
                verify_all=single_pass_channel_mismatch or self.paradigm.channels is None,
            )
        return X, y, metadata, sensor_info

    @staticmethod
    def _get_nchan(X):
        """Extract number of channels from data (Epochs or ndarray)."""
        return _get_nchan(X)

    def _build_scored_result(
        self,
        dataset,
        subject,
        session,
        pipeline,
        n_samples,
        n_channels,
        duration,
        scorer,
        model,
        X_test,
        y_test,
        split_metadata=None,
        **extra,
    ):
        """Build a result dict and score it in one place."""
        metadata = {}
        if split_metadata is None:
            splitter = getattr(self, "cv", None)
            if splitter is not None and hasattr(splitter, "get_metadata"):
                split_metadata = splitter.get_metadata()
        if split_metadata:
            metadata.update(split_metadata)
        metadata.update(extra)
        res = self._build_result(
            dataset,
            subject,
            session,
            pipeline,
            n_samples,
            n_channels,
            duration,
            **metadata,
        )
        res["n_samples_test"] = len(y_test)
        res["n_classes"] = len(np.unique(y_test))
        try:
            return _score_and_update(res, scorer, model, X_test, y_test)
        except ValueError as err:
            if self.error_score == "raise":
                raise err
            res["score"] = self.error_score
            return res

    def _fit_cv(
        self, model, X_train, y_train, tracker=None, groups=None, fit_params=None
    ):
        """Fit a model for a CV fold with optional CodeCarbon tracking."""
        task_name = None
        emissions = math.nan
        if tracker is not None:
            task_name = str(uuid4())
            tracker.start_task(task_name)
        t_start = perf_counter()
        if fit_params:
            fit_kwargs = dict(fit_params)
            if groups is not None:
                fit_kwargs["groups"] = groups
            with config_context(enable_metadata_routing=True):
                model.fit(X_train, y_train, **fit_kwargs)
        elif groups is not None:
            model.fit(X_train, y_train, groups=groups)
        else:
            model.fit(X_train, y_train)
        duration = perf_counter() - t_start
        if tracker is not None:
            emissions_data = tracker.stop_task()
            emissions = emissions_data.emissions if emissions_data else math.nan
        _ensure_fitted(model)
        return duration, emissions, task_name

    def _maybe_save_model_cv(
        self, model, dataset, subject, session, name, cv_ind, eval_type
    ):
        """Save model for a CV fold when saving is enabled."""
        if self.hdf5_path is None or not self.save_model:
            return
        model_save_path = _create_save_path(
            hdf5_path=self.hdf5_path,
            code=dataset.code,
            subject=subject,
            session=session,
            name=name,
            grid=self.search,
            eval_type=eval_type,
            paradigm=type(self.paradigm).__name__,
            suffix=self.suffix,
        )
        _save_model_cv(model=model, save_path=model_save_path, cv_index=str(cv_ind))

    @staticmethod
    def _attach_emissions(res, emissions, task_name):
        res["carbon_emission"] = 1000 * emissions
        res["codecarbon_task_name"] = task_name

    def _build_result(
        self,
        dataset,
        subject,
        session,
        pipeline,
        n_samples,
        n_channels,
        duration,
        **extra,
    ):
        """Build a result dictionary with all required columns.

        This is the single place where the evaluation result schema is defined.
        All evaluation subclasses should use this instead of constructing the
        dict manually, so the schema stays consistent when columns are added
        or evaluations are merged.

        Any ``additional_columns`` not provided via *extra* are defaulted to
        NaN so that ``Results.add()`` never fails on a missing key.
        """
        res = {
            "time": duration,
            "dataset": dataset,
            "subject": subject,
            "session": session,
            "n_samples": n_samples,
            "n_channels": n_channels,
            "pipeline": pipeline,
            "n_samples_test": 0,
            "n_classes": 0,
        }
        for col in self.additional_columns:
            if col not in res:
                res[col] = extra.get(col, math.nan)
        return res

    def _create_splitter(self):
        """Create the splitter for this evaluation type.

        Subclasses should override this to return their specific splitter.
        Returns None if the subclass doesn't support the flattened parallel
        approach (falls back to the old process flow).
        """
        return None

    def _inner_groups_spec(self):
        """Return the grouping specification for a group-aware ``inner_cv``."""
        if self.groups is not None:
            return self.groups
        return self._default_inner_groups

    def _build_eval_config(self, param_grid):
        """Build evaluation-wide config dict shared across all fold tasks."""
        return {
            "scoring": self.paradigm.scoring,
            "error_score": self.error_score,
            "random_state": self.random_state,
            "optuna": self.optuna,
            "time_out": self.time_out,
            "n_jobs_grid": 1,
            "additional_columns": self.additional_columns,
            "save_model": self.save_model,
            "hdf5_path": self.hdf5_path,
            "eval_type": self._eval_type or self.__class__.__name__,
            "paradigm": type(self.paradigm).__name__,
            "suffix": self.suffix,
            "mne_labels": self.mne_labels,
            "codecarbon_config": (
                self.emissions.codecarbon_config if _carbonfootprint else None
            ),
            "score_per_session": self._score_per_session,
            "score_per_subject": self._score_per_subject,
            "trialwise": getattr(self, "trialwise", False),
            "param_grid": None,  # overridden per-task below if needed
            "inner_cv": self.inner_cv,
            "inner_groups": self._inner_groups_spec(),
        }

    def _preview_splits(self, splitter, y, metadata):
        """Materialize folds up front with optional splitter metadata."""
        preview = []
        for cv_ind, split in enumerate(splitter.split(y, metadata)):
            split = tuple(split)
            if len(split) == 2:
                train_idx, test_idx = split
                calib_idx = np.asarray(train_idx)[:0]
            elif len(split) == 3:
                train_idx, calib_idx, test_idx = split
            else:
                raise ValueError(
                    "Cross-validation splitters must yield either "
                    "(train, test) or (train, calibration, test); "
                    f"fold {cv_ind} yielded {len(split)} slices."
                )

            self._validate_fold_indices(
                train_idx, calib_idx, test_idx, n_samples=len(metadata), cv_ind=cv_ind
            )

            split_metadata = None
            if hasattr(splitter, "get_metadata"):
                split_metadata = splitter.get_metadata()
                if split_metadata is not None:
                    split_metadata = deepcopy(dict(split_metadata))
            preview.append((cv_ind, train_idx, calib_idx, test_idx, split_metadata))
        return preview

    def _validate_fold_indices(
        self, train_idx, calib_idx, test_idx, *, n_samples, cv_ind
    ):
        """Hook for evaluation-specific validation of materialized fold indices."""
        return None

    def _validate_test_fold_metadata(self, test_metadata):
        """Validate metadata assumptions made by the parallel task builder."""
        if test_metadata.empty:
            raise ValueError("Cross-validation split produced an empty test fold.")

    def _build_task_list(
        self,
        dataset,
        X,
        y,
        metadata,
        splitter,
        work_plan,
        pipelines,
        param_grid,
        sensor_info=None,
    ):
        """Build a flat list of fold tasks for parallel execution."""
        tasks = []
        config = self._build_eval_config(param_grid)
        if X is not None:
            config["nchan"] = _get_nchan(X)
        fold_preview = self._preview_splits(splitter, y, metadata)

        candidate_keys = set(metadata.columns) | {
            "subjects",
            "X_target_unlabeled",
            "X_target_labeled",
            "y_target_labeled",
        }
        if sensor_info is not None:
            candidate_keys.update(SENSOR_METADATA_KEYS.intersection(sensor_info))
        pipeline_routing = {}
        pipeline_predict_routing = {}
        with config_context(enable_metadata_routing=True):
            for name, clf in pipelines.items():
                pipeline_routing[name] = frozenset(
                    get_routing_for_object(clf).consumes("fit", candidate_keys)
                )
                if sensor_info is not None:
                    pred_reqs = _pipeline_predict_sensor_requests(clf)
                    if pred_reqs:
                        pipeline_predict_routing[name] = pred_reqs

        needs_df_validation = (
            type(self)._validate_test_fold_metadata
            is not BaseEvaluation._validate_test_fold_metadata
        )
        session_col = metadata["session"].to_numpy()
        subject_col = metadata["subject"].to_numpy()

        for cv_ind, train_idx, calib_idx, test_idx, split_meta in fold_preview:
            if needs_df_validation:
                self._validate_test_fold_metadata(metadata.iloc[test_idx])
            elif len(test_idx) == 0:
                raise ValueError("Cross-validation split produced an empty test fold.")
            session = session_col[test_idx[0]]

            if self._score_per_subject:
                test_subjects = np.unique(subject_col[test_idx])
                pipeline_subjects = {
                    name: [
                        subject
                        for subject in test_subjects
                        if name in work_plan.get(subject, {})
                    ]
                    for name in pipelines
                }
                task_specs = [
                    (name, work_plan[subjects[0]][name], subjects[0], subjects)
                    for name, subjects in pipeline_subjects.items()
                    if subjects
                ]
            else:
                subject = subject_col[test_idx[0]]
                if subject not in work_plan:
                    continue
                task_specs = [
                    (name, clf, subject, None) for name, clf in work_plan[subject].items()
                ]

            for name, clf, subject, score_subjects in task_specs:
                task_config = dict(config)
                if param_grid is not None and name in param_grid:
                    task_param_grid = {name: deepcopy(param_grid[name])}
                else:
                    task_param_grid = None
                task_config["param_grid"] = task_param_grid
                req_fit = pipeline_routing.get(name)
                req_pred = pipeline_predict_routing.get(name)
                task_config["requested_fit_params"] = req_fit
                if sensor_info is not None:
                    needed_sensor_keys = set(
                        SENSOR_METADATA_KEYS.intersection(req_fit or ())
                    )
                    if req_pred:
                        for keys in req_pred.values():
                            needed_sensor_keys.update(keys)
                    if needed_sensor_keys:
                        task_config["sensor_info"] = {
                            k: sensor_info[k]
                            for k in needed_sensor_keys
                            if k in sensor_info
                        }
                        if req_pred:
                            task_config["requested_predict_params"] = req_pred
                tasks.append(
                    {
                        "config": task_config,
                        "dataset": dataset,
                        "pipeline_name": name,
                        "pipeline": clf,
                        "train_idx": train_idx,
                        "test_idx": test_idx,
                        "subject": subject,
                        "session": session,
                        "cv_ind": cv_ind,
                        "split_metadata": split_meta,
                        "calib_idx": calib_idx,
                        "score_subjects": score_subjects,
                    }
                )
        return tasks

    def _evaluate_parallel_dataset(
        self,
        dataset,
        pipelines,
        param_grid,
        process_pipeline,
        postprocess_pipeline=None,
        work_plan=None,
    ):
        """Evaluate one dataset through the splitter-based parallel path.

        Parameters
        ----------
        dataset : BaseDataset
            Dataset to evaluate.
        pipelines : dict
            Pipeline mapping passed by the caller.
        param_grid : dict | None
            Optional hyperparameter search grids.
        process_pipeline : Pipeline
            Preprocessing pipeline already built for this dataset.
        postprocess_pipeline : Pipeline | None
            Optional fixed postprocessing pipeline.
        work_plan : dict | None
            Optional mapping ``subject -> {pipeline_name: pipeline}``.
            When ``None``, the work plan is computed from cached results.

        Returns
        -------
        list of dict
            Result dictionaries matching :meth:`evaluate`.
        """
        prepared = self._prepare_parallel_dataset(
            dataset,
            pipelines,
            param_grid,
            process_pipeline,
            postprocess_pipeline=postprocess_pipeline,
            work_plan=work_plan,
        )
        if prepared is None:
            return []
        X, y, metadata, tasks, aggregate = prepared

        # X, y, metadata passed as positional args for joblib auto-mmap.
        fold_results = Parallel(n_jobs=self.n_jobs)(
            delayed(_evaluate_fold)(X, y, metadata, **task) for task in tasks
        )
        return self._finalize_results(list(chain.from_iterable(fold_results)), aggregate)

    def _iter_parallel_dataset_batches(
        self,
        dataset,
        pipelines,
        param_grid,
        process_pipeline,
        postprocess_pipeline=None,
        work_plan=None,
    ):
        """Yield the results of one dataset as soon as they are complete.

        Same computation as :meth:`_evaluate_parallel_dataset`, but the fold
        results are consumed while the folds still run, and a batch is yielded
        once every fold of a ``(pipeline, subject)`` pair has finished. That
        pair is the unit the results cache uses to skip work on a rerun
        (:meth:`~moabb.analysis.results.Results.batch_not_yet_computed`), so
        a batch is never written for a subject whose folds are not all done:
        a crash leaves no partial subject behind, and a rerun recomputes
        exactly the missing pairs (:gh:`419`).

        Batches come out in the order in which the pairs first appear in the
        task list. The built-in splitters keep a subject's folds together, so
        the rows of each pipeline reach the HDF5 file in the same order as when
        the whole dataset was saved at once.

        Parameters
        ----------
        dataset, pipelines, param_grid, process_pipeline, postprocess_pipeline, work_plan
            See :meth:`_evaluate_parallel_dataset`.

        Yields
        ------
        list of dict
            Finished (and, if needed, fold-aggregated) result dictionaries.
        """
        prepared = self._prepare_parallel_dataset(
            dataset,
            pipelines,
            param_grid,
            process_pipeline,
            postprocess_pipeline=postprocess_pipeline,
            work_plan=work_plan,
        )
        if prepared is None:
            return
        X, y, metadata, tasks, aggregate = prepared

        # Which (pipeline, subject) pairs each task produces rows for, and how
        # many tasks every pair still waits on.
        key_order, pending, task_keys = [], {}, []
        for task in tasks:
            subjects = task["score_subjects"]
            if subjects is None:
                subjects = [task["subject"]]
            keys = list(dict.fromkeys((task["pipeline_name"], str(s)) for s in subjects))
            for key in keys:
                if key not in pending:
                    pending[key] = 0
                    key_order.append(key)
                pending[key] += 1
            task_keys.append(keys)

        buffers = defaultdict(list)
        unexpected = []
        score_cols = {}
        next_key = 0
        fold_iter = self._iter_fold_results(X, y, metadata, tasks)
        for keys, fold_results in zip(task_keys, fold_iter):
            for res in fold_results:
                score_cols.update(dict.fromkeys(c for c in res if c.startswith("score_")))
                key = (res["pipeline"], str(res["subject"]))
                (buffers[key] if key in pending else unexpected).append(res)
            for key in keys:
                pending[key] -= 1

            batch = []
            while next_key < len(key_order) and pending[key_order[next_key]] == 0:
                batch.extend(buffers.pop(key_order[next_key], []))
                next_key += 1
            if batch:
                yield self._finalize_results(batch, aggregate, list(score_cols))

        # Rows for a subject the task list did not announce (custom splitters):
        # keep them, as before, and save them once all folds are done.
        leftover = [res for key in key_order[next_key:] for res in buffers.pop(key, [])]
        leftover += unexpected
        if leftover:
            yield self._finalize_results(leftover, aggregate, list(score_cols))

    def _iter_fold_results(self, X, y, metadata, tasks):
        """Run the fold tasks, returning their results in task order.

        With joblib >= 1.3 the results are streamed: each one is available as
        soon as its fold (and the folds before it) finished. Older joblib
        versions return the full list at the end.
        """
        # X, y, metadata passed as positional args for joblib auto-mmap.
        jobs = (delayed(_evaluate_fold)(X, y, metadata, **task) for task in tasks)
        try:
            parallel = Parallel(n_jobs=self.n_jobs, return_as="generator")
        except TypeError:  # joblib < 1.3 has no return_as
            parallel = Parallel(n_jobs=self.n_jobs)
        return parallel(jobs)

    def _finalize_results(self, results, aggregate, score_cols=None):
        """Aggregate folds if requested and drop the internal bookkeeping keys."""
        if aggregate:
            results = self._aggregate_fold_results(results, score_cols=score_cols)
        for res in results:
            res.pop("n_samples_total", None)
            res.pop("is_error", None)
        return results

    def _prepare_parallel_dataset(
        self,
        dataset,
        pipelines,
        param_grid,
        process_pipeline,
        postprocess_pipeline=None,
        work_plan=None,
    ):
        """Load one dataset and build its fold tasks.

        Returns
        -------
        tuple | None
            ``(X, y, metadata, tasks, aggregate)``, or ``None`` when there is
            nothing left to compute. ``aggregate`` tells whether fold results
            must be averaged per subject/session/pipeline.
        """
        dataset_splitter = self._create_splitter()
        if dataset_splitter is None:
            raise RuntimeError(
                f"{self.__class__.__name__} does not define a splitter-backed "
                "parallel evaluation path."
            )
        self.cv = dataset_splitter

        if work_plan is None:
            self._set_score_context(param_grid, dataset)
            work_plan = self.results.batch_not_yet_computed(
                pipelines, dataset, dataset.subject_list, process_pipeline
            )

        if not work_plan:
            return None

        subjects_to_load = (
            dataset.subject_list if self._needs_all_subjects else list(work_plan.keys())
        )
        run_pipes = {
            name: pipe
            for subject_pipelines in work_plan.values()
            for name, pipe in subject_pipelines.items()
        }
        X, y, metadata, sensor_info = self._load_data_with_sensor_info(
            dataset,
            run_pipes,
            process_pipeline,
            postprocess_pipeline,
            subjects=subjects_to_load,
        )

        tasks = self._build_task_list(
            dataset,
            X,
            y,
            metadata,
            dataset_splitter,
            work_plan,
            pipelines,
            param_grid,
            sensor_info=sensor_info,
        )
        if not tasks:
            return None

        aggregate = self._aggregate_folds and not hasattr(
            getattr(dataset_splitter, "cv_class", None), "get_metadata"
        )
        return X, y, metadata, tasks, aggregate

    @staticmethod
    def _aggregate_fold_results(fold_results, score_cols=None):
        """Aggregate per-fold results into averaged results.

        Groups by (subject, session, pipeline) and averages scores/durations.

        Parameters
        ----------
        fold_results : list of dict
            Per-fold result dicts.
        score_cols : list of str | None
            Extra ``score_*`` columns seen in other batches of the same
            dataset. A batch made only of error folds lacks them; they are then
            filled from ``score`` like any other error fold.

        Returns
        -------
        list of dict
            Aggregated result dicts.
        """
        if not fold_results:
            return []

        all_score_cols = ["score"]
        seen_score_cols = {"score"}
        for res in fold_results:
            for k in res:
                if k not in seen_score_cols and k.startswith("score_"):
                    seen_score_cols.add(k)
                    all_score_cols.append(k)
        for col in score_cols or ():
            if col not in seen_score_cols and (
                col == "score" or col.startswith("score_")
            ):
                seen_score_cols.add(col)
                all_score_cols.append(col)

        # Allocate each shared fit across its sessions before dropping task IDs.
        shares = Counter()
        groups = defaultdict(list)
        for res in fold_results:
            if task := res.get("codecarbon_task_name"):
                shares[task] += 1
            groups[(res["subject"], res["session"], res["pipeline"])].append(res)

        def _to_float(v):
            if v is None or isinstance(v, (bool, np.bool_)):
                return math.nan
            try:
                f = float(v)
                return math.nan if math.isnan(f) else f
            except (TypeError, ValueError):
                return math.nan

        results = []
        for rows in groups.values():
            template = dict(rows[0])
            template["n_samples"] = template.get("n_samples_total", template["n_samples"])

            for col in all_score_cols:
                vals = []
                for r in rows:
                    # Only error folds fall back to ``score`` (= ``error_score``).
                    # A NaN metric is undefined on that fold, not equal to ``score``.
                    fv = _to_float(r.get("score" if r.get("is_error") else col))
                    if not math.isnan(fv):
                        vals.append(fv)
                template[col] = sum(vals) / len(vals) if vals else np.nan

            t_vals = [fv for r in rows if not math.isnan(fv := _to_float(r.get("time")))]
            template["time"] = sum(t_vals) / len(t_vals) if t_vals else np.nan

            if "n_samples_test" in template:
                nst_vals = [
                    fv
                    for r in rows
                    if not math.isnan(fv := _to_float(r.get("n_samples_test")))
                ]
                template["n_samples_test"] = (
                    int(sum(nst_vals) / len(nst_vals)) if nst_vals else np.nan
                )

            if "n_classes" in template:
                nc_vals = [
                    fv
                    for r in rows
                    if not math.isnan(fv := _to_float(r.get("n_classes")))
                ]
                template["n_classes"] = int(max(nc_vals)) if nc_vals else np.nan

            has_carbon = any("carbon_emission" in r for r in rows)
            if has_carbon:
                c_vals = [
                    fv / shares.get(r.get("codecarbon_task_name"), 1)
                    for r in rows
                    if not math.isnan(fv := _to_float(r.get("carbon_emission")))
                ]
                template["carbon_emission"] = sum(c_vals) if c_vals else np.nan
                template["codecarbon_task_name"] = ""
            else:
                template.pop("codecarbon_task_name", None)

            template.pop("n_samples_total", None)
            template.pop("is_error", None)
            results.append(template)
        return results

    def process(
        self,
        pipelines: dict[str, BaseEstimator],
        param_grid: Optional[dict[str, dict]] = None,
        postprocess_pipeline: Optional[BaseEstimator] = None,
    ):
        """Runs all pipelines on all datasets.

        This function will apply all provided pipelines and return a dataframe
        containing the results of the evaluation.

        Parameters
        ----------
        pipelines : dict
            A dict of pipeline instances containing the sklearn pipelines to evaluate.
        param_grid : dict of str
            The key of the dictionary must be the same as the associated pipeline.
        postprocess_pipeline: :class:`sklearn.pipeline.Pipeline` | None
            Optional pipeline to apply to the data after the preprocessing.
            This pipeline will either receive :class:`mne.io.BaseRaw`, :class:`mne.Epochs`
            or :class:`numpy.ndarray` as input, depending on the values of ``return_epochs``
            and ``return_raws``.
            This pipeline must return a :class:`numpy.ndarray`.
            This pipeline must be "fixed" because it will not be trained,
            i.e. no call to ``fit`` will be made.
            For example, ``Covariances(estimator="oas")`` computes one matrix
            per EEG trial. Passing it here lets pipelines and grid candidates
            share those matrices. Keep transforms that learn from other trials,
            such as CSP, xDAWN and tangent-space fitting, inside the classifier
            pipeline so they are fitted on each training fold.

        Returns
        -------
        results: :class:`pandas.DataFrame`
            A dataframe containing the results.

        Notes
        -----
        Results are written to the results file as soon as every fold of a
        ``(pipeline, subject)`` pair has finished, so a run that crashes keeps
        the subjects already evaluated; rerunning with ``overwrite=False``
        computes only the missing ones. With ``n_jobs=1`` every finished
        subject is kept. With ``n_jobs > 1`` this is best effort: joblib can
        raise the worker error before the main process has consumed results
        that other workers already finished, and those are then lost.
        A fold that got ``error_score`` counts as finished, so computing it
        again needs ``overwrite=True`` or another ``suffix``.

        The returned rows belong to the requested datasets and subjects.
        Changing the training cohort or search grid recomputes scores.
        """

        # check pipelines
        if not isinstance(pipelines, dict):
            raise (ValueError("pipelines must be a dict"))

        for _, pipeline in pipelines.items():
            if not (isinstance(pipeline, BaseEstimator)):
                raise (ValueError("pipelines must only contains Pipelines instance"))

        _validate_postprocess_pipeline(postprocess_pipeline)

        self._set_score_context(param_grid)
        # Try flattened parallel approach first
        if self._create_splitter() is not None:
            return self._process_parallel(pipelines, param_grid, postprocess_pipeline)

        # Fallback to old approach (dataset-level parallelism)
        warn(
            "Legacy dataset-level evaluation loop is deprecated and will be removed "
            "in a future release. Implement _create_splitter() to use the "
            "flattened parallel evaluation path.",
            FutureWarning,
            stacklevel=2,
        )
        return self._process_legacy(pipelines, param_grid, postprocess_pipeline)

    def _process_legacy(self, pipelines, param_grid, postprocess_pipeline):
        """Original process() implementation with dataset-level parallelism."""
        # Prepare dataset processing parameters
        processing_params = [
            (
                dataset,
                self.paradigm.make_process_pipelines(
                    dataset,
                    return_epochs=self.return_epochs,
                    return_raws=self.return_raws,
                    postprocess_pipeline=postprocess_pipeline,
                )[0],
            )
            for dataset in self.datasets
        ]

        # Parallel processing...
        parallel_results = Parallel(n_jobs=self.n_jobs)(
            delayed(
                lambda d, p: list(
                    self.evaluate(
                        d,
                        pipelines,
                        param_grid=param_grid,
                        process_pipeline=p,
                        postprocess_pipeline=postprocess_pipeline,
                    )
                )
            )(dataset, process_pipeline)
            for dataset, process_pipeline in processing_params
        )

        res_per_db = []
        # Process results in order
        for (dataset, process_pipeline), results in zip(
            processing_params, parallel_results
        ):
            self._set_score_context(param_grid, dataset)
            for res in results:
                self.push_result(res, pipelines, process_pipeline)

            df = self.results.to_dataframe(
                pipelines=pipelines, process_pipeline=process_pipeline
            )
            res_per_db.append(_dataset_result_rows(df, dataset))

        return pd.concat(res_per_db, ignore_index=True)

    def _process_parallel(self, pipelines, param_grid, postprocess_pipeline):
        """Flattened parallel process: all folds per dataset in parallel."""
        res_per_db = []

        for dataset in self.datasets:
            if not self.is_valid(dataset):
                continue

            self._set_score_context(param_grid, dataset)
            process_pipeline = self.paradigm.make_process_pipelines(
                dataset,
                return_epochs=self.return_epochs,
                return_raws=self.return_raws,
                postprocess_pipeline=postprocess_pipeline,
            )[0]

            # Extensions receive the caller's mutable pipeline mapping.
            result_pipelines = pipelines
            if _uses_builtin_result_hooks(self):
                result_pipelines = _EvaluationPipelines(
                    pipelines, process_pipeline, dataset.code
                )
            work_plan, cached_df = self.results.batch_not_yet_computed_or_cached_df(
                result_pipelines, dataset, dataset.subject_list, process_pipeline
            )
            if not work_plan:
                if cached_df is not None:
                    cached_df = _dataset_result_rows(cached_df, dataset)
                    if not cached_df.empty or len(dataset.subject_list) == 0:
                        res_per_db.append(cached_df)
                        continue
                # Inconsistent cache state: "all computed" but nothing readable.
                # Recompute instead of returning an empty dataset result.
                log.warning(
                    "Empty cache detected for dataset %s in %s; recomputing.",
                    dataset.code,
                    self.__class__.__name__,
                )
                work_plan = {subj: dict(pipelines) for subj in dataset.subject_list}

            # Save each (pipeline, subject) as soon as all its folds are done,
            # so a crash later in the dataset does not lose finished work.
            for batch in self._iter_parallel_dataset_batches(
                dataset=dataset,
                pipelines=pipelines,
                param_grid=param_grid,
                process_pipeline=process_pipeline,
                postprocess_pipeline=postprocess_pipeline,
                work_plan=work_plan,
            ):
                for res in batch:
                    self._log_result(res)
                self._push_results_batch(batch, result_pipelines, process_pipeline)

            df = self.results.to_dataframe(
                pipelines=result_pipelines, process_pipeline=process_pipeline
            )
            res_per_db.append(_dataset_result_rows(df, dataset))

        return pd.concat(res_per_db, ignore_index=True)

    def push_result(self, res, pipelines, process_pipeline):
        message = "{} | ".format(res["pipeline"])
        message += "{} | {} | {}".format(
            res["dataset"].code, res["subject"], res["session"]
        )
        message += ": Score %.3f" % res["score"]
        log.info(message)
        self.results.add(
            {res["pipeline"]: res}, pipelines=pipelines, process_pipeline=process_pipeline
        )

    def _log_result(self, res):
        message = "{} | ".format(res["pipeline"])
        message += "{} | {} | {}".format(
            res["dataset"].code, res["subject"], res["session"]
        )
        message += ": Score %.3f" % res["score"]
        log.info(message)

    def _push_results_batch(self, results, pipelines, process_pipeline):
        grouped = defaultdict(list)
        for res in results:
            grouped[res["pipeline"]].append(res)
        self.results.add(grouped, pipelines=pipelines, process_pipeline=process_pipeline)

    def get_results(self):
        return self.results.to_dataframe()

    @abstractmethod
    def evaluate(
        self,
        dataset: "BaseDataset",
        pipelines: dict[str, BaseEstimator],
        param_grid: Optional[dict],
        process_pipeline: BaseEstimator,
        postprocess_pipeline: Optional[BaseEstimator] = None,
    ):
        """Evaluate results on a single dataset.

        This method return a generator. each results item is a dict with
        the following conversion::

            res = {'time': Duration of the training ,
                   'dataset': dataset id,
                   'subject': subject id,
                   'session': session id,
                   'score': score,
                   'n_samples': number of training examples,
                   'n_channels': number of channel,
                   'pipeline': pipeline name}
        """
        pass

    @abstractmethod
    def is_valid(self, dataset: "BaseDataset") -> bool:
        """Verify the dataset is compatible with evaluation.

        This method is called to verify dataset given in the constructor
        are compatible with the evaluation context.

        This method should return false if the dataset does not match the
        evaluation. This is for example the case if the dataset does not
        contain enough session for a cross-session eval.

        Parameters
        ----------
        dataset : :class:`~moabb.datasets.base.BaseDataset`
            The dataset to verify.
        """

    def _get_incompatibility_reason(self, dataset):
        """Get a human-readable reason why dataset is incompatible.

        This method should be overridden by subclasses to provide
        specific incompatibility reasons.

        Parameters
        ----------
        dataset : :class:`~moabb.datasets.base.BaseDataset`
            The dataset to check.

        Returns
        -------
        str
            A human-readable reason for incompatibility.

        """
        return "requirements not met"

    def _grid_search(self, param_grid, name, grid_clf, inner_cv):
        result, is_search = _grid_search_static(
            param_grid=param_grid,
            name=name,
            grid_clf=grid_clf,
            inner_cv=inner_cv,
            scoring=self.paradigm.scoring,
            n_jobs=self.n_jobs,
            optuna=self.optuna,
            time_out=self.time_out,
        )
        self.search = is_search
        return result


_BATCH_WRITE = BaseEvaluation._push_results_batch


def _uses_builtin_result_hooks(evaluation):
    write = evaluation._push_results_batch
    if (
        type(evaluation.results) is not Results
        or getattr(write, "__func__", None) is not _BATCH_WRITE
    ):
        return False
    return all(
        getattr(getattr(evaluation.results, hook.__name__), "__func__", None) is hook
        for hook in _RESULT_HOOKS
    )
