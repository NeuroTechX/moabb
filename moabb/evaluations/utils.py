from __future__ import annotations

import functools
import importlib.util
import json
import logging
import sys
import warnings
from pathlib import Path
from pickle import HIGHEST_PROTOCOL, PicklingError, dump
from typing import Sequence

import numpy as np
import pandas as pd
from mne.utils.config import _open_lock
from numpy import argmax
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import check_scoring
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import (
    MetadataRouter,
    MethodMapping,
    get_routing_for_object,
)
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_consistent_length


log = logging.getLogger(__name__)


optuna_available = importlib.util.find_spec("optuna") is not None
_carbonfootprint = importlib.util.find_spec("codecarbon") is not None


def __getattr__(name):
    if name == "CategoricalDistribution":
        from optuna.distributions import CategoricalDistribution

        globals()["CategoricalDistribution"] = CategoricalDistribution
        return CategoricalDistribution
    if name == "OptunaSearchCVClassifier":
        return _get_optuna_search_cv_classifier()
    if name in ("EmissionsTracker", "OfflineEmissionsTracker"):
        from codecarbon import EmissionsTracker, OfflineEmissionsTracker

        globals()["EmissionsTracker"] = EmissionsTracker
        globals()["OfflineEmissionsTracker"] = OfflineEmissionsTracker
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sklearn_is_fitted_true():
    """``__sklearn_is_fitted__`` that :func:`_ensure_fitted` sets on an estimator.

    pickle stores it by reference to this module. A method bound to a local
    function was stored as ``getattr(estimator, "_sklearn_is_fitted_true")``,
    which does not exist on the class, so the saved model failed to load.
    """
    return True


def _ensure_fitted(estimator):
    """Ensure an estimator is properly marked as fitted for sklearn 1.8+.

    In sklearn 1.8+, Pipeline.predict() calls check_is_fitted(self) which
    may fail for some estimators (especially deep learning wrappers) that
    don't properly set fitted attributes. This function adds the necessary
    attributes to ensure the estimator passes sklearn's fitted check.

    Parameters
    ----------
    estimator : sklearn-compatible estimator
        The fitted estimator to mark as fitted. This should be called
        after fit() has been called on the estimator.

    Returns
    -------
    estimator : sklearn-compatible estimator
        The same estimator with fitted attributes set.

    Notes
    -----
    This function modifies the estimator in-place and returns it for
    convenience. sklearn's check_is_fitted looks for:
    1. __sklearn_is_fitted__() method returning True
    2. Or any attribute ending with '_' (like classes_, coef_, etc.)

    We add a __sklearn_is_fitted__ method that returns True.
    """

    # Add __sklearn_is_fitted__ if not present or if it returns False. It is a
    # module-level function stored on the instance (not a method bound to a
    # local function), so that saved models can be unpickled.
    if not hasattr(estimator, "__sklearn_is_fitted__"):
        estimator.__sklearn_is_fitted__ = _sklearn_is_fitted_true
    else:
        # Check if existing method returns False (unfitted)
        try:
            if not estimator.__sklearn_is_fitted__():
                estimator.__sklearn_is_fitted__ = _sklearn_is_fitted_true
        except Exception:
            pass

    # For Pipeline objects, also ensure all steps are marked
    if isinstance(estimator, Pipeline):
        for _name, step in estimator.steps:
            if step is not None:
                _ensure_fitted(step)

    return estimator


def _check_if_is_pytorch_model(model):
    """Check if the model is a skorch model.

    Parameters
    ----------
    model: object
        Model to check
    Returns
    -------
    is_pytorch_model: bool
        True if the model is a Skorch model
    """
    try:
        from skorch import NeuralNetClassifier

        is_pytorch_model = isinstance(model, NeuralNetClassifier)
        return is_pytorch_model
    except ImportError:
        return False


def _check_if_is_pytorch_steps(model):
    skorch_valid = False
    try:
        skorch_valid = any(
            _check_if_is_pytorch_model(j) for j in model.named_steps.values()
        )
        return skorch_valid
    except Exception:
        return skorch_valid


def _dump_model(model, file):
    """Pickle ``model`` into the open binary ``file``.

    pickle stores a function or class by reference to its module. In a joblib
    worker (``n_jobs > 1``) the module of an object defined in a ``.py``
    pipeline config cannot be imported, and neither can ``__main__`` objects
    such as lambdas, so pickle fails there; cloudpickle stores those objects
    by value instead. The file is read back with :func:`pickle.load` either way.
    """
    try:
        dump(model, file, protocol=HIGHEST_PROTOCOL)
    except (PicklingError, AttributeError):
        try:
            import cloudpickle  # a joblib dependency since joblib 1.6
        except ImportError:
            from joblib.externals import cloudpickle  # vendored before 1.6

        file.seek(0)
        file.truncate()
        cloudpickle.dump(model, file, protocol=HIGHEST_PROTOCOL)


def _save_model_cv(model: object, save_path: str | Path, cv_index: str | int):
    """Save a model fitted to a given fold from cross-validation.

    Parameters
    ----------
    model: object
        Model (pipeline) fitted
    save_path: str
        Path to save the model, will create if it does not exist
        based on the parameter hdf5_path from the evaluation object.
    cv_index: str
        Index of the cross-validation fold used to fit the model
        or 'best' if the model is the best fitted

    Returns
    -------
    """
    if save_path is None:
        raise IOError("No path to save the model")
    else:
        Path(save_path).mkdir(parents=True, exist_ok=True)

    best = getattr(model, "best_estimator_", None)
    if best is not None and _check_if_is_pytorch_steps(best):
        # Search over a torch pipeline: save the refitted best pipeline like an
        # unwrapped one (not a pickle of the search holding the live net) and
        # keep the chosen hyper-parameters that the search pickle used to hold.
        with open(Path(save_path) / f"best_params_{cv_index}.json", "w") as file:
            json.dump(model.best_params_, file, default=str)
        model = best

    if _check_if_is_pytorch_steps(model):
        for step_name in model.named_steps:
            step = model.named_steps[step_name]
            file_step = f"{step_name}_fitted_{cv_index}"

            if _check_if_is_pytorch_model(step):
                step.save_params(
                    f_params=Path(save_path) / f"{file_step}_model.pkl",
                    f_optimizer=Path(save_path) / f"{file_step}_optim.pkl",
                    f_history=Path(save_path) / f"{file_step}_history.json",
                    f_criterion=Path(save_path) / f"{file_step}_criterion.pkl",
                )
            else:
                with _open_lock((Path(save_path) / f"{file_step}.pkl"), "wb") as file:
                    _dump_model(step, file)
    else:
        with _open_lock((Path(save_path) / f"fitted_model_{cv_index}.pkl"), "wb") as file:
            _dump_model(model, file)


def _save_model_list(model_list: list | Pipeline, score_list: Sequence, save_path: str):
    """Save a list of models fitted to a folder.

    Parameters
    ----------
    model_list: list | Pipeline
        List of models or model (pipelines) fitted
    score_list: Sequence
        List of scores for each model in model_list
    save_path: str
        Path to save the models, will create if it does not exist
        based on the parameter hdf5_path from the evaluation object.
    Returns
    -------
    """
    if model_list is None:
        return

    Path(save_path).mkdir(parents=True, exist_ok=True)

    if not isinstance(model_list, list):
        model_list = [model_list]

    for cv_index, model in enumerate(model_list):
        _save_model_cv(model, save_path, str(cv_index))

    best_model = model_list[argmax(score_list)]

    _save_model_cv(best_model, save_path, "best")


def _create_save_path(
    hdf5_path,
    code: str,
    subject: int | str,
    session: str,
    name: str,
    grid=False,
    eval_type="WithinSession",
    paradigm=None,
    suffix="",
):
    """Create a save path based on evaluation parameters.

    Parameters
    ----------
    hdf5_path : str
       The base path where the models will be saved.
    code : str
       The code for the evaluation.
    subject : int
       The subject ID for the evaluation.
    session : str
       The session ID for the evaluation.
    name : str
       The name for the evaluation.
    grid : bool, optional
       Whether the evaluation is a grid search or not. Defaults to False.
    eval_type : str, optional
       The type of evaluation, either 'WithinSession', 'CrossSession' or 'CrossSubject'.
       Defaults to WithinSession.
    paradigm : str, optional
       The paradigm name. When provided, it namespaces saved models by paradigm.
    suffix : str, optional
       An optional run suffix used as an additional namespace for saved models.
    Returns
    -------
    path_save: str
       The created save path.
    """
    if hdf5_path is not None:
        if eval_type != "WithinSession":
            session = ""

        model_type = f"GridSearch_{eval_type}" if grid else f"Models_{eval_type}"
        path_save = Path(hdf5_path) / model_type
        if paradigm is not None:
            path_save /= str(paradigm)
            if suffix:
                path_save /= str(suffix)
        path_save /= Path(code) / str(subject) / str(session) / str(name)

        return str(path_save)
    else:
        log.warning("No hdf5_path provided, models will not be saved.")


def _convert_sklearn_params_to_optuna(param_grid: dict) -> dict:
    """
    Function to convert the parameter in Optuna format. This function will
    create a categorical distribution of values from the list of values
    provided in the parameter grid.

    Parameters
    ----------
    param_grid:
        Dictionary with the parameters to be converted.

    Returns
    -------
    optuna_params: dict
        Dictionary with the parameters converted to Optuna format.
    """
    if not optuna_available:
        raise ImportError(
            "Optuna is not available. Please install it optuna and optuna-integration."
        )
    else:
        from optuna.distributions import CategoricalDistribution

        optuna_params = {}
        for key, value in param_grid.items():
            try:
                if isinstance(value, list):
                    optuna_params[key] = CategoricalDistribution(value)
                else:
                    optuna_params[key] = value
            except Exception as e:
                raise ValueError(f"Conversion failed for parameter {key}: {e}") from e
        return optuna_params


# Classifier-only OptunaSearchCV wrapper logic.
#
# MOABB currently benchmarks classification tasks only. We therefore provide a
# single wrapper class adding ClassifierMixin and setting `_estimator_type` to
# "classifier" so that scikit-learn>=1.7 correctly infers response methods.
# This avoids the earlier need for dynamic factory logic and pickling issues
# with locally scoped classes.

_classifier_wrapper_available = optuna_available and (
    importlib.util.find_spec("optuna_integration") is not None
    or importlib.util.find_spec("optuna.integration") is not None
)


def _get_optuna_search_cv_classifier():
    """Lazily construct and cache OptunaSearchCVClassifier on first use."""
    if "OptunaSearchCVClassifier" in globals():
        return globals()["OptunaSearchCVClassifier"]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "OptunaSearchCV is experimental")
            # OptunaSearchCV emits an ExperimentalWarning (subclass of FutureWarning)
            # on import; suppress it since MOABB intentionally uses this API.
            # Prefer the standalone optuna-integration package: the legacy
            # optuna.integration namespace is deprecated since optuna 4.9.
            try:
                from optuna_integration import OptunaSearchCV as _BaseOptunaSearchCV
            except ImportError:
                from optuna.integration import OptunaSearchCV as _BaseOptunaSearchCV

        # Monkey-patch _BaseOptunaSearchCV.__init__ to suppress the
        # ExperimentalWarning on every instantiation (including sklearn clone).
        _orig_init = _BaseOptunaSearchCV.__init__

        @functools.wraps(_orig_init)
        def _quiet_init(self, *args, **kwargs):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "OptunaSearchCV is experimental")
                _orig_init(self, *args, **kwargs)

        _BaseOptunaSearchCV.__init__ = _quiet_init

        class OptunaSearchCVClassifier(_BaseOptunaSearchCV, ClassifierMixin):
            _estimator_type = "classifier"

            # optuna-integration defines decision_function unconditionally, so
            # ROC-AUC scorers call it on predict_proba-only estimators (skorch nets,
            # GaussianNB) and crash. Guard it like scikit-learn's BaseSearchCV.
            @available_if(
                lambda self: hasattr(
                    getattr(self, "best_estimator_", self.estimator), "decision_function"
                )
            )
            def decision_function(self, X, **kwargs):
                return super().decision_function(X, **kwargs)

            def __sklearn_tags__(self):  # scikit-learn >=1.7 tag override
                tags = super().__sklearn_tags__()

                if isinstance(tags, dict):
                    tags["estimator_type"] = "classifier"
                    return tags

                try:
                    tags["estimator_type"] = "classifier"
                except Exception:
                    try:
                        tags.estimator_type = "classifier"
                    except Exception:
                        return {"estimator_type": "classifier"}

                return tags

        OptunaSearchCVClassifier.__qualname__ = "OptunaSearchCVClassifier"
        globals()["OptunaSearchCVClassifier"] = OptunaSearchCVClassifier
        return OptunaSearchCVClassifier
    except ImportError:  # pragma: no cover - optuna not installed path
        globals()["OptunaSearchCVClassifier"] = None
        return None


def check_search_available():
    """Return available search methods and Optuna availability flag.

    Always returns a classifier-only OptunaSearchCV when optuna is installed.
    """
    if _classifier_wrapper_available:

        def OptunaSearchCV(estimator, param_distributions, **kwargs):
            cls = _get_optuna_search_cv_classifier()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "OptunaSearchCV is experimental", FutureWarning
                )
                return cls(estimator, param_distributions, **kwargs)

        search_methods = {"grid": GridSearchCV, "optuna": OptunaSearchCV}
        return search_methods, True
    else:
        return {"grid": GridSearchCV}, False


class _DictScorer:
    """Wrapper that converts a single scorer to return dict format."""

    def __init__(self, scorer):
        self.scorer = scorer

    def __call__(self, estimator, X, y_true=None, **kwargs):
        return {"score": self.scorer(estimator, X, y_true, **kwargs)}


def _create_scorer(estimator, scoring):
    """Create a scorer that always returns a dict.

    Wraps single scorers to return {"score": value} while leaving
    multi-metric scoring to sklearn's check_scoring.

    Parameters
    ----------
    estimator : sklearn-compatible estimator
        The fitted estimator to use for scoring validation.
    scoring : str, callable, dict, list, or None
        The scoring specification. Can be:
        - None: uses default scorer
        - str: a single scorer name (e.g., "accuracy")
        - callable: a single scorer function
        - dict: {name: scorer} for multiple metrics
        - list, tuple or set: scorer names or callables

    Returns
    -------
    scorer : callable
        Scorer that always returns dict of scores.

    """
    if isinstance(scoring, (dict, list, tuple, set)):
        # check_scoring returns a multi-metric scorer for these inputs
        return check_scoring(estimator, scoring=scoring)
    else:
        # Wrap single scorer to return dict with key "score"
        single_scorer = check_scoring(estimator, scoring=scoring)
        return _DictScorer(single_scorer)


def _average_scores(fold_scores):
    """Average scores across CV folds.

    Parameters
    ----------
    fold_scores : list of dict
        List of score dictionaries from each CV fold.
        All dicts must have the same keys. Must not be empty.

    Returns
    -------
    mean_scores : dict
        Dictionary with same keys as input, values are means across folds.

    Raises
    ------
    ValueError
        If fold_scores is empty.
    """
    if not fold_scores:
        raise ValueError("fold_scores cannot be empty")
    keys = fold_scores[0].keys()
    return {key: np.mean([fold[key] for fold in fold_scores]) for key in keys}


def _update_result_with_scores(res, scores):
    """Update result dict with scores.

    For single-metric scoring (dict with only "score" key), only adds "score".
    For multi-metric scoring, adds "score" (first metric) and
    "score_{name}" for each metric.

    Parameters
    ----------
    res : dict
        Result dictionary to update in-place.
    scores : dict
        Dictionary of score values.

    Returns
    -------
    res : dict
        The updated result dictionary.
    """
    if list(scores.keys()) == ["score"]:
        # Single scorer
        res["score"] = scores["score"]
    else:
        # Multi-metric: primary score is first metric value
        res["score"] = next(iter(scores.values()))
        # Add individual score columns
        res.update({f"score_{key}": value for key, value in scores.items()})
    return res


def _score_and_update(res, scorer, model, X, y_true):
    """Score model and update result dict.

    Combines scoring and result update into a single call.
    This is a building block for future _evaluate_fold refactoring.

    Parameters
    ----------
    res : dict
        Result dictionary to update in-place.
    scorer : callable
        Scorer function that returns a dict of scores.
    model : estimator
        Fitted model to score.
    X : :class:`numpy.ndarray`
        Test features.
    y_true : :class:`numpy.ndarray`
        Test labels.

    Returns
    -------
    res : dict
        The updated result dictionary.
    """
    score = scorer(model, X, y_true)
    return _update_result_with_scores(res, score)


def _pipeline_requires_epochs(pipeline):
    """Check if any step in the pipeline requires MNE Epochs objects."""
    if "moabb.pipelines.classification" not in sys.modules:
        return False
    from moabb.pipelines.classification import (
        SSVEP_CCA,
        SSVEP_SSCOR,
        SSVEP_TDCA,
        SSVEP_TRCA,
        SSVEP_TRCA_R,
        SSVEP_eCCA,
        SSVEP_itCCA,
        SSVEP_MsetCCA,
    )

    epochs_classifiers = (
        SSVEP_CCA,
        SSVEP_TRCA,
        SSVEP_MsetCCA,
        SSVEP_itCCA,
        SSVEP_eCCA,
        SSVEP_TRCA_R,
        SSVEP_SSCOR,
        SSVEP_TDCA,
    )

    # Handle non-pipeline classifiers (like DummyClassifier)
    if not hasattr(pipeline, "steps"):
        return isinstance(pipeline, epochs_classifiers)

    for _name, step in pipeline.steps:
        if isinstance(step, epochs_classifiers):
            return True
    return False


def _get_nchan(X):
    """Extract number of channels from data (Epochs or ndarray)."""
    from mne.epochs import BaseEpochs

    if isinstance(X, BaseEpochs):
        return X.info["nchan"]
    if X.dtype == object:  # nested trials of different shapes: the largest
        return max(trial.shape[0] for trial in X)
    return X.shape[1]


SENSOR_METADATA_KEYS = frozenset({"ch_names", "ch_pos", "info"})
_PREDICT_SENSOR_METHODS = ("predict", "predict_proba", "decision_function", "score")
_ALL_SENSOR_METHODS = ("fit", *_PREDICT_SENSOR_METHODS)


def _extract_ch_pos(info, ch_names):
    """Extract 3D channel positions in head coordinates, or ``None`` if absent."""
    montage = info.get_montage()
    if montage is not None:
        raw_pos = montage.get_positions().get("ch_pos", {})
        ch_pos = {}
        for ch in ch_names:
            pos = raw_pos.get(ch)
            if pos is not None:
                arr = np.asarray(pos, dtype=float)
                if arr.shape == (3,) and np.all(np.isfinite(arr)) and np.any(arr != 0.0):
                    ch_pos[ch] = arr.copy()
        return ch_pos or None

    ch_pos = {}
    for ch in info["chs"]:
        name = ch["ch_name"]
        loc = np.asarray(ch["loc"][:3], dtype=float)
        if loc.shape == (3,) and np.all(np.isfinite(loc)) and np.any(loc != 0.0):
            ch_pos[name] = loc.copy()
    if not ch_pos:
        return None
    return {ch: ch_pos[ch] for ch in ch_names if ch in ch_pos}


def extract_sensor_info(obj) -> dict:
    """Extract sensor metadata (``ch_names``, ``ch_pos``, ``info``) from an MNE object.

    Parameters
    ----------
    obj : :class:`mne.Epochs` | :class:`mne.io.BaseRaw` | :class:`mne.Info`
        MNE object carrying channel measurement info.

    Returns
    -------
    sensor_info : dict
        Dictionary with keys:

        - ``"ch_names"`` : ``tuple[str, ...]``
            Ordered channel names matching the channel axis of the data array.
        - ``"ch_pos"`` : ``dict[str, np.ndarray] | None``
            Mapping from channel name (in ``ch_names`` order) to 3D Cartesian
            coordinates ``(x, y, z)`` in meters (head frame) when montage or
            sensor locations are available, or ``None`` otherwise.
        - ``"info"`` : :class:`mne.Info`
            Copy of the MNE :class:`~mne.Info` object.
    """
    from mne import Info

    if isinstance(obj, Info):
        info = obj.copy()
    elif hasattr(obj, "info") and isinstance(obj.info, Info):
        info = obj.info.copy()
    else:
        raise TypeError(
            "extract_sensor_info expects an mne.Info, mne.Epochs, or "
            f"mne.io.BaseRaw object, got {type(obj).__name__}."
        )

    ch_names = tuple(info["ch_names"])
    ch_pos = _extract_ch_pos(info, ch_names)
    return {"ch_names": ch_names, "ch_pos": ch_pos, "info": info}


def _copy_sensor_value(key, value):
    """Return a defensive per-call copy of a sensor metadata value."""
    if value is None or key == "ch_names":
        return value
    if key == "ch_pos":
        return {ch: pos.copy() for ch, pos in value.items()}
    if key == "info":
        return value.copy()
    return value


def _pipeline_predict_sensor_requests(pipeline):
    """Return ``{method: frozenset(keys)}`` for inference/scoring sensor requests."""
    with config_context(enable_metadata_routing=True):
        router = get_routing_for_object(pipeline)
        requests = {}
        for method in _PREDICT_SENSOR_METHODS:
            keys = router.consumes(method, SENSOR_METADATA_KEYS)
            if keys:
                requests[method] = frozenset(keys)
        return requests


def _pipeline_requests_sensor_info(pipeline) -> bool:
    """Return True if any step in ``pipeline`` requests sensor metadata."""
    with config_context(enable_metadata_routing=True):
        router = get_routing_for_object(pipeline)
        return any(
            router.consumes(method, SENSOR_METADATA_KEYS)
            for method in _ALL_SENSOR_METHODS
        )


class _RoutedPredictEstimator:
    """Read-only scoring proxy that forwards requested sensor metadata.

    scikit-learn scorers do not forward metadata kwargs to ``predict``,
    ``predict_proba``, ``decision_function``, or ``score`` on the estimator.
    This proxy binds only the sensor metadata explicitly requested by the
    estimator so built-in, multi-metric, custom, and trialwise scorers work
    transparently while leaving the fitted estimator untouched.
    """

    def __init__(self, estimator, method_keys, sensor_info):
        self._estimator = estimator
        self._method_keys = method_keys
        self._sensor_info = sensor_info

    def __getattr__(self, name):
        return getattr(self._estimator, name)

    def _call_routed(self, method, *args):
        keys = self._method_keys.get(method)
        if keys:
            params = {
                k: _copy_sensor_value(k, self._sensor_info[k])
                for k in keys
                if k in self._sensor_info
            }
            if params:
                with config_context(enable_metadata_routing=True):
                    return getattr(self._estimator, method)(*args, **params)
        return getattr(self._estimator, method)(*args)

    @available_if(lambda self: hasattr(self._estimator, "predict"))
    def predict(self, X):
        return self._call_routed("predict", X)

    @available_if(lambda self: hasattr(self._estimator, "predict_proba"))
    def predict_proba(self, X):
        return self._call_routed("predict_proba", X)

    @available_if(lambda self: hasattr(self._estimator, "decision_function"))
    def decision_function(self, X):
        return self._call_routed("decision_function", X)

    @available_if(lambda self: hasattr(self._estimator, "score"))
    def score(self, X, y=None):
        return self._call_routed("score", X, y)


def _prefix_param_grid(grid, prefix="estimator__"):
    """Prefix hyperparameter grid keys for a wrapped search estimator."""
    if isinstance(grid, list):
        return [{f"{prefix}{k}": v for k, v in g.items()} for g in grid]
    return {f"{prefix}{k}": v for k, v in grid.items()}


def _unprefix_param_grid(grid, prefix="estimator__"):
    """Remove ``prefix`` from hyperparameter grid keys."""
    if isinstance(grid, list):
        return [{k.removeprefix(prefix): v for k, v in g.items()} for g in grid]
    if isinstance(grid, dict):
        return {k.removeprefix(prefix): v for k, v in grid.items()}
    return grid


def _unwrap_sensor_search(search_clf, base_estimator, prefix="estimator__"):
    """Remove :class:`_SensorMetadataWrapper` from a fitted search estimator."""
    best = getattr(search_clf, "best_estimator_", None)
    if isinstance(best, _SensorMetadataWrapper) and hasattr(best, "estimator_"):
        search_clf.best_estimator_ = best.estimator_
    # OptunaSearchCV exposes ``best_params_`` as a read-only @property; only
    # overwrite writable instance attributes.
    if "best_params_" in vars(search_clf) and isinstance(search_clf.best_params_, dict):
        search_clf.best_params_ = {
            k.removeprefix(prefix): v for k, v in search_clf.best_params_.items()
        }
    if "param_grid" in vars(search_clf):
        search_clf.param_grid = _unprefix_param_grid(search_clf.param_grid, prefix)
    cv_results = vars(search_clf).get("cv_results_")
    if isinstance(cv_results, dict):
        param_prefix = f"param_{prefix}"
        unprefixed_cv = {}
        for k, v in cv_results.items():
            if k == "params" and isinstance(v, list):
                unprefixed_cv[k] = [
                    {pk.removeprefix(prefix): pv for pk, pv in p.items()}
                    if isinstance(p, dict)
                    else p
                    for p in v
                ]
            elif k.startswith(param_prefix):
                unprefixed_cv[f"param_{k.removeprefix(param_prefix)}"] = v
            else:
                unprefixed_cv[k] = v
        search_clf.cv_results_ = unprefixed_cv
    if isinstance(getattr(search_clf, "estimator", None), _SensorMetadataWrapper):
        search_clf.estimator = base_estimator
    return search_clf


def _build_sensor_fit_params(estimator, sensor_info):
    """Return defensive copies of sensor metadata requested by ``estimator.fit``."""
    if sensor_info is None:
        return {}
    keys = SENSOR_METADATA_KEYS.intersection(sensor_info)
    if not keys:
        return {}
    with config_context(enable_metadata_routing=True):
        requested = get_routing_for_object(estimator).consumes("fit", keys)
    return {k: _copy_sensor_value(k, sensor_info[k]) for k in requested}


def _wrap_scoring_estimator(estimator, sensor_info, requested_predict=None):
    """Wrap a fitted estimator for scoring only when inference requests sensor info."""
    if sensor_info is None:
        return estimator
    target_clf = getattr(estimator, "best_estimator_", estimator)
    if requested_predict is None:
        requested_predict = _pipeline_predict_sensor_requests(target_clf)
    if requested_predict:
        return _RoutedPredictEstimator(target_clf, requested_predict, sensor_info)
    return estimator


class _SensorMetadataWrapper(BaseEstimator):
    """Cloneable sklearn wrapper binding sensor metadata inside hyperparameter search.

    Passing ``ch_names`` (``tuple``), ``ch_pos`` (``dict``), or ``info``
    (:class:`mne.Info`) through ``GridSearchCV.fit(**fit_params)`` fails in
    two ways: inner CV scorers do not forward metadata to ``predict`` /
    ``transform``, and sklearn's ``_check_method_params`` slices or indexes
    any array-like/mapping whose ``len()`` matches ``len(X_train)``. Binding
    ``sensor_info`` inside this wrapper avoids both while preserving cloning,
    ``__sklearn_tags__``, and non-sensor fit metadata routing.
    """

    def __init__(self, estimator, sensor_info):
        self.estimator = estimator
        self.sensor_info = sensor_info

    def __sklearn_tags__(self):
        return getattr(self, "estimator_", self.estimator).__sklearn_tags__()

    def get_metadata_routing(self):
        return MetadataRouter(owner=self.__class__.__name__).add(
            estimator=self.estimator,
            method_mapping=MethodMapping().add(caller="fit", callee="fit"),
        )

    def fit(self, X, y=None, **fit_params):
        est = clone(self.estimator)
        sensor_fit = _build_sensor_fit_params(est, self.sensor_info)
        merged = {**fit_params, **sensor_fit}
        if merged:
            with config_context(enable_metadata_routing=True):
                est.fit(X, y, **merged)
        else:
            est.fit(X, y)
        self.estimator_ = est
        self._predict_requests_ = _pipeline_predict_sensor_requests(est)
        with config_context(enable_metadata_routing=True):
            t_keys = get_routing_for_object(est).consumes(
                "transform", SENSOR_METADATA_KEYS.intersection(self.sensor_info)
            )
            if t_keys:
                self._predict_requests_["transform"] = frozenset(t_keys)
        if hasattr(est, "classes_"):
            self.classes_ = est.classes_
        return self

    def _call_routed(self, method, *args):
        keys = self._predict_requests_.get(method)
        if keys:
            params = {
                k: _copy_sensor_value(k, self.sensor_info[k])
                for k in keys
                if k in self.sensor_info
            }
            if params:
                with config_context(enable_metadata_routing=True):
                    return getattr(self.estimator_, method)(*args, **params)
        return getattr(self.estimator_, method)(*args)

    @available_if(
        lambda self: hasattr(getattr(self, "estimator_", self.estimator), "predict")
    )
    def predict(self, X):
        return self._call_routed("predict", X)

    @available_if(
        lambda self: hasattr(getattr(self, "estimator_", self.estimator), "predict_proba")
    )
    def predict_proba(self, X):
        return self._call_routed("predict_proba", X)

    @available_if(
        lambda self: hasattr(
            getattr(self, "estimator_", self.estimator), "decision_function"
        )
    )
    def decision_function(self, X):
        return self._call_routed("decision_function", X)

    @available_if(
        lambda self: hasattr(getattr(self, "estimator_", self.estimator), "score")
    )
    def score(self, X, y=None):
        return self._call_routed("score", X, y)

    @available_if(
        lambda self: hasattr(getattr(self, "estimator_", self.estimator), "transform")
    )
    def transform(self, X):
        return self._call_routed("transform", X)


_LEGACY_CODECARBON_KEYS = {
    "save_to_file": "CSV",
    "save_to_api": "API",
    "save_to_logger": "LOGGER",
    "save_to_prometheus": "PROMETHEUS",
    "save_to_logfire": "LOGFIRE",
}


def _translate_codecarbon_config(config):
    """Translate deprecated codecarbon ``save_to_*`` keys to ``output_methods``.

    CodeCarbon 3 deprecates the ``save_to_*`` booleans. User configs using
    them keep working; on older codecarbon without ``OutputMethod`` the
    config passes through unchanged.
    """
    try:
        from codecarbon.output import OutputMethod
    except ImportError:
        return dict(config)
    translated = dict(config)
    methods = list(translated.get("output_methods") or [])
    for key, member in _LEGACY_CODECARBON_KEYS.items():
        if translated.pop(key, False):
            method = getattr(OutputMethod, member)
            if method not in methods:
                methods.append(method)
    translated["output_methods"] = [
        getattr(OutputMethod, m.upper()) if isinstance(m, str) else m for m in methods
    ]
    return translated


class Emissions:
    def __init__(self, codecarbon_config=None):
        self.codecarbon_config = codecarbon_config
        if codecarbon_config is None:
            # Default CodeCarbon configurations
            self.codecarbon_config = {"output_methods": [], "log_level": "error"}
            self.codecarbon_offline = False
        else:
            # Offline mode parameters are a superset of online mode parameters
            # Hardcode check avoids object reflection for security and compatibility
            # For more information see CodeCarbon documentation
            # https://mlco2.github.io/codecarbon/parameters.html#specific-parameters-for-offline-mode
            offline_params = [
                "country_iso_code",
                "region",
                "cloud_provider",
                "cloud_region",
                "country_2letter_iso_code",
            ]
            self.codecarbon_offline = any(
                key in self.codecarbon_config for key in offline_params
            )

    def create_tracker(self):
        from codecarbon import EmissionsTracker, OfflineEmissionsTracker

        config = _translate_codecarbon_config(self.codecarbon_config)
        if self.codecarbon_offline:
            tracker = OfflineEmissionsTracker(**config)
        else:
            tracker = EmissionsTracker(**config)
        return tracker


def trial_predictions(estimator, X, y, metadata, splits, *, method="predict"):
    """Collect held-out responses with their original trial metadata.

    Parameters
    ----------
    estimator : estimator
        Classifier cloned and fitted once per split.
    X : ndarray or mne.Epochs
        Trials in paradigm order. For Epochs, use an estimator that ignores
        event codes and metadata containing the true labels.
    y : array-like
        Class labels.
    metadata : pandas.DataFrame
        One row per trial, in the same order as X.
    splits : iterable of pairs of integer arrays
        Positional train and test indices. MOABB splitters use index labels,
        so pass ``metadata.reset_index(drop=True)`` to their ``split`` method.
        Keep related trials together when constructing the splits.
    method : {'predict', 'predict_proba'}
        Collect predicted labels or class probabilities.

    Returns
    -------
    pandas.DataFrame
        One row per test appearance, with metadata, zero-based trial and fold,
        truth, and either prediction or score_<class> columns. No result cache
        is read or written.
    """
    check_consistent_length(X, y, metadata)
    if method not in ("predict", "predict_proba"):
        raise ValueError(f"Unsupported prediction method {method!r}")
    reserved = {"trial", "fold", "truth"} | (
        {"prediction"} if method == "predict" else set()
    )
    overlap = reserved.intersection(metadata.columns)
    if overlap:
        raise ValueError(f"metadata contains reserved columns: {sorted(overlap)}")
    y = np.asarray(y)
    frames = []
    for fold, (train, test) in enumerate(splits):
        train, test = np.asarray(train), np.asarray(test)
        for idx in (train, test):
            if (
                not idx.size
                or idx.ndim != 1
                or idx.dtype.kind not in "iu"
                or np.any(idx < 0)
                or np.any(idx >= len(y))
            ):
                raise ValueError("Expected non-empty in-range integer trial indices")
        if np.intersect1d(train, test).size:
            raise ValueError("Training and test trials overlap")
        model = clone(estimator).fit(X[train], y[train])
        response = np.asarray(getattr(model, method)(X[test]))
        rows = metadata.iloc[test].copy()
        rows.insert(0, "trial", test)
        rows.insert(1, "fold", fold)
        rows.insert(2, "truth", y[test])
        if method == "predict":
            if response.ndim == 2 and response.shape[1] == 1:
                response = response[:, 0]
            if response.ndim != 1:
                raise ValueError(f"Expected 1D predictions, got shape {response.shape}")
            rows.insert(3, "prediction", response)
        else:
            for label, scores in zip(model.classes_, response.T, strict=True):
                col = f"score_{label}"
                if col in rows.columns:
                    raise ValueError(f"metadata contains reserved column: {col!r}")
                rows.insert(len(rows.columns), col, scores)
        frames.append(rows)
    if not frames:
        raise ValueError("splits must yield at least one fold")
    return pd.concat(frames, ignore_index=True)
