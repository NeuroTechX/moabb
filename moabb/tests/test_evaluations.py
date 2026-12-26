import json
import os
import os.path as osp
import pickle
import platform
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn.base
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.dummy import DummyClassifier as Dummy
from sklearn.model_selection import (
    BaseCrossValidator,
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    PredefinedSplit,
)
from sklearn.pipeline import FunctionTransformer, Pipeline, make_pipeline
from sklearn.utils.validation import check_is_fitted

from moabb.analysis.results import get_digest, get_pipeline_digest, get_string_rep
from moabb.datasets.compound_dataset import compound
from moabb.datasets.fake import FakeDataset
from moabb.evaluations import evaluations as ev
from moabb.evaluations.base import BaseEvaluation, optuna_available
from moabb.evaluations.splitters import LearningCurveSplitter
from moabb.evaluations.utils import _create_save_path as create_save_path
from moabb.evaluations.utils import _pipeline_requires_epochs
from moabb.evaluations.utils import _save_model_cv as save_model_cv
from moabb.paradigms import SSVEP
from moabb.paradigms.motor_imagery import FakeImageryParadigm
from moabb.pipelines import classification


def _identity(x):
    """Identity function (replaces lambda to avoid MOABB hash warnings)."""
    return x


def _log_variance(X):
    """Log-variance per trial (replaces lambda to avoid MOABB hash warnings)."""
    return np.array([[np.log(np.var(t))] for t in X])


class OpaqueLeaveOneGroupOut(LeaveOneGroupOut):
    """Real group CV whose constructor signature cannot be inspected."""

    __signature__ = object()


class OpaqueGroupKFold(GroupKFold):
    """Real shuffled group CV whose constructor signature is opaque."""

    __signature__ = object()


class VariadicGroupKFold(GroupKFold):
    """GroupKFold accepting all constructor settings through ``**kwargs``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class PositionalOnlyGroupKFold(GroupKFold):
    """GroupKFold whose named fold count cannot be supplied by keyword."""

    def __init__(self, n_splits=2, /, **kwargs):
        super().__init__(n_splits=n_splits, **kwargs)


class HeldOutSubjectSplitter(BaseCrossValidator):
    """Minimal top-level splitter that holds out one chosen subject."""

    metadata_columns = ("held_out_subject",)

    def __init__(self, subject):
        self.subject = subject
        self._metadata = None

    def split(self, y, metadata):
        del y
        positions = np.arange(len(metadata))
        test_mask = metadata["subject"].to_numpy() == self.subject
        self._metadata = {"held_out_subject": self.subject}
        yield positions[~test_mask], positions[test_mask]

    def get_n_splits(self, *args, **kwargs):
        return 1

    def get_metadata(self):
        return self._metadata


class TargetSubjectSessionSplitter(BaseCrossValidator):
    """Metadata-aware splitter: train on other subjects, test one target session.

    The target's remaining sessions are excluded from both train and test
    (the 3-way case from issue #1104).
    """

    metadata_columns = ("target_subject",)

    def __init__(self, target, test_session):
        self.target = target
        self.test_session = test_session

    def split(self, y, metadata):
        del y
        subject = metadata["subject"].to_numpy()
        session = metadata["session"].to_numpy()
        positions = np.arange(len(metadata))
        test = (subject == self.target) & (session == self.test_session)
        yield positions[subject != self.target], positions[test]

    def get_n_splits(self, *args, **kwargs):
        return 1

    def get_metadata(self):
        return {"target_subject": self.target}


class ThreeWayHeldOutSubjectSplitter(BaseCrossValidator):
    """Hold out one subject and split its labels into calibration/test slices."""

    metadata_columns = ("calibration_size", "calibration_labeled")

    def __init__(self, subject):
        self.subject = subject
        self._metadata = None

    def split(self, y, metadata):
        positions = np.arange(len(metadata))
        target = positions[metadata["subject"].to_numpy() == self.subject]
        train = positions[metadata["subject"].to_numpy() != self.subject]

        calibration_parts = []
        test_parts = []
        target_y = np.asarray(y)[target]
        for label in np.unique(target_y):
            label_positions = target[target_y == label]
            split_at = max(1, len(label_positions) // 2)
            split_at = min(split_at, len(label_positions) - 1)
            calibration_parts.append(label_positions[:split_at])
            test_parts.append(label_positions[split_at:])

        calibration = np.sort(np.concatenate(calibration_parts))
        test = np.sort(np.concatenate(test_parts))
        self._metadata = {
            "calibration_size": len(calibration) / (len(calibration) + len(test)),
            "calibration_labeled": False,
        }
        yield train, calibration, test

    def get_n_splits(self, *args, **kwargs):
        return 1

    def get_metadata(self):
        return self._metadata


class MultiSubjectTestSplitter(BaseCrossValidator):
    """Deliberately invalid splitter with two subjects in one test fold."""

    def split(self, y, metadata):
        del y
        positions = np.arange(len(metadata))
        test_mask = metadata["subject"].isin([2, 3]).to_numpy()
        yield positions[~test_mask], positions[test_mask]

    def get_n_splits(self, *args, **kwargs):
        return 1


class ReusedNestedMetadataSplitter(BaseCrossValidator):
    """Reuse and mutate one nested metadata object across folds."""

    metadata_columns = ("fold_trace",)

    def __init__(self):
        self._metadata = {"fold_trace": {"fold": None, "history": []}}

    def split(self, y, metadata):
        del y
        positions = np.arange(len(metadata))
        midpoint = max(1, len(positions) // 2)
        folds = (
            (positions[midpoint:], positions[:midpoint]),
            (positions[:midpoint], positions[midpoint:]),
        )
        for fold, (train, test) in enumerate(folds):
            self._metadata["fold_trace"]["fold"] = fold
            self._metadata["fold_trace"]["history"].append(fold)
            yield train, test

    def get_n_splits(self, *args, **kwargs):
        return 2

    def get_metadata(self):
        return self._metadata


class MalformedTopLevelSplitter(BaseCrossValidator):
    """Top-level splitter used to exercise fold-index validation."""

    def __init__(self, failure):
        self.failure = failure

    def split(self, y, metadata):
        del y
        positions = np.arange(len(metadata))
        test_mask = metadata["subject"].to_numpy() == 2
        train = positions[~test_mask]
        test = positions[test_mask]

        if self.failure == "overlap":
            train = np.concatenate([train, test[:1]])
            yield train, test
        elif self.failure == "duplicate":
            yield np.concatenate([train, train[:1]]), test
        elif self.failure == "float":
            yield train.astype(float), test
        elif self.failure == "out_of_range":
            bad_test = test.copy()
            bad_test[0] = len(metadata)
            yield train, bad_test
        elif self.failure == "four_way":
            empty = train[:0]
            yield train, empty, empty, test
        else:
            raise AssertionError(f"unknown failure mode {self.failure!r}")

    def get_n_splits(self, *args, **kwargs):
        return 1


def _group_run(metadata):
    return metadata["run"].to_numpy()


def _group_session(metadata):
    return metadata["session"].to_numpy()


def _group_subject(metadata):
    return metadata["subject"].to_numpy()


def _group_session_run(metadata):
    return (
        metadata["session"].astype(str) + "::" + metadata["run"].astype(str)
    ).to_numpy()


def _stable_partition_groups(metadata):
    return metadata.index.to_numpy() % 5


def _target_test_fold(metadata):
    return np.where((metadata["subject"] == 1) & (metadata["session"] == "0"), 0, -1)


def _partition_slices(metadata, partition_columns):
    if not partition_columns:
        return [((), metadata)]
    grouper = (
        partition_columns[0] if len(partition_columns) == 1 else list(partition_columns)
    )
    return list(metadata.groupby(grouper, sort=False))


def _held_out_group_tuple(values):
    return tuple(sorted(set(np.asarray(values).tolist()), key=repr))


def _canonical_inner_assignments(folds, metadata, partition_columns, group_callable):
    assignments = {}
    for key, partition in _partition_slices(metadata, partition_columns):
        key = key if isinstance(key, tuple) else (key,)
        partition_groups = pd.Series(
            group_callable(partition), index=partition.index, dtype=object
        )
        partition_index = partition.index.to_numpy()
        held_out = []
        for _train, test in folds:
            test_in_partition = np.intersect1d(test, partition_index)
            if test_in_partition.size:
                held_out.append(
                    _held_out_group_tuple(partition_groups.loc[test_in_partition])
                )
        assignments[key] = tuple(sorted(held_out, key=repr))
    return assignments


def _expected_group_kfold_assignments(metadata, partition_columns, group_callable, seed):
    assignments = {}
    for key, partition in _partition_slices(metadata, partition_columns):
        key = key if isinstance(key, tuple) else (key,)
        groups = np.asarray(group_callable(partition))
        splitter = GroupKFold(n_splits=3, shuffle=True, random_state=seed)
        held_out = [
            _held_out_group_tuple(groups[test])
            for _train, test in splitter.split(np.zeros(len(partition)), groups=groups)
        ]
        assignments[key] = tuple(sorted(held_out, key=repr))
    return assignments


def _assert_same_folds(first, second):
    assert len(first) == len(second)
    for (train_first, test_first), (train_second, test_second) in zip(first, second):
        assert np.array_equal(train_first, train_second)
        assert np.array_equal(test_first, test_second)


def _assert_held_out_groups_are_disjoint(folds, metadata, group_callable):
    for train, test in folds:
        train_groups = set(group_callable(metadata.loc[train]).tolist())
        test_groups = set(group_callable(metadata.loc[test]).tolist())
        assert train_groups.isdisjoint(test_groups)


try:
    from codecarbon import EmissionsTracker  # noqa

    _carbonfootprint = True
except ImportError:
    _carbonfootprint = False


def _expected_result_key_count(extra_columns=0):
    """Return expected number of result-dict keys for this environment."""
    base_keys = 10  # includes n_samples_test and n_classes
    carbon_keys = 2 if _carbonfootprint else 0
    return base_keys + carbon_keys + extra_columns


pipelines = OrderedDict()
pipelines["C"] = make_pipeline(Covariances("oas"), CSP(8), LDA())
dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=2, seed=12)
if not osp.isdir(osp.join(osp.expanduser("~"), "mne_data")):
    os.makedirs(osp.join(osp.expanduser("~"), "mne_data"))


class DummyClassifier(sklearn.base.BaseEstimator):
    __slots__ = "kernel"

    def __init__(self, kernel):
        self.kernel = kernel


class LegacyOnlyEvaluation(BaseEvaluation):
    """Minimal evaluation that intentionally uses legacy process path."""

    def _create_splitter(self):
        return None

    def evaluate(
        self, dataset, pipelines, param_grid, process_pipeline, postprocess_pipeline=None
    ):
        for subject in dataset.subject_list:
            for name in pipelines:
                yield {
                    "time": 0.0,
                    "dataset": dataset,
                    "subject": subject,
                    "session": "0",
                    "score": 0.0,
                    "n_samples": 1,
                    "n_channels": 1,
                    "pipeline": name,
                }

    def is_valid(self, dataset):
        return True


class TestWithinSess:
    """This is actually integration testing but I don't know how to do this
    better.

    A paradigm implements pre-processing so it needs files to run MNE
    stuff on. To test the scoring and train/test we need to also have data and
    run it. Putting this on the future docket...
    """

    def setup_method(self):
        self.eval = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            save_model=True,
            optuna=False,
        )

    def teardown_method(self):
        path = self.eval.results.filepath
        if os.path.isfile(path):
            os.remove(path)

    def test_mne_labels(self):
        kwargs = {"paradigm": FakeImageryParadigm(), "datasets": [dataset]}
        epochs = {"return_epochs": False, "mne_labels": True}
        with pytest.raises(ValueError):
            ev.WithinSessionEvaluation(**epochs, **kwargs)

    def test_eval_results(self):
        process_pipeline = self.eval.paradigm.make_process_pipelines(dataset)[0]
        results = list(
            self.eval.evaluate(
                dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
            )
        )

        # We should get 4 results, 2 sessions 2 subjects
        assert len(results) == 4
        # We should have 9 columns in the results data frame
        assert len(results[0].keys()) == _expected_result_key_count()

    def test_compound_dataset(self):
        ch1 = ["C3", "Cz", "Fz"]
        dataset1 = FakeDataset(
            paradigm="imagery",
            event_list=["left_hand", "right_hand"],
            channels=ch1,
            sfreq=128,
        )
        ch2 = ["C3", "C4", "Cz"]
        dataset2 = FakeDataset(
            paradigm="imagery",
            event_list=["left_hand", "right_hand"],
            channels=ch2,
            sfreq=256,
        )
        merged_dataset = compound(dataset1, dataset2)

        # We want to interpolate channels that are not in common between the two datasets
        self.eval.paradigm.match_all(
            merged_dataset.datasets, channel_merge_strategy="union"
        )

        process_pipeline = self.eval.paradigm.make_process_pipelines(dataset)[0]
        results = list(
            self.eval.evaluate(
                dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
            )
        )

        # We should get 4 results, 2 sessions 2 subjects
        assert len(results) == 4
        # We should have 9 columns in the results data frame
        assert len(results[0].keys()) == _expected_result_key_count()

    def test_eval_grid_search(self):
        # Test grid search
        param_grid = {"C": {"csp__metric": ["euclid", "riemann"]}}
        process_pipeline = self.eval.paradigm.make_process_pipelines(dataset)[0]
        results = list(
            self.eval.evaluate(
                dataset,
                pipelines,
                param_grid=param_grid,
                process_pipeline=process_pipeline,
            )
        )

        # We should get 4 results, 2 sessions 2 subjects
        assert len(results) == 4
        # We should have 9 columns in the results data frame
        assert len(results[0].keys()) == _expected_result_key_count()

    def test_optuna_search_roc_auc_without_decision_function(self):
        if not optuna_available:
            pytest.skip("Optuna is not installed")
        from optuna.distributions import CategoricalDistribution
        from sklearn.metrics import get_scorer
        from sklearn.naive_bayes import GaussianNB

        from moabb.evaluations.utils import check_search_available

        search_methods, _ = check_search_available()
        rng = np.random.default_rng(0)
        X = rng.standard_normal((40, 3))
        y = np.tile([0, 1], 20)
        search = search_methods["optuna"](
            GaussianNB(),
            {"var_smoothing": CategoricalDistribution([1e-9, 1e-8])},
            n_trials=2,
            cv=2,
        )
        search.fit(X, y)
        # GaussianNB has predict_proba but no decision_function: the search must
        # not advertise one, so ROC-AUC falls back to predict_proba.
        assert not hasattr(search, "decision_function")
        assert 0.0 <= get_scorer("roc_auc")(search, X, y) <= 1.0

    def test_eval_grid_search_optuna(self):
        if not optuna_available:
            pytest.skip("Optuna is not available")

        # Test grid search
        param_grid = {"C": {"csp__metric": ["euclid", "riemann"]}}
        process_pipeline = self.eval.paradigm.make_process_pipelines(dataset)[0]

        # Cap the search budget: the tests check the Optuna path, not its
        # convergence, and an uncapped search doubles the CI time.
        self.eval.optuna = True
        self.eval.time_out = 1

        results = list(
            self.eval.evaluate(
                dataset,
                pipelines,
                param_grid=param_grid,
                process_pipeline=process_pipeline,
            )
        )

        self.eval.optuna = False
        self.eval.time_out = 60 * 15

        # We should get 4 results, 2 sessions 2 subjects
        assert len(results) == 4
        # We should have 9 columns in the results data frame
        assert len(results[0].keys()) == _expected_result_key_count()

    @pytest.mark.parametrize("optuna", [False, True])
    @pytest.mark.parametrize(
        "scorer",
        [
            ["accuracy", "balanced_accuracy"],
            {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
        ],
        ids=["list", "dict"],
    )
    def test_eval_grid_search_multimetric_scorer(self, scorer, optuna, tmp_path):
        if optuna and not optuna_available:
            pytest.skip("Optuna is not available")
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(scorer=scorer),
            datasets=[dataset],
            hdf5_path=str(tmp_path),
            optuna=optuna,
            # Optuna stops after the trial in flight; only used when optuna=True.
            time_out=1 if optuna else 60 * 15,
        )
        param_grid = {"C": {"csp__metric": ["euclid", "riemann"]}}
        process_pipeline = evaluation.paradigm.make_process_pipelines(dataset)[0]
        results = list(
            evaluation.evaluate(
                dataset,
                pipelines,
                param_grid=param_grid,
                process_pipeline=process_pipeline,
            )
        )
        assert len(results) == 4
        for res in results:
            assert np.isfinite(res["score_accuracy"])
            assert np.isfinite(res["score_balanced_accuracy"])

    def test_within_session_evaluation_save_model(self, tmp_path):
        self.eval.hdf5_path = str(tmp_path)
        self.eval.suffix = "run_a"
        process_pipeline = self.eval.paradigm.make_process_pipelines(dataset)[0]
        list(
            self.eval.evaluate(
                dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
            )
        )

        model_path = os.path.join(
            tmp_path,
            f"Models_{self.eval._eval_type}",
            type(self.eval.paradigm).__name__,
            "run_a",
        )
        assert os.path.isdir(model_path), (
            "Saved models should be namespaced under their paradigm and suffix.",
        )
        assert any(Path(model_path).rglob("fitted_model_*.pkl"))

    @pytest.mark.parametrize("n_jobs_data", [1, 2])
    def test_n_jobs_data_forwarded_to_get_data(self, n_jobs_data, tmp_path, monkeypatch):
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path=str(tmp_path),
            n_jobs_data=n_jobs_data,
        )
        seen = {}
        orig_get_data = evaluation.paradigm.get_data

        def spy(*args, **kwargs):
            seen["n_jobs"] = kwargs.get("n_jobs", 1)
            return orig_get_data(*args, **kwargs)

        monkeypatch.setattr(evaluation.paradigm, "get_data", spy)
        process_pipeline = evaluation.paradigm.make_process_pipelines(dataset)[0]
        X, y, metadata = evaluation._load_data(
            dataset, pipelines, process_pipeline, None, subjects=[1, 2]
        )
        assert seen["n_jobs"] == n_jobs_data
        assert len(X) == len(y) == len(metadata)
        assert set(metadata["subject"]) == {1, 2}

    def test_lambda_warning(self):
        def explicit_kernel(x):
            return x**3

        c1 = DummyClassifier(kernel=lambda x: x**2)
        c2 = DummyClassifier(kernel=lambda x: 5 * x)

        c3 = DummyClassifier(kernel=explicit_kernel)

        assert repr(c1) != repr(c2)
        if platform.system() != "Windows":
            with pytest.warns(RuntimeWarning):
                assert get_string_rep(c1) == get_string_rep(c2)

        # I do not know an elegant way to check for no warnings
        with warnings.catch_warnings(record=True) as w:
            get_string_rep(c3)
            assert len(w) == 0

    def test_digest_distinguishes_strings_with_spaces(self):
        assert get_digest({"x": "a b"}) != get_digest({"x": "ab"})

    def test_postprocess_pipeline(self):
        cov = Covariances("oas")
        pipelines0 = {"CovCspLda": make_pipeline(cov, CSP(8), LDA())}
        pipelines1 = {"CspLda": make_pipeline(CSP(8), LDA())}

        results0 = self.eval.process(pipelines0)
        results1 = self.eval.process(
            pipelines0, postprocess_pipeline=FunctionTransformer(_identity)
        )
        results2 = self.eval.process(pipelines1, postprocess_pipeline=cov)
        np.testing.assert_allclose(results0.score, results1.score)
        np.testing.assert_allclose(results0.score, results2.score)


class TestWithinSessLearningCurve:
    """Some tests for the learning curve evaluation.

    TODO if we ever extend dataset metadata, e.g. including y for
    example, we could get rid of a lot of issues regarding valid inputs
    for policy per_class as this could be determined at Evaluation
    initialization instead of during running the evaluation
    """

    def test_correct_results_integrity(self):
        learning_curve_eval = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            cv_class=LearningCurveSplitter,
            cv_kwargs={
                "data_size": {"policy": "ratio", "value": np.array([0.2, 0.5])},
                "n_perms": np.array([2, 2]),
            },
            overwrite=True,
        )
        process_pipeline = learning_curve_eval.paradigm.make_process_pipelines(dataset)[0]
        results = list(
            learning_curve_eval.evaluate(
                dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
            )
        )
        keys = results[0].keys()
        assert len(keys) == _expected_result_key_count(extra_columns=3)
        assert "permutation" in keys
        assert "data_size" in keys
        assert "data_size_value" in keys

    def test_all_policies_work(self):
        kwargs = {
            "paradigm": FakeImageryParadigm(),
            "datasets": [dataset],
            "cv_class": LearningCurveSplitter,
        }
        # The next two should work without issue
        ev.WithinSessionEvaluation(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [5, 10]},
                "n_perms": [2, 2],
            },
            **kwargs,
        )
        ev.WithinSessionEvaluation(
            cv_kwargs={
                "data_size": {"policy": "ratio", "value": [0.2, 0.5]},
                "n_perms": [2, 2],
            },
            **kwargs,
        )
        # Invalid policy should raise ValueError when evaluation is run
        # (LearningCurveSplitter is instantiated at evaluation time, not construction)
        evaluation = ev.WithinSessionEvaluation(
            cv_kwargs={
                "data_size": {"policy": "does_not_exist", "value": [0.2, 0.5]},
                "n_perms": [2, 2],
            },
            overwrite=True,
            **kwargs,
        )
        with pytest.raises(ValueError):
            evaluation.process(pipelines)

    def test_data_sanity(self):
        # need this helper to iterate over the generator
        def run_evaluation(eval, dataset, pipelines):
            process_pipeline = eval.paradigm.make_process_pipelines(dataset)[0]
            list(
                eval.evaluate(
                    dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
                )
            )

        # E.g. if number of samples too high -> expect error
        kwargs = {
            "paradigm": FakeImageryParadigm(),
            "datasets": [dataset],
            "cv_class": LearningCurveSplitter,
            "overwrite": True,
        }
        should_work = ev.WithinSessionEvaluation(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [5, 10]},
                "n_perms": [2, 2],
            },
            **kwargs,
        )
        too_many_samples = ev.WithinSessionEvaluation(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [5, 100000]},
                "n_perms": [2, 2],
            },
            **kwargs,
        )
        # This one should run
        run_evaluation(should_work, dataset, pipelines)
        with pytest.raises(ValueError):
            run_evaluation(too_many_samples, dataset, pipelines)

    def test_eval_grid_search(self):
        pass

    def test_datasize_parameters(self):
        # Fail if not values are not correctly ordered
        # (LearningCurveSplitter is instantiated at evaluation time, not construction)
        kwargs = {
            "paradigm": FakeImageryParadigm(),
            "datasets": [dataset],
            "cv_class": LearningCurveSplitter,
            "overwrite": True,
        }
        decreasing_datasize = dict(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [5, 4]},
                "n_perms": [2, 1],
            },
            **kwargs,
        )
        constant_datasize = dict(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [5, 5]},
                "n_perms": [2, 3],
            },
            **kwargs,
        )
        increasing_perms = dict(
            cv_kwargs={
                "data_size": {"policy": "per_class", "value": [3, 4]},
                "n_perms": [2, 3],
            },
            **kwargs,
        )
        with pytest.raises(ValueError):
            ev.WithinSessionEvaluation(**decreasing_datasize).process(pipelines)
        with pytest.raises(ValueError):
            ev.WithinSessionEvaluation(**constant_datasize).process(pipelines)
        with pytest.raises(ValueError):
            ev.WithinSessionEvaluation(**increasing_perms).process(pipelines)

    def test_postprocess_pipeline(self):
        learning_curve_eval = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            cv_class=LearningCurveSplitter,
            cv_kwargs={
                "data_size": {"policy": "ratio", "value": np.array([0.2, 0.5])},
                "n_perms": np.array([2, 2]),
            },
        )

        cov = Covariances("oas")
        pipelines0 = {"CovCspLda": make_pipeline(cov, CSP(8), LDA())}
        pipelines1 = {"CspLda": make_pipeline(CSP(8), LDA())}

        results0 = learning_curve_eval.process(pipelines0)
        results1 = learning_curve_eval.process(
            pipelines0, postprocess_pipeline=FunctionTransformer(_identity)
        )
        results2 = learning_curve_eval.process(pipelines1, postprocess_pipeline=cov)
        np.testing.assert_allclose(results0.score, results1.score)
        np.testing.assert_allclose(results0.score, results2.score)


class TestWithinSubj(TestWithinSess):
    def setup_method(self):
        self.eval = ev.WithinSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            save_model=True,
            optuna=False,
        )


@pytest.mark.parametrize(
    "klass", [ev.WithinSessionEvaluation, ev.WithinSubjectEvaluation]
)
def test_within_n_splits_drives_n_folds(klass):
    """n_splits sets the inner splitter's n_folds (defaults to 5 when unset)."""
    kw = {
        "paradigm": FakeImageryParadigm(),
        "datasets": [dataset],
        "hdf5_path": "res_test",
    }
    evals = {None: klass(**kw), 3: klass(n_splits=3, **kw)}
    try:
        for n, e in evals.items():
            assert e._create_splitter().n_folds == (n or 5)
    finally:
        for e in evals.values():
            if os.path.isfile(e.results.filepath):
                os.remove(e.results.filepath)


def test_resolve_cv_honours_cv_kwargs_without_forcing_defaults():
    """``cv_kwargs`` always reaches the splitter; ``default_kwargs`` never
    reaches a user-supplied ``cv_class`` that cannot accept it."""
    from sklearn.model_selection import LeaveOneGroupOut

    kw = {
        "paradigm": FakeImageryParadigm(),
        "datasets": [dataset],
        "hdf5_path": "res_test",
    }
    evals = []
    try:
        # Default cv_class: cv_kwargs must survive (this is how
        # calibration_size is passed).
        e = ev.CrossSubjectEvaluation(cv_kwargs={"calibration_size": 0.5}, **kw)
        evals.append(e)
        assert e._create_splitter().calibration_size == 0.5

        # User-supplied cv_class: n_splits is a default of GroupKFold, not of
        # LeaveOneGroupOut, which takes no arguments at all.
        e = ev.CrossSubjectEvaluation(cv_class=LeaveOneGroupOut, n_splits=3, **kw)
        evals.append(e)
        splitter = e._create_splitter()
        assert splitter._cv_kwargs == {}
        _, y, metadata = FakeImageryParadigm().get_data(dataset)
        assert splitter.get_n_splits(metadata) == metadata["subject"].nunique()
    finally:
        for e in evals:
            if os.path.isfile(e.results.filepath):
                os.remove(e.results.filepath)


@pytest.mark.parametrize(
    "evaluation_class", [ev.WithinSessionEvaluation, ev.WithinSubjectEvaluation]
)
def test_default_cv_kwargs_override_splitter_defaults(tmp_path, evaluation_class):
    evaluation = evaluation_class(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        random_state=42,
        cv_kwargs={"n_splits": 3, "shuffle": False},
    )
    splitter = evaluation._create_splitter()
    assert splitter._cv_kwargs["n_splits"] == 3
    assert splitter.shuffle is False
    assert splitter.random_state is None


def test_custom_cv_receives_compatible_defaults_and_overrides(tmp_path):
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        n_splits=3,
        cv_class=GroupShuffleSplit,
        cv_kwargs={"random_state": 17},
    )
    splitter = evaluation._create_splitter()
    assert splitter._cv_kwargs["n_splits"] == 3
    assert splitter.random_state == 17


def test_cross_subject_accepts_top_level_splitter(tmp_path):
    splitter = HeldOutSubjectSplitter(subject=2)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        splitter=splitter,
    )

    assert evaluation._create_splitter() is splitter
    assert "held_out_subject" in evaluation.additional_columns

    _, y, metadata = FakeImageryParadigm().get_data(dataset)
    folds = list(evaluation._create_splitter().split(y, metadata))

    assert len(folds) == 1
    train, test = folds[0]
    assert set(metadata.loc[train, "subject"]) == {1}
    assert set(metadata.loc[test, "subject"]) == {2}
    assert splitter.get_metadata() == {"held_out_subject": 2}


@pytest.mark.parametrize(
    "protocol_kwargs",
    [
        {"cv_class": GroupKFold},
        {"cv_kwargs": {"random_state": 17}},
        {"n_splits": 2},
        {"groups": "session"},
        {"cs_mode": ev.CrossSubjectMode.TRAIN_TRIALWISE},
    ],
)
def test_cross_subject_top_level_splitter_rejects_protocol_conflicts(
    tmp_path, protocol_kwargs
):
    with pytest.raises(ValueError, match="splitter cannot be combined"):
        ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path=tmp_path,
            splitter=HeldOutSubjectSplitter(subject=2),
            **protocol_kwargs,
        )


def test_cross_subject_top_level_splitter_rejects_multi_subject_test_fold(tmp_path):
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=18)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=tmp_path,
        overwrite=True,
        n_jobs=1,
        splitter=MultiSubjectTestSplitter(),
    )
    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())

    with pytest.raises(ValueError, match="exactly one subject"):
        evaluation.process(OrderedDict([("P", pipe)]))


@pytest.mark.parametrize(
    "failure, message",
    [
        ("overlap", "disjoint"),
        ("duplicate", "duplicate train"),
        ("float", "integer positional indices"),
        ("out_of_range", "out-of-range test"),
        ("four_way", "either \\(train, test\\) or \\(train, calibration, test\\)"),
    ],
)
def test_cross_subject_top_level_splitter_rejects_invalid_fold_indices(
    tmp_path, failure, message
):
    splitter = MalformedTopLevelSplitter(failure)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        splitter=splitter,
    )
    _, y, metadata = FakeImageryParadigm().get_data(dataset)

    with pytest.raises((TypeError, ValueError), match=message):
        evaluation._preview_splits(splitter, y, metadata)


def test_cross_subject_top_level_splitter_metadata_is_snapshotted(tmp_path):
    splitter = ReusedNestedMetadataSplitter()
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        splitter=splitter,
    )
    _, y, metadata = FakeImageryParadigm().get_data(dataset)

    preview = evaluation._preview_splits(splitter, y, metadata)

    assert preview[0][4]["fold_trace"] == {"fold": 0, "history": [0]}
    assert preview[1][4]["fold_trace"] == {"fold": 1, "history": [0, 1]}
    assert preview[0][4]["fold_trace"] is not preview[1][4]["fold_trace"]


def test_cross_subject_top_level_splitter_indices_are_positional(tmp_path):
    splitter = HeldOutSubjectSplitter(subject=2)
    _, y, metadata = FakeImageryParadigm().get_data(dataset)
    metadata = metadata.copy()
    metadata.index = np.arange(100, 100 + len(metadata))

    train, test = next(splitter.split(y, metadata))

    assert np.array_equal(test, np.flatnonzero(metadata["subject"].to_numpy() == 2))
    assert set(metadata.iloc[test]["subject"]) == {2}
    assert not np.intersect1d(train, test).size


def test_cross_subject_top_level_splitter_type_is_validated(tmp_path):
    with pytest.raises(TypeError, match="BaseCrossValidator"):
        ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path=tmp_path,
            splitter=object(),
        )


def test_cross_subject_n_splits_accepts_random_state(tmp_path):
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=4, n_sessions=1, seed=18)
    kwargs = {
        "paradigm": FakeImageryParadigm(),
        "datasets": [ds],
        "hdf5_path": tmp_path,
        "n_splits": 2,
    }
    _, _, metadata = kwargs["paradigm"].get_data(ds, return_epochs=True)

    seeded = ev.CrossSubjectEvaluation(random_state=42, **kwargs)
    folds = list(seeded._create_splitter().split(np.zeros(len(metadata)), metadata))
    reference = ev.CrossSubjectEvaluation(**kwargs)
    expected = list(reference._create_splitter().split(np.zeros(len(metadata)), metadata))

    assert len(folds) == 2
    _assert_same_folds(folds, expected)


def test_cross_subject_top_level_splitter_runs_end_to_end(tmp_path):
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=18)
    splitter = HeldOutSubjectSplitter(subject=3)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=tmp_path,
        overwrite=True,
        n_jobs=1,
        splitter=splitter,
    )
    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())

    results = evaluation.process(OrderedDict([("P", pipe)]))

    # Result tables serialize dataset metadata values as strings.
    assert set(results["subject"]) == {"3"}
    assert set(results["held_out_subject"]) == {3}


def test_cross_subject_top_level_three_way_splitter_routes_calibration(tmp_path):
    from sklearn import config_context

    _TRANSFER_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        step = _TransferRecorder().set_fit_request(subjects=True, X_target_unlabeled=True)
    pipe = make_pipeline(Covariances("oas"), step, CSP(8), LDA())
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=19)
    splitter = ThreeWayHeldOutSubjectSplitter(subject=3)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=tmp_path,
        overwrite=True,
        n_jobs=1,
        splitter=splitter,
    )

    results = evaluation.process(OrderedDict([("T", pipe)]))

    assert len(results) > 0
    assert set(results["subject"]) == {"3"}
    assert _TRANSFER_CAPTURE, "transfer step was never fitted"
    assert all(capture["n_subjects"] > 0 for capture in _TRANSFER_CAPTURE)
    assert all(capture["n_target"] > 0 for capture in _TRANSFER_CAPTURE)


def test_cross_subject_metadata_aware_cv_class_is_used_directly(tmp_path):
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        cv_class=TargetSubjectSessionSplitter,
        cv_kwargs={"target": 2, "test_session": "1"},
    )

    splitter = evaluation._create_splitter()
    assert isinstance(splitter, TargetSubjectSessionSplitter)
    assert "target_subject" in evaluation.additional_columns


def test_cross_subject_metadata_aware_cv_class_excludes_rows_end_to_end(tmp_path):
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=18)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=tmp_path,
        overwrite=True,
        n_jobs=1,
        cv_class=TargetSubjectSessionSplitter,
        cv_kwargs={"target": 2, "test_session": "1"},
    )
    _, y, metadata = FakeImageryParadigm().get_data(ds)
    ((_, train, _, test, _),) = evaluation._preview_splits(
        evaluation._create_splitter(), y, metadata
    )
    assert set(metadata.iloc[train]["subject"]) == {1, 3}
    assert set(metadata.iloc[test]["subject"]) == {2}
    assert set(metadata.iloc[test]["session"]) == {"1"}
    excluded = np.setdiff1d(np.arange(len(metadata)), np.concatenate([train, test]))
    assert excluded.size
    assert set(metadata.iloc[excluded]["subject"]) == {2}
    assert set(metadata.iloc[excluded]["session"]) == {"0"}

    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())
    results = evaluation.process(OrderedDict([("P", pipe)]))

    assert set(results["subject"]) == {"2"}
    assert set(results["session"]) == {"1"}
    assert set(results["target_subject"]) == {2}


def test_cross_subject_metadata_aware_cv_class_rejects_protocol_conflicts(tmp_path):
    with pytest.raises(ValueError, match="splitter cannot be combined"):
        ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path=tmp_path,
            cv_class=TargetSubjectSessionSplitter,
            cv_kwargs={"target": 2, "test_session": "1"},
            n_splits=2,
        )


@pytest.fixture(scope="module")
def small_evaluation_data():
    _, y, metadata = FakeImageryParadigm().get_data(dataset)
    return dataset, y, metadata


@pytest.fixture(scope="module")
def seed_sensitive_evaluation_data():
    seed_dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=5, n_sessions=4, n_runs=2, seed=21
    )
    _, y, metadata = FakeImageryParadigm().get_data(seed_dataset)
    return seed_dataset, y, metadata


EVALUATION_CASES = [
    (ev.WithinSessionEvaluation, _group_run, ("subject", "session"), 8),
    (ev.WithinSubjectEvaluation, _group_session, ("subject",), 4),
    (ev.CrossSessionEvaluation, _group_session, ("subject",), 4),
    (ev.CrossSubjectEvaluation, _group_subject, (), 2),
]


SEED_SENSITIVE_EVALUATION_CASES = [
    (ev.WithinSessionEvaluation, _stable_partition_groups, ("subject", "session"), 60),
    (ev.WithinSubjectEvaluation, _group_session_run, ("subject",), 15),
    (ev.CrossSessionEvaluation, _group_session, ("subject",), 15),
    (ev.CrossSubjectEvaluation, _group_subject, (), 3),
]


def _make_evaluation(
    evaluation_class,
    fake_dataset,
    tmp_path,
    *,
    cv_class,
    cv_kwargs,
    groups,
    n_splits=3,
    random_state=None,
):
    return evaluation_class(
        paradigm=FakeImageryParadigm(),
        datasets=[fake_dataset],
        hdf5_path=tmp_path,
        n_splits=n_splits,
        random_state=random_state,
        cv_class=cv_class,
        cv_kwargs=dict(cv_kwargs),
        groups=groups,
    )


@pytest.mark.parametrize(
    "evaluation_class,groups,partition_columns,expected_folds",
    SEED_SENSITIVE_EVALUATION_CASES,
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
def test_group_kfold_seed_pair_changes_canonical_assignments(
    seed_sensitive_evaluation_data,
    evaluation_class,
    groups,
    partition_columns,
    expected_folds,
):
    """The fixed seed pair changes real inner-group assignments on each fixture."""
    del evaluation_class, expected_folds
    _, _, metadata = seed_sensitive_evaluation_data
    expected_17 = _expected_group_kfold_assignments(
        metadata, partition_columns, groups, seed=17
    )
    expected_18 = _expected_group_kfold_assignments(
        metadata, partition_columns, groups, seed=18
    )
    assert expected_17 != expected_18


@pytest.mark.parametrize(
    "evaluation_class,groups,partition_columns,expected_folds",
    EVALUATION_CASES,
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
def test_opaque_cv_class_does_not_receive_implicit_defaults(
    tmp_path,
    small_evaluation_data,
    evaluation_class,
    groups,
    partition_columns,
    expected_folds,
):
    """Opaque LOGO classes execute without guessed fold/shuffle/seed defaults."""
    del partition_columns
    fake_dataset, y, metadata = small_evaluation_data
    evaluation = _make_evaluation(
        evaluation_class,
        fake_dataset,
        tmp_path,
        cv_class=OpaqueLeaveOneGroupOut,
        cv_kwargs={},
        groups=groups,
    )
    folds = list(evaluation._create_splitter().split(y, metadata))
    assert len(folds) == expected_folds
    _assert_held_out_groups_are_disjoint(folds, metadata, groups)


@pytest.mark.parametrize(
    "evaluation_class,groups,partition_columns,expected_folds",
    SEED_SENSITIVE_EVALUATION_CASES,
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
def test_opaque_group_kfold_preserves_explicit_shuffle_and_seed(
    tmp_path,
    seed_sensitive_evaluation_data,
    evaluation_class,
    groups,
    partition_columns,
    expected_folds,
):
    """Opaque explicit shuffle/seed reach the real inner GroupKFold."""
    fake_dataset, y, metadata = seed_sensitive_evaluation_data

    def run(seed, suffix):
        evaluation = _make_evaluation(
            evaluation_class,
            fake_dataset,
            tmp_path / suffix,
            cv_class=OpaqueGroupKFold,
            cv_kwargs={"n_splits": 3, "shuffle": True, "random_state": seed},
            groups=groups,
        )
        return list(evaluation._create_splitter().split(y, metadata))

    folds_17 = run(17, "seed-17")
    folds_17_repeat = run(17, "seed-17-repeat")
    folds_18 = run(18, "seed-18")
    assert len(folds_17) == expected_folds
    assert len(folds_18) == expected_folds
    _assert_same_folds(folds_17, folds_17_repeat)

    observed_17 = _canonical_inner_assignments(
        folds_17, metadata, partition_columns, groups
    )
    observed_17_repeat = _canonical_inner_assignments(
        folds_17_repeat, metadata, partition_columns, groups
    )
    observed_18 = _canonical_inner_assignments(
        folds_18, metadata, partition_columns, groups
    )
    expected_17 = _expected_group_kfold_assignments(
        metadata, partition_columns, groups, seed=17
    )
    expected_18 = _expected_group_kfold_assignments(
        metadata, partition_columns, groups, seed=18
    )
    assert observed_17 == expected_17
    assert observed_17_repeat == observed_17
    assert observed_18 == expected_18
    assert observed_18 != observed_17


def test_known_false_shuffle_remains_cross_session_wrapper_only(
    tmp_path, small_evaluation_data
):
    """GroupShuffleSplit uses wrapper shuffle without receiving that keyword."""
    fake_dataset, y, metadata = small_evaluation_data

    def run(suffix):
        evaluation = _make_evaluation(
            ev.CrossSessionEvaluation,
            fake_dataset,
            tmp_path / suffix,
            cv_class=GroupShuffleSplit,
            cv_kwargs={"n_splits": 2, "shuffle": True},
            groups=_group_session,
            random_state=17,
        )
        return list(evaluation._create_splitter().split(y, metadata))

    folds = run("first")
    repeated = run("repeat")
    assert len(folds) == 4
    _assert_held_out_groups_are_disjoint(folds, metadata, _group_session)
    _assert_same_folds(folds, repeated)


@pytest.mark.parametrize(
    "evaluation_class,groups,partition_columns,expected_folds",
    EVALUATION_CASES,
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
def test_known_false_random_state_remains_evaluation_wrapper_only(
    tmp_path,
    small_evaluation_data,
    evaluation_class,
    groups,
    partition_columns,
    expected_folds,
):
    """A LOGO-incompatible seed remains deterministic wrapper state."""
    del partition_columns
    fake_dataset, y, metadata = small_evaluation_data

    def create(suffix):
        evaluation = _make_evaluation(
            evaluation_class,
            fake_dataset,
            tmp_path / suffix,
            cv_class=LeaveOneGroupOut,
            cv_kwargs={"random_state": 17},
            groups=groups,
        )
        return evaluation._create_splitter()

    splitter = create("first")
    repeated_splitter = create("repeat")
    folds = list(splitter.split(y, metadata))
    repeated = list(repeated_splitter.split(y, metadata))
    assert splitter.random_state == 17
    assert len(folds) == expected_folds
    _assert_held_out_groups_are_disjoint(folds, metadata, groups)
    _assert_same_folds(folds, repeated)


@pytest.mark.parametrize(
    "evaluation_class,groups,partition_columns,expected_folds",
    EVALUATION_CASES,
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
@pytest.mark.parametrize("update_mode", ["mutate", "replace"])
def test_updated_evaluation_cv_kwargs_preserve_wrapper_only_seed(
    tmp_path,
    small_evaluation_data,
    evaluation_class,
    groups,
    partition_columns,
    expected_folds,
    update_mode,
):
    """A seed added after construction remains wrapper-only for LOGO."""
    del partition_columns
    fake_dataset, y, metadata = small_evaluation_data
    evaluation = _make_evaluation(
        evaluation_class,
        fake_dataset,
        tmp_path,
        cv_class=LeaveOneGroupOut,
        cv_kwargs={},
        groups=groups,
    )
    if update_mode == "mutate":
        evaluation.cv_kwargs["random_state"] = 17
    else:
        evaluation.cv_kwargs = {"random_state": 17}

    splitter = evaluation._create_splitter()
    folds = list(splitter.split(y, metadata))

    assert splitter.random_state == 17
    assert splitter.cv_kwargs == {}
    assert splitter._cv_kwargs == {}
    assert len(folds) == expected_folds
    _assert_held_out_groups_are_disjoint(folds, metadata, groups)


@pytest.mark.parametrize(
    "evaluation_class,groups,expected_cv_kwargs",
    [
        (ev.WithinSessionEvaluation, _group_run, {"n_splits": 2}),
        (ev.WithinSubjectEvaluation, _group_session, {"n_splits": 2}),
        (ev.CrossSessionEvaluation, _group_session, {"n_splits": 2}),
        (ev.CrossSubjectEvaluation, _group_subject, {"n_splits": 2, "shuffle": True}),
    ],
    ids=["within-session", "within-subject", "cross-session", "cross-subject"],
)
def test_evaluation_inner_settings_remain_public_on_splitter(
    tmp_path, small_evaluation_data, evaluation_class, groups, expected_cv_kwargs
):
    """Evaluation-routed non-wrapper settings remain in public cv_kwargs."""
    fake_dataset, _, _ = small_evaluation_data
    evaluation = _make_evaluation(
        evaluation_class,
        fake_dataset,
        tmp_path,
        cv_class=GroupKFold,
        cv_kwargs={"n_splits": 2, "shuffle": True, "random_state": 17},
        groups=groups,
    )

    splitter = evaluation._create_splitter()

    assert splitter.cv_kwargs == expected_cv_kwargs
    assert splitter._cv_kwargs["n_splits"] == 2


@pytest.mark.parametrize(
    "evaluation_class,groups,expected_folds",
    [
        (ev.WithinSessionEvaluation, _stable_partition_groups, 8),
        (ev.WithinSubjectEvaluation, _stable_partition_groups, 4),
    ],
    ids=["within-session", "within-subject"],
)
def test_variadic_cv_class_receives_within_defaults(
    tmp_path, small_evaluation_data, evaluation_class, groups, expected_folds
):
    """Within defaults reach real variadic group cross-validators."""
    fake_dataset, y, metadata = small_evaluation_data
    evaluation = _make_evaluation(
        evaluation_class,
        fake_dataset,
        tmp_path,
        cv_class=VariadicGroupKFold,
        cv_kwargs={"shuffle": False},
        groups=groups,
        n_splits=2,
    )
    folds = list(evaluation._create_splitter().split(y, metadata))
    assert len(folds) == expected_folds
    _assert_held_out_groups_are_disjoint(folds, metadata, groups)


def test_variadic_cv_class_supports_cross_session_shuffle(
    tmp_path, small_evaluation_data
):
    """Cross-session accepts real variadic CV shuffle and seed defaults."""
    fake_dataset, y, metadata = small_evaluation_data
    evaluation = _make_evaluation(
        ev.CrossSessionEvaluation,
        fake_dataset,
        tmp_path,
        cv_class=VariadicGroupKFold,
        cv_kwargs={"n_splits": 2, "shuffle": True},
        groups=_group_session,
        random_state=17,
    )
    folds = list(evaluation._create_splitter().split(y, metadata))
    assert len(folds) == 4
    _assert_held_out_groups_are_disjoint(folds, metadata, _group_session)


def test_variadic_custom_cv_receives_compatible_defaults(
    tmp_path, seed_sensitive_evaluation_data
):
    """Cross-subject preserves its already-supported variadic default path."""
    fake_dataset, y, metadata = seed_sensitive_evaluation_data

    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[fake_dataset],
        hdf5_path=tmp_path,
        n_splits=3,
        cv_class=VariadicGroupKFold,
        groups=_group_subject,
    )
    splitter = evaluation._create_splitter()
    folds = list(splitter.split(y, metadata))
    assert len(folds) == 3
    _assert_held_out_groups_are_disjoint(folds, metadata, _group_subject)


@pytest.mark.parametrize(
    "evaluation_class", [ev.WithinSessionEvaluation, ev.WithinSubjectEvaluation]
)
def test_explicit_random_state_is_not_silently_cleared(tmp_path, evaluation_class):
    """An explicit seed reaches existing shuffle=False validation."""
    evaluation = evaluation_class(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=tmp_path,
        random_state=42,
        cv_kwargs={"shuffle": False, "random_state": 17},
    )
    with pytest.raises(
        ValueError, match="random_state should be None when shuffle is False"
    ):
        evaluation._create_splitter()


def test_positional_only_cv_parameter_does_not_receive_implicit_keyword(
    tmp_path, seed_sensitive_evaluation_data
):
    """A positional-only n_splits name is not treated as keyword support."""
    fake_dataset, y, metadata = seed_sensitive_evaluation_data
    evaluation = _make_evaluation(
        ev.CrossSubjectEvaluation,
        fake_dataset,
        tmp_path,
        cv_class=PositionalOnlyGroupKFold,
        cv_kwargs={},
        groups=_group_subject,
        n_splits=3,
    )
    folds = list(evaluation._create_splitter().split(y, metadata))
    assert len(folds) == 2
    _assert_held_out_groups_are_disjoint(folds, metadata, _group_subject)


def test_cross_subject_evaluation_materializes_callable_test_fold(
    tmp_path, small_evaluation_data
):
    """Evaluation-level callable CV kwargs resolve against real metadata."""
    fake_dataset, y, metadata = small_evaluation_data
    evaluation = _make_evaluation(
        ev.CrossSubjectEvaluation,
        fake_dataset,
        tmp_path,
        cv_class=PredefinedSplit,
        cv_kwargs={"test_fold": _target_test_fold},
        groups=None,
    )
    folds = list(evaluation._create_splitter().split(y, metadata))
    assert len(folds) == 1
    train, test = folds[0]
    test_metadata = metadata.loc[test]
    assert set(test_metadata["subject"]) == {1}
    assert set(test_metadata["session"]) == {"0"}
    assert len(train) + len(test) == len(metadata)


class Test_CrossSubj(TestWithinSess):
    def setup_method(self):
        self.eval = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            save_model=True,
        )

    def test_compatible_dataset(self):
        # raise
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1)
        assert not self.eval.is_valid(dataset=ds)

        # do not raise
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2)
        assert self.eval.is_valid(dataset=ds)


class Test_CrossSess(TestWithinSess):
    def setup_method(self):
        self.eval = ev.CrossSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            save_model=True,
        )

    def test_compatible_dataset(self):
        ds = FakeDataset(["left_hand", "right_hand"], n_sessions=1)
        assert not self.eval.is_valid(ds)

        # do not raise
        ds = FakeDataset(["left_hand", "right_hand"], n_sessions=2)
        assert self.eval.is_valid(dataset=ds)

    def test_incompatibility_error_message(self):
        """Test that incompatibility error message is clear and informative."""
        ds = FakeDataset(["left_hand", "right_hand"], n_sessions=1)
        # Test that the error message includes the dataset code and reason
        with pytest.raises(AssertionError) as exc_info:
            list(self.eval.evaluate(ds, pipelines, None, None))
        error_msg = str(exc_info.value)
        assert "CrossSessionEvaluation" in error_msg
        assert "1 session" in error_msg
        assert "requires at least 2 sessions" in error_msg


class TestUtilEvaluation:
    def test_get_nchan(self):
        from moabb.evaluations.utils import _get_nchan

        assert _get_nchan(np.zeros((4, 3, 10))) == 3
        # Trials of different lengths, as given for recordings of different rates.
        trials = np.empty(2, dtype=object)
        trials[0], trials[1] = np.zeros((3, 10)), np.zeros((3, 20))
        assert _get_nchan(trials) == 3

    def test_save_model_cv(self):
        model = Dummy()
        save_path = "test_save_path"
        cv_index = 0

        save_model_cv(model, save_path, cv_index)

        # Assert that the saved model file exists
        assert os.path.isfile(os.path.join(save_path, "fitted_model_0.pkl"))

    def test_create_save_path(self):
        hdf5_path = "base_path"
        code = "evaluation_code"
        subject = 1
        session = "0"
        name = "evaluation_name"
        eval_type = "WithinSession"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        expected_path = os.path.join(
            hdf5_path, "Models_WithinSession", code, "1", "0", "evaluation_name"
        )
        assert save_path == expected_path

        grid_save_path = create_save_path(
            hdf5_path, code, subject, session, name, grid=True, eval_type=eval_type
        )

        expected_grid_path = os.path.join(
            hdf5_path, "GridSearch_WithinSession", code, "1", "0", "evaluation_name"
        )
        assert grid_save_path == expected_grid_path

    def test_create_save_path_is_namespaced_by_paradigm_and_suffix(self):
        save_path = create_save_path(
            "base_path",
            "evaluation_code",
            1,
            "0",
            "evaluation_name",
            eval_type="WithinSession",
            paradigm="MotorImagery",
            suffix="run_a",
        )

        expected_path = os.path.join(
            "base_path",
            "Models_WithinSession",
            "MotorImagery",
            "run_a",
            "evaluation_code",
            "1",
            "0",
            "evaluation_name",
        )
        assert save_path == expected_path

        other_run_path = create_save_path(
            "base_path",
            "evaluation_code",
            1,
            "0",
            "evaluation_name",
            eval_type="WithinSession",
            paradigm="SSVEP",
            suffix="run_a",
        )
        assert other_run_path != save_path

        other_suffix_path = create_save_path(
            "base_path",
            "evaluation_code",
            1,
            "0",
            "evaluation_name",
            eval_type="WithinSession",
            paradigm="MotorImagery",
            suffix="run_b",
        )
        assert other_suffix_path != save_path

        grid_save_path = create_save_path(
            "base_path",
            "evaluation_code",
            1,
            "0",
            "evaluation_name",
            grid=True,
            eval_type="WithinSession",
            paradigm="MotorImagery",
            suffix="run_a",
        )
        assert grid_save_path == os.path.join(
            "base_path",
            "GridSearch_WithinSession",
            "MotorImagery",
            "run_a",
            "evaluation_code",
            "1",
            "0",
            "evaluation_name",
        )

    def test_save_model_cv_with_pytorch_model(self):
        try:
            import torch
            from skorch import NeuralNetClassifier
        except ImportError:
            pytest.skip("skorch library not available")

        step = NeuralNetClassifier(module=torch.nn.Linear(10, 2))
        step.initialize()
        model = Pipeline([("step", step)])
        save_path = "."
        cv_index = 0
        save_model_cv(model, save_path, cv_index)

        # Assert that the saved model files exist
        assert os.path.isfile(os.path.join(save_path, "step_fitted_0_model.pkl"))
        assert os.path.isfile(os.path.join(save_path, "step_fitted_0_optim.pkl"))
        assert os.path.isfile(os.path.join(save_path, "step_fitted_0_history.json"))
        assert os.path.isfile(os.path.join(save_path, "step_fitted_0_criterion.pkl"))

    def test_save_model_cv_search_over_pytorch_pipeline(self, tmp_path):
        torch = pytest.importorskip("torch")
        skorch = pytest.importorskip("skorch")

        net = skorch.NeuralNetClassifier(
            module=torch.nn.Linear(10, 2),
            criterion=torch.nn.CrossEntropyLoss,
            max_epochs=1,
            train_split=None,
            verbose=0,
        )
        search = GridSearchCV(
            Pipeline([("scale", FunctionTransformer()), ("step", net)]),
            {"step__lr": [0.01, 0.1]},
            cv=2,
        )
        rng = np.random.default_rng(0)
        X = rng.standard_normal((40, 10)).astype(np.float32)
        y = np.tile([0, 1], 20).astype(np.int64)
        search.fit(X, y)

        save_model_cv(search, tmp_path, 0)

        # The best pipeline is saved like an unwrapped torch pipeline ...
        assert (tmp_path / "step_fitted_0_model.pkl").is_file()
        assert (tmp_path / "scale_fitted_0.pkl").is_file()
        assert not (tmp_path / "fitted_model_0.pkl").exists()
        # ... and the selected hyper-parameters are recorded.
        with open(tmp_path / "best_params_0.json") as file:
            assert json.load(file) == {"step__lr": search.best_params_["step__lr"]}

    def test_save_model_cv_search_over_sklearn_pipeline_unchanged(self, tmp_path):
        search = GridSearchCV(LDA(), {"solver": ["svd", "lsqr"]}, cv=2)
        rng = np.random.default_rng(0)
        search.fit(rng.standard_normal((40, 4)), np.tile([0, 1], 20))

        save_model_cv(search, tmp_path, 0)

        with open(tmp_path / "fitted_model_0.pkl", "rb") as file:
            assert isinstance(pickle.load(file), GridSearchCV)
        assert not (tmp_path / "best_params_0.json").exists()

    def test_create_save_path_with_cross_session_evaluation(self):
        hdf5_path = "base_path"
        code = "evaluation_code"
        subject = 1
        session = "0"
        name = "evaluation_name"
        eval_type = "CrossSession"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        expected_path = os.path.join(
            hdf5_path, "Models_CrossSession", code, "1", "evaluation_name"
        )
        assert save_path == expected_path

        grid_save_path = create_save_path(
            hdf5_path, code, subject, session, name, grid=True, eval_type=eval_type
        )

        expected_grid_path = os.path.join(
            hdf5_path, "GridSearch_CrossSession", code, "1", "evaluation_name"
        )
        assert grid_save_path == expected_grid_path

    def test_create_save_path_without_hdf5_path(self):
        hdf5_path = None
        code = "evaluation_code"
        subject = 1
        session = "0"
        name = "evaluation_name"
        eval_type = "WithinSession"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        assert save_path is None

    def test_save_model_cv_without_hdf5_path(self):
        model = DummyClassifier(kernel="rbf")
        save_path = None
        cv_index = 0

        # Assert that calling save_model_cv without a save_path does raise an IOError
        with pytest.raises(IOError):
            save_model_cv(model, save_path, cv_index)

    def test_create_save_path_with_cross_subject_evaluation(self):
        hdf5_path = "base_path"
        code = "evaluation_code"
        subject = "1"
        session = ""
        name = "evaluation_name"
        eval_type = "CrossSubject"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        expected_path = os.path.join(
            hdf5_path, "Models_CrossSubject", code, "1", "evaluation_name"
        )
        assert save_path == expected_path

        grid_save_path = create_save_path(
            hdf5_path, code, subject, session, name, grid=True, eval_type=eval_type
        )

        expected_grid_path = os.path.join(
            hdf5_path, "GridSearch_CrossSubject", code, "1", "evaluation_name"
        )
        assert grid_save_path == expected_grid_path

    def test_create_save_path_without_hdf5_path_or_session(self):
        hdf5_path = None
        code = "evaluation_code"
        subject = 1
        session = ""
        name = "evaluation_name"
        eval_type = "WithinSession"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        assert save_path is None

        grid_save_path = create_save_path(
            hdf5_path, code, subject, session, name, grid=True, eval_type=eval_type
        )

        assert grid_save_path is None

    def test_create_save_path_with_special_characters(self):
        hdf5_path = "base_path"
        code = "evaluation_code"
        subject = 1
        session = "0"
        name = "evalu@tion#name"
        eval_type = "WithinSession"
        save_path = create_save_path(
            hdf5_path, code, subject, session, name, eval_type=eval_type
        )

        expected_path = os.path.join(
            hdf5_path, "Models_WithinSession", code, "1", "0", "evalu@tion#name"
        )
        assert save_path == expected_path


@pytest.mark.parametrize("mode", ["scores", "save_model", "fit_metadata"])
def test_oas_grid_shares_only_fixed_covariances(tmp_path, monkeypatch, mode):
    from sklearn import config_context
    from sklearn.svm import SVC

    from moabb.paradigms import LeftRightImagery

    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=1, n_sessions=1, n_runs=1, seed=42
    )
    svc = SVC()
    if mode == "fit_metadata":
        with config_context(enable_metadata_routing=True):
            svc.set_fit_request(sample_weight="subject")
    model = make_pipeline(Covariances(estimator="oas"), CSP(nfilter=2), svc)
    grid = {"model": {"svc__C": [0.5, 1]}}
    options = {
        "paradigm": LeftRightImagery(),
        "datasets": [dataset],
        "hdf5_path": tmp_path,
        "n_splits": 2,
        "random_state": 42,
        "save_model": mode == "save_model",
    }
    sizes = []
    transform = Covariances.transform

    def record(self, X):
        sizes.append(len(X))
        return transform(self, X)

    monkeypatch.setattr(Covariances, "transform", record)
    scores = ev.WithinSessionEvaluation(**options).process({"model": model}, grid)
    if mode == "save_model":
        paths = list(tmp_path.rglob("fitted_model_*.pkl"))
        assert len(paths) == 2
        with paths[0].open("rb") as f:
            search = pickle.load(f)
        assert isinstance(search, GridSearchCV)
        assert isinstance(search.best_estimator_[0], Covariances)
        assert "mean_train_score" in search.cv_results_
    if mode == "scores":
        # Each of the two folds transforms its training and held-out epochs once.
        assert len(sizes) == 4
    else:
        assert len(sizes) > 4

    sizes.clear()
    cached = ev.WithinSessionEvaluation(**options).process({"model": model}, grid)
    pd.testing.assert_frame_equal(cached, scores, check_exact=True)
    assert sizes == []


def test_oas_grid_keeps_custom_steps_scorers_and_covariance_grids(tmp_path):
    from pyriemann.estimation import XdawnCovariances
    from sklearn.metrics import get_scorer
    from sklearn.svm import SVC

    from moabb.evaluations.base import _share_oas_grid_covariances

    fixed = make_pipeline(Covariances(estimator="oas"), CSP(), SVC())
    grid = {"svc__C": [1, 2]}
    for pipe, params, scoring in (
        (make_pipeline(XdawnCovariances(), CSP(), SVC()), grid, "roc_auc"),
        (make_pipeline(Covariances(estimator="scm"), CSP(), SVC()), grid, "accuracy"),
        (
            make_pipeline(
                Covariances(estimator="oas"), CSP(), SVC(), memory=str(tmp_path)
            ),
            grid,
            "accuracy",
        ),
        (fixed, {"covariances__estimator": ["oas", "scm"]}, "roc_auc"),
        (fixed, {"svc": [SVC()]}, "roc_auc"),
        (fixed, [grid], "roc_auc"),
        (fixed, grid, get_scorer("roc_auc")),
    ):
        search = GridSearchCV(pipe, params, scoring=scoring)
        assert _share_oas_grid_covariances(search) is search
        assert search.estimator is pipe


@pytest.mark.parametrize("spatial_name", ["csp", "tangentspace"])
def test_oas_grid_preserves_inner_scores_and_held_out_decisions(spatial_name):
    from pyriemann.tangentspace import TangentSpace
    from sklearn.base import clone
    from sklearn.svm import SVC

    from moabb.evaluations.base import _share_oas_grid_covariances

    X = np.random.default_rng(42).normal(size=(36, 4, 32))
    y = np.arange(len(X)) % 2
    spatial = CSP(nfilter=2) if spatial_name == "csp" else TangentSpace()
    pipe = make_pipeline(Covariances(estimator="oas"), spatial, SVC())
    original = GridSearchCV(
        pipe, {"svc__C": [0.1, 1]}, cv=3, scoring="roc_auc", return_train_score=True
    )
    shared = _share_oas_grid_covariances(clone(original))
    original.fit(X[:24], y[:24])
    shared.fit(X[:24], y[:24])
    search = shared[-1]
    assert original.best_params_ == search.best_params_
    for key in original.cv_results_:
        if key.endswith("_score"):
            np.testing.assert_array_equal(
                original.cv_results_[key], search.cv_results_[key]
            )
    np.testing.assert_array_equal(
        original.decision_function(X[24:]), shared.decision_function(X[24:])
    )


class TestBatchNotYetComputed:
    """Tests for Results.batch_not_yet_computed()."""

    def test_matches_per_subject_not_yet_computed(self, tmp_path):
        """batch_not_yet_computed() matches per-subject not_yet_computed()."""
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "batch_test"),
        )
        process_pipeline = evaluation.paradigm.make_process_pipelines(dataset)[0]

        # Check via batch
        batch_result = evaluation.results.batch_not_yet_computed(
            pipelines, dataset, dataset.subject_list, process_pipeline
        )

        # Check per subject
        for subject in dataset.subject_list:
            per_subj = evaluation.results.not_yet_computed(
                pipelines, dataset, subject, process_pipeline
            )
            if per_subj:
                assert subject in batch_result
                assert set(per_subj.keys()) == set(batch_result[subject].keys())
            else:
                assert subject not in batch_result

    def test_after_computation(self, tmp_path):
        """batch_not_yet_computed returns empty after results are computed."""
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "batch_test"),
        )
        process_pipeline = evaluation.paradigm.make_process_pipelines(dataset)[0]

        # Run evaluation to populate results
        for res in evaluation.evaluate(
            dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
        ):
            evaluation.push_result(res, pipelines, process_pipeline)

        # Now batch_not_yet_computed should return empty
        batch_result = evaluation.results.batch_not_yet_computed(
            pipelines, dataset, dataset.subject_list, process_pipeline
        )
        assert batch_result == {}

    def test_batch_or_cache_returns_cached_df_when_complete(self, tmp_path):
        """Atomic helper returns cached dataframe when no work remains."""
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "batch_test"),
        )
        process_pipeline = evaluation.paradigm.make_process_pipelines(dataset)[0]

        for res in evaluation.evaluate(
            dataset, pipelines, param_grid=None, process_pipeline=process_pipeline
        ):
            evaluation.push_result(res, pipelines, process_pipeline)

        work_plan, cached_df = evaluation.results.batch_not_yet_computed_or_cached_df(
            pipelines, dataset, dataset.subject_list, process_pipeline
        )
        assert work_plan == {}
        assert cached_df is not None
        assert not cached_df.empty


class TestParallelProcess:
    """Tests for the flattened parallel process() approach."""

    @pytest.mark.parametrize("legacy", [False, True])
    def test_saved_results_respect_selected_subjects(self, tmp_path, legacy):
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, subjects=[1, 2])
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path)
        )
        pipes = {"dummy": Dummy(strategy="most_frequent")}
        process = evaluation._process_legacy if legacy else evaluation.process
        initial = process(pipes, None, None)
        expected = initial[initial.subject == "2"].reset_index(drop=True)

        ds.subject_list = [2, 3]
        partial = process(pipes, None, None)
        assert set(partial.subject) == {"2", "3"}
        ds.subject_list = [2]
        complete = process(pipes, None, None)
        pd.testing.assert_frame_equal(complete, expected)
        ds.subject_list = []
        assert process(pipes, None, None).empty
        assert set(evaluation.get_results().subject) == {"1", "2", "3"}

    @pytest.mark.parametrize(
        "changed",
        [
            {"scorer": "accuracy"},
            {"n_splits": 3},
            {"random_state": 2},
            {"cv_kwargs": {"shuffle": False}},
            {"cs_mode": "train_trialwise"},
        ],
    )
    def test_saved_scores_follow_evaluation_settings(
        self, tmp_path, changed, monkeypatch
    ):
        from unittest.mock import Mock

        ds = FakeDataset(
            ["left_hand", "right_hand"],
            n_subjects=2,
            n_sessions=1,
            n_runs=1,
            n_events=61,
            seed=7,
        )
        cls = (
            ev.CrossSubjectEvaluation
            if "cs_mode" in changed
            else ev.WithinSessionEvaluation
        )
        pipes = {"dummy": Dummy(strategy="prior")}
        loads = Mock(wraps=ds.get_data)
        monkeypatch.setattr(ds, "get_data", loads)

        def run(scorer="roc_auc", random_state=1, **options):
            evaluation = cls(
                paradigm=FakeImageryParadigm(scorer=scorer),
                datasets=[ds],
                hdf5_path=tmp_path,
                random_state=random_state,
                **options,
            )
            scores = evaluation.process(pipes)
            pd.testing.assert_frame_equal(evaluation.get_results(), scores)
            return scores

        original = run()
        updated = run(**changed)
        if "scorer" in changed:
            assert not original.score.equals(updated.score)
        assert loads.call_count == 2
        pd.testing.assert_frame_equal(run(), original)
        pd.testing.assert_frame_equal(run(**changed), updated)
        assert loads.call_count == 2

    @pytest.mark.parametrize("cross_subject", [True, False])
    def test_saved_scores_follow_data_selection(self, tmp_path, cross_subject):
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=7)
        cls = ev.CrossSubjectEvaluation if cross_subject else ev.WithinSessionEvaluation
        evaluation = cls(
            paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=tmp_path
        )
        pipes = {"dummy": Dummy(strategy="prior")}
        original = evaluation.process(pipes)
        if cross_subject:
            ds.subject_list = [1, 2]
        else:
            ds._selected_sessions = [0]
        selected = evaluation.process(pipes)
        if cross_subject:
            assert set(selected.subject) == {"1", "2"}
            assert selected.samples.max() < original.samples.min()
        else:
            assert set(selected.session) == {"0"}
        pd.testing.assert_frame_equal(evaluation.process(pipes), selected)

    def test_saved_scores_follow_each_pipelines_grid(self, tmp_path):
        import h5py

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1, seed=7)
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[ds],
            hdf5_path=tmp_path,
            random_state=1,
        )
        pipes = {
            "fixed": Dummy(strategy="prior"),
            "tuned": Dummy(strategy="most_frequent"),
        }
        original = evaluation.process(pipes)
        for strategy in ("prior", "most_frequent"):
            grid = {"tuned": {"strategy": [strategy]}}
            tuned = evaluation.process(pipes, grid)
            assert len(tuned) == len(evaluation.get_results()) == 2
            pd.testing.assert_frame_equal(evaluation.process(pipes, grid), tuned)
        pd.testing.assert_frame_equal(evaluation.process(pipes), original)

        with h5py.File(evaluation.results.filepath) as f:
            assert sorted(group.attrs["name"] for group in f.values()) == [
                "fixed",
                "tuned",
                "tuned",
                "tuned",
            ]

    def test_legacy_scores_remain_readable_but_are_not_reused(self, tmp_path):
        import h5py

        from moabb.analysis import Results

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1, seed=7)
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=tmp_path
        )
        pipes = {"dummy": Dummy(strategy="prior")}
        process = evaluation.paradigm.make_process_pipelines(ds)[0]
        legacy = Results(type(evaluation), type(evaluation.paradigm), hdf5_path=tmp_path)
        evaluation.process(pipes)
        with h5py.File(legacy.filepath, "r+") as f:
            f.move(next(iter(f)), get_pipeline_digest(process, pipes["dummy"]))
        assert len(evaluation.process(pipes)) == len(evaluation.get_results()) == 1
        assert len(legacy.to_dataframe()) == 2

    def test_within_session_process_structure(self, tmp_path):
        """WithinSession process() returns correct number of results."""
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(pipelines)
        # 2 subjects × 2 sessions = 4 results
        assert len(results) == 4
        assert "score" in results.columns

    def test_cross_session_process_structure(self, tmp_path):
        """CrossSession process() returns correct number of results."""
        evaluation = ev.CrossSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(pipelines)
        # 2 subjects × 2 sessions (leave-one-out) = 4 results
        assert len(results) == 4

    def test_within_subject_process_structure(self, tmp_path):
        """WithinSubject process() returns correct number of results."""
        evaluation = ev.WithinSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(pipelines)
        # 2 subjects × 2 sessions = 4 results
        assert len(results) == 4
        assert "score" in results.columns

    def test_cross_subject_process_structure(self, tmp_path):
        """CrossSubject process() returns correct number of results."""
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(pipelines)
        # 2 subjects × 2 sessions = 4 results
        assert len(results) == 4

    def test_process_keeps_rows_of_each_dataset_once(self, tmp_path):
        """Datasets sharing a pipeline digest do not duplicate their results."""
        # Same parameters except the channels: same process pipeline digest.
        datasets = [
            FakeDataset(
                ["left_hand", "right_hand"], channels=channels, n_subjects=2, seed=3
            )
            for channels in (("C3", "Cz", "C4"), ("C3", "Cz", "C4", "Pz"))
        ]
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=datasets,
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(
            {"C": make_pipeline(Covariances("oas"), CSP(2), LDA())}
        )
        # 2 datasets x 2 subjects x 2 sessions = 8 results, each once
        keys = ["dataset", "subject", "session", "pipeline"]
        assert len(results) == 8
        assert not results.duplicated(keys).any()

    def test_cross_subject_multisubject_fold_preserves_provenance(self, tmp_path):
        """A fold holding out multiple subjects is scored per subject/session."""
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=23)
        paradigm = FakeImageryParadigm()
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            n_splits=2,
            overwrite=True,
            hdf5_path=str(tmp_path / "cross_subject_multisubject"),
            save_model=True,
        )

        results = evaluation.process(pipelines)

        assert len(results) == 8
        assert set(results["subject"]) == {str(subject) for subject in ds.subject_list}
        assert (results.groupby(["subject", "session"], observed=True).size() == 1).all()

        _, _, metadata = paradigm.get_data(ds)
        metadata = metadata.copy()
        metadata["subject"] = metadata["subject"].astype(str)
        expected_sizes = metadata.groupby(["subject", "session"], observed=True).size()
        actual_sizes = results.set_index(["subject", "session"])["samples_test"]
        actual_sizes = actual_sizes.reindex(expected_sizes.index)
        np.testing.assert_array_equal(actual_sizes.to_numpy(), expected_sizes.to_numpy())

        for subject in ds.subject_list:
            model_dir = (
                tmp_path
                / "cross_subject_multisubject"
                / "Models_CrossSubject"
                / type(paradigm).__name__
                / ds.code
                / str(subject)
                / "C"
            )
            assert list(model_dir.glob("fitted_model_*.pkl"))

    def test_cross_subject_multisubject_fold_respects_partial_work_plan(self, tmp_path):
        """A cached first subject must not suppress work for another held-out subject."""
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=42)
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[ds],
            hdf5_path=str(tmp_path / "cross_subject_partial_cache"),
            n_splits=2,
        )
        metadata = pd.DataFrame(
            {"subject": np.repeat([1, 2, 3, 4], 2), "session": ["0", "1"] * 4}
        )
        y = np.array([0, 1] * 4)
        splitter = evaluation._create_splitter()
        folds = list(splitter.split(y, metadata))
        held_out = list(pd.unique(metadata.iloc[folds[0][1]]["subject"]))
        assert len(held_out) == 2

        target_subject = held_out[1]
        pipeline = Dummy(strategy="most_frequent")
        work_plan = {target_subject: {"dummy": pipeline}}
        tasks = evaluation._build_task_list(
            ds,
            None,
            y,
            metadata,
            evaluation._create_splitter(),
            work_plan,
            {"dummy": pipeline},
            None,
        )

        assert len(tasks) == 1
        assert tasks[0]["subject"] == target_subject
        assert tasks[0]["score_subjects"] == [target_subject]
        assert target_subject in set(metadata.iloc[tasks[0]["test_idx"]]["subject"])

    def test_cross_subject_partial_cache_fits_remaining_fold_once(self, tmp_path):
        """A partially cached grouped fold is fitted once for the missing subject."""

        class CountingDummy(Dummy):
            fit_calls = 0

            def fit(self, X, y, sample_weight=None):
                type(self).fit_calls += 1
                return super().fit(X, y, sample_weight=sample_weight)

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=42)
        paradigm = FakeImageryParadigm()
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            hdf5_path=str(tmp_path / "cross_subject_cached_fold"),
            n_splits=2,
        )
        pipeline = CountingDummy(strategy="most_frequent")
        pipeline_dict = {"counting": pipeline}

        X, y, metadata = paradigm.get_data(ds)
        folds = list(evaluation._create_splitter().split(y, metadata))
        held_out_by_fold = [
            list(pd.unique(metadata.iloc[test_idx]["subject"])) for _, test_idx in folds
        ]
        assert all(len(subjects) == 2 for subjects in held_out_by_fold)

        cached_target = held_out_by_fold[0][0]
        missing_target = held_out_by_fold[0][1]
        cached_subjects = [cached_target, *held_out_by_fold[1]]

        process_pipeline = paradigm.make_process_pipelines(ds)[0]
        for cached_subject in cached_subjects:
            cached_result = {
                "score": 0.0,
                "time": 0.0,
                "dataset": ds,
                "subject": cached_subject,
                "session": "cached",
                "n_samples": 1,
                "n_channels": X.shape[1],
                "carbon_emission": 0.0,
            }
            evaluation.results.add(
                {"counting": cached_result},
                pipelines=pipeline_dict,
                process_pipeline=process_pipeline,
            )

        before = evaluation.results.to_dataframe(
            pipelines=pipeline_dict, process_pipeline=process_pipeline
        )
        before_counts = before.groupby("subject", observed=True).size().to_dict()

        CountingDummy.fit_calls = 0
        after = evaluation.process(pipeline_dict)

        assert CountingDummy.fit_calls == 1
        after_counts = after.groupby("subject", observed=True).size().to_dict()
        increased_subjects = {
            subject
            for subject, count in after_counts.items()
            if count > before_counts.get(subject, 0)
        }
        assert increased_subjects == {str(missing_target)}
        assert after_counts[str(cached_target)] == before_counts[str(cached_target)]
        assert after_counts[str(missing_target)] == ds.n_sessions

    def test_partial_and_complete_hits_return_selected_legacy_schema(self, tmp_path):
        import h5py

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, seed=42)
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path)
        )
        pipes = {"dummy": Dummy(strategy="most_frequent")}
        ds.subject_list = [1]
        evaluation.process(pipes)
        with h5py.File(evaluation.results.filepath, "r+") as f:
            group = next(iter(f.values()))
            group.copy(ds.code, "unrelated")
            other = group["unrelated"]
            cols = list(other.attrs["columns"])
            cols[0] = "other_score"
            other.attrs.modify("columns", cols)
            target = group[ds.code]
            # Old files stored only score, time and samples.
            data = target["data"][:, :3]
            del target["data"]
            target.create_dataset("data", data=data, maxshape=(None, 3))
            del target.attrs["columns"]
            target.attrs["columns"] = ["score", "time", "samples"]

        ds.subject_list = [1, 2]
        partial = evaluation.process(pipes)
        complete = evaluation.process(pipes)
        pd.testing.assert_frame_equal(partial, complete)
        assert set(partial["subject"]) == {"1", "2"}
        assert partial[["samples_test", "n_classes"]].isna().all().all()
        assert "other_score" not in partial
        assert "other_score" in evaluation.get_results()

    def test_custom_results_export_receives_all_datasets(self, tmp_path):
        import h5py

        from moabb.analysis import Results

        class CustomResults(Results):
            def batch_not_yet_computed_or_cached_df(self, pipelines, *args):
                assert pipelines is pipes
                pipelines.setdefault("dummy", Dummy(strategy="most_frequent"))
                return super().batch_not_yet_computed_or_cached_df(pipelines, *args)

            def add(self, results, pipelines, process_pipeline):
                assert pipelines is pipes
                return super().add(results, pipelines, process_pipeline)

            def to_dataframe(self, pipelines=None, process_pipeline=None):
                assert pipelines is pipes
                df = super().to_dataframe(pipelines, process_pipeline)
                return df.assign(exported_datasets=df["dataset"].nunique())

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, seed=42)
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path)
        )
        evaluation.results = CustomResults(
            type(evaluation), type(evaluation.paradigm), hdf5_path=str(tmp_path)
        )
        pipes = {}
        ds.subject_list = [1]
        fresh = evaluation.process(pipes)
        assert fresh["exported_datasets"].eq(1).all()
        with h5py.File(evaluation.results.filepath, "r+") as f:
            group = next(iter(f.values()))
            group.copy(ds.code, "unrelated")
        ds.subject_list = [1, 2]
        partial = evaluation.process(pipes)
        assert set(partial["dataset"]) == {ds.code}
        assert set(partial["subject"]) == {"1", "2"}
        assert partial["exported_datasets"].eq(2).all()

    def test_replaced_export_and_evaluation_write_receive_original_pipelines(
        self, tmp_path, monkeypatch
    ):
        from moabb.analysis import Results

        original_export = Results.to_dataframe

        def export(store, pipelines=None, process_pipeline=None):
            assert pipelines is pipes
            return original_export(store, pipelines, process_pipeline).assign(custom=True)

        class CustomEvaluation(ev.WithinSessionEvaluation):
            def _push_results_batch(self, results, pipelines, process_pipeline):
                assert pipelines is pipes
                return super()._push_results_batch(results, pipelines, process_pipeline)

        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1, seed=42)
        pipes = {"dummy": Dummy(strategy="prior")}
        for evaluation_class in (CustomEvaluation, ev.WithinSessionEvaluation):
            evaluation = evaluation_class(
                paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path)
            )
            if evaluation_class is ev.WithinSessionEvaluation:
                monkeypatch.setattr(Results, "to_dataframe", export)
            result = evaluation.process(pipes)
            assert len(result) == ds.n_sessions
        assert result["custom"].all()

    def test_learning_curve_parallel(self, tmp_path):
        """LearningCurve evaluation via parallel process()."""
        evaluation = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            cv_class=LearningCurveSplitter,
            cv_kwargs={
                "data_size": {"policy": "ratio", "value": np.array([0.2, 0.5])},
                "n_perms": np.array([2, 2]),
            },
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        results = evaluation.process(pipelines)
        assert len(results) > 0
        assert "permutation" in results.columns
        assert "data_size" in results.columns

    @pytest.mark.parametrize(
        "cached",
        [
            pd.DataFrame(),
            pd.DataFrame({"dataset": [dataset.code], "subject": ["9"]}),
            pd.DataFrame({"dataset": pd.Series([pd.NA], dtype="string"), "subject": [1]}),
        ],
    )
    def test_process_recovers_from_empty_cached_dataframe(
        self, tmp_path, monkeypatch, cached
    ):
        """Recompute when a complete cache has no rows for the requested cohort."""
        evaluation = ev.CrossSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel_test"),
        )
        original = evaluation.results.batch_not_yet_computed_or_cached_df
        state = {"calls": 0}

        def fake_batch_or_cache(*args, **kwargs):
            state["calls"] += 1
            if state["calls"] == 1:
                return {}, cached
            return original(*args, **kwargs)

        monkeypatch.setattr(
            evaluation.results, "batch_not_yet_computed_or_cached_df", fake_batch_or_cache
        )

        results = evaluation.process(pipelines)
        assert len(results) == 4

    def test_process_warns_on_legacy_fallback(self, tmp_path):
        """Legacy fallback path emits a deprecation warning."""
        evaluation = LegacyOnlyEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            overwrite=True,
            hdf5_path=str(tmp_path / "legacy_warning"),
        )

        with pytest.warns(FutureWarning, match="deprecated"):
            results = evaluation.process(pipelines)
        assert len(results) == len(dataset.subject_list)

    def test_within_session_dataset_order_deterministic(self, tmp_path):
        """Fixed random_state should give same scores regardless dataset order."""
        ds1 = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_runs=2, seed=12)
        ds2 = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_runs=3, seed=12)

        eval_ab = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[ds1, ds2],
            random_state=42,
            overwrite=True,
            hdf5_path=str(tmp_path / "order_ab"),
        )
        results_ab = eval_ab.process(pipelines)

        eval_ba = ev.WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[ds2, ds1],
            random_state=42,
            overwrite=True,
            hdf5_path=str(tmp_path / "order_ba"),
        )
        results_ba = eval_ba.process(pipelines)

        keys = ["dataset", "subject", "session", "pipeline"]
        left = (
            results_ab[keys + ["score"]]
            .drop_duplicates(subset=keys, keep="first")
            .rename(columns={"score": "score_ab"})
        )
        right = (
            results_ba[keys + ["score"]]
            .drop_duplicates(subset=keys, keep="first")
            .rename(columns={"score": "score_ba"})
        )

        merged = left.merge(right, on=keys, how="inner").sort_values(keys)
        assert len(merged) == len(left) == len(right)
        np.testing.assert_allclose(
            merged["score_ab"].to_numpy(), merged["score_ba"].to_numpy(), rtol=0, atol=0
        )


class TestParallelLegacyEquivalence:
    """Tests verifying parallel process() produces same results as legacy."""

    def _compare_parallel_vs_legacy(self, eval_class, tmp_path, **kwargs):
        """Helper to compare parallel vs legacy results."""
        paradigm = FakeImageryParadigm()
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, seed=12)

        # Run parallel path
        eval_parallel = eval_class(
            paradigm=paradigm,
            datasets=[ds],
            random_state=42,
            overwrite=True,
            hdf5_path=str(tmp_path / "parallel"),
            **kwargs,
        )
        results_parallel = eval_parallel.process(pipelines)

        # Run legacy path
        eval_legacy = eval_class(
            paradigm=paradigm,
            datasets=[ds],
            random_state=42,
            overwrite=True,
            hdf5_path=str(tmp_path / "legacy"),
            **kwargs,
        )
        results_legacy = eval_legacy._process_legacy(
            pipelines, param_grid=None, postprocess_pipeline=None
        )

        # Compare
        keys = ["subject", "session", "pipeline"]
        left = (
            results_parallel[keys + ["score"]]
            .sort_values(keys)
            .reset_index(drop=True)
            .rename(columns={"score": "score_parallel"})
        )
        right = (
            results_legacy[keys + ["score"]]
            .sort_values(keys)
            .reset_index(drop=True)
            .rename(columns={"score": "score_legacy"})
        )

        assert len(left) == len(right), (
            f"Different number of results: parallel={len(left)}, legacy={len(right)}"
        )
        merged = left.merge(right, on=keys, how="inner")
        assert len(merged) == len(left), (
            "Not all rows matched between parallel and legacy"
        )
        np.testing.assert_allclose(
            merged["score_parallel"].to_numpy(),
            merged["score_legacy"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_within_session_equivalence(self, tmp_path):
        """WithinSession parallel matches legacy scores."""
        self._compare_parallel_vs_legacy(ev.WithinSessionEvaluation, tmp_path)

    def test_cross_session_equivalence(self, tmp_path):
        """CrossSession parallel matches legacy scores."""
        self._compare_parallel_vs_legacy(ev.CrossSessionEvaluation, tmp_path)

    def test_cross_session_multisession_fold_equivalence(self, tmp_path):
        """Custom folds spanning sessions keep per-session result provenance."""
        paradigm = FakeImageryParadigm()
        ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=4, seed=12)
        kwargs = {"cv_class": GroupKFold, "cv_kwargs": {"n_splits": 2}, "overwrite": True}

        eval_parallel = ev.CrossSessionEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            hdf5_path=str(tmp_path / "parallel_multisession"),
            **kwargs,
        )
        results_parallel = eval_parallel.process(pipelines)

        eval_legacy = ev.CrossSessionEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            hdf5_path=str(tmp_path / "legacy_multisession"),
            **kwargs,
        )
        results_legacy = eval_legacy._process_legacy(
            pipelines, param_grid=None, postprocess_pipeline=None
        )

        keys = ["subject", "session", "pipeline"]
        left = results_parallel[keys + ["score"]].sort_values(keys).reset_index(drop=True)
        right = results_legacy[keys + ["score"]].sort_values(keys).reset_index(drop=True)

        assert len(left) == len(right) == 8
        assert left[keys].equals(right[keys])
        assert set(left["session"]) == {"0", "1", "2", "3"}
        np.testing.assert_allclose(
            left["score"].to_numpy(), right["score"].to_numpy(), rtol=1e-10, atol=1e-10
        )

    def test_cross_subject_equivalence(self, tmp_path):
        """CrossSubject parallel matches legacy scores."""
        self._compare_parallel_vs_legacy(ev.CrossSubjectEvaluation, tmp_path)

    def test_within_subject_equivalence(self, tmp_path):
        """WithinSubject parallel matches legacy scores."""
        self._compare_parallel_vs_legacy(ev.WithinSubjectEvaluation, tmp_path)


class UnscorableClassifier(sklearn.base.ClassifierMixin, sklearn.base.BaseEstimator):
    """Classifier that fits but raises ``ValueError`` when asked to predict."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        raise ValueError("no prediction available")


class UnfittableClassifier(sklearn.base.ClassifierMixin, sklearn.base.BaseEstimator):
    """Classifier that raises when fitted."""

    def fit(self, X, y):
        raise RuntimeError("cannot be fitted")

    def predict(self, X):
        return np.zeros(len(X))


@pytest.mark.parametrize("classifier", [UnscorableClassifier, UnfittableClassifier])
@pytest.mark.parametrize(
    "evaluation_class",
    [
        ev.WithinSessionEvaluation,
        ev.WithinSubjectEvaluation,
        ev.CrossSessionEvaluation,
        ev.CrossSubjectEvaluation,
    ],
)
def test_error_score_is_assigned_to_every_metric(
    tmp_path, evaluation_class, classifier, caplog
):
    """A fold that cannot be fitted or scored gets ``error_score`` for each metric."""
    evaluation = evaluation_class(
        paradigm=FakeImageryParadigm(scorer=["accuracy", "balanced_accuracy"]),
        datasets=[dataset],
        hdf5_path=tmp_path,
        error_score=0.0,
        save_model=True,
    )
    results = evaluation.process({"failing": make_pipeline(classifier())})

    assert len(results) == 4
    for column in ("score", "score_accuracy", "score_balanced_accuracy"):
        np.testing.assert_array_equal(results[column], 0.0)
    # a failed fit is logged, and its model is not saved
    fitted = classifier is UnscorableClassifier
    assert any(tmp_path.rglob("fitted_model_*.pkl")) == fitted
    assert ("cannot be fitted" in caplog.text) != fitted


def test_fit_error_is_raised_by_default(tmp_path):
    """Without ``error_score``, an error during fitting stops the evaluation."""
    evaluation = ev.WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(), datasets=[dataset], hdf5_path=tmp_path
    )
    with pytest.raises(RuntimeError, match="cannot be fitted"):
        evaluation.process({"failing": make_pipeline(UnfittableClassifier())})


class TestAggregateFoldResults:
    """Tests for _aggregate_fold_results score handling."""

    @staticmethod
    def _make_fold(subject, session, pipeline, score, extras=None, is_error=False):
        res = {
            "subject": subject,
            "session": session,
            "pipeline": pipeline,
            "time": 1.0,
            "n_samples": 100,
            "n_samples_total": 200,
            "n_channels": 8,
            "dataset": "FakeDataset",
            "score": score,
            "is_error": is_error,
        }
        if extras:
            res.update(extras)
        return res

    @pytest.mark.parametrize("container", [list, tuple, set])
    def test_create_scorer_multi_metric_container(self, container):
        """List, tuple and set of metrics all give a per-metric score dict."""
        from sklearn.datasets import make_classification
        from sklearn.linear_model import LogisticRegression

        from moabb.evaluations.utils import _create_scorer

        X, y = make_classification(random_state=0)
        clf = LogisticRegression().fit(X, y)
        res = _create_scorer(clf, container(["accuracy", "roc_auc"]))(clf, X, y)
        assert set(res) == {"accuracy", "roc_auc"}
        assert all(np.isfinite(v) for v in res.values())

    def test_multi_metric_no_double_prefix(self):
        """Averaged multi-metric scores keep correct score_* key names."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(1, "0", "csp", 0.8, {"score_accuracy": 0.8, "score_f1": 0.7}),
            self._make_fold(
                1, "0", "csp", 0.9, {"score_accuracy": 0.9, "score_f1": 0.85}
            ),
        ]
        agg = BaseEvaluation._aggregate_fold_results(folds)
        assert len(agg) == 1
        res = agg[0]
        # Correct keys present
        assert "score" in res
        assert "score_accuracy" in res
        assert "score_f1" in res
        # No double-prefixed keys
        assert not any(k.startswith("score_score_") for k in res)
        np.testing.assert_almost_equal(res["score_accuracy"], 0.85)
        np.testing.assert_almost_equal(res["score_f1"], 0.775)

    def test_error_folds_included_in_average(self):
        """Error folds contribute their error_score to the average."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(1, "0", "csp", 0.9),
            self._make_fold(1, "0", "csp", 0.0, is_error=True),
        ]
        agg = BaseEvaluation._aggregate_fold_results(folds)
        assert len(agg) == 1
        # Average of 0.9 and 0.0 = 0.45, not 0.9 (old behavior dropped errors)
        np.testing.assert_almost_equal(agg[0]["score"], 0.45)

    def test_all_folds_errored_still_produces_result(self):
        """When every fold errors, the group still appears with error_score."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(1, "0", "csp", 0.0, is_error=True),
            self._make_fold(1, "0", "csp", 0.0, is_error=True),
        ]
        agg = BaseEvaluation._aggregate_fold_results(folds)
        # Should produce a result instead of silently dropping the group
        assert len(agg) == 1
        np.testing.assert_almost_equal(agg[0]["score"], 0.0)

    def test_error_folds_multi_metric_use_fallback(self):
        """Error folds use their score value as fallback for missing metrics."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(1, "0", "csp", 0.8, {"score_accuracy": 0.8, "score_f1": 0.7}),
            # Error fold only has "score", missing score_accuracy/score_f1
            self._make_fold(1, "0", "csp", 0.0, is_error=True),
        ]
        agg = BaseEvaluation._aggregate_fold_results(folds)
        assert len(agg) == 1
        res = agg[0]
        # score_accuracy: avg(0.8, 0.0) = 0.4 (error fold uses score=0.0)
        np.testing.assert_almost_equal(res["score_accuracy"], 0.4)
        # score_f1: avg(0.7, 0.0) = 0.35
        np.testing.assert_almost_equal(res["score_f1"], 0.35)

    def test_nan_metric_is_not_replaced_by_primary_score(self):
        """A metric that is undefined on one fold is averaged over the others."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(
                1, "0", "csp", 1.0, {"score_accuracy": 1.0, "score_roc_auc": 0.6}
            ),
            # e.g. ROC AUC on a test fold holding a single class
            self._make_fold(
                1, "0", "csp", 1.0, {"score_accuracy": 1.0, "score_roc_auc": np.nan}
            ),
        ]
        res = BaseEvaluation._aggregate_fold_results(folds)[0]
        np.testing.assert_almost_equal(res["score_accuracy"], 1.0)
        np.testing.assert_almost_equal(res["score_roc_auc"], 0.6)

    def test_error_only_batch_gets_score_columns_seen_elsewhere(self):
        """A batch of error folds still fills the score_* columns of the dataset.

        Results are saved per (pipeline, subject) batch (gh-419), so an
        error-only subject is aggregated alone; ``score_cols`` brings in the
        columns the other subjects produced, as one big aggregation would.
        """
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(2, "0", "csp", 0.0, is_error=True),
            self._make_fold(2, "0", "csp", 0.0, is_error=True),
        ]
        agg = BaseEvaluation._aggregate_fold_results(
            folds, score_cols=["score_accuracy", "score_f1"]
        )
        assert len(agg) == 1
        np.testing.assert_almost_equal(agg[0]["score_accuracy"], 0.0)
        np.testing.assert_almost_equal(agg[0]["score_f1"], 0.0)
        # Without score_cols the behaviour is unchanged.
        assert "score_f1" not in BaseEvaluation._aggregate_fold_results(folds)[0]

    def test_non_numeric_score_fold_does_not_abort(self):
        """A fold with a non-numeric score becomes NaN, not a fatal TypeError."""
        from moabb.evaluations.base import BaseEvaluation

        folds = [
            self._make_fold(1, "0", "csp", 0.7),
            # A degenerate/error fold may leave a non-numeric value in "score".
            self._make_fold(1, "0", "csp", "failed", is_error=True),
        ]
        agg = BaseEvaluation._aggregate_fold_results(folds)
        assert len(agg) == 1
        # Non-numeric fold is coerced to NaN and skipped by mean -> only 0.7 left.
        np.testing.assert_almost_equal(agg[0]["score"], 0.7)


# Transfer-learning calibration through the stock CrossSubjectEvaluation.
_TRANSFER_CAPTURE = []


class _TransferRecorder(sklearn.base.TransformerMixin, sklearn.base.BaseEstimator):
    """A target-aware step that records the transfer metadata it is routed."""

    def fit(self, X, y=None, subjects=None, X_target_unlabeled=None):
        _TRANSFER_CAPTURE.append(
            {
                "n_subjects": 0 if subjects is None else len(subjects),
                "n_target": 0 if X_target_unlabeled is None else len(X_target_unlabeled),
            }
        )
        return self

    def transform(self, X):
        return X


def test_cross_subject_calibration_routes_to_estimator():
    """calibration_size>0 routes subjects + the (raw) calibration slice to the
    steps that request it, via the unchanged CrossSubjectEvaluation."""
    from sklearn import config_context

    _TRANSFER_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        step = _TransferRecorder().set_fit_request(subjects=True, X_target_unlabeled=True)
    pipe = make_pipeline(Covariances("oas"), step, CSP(8), LDA())
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=9)

    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        cv_kwargs={"calibration_size": 0.5},
        overwrite=True,
        n_jobs=1,
        suffix="calibroute",
    )
    results = evaluation.process(pipelines=OrderedDict([("T", pipe)]))

    assert len(results) > 0
    assert _TRANSFER_CAPTURE, "transfer step was never fitted"
    assert all(c["n_subjects"] > 0 for c in _TRANSFER_CAPTURE)
    assert all(c["n_target"] > 0 for c in _TRANSFER_CAPTURE)


def test_cross_subject_calibration_leaves_plain_pipeline_unaffected():
    """A plain pipeline runs through calibration_size>0 unchanged (calib ignored)."""
    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=9)

    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        cv_kwargs={"calibration_size": 0.5},
        overwrite=True,
        n_jobs=1,
        suffix="calibplain",
    )
    results = evaluation.process(pipelines=OrderedDict([("P", pipe)]))
    assert len(results) > 0


def test_cross_subject_calibration_with_custom_cv():
    """cv_class is exposed (like WithinSession) and composes with calibration."""
    from sklearn import config_context
    from sklearn.model_selection import GroupShuffleSplit

    _TRANSFER_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        step = _TransferRecorder().set_fit_request(subjects=True, X_target_unlabeled=True)
    pipe = make_pipeline(Covariances("oas"), step, CSP(8), LDA())
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=5, n_sessions=2, seed=9)

    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        cv_class=GroupShuffleSplit,
        cv_kwargs={"calibration_size": 0.5, "n_splits": 2},
        random_state=0,
        overwrite=True,
        n_jobs=1,
        suffix="calibcv",
    )
    results = evaluation.process(pipelines=OrderedDict([("T", pipe)]))

    assert len(results) > 0
    assert _TRANSFER_CAPTURE, "transfer step was never fitted"
    assert all(c["n_subjects"] > 0 and c["n_target"] > 0 for c in _TRANSFER_CAPTURE)


# ---------------------------------------------------------------------------
# CrossSubjectMode presets and the trialwise scoring guarantee.
# ---------------------------------------------------------------------------


class _PredictSpy(sklearn.base.ClassifierMixin, sklearn.base.BaseEstimator):
    """Records the batch size of every predict/score call."""

    def __init__(self):
        self.calls = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        self.calls.append(("predict", len(X)))
        return np.zeros(len(X), dtype=int)

    def score(self, X, y):
        self.calls.append(("score", len(X)))
        return 1.0


def test_trialwise_score_predicts_one_trial_at_a_time():
    """FrozenEstimator + LeaveOneOut isolates every target prediction."""
    from moabb.evaluations.base import _score_trialwise

    X = np.random.RandomState(0).randn(8, 3)
    y = np.array([0, 1] * 4)

    spy = _PredictSpy().fit(X, y)
    score = _score_trialwise(spy, X, y, "accuracy")

    assert score == {"score": 0.5}
    assert spy.calls, "the frozen estimator was never called"
    assert {n for _, n in spy.calls} == {1}


def test_trialwise_score_refuses_passthrough_scoring():
    """scoring=None must not silently call the estimator on the whole block.

    ``check_scoring(estimator, scoring=None)`` returns a passthrough scorer that
    calls ``estimator.score(X, y)``. If that is delegated to the frozen
    estimator, the whole target test block goes through in one call and the
    trialwise guarantee is void.
    """
    from moabb.evaluations.base import _score_trialwise

    X = np.random.RandomState(0).randn(8, 3)
    y = np.array([0, 1] * 4)

    spy = _PredictSpy().fit(X, y)
    with pytest.raises(TypeError, match="Trialwise scoring supports"):
        _score_trialwise(spy, X, y, None)
    assert spy.calls == []


def test_trialwise_score_supports_probability_scorers():
    """The official CV recipe also supports metrics such as ROC AUC."""
    from moabb.evaluations.base import _score_trialwise

    X = np.random.RandomState(0).randn(8, 3)
    y = np.array([0, 1] * 4)

    score = _score_trialwise(LDA().fit(X, y), X, y, "roc_auc")
    assert 0.0 <= score["score"] <= 1.0


@pytest.mark.parametrize(
    "mode,calibration_size,calibration_labeled,trialwise",
    [
        ("TRAIN", 0.0, False, False),
        ("TRAIN_TRIALWISE", 0.0, False, True),
        ("TRAIN_AND_TARGET_UNLABELED_20P", 0.2, False, False),
        ("TRAIN_AND_TARGET_UNLABELED_50P", 0.5, False, False),
        ("TRAIN_AND_TARGET_UNLABELED_FULL", 1.0, False, False),
        ("TRAIN_AND_TARGET_LABELED_20P", 0.2, True, False),
        ("TRAIN_AND_TARGET_LABELED_50P", 0.5, True, False),
    ],
)
def test_cs_mode_resolves_to_splitter_kwargs(
    mode, calibration_size, calibration_labeled, trialwise
):
    """Every CrossSubjectMode maps to the documented calibration settings."""
    from moabb.evaluations import CrossSubjectMode

    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path="res_test",
        cs_mode=getattr(CrossSubjectMode, mode),
    )
    try:
        splitter = evaluation._create_splitter()
        assert splitter.calibration_size == calibration_size
        assert splitter.calibration_labeled is calibration_labeled
        assert evaluation.trialwise is trialwise
        # A plain string is accepted and normalised to the enum member.
        by_value = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            cs_mode=getattr(CrossSubjectMode, mode).value,
        )
        assert by_value.cs_mode is getattr(CrossSubjectMode, mode)
    finally:
        if os.path.isfile(evaluation.results.filepath):
            os.remove(evaluation.results.filepath)


def test_cs_mode_rejects_manual_calibration_kwargs():
    """cs_mode and manual calibration kwargs are mutually exclusive."""
    from moabb.evaluations import CrossSubjectMode

    with pytest.raises(ValueError, match="not both"):
        ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            cs_mode=CrossSubjectMode.TRAIN_AND_TARGET_UNLABELED_20P,
            cv_kwargs={"calibration_size": 0.5},
        )


def test_cs_mode_rejects_labeled_calibration_above_half():
    """calibration_labeled=True is capped at calibration_size <= 0.5."""
    with pytest.raises(ValueError, match="calibration_labeled"):
        ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[dataset],
            hdf5_path="res_test",
            cv_kwargs={"calibration_size": 1.0, "calibration_labeled": True},
        )


def test_cs_mode_trialwise_runs_end_to_end():
    """TRAIN_TRIALWISE uses frozen leave-one-out predictions and still reports
    per-session rows, matching the blockwise TRAIN baseline."""
    from moabb.evaluations import CrossSubjectMode

    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=9)

    scores = {}
    for mode, suffix in [
        (CrossSubjectMode.TRAIN, "csmodetrain"),
        (CrossSubjectMode.TRAIN_TRIALWISE, "csmodetrialwise"),
    ]:
        evaluation = ev.CrossSubjectEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[ds],
            cs_mode=mode,
            overwrite=True,
            n_jobs=1,
            suffix=suffix,
        )
        results = evaluation.process(pipelines=OrderedDict([("P", pipe)]))
        scores[mode] = results

    assert len(scores[CrossSubjectMode.TRAIN_TRIALWISE]) == len(
        scores[CrossSubjectMode.TRAIN]
    )
    # Trialwise vs blockwise only changes the batching, not the predictions,
    # for a pipeline that treats trials independently.
    np.testing.assert_allclose(
        scores[CrossSubjectMode.TRAIN_TRIALWISE]["score"].to_numpy(),
        scores[CrossSubjectMode.TRAIN]["score"].to_numpy(),
    )


@pytest.mark.parametrize(
    "name", ["SSVEP_CCA", "SSVEP_TRCA", "SSVEP_MsetCCA", "SSVEP_itCCA", "SSVEP_eCCA"]
)
def test_pipeline_requires_epochs_for_epochs_classifiers(name):
    clf = getattr(classification, name)()
    assert _pipeline_requires_epochs(clf)
    assert _pipeline_requires_epochs(make_pipeline(clf))


def test_pipeline_requires_epochs_false_for_array_pipeline():
    assert not _pipeline_requires_epochs(make_pipeline(Covariances("oas"), CSP(8), LDA()))
    assert not _pipeline_requires_epochs(Dummy())


@pytest.mark.parametrize(
    "clf",
    [
        classification.SSVEP_itCCA(),
        # The fake epochs name their events "1", "2", "3", so the frequencies
        # of the encoded labels have to be given explicitly.
        classification.SSVEP_eCCA(freq_map={0: 13.0, 1: 17.0, 2: 21.0}),
    ],
    ids=["itCCA", "eCCA"],
)
def test_within_session_passes_epochs(clf, tmp_path):
    ds = FakeDataset(
        event_list=("13", "17", "21"),
        n_sessions=1,
        n_runs=1,
        n_subjects=1,
        paradigm="ssvep",
        sfreq=256,
        seed=12,
    )
    evaluation = ev.WithinSessionEvaluation(
        paradigm=SSVEP(n_classes=3),
        datasets=[ds],
        overwrite=True,
        n_splits=2,
        hdf5_path=tmp_path,
    )
    results = evaluation.process({"clf": clf})
    assert len(results) == 1


def test_evaluation_keeps_caller_datasets_list(tmp_path):
    """A list with an incompatible dataset can be reused for another evaluation."""
    events = ["left_hand", "right_hand"]
    two_sessions = FakeDataset(events, n_subjects=2, n_sessions=2)
    one_session = FakeDataset(events, n_subjects=2, n_sessions=1)
    datasets = [two_sessions, one_session]
    kwargs = {"paradigm": FakeImageryParadigm(), "hdf5_path": tmp_path}

    cross_session = ev.CrossSessionEvaluation(datasets=datasets, **kwargs)
    within_session = ev.WithinSessionEvaluation(datasets=datasets, **kwargs)

    assert cross_session.datasets == [two_sessions]
    assert datasets == [two_sessions, one_session]
    assert within_session.datasets == [two_sessions, one_session]


def test_evaluation_keeps_caller_additional_columns_list(tmp_path):
    """Columns added by the cv_class and the scorer stay out of the caller's list."""
    additional_columns = ["n_samples_total"]
    evaluation = ev.WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(scorer=["accuracy", "f1"]),
        datasets=[FakeDataset(["left_hand", "right_hand"], n_subjects=1)],
        hdf5_path=tmp_path,
        additional_columns=additional_columns,
        cv_class=LearningCurveSplitter,
        cv_kwargs={"data_size": {"policy": "ratio", "value": [1.0]}, "n_perms": 1},
    )

    assert evaluation.additional_columns == [
        "n_samples_total",
        "data_size",
        "permutation",
        "data_size_value",
        "score_accuracy",
        "score_f1",
    ]
    assert additional_columns == ["n_samples_total"]


# Fit counter shared by every clone of ``_CrashOnFitLDA``. The crash switch is
# kept outside the estimator parameters so a crashing run and a clean rerun
# share the same pipeline digest and therefore the same HDF5 entries.
_CRASH_STATE = {"n_fits": 0, "crash_at": None}


class _CrashOnFitLDA(sklearn.base.ClassifierMixin, sklearn.base.BaseEstimator):
    """LDA on log-variance features that can be told to crash on a given fit."""

    def fit(self, X, y):
        _CRASH_STATE["n_fits"] += 1
        if _CRASH_STATE["n_fits"] == _CRASH_STATE["crash_at"]:
            raise RuntimeError("simulated pipeline crash")
        self.lda_ = LDA().fit(self._features(X), y)
        self.classes_ = self.lda_.classes_
        return self

    @staticmethod
    def _features(X):
        return np.log(np.var(np.asarray(X), axis=-1))

    def predict(self, X):
        return self.lda_.predict(self._features(X))

    def predict_proba(self, X):
        return self.lda_.predict_proba(self._features(X))

    def decision_function(self, X):
        return self.lda_.decision_function(self._features(X))


def _run_crash_evaluation(evaluation_class, ds, hdf5_path, overwrite, crash_at=None):
    _CRASH_STATE.update(n_fits=0, crash_at=crash_at)
    evaluation = evaluation_class(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        overwrite=overwrite,
        n_jobs=1,
        random_state=42,
        hdf5_path=str(hdf5_path),
    )
    pipes = {"crashy": make_pipeline(_CrashOnFitLDA())}
    return evaluation, pipes


@pytest.mark.parametrize(
    "evaluation_class",
    [
        ev.WithinSessionEvaluation,
        ev.WithinSubjectEvaluation,
        ev.CrossSessionEvaluation,
        ev.CrossSubjectEvaluation,
    ],
)
def test_results_persisted_before_crash_and_resumed(evaluation_class, tmp_path):
    """Finished subjects are saved before a later subject crashes (gh-419/775).

    The pipeline crashes on the very last fit, which belongs to the last
    subject evaluated. Every other subject must already be in the HDF5 file,
    with the same rows, in the same order, as an uninterrupted run; the
    crashing subject must not be there at all (no partial rows), and a rerun
    with ``overwrite=False`` must only fit the missing subject.
    """
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=7)
    subjects = [str(s) for s in ds.subject_list]

    # Reference: uninterrupted run, also tells how many fits a full run needs.
    ref_eval, pipes = _run_crash_evaluation(
        evaluation_class, ds, tmp_path / "ref", overwrite=True
    )
    reference = ref_eval.process(pipes)
    n_fits_total = _CRASH_STATE["n_fits"]
    assert n_fits_total % len(subjects) == 0
    n_fits_per_subject = n_fits_total // len(subjects)

    # Crashing run: dies on the last fit, i.e. inside the last subject.
    crash_eval, pipes = _run_crash_evaluation(
        evaluation_class, ds, tmp_path / "run", overwrite=True, crash_at=n_fits_total
    )
    with pytest.raises(RuntimeError, match="simulated pipeline crash"):
        crash_eval.process(pipes)

    saved = crash_eval.results.to_dataframe()
    assert not saved.empty, "finished subjects were lost when the run crashed"
    finished = list(saved["subject"].unique())
    assert len(finished) == len(subjects) - 1
    (crashed,) = set(subjects) - set(finished)

    cols = ["subject", "session", "score", "samples", "samples_test", "n_classes"]
    pd.testing.assert_frame_equal(
        saved[cols].reset_index(drop=True),
        reference.loc[reference["subject"] != crashed, cols].reset_index(drop=True),
    )

    # Rerun without overwrite: only the missing subject is computed.
    resume_eval, pipes = _run_crash_evaluation(
        evaluation_class, ds, tmp_path / "run", overwrite=False
    )
    resumed = resume_eval.process(pipes)
    assert _CRASH_STATE["n_fits"] == n_fits_per_subject

    # WithinSubjectSplitter shares one RNG across the subjects it is given, so
    # a subject evaluated alone gets other folds than in a full run (this
    # predates gh-419). Its scores are only compared for the finished subjects.
    if evaluation_class is ev.WithinSubjectEvaluation:
        cols.remove("score")
    pd.testing.assert_frame_equal(
        resumed[cols].sort_values(["subject", "session"]).reset_index(drop=True),
        reference[cols].sort_values(["subject", "session"]).reset_index(drop=True),
    )
    assert not resumed.duplicated(["subject", "session"]).any()


def test_results_pushed_per_subject_batch(tmp_path, monkeypatch):
    """process() writes one (pipeline, subject) batch at a time (gh-419)."""
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=7)
    evaluation, _ = _run_crash_evaluation(
        ev.WithinSessionEvaluation, ds, tmp_path, overwrite=True
    )
    pipes = {
        "a": make_pipeline(_CrashOnFitLDA()),
        "b": make_pipeline(FunctionTransformer(_identity), _CrashOnFitLDA()),
    }
    pushed = []
    original_add = evaluation.results.add

    def spy_add(results, pipelines, process_pipeline):
        assert pipelines is pipes
        pushed.append(
            sorted(
                {
                    (name, str(r["subject"]))
                    for name, rows in results.items()
                    for r in rows
                }
            )
        )
        return original_add(results, pipelines, process_pipeline)

    monkeypatch.setattr(evaluation.results, "add", spy_add)
    results = evaluation.process(pipes)

    # 3 subjects x 2 pipelines, each saved on its own, each exactly once.
    assert all(len(batch) == 1 for batch in pushed)
    assert sorted(b[0] for b in pushed) == sorted(
        (name, str(s)) for name in pipes for s in ds.subject_list
    )
    assert len(results) == 3 * 2 * 2  # subjects x sessions x pipelines

    pushed.clear()
    pipes["b"].set_params(functiontransformer__func=None)
    evaluation.process(pipes)
    assert [batch[0][0] for batch in pushed] == ["b"] * len(ds.subject_list)


@pytest.mark.parametrize("print_changed_only", [True, False])
def test_pipeline_digest_renders_each_step_once(monkeypatch, print_changed_only):
    dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=1)
    process = FakeImageryParadigm().make_process_pipelines(dataset)[0]
    clf = make_pipeline(FunctionTransformer(_identity), LDA())
    render = sklearn.base.BaseEstimator.__repr__
    calls = []

    def counted(estimator, *args, **kwargs):
        if estimator is clf:
            calls.append(None)
        return render(estimator, *args, **kwargs)

    with sklearn.config_context(print_changed_only=print_changed_only):
        keys = []
        for tol in (0.01, 0.02):
            clf.set_params(lineardiscriminantanalysis__tol=tol)
            expected = get_digest(Pipeline([("process", process), ("clf", clf)]))
            keys.append(get_pipeline_digest(process, clf))
            assert keys[-1] == expected
        assert keys[0] != keys[1]
        monkeypatch.setattr(sklearn.base.BaseEstimator, "__repr__", counted)
        get_pipeline_digest(process, clf)
        assert len(calls) == 1


def test_pipeline_digest_preserves_custom_repr():
    class CustomStep:
        def __init__(self):
            self.calls = 0

        def __repr__(self):
            self.calls += 1
            return f"step-{self.calls}"

        def __call__(self, X):
            return X

    for wrap in (
        lambda step: step,
        lambda step: make_pipeline(FunctionTransformer(step)),
    ):
        expected = get_digest(Pipeline([("process", None), ("clf", wrap(CustomStep()))]))
        assert get_pipeline_digest(None, wrap(CustomStep())) == expected


def test_pipeline_digest_preserves_instance_get_params(monkeypatch):
    clf = make_pipeline(LDA())
    get_params = clf.get_params
    shallow = get_params(deep=False)
    monkeypatch.setattr(
        clf, "get_params", lambda deep=True: get_params() if deep else shallow
    )
    expected = get_digest(Pipeline([("process", None), ("clf", clf)]))
    assert get_pipeline_digest(None, clf) == expected
    assert shallow["steps"] is clf.steps


def test_batch_digests_are_computed_once_per_process(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import moabb.analysis.results as results_module

    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, seed=7)
    evaluation = ev.WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path)
    )
    pipes = {"a": Dummy(strategy="prior"), "b": Dummy(strategy="most_frequent")}
    digest = Mock(wraps=results_module.get_pipeline_digest)
    monkeypatch.setattr(results_module, "get_pipeline_digest", digest)
    evaluation.process(pipes)
    assert digest.call_count == len(pipes)
    pipes["a"].set_params(strategy="stratified", random_state=42)
    evaluation.process(pipes)
    assert digest.call_count == 2 * len(pipes)


def test_streamed_results_match_without_return_as(tmp_path, monkeypatch):
    """joblib < 1.3 (no ``return_as``) falls back to a list, same results."""
    import moabb.evaluations.base as base_module

    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=2, seed=7)
    ref_eval, pipes = _run_crash_evaluation(
        ev.WithinSessionEvaluation, ds, tmp_path / "ref", overwrite=True
    )
    reference = ref_eval.process(pipes)

    class OldParallel(base_module.Parallel):
        def __init__(self, *args, **kwargs):
            if "return_as" in kwargs:
                raise TypeError("unexpected keyword argument 'return_as'")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(base_module, "Parallel", OldParallel)
    old_eval, pipes = _run_crash_evaluation(
        ev.WithinSessionEvaluation, ds, tmp_path / "old", overwrite=True
    )
    fallback = old_eval.process(pipes)

    cols = ["subject", "session", "score", "samples", "samples_test", "n_classes"]
    pd.testing.assert_frame_equal(fallback[cols], reference[cols])


def test_streamed_results_same_with_two_jobs(tmp_path):
    """Streaming from worker processes gives the same rows as n_jobs=1."""
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=2, seed=7)
    ref_eval, pipes = _run_crash_evaluation(
        ev.WithinSessionEvaluation, ds, tmp_path / "one", overwrite=True
    )
    reference = ref_eval.process(pipes)
    par_eval, pipes = _run_crash_evaluation(
        ev.WithinSessionEvaluation, ds, tmp_path / "two", overwrite=True
    )
    par_eval.n_jobs = 2
    parallel = par_eval.process(pipes)

    cols = ["subject", "session", "score", "samples", "samples_test", "n_classes"]
    pd.testing.assert_frame_equal(parallel[cols], reference[cols])


class SubjectSessionMetadataSplitter(TargetSubjectSessionSplitter):
    """The splitter from issue #1104: metadata_columns names reserved columns."""

    metadata_columns = ("subject", "session")

    def get_metadata(self):
        return {"subject": self.target, "session": self.test_session}


def test_cross_subject_cv_class_with_reserved_metadata_columns_saves(tmp_path):
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=18)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=tmp_path,
        overwrite=True,
        n_jobs=1,
        cv_class=SubjectSessionMetadataSplitter,
        cv_kwargs={"target": 2, "test_session": "1"},
    )
    # subject/session are already result columns; they must not be added twice
    assert "subject" not in evaluation.additional_columns
    assert "session" not in evaluation.additional_columns

    pipe = make_pipeline(Covariances("oas"), CSP(8), LDA())
    results = evaluation.process(OrderedDict([("P", pipe)]))

    assert set(results["subject"]) == {"2"}
    assert set(results["session"]) == {"1"}


# ---------------------------------------------------------------------------
# Metadata columns routed as fit metadata by _evaluate_fold.
# ---------------------------------------------------------------------------

_EXTRA_CAPTURE = []


class _ExtraRecorder(sklearn.base.TransformerMixin, sklearn.base.BaseEstimator):
    """Records the ``device`` metadata it is routed."""

    def fit(self, X, y=None, device=None):
        _EXTRA_CAPTURE.append(device)
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize("requested", [True, False])
def test_evaluate_fold_routes_requested_metadata_columns(requested):
    """A metadata column reaches only the steps requesting it, without a
    transfer split, and is ignored by the other pipelines."""
    from sklearn import config_context

    from moabb.evaluations.base import _evaluate_fold

    _EXTRA_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        step = _ExtraRecorder().set_fit_request(device=requested)
    pipe = make_pipeline(step, Covariances("oas"), CSP(2), LDA())

    evaluation = ev.CrossSessionEvaluation(
        paradigm=FakeImageryParadigm(), datasets=[dataset], overwrite=True
    )
    X, y, metadata = FakeImageryParadigm().get_data(dataset, subjects=[1])
    train = np.flatnonzero(metadata["session"] == metadata["session"].iloc[0])
    test = np.flatnonzero(metadata["session"] != metadata["session"].iloc[0])
    metadata["device"] = np.where(np.arange(len(y)) % 2, "Amp X", "Amp Y")

    results = _evaluate_fold(
        X,
        y,
        metadata,
        evaluation._build_eval_config(None),
        dataset,
        "P",
        pipe,
        train,
        test,
        1,
        metadata["session"].iloc[-1],
        0,
    )

    assert len(results) == 1
    (routed,) = _EXTRA_CAPTURE
    if requested:
        np.testing.assert_array_equal(routed, metadata["device"].to_numpy()[train])
    else:
        assert routed is None


class _EveryBand(sklearn.base.BaseEstimator, sklearn.base.TransformerMixin):
    """Raise unless the input holds every band of the filter-bank paradigm."""

    def __init__(self, n_bands=1):
        self.n_bands = n_bands

    def _check(self, X):
        if X.ndim != 4 or X.shape[-1] != self.n_bands:
            raise ValueError(
                f"expected {self.n_bands} filter bands on the last axis, got X of shape {X.shape}"
            )

    def fit(self, X, y=None):
        self._check(X)
        return self

    def transform(self, X):
        self._check(X)
        return X.reshape(len(X), -1)


@pytest.mark.parametrize(
    "evaluation_class",
    [ev.WithinSessionEvaluation, ev.CrossSessionEvaluation, ev.CrossSubjectEvaluation],
)
def test_filterbank_paradigm_reaches_pipeline_with_every_band(evaluation_class, tmp_path):
    # Regression: the evaluations passed only the first band's processing
    # pipeline to ``get_data``, so filter-bank pipelines saw a single band.
    from moabb.paradigms import FilterBankLeftRightImagery

    paradigm = FilterBankLeftRightImagery()
    n_bands = len(paradigm.filters)
    data = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=2, seed=7)
    pipeline = make_pipeline(_EveryBand(n_bands=n_bands), LDA())
    evaluation = evaluation_class(
        paradigm=paradigm, datasets=[data], hdf5_path=str(tmp_path), overwrite=True
    )
    results = evaluation.process({"every-band": pipeline})
    assert len(results) > 0
    assert np.isfinite(results["score"]).all()


def test_saved_fold_models_can_be_unpickled(tmp_path):
    # Regression: _ensure_fitted marked each fitted step that lacks
    # __sklearn_is_fitted__ with a method bound to a local function, which
    # pickle stores as getattr(step, "_sklearn_is_fitted_true"), so every model
    # saved with save_model=True failed to load (AttributeError).
    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1, seed=5)
    evaluation = ev.WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=str(tmp_path),
        save_model=True,
        overwrite=True,
    )
    evaluation.process({"CSP+LDA": make_pipeline(Covariances("oas"), CSP(4), LDA())})

    saved = sorted(tmp_path.rglob("fitted_model_*.pkl"))
    assert saved
    for path in saved:
        with open(path, "rb") as file:
            model = pickle.load(file)
        check_is_fitted(model)
        assert model[-1].__sklearn_is_fitted__()


def test_cross_subject_leave_one_dataset_out(tmp_path):
    from moabb.datasets.compound_dataset import CompoundDataset

    a, b = (
        FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=1, seed=s)
        for s in (1, 2)
    )
    b.code = "FakeDatasetB"
    pool = CompoundDataset(
        [(d, s, None, None) for d in (a, b) for s in d.subject_list],
        code="CompoundDatasetAB",
        interval=a.interval,
    )
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[pool],
        cv_class=LeaveOneGroupOut,
        groups="dataset",
        hdf5_path=str(tmp_path),
        overwrite=True,
    )
    results = evaluation.process(
        {"CSP+LDA": make_pipeline(Covariances("oas"), CSP(2), LDA())}
    )
    # Each subject is scored once, by the model trained on the other dataset only.
    assert sorted(results["subject"].astype(int)) == [1, 2, 3, 4]
    # Both folds train on two subjects of one dataset: half of the trials.
    _, y, _ = FakeImageryParadigm().get_data(pool)
    assert set(results["samples"]) == {len(y) / 2}


def test_cross_subject_on_nested_trials_of_different_shapes(tmp_path):
    # Datasets with different montages and rates pooled in a CompoundDataset
    # give nested trials; leave-one-dataset-out runs on them unchanged.
    from moabb.datasets.compound_dataset import CompoundDataset
    from moabb.paradigms import LeftRightImagery

    systems = [
        FakeDataset(
            ["left_hand", "right_hand"], channels=ch, n_subjects=2, sfreq=sf, seed=i
        )
        for i, (ch, sf) in enumerate(
            ((("C3", "Cz", "C4", "Pz"), 128), (("C3", "C4"), 256))
        )
    ]
    pool = CompoundDataset(
        [(d, s, None, None) for d in systems for s in d.subject_list],
        code="CompoundDatasetNested",
        interval=systems[0].interval,
    )
    origin = np.array([d.code for d, *_ in pool.subjects_list])
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=LeftRightImagery(),
        datasets=[pool],
        cv_class=LeaveOneGroupOut,
        groups=lambda m: origin[m["subject"].astype(int).to_numpy() - 1],
        hdf5_path=str(tmp_path),
        overwrite=True,
    )
    log_var = FunctionTransformer(_log_variance)
    results = evaluation.process({"var": make_pipeline(log_var, LDA())})

    # 2 systems x 2 subjects x 2 sessions, each system held out once
    assert len(results) == 8 and np.isfinite(results["score"]).all()
    assert set(results["channels"]) == {4}


def test_cross_subject_leave_one_device_out(tmp_path):
    # A device can span datasets: Amp X records datasets A and B, Amp Y C.
    from moabb.datasets.compound_dataset import CompoundDataset

    a, b, c = (
        FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=1, seed=s)
        for s in (1, 2, 3)
    )
    b.code, c.code = "FakeDatasetB", "FakeDatasetC"
    a._device = b._device = lambda subject, session: "Amp X"
    c._device = lambda subject, session: "Amp Y"
    pool = CompoundDataset(
        [(d, s, None, None) for d in (a, b, c) for s in d.subject_list],
        code="CompoundDatasetABC",
        interval=a.interval,
    )
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[pool],
        cv_class=LeaveOneGroupOut,
        groups="device",
        hdf5_path=str(tmp_path),
        overwrite=True,
    )
    results = evaluation.process(
        {"CSP+LDA": make_pipeline(Covariances("oas"), CSP(2), LDA())}
    ).sort_values("subject")
    _, y, _ = FakeImageryParadigm().get_data(pool)
    per_subject = len(y) / 6
    # Amp X subjects (1-4) train on Amp Y's two subjects, and the reverse.
    assert list(results["samples"]) == [2 * per_subject] * 4 + [4 * per_subject] * 2


def test_leave_one_device_out_routes_the_training_devices(tmp_path):
    from sklearn import config_context

    from moabb.datasets.compound_dataset import CompoundDataset

    a, b, c = (
        FakeDataset(
            ["left_hand", "right_hand"], n_subjects=1, n_sessions=1, seed=s, device=d
        )
        for s, d in ((1, "Amp X"), (2, "Amp X"), (3, "Amp Y"))
    )
    b.code, c.code = "FakeDatasetB", "FakeDatasetC"
    pool = CompoundDataset(
        [(d, 1, None, None) for d in (a, b, c)],
        code="CompoundDatasetABC",
        interval=a.interval,
    )
    _EXTRA_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        step = _ExtraRecorder().set_fit_request(device=True)
    evaluation = ev.CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[pool],
        cv_class=LeaveOneGroupOut,
        groups="device",
        hdf5_path=str(tmp_path),
        overwrite=True,
    )
    results = evaluation.process(
        {"P": make_pipeline(step, Covariances("oas"), CSP(2), LDA())}
    )
    assert len(results) == 3
    # One fold per device; each model only saw the other device.
    seen = sorted(tuple(sorted(set(devices))) for devices in _EXTRA_CAPTURE)
    assert seen == [("Amp X",), ("Amp Y",)]


def test_cross_subject_splitter_keeps_custom_cv_seed():
    from moabb.evaluations.splitters import CrossSubjectSplitter

    class ShufflingGroupKFold(GroupKFold):
        def __init__(self, n_splits=2, *, shuffle=True, random_state=None):
            super().__init__(
                n_splits=n_splits, shuffle=shuffle, random_state=random_state
            )

    class CustomCV:
        def __init__(self, shuffle=False, random_state=None):
            self.shuffle = shuffle
            self.random_state = random_state

    class InheritedShufflingGroupKFold(ShufflingGroupKFold):
        pass

    for cv_class in [ShufflingGroupKFold, InheritedShufflingGroupKFold, CustomCV]:
        splitter = CrossSubjectSplitter(cv_class=cv_class, random_state=42)
        assert splitter._cv_kwargs["random_state"] == 42

    shuffled = CrossSubjectSplitter(cv_class=GroupKFold, shuffle=True, random_state=17)
    assert shuffled._cv_kwargs["random_state"] == 17
    unshuffled = CrossSubjectSplitter(
        cv_class=ShufflingGroupKFold, shuffle=False, random_state=42
    )
    assert "random_state" not in unshuffled._cv_kwargs
