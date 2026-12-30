"""Tests for opt-in ``inner_cv`` hyperparameter search splitting (issue #1365)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    BaseCrossValidator,
    GridSearchCV,
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.model_selection._split import GroupsConsumerMixin
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from moabb.datasets.fake import FakeDataset
from moabb.evaluations import (
    CrossSessionEvaluation,
    CrossSubjectEvaluation,
    WithinSessionEvaluation,
    WithinSubjectEvaluation,
)
from moabb.paradigms import FakeImageryParadigm


class _RecordingGroupCV(GroupsConsumerMixin, BaseCrossValidator):
    """Group-aware spy splitter that records inner train/val group sets.

    Keeps a reference to the caller-owned ``records`` list across ``deepcopy``
    and ``sklearn.base.clone`` so tests can inspect every inner split.
    """

    def __init__(self, base_cv, records):
        self.base_cv = base_cv
        self.records = records

    def __deepcopy__(self, memo):
        return _RecordingGroupCV(clone(self.base_cv, safe=False), self.records)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.base_cv.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        assert groups is not None, "group-aware inner_cv must receive groups"
        groups_arr = np.asarray(groups)
        for train_idx, val_idx in self.base_cv.split(X, y, groups=groups_arr):
            self.records.append(
                (set(groups_arr[train_idx].tolist()), set(groups_arr[val_idx].tolist()))
            )
            yield train_idx, val_idx


class _RecordingNonGroupCV(BaseCrossValidator):
    """Non-group spy splitter asserting ``groups`` is not forwarded."""

    def __init__(self, base_cv, records):
        self.base_cv = base_cv
        self.records = records

    def __deepcopy__(self, memo):
        return _RecordingNonGroupCV(clone(self.base_cv, safe=False), self.records)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.base_cv.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        self.records.append(groups)
        yield from self.base_cv.split(X, y)


class _DeviceAwareClf(BaseEstimator, ClassifierMixin):
    """Minimal classifier requesting ``device`` metadata during ``fit``."""

    def __init__(self, bias=0.0):
        self.bias = bias

    def fit(self, X, y, device=None):
        assert device is not None and len(device) == len(y)
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return np.full(len(X), self.bias, dtype=float)

    def predict(self, X):
        return np.where(
            self.decision_function(X) >= 0.0, self.classes_[-1], self.classes_[0]
        )


def _oas_svc_pipeline():
    return Pipeline(
        [
            ("cov", Covariances("oas")),
            ("ts", TangentSpace()),
            ("svc", SVC(kernel="linear")),
        ]
    )


def test_cross_subject_group_kfold_no_leakage_and_sklearn_parity(tmp_path):
    """CrossSubjectEvaluation(inner_cv=GroupKFold(3)) splits by whole training
    subjects and matches direct sklearn GridSearchCV(cv=GroupKFold(3)).
    """
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=4, n_sessions=3, seed=42
    )
    paradigm = FakeImageryParadigm()
    pipe = _oas_svc_pipeline()
    param_grid = {"pipe": {"svc__C": [0.01, 1.0, 100.0]}}

    records = []
    spy_cv = _RecordingGroupCV(GroupKFold(3), records)
    ev = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        random_state=42,
        overwrite=True,
        hdf5_path=str(tmp_path / "spy"),
        inner_cv=spy_cv,
    )
    res_df = ev.process({"pipe": pipe}, param_grid=param_grid)

    # 4 outer folds * 3 inner folds = 12 inner splits, all disjoint by subject.
    assert len(records) == 12
    for train_groups, val_groups in records:
        assert train_groups and val_groups
        assert train_groups.isdisjoint(val_groups)
        assert len(train_groups | val_groups) == 3

    # Exact numerical parity against direct sklearn GridSearchCV(cv=GroupKFold(3)).
    X, y, metadata = paradigm.get_data(dataset)
    subjects = metadata["subject"].to_numpy()
    sessions = metadata["session"].to_numpy()
    for held_out in np.unique(subjects):
        train_mask = subjects != held_out
        test_mask = subjects == held_out
        le = LabelEncoder()
        y_train = le.fit_transform(y[train_mask])
        gs = GridSearchCV(
            clone(pipe),
            param_grid["pipe"],
            cv=GroupKFold(3),
            scoring=paradigm.scoring,
            refit=True,
            return_train_score=True,
        )
        gs.fit(X[train_mask], y_train, groups=subjects[train_mask])
        for sess in np.unique(sessions[test_mask]):
            sess_mask = test_mask & (sessions == sess)
            y_sess = le.transform(y[sess_mask])
            expected = roc_auc_score(y_sess, gs.decision_function(X[sess_mask]))
            actual = res_df[
                (res_df["subject"] == str(held_out)) & (res_df["session"] == str(sess))
            ]["score"].item()
            # Results stores scores as float32 in HDF5.
            assert actual == pytest.approx(float(np.float32(expected)), abs=1e-12)


@pytest.mark.parametrize("via_process", [True, False], ids=["process", "evaluate"])
def test_cross_session_leave_one_group_out_no_session_leakage(tmp_path, via_process):
    """CrossSessionEvaluation(inner_cv=LeaveOneGroupOut()) holds out whole
    training sessions in every inner fold (both process() and evaluate()).
    """
    dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=2, n_sessions=3, seed=7)
    paradigm = FakeImageryParadigm()
    pipe = _oas_svc_pipeline()
    param_grid = {"pipe": {"svc__C": [0.05, 5.0]}}

    records = []
    spy_cv = _RecordingGroupCV(LeaveOneGroupOut(), records)
    ev = CrossSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        random_state=7,
        overwrite=True,
        hdf5_path=str(tmp_path),
        inner_cv=spy_cv,
    )
    if via_process:
        res_df = ev.process({"pipe": pipe}, param_grid=param_grid)
    else:
        proc = paradigm.make_process_pipelines(dataset)[0]
        rows = list(ev.evaluate(dataset, {"pipe": pipe}, param_grid, proc))
        res_df = pd.DataFrame(rows)

    # 2 subjects * 3 outer folds (each with 2 training sessions) * 2 inner LOGO folds = 12.
    assert len(records) == 12
    for train_groups, val_groups in records:
        assert len(train_groups) == 1 and len(val_groups) == 1
        assert train_groups.isdisjoint(val_groups)

    # Verify numerical parity with direct sklearn GridSearchCV(cv=LeaveOneGroupOut()).
    for subj in dataset.subject_list:
        X, y, meta = paradigm.get_data(dataset, subjects=[subj])
        sessions = meta["session"].to_numpy()
        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        for held_out_sess in np.unique(sessions):
            tr = sessions != held_out_sess
            te = sessions == held_out_sess
            gs = GridSearchCV(
                clone(pipe),
                param_grid["pipe"],
                cv=LeaveOneGroupOut(),
                scoring=paradigm.scoring,
                refit=True,
                return_train_score=True,
            )
            gs.fit(X[tr], y_enc[tr], groups=sessions[tr])
            expected = roc_auc_score(y_enc[te], gs.decision_function(X[te]))
            if via_process:
                actual = res_df[
                    (res_df["subject"] == str(subj))
                    & (res_df["session"] == str(held_out_sess))
                ]["score"].item()
                assert actual == pytest.approx(float(np.float32(expected)), abs=1e-12)
            else:
                actual = res_df[
                    (res_df["subject"] == subj) & (res_df["session"] == held_out_sess)
                ]["score"].item()
                assert actual == pytest.approx(expected, abs=1e-12)


def test_custom_groups_overrides_default_inner_grouping(tmp_path):
    """Explicit ``groups`` on the evaluation overrides the default subject/session
    grouping forwarded to a group-aware ``inner_cv``.
    """
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=2, n_sessions=3, seed=11
    )
    paradigm = FakeImageryParadigm()
    pipe = make_pipeline(DummyClassifier())
    param_grid = {"pipe": {"dummyclassifier__strategy": ["prior", "most_frequent"]}}

    records = []
    spy_cv = _RecordingGroupCV(LeaveOneGroupOut(), records)
    # Use CrossSubjectEvaluation with groups="session": outer holds out a session,
    # inner LOGO should also split by the remaining sessions (not subjects).
    ev = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        cv_class=LeaveOneGroupOut,
        groups="session",
        overwrite=True,
        hdf5_path=str(tmp_path / "str_groups"),
        inner_cv=spy_cv,
    )
    ev.process({"pipe": pipe}, param_grid=param_grid)

    # 3 outer session folds * 2 inner training sessions = 6 inner splits.
    assert len(records) == 6
    expected_sessions = {"0", "1", "2"}
    for train_groups, val_groups in records:
        assert train_groups.isdisjoint(val_groups)
        assert (train_groups | val_groups).issubset(expected_sessions)
        assert len(train_groups | val_groups) == 2

    # Callable groups should receive only training rows and override default grouping.
    callable_records = []
    seen_lengths = []

    def _custom_group_fn(md):
        seen_lengths.append(len(md))
        return md["session"].to_numpy()

    ev_callable = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        cv_class=LeaveOneGroupOut,
        groups=_custom_group_fn,
        overwrite=True,
        hdf5_path=str(tmp_path / "callable_groups"),
        inner_cv=_RecordingGroupCV(LeaveOneGroupOut(), callable_records),
    )
    ev_callable.process({"pipe": pipe}, param_grid=param_grid)
    assert len(callable_records) == 6
    for train_groups, val_groups in callable_records:
        assert train_groups.isdisjoint(val_groups)


def test_default_inner_cv_none_preserves_stratified_kfold_and_cache_isolation(tmp_path):
    """``inner_cv=None`` matches legacy StratifiedKFold(3) exactly and keeps its
    cache key isolated from non-default ``inner_cv`` values in the same directory.
    """
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=19
    )
    paradigm = FakeImageryParadigm()
    pipe = _oas_svc_pipeline()
    param_grid = {"pipe": {"svc__C": [0.01, 100.0]}}

    cache_dir = str(tmp_path / "shared_cache")
    ev_default = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        random_state=19,
        overwrite=False,
        hdf5_path=cache_dir,
    )
    assert ev_default.inner_cv is None
    df_default = ev_default.process({"pipe": pipe}, param_grid=param_grid)
    default_key = ev_default.results._score_key

    # Exact parity against direct StratifiedKFold(3, shuffle=True, random_state=19).
    X, y, meta = paradigm.get_data(dataset)
    subjects = meta["subject"].to_numpy()
    sessions = meta["session"].to_numpy()
    for held_out in np.unique(subjects):
        tr = subjects != held_out
        te = subjects == held_out
        le = LabelEncoder()
        y_tr = le.fit_transform(y[tr])
        gs = GridSearchCV(
            clone(pipe),
            param_grid["pipe"],
            cv=StratifiedKFold(3, shuffle=True, random_state=19),
            scoring=paradigm.scoring,
            refit=True,
            return_train_score=True,
        )
        gs.fit(X[tr], y_tr)
        for sess in np.unique(sessions[te]):
            mask = te & (sessions == sess)
            expected = roc_auc_score(le.transform(y[mask]), gs.decision_function(X[mask]))
            actual = df_default[
                (df_default["subject"] == str(held_out))
                & (df_default["session"] == str(sess))
            ]["score"].item()
            assert actual == pytest.approx(float(np.float32(expected)), abs=1e-12)

    # Reusing the same hdf5_path with inner_cv=GroupKFold(3) must get a new cache key
    # and compute fresh scores instead of returning cached default scores.
    ev_group = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        random_state=19,
        overwrite=False,
        hdf5_path=cache_dir,
        inner_cv=GroupKFold(3),
    )
    ev_group._set_score_context(param_grid, dataset)
    assert ev_group.results._score_key != default_key
    df_group = ev_group.process({"pipe": pipe}, param_grid=param_grid)
    assert len(df_group) == len(df_default)

    # A second evaluation with identical inner_cv=GroupKFold(3) must hit the cache.
    ev_group_cached = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        random_state=19,
        overwrite=False,
        hdf5_path=str(Path(cache_dir)),
        inner_cv=GroupKFold(3),
    )
    ev_group_cached._set_score_context(param_grid, dataset)
    assert ev_group_cached.results._score_key == ev_group.results._score_key
    proc = paradigm.make_process_pipelines(dataset)[0]
    assert (
        ev_group_cached.results.batch_not_yet_computed(
            {"pipe": pipe}, dataset, dataset.subject_list, proc
        )
        == {}
    )


@pytest.mark.parametrize("via_process", [True, False], ids=["process", "evaluate"])
def test_within_session_custom_non_group_and_group_inner_cv(tmp_path, via_process):
    """WithinSessionEvaluation supports both non-group inner_cv (without passing
    groups) and group-aware inner_cv (defaulting to ``run``).
    """
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=1, n_sessions=1, n_runs=2, seed=5
    )
    paradigm = FakeImageryParadigm()
    pipe = make_pipeline(DummyClassifier())
    param_grid = {"pipe": {"dummyclassifier__strategy": ["prior", "most_frequent"]}}

    # 1. Non-group splitter must NOT receive groups.
    non_group_records = []
    ev_non_group = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        n_splits=2,
        random_state=5,
        overwrite=True,
        hdf5_path=str(tmp_path / "non_group"),
        inner_cv=_RecordingNonGroupCV(StratifiedKFold(2), non_group_records),
    )
    if via_process:
        ev_non_group.process({"pipe": pipe}, param_grid=param_grid)
    else:
        proc = paradigm.make_process_pipelines(dataset)[0]
        list(ev_non_group.evaluate(dataset, {"pipe": pipe}, param_grid, proc))
    assert len(non_group_records) == 2
    assert all(g is None for g in non_group_records)

    # 2. Integer inner_cv works cleanly.
    ev_int = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        n_splits=2,
        random_state=5,
        overwrite=True,
        hdf5_path=str(tmp_path / "int_cv"),
        inner_cv=2,
    )
    if via_process:
        df_int = ev_int.process({"pipe": pipe}, param_grid=param_grid)
        assert len(df_int) == 1
    else:
        proc = paradigm.make_process_pipelines(dataset)[0]
        rows = list(ev_int.evaluate(dataset, {"pipe": pipe}, param_grid, proc))
        assert len(rows) == 1

    # 3. Group-aware splitter defaults to grouping by ``run``.
    run_records = []
    ev_group = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        n_splits=2,
        random_state=5,
        overwrite=True,
        hdf5_path=str(tmp_path / "group_run"),
        inner_cv=_RecordingGroupCV(GroupKFold(2), run_records),
    )
    if via_process:
        ev_group.process({"pipe": pipe}, param_grid=param_grid)
    else:
        proc = paradigm.make_process_pipelines(dataset)[0]
        list(ev_group.evaluate(dataset, {"pipe": pipe}, param_grid, proc))
    # 2 outer folds * 2 inner run folds = 4 inner splits.
    assert len(run_records) == 4
    for train_runs, val_runs in run_records:
        assert train_runs.isdisjoint(val_runs)
        assert (train_runs | val_runs) == {"0", "1"}


def test_within_subject_group_inner_cv_defaults_to_run(tmp_path):
    """WithinSubjectEvaluation with group-aware ``inner_cv`` defaults to ``run``."""
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=1, n_sessions=2, n_runs=2, seed=3
    )
    paradigm = FakeImageryParadigm()
    pipe = make_pipeline(DummyClassifier())
    param_grid = {"pipe": {"dummyclassifier__strategy": ["prior", "most_frequent"]}}

    records = []
    ev = WithinSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        n_splits=2,
        random_state=3,
        overwrite=True,
        hdf5_path=str(tmp_path),
        inner_cv=_RecordingGroupCV(GroupKFold(2), records),
    )
    df = ev.process({"pipe": pipe}, param_grid=param_grid)
    assert len(df) == 2  # 1 subject * 2 sessions
    assert len(records) == 4
    for train_runs, val_runs in records:
        assert train_runs.isdisjoint(val_runs)
        assert (train_runs | val_runs) == {"0", "1"}


def test_parallel_n_jobs_with_group_inner_cv_and_stateful_rng(tmp_path):
    """``n_jobs=2`` produces identical scores to ``n_jobs=1`` with group-aware
    ``inner_cv``, including when ``inner_cv`` holds a ``RandomState`` instance.
    """
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=21
    )
    paradigm = FakeImageryParadigm()
    pipe = _oas_svc_pipeline()
    param_grid = {"pipe": {"svc__C": [0.05, 5.0]}}

    def _run(n_jobs, inner_cv, sub):
        ev = CrossSubjectEvaluation(
            paradigm=paradigm,
            datasets=[dataset],
            n_jobs=n_jobs,
            random_state=21,
            overwrite=True,
            hdf5_path=str(tmp_path / sub),
            inner_cv=inner_cv,
        )
        return (
            ev.process({"pipe": pipe}, param_grid=param_grid)
            .sort_values(["subject", "session"])
            .reset_index(drop=True)
        )

    df_seq = _run(1, GroupKFold(3), "gkf_seq")
    df_par = _run(2, GroupKFold(3), "gkf_par")
    pd.testing.assert_series_equal(df_seq["score"], df_par["score"])

    df_rng_seq = _run(
        1,
        StratifiedGroupKFold(3, shuffle=True, random_state=np.random.RandomState(0)),
        "rng_seq",
    )
    df_rng_par = _run(
        2,
        StratifiedGroupKFold(3, shuffle=True, random_state=np.random.RandomState(0)),
        "rng_par",
    )
    pd.testing.assert_series_equal(df_rng_seq["score"], df_rng_par["score"])


def test_inner_cv_validation_and_too_few_groups_error(tmp_path):
    """Passing a CV class raises TypeError; too few training groups raises ValueError."""
    dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=2, seed=9)
    paradigm = FakeImageryParadigm()

    with pytest.raises(TypeError, match="inner_cv must be"):
        CrossSubjectEvaluation(paradigm=paradigm, datasets=[dataset], inner_cv=GroupKFold)

    # 3 subjects -> each LOGO outer fold has only 2 training subjects,
    # so inner GroupKFold(3) must raise sklearn's ValueError rather than failing silently.
    ev = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        overwrite=True,
        hdf5_path=str(tmp_path),
        inner_cv=GroupKFold(3),
    )
    pipe = make_pipeline(DummyClassifier())
    param_grid = {"pipe": {"dummyclassifier__strategy": ["prior", "most_frequent"]}}
    with pytest.raises(ValueError, match="greater than the number of groups"):
        ev.process({"pipe": pipe}, param_grid=param_grid)


def test_group_inner_cv_with_metadata_routed_pipeline(tmp_path):
    """Group-aware ``inner_cv`` works together with pipeline fit-metadata routing."""
    dataset = FakeDataset(
        ["left_hand", "right_hand"], n_subjects=4, n_sessions=2, seed=13
    )
    paradigm = FakeImageryParadigm()
    with config_context(enable_metadata_routing=True):
        clf = _DeviceAwareClf().set_fit_request(device=True)
        pipe = Pipeline([("clf", clf)])
    param_grid = {"pipe": {"clf__bias": [-1.0, 1.0]}}

    records = []
    ev = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        overwrite=True,
        hdf5_path=str(tmp_path),
        inner_cv=_RecordingGroupCV(GroupKFold(3), records),
    )
    df = ev.process({"pipe": pipe}, param_grid=param_grid)
    assert len(df) == 8
    assert len(records) == 12
    for train_groups, val_groups in records:
        assert train_groups.isdisjoint(val_groups)
