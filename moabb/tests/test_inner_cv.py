"""Tests for opt-in ``inner_cv`` hyperparameter search splitting (issue #1365)."""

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
    GroupShuffleSplit,
    LeaveOneGroupOut,
    LeavePGroupsOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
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
from moabb.evaluations.base import _inner_cv_uses_groups
from moabb.paradigms import FakeImageryParadigm


class _SpyCV(BaseCrossValidator):
    def __init__(self, base_cv, records):
        self.base_cv, self.records = base_cv, records

    def __deepcopy__(self, memo):
        return type(self)(clone(self.base_cv, safe=False), self.records)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.base_cv.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        self.records.append(groups)
        yield from self.base_cv.split(X, y)


class _SpyGroupCV(_SpyCV):
    __metadata_request__split = {"groups": True}

    def split(self, X, y=None, groups=None):
        assert groups is not None
        g = np.asarray(groups)
        for tr, va in self.base_cv.split(X, y, groups=g):
            self.records.append((set(g[tr].tolist()), set(g[va].tolist())))
            yield tr, va


class _DeviceClf(BaseEstimator, ClassifierMixin):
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
            self.decision_function(X) >= 0, self.classes_[-1], self.classes_[0]
        )


def _svc():
    return Pipeline(
        [("c", Covariances("oas")), ("t", TangentSpace()), ("s", SVC(kernel="linear"))]
    )


def _dummy():
    return {"p": make_pipeline(DummyClassifier())}, {
        "p": {"dummyclassifier__strategy": ["prior", "most_frequent"]}
    }


def _ds(n_sub=2, n_ses=2, n_runs=2, seed=7):
    return FakeDataset(
        ["left_hand", "right_hand"],
        n_subjects=n_sub,
        n_sessions=n_ses,
        n_runs=n_runs,
        seed=seed,
    )


@pytest.mark.parametrize(
    "cv,exp",
    [
        (GroupKFold(2), True),
        (StratifiedGroupKFold(2), True),
        (LeaveOneGroupOut(), True),
        (LeavePGroupsOut(1), True),
        (GroupShuffleSplit(2), True),
        (StratifiedKFold(2), False),
        (3, False),
        (None, False),
    ],
)
def test_inner_cv_uses_groups_public_routing(cv, exp):
    assert _inner_cv_uses_groups(cv) is exp


@pytest.mark.parametrize(
    "cls,base_cv,via_proc",
    [
        (CrossSubjectEvaluation, GroupKFold(3), True),
        (CrossSessionEvaluation, LeaveOneGroupOut(), True),
        (CrossSessionEvaluation, LeaveOneGroupOut(), False),
    ],
)
def test_group_inner_cv_disjoint_and_sklearn_parity(tmp_path, cls, base_cv, via_proc):
    is_cs = cls is CrossSubjectEvaluation
    ds, p, pipe, recs = (
        _ds(4 if is_cs else 2, 3, seed=42 if is_cs else 7),
        FakeImageryParadigm(),
        _svc(),
        [],
    )
    grid = {"p": {"s__C": [0.05, 5.0]}}
    kw = {
        "paradigm": p,
        "datasets": [ds],
        "random_state": 7,
        "overwrite": True,
        "hdf5_path": str(tmp_path),
    }
    ev = cls(**kw, inner_cv=_SpyGroupCV(base_cv, recs))
    df = (
        ev.process({"p": pipe}, param_grid=grid)
        if via_proc
        else pd.DataFrame(
            list(ev.evaluate(ds, {"p": pipe}, grid, p.make_process_pipelines(ds)[0]))
        )
    )
    assert len(recs) == 12 and all(tr and va and tr.isdisjoint(va) for tr, va in recs)
    for subj in [None] if is_cs else ds.subject_list:
        X, y, meta = p.get_data(ds, subjects=None if subj is None else [subj])
        grp, sess = (
            meta["subject" if is_cs else "session"].to_numpy(),
            meta["session"].to_numpy(),
        )
        for held in np.unique(grp):
            tr, te, le = grp != held, grp == held, LabelEncoder()
            gs = GridSearchCV(
                clone(pipe),
                grid["p"],
                cv=clone(base_cv, safe=False),
                scoring=p.scoring,
                refit=True,
            )
            gs.fit(X[tr], le.fit_transform(y[tr]), groups=grp[tr])
            for s in np.unique(sess[te]) if is_cs else [held]:
                m = te & (sess == s) if is_cs else te
                exp = roc_auc_score(le.transform(y[m]), gs.decision_function(X[m]))
                sv = str(held if is_cs else subj) if via_proc else subj
                act = df[
                    (df["subject"] == sv) & (df["session"] == (str(s) if via_proc else s))
                ]["score"].item()
                assert act == pytest.approx(
                    float(np.float32(exp)) if via_proc else exp, abs=1e-12
                )


@pytest.mark.parametrize("gspec", ["session", lambda md: md["session"].to_numpy()])
def test_custom_groups_and_cache_isolation(tmp_path, gspec):
    ds, p, (pipes, grid), recs = _ds(2, 3, seed=11), FakeImageryParadigm(), _dummy(), []
    ev = CrossSubjectEvaluation(
        p,
        [ds],
        cv_class=LeaveOneGroupOut,
        groups=gspec,
        overwrite=True,
        hdf5_path=str(tmp_path / "g"),
        inner_cv=_SpyGroupCV(LeaveOneGroupOut(), recs),
    )
    ev.process(pipes, param_grid=grid)
    assert len(recs) == 6 and all(
        tr.isdisjoint(va) and (tr | va).issubset({"0", "1", "2"}) for tr, va in recs
    )
    if gspec == "session":
        ds4, cdir = _ds(4, 2, seed=19), str(tmp_path / "c")
        kw = {
            "paradigm": p,
            "datasets": [ds4],
            "random_state": 19,
            "overwrite": False,
            "hdf5_path": cdir,
        }
        e0, eg = (
            CrossSubjectEvaluation(**kw),
            CrossSubjectEvaluation(**kw, inner_cv=GroupKFold(3)),
        )
        e0.process(pipes, param_grid=grid)
        k0 = e0.results._score_key
        eg._set_score_context(grid, ds4)
        assert eg.results._score_key != k0
        e0._set_score_context(None, ds4)
        eg._set_score_context(None, ds4)
        assert e0.results._score_key == eg.results._score_key
        eg._set_score_context(grid, ds4)
        eg.process(pipes, param_grid=grid)
        eh = CrossSubjectEvaluation(**kw, inner_cv=GroupKFold(3))
        eh._set_score_context(grid, ds4)
        assert (
            eh.results.batch_not_yet_computed(
                pipes, ds4, ds4.subject_list, p.make_process_pipelines(ds4)[0]
            )
            == {}
        )


@pytest.mark.parametrize("via_proc", [True, False])
def test_within_session_and_within_subject_inner_cv(tmp_path, via_proc):
    p, (pipes, grid), ds = FakeImageryParadigm(), _dummy(), _ds(1, 1, 2, seed=5)
    ng, rg = [], []
    for tag, icv in [
        ("ng", _SpyCV(StratifiedKFold(2), ng)),
        ("int", 2),
        ("grp", _SpyGroupCV(GroupKFold(2), rg)),
    ]:
        ev = WithinSessionEvaluation(
            p,
            [ds],
            n_splits=2,
            random_state=5,
            overwrite=True,
            hdf5_path=str(tmp_path / tag),
            inner_cv=icv,
        )
        out = (
            ev.process(pipes, param_grid=grid)
            if via_proc
            else list(ev.evaluate(ds, pipes, grid, p.make_process_pipelines(ds)[0]))
        )
        assert len(out) == 1
    assert len(ng) == 2 and all(g is None for g in ng)
    assert len(rg) == 4 and all(
        tr.isdisjoint(va) and (tr | va) == {"0", "1"} for tr, va in rg
    )
    if via_proc:
        for nr, ns, er, eg in [
            (1, 2, 4, {'["0","0"]', '["1","0"]'}),
            (2, 3, 6, {'["0","0"]', '["0","1"]', '["1","0"]', '["1","1"]'}),
        ]:
            recs, dsw = [], _ds(1, 2, nr, seed=3)
            ev = WithinSubjectEvaluation(
                p,
                [dsw],
                n_splits=2,
                random_state=3,
                overwrite=True,
                hdf5_path=str(tmp_path / f"w{nr}"),
                inner_cv=_SpyGroupCV(GroupKFold(ns), recs),
            )
            assert (
                len(ev.process(pipes, param_grid=grid)) == 2
                and len(recs) == er
                and all(tr.isdisjoint(va) and (tr | va) == eg for tr, va in recs)
            )


def test_parallel_stateful_rng_and_metadata_routing(tmp_path):
    ds, p, pipe, grid = (
        _ds(4, 2, seed=21),
        FakeImageryParadigm(),
        _svc(),
        {"p": {"s__C": [0.05, 5.0]}},
    )
    for name, fn in [
        ("g", lambda: GroupKFold(3)),
        (
            "s",
            lambda: StratifiedGroupKFold(
                3, shuffle=True, random_state=np.random.RandomState(0)
            ),
        ),
    ]:
        dfs = [
            CrossSubjectEvaluation(
                p,
                [ds],
                n_jobs=nj,
                random_state=21,
                overwrite=True,
                hdf5_path=str(tmp_path / f"{name}{nj}"),
                inner_cv=fn(),
            )
            .process({"p": pipe}, param_grid=grid)
            .sort_values(["subject", "session"])
            .reset_index(drop=True)
            for nj in (1, 2)
        ]
        pd.testing.assert_series_equal(dfs[0]["score"], dfs[1]["score"])
    with config_context(enable_metadata_routing=True):
        routed = Pipeline([("clf", _DeviceClf().set_fit_request(device=True))])
    recs = []
    ev = CrossSubjectEvaluation(
        p,
        [ds],
        overwrite=True,
        hdf5_path=str(tmp_path / "m"),
        inner_cv=_SpyGroupCV(GroupKFold(3), recs),
    )
    assert (
        len(ev.process({"p": routed}, param_grid={"p": {"clf__bias": [-1.0, 1.0]}})) == 8
        and len(recs) == 12
    )


@pytest.mark.parametrize(
    "bad,exc",
    [
        (GroupKFold, TypeError),
        (True, TypeError),
        (False, TypeError),
        (0, ValueError),
        (1, ValueError),
        (-1, ValueError),
        (np.int64(1), ValueError),
        ("x", TypeError),
        (b"x", TypeError),
        (3.5, TypeError),
        ("gen", TypeError),
    ],
)
def test_inner_cv_validation_and_too_few_groups(tmp_path, bad, exc):
    ds, p = _ds(3, 2, seed=9), FakeImageryParadigm()
    val = (
        ((np.array([0, 1]), np.array([2, 3])) for _ in range(2)) if bad == "gen" else bad
    )
    with pytest.raises(exc, match="inner_cv"):
        CrossSubjectEvaluation(p, [ds], error_score=np.nan, inner_cv=val)
    if bad == 0:
        pipes, grid = _dummy()
        ev = CrossSubjectEvaluation(
            p, [ds], overwrite=True, hdf5_path=str(tmp_path), inner_cv=GroupKFold(3)
        )
        with pytest.raises(ValueError, match="greater than the number of groups"):
            ev.process(pipes, param_grid=grid)
