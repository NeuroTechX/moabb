import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier

from moabb import benchmark
from moabb.datasets.fake import FakeDataset
from moabb.evaluations.base import optuna_available
from moabb.paradigms import FakeImageryParadigm, FakeP300Paradigm


def test_display_results_scans_each_label_column_once(monkeypatch):
    from moabb.benchmark import _display_results

    frame = pd.DataFrame(
        {
            "dataset": ["second", "first", "second"],
            "evaluation": ["within", "cross", "within"],
            "pipeline": ["B", "A", "B"],
            "score": [0.25, 1.0, 0.75],
            "carbon_emission": [0.0, 0.0, 0.0],
        }
    )
    scans = []
    unique = pd.Series.unique

    def count(series):
        scans.append(series.name)
        return unique(series)

    tables = []
    monkeypatch.setattr(pd.Series, "unique", count)
    monkeypatch.setattr("builtins.print", tables.append)
    _display_results(frame)
    assert sorted(scans) == ["dataset", "evaluation", "pipeline"]
    table = tables[0]
    assert list(table["dataset"]) == ["second"] * 4 + ["first"] * 4
    assert list(table["pipeline"]) == ["B", "B", "A", "A"] * 2
    assert list(table["evaluation"]) == ["within", "cross"] * 4
    assert list(table["avg score"].dropna()) == [0.5, 1.0]


class TestBenchmark:
    @classmethod
    def setup_class(cls):
        cls.pp_dir = Path.cwd() / Path("moabb/tests/test_pipelines/")

    @classmethod
    def teardown_class(cls):
        rep_dir = Path.cwd() / Path("benchmark/")
        shutil.rmtree(rep_dir)

    def test_benchmark_strdataset(self):
        res = benchmark(
            pipelines=str(self.pp_dir),
            evaluations=["WithinSession"],
            paradigms=["FakeP300Paradigm", "FakeImageryParadigm"],
            include_datasets=[
                "FakeDataset-p300-10-2--60-60--120-120--target-nontarget--c3-cz-c4",
                "FakeDataset-imagery-10-2--60-60--120-120--lefthand-righthand--c3-cz-c4",
            ],
            overwrite=True,
        )
        assert len(res) == 60

    def test_benchmark_objdataset(self):
        res = benchmark(
            pipelines=str(self.pp_dir),
            evaluations=["WithinSession"],
            include_datasets=[
                FakeDataset(
                    ["left_hand", "right_hand"], paradigm="imagery", n_subjects=2
                ),
                FakeDataset(["Target", "NonTarget"], paradigm="p300", n_subjects=2),
                FakeDataset(["13", "15"], paradigm="ssvep", n_subjects=2),
                FakeDataset(["1.0", "0.0"], paradigm="cvep", n_subjects=2),
            ],
            overwrite=True,
        )
        assert len(res) == 16

    def test_nodataset(self):
        with pytest.raises(Exception):  # noqa: B017
            benchmark(
                pipelines=str(self.pp_dir),
                exclude_datasets=["NonExistingDatasetCode"],
                overwrite=True,
            )

    def test_selectparadigm(self):
        ds_imagery = FakeImageryParadigm().datasets[0]
        ds_p300 = FakeP300Paradigm().datasets[0]
        res = benchmark(
            pipelines=str(self.pp_dir),
            evaluations=["WithinSession"],
            paradigms=["FakeImageryParadigm"],
            include_datasets=[ds_imagery, ds_p300],
            overwrite=True,
        )
        # Flattened process path no longer produces the previous inflated count.
        assert len(res) == 80

    def test_include_exclude(self):
        with pytest.raises(ValueError):
            benchmark(
                pipelines=str(self.pp_dir),
                include_datasets=["Dataset1"],
                exclude_datasets=["Dataset2"],
                overwrite=True,
            )

    def test_include_unique(self):
        with pytest.raises(ValueError):
            benchmark(
                pipelines=str(self.pp_dir),
                include_datasets=["Dataset1", "Dataset1"],
                overwrite=True,
            )

    def test_include_two_types(self):
        with pytest.raises(TypeError):
            benchmark(
                pipelines=str(self.pp_dir),
                include_datasets=[
                    "Dataset1",
                    FakeDataset(["left_hand", "right_hand"], paradigm="imagery"),
                ],
                overwrite=True,
            )

    def test_optuna(self):
        if not optuna_available:
            pytest.skip("Optuna is not installed")
        ds = FakeImageryParadigm().datasets[0]
        res = benchmark(
            pipelines=str(self.pp_dir),
            evaluations=["WithinSession"],
            paradigms=["FakeImageryParadigm"],
            include_datasets=[ds],
            overwrite=True,
            optuna=True,
        )
        # Flattened process path no longer produces the previous inflated count.
        assert len(res) == 80


def test_include_datasets_keeps_user_instances():
    """Dataset objects in include_datasets are used as given, not re-created."""
    from moabb.benchmark import _inc_exc_datasets
    from moabb.datasets import BNCI2014_001, Zhou2016

    fresh = [BNCI2014_001(), Zhou2016()]
    user = BNCI2014_001()
    user.subject_list = [1, 2]  # a caller customisation

    selected = _inc_exc_datasets(fresh, "LeftRightImagery", [user], None)
    assert len(selected) == 1
    assert selected[0] is user
    assert selected[0].subject_list == [1, 2]

    # Codes still select the paradigm's own instances.
    by_code = _inc_exc_datasets(fresh, "LeftRightImagery", ["BNCI2014-001"], None)
    assert by_code[0] is fresh[0]


@pytest.mark.parametrize("others", [{"Prior": DummyClassifier()}, {}])
def test_failed_pipeline_does_not_stop_the_benchmark(tmp_path, others):
    """It gets ``error_score``, and the report is written without it."""
    pipelines = {"LDA": LinearDiscriminantAnalysis(), **others}  # LDA refuses epochs
    options = {
        "pipelines": [
            {"name": name, "paradigms": ["LeftRightImagery"], "pipeline": pipeline}
            for name, pipeline in pipelines.items()
        ],
        "evaluations": ["CrossSubject"],
        "include_datasets": [FakeDataset(["left_hand", "right_hand"], n_subjects=2)],
        "results": str(tmp_path),
        "output": str(tmp_path),
        "n_jobs": 1,
        "plot": True,
    }
    with pytest.raises(ValueError, match="LinearDiscriminantAnalysis"):
        benchmark(**options)

    results = benchmark(**options, error_score=np.nan)
    assert set(results.loc[results["score"].isna(), "pipeline"]) == {"LDA"}
    assert set(results.loc[results["score"].notna(), "pipeline"]) == set(others)


def test_epoch_pipelines_routed_by_type_not_name(tmp_path):
    """A template SSVEP classifier keeps its frequency labels under any name."""
    from moabb.datasets.fake import FakeDataset
    from moabb.pipelines.classification import SSVEP_CCA

    ds = FakeDataset(["13", "15"], n_sessions=1, n_runs=1, n_subjects=1, paradigm="ssvep")
    seen = {}

    class SpyCCA(SSVEP_CCA):
        def fit(self, X, y):
            seen["labels"] = sorted(set(map(str, y)))
            return super().fit(X, y)

    benchmark(
        pipelines=[{"name": "MyCCA", "paradigms": ["SSVEP"], "pipeline": SpyCCA()}],
        evaluations=["WithinSession"],
        paradigms=["SSVEP"],
        include_datasets=[ds],
        results=str(tmp_path / "res"),
        output=str(tmp_path / "out"),
        n_jobs=1,
        overwrite=True,
    )
    # Routed to the epochs branch (mne_labels=True): CCA sees the stimulus
    # frequencies, not label-encoded integers 0/1.
    assert seen["labels"] == ["13", "15"]


@pytest.mark.parametrize(
    "evaluations", [["WithinSession"], ["WithinSession", "CrossSubject"]]
)
def test_reports_and_saved_scores_keep_all_pipeline_groups(
    tmp_path, monkeypatch, evaluations
):
    import pandas as pd
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline

    from moabb.pipelines import SSVEP_CCA, LogVariance

    ds = FakeDataset(
        ["13", "15"], paradigm="ssvep", n_subjects=2, n_sessions=2, n_runs=1, seed=42
    )
    options = {
        "pipelines": [
            {"name": "epochs", "paradigms": ["SSVEP"], "pipeline": SSVEP_CCA()},
            {
                "name": "array",
                "paradigms": ["SSVEP"],
                "pipeline": make_pipeline(LogVariance(), LinearDiscriminantAnalysis()),
            },
        ],
        "evaluations": evaluations,
        "include_datasets": [ds],
        "results": tmp_path / "scores",
        "output": tmp_path / "out",
        "n_splits": 2,
        "n_jobs": 1,
    }
    fresh = benchmark(**options, overwrite=True)
    for evaluation in evaluations:
        folder = options["output"]
        if len(evaluations) > 1:
            folder /= evaluation
        report = pd.read_csv(
            folder / "SSVEP" / "analysis" / "data.csv",
            index_col=0,
            dtype={"subject": str, "session": str},
        )
        expected = fresh.loc[fresh.evaluation == evaluation]
        assert set(expected.pipeline) == {"epochs", "array"}
        pd.testing.assert_frame_equal(report, expected, check_dtype=False)

    def unexpected_read(*args, **kwargs):
        pytest.fail("A complete saved-score rerun tried to load EEG")

    monkeypatch.setattr(ds, "get_data", unexpected_read)
    pd.testing.assert_frame_equal(benchmark(**options), fresh, check_exact=True)


@pytest.mark.parametrize(
    "name",
    [
        "SSVEP_CCA",
        "SSVEP_MSI",
        "SSVEP_TRCA",
        "SSVEP_MsetCCA",
        "SSVEP_MsetCCA_R",
        "SSVEP_itCCA",
        "SSVEP_eCCA",
        "SSVEP_ttCCA",
        "SSVEP_TRCA_R",
        "SSVEP_SSCOR",
        "SSVEP_TDCA",
    ],
)
def test_every_epochs_only_ssvep_classifier_is_detected(name):
    from moabb.evaluations.utils import _pipeline_requires_epochs
    from moabb.pipelines import classification

    assert _pipeline_requires_epochs(getattr(classification, name)())


def _pp_shift(X):
    return X * 2.0 + 100.0


def _pp_sq(X):
    return X**2


def _pp_mean(X):
    return X.mean(axis=-1)


def _pp_ds():
    return FakeDataset(
        ["left_hand", "right_hand"], n_subjects=1, n_sessions=1, n_runs=1, seed=42
    )


def _pp_run(tmp_path, tag, pipes, ds, **kw):
    return benchmark(
        pipelines=pipes,
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / f"r_{tag}"),
        output=str(tmp_path / f"o_{tag}"),
        n_jobs=1,
        **kw,
    )


def _pp_cfg(name, pipe, **extra):
    return {"name": name, "paradigms": ["FakeImageryParadigm"], "pipeline": pipe, **extra}


def test_benchmark_postprocess_pipeline_behavior_and_yaml(tmp_path):
    """Global, per-pipeline, opt-out, and YAML postprocess_pipeline work."""
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import FunctionTransformer as FT

    ds = _pp_ds()
    cov, seen, LDA = Covariances("oas"), {}, LinearDiscriminantAnalysis

    class Spy(LDA):
        def __init__(self, tag="g"):
            super().__init__()
            self.tag = tag

        def fit(self, X, y):
            seen[self.tag] = (X.shape[1], float(np.mean(X)))
            return super().fit(X, y)

    p_in = [_pp_cfg("In", mp(cov, CSP(2), LDA()))]
    p_pp = [_pp_cfg("Pp", mp(CSP(2), LDA()))]
    r_in = _pp_run(tmp_path, "in", p_in, ds, overwrite=True)
    r_pp = _pp_run(tmp_path, "pp", p_pp, ds, overwrite=True, postprocess_pipeline=cov)
    np.testing.assert_allclose(r_in["score"], r_pp["score"])

    pipes = [
        _pp_cfg("WithCov", mp(CSP(2), Spy("cov")), postprocess_pipeline=cov),
        _pp_cfg("Global", mp(FT(_pp_mean), Spy("glob"))),
        _pp_cfg("OptOut", mp(FT(_pp_mean), Spy("out")), postprocess_pipeline=None),
    ]
    res = _pp_run(
        tmp_path, "dict", pipes, ds, overwrite=True, postprocess_pipeline=FT(_pp_shift)
    )
    assert set(res["pipeline"]) == {"WithCov", "Global", "OptOut"}
    assert list(res.index) == list(range(len(res)))
    assert seen["cov"][0] == 2 and seen["glob"][0] == 3 and seen["out"][0] == 3
    assert seen["glob"][1] > 50.0 and abs(seen["out"][1]) < 50.0

    yml = tmp_path / "cov.yml"
    yml.write_text(
        "name: YCov\nparadigms: [FakeImageryParadigm]\npostprocess_pipeline:\n"
        "  - {name: Covariances, from: pyriemann.estimation, parameters: {estimator: oas}}\n"
        "pipeline:\n"
        "  - {name: CSP, from: pyriemann.spatialfilters, parameters: {nfilter: 2}}\n"
        "  - {name: LinearDiscriminantAnalysis, from: sklearn.discriminant_analysis}\n"
    )
    r_yml = _pp_run(tmp_path, "yml", str(yml), ds, overwrite=True)
    assert list(r_yml["pipeline"]) == ["YCov"]
    cov_s = res.loc[res["pipeline"] == "WithCov", "score"].to_numpy()
    np.testing.assert_allclose(r_yml["score"].to_numpy(), cov_s)


def test_benchmark_postprocess_pipeline_cache_isolation(tmp_path, monkeypatch):
    """Changing postprocess_pipeline in a reused results dir recomputes cleanly."""
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import FunctionTransformer as FT

    from moabb.pipelines import LogVariance

    ds = _pp_ds()
    pipes = [_pp_cfg("LV", mp(LogVariance(), LinearDiscriminantAnalysis()))]
    kw = {"overwrite": False}
    r0 = _pp_run(tmp_path, "sh", pipes, ds, **kw)
    r1 = _pp_run(tmp_path, "sh", pipes, ds, postprocess_pipeline=FT(_pp_shift), **kw)
    r2 = _pp_run(tmp_path, "sh", pipes, ds, postprocess_pipeline=FT(_pp_sq), **kw)
    rf = _pp_run(tmp_path, "fr", pipes, ds, postprocess_pipeline=FT(_pp_sq), **kw)
    assert not np.allclose(r0["score"], r2["score"])
    assert not np.allclose(r1["score"], r2["score"])
    np.testing.assert_allclose(r2["score"], rf["score"])

    monkeypatch.setattr(ds, "get_data", lambda *a, **k: pytest.fail("hit EEG"))
    rc = _pp_run(tmp_path, "sh", pipes, ds, postprocess_pipeline=FT(_pp_sq), **kw)
    pd.testing.assert_frame_equal(rc, r2, check_exact=True)


@pytest.mark.parametrize("bad_pp", ["bad", 123, DummyClassifier(), "no_transform"])
def test_benchmark_invalid_postprocess_pipeline_raises(tmp_path, bad_pp):
    """Invalid postprocess_pipeline raises TypeError in benchmark and process."""
    from sklearn.pipeline import make_pipeline as mp

    from moabb.evaluations import WithinSessionEvaluation

    bad = mp(DummyClassifier()) if bad_pp == "no_transform" else bad_pp
    ds, clf = _pp_ds(), mp(DummyClassifier())
    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        _pp_run(tmp_path, "g", [_pp_cfg("D", clf)], ds, postprocess_pipeline=bad)
    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        _pp_run(tmp_path, "p", [_pp_cfg("D", clf, postprocess_pipeline=bad)], ds)
    ev = WithinSessionEvaluation(FakeImageryParadigm(), [ds], hdf5_path=str(tmp_path))
    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        ev.process({"D": clf}, postprocess_pipeline=bad)
