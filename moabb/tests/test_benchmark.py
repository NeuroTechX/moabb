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


def _postprocess_scale_offset(X):
    return X * 2.0 + 100.0


def _postprocess_square(X):
    return X**2


def _mean_over_time(X):
    return X.mean(axis=-1)


def test_benchmark_postprocess_pipeline_transforms_data(tmp_path):
    """Passing postprocess_pipeline to benchmark() transforms data before classification."""
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    ds = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    seen = {}

    class SpyLDA(LinearDiscriminantAnalysis):
        def fit(self, X, y):
            seen["shape"] = X.shape
            seen["mean"] = float(np.mean(X))
            return super().fit(X, y)

    invocations = []

    def tracking_shift(X):
        invocations.append(X.shape)
        return X + 1e5

    benchmark(
        pipelines=[
            {
                "name": "Spy",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(FunctionTransformer(_mean_over_time), SpyLDA()),
            }
        ],
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / "res_shift"),
        output=str(tmp_path / "out_shift"),
        n_jobs=1,
        overwrite=True,
        postprocess_pipeline=FunctionTransformer(tracking_shift),
    )
    assert len(invocations) == 1
    assert seen["mean"] > 5e4

    # Equivalent covariance extraction via postprocess_pipeline matches in-pipeline Covariances.
    cov = Covariances("oas")
    res_inline = benchmark(
        pipelines=[
            {
                "name": "CovCspLda",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(cov, CSP(2), LinearDiscriminantAnalysis()),
            }
        ],
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / "res_inline"),
        output=str(tmp_path / "out_inline"),
        n_jobs=1,
        overwrite=True,
    )
    res_post = benchmark(
        pipelines=[
            {
                "name": "CspLda",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(CSP(2), LinearDiscriminantAnalysis()),
            }
        ],
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / "res_post"),
        output=str(tmp_path / "out_post"),
        n_jobs=1,
        overwrite=True,
        postprocess_pipeline=cov,
    )
    np.testing.assert_allclose(res_inline["score"], res_post["score"])


def test_benchmark_postprocess_pipeline_cache_isolation(tmp_path, monkeypatch):
    """Changing postprocess_pipeline in a reused results dir recomputes instead of returning stale scores."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    from moabb.pipelines import LogVariance

    ds = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    shared_results = tmp_path / "shared_results"
    common = {
        "pipelines": [
            {
                "name": "LogVarLDA",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(LogVariance(), LinearDiscriminantAnalysis()),
            }
        ],
        "evaluations": ["WithinSession"],
        "include_datasets": [ds],
        "output": str(tmp_path / "out"),
        "n_jobs": 1,
        "overwrite": False,
    }

    # 1. Default run (postprocess_pipeline=None)
    res_default = benchmark(**common, results=str(shared_results))

    # 2. Custom postprocess_pipeline #1 in the SAME results dir
    res_shift = benchmark(
        **common,
        results=str(shared_results),
        postprocess_pipeline=FunctionTransformer(_postprocess_scale_offset),
    )

    # 3. Custom postprocess_pipeline #2 (same class FunctionTransformer, different func)
    #    Must NOT return stale scores from run 1 or run 2, and must match an empty results dir.
    res_square_reused = benchmark(
        **common,
        results=str(shared_results),
        postprocess_pipeline=FunctionTransformer(_postprocess_square),
    )
    res_square_fresh = benchmark(
        **common,
        results=str(tmp_path / "fresh_results"),
        postprocess_pipeline=FunctionTransformer(_postprocess_square),
    )

    assert not np.allclose(res_default["score"], res_square_reused["score"])
    assert not np.allclose(res_shift["score"], res_square_reused["score"])
    np.testing.assert_allclose(res_square_reused["score"], res_square_fresh["score"])

    # 4. Repeating the exact same postprocess_pipeline hits the cache without reading EEG.
    def unexpected_read(*args, **kwargs):
        pytest.fail("Cached postprocess_pipeline rerun tried to load EEG")

    monkeypatch.setattr(ds, "get_data", unexpected_read)
    res_square_cached = benchmark(
        **common,
        results=str(shared_results),
        postprocess_pipeline=FunctionTransformer(_postprocess_square),
    )
    pd.testing.assert_frame_equal(res_square_cached, res_square_reused, check_exact=True)


def test_benchmark_per_pipeline_postprocess_and_yaml(tmp_path):
    """Per-pipeline postprocess_pipeline (dict or YAML) overrides global default."""
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    ds = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    seen_stats = {}

    class StatsRecorder(LinearDiscriminantAnalysis):
        def __init__(self, tag="default"):
            super().__init__()
            self.tag = tag

        def fit(self, X, y):
            seen_stats[self.tag] = (X.shape, float(np.mean(X)))
            return super().fit(X, y)

    # Dict configs: one uses Covariances postprocess, one inherits global, one opts out with None.
    res = benchmark(
        pipelines=[
            {
                "name": "WithCovPost",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(CSP(2), StatsRecorder(tag="cov")),
                "postprocess_pipeline": Covariances("oas"),
            },
            {
                "name": "InheritsGlobal",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(
                    FunctionTransformer(_mean_over_time), StatsRecorder(tag="global")
                ),
            },
            {
                "name": "OptOut",
                "paradigms": ["FakeImageryParadigm"],
                "pipeline": make_pipeline(
                    FunctionTransformer(_mean_over_time), StatsRecorder(tag="optout")
                ),
                "postprocess_pipeline": None,
            },
        ],
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / "res_dict"),
        output=str(tmp_path / "out_dict"),
        n_jobs=1,
        overwrite=True,
        postprocess_pipeline=FunctionTransformer(_postprocess_scale_offset),
    )
    assert set(res["pipeline"]) == {"WithCovPost", "InheritsGlobal", "OptOut"}
    assert seen_stats["cov"][0][1] == 2
    assert seen_stats["global"][0][1] == 3
    assert seen_stats["optout"][0][1] == 3
    # InheritsGlobal got +100 offset from global postprocess_pipeline; OptOut did not.
    assert seen_stats["global"][1] > 50.0
    assert abs(seen_stats["optout"][1]) < 50.0

    # YAML config specifying postprocess_pipeline
    yml = tmp_path / "cov_csp.yml"
    yml.write_text(
        """
name: YAMLPostCov
paradigms:
  - FakeImageryParadigm
postprocess_pipeline:
  - name: Covariances
    from: pyriemann.estimation
    parameters:
      estimator: oas
pipeline:
  - name: CSP
    from: pyriemann.spatialfilters
    parameters:
      nfilter: 2
  - name: LinearDiscriminantAnalysis
    from: sklearn.discriminant_analysis
"""
    )
    res_yaml = benchmark(
        pipelines=str(yml),
        evaluations=["WithinSession"],
        include_datasets=[ds],
        results=str(tmp_path / "res_yaml"),
        output=str(tmp_path / "out_yaml"),
        n_jobs=1,
        overwrite=True,
    )
    assert list(res_yaml["pipeline"]) == ["YAMLPostCov"]
    cov_row = res.loc[res["pipeline"] == "WithCovPost", "score"].to_numpy()
    np.testing.assert_allclose(res_yaml["score"].to_numpy(), cov_row)


@pytest.mark.parametrize(
    "bad_pp", ["not_a_pipeline", 123, DummyClassifier(), "pipeline_without_transform"]
)
def test_benchmark_invalid_postprocess_pipeline_raises(tmp_path, bad_pp):
    """Invalid postprocess_pipeline raises a clear TypeError in benchmark and process."""
    from sklearn.pipeline import make_pipeline

    from moabb.evaluations import WithinSessionEvaluation

    if bad_pp == "pipeline_without_transform":
        bad_pp = make_pipeline(DummyClassifier())

    ds = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    clf = make_pipeline(DummyClassifier())

    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        benchmark(
            pipelines=[
                {"name": "D", "paradigms": ["FakeImageryParadigm"], "pipeline": clf}
            ],
            evaluations=["WithinSession"],
            include_datasets=[ds],
            results=str(tmp_path / "res"),
            output=str(tmp_path / "out"),
            n_jobs=1,
            postprocess_pipeline=bad_pp,
        )

    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        benchmark(
            pipelines=[
                {
                    "name": "D",
                    "paradigms": ["FakeImageryParadigm"],
                    "pipeline": clf,
                    "postprocess_pipeline": bad_pp,
                }
            ],
            evaluations=["WithinSession"],
            include_datasets=[ds],
            results=str(tmp_path / "res"),
            output=str(tmp_path / "out"),
            n_jobs=1,
        )

    ev = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(), datasets=[ds], hdf5_path=str(tmp_path / "ev")
    )
    with pytest.raises(TypeError, match="postprocess_pipeline must be"):
        ev.process({"D": clf}, postprocess_pipeline=bad_pp)
