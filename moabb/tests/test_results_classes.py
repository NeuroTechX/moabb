"""Tests for recording evaluated class labels in Results HDF5 and CSV output (#370)."""

from collections import OrderedDict

import h5py
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from moabb import benchmark
from moabb.analysis import Results
from moabb.datasets.fake import FakeDataset
from moabb.evaluations import (
    CrossSessionEvaluation,
    CrossSubjectEvaluation,
    WithinSessionEvaluation,
    WithinSubjectEvaluation,
)
from moabb.evaluations.splitters import LearningCurveSplitter
from moabb.paradigms import SSVEP, FakeImageryParadigm, FakeP300Paradigm, MotorImagery


def _dummy_pipelines():
    return OrderedDict([("dummy", DummyClassifier(strategy="most_frequent"))])


@pytest.mark.parametrize(
    "eval_cls",
    [
        WithinSessionEvaluation,
        CrossSessionEvaluation,
        CrossSubjectEvaluation,
        WithinSubjectEvaluation,
    ],
)
@pytest.mark.parametrize(
    "paradigm_factory, dataset_factory, expected_classes",
    [
        (
            lambda: FakeImageryParadigm(),
            lambda: FakeDataset(
                ["right_hand", "left_hand"],
                paradigm="imagery",
                n_subjects=2,
                n_sessions=2,
                n_runs=1,
                seed=7,
            ),
            "left_hand,right_hand",
        ),
        (
            lambda: MotorImagery(n_classes=4),
            lambda: FakeDataset(
                ["tongue", "left_hand", "feet", "right_hand"],
                paradigm="imagery",
                n_subjects=2,
                n_sessions=2,
                n_runs=1,
                seed=7,
            ),
            "feet,left_hand,right_hand,tongue",
        ),
        (
            lambda: FakeP300Paradigm(),
            lambda: FakeDataset(
                ["Target", "NonTarget"],
                paradigm="p300",
                n_subjects=2,
                n_sessions=2,
                n_runs=1,
                seed=7,
            ),
            "NonTarget,Target",
        ),
        (
            lambda: SSVEP(n_classes=3),
            lambda: FakeDataset(
                ["15", "13", "17"],
                paradigm="ssvep",
                n_subjects=2,
                n_sessions=2,
                n_runs=1,
                seed=7,
            ),
            "13,15,17",
        ),
    ],
    ids=["binary_mi", "multiclass_mi", "p300", "ssvep"],
)
def test_evaluations_record_classes_in_evaluate_and_process(
    tmp_path, eval_cls, paradigm_factory, dataset_factory, expected_classes
):
    """All evaluation classes emit canonical sorted classes in evaluate() and process()."""
    paradigm = paradigm_factory()
    dataset = dataset_factory()
    pipes = _dummy_pipelines()

    evaluation = eval_cls(
        paradigm=paradigm,
        datasets=[dataset],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=42,
        n_jobs=1,
    )

    process_pipeline = paradigm.make_process_pipelines(dataset)[0]
    eval_rows = list(
        evaluation.evaluate(
            dataset, pipes, param_grid=None, process_pipeline=process_pipeline
        )
    )
    assert len(eval_rows) > 0
    assert all(row["classes"] == expected_classes for row in eval_rows)

    df = evaluation.process(pipes)
    assert "classes" in df.columns
    assert len(df) > 0
    assert (df["classes"] == expected_classes).all()

    # HDF5 round-trip preserves classes cleanly.
    reloaded = evaluation.results.to_dataframe()
    assert "classes" in reloaded.columns
    assert (reloaded["classes"] == expected_classes).all()

    # CSV round-trip preserves classes cleanly.
    csv_path = tmp_path / "results.csv"
    df.to_csv(csv_path)
    from_csv = pd.read_csv(csv_path, index_col=0)
    assert (from_csv["classes"] == expected_classes).all()


def test_different_event_subsets_distinguished_in_csv(tmp_path):
    """Runs with the same n_classes but different event subsets are distinguishable."""
    dataset = FakeDataset(
        ["left_hand", "right_hand", "feet"],
        paradigm="imagery",
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        seed=11,
    )
    pipes = _dummy_pipelines()

    df_lr = WithinSessionEvaluation(
        paradigm=MotorImagery(events=["left_hand", "right_hand"], n_classes=2),
        datasets=[dataset],
        hdf5_path=str(tmp_path / "lr"),
        overwrite=True,
        random_state=42,
    ).process(pipes)

    df_lf = WithinSessionEvaluation(
        paradigm=MotorImagery(events=["left_hand", "feet"], n_classes=2),
        datasets=[dataset],
        hdf5_path=str(tmp_path / "lf"),
        overwrite=True,
        random_state=42,
    ).process(pipes)

    combined = pd.concat([df_lr, df_lf], ignore_index=True)
    csv_path = tmp_path / "combined.csv"
    combined.to_csv(csv_path)
    reloaded = pd.read_csv(csv_path, index_col=0)

    assert (reloaded["n_classes"] == 2).all()
    assert set(reloaded["classes"]) == {"left_hand,right_hand", "feet,left_hand"}


def test_per_split_learning_curve_records_classes(tmp_path):
    """Per-split evaluation path (LearningCurveSplitter) records classes in evaluate() and process()."""
    dataset = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    paradigm = FakeImageryParadigm()
    pipes = _dummy_pipelines()
    evaluation = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[dataset],
        cv_class=LearningCurveSplitter,
        cv_kwargs={
            "data_size": {"policy": "ratio", "value": np.array([0.5])},
            "n_perms": np.array([2]),
        },
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=42,
    )
    process_pipeline = paradigm.make_process_pipelines(dataset)[0]
    eval_rows = list(
        evaluation.evaluate(
            dataset, pipes, param_grid=None, process_pipeline=process_pipeline
        )
    )
    assert len(eval_rows) == 2
    assert all(row["classes"] == "left_hand,right_hand" for row in eval_rows)

    df = evaluation.process(pipes)
    assert (df["classes"] == "left_hand,right_hand").all()


def test_benchmark_exports_classes_to_csv_and_reuses_cache(tmp_path, monkeypatch):
    """benchmark() writes classes into analysis/data.csv and preserves them on cache hit."""
    dataset = FakeDataset(
        ["13", "15"], paradigm="ssvep", n_subjects=2, n_sessions=1, n_runs=1, seed=42
    )
    options = {
        "pipelines": [
            {
                "name": "dummy",
                "paradigms": ["SSVEP"],
                "pipeline": DummyClassifier(strategy="most_frequent"),
            }
        ],
        "evaluations": ["WithinSession"],
        "include_datasets": [dataset],
        "results": str(tmp_path / "results"),
        "output": str(tmp_path / "output"),
        "n_jobs": 1,
    }
    fresh = benchmark(**options, overwrite=True)
    assert "classes" in fresh.columns
    assert (fresh["classes"] == "13,15").all()

    csv_df = pd.read_csv(
        tmp_path / "output" / "SSVEP" / "analysis" / "data.csv",
        index_col=0,
        dtype={"subject": str, "session": str},
    )
    assert "classes" in csv_df.columns
    assert (csv_df["classes"] == "13,15").all()

    # Cache hit returns identical results including classes without loading EEG.
    def fail_get_data(*args, **kwargs):
        pytest.fail("Cache hit unexpectedly reloaded dataset")

    monkeypatch.setattr(dataset, "get_data", fail_get_data)
    cached = benchmark(**options, overwrite=False)
    pd.testing.assert_frame_equal(cached, fresh, check_exact=True)


def test_legacy_hdf5_without_classes_readable_and_appendable(tmp_path):
    """Legacy HDF5 files lacking the classes dataset remain readable and cache-compatible."""
    dataset = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    pipes = _dummy_pipelines()

    # Compute subject 1, then strip the file down to a legacy HDF5 schema without classes.
    dataset.subject_list = [1]
    ev1 = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=42,
    )
    ev1.process(pipes)

    with h5py.File(ev1.results.filepath, "r+") as f:
        ppline_grp = next(iter(f.values()))
        dset = ppline_grp[dataset.code]
        if "classes" in dset:
            del dset["classes"]
        if "codecarbon_task_name" in dset:
            del dset["codecarbon_task_name"]
        legacy_data = dset["data"][:, :3]
        del dset["data"]
        dset.create_dataset("data", data=legacy_data, maxshape=(None, 3))
        del dset.attrs["columns"]
        dset.attrs["columns"] = ["score", "time", "samples"]

    # Pure legacy read must succeed and populate missing columns with NaN.
    legacy_df = ev1.results.to_dataframe()
    assert len(legacy_df) == 1
    assert "classes" in legacy_df.columns
    assert legacy_df["classes"].isna().all()
    assert legacy_df["samples_test"].isna().all()
    assert legacy_df["n_classes"].isna().all()

    # Cache hit on legacy subject 1 + new computation for subject 2 must work cleanly.
    dataset.subject_list = [1, 2]
    ev2 = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=str(tmp_path),
        overwrite=False,
        random_state=42,
    )
    # Subject 1 is already cached (cache key unchanged); only subject 2 needs computation.
    process_pipeline = ev2.paradigm.make_process_pipelines(dataset)[0]
    work_plan = ev2.results.batch_not_yet_computed(
        pipes, dataset, dataset.subject_list, process_pipeline
    )
    assert list(work_plan.keys()) == [2]

    partial = ev2.process(pipes)
    complete = ev2.process(pipes)
    pd.testing.assert_frame_equal(partial, complete, check_exact=True)

    by_subj = partial.set_index("subject")["classes"]
    assert pd.isna(by_subj["1"])
    assert by_subj["2"] == "left_hand,right_hand"


def test_mixed_legacy_and_new_groups_in_single_hdf5(tmp_path):
    """A file containing both a legacy group (no classes) and a new group exports cleanly."""
    dataset = FakeDataset(
        ["left_hand", "right_hand"],
        paradigm="imagery",
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        seed=42,
    )
    pipes = OrderedDict(
        [
            ("legacy_pipe", DummyClassifier(strategy="prior")),
            ("new_pipe", DummyClassifier(strategy="most_frequent")),
        ]
    )
    evaluation = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[dataset],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=42,
    )
    evaluation.process(pipes)

    # Remove classes dataset from legacy_pipe only.
    with h5py.File(evaluation.results.filepath, "r+") as f:
        for grp in f.values():
            if grp.attrs["name"] == "legacy_pipe" and "classes" in grp[dataset.code]:
                del grp[dataset.code]["classes"]

    df = evaluation.results.to_dataframe()
    by_pipe = df.set_index("pipeline")["classes"]
    assert pd.isna(by_pipe["legacy_pipe"])
    assert by_pipe["new_pipe"] == "left_hand,right_hand"


def test_mne_labels_epochs_evaluation_records_classes(tmp_path):
    """Evaluations with return_epochs=True and mne_labels=True record the same classes."""
    from moabb.pipelines import SSVEP_CCA

    dataset = FakeDataset(
        ["13", "15"], paradigm="ssvep", n_subjects=1, n_sessions=1, n_runs=1, seed=42
    )
    evaluation = WithinSessionEvaluation(
        paradigm=SSVEP(n_classes=2),
        datasets=[dataset],
        hdf5_path=str(tmp_path),
        overwrite=True,
        return_epochs=True,
        mne_labels=True,
        random_state=42,
    )
    df = evaluation.process(OrderedDict([("cca", SSVEP_CCA())]))
    assert (df["classes"] == "13,15").all()


def test_results_add_missing_or_null_classes_reads_as_nan(tmp_path):
    """Missing, None, or NaN classes in Results.add() round-trip as NaN, never 'None'/'nan'."""
    dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=1)
    store = Results(
        evaluation_class=WithinSessionEvaluation,
        paradigm_class=FakeImageryParadigm,
        hdf5_path=str(tmp_path),
        overwrite=True,
    )
    base_row = {
        "time": 0.1,
        "dataset": dataset,
        "session": "0",
        "score": 0.5,
        "n_samples": 20,
        "n_channels": 3,
    }
    rows = [
        dict(base_row, subject=1),
        dict(base_row, subject=2, classes=None),
        dict(base_row, subject=3, classes=np.nan),
    ]
    pipes = _dummy_pipelines()
    store.add({"dummy": rows}, pipes, "process")
    df = store.to_dataframe()
    assert df["classes"].isna().all()
