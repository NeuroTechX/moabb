"""Tests for confusion matrix computation and plotting (Issue #498)."""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.dummy import DummyClassifier


matplotlib.use("Agg")

from matplotlib import pyplot as plt

import moabb.analysis as analysis
from moabb.analysis import compute_confusion_matrix, confusion_matrix_plot
from moabb.datasets.fake import FakeDataset
from moabb.evaluations import WithinSessionSplitter, trial_predictions
from moabb.paradigms import LeftRightImagery


class TestComputeConfusionMatrix:
    """Numerical and contract tests for compute_confusion_matrix."""

    def test_known_values_counts_and_normalizations(self):
        # Hand-verified counts for labels ["left", "right", "feet"]:
        # true=left:  pred left=2, right=1, feet=0  (row sum = 3)
        # true=right: pred left=1, right=3, feet=1  (row sum = 5)
        # true=feet:  pred left=0, right=1, feet=1  (row sum = 2)
        # col sums:        left=3, right=5, feet=2  (total = 10)
        y_true = [
            "left",
            "left",
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "feet",
            "feet",
        ]
        y_pred = [
            "left",
            "left",
            "right",
            "left",
            "right",
            "right",
            "right",
            "feet",
            "right",
            "feet",
        ]
        labels = ["left", "right", "feet"]
        expected_counts = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 1]], dtype=int)

        df = pd.DataFrame({"truth": y_true, "prediction": y_pred})
        cm_df = compute_confusion_matrix(df, labels=labels)
        cm_tuple = compute_confusion_matrix((y_true, y_pred), labels=labels)

        assert list(cm_df.index) == labels
        assert list(cm_df.columns) == labels
        assert cm_df.index.name == "True label"
        assert cm_df.columns.name == "Predicted label"
        np.testing.assert_array_equal(cm_df.to_numpy(), expected_counts)
        pd.testing.assert_frame_equal(cm_df, cm_tuple)

        cm_true = compute_confusion_matrix(df, labels=labels, normalize="true")
        np.testing.assert_allclose(
            cm_true.to_numpy(),
            np.array([[2 / 3, 1 / 3, 0.0], [1 / 5, 3 / 5, 1 / 5], [0.0, 0.5, 0.5]]),
        )

        cm_pred = compute_confusion_matrix(df, labels=labels, normalize="pred")
        np.testing.assert_allclose(
            cm_pred.to_numpy(),
            np.array([[2 / 3, 1 / 5, 0.0], [1 / 3, 3 / 5, 0.5], [0.0, 1 / 5, 0.5]]),
        )

        cm_all = compute_confusion_matrix(df, labels=labels, normalize="all")
        np.testing.assert_allclose(cm_all.to_numpy(), expected_counts / 10.0)

    def test_custom_column_names(self):
        df = pd.DataFrame({"y_true": [0, 0, 1, 1], "y_pred": [0, 1, 1, 1]})
        cm = compute_confusion_matrix(df, true_col="y_true", pred_col="y_pred")
        assert list(cm.index) == [0, 1]
        assert list(cm.columns) == [0, 1]
        np.testing.assert_array_equal(cm.to_numpy(), [[1, 1], [0, 2]])

    def test_end_to_end_with_trial_predictions_and_within_session_splitter(self):
        dataset = FakeDataset(
            n_sessions=1,
            n_runs=2,
            n_subjects=2,
            event_list=("left_hand", "right_hand"),
            paradigm="imagery",
            duration=60,
        )
        paradigm = LeftRightImagery()
        X, y, meta = paradigm.get_data(dataset, subjects=[1, 2])
        meta_pos = meta.reset_index(drop=True)
        splitter = WithinSessionSplitter(n_folds=3, shuffle=True, random_state=42)
        splits = list(splitter.split(y, meta_pos))

        preds = trial_predictions(
            DummyClassifier(strategy="stratified", random_state=0), X, y, meta_pos, splits
        )
        cm = compute_confusion_matrix(preds)

        assert set(cm.index) == {"left_hand", "right_hand"}
        assert list(cm.index) == list(cm.columns)
        assert int(cm.to_numpy().sum()) == len(preds) == len(y)

        per_subject = compute_confusion_matrix(preds, group_by="subject")
        assert set(per_subject) == {1, 2}
        summed = sum(per_subject.values())
        pd.testing.assert_frame_equal(summed, cm)

        cm_norm = compute_confusion_matrix(preds, normalize="true")
        np.testing.assert_allclose(cm_norm.sum(axis=1).to_numpy(), [1.0, 1.0])

    def test_group_by_single_and_multiple_columns_sum_to_overall(self):
        # Subject 2 never receives class "feet"; shared labels keep all matrices aligned.
        df = pd.DataFrame(
            {
                "pipeline": ["LDA", "LDA", "LDA", "LDA", "SVM", "SVM", "SVM", "SVM"],
                "subject": [1, 1, 2, 2, 1, 1, 2, 2],
                "truth": [
                    "left",
                    "feet",
                    "left",
                    "right",
                    "left",
                    "feet",
                    "left",
                    "right",
                ],
                "prediction": [
                    "left",
                    "right",
                    "right",
                    "right",
                    "feet",
                    "feet",
                    "left",
                    "left",
                ],
            }
        )
        overall = compute_confusion_matrix(df)

        by_subject = compute_confusion_matrix(df, group_by="subject")
        assert list(by_subject.keys()) == [1, 2]
        assert all(
            list(m.index) == ["feet", "left", "right"] for m in by_subject.values()
        )
        pd.testing.assert_frame_equal(by_subject[1] + by_subject[2], overall)

        by_pair = compute_confusion_matrix(df, group_by=["pipeline", "subject"])
        assert list(by_pair.keys()) == [("LDA", 1), ("LDA", 2), ("SVM", 1), ("SVM", 2)]
        np.testing.assert_array_equal(by_pair[("LDA", 1)].loc["feet", "right"], 1)
        np.testing.assert_array_equal(by_pair[("SVM", 2)].loc["right", "left"], 1)
        pd.testing.assert_frame_equal(sum(by_pair.values()), overall)

    def test_unobserved_label_preserved_and_zero_division_safe(self):
        df = pd.DataFrame(
            {"truth": ["left", "left", "right"], "prediction": ["left", "right", "right"]}
        )
        labels = ["right", "left", "tongue"]

        counts = compute_confusion_matrix(df, labels=labels)
        assert list(counts.index) == labels
        assert list(counts.columns) == labels
        np.testing.assert_array_equal(
            counts.to_numpy(), [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for mode in ("true", "pred", "all"):
                normed = compute_confusion_matrix(df, labels=labels, normalize=mode)
                assert not normed.isna().any().any()
                assert (normed.loc["tongue"] == 0.0).all()
                assert (normed["tongue"] == 0.0).all()

    def test_invalid_inputs_raise_value_error(self):
        valid_df = pd.DataFrame({"truth": ["a", "b"], "prediction": ["a", "a"]})

        with pytest.raises(ValueError, match="Missing required column"):
            compute_confusion_matrix(pd.DataFrame({"truth": ["a", "b"]}))

        with pytest.raises(ValueError, match="Missing required column"):
            compute_confusion_matrix(pd.DataFrame({"prediction": ["a", "b"]}))

        with pytest.raises(ValueError, match="normalize"):
            compute_confusion_matrix(valid_df, normalize="invalid")

        with pytest.raises(ValueError, match="empty"):
            compute_confusion_matrix(pd.DataFrame(columns=["truth", "prediction"]))

        with pytest.raises(ValueError, match="missing values"):
            compute_confusion_matrix(
                pd.DataFrame({"truth": ["a", None], "prediction": ["a", "b"]})
            )

        with pytest.raises(ValueError, match="Missing group_by"):
            compute_confusion_matrix(valid_df, group_by="subject")

        with pytest.raises(ValueError, match="group_by must not be empty"):
            compute_confusion_matrix(valid_df, group_by=[])

        with pytest.raises(ValueError, match="group_by column"):
            compute_confusion_matrix(
                valid_df.assign(subject=[1, np.nan]), group_by="subject"
            )

        with pytest.raises(
            ValueError, match="only supported when predictions is a DataFrame"
        ):
            compute_confusion_matrix((["a", "b"], ["a", "a"]), group_by="subject")

        with pytest.raises(ValueError, match="same length"):
            compute_confusion_matrix((["a", "b"], ["a"]))

        with pytest.raises(ValueError, match="empty"):
            compute_confusion_matrix(([], []))

        with pytest.raises(ValueError, match="1D"):
            compute_confusion_matrix((np.zeros((2, 2)), np.zeros((2, 2))))

        with pytest.raises(ValueError, match="length 2"):
            compute_confusion_matrix((["a"], ["a"], ["a"]))

        with pytest.raises(ValueError, match="labels must not be empty"):
            compute_confusion_matrix(valid_df, labels=[])

        with pytest.raises(ValueError, match="duplicates"):
            compute_confusion_matrix(valid_df, labels=["a", "a"])


class TestConfusionMatrixPlot:
    """Plotting and styling tests for confusion_matrix_plot."""

    def test_plot_from_dataframe_returns_fig_ax_and_annotations(self):
        cm = pd.DataFrame(
            [[12, 3], [2, 13]],
            index=pd.Index(["left_hand", "right_hand"], name="True label"),
            columns=pd.Index(["left_hand", "right_hand"], name="Predicted label"),
        )
        before_rc = dict(plt.rcParams)
        fig, ax = confusion_matrix_plot(cm, title="MI Confusion Matrix")
        try:
            assert isinstance(fig, Figure)
            assert isinstance(ax, Axes)
            assert dict(plt.rcParams) == before_rc
            assert [t.get_text() for t in ax.get_xticklabels()] == [
                "left_hand",
                "right_hand",
            ]
            assert [t.get_text() for t in ax.get_yticklabels()] == [
                "left_hand",
                "right_hand",
            ]
            assert [t.get_text() for t in ax.texts] == ["12", "3", "2", "13"]
            assert ax.get_title() == "MI Confusion Matrix"
            assert ax.get_xlabel() == "Predicted label"
            assert ax.get_ylabel() == "True label"
            assert len(fig.axes) == 2  # heatmap + colorbar
        finally:
            plt.close(fig)

    def test_plot_from_trial_predictions_dataframe_directly(self):
        trials = pd.DataFrame(
            {
                "trial": [0, 1, 2, 3],
                "fold": [0, 0, 1, 1],
                "truth": ["a", "a", "b", "b"],
                "prediction": ["a", "b", "b", "b"],
            }
        )
        fig, ax = confusion_matrix_plot(
            trials, normalize="true", labels=["b", "a"], colorbar=False
        )
        try:
            assert [t.get_text() for t in ax.get_xticklabels()] == ["b", "a"]
            assert [t.get_text() for t in ax.get_yticklabels()] == ["b", "a"]
            assert [t.get_text() for t in ax.texts] == ["1.00", "0.00", "0.50", "0.50"]
            assert len(fig.axes) == 1
        finally:
            plt.close(fig)

    def test_plot_from_ndarray_and_annot_false(self):
        arr = np.array([[4, 1], [0, 5]])
        fig, ax = confusion_matrix_plot(
            arr, labels=["Target", "NonTarget"], annot=False, colorbar=False
        )
        try:
            assert [t.get_text() for t in ax.get_xticklabels()] == ["Target", "NonTarget"]
            assert [t.get_text() for t in ax.get_yticklabels()] == ["Target", "NonTarget"]
            assert len(ax.texts) == 0
        finally:
            plt.close(fig)

    def test_plot_reorders_precomputed_dataframe_when_labels_match_index(self):
        cm = pd.DataFrame([[10, 1], [4, 20]], index=["a", "b"], columns=["a", "b"])
        fig, ax = confusion_matrix_plot(cm, labels=["b", "a"], colorbar=False)
        try:
            assert [t.get_text() for t in ax.get_xticklabels()] == ["b", "a"]
            assert [t.get_text() for t in ax.texts] == ["20", "4", "1", "10"]
        finally:
            plt.close(fig)

    def test_plot_normalizes_precomputed_zero_row_safely(self):
        arr = np.array([[2, 2], [0, 0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fig, ax = confusion_matrix_plot(
                arr, normalize="true", labels=["c0", "c1"], colorbar=False
            )
        try:
            assert [t.get_text() for t in ax.texts] == ["0.50", "0.50", "0.00", "0.00"]
        finally:
            plt.close(fig)

    def test_plot_uses_existing_ax_without_creating_extra_figure(self):
        cm = np.array([[3, 1], [2, 4]])
        fig, ax = plt.subplots()
        fignums_before = list(plt.get_fignums())
        try:
            returned_fig, returned_ax = confusion_matrix_plot(
                cm, ax=ax, labels=["L", "R"], title="Existing Axes"
            )
            assert returned_fig is fig
            assert returned_ax is ax
            assert list(plt.get_fignums()) == fignums_before
            assert ax.get_title() == "Existing Axes"
            assert [t.get_text() for t in ax.texts] == ["3", "1", "2", "4"]
        finally:
            plt.close(fig)

    def test_plot_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError, match="square"):
            confusion_matrix_plot(np.zeros((2, 3)))

        with pytest.raises(ValueError, match="square"):
            confusion_matrix_plot(pd.DataFrame([[1, 2, 3], [4, 5, 6]]))

        with pytest.raises(ValueError, match="2D"):
            confusion_matrix_plot(np.array([1, 2, 3]))

        with pytest.raises(ValueError, match="empty"):
            confusion_matrix_plot(np.empty((0, 0)))

        with pytest.raises(ValueError, match="finite"):
            confusion_matrix_plot(np.array([[1.0, np.nan], [0.0, 1.0]]))

        with pytest.raises(ValueError, match="numeric"):
            confusion_matrix_plot(pd.DataFrame([["a", "b"], ["c", "d"]]))

        with pytest.raises(ValueError, match="normalize"):
            confusion_matrix_plot(np.eye(2), normalize="bad")

        with pytest.raises(ValueError, match="labels length"):
            confusion_matrix_plot(np.eye(2), labels=["only_one"])

    def test_lazy_exports_in_moabb_analysis(self):
        for name in ("compute_confusion_matrix", "confusion_matrix_plot"):
            assert name in dir(analysis)
            assert callable(getattr(analysis, name))
