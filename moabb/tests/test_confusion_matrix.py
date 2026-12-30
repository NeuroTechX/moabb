"""Tests for confusion matrix computation and plotting (Issue #498)."""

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
from moabb.analysis import compute_confusion_matrix as ccm
from moabb.analysis import confusion_matrix_plot as pcm
from moabb.datasets.fake import FakeDataset
from moabb.evaluations import WithinSessionSplitter, trial_predictions
from moabb.paradigms import LeftRightImagery


A, DF, NA = np.array, pd.DataFrame, pd.NA
YT = ["left"] * 3 + ["right"] * 5 + ["feet"] * 2
YP = ["left", "left", "right", "left", "right", "right", "right", "feet", "right", "feet"]
LBL = ["left", "right", "feet"]
CNT = A([[2, 1, 0], [1, 3, 1], [0, 1, 1]], dtype=int)
V = DF({"truth": ["a", "b"], "prediction": ["a", "a"]})
VN = ccm(V, normalize="true")


@pytest.mark.parametrize(
    "norm,exp",
    [
        (None, CNT),
        ("true", [[2 / 3, 1 / 3, 0], [0.2, 0.6, 0.2], [0, 0.5, 0.5]]),
        ("pred", [[2 / 3, 0.2, 0], [1 / 3, 0.6, 0.5], [0, 0.2, 0.5]]),
        ("all", CNT / 10.0),
    ],
)
def test_compute_values_and_normalizations(norm, exp):
    cm = ccm(DF({"truth": YT, "prediction": YP}), labels=LBL, normalize=norm)
    assert list(cm.index) == LBL and list(cm.columns) == LBL
    assert cm.index.name == "True label" and cm.columns.name == "Predicted label"
    np.testing.assert_allclose(cm, exp)
    if norm is None:
        pd.testing.assert_frame_equal(cm, ccm((YT, YP), labels=LBL))


def test_compute_grouping_zero_div_and_e2e():
    c = DF({"y_true": [0, 0, 1, 1], "y_pred": [0, 1, 1, 1]})
    np.testing.assert_array_equal(
        ccm(c, true_col="y_true", pred_col="y_pred"), [[1, 1], [0, 2]]
    )
    g = DF(
        {
            "pipeline": ["LDA"] * 4 + ["SVM"] * 4,
            "subject": [1, 1, 2, 2] * 2,
            "truth": ["left", "feet", "left", "right"] * 2,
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
    ov, bs, bp = (
        ccm(g),
        ccm(g, group_by="subject"),
        ccm(g, group_by=["pipeline", "subject"]),
    )
    assert list(bs) == [1, 2] and bp[("LDA", 1)].loc["feet", "right"] == 1
    pd.testing.assert_frame_equal(bs[1] + bs[2], ov)
    pd.testing.assert_frame_equal(sum(bp.values()), ov)

    u = DF({"truth": ["left", "left", "right"], "prediction": ["left", "right", "right"]})
    lbl = ["right", "left", "tongue"]
    np.testing.assert_array_equal(ccm(u, labels=lbl), [[1, 0, 0], [1, 1, 0], [0, 0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for m in ("true", "pred", "all"):
            nm = ccm(u, labels=lbl, normalize=m)
            assert not nm.isna().any().any() and (nm.loc["tongue"] == 0).all()

    ds = FakeDataset(
        n_sessions=1,
        n_runs=2,
        n_subjects=2,
        event_list=("left_hand", "right_hand"),
        duration=60,
    )
    X, y, meta = LeftRightImagery().get_data(ds, subjects=[1, 2])
    mp = meta.reset_index(drop=True)
    sp = list(WithinSessionSplitter(3, shuffle=True, random_state=42).split(y, mp))
    pr = trial_predictions(
        DummyClassifier(strategy="stratified", random_state=0), X, y, mp, sp
    )
    cm = ccm(pr)
    assert set(cm.index) == {"left_hand", "right_hand"} and int(
        cm.to_numpy().sum()
    ) == len(y)
    pd.testing.assert_frame_equal(sum(ccm(pr, group_by="subject").values()), cm)
    np.testing.assert_allclose(ccm(pr, normalize="true").sum(axis=1), [1.0, 1.0])


@pytest.mark.parametrize(
    "inp,kw,match",
    [
        (DF({"truth": ["a"]}), {}, "Missing required column"),
        (DF({"prediction": ["a"]}), {}, "Missing required column"),
        (V, {"normalize": "bad"}, "normalize"),
        (DF(columns=["truth", "prediction"]), {}, "empty"),
        (DF({"truth": ["a", None], "prediction": ["a", "b"]}), {}, "missing values"),
        (V, {"group_by": "subject"}, "Missing group_by"),
        (V, {"group_by": []}, "group_by must not be empty"),
        (V.assign(subject=[1, np.nan]), {"group_by": "subject"}, "group_by column"),
        ((["a", "b"], ["a", "a"]), {"group_by": "subject"}, "DataFrame"),
        ((["a", "b"], ["a"]), {}, "same length"),
        (([], []), {}, "empty"),
        ((np.zeros((2, 2)), np.zeros((2, 2))), {}, "1D"),
        ((["a"], ["a"], ["a"]), {}, "length 2"),
        (V, {"labels": []}, "labels must not be empty"),
        (V, {"labels": ["a", "a"]}, "duplicates"),
        (V, {"labels": "ab"}, "string or bytes"),
        (V, {"labels": b"ab"}, "string or bytes"),
        (V, {"labels": ["a", None]}, "missing values"),
        (V, {"labels": ["a", np.nan]}, "missing values"),
    ],
)
def test_compute_invalid_inputs(inp, kw, match):
    with pytest.raises(ValueError, match=match):
        ccm(inp, **kw)


def test_plot_variants_reordering_existing_ax_and_exports():
    assert all(
        callable(getattr(analysis, n))
        for n in ("compute_confusion_matrix", "confusion_matrix_plot")
    )
    rc = dict(plt.rcParams)
    idx, col = (
        pd.Index(["L", "R"], name="True label"),
        pd.Index(["L", "R"], name="Predicted label"),
    )
    fig, ax = pcm(DF([[12, 3], [2, 13]], index=idx, columns=col), title="MI")
    assert isinstance(fig, Figure) and isinstance(ax, Axes) and dict(plt.rcParams) == rc
    assert [t.get_text() for t in ax.texts] == ["12", "3", "2", "13"] and len(
        fig.axes
    ) == 2
    assert ax.get_title() == "MI" and ax.get_xlabel() == "Predicted label"
    plt.close(fig)

    tr = DF({"truth": ["a", "a", "b", "b"], "prediction": ["a", "b", "b", "b"]})
    c3 = ["truth", "prediction", "other"]
    ni = DF(
        {"a": pd.array([4, 1], "Int64"), "b": pd.array([2, 7], "Int64")}, index=["a", "b"]
    )
    cases = [
        (
            tr,
            {"normalize": "true", "labels": ["b", "a"]},
            ["b", "a"],
            ["1.00", "0.00", "0.50", "0.50"],
        ),
        (A([[4, 1], [0, 5]]), {"labels": ["T", "N"], "annot": False}, ["T", "N"], []),
        (
            DF([[10, 1], [4, 20]], index=["a", "b"], columns=["a", "b"]),
            {"labels": ["b", "a"]},
            ["b", "a"],
            ["20", "4", "1", "10"],
        ),
        (
            DF([[10, 1], [2, 20]], index=[True, False], columns=[True, False]),
            {"labels": [False, True]},
            ["False", "True"],
            ["20", "2", "1", "10"],
        ),
        (
            DF([[5, 1, 0], [2, 6, 1], [0, 1, 4]], index=c3, columns=c3),
            {},
            c3,
            ["5", "1", "0", "2", "6", "1", "0", "1", "4"],
        ),
        (ni, {}, ["a", "b"], ["4", "2", "1", "7"]),
    ]
    for data, kw, ticks, texts in cases:
        f, a = pcm(data, colorbar=False, **kw)
        assert (
            [t.get_text() for t in a.get_xticklabels()] == ticks
            and [t.get_text() for t in a.texts] == texts
            and len(f.axes) == 1
        )
        plt.close(f)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        f, a = pcm(
            A([[2, 2], [0, 0]]), normalize="true", labels=["0", "1"], colorbar=False
        )
        assert [t.get_text() for t in a.texts] == ["0.50", "0.50", "0.00", "0.00"]
        plt.close(f)
    f2, a2 = plt.subplots()
    nums = list(plt.get_fignums())
    rf, ra = pcm(A([[3, 1], [2, 4]]), ax=a2, labels=["L", "R"], title="Ex")
    assert rf is f2 and ra is a2 and list(plt.get_fignums()) == nums
    plt.close(f2)
    f3, a3 = pcm(VN, labels=["b", "a"], colorbar=False)
    assert VN.attrs["normalize"] == "true" and a3.collections[0].get_clim() == (0.0, 1.0)
    plt.close(f3)


_NA_DF = DF(
    {"a": pd.array([1, NA], "Int64"), "b": pd.array([2, 3], "Int64")}, index=["a", "b"]
)


@pytest.mark.parametrize(
    "data,kw,match",
    [
        (np.zeros((2, 3)), {}, "square"),
        (DF([[1, 2, 3], [4, 5, 6]]), {}, "square"),
        (A([1, 2, 3]), {}, "2D"),
        (np.empty((0, 0)), {}, "empty"),
        (A([[1.0, np.nan], [0.0, 1.0]]), {}, "finite"),
        (_NA_DF, {}, "finite"),
        (DF([["a", "b"], ["c", "d"]]), {}, "numeric"),
        (DF([[True, False], [False, True]]), {}, "numeric"),
        (DF([["1", "2"], ["3", "4"]]), {}, "numeric"),
        (DF([[1 + 0j, 0j], [0j, 2 + 0j]]), {}, "numeric"),
        (A([[True, False], [False, True]]), {}, "numeric"),
        (A([[1 + 1j, 0j], [0j, 2 + 0j]]), {}, "numeric"),
        (A([["1", "2"], ["3", "4"]]), {}, "numeric"),
        (np.eye(2), {"normalize": "bad"}, "normalize"),
        (np.eye(2), {"labels": ["one"]}, "labels length"),
        (np.eye(2), {"labels": "ab"}, "string or bytes"),
        (VN, {"normalize": "pred"}, "already normalized"),
        (A([[5, -1], [0, 4]]), {"normalize": "true"}, "negative"),
        (
            DF([[5, -1], [0, 4]], index=["a", "b"], columns=["a", "b"]),
            {"normalize": "all"},
            "negative",
        ),
    ],
)
def test_plot_invalid_inputs(data, kw, match):
    with pytest.raises(ValueError, match=match):
        pcm(data, **kw)
