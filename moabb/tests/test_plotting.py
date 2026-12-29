import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.pyplot import Figure


matplotlib.use("Agg")

from moabb.analysis.plotting import (
    _get_bubble_coordinates,
    _get_dataset_parameters,
    _get_hexa_grid,
    _nemenyi_critical_difference,
    dataset_bubble_plot,
    distribution_plot,
    paired_plot,
    plot_critical_difference,
    score_plot,
    summary_plot,
)
from moabb.datasets.utils import dataset_list


@pytest.mark.parametrize(
    "dataset_class", [pytest.param(d, id=d.__name__) for d in dataset_list]
)
def test_get_dataset_parameters(dataset_class):
    if "Fake" in dataset_class.__name__:
        pytest.skip(
            f"Skipping test for {dataset_class.__name__} as it is a fake dataset."
        )
    dataset = dataset_class()
    dataset_name, paradigm, n_subjects, n_sessions, n_trials, trial_len = (
        _get_dataset_parameters(dataset)
    )
    assert isinstance(dataset_name, str)
    assert isinstance(paradigm, str)
    assert isinstance(n_subjects, int)
    assert isinstance(n_sessions, int)
    assert isinstance(n_trials, int)
    assert isinstance(trial_len, float)


def _make_df(pipelines=("P0", "P1")):
    rng = np.random.RandomState(42)
    rows = [
        {
            "dataset": ds,
            "pipeline": pipe,
            "subject": subj,
            "session": "0",
            "score": rng.uniform(0.4, 1.0),
            "time": 0.1,
            "n_samples": 100,
            "n_channels": 10,
            "samples_test": 50,
            "n_classes": 2,
        }
        for ds in ["D0", "D1"]
        for pipe in pipelines
        for subj in range(1, 4)
    ]
    return pd.DataFrame(rows)


def test_score_plot_auto():
    fig, _ = score_plot(_make_df(), chance_level="auto")
    assert isinstance(fig, Figure)


def test_distribution_plot():
    fig, _ = distribution_plot(_make_df(), chance_level="auto")
    assert isinstance(fig, Figure)


def test_paired_plot():
    fig = paired_plot(_make_df(), "P0", "P1", chance_level="auto")
    assert isinstance(fig, Figure)


def test_summary_plot_keeps_names_that_shorten_to_the_same_word():
    names = ["Tangent Space LR", "Tangent Space SVM Grid"]
    sig = pd.DataFrame([[1.0, 0.01], [0.01, 1.0]], index=names, columns=names)
    effect = pd.DataFrame([[0.0, 0.5], [-0.5, 0.0]], index=names, columns=names)
    fig = summary_plot(sig, effect)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == names
    plt.close(fig)


def test_nemenyi_critical_difference_matches_demsar_2006():
    # Demšar (2006), Sec. 3.2: k=4 classifiers on N=14 datasets at
    # alpha=0.05 gives a Nemenyi critical difference of 1.25.
    assert _nemenyi_critical_difference(4, 14, 0.05) == pytest.approx(1.25, abs=0.01)


def test_plot_critical_difference_uses_subject_balanced_complete_blocks():
    rows = []
    scores = {
        "D0": {"P0": 0.65, "P1": 0.7, "P2": 0.5},
        "D1": {"P0": 0.7, "P1": 0.9, "P2": 0.5},
        "D2": {"P0": 0.9, "P1": 0.5, "P2": 0.7},
        "D3": {"P0": 0.7, "P1": 0.5, "P2": 0.9},
    }
    for dataset, pipelines in scores.items():
        for pipeline, score in pipelines.items():
            if dataset == "D0":
                # Keep the same session identities for every pipeline while
                # making P0's subject/session imbalance visible to the macro-average.
                if pipeline == "P0":
                    session_scores = {
                        "0": [score + 0.3, score + 0.3, score + 0.3],
                        "1": [score - 0.3],
                    }
                else:
                    session_scores = {"0": [score, score, score], "1": [score]}
            else:
                session_scores = {"0": [score], "1": [score]}
            for subject, subject_scores in session_scores.items():
                for session, session_score in enumerate(subject_scores):
                    rows.append(
                        {
                            "dataset": dataset,
                            "pipeline": pipeline,
                            "subject": subject,
                            "session": str(session),
                            "score": session_score,
                        }
                    )

    fig = plot_critical_difference(pd.DataFrame(rows))
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert any("Friedman p" in text.get_text() for text in fig.texts)
    ranks = sorted(
        tuple(collection.get_offsets()[0])
        for collection in ax.collections
        if isinstance(collection, PathCollection)
        and len(collection.get_offsets()) == 1
        and collection.get_offsets()[0][1] == 0
    )
    np.testing.assert_allclose([rank for rank, _ in ranks], [1.75, 2.0, 2.25])
    plt.close(fig)


def test_plot_critical_difference_macro_averages_repeats_within_session():
    rows = []
    session_scores = {
        "D0": {
            "P0": {"s0": [1.0, 1.0, 1.0], "s1": [0.0]},
            "P1": {"s0": [0.6], "s1": [0.6]},
            "P2": {"s0": [0.4], "s1": [0.4]},
        },
        "D1": {
            "P0": {"s0": [0.9], "s1": [0.9]},
            "P1": {"s0": [0.8], "s1": [0.8]},
            "P2": {"s0": [0.7], "s1": [0.7]},
        },
    }
    for dataset, pipelines in session_scores.items():
        for pipeline, sessions in pipelines.items():
            for session, repeats in sessions.items():
                for score in repeats:
                    rows.append(
                        {
                            "dataset": dataset,
                            "pipeline": pipeline,
                            "subject": "S0",
                            "session": session,
                            "score": score,
                        }
                    )

    fig = plot_critical_difference(pd.DataFrame(rows))
    ranks = sorted(
        tuple(collection.get_offsets()[0])
        for collection in fig.axes[0].collections
        if isinstance(collection, PathCollection)
        and len(collection.get_offsets()) == 1
        and collection.get_offsets()[0][1] == 0
    )
    # D0 ranks P1 < P0 < P2 after session macro-averaging; D1 ranks
    # P0 < P1 < P2. Direct row averaging would instead yield [1, 2, 3].
    np.testing.assert_allclose([rank for rank, _ in ranks], [1.5, 1.5, 3.0])
    plt.close(fig)


def test_plot_critical_difference_rejects_mismatched_permutations():
    rows = []
    for dataset in ("D0", "D1"):
        for pipeline in ("P0", "P1", "P2"):
            permutations = (1, 2, 3)
            if dataset == "D0" and pipeline == "P1":
                permutations = (1, 2)
            for permutation in permutations:
                rows.append(
                    {
                        "dataset": dataset,
                        "pipeline": pipeline,
                        "subject": "S0",
                        "session": "s0",
                        "data_size": 32,
                        "permutation": permutation,
                        "score": 0.5 + 0.01 * permutation,
                    }
                )

    with pytest.raises(ValueError, match="same permutations"):
        plot_critical_difference(pd.DataFrame(rows))


def test_plot_critical_difference_rejects_nonfinite_raw_scores():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    duplicate = data.iloc[[0]].copy()
    duplicate["score"] = np.nan
    data = pd.concat([data, duplicate], ignore_index=True)

    with pytest.raises(ValueError, match="score values must be finite"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_mixed_learning_curve_sizes():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data["data_size"] = np.where(data["dataset"] == "D0", 32, 64)

    with pytest.raises(ValueError, match="single data_size"):
        plot_critical_difference(data)


def test_plot_critical_difference_compares_one_requested_learning_curve_size():
    # D0 has fewer trials, so the requested 64 is clipped to 32 there.
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data["data_size"] = np.where(data["dataset"] == "D0", 32, 64)
    data["data_size_value"] = 64
    plt.close(plot_critical_difference(data))

    data["data_size_value"] = data["data_size"]
    with pytest.raises(ValueError, match="single data_size_value"):
        plot_critical_difference(data)


def test_plot_critical_difference_requires_three_pipelines():
    data = _make_df(pipelines=("P0", "P1"))
    with pytest.raises(ValueError, match="At least three pipelines"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_incomplete_benchmarks():
    data = _make_df(pipelines=("P0", "P1", "P2")).query(
        "not (dataset == 'D0' and pipeline == 'P1')"
    )
    with pytest.raises(ValueError, match="requires every pipeline"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_mismatched_session_sets():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    extra = data[
        (data["dataset"] == "D0") & (data["pipeline"] == "P0") & (data["subject"] == 1)
    ].copy()
    extra["session"] = "1"
    extra["score"] = 1.0 - extra["score"]
    data = pd.concat([data, extra], ignore_index=True)

    with pytest.raises(ValueError, match="same sessions"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_unbalanced_subject_sets():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data = data.query("not (dataset == 'D0' and pipeline == 'P1' and subject == 3)")

    with pytest.raises(ValueError, match="same subjects"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_missing_identifiers():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data.loc[data.index[0], "subject"] = np.nan

    with pytest.raises(ValueError, match="identifier columns"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_mixed_evaluation_protocols():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data["evaluation"] = "WithinSession"
    data.loc[data["dataset"] == "D1", "evaluation"] = "CrossSubject"

    with pytest.raises(ValueError, match="single evaluation protocol"):
        plot_critical_difference(data)


def test_plot_critical_difference_rejects_missing_evaluation_identity():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data["evaluation"] = "WithinSession"
    data.loc[data.index[0], "evaluation"] = np.nan

    with pytest.raises(ValueError, match="evaluation must not contain missing"):
        plot_critical_difference(data)


def test_plot_critical_difference_validates_only_selected_pipelines():
    data = _make_df(pipelines=("P0", "P1", "P2", "P3"))
    data["evaluation"] = "WithinSession"
    bad = data["pipeline"] == "P3"
    data.loc[bad, "evaluation"] = "CrossSubject"
    data.loc[bad, "score"] = np.nan
    data.loc[bad, "subject"] = np.nan

    fig = plot_critical_difference(data, pipelines=["P0", "P1", "P2"])
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_critical_difference_rejects_missing_requested_pipeline():
    data = _make_df(pipelines=("P0", "P1", "P2"))

    with pytest.raises(ValueError, match="Requested pipelines are missing"):
        plot_critical_difference(data, pipelines=["P0", "P1", "P2", "P3"])


def test_plot_critical_difference_handles_identical_pipelines():
    data = _make_df(pipelines=("P0", "P1", "P2"))
    data["score"] = 0.5
    fig = plot_critical_difference(data)
    assert any("Friedman p = 1" in text.get_text() for text in fig.texts)
    plt.close(fig)


def test_hexa_grid_is_reproducible():
    x1, y1 = _get_hexa_grid(4, 1.0, (0.0, 0.0), random_state=42)
    x2, y2 = _get_hexa_grid(4, 1.0, (0.0, 0.0), random_state=42)

    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)


def test_hexa_grid_accepts_generator():
    x1, y1 = _get_hexa_grid(4, 1.0, (0.0, 0.0), random_state=np.random.default_rng(42))
    x2, y2 = _get_hexa_grid(4, 1.0, (0.0, 0.0), random_state=np.random.default_rng(42))

    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)


def test_bubble_coordinates_change_with_seed():
    x1, y1 = _get_bubble_coordinates(6, 1.0, (0.0, 0.0), random_state=1)
    x2, y2 = _get_bubble_coordinates(6, 1.0, (0.0, 0.0), random_state=2)

    assert not (np.array_equal(x1, x2) and np.array_equal(y1, y2))


def test_dataset_bubble_plot_is_reproducible():
    kwargs = {
        "dataset_name": "TestDataset",
        "paradigm": "imagery",
        "n_subjects": 8,
        "n_sessions": 1,
        "n_trials": 100,
        "trial_len": 2.0,
        "legend": False,
        "random_state": 42,
    }
    fig1, ax1 = plt.subplots()
    dataset_bubble_plot(**kwargs, ax=ax1)
    fig1.canvas.draw()
    image1 = np.asarray(fig1.canvas.buffer_rgba()).copy()
    plt.close(fig1)

    fig2, ax2 = plt.subplots()
    dataset_bubble_plot(**kwargs, ax=ax2)
    fig2.canvas.draw()
    image2 = np.asarray(fig2.canvas.buffer_rgba()).copy()
    plt.close(fig2)

    np.testing.assert_array_equal(image1, image2)


def test_emissions_summary_counts_each_measurement():
    from moabb.analysis.plotting import emissions_summary

    rows = pd.DataFrame(
        [(1, 0, 1.0), (1, 1, 3.0), (2, 0, 6.0), (2, 1, np.nan)],
        columns=["subject", "session", "carbon_emission"],
    ).assign(dataset="D", pipeline="A", score=0.7)
    stats = emissions_summary(rows).loc["A"]
    assert (stats.total_emissions, stats.n_evaluations, stats.avg_emissions) == (10, 3, 4)

    # One fit can score two sessions. Blank task names are independent.
    rows["codecarbon_task_name"] = ["", "", "fit", "fit"]
    rows.loc[3, "carbon_emission"] = 6.0
    stats = emissions_summary(rows).loc["A"]
    assert (stats.total_emissions, stats.n_evaluations) == (10, 3)


@pytest.mark.parametrize("include_efficiency", [False, True])
def test_codecarbon_plot_draws_requested_scatter(include_efficiency):
    from moabb.analysis.plotting import codecarbon_plot

    data = pd.DataFrame(
        {
            "pipeline": ["A", "B", "C"],
            "score": [0.8, 0.6, 0.5],
            "carbon_emission": [0.01, 0.02, 0.03],
        }
    ).assign(dataset="D", subject=1)
    fig = codecarbon_plot(
        data,
        pipelines=["A", "B"],
        order_list=["B", "A"],
        country="France",
        include_efficiency=include_efficiency,
        include_power_vs_score=True,
    )
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2 + include_efficiency
        assert any("France" in text.get_text() for text in fig.texts)
        ax = fig.axes[0]
        assert ax.get_yscale() == "log"
        assert ax.get_legend_handles_labels()[1] == ["B", "A"]
        left, right = ax.patches
        assert left.get_x() + left.get_width() <= right.get_x()
        if include_efficiency:
            assert len(fig.axes[1].patches) == 2
            assert not fig.axes[1].collections
        offsets = np.vstack([c.get_offsets() for c in fig.axes[-1].collections])
        np.testing.assert_allclose(offsets, [[0.01, 0.8], [0.02, 0.6]])
    finally:
        plt.close(fig)


def test_dataset_bubble_legend_accepts_short_alphas():
    fig, ax = plt.subplots()
    try:
        dataset_bubble_plot(
            dataset_name="Demo",
            paradigm="imagery",
            n_subjects=1,
            n_sessions=3,
            n_trials=100,
            trial_len=1.0,
            alphas=[0.8, 0.4],
            ax=ax,
        )
        alpha = {p.get_gid(): p.get_alpha() for p in ax.patches}
        (bubbles,) = [c for c in ax.collections if c.get_gid() == "bubbles/Demo"]
        np.testing.assert_allclose(bubbles.get_facecolor()[:, 3], 0.4)
        assert alpha["legend/bubble/1 session"] == 0.8
        assert alpha["legend/bubble/3 sessions"] == 0.4
        assert alpha["legend/bubble/5 sessions"] == 0.4
    finally:
        plt.close(fig)


def test_dataset_bubble_legend_default_alphas():
    fig, ax = plt.subplots()
    try:
        dataset_bubble_plot(
            dataset_name="Demo",
            paradigm="imagery",
            n_subjects=1,
            n_sessions=1,
            n_trials=100,
            trial_len=1.0,
            ax=ax,
        )
        alpha = {p.get_gid(): p.get_alpha() for p in ax.patches}
        assert alpha["legend/bubble/1 session"] == 0.8
        assert alpha["legend/bubble/3 sessions"] == 0.5
        assert alpha["legend/bubble/5 sessions"] == 0.2
    finally:
        plt.close(fig)
