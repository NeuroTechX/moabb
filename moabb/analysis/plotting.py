from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sea
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, RegularPolygon
from scipy.stats import friedmanchisquare, rankdata, studentized_range, t

from moabb.analysis._utils import _compute_n_trials, _match_float, _match_int
from moabb.analysis.meta_analysis import (
    _VALID_CM_NORMALIZE,
    _validate_cm_labels,
    collapse_session_scores,
    combine_effects,
    combine_pvalues,
    compute_confusion_matrix,
)
from moabb.analysis.style import (
    FONT_SIZES,
    GRID_COLOR,
    MOABB_CORAL,
    MOABB_DARK_TEXT,
    MOABB_NAVY,
    MOABB_PALETTE,
    MOABB_SKY,
    MOABB_TEAL,
    apply_moabb_style,
    moabb_style,
    style_legend,
)


PIPELINE_PALETTE = MOABB_PALETTE  # backward-compat alias

log = logging.getLogger(__name__)

# Line style definitions for adjusted chance level alpha thresholds
_CHANCE_COLOR = "#b0413e"  # muted red — distinct from data, not aggressive
_ALPHA_LINE_STYLES = {
    0.05: {"linestyle": "--", "color": _CHANCE_COLOR, "linewidth": 1.2, "alpha": 0.55},
    0.01: {"linestyle": "-.", "color": _CHANCE_COLOR, "linewidth": 1.2, "alpha": 0.45},
    0.001: {"linestyle": ":", "color": _CHANCE_COLOR, "linewidth": 1.2, "alpha": 0.35},
}


def _resolve_chance_levels(data, chance_level):
    """Resolve chance_level to per-dataset (theoretical, adjusted) dicts."""
    datasets = data["dataset"].unique()

    if chance_level is None:
        return dict.fromkeys(datasets, 0.5), None

    if chance_level == "auto":
        from moabb.analysis.chance_level import chance_by_chance

        return _resolve_chance_levels(data, chance_by_chance(data))

    if isinstance(chance_level, (int, float)):
        return {d: float(chance_level) for d in datasets}, None

    if isinstance(chance_level, dict):
        theoretical = {}
        adjusted = {}
        for d in datasets:
            val = chance_level.get(d)
            if isinstance(val, dict):
                theoretical[d] = val.get("theoretical", 0.5)
                if "adjusted" in val:
                    adjusted[d] = val["adjusted"]
            elif isinstance(val, (int, float)):
                theoretical[d] = float(val)
            else:
                theoretical[d] = 0.5
        return theoretical, adjusted if adjusted else None

    raise TypeError(
        f"chance_level must be None, float, 'auto', or dict, got {type(chance_level)}"
    )


def _chance_label_text(level):
    """Build the annotation string for a theoretical chance level line."""
    pct = f"{level:.0f}%" if level == int(level) else f"{level:.1f}%"
    return f"Chance level {pct} \u2014 Combrisson & Jerbi (2015)"


def _chance_by_chance_label_text(level):
    """Build the annotation string for an adjusted chance level band."""
    pct = f"{level:.1f}%"
    return f"Chance by chance ({pct}, p<0.05) \u2014 Combrisson & Jerbi (2015)"


_CHANCE_ANNOT_KW = {
    "fontsize": FONT_SIZES["source"],
    "color": _CHANCE_COLOR,
    "alpha": 0.9,
    "bbox": {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
}

# Module-level colormap for significance heatmaps
_MOABB_SIGNIFICANCE_CMAP = LinearSegmentedColormap.from_list(
    "moabb_sig", ["white", MOABB_TEAL, MOABB_NAVY]
)
_MOABB_SIGNIFICANCE_CMAP = _MOABB_SIGNIFICANCE_CMAP.with_extremes(
    under=[1, 1, 1], over=MOABB_CORAL
)


def _max_adjusted_threshold(adjusted, alpha=0.05):
    """Max adjusted threshold across datasets for *alpha*, or None."""
    if not adjusted:
        return None
    vals = [lv[alpha] for lv in adjusted.values() if alpha in lv]
    return max(vals) if vals else None


def _to_percentage(data, theoretical, adjusted):
    """Convert scores and chance levels to percentages (returns copies)."""
    data = data.copy()
    data["score"] = data["score"] * 100
    theoretical = {k: v * 100 for k, v in theoretical.items()}
    if adjusted:
        adjusted = {
            k: {a: v * 100 for a, v in alphas.items()} for k, alphas in adjusted.items()
        }
    return data, theoretical, adjusted


def _draw_chance_lines(ax, chance_levels, datasets, orientation, adjusted=None):
    """Draw theoretical chance level lines and optional shaded band.

    If all datasets share the same level, draws a single spanning line.
    Otherwise, draws per-dataset line segments.  When *adjusted* levels
    are provided, a shaded band from the axis edge to the maximum
    adjusted threshold (alpha=0.05) is drawn and annotated with a
    "Chance by chance" label.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    chance_levels : dict[str, float]
    datasets : array-like
        Ordered dataset names as they appear on the categorical axis.
    orientation : str
        'horizontal' or 'vertical'.
    adjusted : dict[str, dict[float, float]] or None
        Per-dataset adjusted levels ``{dataset: {alpha: threshold}}``.
    """
    unique_levels = set(chance_levels.values())

    # --- Draw shaded band for "chance by chance" region ---
    max_adj = _max_adjusted_threshold(adjusted)

    if max_adj is not None:
        if orientation in ("horizontal", "h"):
            ax.axvspan(
                ax.get_xlim()[0], max_adj, color=_CHANCE_COLOR, alpha=0.06, zorder=0
            )
        else:
            ax.axhspan(
                ax.get_ylim()[0], max_adj, color=_CHANCE_COLOR, alpha=0.06, zorder=0
            )

    # --- Draw chance level lines ---
    if len(unique_levels) == 1:
        level = unique_levels.pop()
        line_kw = {
            "linestyle": "--",
            "color": _CHANCE_COLOR,
            "linewidth": 1.5,
            "alpha": 0.75,
            "zorder": 2,
        }
        if orientation in ("horizontal", "h"):
            ax.axvline(level, **line_kw)
        else:
            ax.axhline(level, **line_kw)
    else:
        datasets_list = list(datasets)
        for i, d in enumerate(datasets_list):
            level = chance_levels.get(d, 0.5)
            line_kw = {
                "linestyle": "--",
                "color": _CHANCE_COLOR,
                "linewidth": 1.3,
                "alpha": 0.75,
                "zorder": 2,
            }
            if orientation in ("horizontal", "h"):
                ax.plot([level, level], [i - 0.4, i + 0.4], **line_kw)
            else:
                ax.plot([i - 0.4, i + 0.4], [level, level], **line_kw)

    # --- Annotate ---
    if max_adj is not None:
        label = _chance_by_chance_label_text(max_adj)
    else:
        ref_level = next(iter(chance_levels.values()), 50)
        label = _chance_label_text(ref_level)
        max_adj = ref_level  # use theoretical level for annotation position

    if orientation in ("horizontal", "h"):
        ax.annotate(
            label,
            xy=(max_adj, 0),
            xycoords=("data", "axes fraction"),
            xytext=(6, 8),
            textcoords="offset points",
            va="bottom",
            ha="left",
            **_CHANCE_ANNOT_KW,
        )
    else:
        ax.annotate(
            label,
            xy=(0, max_adj),
            xycoords=("axes fraction", "data"),
            xytext=(8, 6),
            textcoords="offset points",
            va="bottom",
            ha="left",
            **_CHANCE_ANNOT_KW,
        )


def _draw_adjusted_chance_lines(ax, adjusted_levels, datasets, orientation):
    """Draw adjusted significance threshold lines with value annotations.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    adjusted_levels : dict[str, dict[float, float]]
        Mapping of dataset name to ``{alpha: threshold}``.
    datasets : array-like
        Ordered dataset names as they appear on the categorical axis.
    orientation : str
        'horizontal' or 'vertical'.
    """
    if not adjusted_levels:
        return

    # Collect all alpha values across datasets
    all_alphas = set()
    for levels in adjusted_levels.values():
        all_alphas.update(levels.keys())

    # Stagger annotation vertical offset so labels don't overlap
    alpha_list = sorted(all_alphas, reverse=True)

    for _rank, alpha_val in enumerate(alpha_list):
        style = _ALPHA_LINE_STYLES.get(
            alpha_val,
            {"linestyle": "--", "color": _CHANCE_COLOR, "linewidth": 1.2, "alpha": 0.5},
        )

        # Check if all datasets share the same adjusted level for this alpha
        per_dataset = {}
        for d in datasets:
            if d in adjusted_levels and alpha_val in adjusted_levels[d]:
                per_dataset[d] = adjusted_levels[d][alpha_val]

        if not per_dataset:
            continue

        unique_vals = set(per_dataset.values())
        line_alpha = style.get("alpha", 0.5)

        if len(unique_vals) == 1 and len(per_dataset) == len(datasets):
            level = unique_vals.pop()
            if orientation in ("horizontal", "h"):
                ax.axvline(level, **style)
            else:
                ax.axhline(level, **style)

            # Annotate with value and alpha — place at right edge
            pct = f"{level:.1f}%"
            label = f"p<{alpha_val} ({pct})"
            annot_kw = {
                "fontsize": FONT_SIZES["source"] - 1,
                "color": _CHANCE_COLOR,
                "alpha": line_alpha + 0.15,
                "bbox": {
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 1.5,
                },
            }
            if orientation in ("horizontal", "h"):
                ax.annotate(
                    label,
                    xy=(level, 1),
                    xycoords=("data", "axes fraction"),
                    xytext=(6, -4),
                    textcoords="offset points",
                    va="top",
                    ha="left",
                    **annot_kw,
                )
            else:
                ax.annotate(
                    label,
                    xy=(1, level),
                    xycoords=("axes fraction", "data"),
                    xytext=(-6, 4),
                    textcoords="offset points",
                    va="bottom",
                    ha="right",
                    **annot_kw,
                )
        else:
            datasets_list = list(datasets)
            for i, d in enumerate(datasets_list):
                if d not in per_dataset:
                    continue
                level = per_dataset[d]
                if orientation in ("horizontal", "h"):
                    ax.plot([level, level], [i - 0.4, i + 0.4], **style)
                else:
                    ax.plot([i - 0.4, i + 0.4], [level, level], **style)


def _simplify_names(x):
    if len(x) > 10:
        return x.split(" ")[0]
    else:
        return x


def _prepare_plot_data(data, pipelines=None):
    """Collapse sessions, simplify dataset names, and filter pipelines.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Results dataframe.
    pipelines : list of str | None
        Pipelines to keep. If None, all pipelines are kept.

    Returns
    -------
    :class:`pandas.DataFrame`
        Preprocessed copy of the data.
    """
    data = collapse_session_scores(data)
    unique_ids = data["dataset"].apply(_simplify_names)
    if len(unique_ids) != len(set(unique_ids)):
        log.warning("Dataset names are too similar, turning off name shortening")
    else:
        data["dataset"] = unique_ids
    if pipelines is not None:
        data = data[data.pipeline.isin(pipelines)]
    return data


def _extract_color_dict(handles, labels):
    """Build a color dictionary from legend handles.

    Parameters
    ----------
    handles : list
        Matplotlib legend handles.
    labels : list of str
        Corresponding labels.

    Returns
    -------
    dict
        Mapping of label to facecolor.
    """
    color_dict = {}
    for lb, h in zip(labels, handles):
        if hasattr(h, "get_facecolor"):
            fc = h.get_facecolor()
            color_dict[lb] = fc[0] if hasattr(fc, "__len__") and len(fc) > 0 else fc
        elif hasattr(h, "get_color"):
            color_dict[lb] = h.get_color()
        elif hasattr(h, "get_markerfacecolor"):
            color_dict[lb] = h.get_markerfacecolor()
        else:
            color_dict[lb] = "C0"
    return color_dict


def _nemenyi_critical_difference(n_pipelines, n_datasets, alpha):
    """Return the Nemenyi critical difference for complete benchmark blocks."""
    q_alpha = studentized_range.ppf(1 - alpha, n_pipelines, np.inf) / np.sqrt(2)
    return q_alpha * np.sqrt(n_pipelines * (n_pipelines + 1) / (6 * n_datasets))


@moabb_style
def plot_critical_difference(
    data, pipelines=None, alpha=0.05, higher_is_better=True, figsize=None
):
    """Plot average pipeline ranks and Nemenyi critical-difference groups.

    Session identity is checked before aggregation: within each
    dataset-and-subject block, every pipeline must contain the same sessions.
    Scores are then macro-averaged over sessions per subject and averaged over
    subjects within each dataset. This prevents a missing session from being
    silently averaged away while still giving every subject equal weight. Each
    dataset therefore contributes one comparable score per pipeline and one
    rank to the cross-dataset comparison.

    Parameters
    ----------
    data : pandas.DataFrame
        Output of ``Results.to_dataframe()``. Must contain ``dataset``,
        ``pipeline``, ``subject``, and ``score`` columns.
    pipelines : list of str | None
        Pipelines to include. If None, all pipelines are included.
    alpha : float
        Significance level for the Nemenyi post-hoc critical difference.
    higher_is_better : bool
        If True, larger scores receive better (lower) ranks. If False, smaller
        scores receive better ranks.
    figsize : tuple of (float, float) | None
        Figure size. If None, the width and height scale with the number of
        pipelines.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Critical-difference diagram. Horizontal bars connect maximal groups
        of pipelines whose mean-rank differences do not exceed the Nemenyi
        critical difference.

    Notes
    -----
    The comparison uses a Friedman test followed by the Nemenyi critical
    difference for complete blocks [1]_ (the same pipelines evaluated on every
    dataset). Incomplete dataset-by-pipeline score matrices are rejected
    rather than silently changing the set of benchmark datasets per pair.
    If an ``evaluation`` column is present, all rows must belong to the same
    evaluation protocol; protocol identity is never averaged away. Learning-curve
    results must also be filtered to a single requested size (``data_size_value``,
    or ``data_size`` in results without that column); permutations at that size
    are treated as repeated measurements within each session,
    and every pipeline must contain the same permutation identities per block.

    References
    ----------
    .. [1] Demšar, J. (2006). Statistical Comparisons of Classifiers over
           Multiple Data Sets. *Journal of Machine Learning Research*, 7,
           1–30. https://www.jmlr.org/papers/v7/demsar06a.html
    """
    required = {"dataset", "pipeline", "subject", "score"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"data is missing required columns: {sorted(missing)}")
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not isinstance(higher_is_better, bool):
        raise TypeError("higher_is_better must be a bool")

    selected = data.copy()
    if pipelines is not None:
        requested = list(dict.fromkeys(pipelines))
        available = set(selected["pipeline"].dropna().unique())
        missing_pipelines = [
            pipeline for pipeline in requested if pipeline not in available
        ]
        if missing_pipelines:
            raise ValueError(
                f"Requested pipelines are missing from the results: {missing_pipelines}"
            )
        selected = selected[selected["pipeline"].isin(requested)]
    if selected.empty:
        raise ValueError("No result rows remain after filtering pipelines")

    # Validate only the rows that participate in this comparison. Unselected
    # pipelines may legitimately belong to another analysis and must not poison
    # a requested subset through missing metadata or non-finite scores.
    identifier_columns = ["dataset", "pipeline", "subject"]
    missing_identifiers = [
        column for column in identifier_columns if selected[column].isna().any()
    ]
    if missing_identifiers:
        raise ValueError(
            "Critical-difference analysis does not allow missing values in "
            f"identifier columns: {missing_identifiers}"
        )

    # Results from different evaluation protocols are not exchangeable
    # benchmark blocks. Averaging them before ranking would erase protocol
    # identity (for example, WithinSession vs CrossSubject).
    if "evaluation" in selected.columns:
        if selected["evaluation"].isna().any():
            raise ValueError("evaluation must not contain missing values")
        evaluations = selected["evaluation"].unique()
        if len(evaluations) != 1:
            raise ValueError(
                "Critical-difference analysis requires a single evaluation "
                f"protocol; got {evaluations.tolist()}."
            )

    try:
        raw_scores = selected["score"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("score values must be numeric") from exc
    if not np.isfinite(raw_scores).all():
        raise ValueError("score values must be finite")

    # Learning-curve rows with different training-set sizes are different
    # experimental conditions, not repeated measurements of one benchmark block.
    # Permutations at one fixed size may be averaged, but sizes must be selected
    # explicitly before computing cross-dataset ranks.
    # One requested size (``data_size_value``) can give a different ``data_size`` in
    # each session.
    size_col = "data_size_value" if "data_size_value" in selected else "data_size"
    if size_col in selected.columns:
        if selected[size_col].isna().any():
            raise ValueError(f"{size_col} must not contain missing values")
        data_sizes = selected[size_col].unique()
        if len(data_sizes) != 1:
            raise ValueError(
                f"Critical-difference analysis requires a single {size_col}; "
                f"got {data_sizes.tolist()}. Filter the learning-curve results "
                "to one training-set size before comparison."
            )

    # Validate session coverage before collapse_session_scores() removes
    # session identity. Otherwise a pipeline that is missing one session can
    # still produce a subject-level mean and silently enter the rank comparison
    # against pipelines evaluated on the complete subject record.
    ds_col = selected["dataset"].to_numpy()
    subj_col = selected["subject"].to_numpy()
    pipe_col = selected["pipeline"].to_numpy()

    if "session" in selected.columns:
        if selected["session"].isna().any():
            raise ValueError("session must not contain missing values")
        sess_col = selected["session"].to_numpy()
        block_sessions: dict[tuple, dict] = {}
        for d, s, p, sess in zip(ds_col, subj_col, pipe_col, sess_col):
            p_map = block_sessions.setdefault((d, s), {})
            s_set = p_map.get(p)
            if s_set is None:
                p_map[p] = {sess}
            else:
                s_set.add(sess)
        for (dataset, subject), session_sets in block_sessions.items():
            reference_pipeline, reference_sessions = next(iter(session_sets.items()))
            mismatched = [
                pipeline
                for pipeline, sessions in session_sets.items()
                if sessions != reference_sessions
            ]
            if mismatched:
                raise ValueError(
                    "Critical-difference analysis requires the same sessions "
                    "for every pipeline within each dataset/subject block; "
                    f"dataset={dataset!r}, subject={subject!r}, "
                    f"{reference_pipeline!r} differs from {mismatched}."
                )

    if "permutation" in selected.columns:
        if selected["permutation"].isna().any():
            raise ValueError("permutation must not contain missing values")
        perm_col = selected["permutation"].to_numpy()
        block_perms: dict[tuple, dict] = {}
        if "session" in selected.columns:
            sess_col = selected["session"].to_numpy()
            for d, s, sess, p, perm in zip(
                ds_col, subj_col, sess_col, pipe_col, perm_col
            ):
                p_map = block_perms.setdefault((d, s, sess), {})
                p_set = p_map.get(p)
                if p_set is None:
                    p_map[p] = {perm}
                else:
                    p_set.add(perm)
        else:
            for d, s, p, perm in zip(ds_col, subj_col, pipe_col, perm_col):
                p_map = block_perms.setdefault((d, s), {})
                p_set = p_map.get(p)
                if p_set is None:
                    p_map[p] = {perm}
                else:
                    p_set.add(perm)
        for block_key, permutation_sets in block_perms.items():
            reference_pipeline, reference_permutations = next(
                iter(permutation_sets.items())
            )
            mismatched = [
                pipeline
                for pipeline, permutations in permutation_sets.items()
                if permutations != reference_permutations
            ]
            if mismatched:
                raise ValueError(
                    "Critical-difference analysis requires the same permutations "
                    "for every pipeline within each repeated-measurement block; "
                    f"block={block_key!r}, {reference_pipeline!r} differs from "
                    f"{mismatched}."
                )

    subject_group = ["pipeline", "dataset", "subject"]
    if "session" in selected.columns:
        # Average repeated folds/permutations within each session first, then
        # average sessions. This makes the documented macro-average literal:
        # a session with more repeat rows cannot receive more subject-level weight.
        selected = (
            selected.groupby(
                subject_group + ["session"], sort=False, observed=True, as_index=False
            )["score"]
            .mean()
            .groupby(subject_group, sort=False, observed=True, as_index=False)["score"]
            .mean()
        )
    else:
        selected = selected.groupby(
            subject_group, sort=False, observed=True, as_index=False
        )["score"].mean()

    # A dataset-level block is comparable only if every pipeline was scored on
    # the same subjects. A rectangular dataset-by-pipeline matrix alone is not
    # enough: silently averaging different subject cohorts can bias the ranks.
    ds_subjs: dict[Any, dict] = {}
    for d, p, s in zip(
        selected["dataset"].to_numpy(),
        selected["pipeline"].to_numpy(),
        selected["subject"].to_numpy(),
    ):
        p_map = ds_subjs.setdefault(d, {})
        s_set = p_map.get(p)
        if s_set is None:
            p_map[p] = {s}
        else:
            s_set.add(s)
    for dataset, subject_sets in ds_subjs.items():
        reference_pipeline, reference_subjects = next(iter(subject_sets.items()))
        mismatched = [
            pipeline
            for pipeline, subjects in subject_sets.items()
            if subjects != reference_subjects
        ]
        if mismatched:
            raise ValueError(
                "Critical-difference analysis requires the same subjects "
                f"for every pipeline within dataset {dataset!r}; "
                f"{reference_pipeline!r} differs from {mismatched}."
            )

    scores = (
        selected.groupby(["dataset", "pipeline"], observed=True)["score"]
        .mean()
        .unstack("pipeline")
    )
    if scores.shape[0] < 2:
        raise ValueError("At least two datasets are required")
    if scores.shape[1] < 3:
        raise ValueError(
            "At least three pipelines are required for Friedman/Nemenyi analysis"
        )
    if scores.isna().any().any():
        missing_pairs = [
            (dataset, pipeline)
            for dataset, row in scores.iterrows()
            for pipeline in scores.columns[row.isna()]
        ]
        raise ValueError(
            "Critical-difference analysis requires every pipeline on every "
            f"dataset; missing pairs: {missing_pairs}"
        )
    score_values = scores.to_numpy(dtype=float)
    if not np.isfinite(score_values).all():
        raise ValueError("score values must be finite")

    ranks = rankdata(-score_values if higher_is_better else score_values, axis=1)
    mean_ranks = pd.Series(ranks.mean(axis=0), index=scores.columns).sort_values()
    n_datasets = scores.shape[0]
    n_pipelines = scores.shape[1]
    if np.all(score_values == score_values[:, [0]]):
        # scipy returns NaN for Friedman when all measurements are identical.
        friedman_p = 1.0
    else:
        friedman_p = friedmanchisquare(
            *[score_values[:, i] for i in range(n_pipelines)]
        ).pvalue
    critical_difference = _nemenyi_critical_difference(n_pipelines, n_datasets, alpha)

    if figsize is None:
        figsize = (max(8.0, 1.2 * n_pipelines), max(4.5, 0.34 * n_pipelines + 2.5))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0.5, n_pipelines + 0.5)
    ax.set_ylim(-0.8, max(2.8, 0.28 * n_pipelines + 2.3))
    ax.set_xticks(np.arange(1, n_pipelines + 1))
    ax.set_yticks([])
    ax.set_xlabel("Mean rank (lower is better)", fontsize=FONT_SIZES["axis_label"])
    ax.set_title("Pipeline comparison across datasets", fontsize=FONT_SIZES["title"])
    ax.axhline(0, color=MOABB_DARK_TEXT, linewidth=1.4)
    ax.tick_params(axis="x", length=5, color=MOABB_DARK_TEXT)

    # Alternate label lanes so similar mean ranks do not obscure each other.
    ordered = list(mean_ranks.items())
    lane_step = 0.22
    for i, (pipeline, rank) in enumerate(ordered):
        y = 0.65 + (i // 2) * lane_step
        ax.vlines(rank, 0, y - 0.08, color=MOABB_NAVY, linewidth=0.8, alpha=0.7)
        ax.text(
            rank,
            y,
            str(pipeline),
            rotation=30,
            ha="left" if rank <= (n_pipelines + 1) / 2 else "right",
            va="bottom",
            fontsize=FONT_SIZES["source"],
            color=MOABB_DARK_TEXT,
        )
        ax.scatter(rank, 0, s=28, color=MOABB_TEAL, zorder=3)

    # In rank order, non-significant Nemenyi groups form contiguous intervals.
    rank_values = mean_ranks.to_numpy()
    groups = []
    for start in range(n_pipelines - 1):
        for end in range(start + 1, n_pipelines):
            if rank_values[end] - rank_values[start] > critical_difference:
                break
            extends_left = start > 0 and (
                rank_values[end] - rank_values[start - 1] <= critical_difference
            )
            extends_right = end < n_pipelines - 1 and (
                rank_values[end + 1] - rank_values[start] <= critical_difference
            )
            if not extends_left and not extends_right:
                groups.append((start, end))

    group_base = max(1.9, 0.65 + ((n_pipelines + 1) // 2) * lane_step + 0.25)
    for i, (start, end) in enumerate(groups):
        y = group_base + i * 0.18
        x0, x1 = rank_values[start], rank_values[end]
        ax.plot(
            [x0, x1], [y, y], color=MOABB_CORAL, linewidth=2.0, solid_capstyle="round"
        )
        ax.vlines([x0, x1], y - 0.07, y + 0.07, color=MOABB_CORAL, linewidth=1.2)

    cd_y = -0.48
    cd_x0 = 1
    cd_x1 = cd_x0 + critical_difference
    ax.set_xlim(0.5, max(n_pipelines + 0.5, cd_x1 + 0.8))
    ax.plot([cd_x0, cd_x1], [cd_y, cd_y], color=MOABB_DARK_TEXT, linewidth=2)
    ax.vlines([cd_x0, cd_x1], cd_y - 0.08, cd_y + 0.08, color=MOABB_DARK_TEXT)
    ax.text(
        cd_x1 + 0.08,
        cd_y,
        f"CD = {critical_difference:.2f}",
        va="center",
        fontsize=FONT_SIZES["source"],
        color=MOABB_DARK_TEXT,
    )
    apply_moabb_style(
        ax, title="Pipeline comparison across datasets", subtitle="", grid_axis="none"
    )
    fig.text(
        0.08,
        0.875,
        f"Friedman p = {friedman_p:.3g}  ·  N = {n_datasets} datasets  ·  α = {alpha:g}  ·  "
        "connected groups: not significantly different",
        fontsize=FONT_SIZES["subtitle"],
        color=GRID_COLOR,
        ha="left",
        va="top",
    )
    fig.subplots_adjust(top=0.82, bottom=0.17, left=0.08, right=0.95)
    return fig


@moabb_style
def score_plot(data, pipelines=None, orientation="vertical", chance_level=None):
    """Plot scores for all pipelines and all datasets.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Output of ``Results.to_dataframe()``.
    pipelines : list of str | None
        Pipelines to include in this plot.
    orientation : str
        Plot orientation, one of ``["vertical", "v", "horizontal", "h"]``.
        Defaults to ``"vertical"``.
    chance_level : None, float, or dict
        Chance level to display on the plot. Defaults to ``None``.

        - ``None`` : defaults to 0.5 for all datasets (backward compatible).
        - ``float`` : uniform chance level for all datasets.
        - ``dict`` : per-dataset chance levels. Can be a simple
          ``{dataset_name: float}`` mapping or the output of
          ``chance_by_chance``.
          When the dict includes ``'adjusted'`` entries, adjusted
          significance threshold lines are also drawn.

    Returns
    -------
    fig : :class:`matplotlib.figure.Figure`
        Pyplot handle.
    color_dict : dict
        Dictionary with the facecolor for each pipeline.
    """
    data = _prepare_plot_data(data, pipelines)
    theoretical, adjusted = _resolve_chance_levels(data, chance_level)
    data, theoretical, adjusted = _to_percentage(data, theoretical, adjusted)

    if orientation in ["horizontal", "h"]:
        y, x = "dataset", "score"
        fig = plt.figure(figsize=(8.5, 11))
    elif orientation in ["vertical", "v"]:
        x, y = "dataset", "score"
        fig = plt.figure(figsize=(11, 9.5))
    else:
        raise ValueError("Invalid plot orientation selected!")

    ax = fig.add_subplot(111)
    sea.stripplot(
        data=data,
        y=y,
        x=x,
        jitter=0.15,
        palette=MOABB_PALETTE[: data["pipeline"].nunique()],
        hue="pipeline",
        dodge=True,
        ax=ax,
        alpha=0.7,
        size=7,
    )

    datasets_order = data["dataset"].unique()

    if orientation in ["horizontal", "h"]:
        ax.set_xlim([0, 100])
        ax.set_xlabel("Score (%)", fontsize=FONT_SIZES["axis_label"] + 2)
    else:
        ax.set_ylim([0, 100])
        ax.set_ylabel("Score (%)", fontsize=FONT_SIZES["axis_label"] + 2)

    if chance_level is not None:
        _draw_chance_lines(
            ax, theoretical, datasets_order, orientation, adjusted=adjusted
        )
        if adjusted:
            _draw_adjusted_chance_lines(ax, adjusted, datasets_order, orientation)

    handles, labels = ax.get_legend_handles_labels()
    color_dict = _extract_color_dict(handles, labels)

    apply_moabb_style(ax, title="Scores per dataset and algorithm", subtitle="")
    style_legend(ax)
    fig.subplots_adjust(top=0.85, bottom=0.14)

    return fig, color_dict


@moabb_style
def distribution_plot(
    data, pipelines=None, orientation="vertical", chance_level=None, figsize=None
):
    """Plot score distributions using violin (KDE) and strip plots.

    Creates a combined violin plot and strip plot visualization that
    shows both the distribution shape (via KDE) and individual data
    points for each dataset/pipeline combination.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Output of ``Results.to_dataframe()``.
    pipelines : list of str | None
        Pipelines to include in this plot.
    orientation : str
        Plot orientation, one of ``["vertical", "v", "horizontal", "h"]``.
        Defaults to ``"vertical"``.
    chance_level : None, float, or dict
        Chance level to display on the plot. Defaults to ``None``.

        - ``None`` : defaults to 0.5 for all datasets.
        - ``float`` : uniform chance level for all datasets.
        - ``dict`` : per-dataset chance levels. Can be a simple
          ``{dataset_name: float}`` mapping or the output of
          ``chance_by_chance``.
          When the dict includes ``'adjusted'`` entries, adjusted
          significance threshold lines are also drawn.
    figsize : tuple of (float, float) | None
        Figure size. If None, defaults based on orientation.

    Returns
    -------
    fig : :class:`matplotlib.figure.Figure`
        Pyplot handle.
    color_dict : dict
        Dictionary with the facecolor for each pipeline.
    """
    data = _prepare_plot_data(data, pipelines)
    theoretical, adjusted = _resolve_chance_levels(data, chance_level)
    data, theoretical, adjusted = _to_percentage(data, theoretical, adjusted)

    if orientation in ["horizontal", "h"]:
        y, x = "dataset", "score"
        figsize = figsize or (8.5, 11)
    elif orientation in ["vertical", "v"]:
        x, y = "dataset", "score"
        figsize = figsize or (11, 9.5)
    else:
        raise ValueError("Invalid plot orientation selected!")

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111)

    # Violin plot for KDE density
    sea.violinplot(
        data=data,
        y=y,
        x=x,
        hue="pipeline",
        palette=MOABB_PALETTE[: data["pipeline"].nunique()],
        inner=None,
        alpha=0.3,
        dodge=True,
        ax=ax,
        cut=0,
        density_norm="width",
    )

    # Strip plot for individual data points
    sea.stripplot(
        data=data,
        y=y,
        x=x,
        jitter=0.15,
        palette=MOABB_PALETTE[: data["pipeline"].nunique()],
        hue="pipeline",
        dodge=True,
        ax=ax,
        alpha=0.7,
        size=5,
    )

    datasets_order = data["dataset"].unique()

    if orientation in ["horizontal", "h"]:
        ax.set_xlim([0, 100])
        ax.set_xlabel("Score (%)", fontsize=FONT_SIZES["axis_label"] + 2)
    else:
        ax.set_ylim([0, 100])
        ax.set_ylabel("Score (%)", fontsize=FONT_SIZES["axis_label"] + 2)

    if chance_level is not None:
        _draw_chance_lines(
            ax, theoretical, datasets_order, orientation, adjusted=adjusted
        )
        if adjusted:
            _draw_adjusted_chance_lines(ax, adjusted, datasets_order, orientation)

    # Deduplicate legend entries (violin + strip create duplicates)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    unique_handles = []
    unique_labels = []
    for h, lb in zip(handles, labels):
        if lb not in seen:
            seen[lb] = h
            unique_handles.append(h)
            unique_labels.append(lb)
    ax.legend(unique_handles, unique_labels)

    color_dict = _extract_color_dict(unique_handles, unique_labels)

    apply_moabb_style(
        ax, title="Score distributions per dataset and algorithm", subtitle=""
    )
    style_legend(ax)
    fig.subplots_adjust(top=0.85, bottom=0.14)
    return fig, color_dict


@moabb_style
def codecarbon_plot(
    data,
    order_list=None,
    pipelines=None,
    country="",
    include_efficiency=False,
    include_power_vs_score=False,
):
    """Plot code carbon consumption for results from the benchmark.

    Creates comprehensive emissions visualizations leveraging detailed CodeCarbon
    tracking data. By default, shows CO2 emissions per dataset and algorithm.
    Additional metrics can be enabled to show efficiency trade-offs and hardware
    utilization.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Output of Results.to_dataframe() containing benchmark results.
        Include 'carbon_emission' in kilograms and 'score'.
    order_list : list of str or None
        Order of pipelines to include in the plot. If None, uses default order.
        Defaults to ``None``.
    pipelines : list of str or None
        Specific pipelines to include in the plot. If None, includes all pipelines.
        Defaults to ``None``.
    country : str
        Country name to include in plot titles for geographic context.
        Defaults to ``""``.
    include_efficiency : bool
        If True, adds subplot showing energy efficiency (score per kg CO2).
        Highlights pipelines with best score-to-emissions ratio.
        Defaults to ``False``.
    include_power_vs_score : bool
        If True, adds subplot showing score vs emissions scatter plot.
        Useful for identifying Pareto-optimal pipelines balancing performance
        and sustainability.

    Returns
    -------
    fig : :class:`matplotlib.figure.Figure`
        Pyplot figure handle containing the requested visualizations.

    Notes
    -----
    The function expects CodeCarbon to have been enabled during benchmark with
    output_methods=['csv'] to capture detailed emissions data. If detailed metrics
    are unavailable, falls back to basic CO2 emissions visualization.

    The plot uses logarithmic scale for CO2 emissions due to potential wide
    variance across different datasets and pipeline types.

    Examples
    --------
    Basic usage (emissions only):
    >>> results = benchmark(
    ...     pipelines="./pipelines/", codecarbon_config={"output_methods": ["csv"]}
    ... )
    >>> results["carbon_emission"] /= 1000  # grams to kilograms
    >>> fig = codecarbon_plot(results)

    With efficiency metrics:
    >>> fig = codecarbon_plot(results, include_efficiency=True, country="France")

    With multiple views:
    >>> fig = codecarbon_plot(
    ...     results,
    ...     include_efficiency=True,
    ...     include_power_vs_score=True,
    ...     order_list=["CSP+SVM", "Tangent Space LR"],
    ...     pipelines=["CSP+SVM", "Tangent Space LR"],
    ... )
    """
    data = collapse_session_scores(data)
    unique_ids = data["dataset"].apply(_simplify_names)
    if len(unique_ids) != len(set(unique_ids)):
        log.warning("Dataset names are too similar, turning off name shortening")
    else:
        data["dataset"] = unique_ids

    if pipelines is not None:
        data = data[data.pipeline.isin(pipelines)]

    # Rename for consistency
    if "carbon emission" in data.columns:
        data = data.rename(columns={"carbon emission": "carbon_emission"})

    # Prepare data for main plot
    plot_data = data.copy()

    # Determine number of subplots
    n_plots = 1
    if include_efficiency and "carbon_emission" in plot_data.columns:
        n_plots += 1
    if include_power_vs_score and "carbon_emission" in plot_data.columns:
        n_plots += 1

    # Create figure with subplots if needed
    if n_plots > 1:
        fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 8))
        # axes is already a numpy array of Axes objects
    else:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8.5))
        axes = [ax]  # Wrap single axis in list for consistent indexing

    # Plot 1: Main CO2 emissions by dataset and algorithm
    ax = axes[0]
    means = plot_data.groupby(["dataset", "pipeline"])["carbon_emission"].mean().unstack()
    unique_pipelines = (
        [p for p in order_list if p in means] if order_list else list(means)
    )
    if unique_pipelines:
        means[unique_pipelines].plot.bar(ax=ax, color=MOABB_PALETTE, rot=0, alpha=0.8)

    ax.set_yscale("log")
    ax.set_ylabel(r"$CO_2$ Emission (kg, Log Scale)")
    ax.set_xlabel("Dataset")
    co2_title = r"$CO_2$ Emission per Dataset and Algorithm"
    if country:
        co2_title += f" {country}"
    ax.legend(title="Pipeline", bbox_to_anchor=(1.05, 1), loc="upper left")

    apply_moabb_style(
        ax, title=co2_title, subtitle="Average emissions by pipeline", accent_line=True
    )
    style_legend(ax)

    # Plot 2: Energy efficiency (score per kg CO2)
    if include_efficiency and n_plots > 1:
        ax = axes[1]
        efficiency_data = plot_data.groupby("pipeline").agg(
            avg_score=("score", "mean"),
            avg_emissions=("carbon_emission", "mean"),
            n_evals=("score", "size"),
        )
        efficiency_data["efficiency"] = (
            efficiency_data["avg_score"] / efficiency_data["avg_emissions"]
        )
        efficiency_data = efficiency_data.sort_values("efficiency", ascending=False)

        colors = [
            (
                MOABB_PALETTE[unique_pipelines.index(p) % len(MOABB_PALETTE)]
                if p in unique_pipelines
                else MOABB_PALETTE[0]
            )
            for p in efficiency_data.index
        ]
        bars = ax.barh(efficiency_data.index, efficiency_data["efficiency"], color=colors)

        # Add value labels on bars
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.2f}",
                ha="left",
                va="center",
                fontsize=FONT_SIZES["annotation"],
            )

        ax.set_xlabel("Energy Efficiency (Score / kg CO2)")
        apply_moabb_style(
            ax,
            title="Pipeline Energy Efficiency",
            subtitle="Higher is better",
            accent_line=False,
            source="",
            grid_axis="x",
        )

    # Plot 3: Score vs Emissions scatter
    if include_power_vs_score:
        ax = axes[-1]
        scatter_data = plot_data.groupby("pipeline").agg(
            avg_score=("score", "mean"),
            avg_emissions=("carbon_emission", "mean"),
            count=("score", "size"),
        )

        for _idx, (pipeline, row) in enumerate(scatter_data.iterrows()):
            color = (
                MOABB_PALETTE[unique_pipelines.index(pipeline) % len(MOABB_PALETTE)]
                if pipeline in unique_pipelines
                else MOABB_PALETTE[0]
            )
            ax.scatter(
                row["avg_emissions"],
                row["avg_score"],
                s=300,
                alpha=0.7,
                color=color,
                edgecolors=MOABB_DARK_TEXT,
                linewidth=1.5,
            )
            ax.annotate(
                pipeline,
                (row["avg_emissions"], row["avg_score"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=FONT_SIZES["annotation"],
                fontweight="bold",
            )

        ax.set_xlabel(r"Avg CO$_2$ Emissions (kg)")
        ax.set_ylabel("Mean score")
        ax.set_xscale("log")
        apply_moabb_style(
            ax,
            title="Score vs Emissions Trade-off",
            subtitle="Higher scores and lower emissions are better",
            accent_line=False,
            source="",
            grid_axis="both",
        )

    fig.subplots_adjust(top=0.85, bottom=0.14)
    return fig


def emissions_summary(data, order_list=None, pipelines=None):
    """Generate a summary report of emissions metrics from benchmark results.

    Provides comprehensive analysis of energy consumption and sustainability
    metrics across pipelines, including efficiency rankings and trade-offs.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Output of Results.to_dataframe() containing benchmark results.
        Include 'carbon_emission' in kilograms and 'score'.
    order_list : list of str or None
        Order of pipelines to include in the summary. Defaults to ``None``.
    pipelines : list of str or None
        Specific pipelines to include in the summary. Defaults to ``None``.

    Returns
    -------
    summary : :class:`pandas.DataFrame`
        Summary statistics with columns:
        - pipeline : Pipeline name
        - avg_score : Mean subject score
        - avg_emissions : Mean subject emissions per session (kg)
        - total_emissions : Total CO2 emissions (kg)
        - efficiency : Score per kg CO2 (higher is better)
        - n_evaluations : Number of evaluations with measured emissions

    Examples
    --------
    >>> results = benchmark(pipelines="./pipelines/", ...)
    >>> results["carbon_emission"] /= 1000  # grams to kilograms
    >>> summary = emissions_summary(results)
    >>> print(summary.sort_values("efficiency", ascending=False))
    """
    if pipelines is not None:
        data = data[data.pipeline.isin(pipelines)]

    if "carbon emission" in data.columns:
        data = data.rename(columns={"carbon emission": "carbon_emission"})

    if "carbon_emission" not in data.columns:
        log.warning("No carbon_emission data found in results")
        return None

    # Calculate summary statistics per pipeline
    grouped = collapse_session_scores(data).groupby("pipeline", observed=True)
    # One measured fit may supply scores for several held-out sessions.
    dedup_data = data
    if "codecarbon_task_name" in data:
        key_cols = ["pipeline", "codecarbon_task_name"]
        if "dataset" in data.columns:
            key_cols.insert(0, "dataset")
        # Prefer measured rows over NaN rows when deduplicating shared tasks.
        ordered = data.sort_values("carbon_emission", na_position="last")
        task = ordered["codecarbon_task_name"]
        duplicate = ordered.duplicated(key_cols)
        dedup_data = ordered[~duplicate | task.isna() | (task == "")]
    emissions = dedup_data.groupby("pipeline", observed=True)["carbon_emission"]
    summary = pd.DataFrame(
        {
            "avg_score": grouped["score"].mean(),
            "std_score": grouped["score"].std(),
            "avg_emissions": grouped["carbon_emission"].mean(),
            "total_emissions": emissions.sum(min_count=1),
            "n_evaluations": emissions.count().astype(float),
        }
    )

    # Calculate efficiency metrics
    summary["efficiency"] = summary["avg_score"] / summary["avg_emissions"]
    summary["emissions_per_eval"] = summary["total_emissions"] / summary["n_evaluations"]

    # Reorder columns
    summary = summary[
        [
            "avg_score",
            "std_score",
            "avg_emissions",
            "total_emissions",
            "emissions_per_eval",
            "efficiency",
            "n_evaluations",
        ]
    ]

    # Apply ordering if provided
    if order_list is not None:
        existing_order = [p for p in order_list if p in summary.index]
        summary = summary.loc[existing_order]

    return summary


def _draw_paired_chance_region(ax, theoretical, adjusted, min_chance):
    """Draw chance level crosshair and significance band on a paired plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    theoretical : dict[str, float]
        Per-dataset theoretical chance levels (in percentage).
    adjusted : dict[str, dict[float, float]] or None
        Per-dataset adjusted levels (in percentage).
    min_chance : float
        Minimum theoretical chance level in percentage (used for crosshair).
    """
    # Draw crosshair at theoretical chance level
    ax.axhline(min_chance, linestyle="--", color=_CHANCE_COLOR, linewidth=1.2, alpha=0.5)
    ax.axvline(min_chance, linestyle="--", color=_CHANCE_COLOR, linewidth=1.2, alpha=0.5)

    # Draw shaded band if adjusted significance thresholds are available
    max_adj = _max_adjusted_threshold(adjusted)
    if max_adj is not None:
        ax.axhspan(ax.get_ylim()[0], max_adj, color=_CHANCE_COLOR, alpha=0.06, zorder=0)
        ax.axvspan(ax.get_xlim()[0], max_adj, color=_CHANCE_COLOR, alpha=0.06, zorder=0)

    # Annotate at the top-right edge of the shaded band
    if max_adj is not None:
        label = _chance_by_chance_label_text(max_adj)
        ax.annotate(
            label,
            xy=(1, max_adj),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 6),
            textcoords="offset points",
            va="bottom",
            ha="right",
            **_CHANCE_ANNOT_KW,
        )
    else:
        pct = f"{min_chance:.0f}%"
        label = f"Chance level ({pct}) \u2014 Combrisson & Jerbi (2015)"
        ax.annotate(
            label,
            xy=(1, min_chance),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 6),
            textcoords="offset points",
            va="bottom",
            ha="right",
            **_CHANCE_ANNOT_KW,
        )


@moabb_style
def paired_plot(data, alg1, alg2, chance_level=None):
    """Generate a figure with a paired plot.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Dataframe obtained from evaluation.
    alg1 : str
        Name of a member of column ``data.pipeline``.
    alg2 : str
        Name of a member of column ``data.pipeline``.
    chance_level : None, float, or dict
        Chance level used to set axis limits and draw reference lines.
        Defaults to ``None``.

        - ``None`` : defaults to 0.5.
        - ``float`` : uniform chance level.
        - ``dict`` : per-dataset levels (the minimum value across datasets
          is used for axis limits).  When adjusted significance thresholds
          are included, a shaded band marks the "not significantly above
          chance" region.

    Returns
    -------
    fig : :class:`matplotlib.figure.Figure`
        Pyplot handle.
    """
    data = collapse_session_scores(data)
    data = data[data.pipeline.isin([alg1, alg2])]

    theoretical, adjusted = _resolve_chance_levels(data, chance_level)
    min_chance = min(theoretical.values()) if theoretical else 0.5
    min_chance *= 100
    _, theoretical, adjusted = _to_percentage(data, theoretical, adjusted)

    data = data.pivot(index=["subject", "dataset"], columns="pipeline", values="score")
    data = data.reset_index()
    data[alg1] = data[alg1] * 100
    data[alg2] = data[alg2] * 100

    fig = plt.figure(figsize=(11, 9.5))
    ax = fig.add_subplot(111)
    ax.scatter(
        data[alg1],
        data[alg2],
        color=MOABB_PALETTE[0],
        edgecolors=MOABB_PALETTE[4],
        alpha=0.7,
        s=50,
        zorder=3,
    )
    ax.plot([min_chance, 100], [min_chance, 100], ls="--", c=GRID_COLOR, linewidth=1)
    ax.set_xlim([min_chance, 100])
    ax.set_ylim([min_chance, 100])
    if chance_level is not None:
        _draw_paired_chance_region(ax, theoretical, adjusted, min_chance)
    ax.set_xlabel(f"{alg1} (%)", fontsize=FONT_SIZES["axis_label"])
    ax.set_ylabel(f"{alg2} (%)", fontsize=FONT_SIZES["axis_label"])

    apply_moabb_style(ax, title=f"{alg1} vs {alg2}", grid_axis="both")
    fig.subplots_adjust(top=0.85, bottom=0.14)
    return fig


@moabb_style
def summary_plot(sig_df, effect_df, p_threshold=0.05, simplify=True):
    """Significance matrix to compare pipelines.

    Visualize significances as a heatmap with green/grey/red for significantly
    higher/significantly lower.

    Parameters
    ----------
    sig_df: :class:`pandas.DataFrame`
        DataFrame of pipeline x pipeline where each value is a p-value,
    effect_df: :class:`pandas.DataFrame`
        DataFrame where each value is an effect size

    Returns
    -------
    fig: :class:`matplotlib.figure.Figure`
        Pyplot handle
    """
    if simplify:
        unique_ids = [_simplify_names(x) for x in effect_df.columns]
        if len(unique_ids) != len(set(unique_ids)):
            log.warning("Pipeline names are too similar, turning off name shortening")
        else:
            effect_df.columns = effect_df.columns.map(_simplify_names)
            sig_df.columns = sig_df.columns.map(_simplify_names)
    eff_arr = effect_df.to_numpy()
    sig_arr = sig_df.to_numpy(copy=True)
    n_rows, n_cols = eff_arr.shape
    annot_arr = np.empty((n_rows, n_cols), dtype=object)
    for r in range(n_rows):
        for c in range(n_cols):
            ev = eff_arr[r, c]
            sv = sig_arr[r, c]
            if ev > 0:
                annot_arr[r, c] = f"{ev:.2f}\np={sv:1.0e}"
            else:
                if sv < p_threshold:
                    sig_arr[r, c] = 1e-110
                annot_arr[r, c] = ""
    sig_df.iloc[:, :] = sig_arr
    annot_df = pd.DataFrame(annot_arr, index=effect_df.index, columns=effect_df.columns)
    fig = plt.figure(figsize=(10, 9.5))
    ax = fig.add_subplot(111)

    sea.heatmap(
        data=-np.log(sig_df),
        annot=annot_df,
        fmt="",
        cmap=_MOABB_SIGNIFICANCE_CMAP,
        linewidths=1,
        linecolor="0.8",
        annot_kws={"size": FONT_SIZES["annotation"]},
        cbar=False,
        vmin=-np.log(0.05),
        vmax=-np.log(1e-100),
    )
    for lb in ax.get_xticklabels():
        lb.set_rotation(45)
        lb.set_ha("right")
    ax.tick_params(axis="y", rotation=0.9)

    apply_moabb_style(
        ax,
        title="Algorithm comparison",
        subtitle="Significance matrix (effect size and p-values)",
        grid_axis="none",
    )
    fig.subplots_adjust(top=0.85, bottom=0.18)
    return fig


@moabb_style
def meta_analysis_plot(stats_df, alg1, alg2):  # noqa: C901
    """Meta-analysis to compare two algorithms across several datasets.

    A meta-analysis style plot that shows the standardized effect with
    confidence intervals over all datasets for two algorithms.
    Hypothesis is that alg1 is larger than alg2

    Parameters
    ----------
    stats_df: :class:`pandas.DataFrame`
        DataFrame generated by compute_dataset_statistics
    alg1: str
        Name of first pipeline
    alg2: str
        Name of second pipeline

    Returns
    -------
    fig: :class:`matplotlib.figure.Figure`
        Pyplot handle
    """

    def _marker(pval):
        if pval < 0.001:
            return "$***$", 100
        elif pval < 0.01:
            return "$**$", 70
        elif pval < 0.05:
            return "$*$", 30
        else:
            raise ValueError("insignificant pval {}".format(pval))

    pipe1_vals = stats_df["pipe1"].to_numpy()
    pipe2_vals = stats_df["pipe2"].to_numpy()
    unique_pipes = set(pd.unique(pipe1_vals))
    if alg1 not in unique_pipes:  # was assert, now raises properly
        raise ValueError(f"algorithm '{alg1}' not found in stats_df")
    if alg2 not in unique_pipes:  # was assert
        raise ValueError(f"algorithm '{alg2}' not found in stats_df")
    df_fw = stats_df.loc[(pipe1_vals == alg1) & (pipe2_vals == alg2)].sort_values(
        by="pipe1"
    )
    df_bk = stats_df.loc[(pipe1_vals == alg2) & (pipe2_vals == alg1)].sort_values(
        by="pipe1"
    )
    dsets = pd.unique(df_fw["dataset"])
    simplify = True
    unique_ids = [_simplify_names(x) for x in dsets]
    if len(unique_ids) != len(set(unique_ids)):
        log.warning("Dataset names are too similar, turning off name shortening")
        simplify = False
    fig_height = max(5.5, 1.2 * (len(dsets) + 2.5))
    fig = plt.figure(figsize=(11, fig_height))
    gs = gridspec.GridSpec(1, 5, width_ratios=[1, 1, 1, 1, 0.65], wspace=0.06)
    sig_ind = []
    pvals = []
    ax = fig.add_subplot(gs[0, :-1])
    ax.set_yticks(np.arange(len(dsets) + 1))
    if simplify:
        ax.set_yticklabels(["Meta-effect"] + list(unique_ids))
    else:
        ax.set_yticklabels(["Meta-effect"] + list(dsets))
    pval_ax = fig.add_subplot(gs[0, -1], sharey=ax)
    plt.setp(pval_ax.get_yticklabels(), visible=False)
    _min = 0.0
    _max = 0.0
    fw_map = {
        d: (nsub, smd, p)
        for d, nsub, smd, p in zip(
            df_fw["dataset"].to_numpy(),
            df_fw["nsub"].to_numpy(),
            df_fw["smd"].to_numpy(),
            df_fw["p"].to_numpy(),
        )
    }
    bk_p_map = dict(zip(df_bk["dataset"].to_numpy(), df_bk["p"].to_numpy()))
    for ind, d in enumerate(dsets):
        nsub, v, p_fw = fw_map[d]
        ci_val = float(t.ppf(0.95, nsub - 1) / np.sqrt(nsub))
        if v > 0:
            if p_fw < 0.05:
                sig_ind.append(ind)
                pvals.append(p_fw)
        else:
            p_bk = bk_p_map[d]
            if p_bk < 0.05:
                sig_ind.append(ind)
                pvals.append(p_bk)
        _min = _min if (_min < (v - ci_val)) else (v - ci_val)
        _max = _max if (_max > (v + ci_val)) else (v + ci_val)
        ax.plot(
            np.array([v - ci_val, v + ci_val]), np.ones((2,)) * (ind + 1), c=MOABB_SKY
        )
    _range = max(abs(_min), abs(_max)) * 1.25  # extra breathing room
    ax.set_xlim((0 - _range, 0 + _range))
    fw_smd_arr = df_fw["smd"].to_numpy()
    fw_nsub_arr = df_fw["nsub"].to_numpy()
    final_effect = combine_effects(fw_smd_arr, fw_nsub_arr)
    ax.scatter(
        np.concatenate([[final_effect], fw_smd_arr]),
        np.arange(len(dsets) + 1),
        s=np.array([50] + [30] * len(dsets)),
        marker="D",
        c=[MOABB_NAVY] + [MOABB_SKY] * len(dsets),
    )
    for i, p in zip(sig_ind, pvals):
        m, s = _marker(p)
        ax.scatter(fw_smd_arr[i], i + 1.4, s=s, marker=m, color=MOABB_CORAL)
    # pvalues axis stuf
    pval_ax.set_xlim([-0.1, 0.1])
    pval_ax.grid(False)
    pval_fontsize = FONT_SIZES["tick_label"] + 2
    pval_ax.set_title("p-value", fontdict={"fontsize": FONT_SIZES["annotation"] + 2})
    pval_ax.set_xticks([])
    for spine in pval_ax.spines.values():
        spine.set_visible(False)
    for ind, p in zip(sig_ind, pvals):
        pval_ax.text(
            0,
            ind + 1,
            horizontalalignment="center",
            verticalalignment="center",
            s="{:.2e}".format(p),
            fontsize=pval_fontsize,
            color=MOABB_DARK_TEXT,
        )
    if final_effect > 0:
        p = combine_pvalues(df_fw["p"], df_fw["nsub"])
        if p < 0.05:
            m, s = _marker(p)
            ax.scatter([final_effect], [-0.4], s=s, marker=m, c=MOABB_CORAL)
            pval_ax.text(
                0,
                0,
                horizontalalignment="center",
                verticalalignment="center",
                s="{:.2e}".format(p),
                fontsize=pval_fontsize,
                color=MOABB_DARK_TEXT,
            )
    else:
        p = combine_pvalues(df_bk["p"], df_bk["nsub"])
        if p < 0.05:
            m, s = _marker(p)
            ax.scatter([final_effect], [-0.4], s=s, marker=m, c=MOABB_CORAL)
            pval_ax.text(
                0,
                0,
                horizontalalignment="center",
                verticalalignment="center",
                s="{:.2e}".format(p),
                fontsize=pval_fontsize,
                color=MOABB_DARK_TEXT,
            )

    ax.axvline(0, linestyle="--", c=GRID_COLOR)
    ax.axhline(0.5, linestyle="-", linewidth=3, c=MOABB_NAVY)
    xaxis_fontsize = FONT_SIZES["axis_label"] + 3
    ax.set_xlabel("Standardized Mean Difference", fontsize=xaxis_fontsize)
    ax.tick_params(axis="x", labelsize=FONT_SIZES["tick_label"] + 2)

    apply_moabb_style(ax, title=f"{alg1} vs {alg2}", subtitle="", grid_axis="none")
    fig.subplots_adjust(top=0.85, bottom=0.16)

    # Draw comparison caption anchored to x=0 so "|" is exactly on the zero line.
    # Split into three text artists to keep center stable regardless of name length.
    y_caption = 0.99
    gap_pts = 8.0
    caption_fontsize = FONT_SIZES["subtitle"] - 1
    base_transform = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    left_transform = base_transform + mtransforms.ScaledTranslation(
        -gap_pts / 72.0, 0.0, fig.dpi_scale_trans
    )
    right_transform = base_transform + mtransforms.ScaledTranslation(
        gap_pts / 72.0, 0.0, fig.dpi_scale_trans
    )

    ax.text(
        0,
        y_caption,
        f"< {alg2} better",
        fontsize=caption_fontsize,
        color=GRID_COLOR,
        ha="right",
        va="bottom",
        transform=left_transform,
        clip_on=False,
    )
    ax.text(
        0,
        y_caption,
        "|",
        fontsize=caption_fontsize + 1,
        color=GRID_COLOR,
        ha="center",
        va="bottom",
        transform=base_transform,
        clip_on=False,
    )
    ax.text(
        0,
        y_caption,
        f"{alg1} better >",
        fontsize=caption_fontsize,
        color=GRID_COLOR,
        ha="left",
        va="bottom",
        transform=right_transform,
        clip_on=False,
    )

    return fig


def _get_hexa_grid(n, diameter, center, random_state=0):
    rng = np.random.default_rng(random_state)
    x = np.arange(n) - n // 2 + rng.random()
    y = np.arange(n) - n // 2 + rng.random()
    x, y = np.meshgrid(x, y)
    x = x.flatten()
    y = y.flatten()
    return (
        np.concatenate([x, x + 0.5]) * diameter + center[0],
        np.concatenate([y, y + 0.5]) * diameter * np.sqrt(3) + center[1],
    )


def _get_bubble_coordinates(n, diameter, center, random_state=0):
    x, y = _get_hexa_grid(n, diameter, center, random_state=random_state)
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    dort_idx = dist.argsort()
    x = x[dort_idx]
    y = y[dort_idx]
    return x[:n], y[:n]


def _plot_shape(shape, *args, **kwargs):
    if shape == "circle":
        return Circle(*args, **kwargs)
    elif shape == "hexagon":
        return RegularPolygon(*args, numVertices=6, **kwargs)
    else:
        raise ValueError(f"Unknown shape {shape}")


def _plot_hexa_bubbles(
    *,
    n: int,
    diameter: float,
    center: tuple[float, float] = (0.0, 0.0),
    ax,
    shape: Literal["circle", "hexagon"] = "circle",
    gap: float = 0.0,
    gid: str | None = None,
    random_state=0,
    **kwargs,
):
    x, y = _get_bubble_coordinates(n, diameter + gap, center, random_state=random_state)
    bubbles = [
        _plot_shape(shape, (xi, yi), radius=diameter / 2, **kwargs)
        for xi, yi in zip(x, y)
    ]
    collection = PatchCollection(bubbles, match_original=True)
    if gid is not None:
        collection.set_gid(gid)
    ax.add_collection(collection)
    return x, y


def _add_bubble_legend(scale, size_mode, color_map, alphas, fontsize, shape, x0, y0, ax):
    circles = []  # (text, diameter, alpha, color)
    alpha = alphas[0]
    # sizes
    if size_mode == "count":
        sizes = [("100 trials", 100), ("1000 trials", 1000), ("10000 trials", 10000)]
    elif size_mode == "duration":
        sizes = [("6 minutes", 60 * 6), ("1 hour", 60 * 60), ("10 hours", 60 * 60 * 10)]
    else:
        raise ValueError(f"Unknown size_mode {size_mode}")
    for desc, size in sizes:
        circles.append((desc, np.log(size) * scale, alpha, "black"))
    circles.append(None)
    # colour
    for paradigm, c in color_map.items():
        circles.append((paradigm, np.log(1000) * scale, alpha, c))
    circles.append(None)
    # intensity
    for n_sessions in (1, 3, 5):
        # same clamping as the bubbles, so a shorter alphas list is accepted
        alpha = alphas[min(n_sessions, len(alphas)) - 1]
        text = f"{n_sessions} session{'s' if n_sessions > 1 else ''}"
        circles.append((text, np.log(1000) * scale, alpha, "black"))

    for i, item in enumerate(reversed(circles)):
        if item is None:
            continue
        text, diameter, alpha, color = item
        y = i * fontsize / 2 + y0
        bubble = _plot_shape(
            shape,
            (x0, y),
            radius=diameter / 2,
            alpha=alpha,
            color=color,
            lw=0,
            gid=f"legend/bubble/{text}",
        )
        ax.add_patch(bubble)
        ax.text(
            x0 + 5,
            y,
            text,
            ha="left",
            va="center",
            fontsize=fontsize,
            gid=f"legend/text/{text}",
        )


def _get_dataset_parameters(dataset):
    row = dataset._summary_table
    dataset_name = dataset.__class__.__name__
    paradigm = dataset.paradigm
    n_subjects = len(dataset.subject_list)
    n_sessions = _match_int(row["#Sessions"])
    n_trials = _compute_n_trials(row, paradigm)
    if n_trials is None:
        # Fallback for unparsable trial counts
        n_trials = _match_int(row.get("#Trials / class", "1"), default=1)
    trial_len = _match_float(row["Trials length (s)"])
    return (dataset_name, paradigm, n_subjects, n_sessions, n_trials, trial_len)


def get_bubble_size(size_mode, n_sessions, n_trials, trial_len):
    """Size of the bubble of one subject.

    ``n_trials`` is the number of trials of one subject over all of its
    sessions and runs (the ``#Trials / class`` convention of the summary
    tables), so the size does not depend on ``n_sessions``: the number of
    sessions only sets the bubble transparency in
    :func:`dataset_bubble_plot`. ``n_sessions`` is kept in the signature for
    backward compatibility.
    """
    if size_mode == "duration":
        return n_trials * trial_len
    elif size_mode == "count":
        return n_trials
    else:
        raise ValueError(f"Unknown size_mode {size_mode}")


def get_dataset_area(
    n_subjects: int,
    n_sessions: int,
    n_trials: int,
    trial_len: float,
    scale: float = 0.5,
    size_mode: Literal["count", "duration"] = "count",
    gap: float = 0.0,
):
    size = get_bubble_size(
        size_mode=size_mode, n_sessions=n_sessions, n_trials=n_trials, trial_len=trial_len
    )
    diameter = np.log(size) * scale + gap
    return n_subjects * 3 * 3**0.5 / 8 * diameter**2  # area of hexagons


@moabb_style
def dataset_bubble_plot(
    dataset=None,
    center: tuple[float, float] = (0.0, 0.0),
    scale: float = 0.5,
    size_mode: Literal["count", "duration"] = "count",
    shape: Literal["circle", "hexagon"] = "circle",
    gap: float = 0.0,
    color_map: dict[str, Any] | None = None,
    alphas: Sequence[float] | None = None,
    title: bool = True,
    legend: bool = True,
    legend_position: tuple[float, float] | None = None,
    fontsize: int = 8,
    ax=None,
    scale_ax: bool = True,
    dataset_name: str | None = None,
    paradigm: str | None = None,
    n_subjects: int | None = None,
    n_sessions: int | None = None,
    n_trials: int | None = None,
    trial_len: float | None = None,
    random_state: int | np.random.Generator | None = 0,
):
    """Plot a bubble plot for a dataset.

    Each bubble represents one subject. The size of the bubble is
    proportional to the number of trials per subject (all sessions and runs
    together) on a log scale, the color represents the paradigm, and the
    alpha is proportional to the number of sessions.

    You may pass a :class:`moabb.datasets.base.BaseDataset` object
    via the ``dataset`` parameret, and all the characteristics of this dataset
    will be extracted automatically.
    Alternatively, if you want to plot a dataset not present in MOABB,
    you can directly pass the characteristics of the dataset via the
    ``dataset_name``, ``paradigm``, ``n_subjects``, ``n_sessions``,
    ``n_trials``, and ``trial_len`` parameters.
    If you pass both the dataset object and some parameters, the parameters
    passed will override the ones extracted from the dataset object.

    Parameters
    ----------
    dataset: :class:`~moabb.datasets.base.BaseDataset`
        Dataset to plot
    center: tuple[float, float]
        Coordinates of the center of the plot
    scale: float
        Scaling factor applied to the bubble sizes.
    size_mode: Literal["count", "duration"]
        Specifies how the size of the bubbles is calculated.
        Either "count" (number of trials) or "duration"
        (number of trials times trial duration).
    shape: Literal["circle", "hexagon"]
        Shape of the bubbles. Either "circle" or "hexagon".
    gap: float
        Gap between the bubbles.
    color_map: dict[str, Any] | None
        Dictionary that maps paradigms to colors. If None,
        the tab10 color map is used.
    alphas: Sequence[float] | None
        List of alpha values for the bubbles. If None, a default
        list is used.
    title: bool
        Whether to display the dataset title in the center of the plot.
    legend: bool
        Whether to display the legend.
    legend_position : tuple[float, float] or None
        Coordinates of the bottom left corner of the legend.
        Defaults to ``None``.
        If None, the legend is placed at the bottom right of the plot.
    fontsize: int
        Font size of the legend text.
    ax: matplotlib.axes.Axes | None
        Axes to plot on. If None, the default axes are used.
    scale_ax: bool
        Whether to scale the axes to be equal and in the correct range.
    dataset_name: str | None
        Name of the dataset. Required if ``dataset`` is None.
    paradigm: str | None
        Paradigm name. Required if ``dataset`` is None.
    n_subjects: int | None
        Number of subjects. Required if ``dataset`` is None.
    n_sessions: int | None
        Number of sessions per subject; it sets the bubble transparency only.
        Required if ``dataset`` is None.
    n_trials: int | None
        Number of trials per subject, all sessions and runs together.
        Required if ``dataset`` is None.
    trial_len: float | None
        Duration of one trial, in seconds. Required if ``dataset`` is None.
    random_state: int | numpy.random.Generator | None
        Controls the small offset used to arrange subjects on the hexagonal grid.
        The default, 0, produces reproducible layouts. Pass ``None`` for a fresh,
        non-deterministic layout on each call.
    """
    p = sea.color_palette("tab10", 6)
    color_map = color_map or dict(
        zip(["imagery", "cognitive", "p300", "ssvep", "cvep", "rstate"], p)
    )

    alphas = alphas or [0.8, 0.65, 0.5, 0.35, 0.2]

    if dataset is not None:
        _dataset_name, _paradigm, _n_subjects, _n_sessions, _n_trials, _trial_len = (
            _get_dataset_parameters(dataset)
        )
        dataset_name = dataset_name or _dataset_name
        paradigm = paradigm or _paradigm
        n_subjects = n_subjects or _n_subjects
        n_sessions = n_sessions or _n_sessions
        n_trials = n_trials or _n_trials
        trial_len = trial_len or _trial_len
    else:
        if any(
            x is None for x in [dataset_name, n_subjects, n_sessions, n_trials, trial_len]
        ):
            raise ValueError(
                "If dataset is None, then dataset_name, n_subjects, n_sessions, "
                "n_trials and trial_len must be provided"
            )
    size = get_bubble_size(
        size_mode=size_mode, n_sessions=n_sessions, n_trials=n_trials, trial_len=trial_len
    )

    ax = ax or plt.gca()
    x, y = _plot_hexa_bubbles(
        n=n_subjects,
        color=color_map[paradigm],
        ax=ax,
        diameter=np.log(size) * scale,
        alpha=alphas[min(n_sessions, len(alphas)) - 1],
        lw=0,
        center=center,
        shape=shape,
        gap=gap,
        gid=f"bubbles/{dataset_name}",
        random_state=random_state,
    )
    if title:
        ax.text(
            center[0],
            center[1],
            dataset_name,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="black",
            bbox={
                "facecolor": "white",
                "alpha": 0.6,
                "linewidth": 0,
                "boxstyle": "round,pad=0.5",
            },
            gid=f"title/{dataset_name}",
        )
        # bbox is better than path_effects as the text is not converted to a path.
        # we can still select it in a pdf. Also the file is lighter.
    if legend:
        legend_position = legend_position or (x.max() + fontsize, y.min())
        _add_bubble_legend(
            scale=scale,
            size_mode=size_mode,
            color_map=color_map,
            alphas=alphas,
            fontsize=fontsize,
            x0=legend_position[0],
            y0=legend_position[1],
            ax=ax,
            shape=shape,
        )
    ax.axis("off")
    if scale_ax:
        ax.axis("equal")
        ax.autoscale()
    return ax


def _is_real_numeric_dtype(dtype) -> bool:
    """Return True for real integer/floating dtypes, rejecting bool/complex/object."""
    return (
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
        and not pd.api.types.is_complex_dtype(dtype)
    )


def _is_predictions_dataframe(df: pd.DataFrame) -> bool:
    """Return True if *df* looks like ``trial_predictions`` output rather than a matrix."""
    if not {"truth", "prediction"}.issubset(df.columns):
        return False
    if (
        df.shape[0] > 0
        and df.shape[0] == df.shape[1]
        and list(df.index) == list(df.columns)
        and all(_is_real_numeric_dtype(dt) for dt in df.dtypes)
    ):
        return False
    return True


def _normalize_confusion_matrix(
    values: np.ndarray, normalize: Literal["true", "pred", "all"] | None
) -> np.ndarray:
    """Normalize a 2D numeric confusion matrix without division warnings."""
    if normalize is None:
        return values
    if normalize not in _VALID_CM_NORMALIZE:
        raise ValueError(
            f"normalize must be one of None, 'true', 'pred', or 'all', got {normalize!r}"
        )
    arr = np.asarray(values, dtype=float)
    if np.any(arr < 0):
        raise ValueError("Cannot normalize a confusion matrix with negative values")
    if normalize == "true":
        denom = arr.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        denom = arr.sum(axis=0, keepdims=True)
    else:
        denom = arr.sum()
    return np.divide(arr, denom, out=np.zeros_like(arr, dtype=float), where=denom != 0)


def _coerce_confusion_matrix(
    cm: pd.DataFrame | np.ndarray,
    *,
    labels: Sequence[Any] | None = None,
    normalize: Literal["true", "pred", "all"] | None = None,
) -> pd.DataFrame:
    """Convert a predictions DataFrame or precomputed matrix into a validated DataFrame."""
    if normalize not in _VALID_CM_NORMALIZE:
        raise ValueError(
            f"normalize must be one of None, 'true', 'pred', or 'all', got {normalize!r}"
        )

    if isinstance(cm, pd.DataFrame):
        if _is_predictions_dataframe(cm):
            return compute_confusion_matrix(cm, labels=labels, normalize=normalize)

        if cm.empty:
            raise ValueError("Confusion matrix must not be empty")
        if cm.shape[0] != cm.shape[1]:
            raise ValueError(f"Confusion matrix must be square, got shape {cm.shape}")

        existing_norm = cm.attrs.get("normalize")
        if existing_norm is not None and normalize is not None:
            raise ValueError(
                f"Confusion matrix is already normalized ({existing_norm!r}); "
                f"cannot normalize again with {normalize!r}"
            )

        if not all(_is_real_numeric_dtype(dt) for dt in cm.dtypes):
            raise ValueError("Confusion matrix must contain numeric values")
        if cm.isna().any().any():
            raise ValueError("Confusion matrix must contain only finite values")

        all_int = all(pd.api.types.is_integer_dtype(dt) for dt in cm.dtypes)
        arr = cm.to_numpy(dtype=np.int64 if all_int else np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Confusion matrix must contain only finite values")

        cm_df = pd.DataFrame(arr, index=cm.index, columns=cm.columns)
        if labels is not None:
            label_list = _validate_cm_labels(labels)
            if len(label_list) != cm_df.shape[0]:
                raise ValueError(
                    f"labels length ({len(label_list)}) must match confusion matrix "
                    f"size ({cm_df.shape[0]})"
                )
            can_reindex = (
                cm_df.index.is_unique
                and cm_df.columns.is_unique
                and (cm_df.index.get_indexer(label_list) >= 0).all()
                and (cm_df.columns.get_indexer(label_list) >= 0).all()
            )
            if can_reindex:
                cm_df = cm_df.reindex(index=label_list, columns=label_list)
            else:
                cm_df = pd.DataFrame(
                    cm_df.to_numpy(),
                    index=pd.Index(label_list, name=cm.index.name or "True label"),
                    columns=pd.Index(
                        label_list, name=cm.columns.name or "Predicted label"
                    ),
                )

        if normalize is not None:
            normed = _normalize_confusion_matrix(cm_df.to_numpy(), normalize)
            cm_df = pd.DataFrame(normed, index=cm_df.index, columns=cm_df.columns)
            cm_df.attrs["normalize"] = normalize
        elif existing_norm is not None:
            cm_df.attrs["normalize"] = existing_norm
        return cm_df

    arr = np.asarray(cm)
    if arr.ndim != 2:
        raise ValueError(f"Confusion matrix must be 2D, got {arr.ndim}D array")
    if arr.size == 0:
        raise ValueError("Confusion matrix must not be empty")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape {arr.shape}")
    if not _is_real_numeric_dtype(arr.dtype):
        raise ValueError("Confusion matrix must contain numeric values")
    if not np.isfinite(arr).all():
        raise ValueError("Confusion matrix must contain only finite values")

    if labels is not None:
        label_list = _validate_cm_labels(labels)
        if len(label_list) != arr.shape[0]:
            raise ValueError(
                f"labels length ({len(label_list)}) must match confusion matrix "
                f"size ({arr.shape[0]})"
            )
    else:
        label_list = [str(i) for i in range(arr.shape[0])]

    if normalize is not None:
        arr = _normalize_confusion_matrix(arr, normalize)

    cm_df = pd.DataFrame(
        arr,
        index=pd.Index(label_list, name="True label"),
        columns=pd.Index(label_list, name="Predicted label"),
    )
    if normalize is not None:
        cm_df.attrs["normalize"] = normalize
    return cm_df


@moabb_style
def confusion_matrix_plot(
    cm: pd.DataFrame | np.ndarray,
    *,
    ax=None,
    normalize: Literal["true", "pred", "all"] | None = None,
    cmap: str = "Blues",
    annot: bool = True,
    fmt: str | None = None,
    title: str | None = None,
    labels: Sequence[Any] | None = None,
    colorbar: bool = True,
):
    """Plot a confusion matrix heatmap.

    Accepts either a precomputed confusion matrix (:class:`pandas.DataFrame`
    or 2D :class:`numpy.ndarray`) or a trial-level predictions DataFrame
    returned by :func:`moabb.evaluations.trial_predictions`.

    Parameters
    ----------
    cm : pandas.DataFrame or numpy.ndarray
        Precomputed square confusion matrix or a DataFrame containing
        ``"truth"`` and ``"prediction"`` columns.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on. When ``None``, a new figure and axes are created.
    normalize : {'true', 'pred', 'all'} or None, default=None
        Optional normalization applied to counts (rows, columns, or all
        entries).
    cmap : str or matplotlib.colors.Colormap, default="Blues"
        Colormap passed to :func:`seaborn.heatmap`.
    annot : bool, default=True
        Whether to annotate each cell with its numeric value.
    fmt : str or None, default=None
        String formatting code for cell annotations. Defaults to ``".2f"``
        when values are floating-point (including normalized matrices) and
        ``"d"`` for integer counts.
    title : str or None, default=None
        Title for the axes. When ``None``, defaults to ``"Confusion matrix"``.
    labels : sequence or None, default=None
        Class labels to order or label the rows and columns.
    colorbar : bool, default=True
        Whether to draw a colorbar alongside the heatmap.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the heatmap.
    ax : matplotlib.axes.Axes
        Axes containing the heatmap.
    """
    cm_df = _coerce_confusion_matrix(cm, labels=labels, normalize=normalize)
    values = cm_df.to_numpy()
    is_normalized = normalize is not None or cm_df.attrs.get("normalize") is not None
    is_float = is_normalized or np.issubdtype(values.dtype, np.floating)
    resolved_fmt = fmt if fmt is not None else (".2f" if is_float else "d")

    created_fig = ax is None
    if created_fig:
        n_classes = cm_df.shape[0]
        side = max(4.5, 0.9 * n_classes + 2.5)
        fig, ax = plt.subplots(figsize=(side, side * 0.88))
    else:
        fig = ax.get_figure()

    heatmap_kw: dict[str, Any] = {
        "ax": ax,
        "annot": annot,
        "fmt": resolved_fmt,
        "cmap": cmap,
        "cbar": colorbar,
        "square": True,
        "linewidths": 0.5,
        "linecolor": "0.85",
        "annot_kws": {"size": FONT_SIZES["annotation"]},
    }
    if is_normalized:
        heatmap_kw["vmin"] = 0.0
        heatmap_kw["vmax"] = 1.0
    elif np.all(values >= 0):
        heatmap_kw["vmin"] = 0

    sea.heatmap(cm_df, **heatmap_kw)

    ax.grid(False)
    ax.set_xlabel(
        cm_df.columns.name or "Predicted label", fontsize=FONT_SIZES["axis_label"]
    )
    ax.set_ylabel(cm_df.index.name or "True label", fontsize=FONT_SIZES["axis_label"])
    ax.set_title(
        "Confusion matrix" if title is None else title,
        fontsize=FONT_SIZES["title"] if created_fig else FONT_SIZES["subtitle"],
        fontweight="bold",
        color=MOABB_DARK_TEXT,
        pad=10,
    )
    for lb in ax.get_xticklabels():
        lb.set_rotation(45)
        lb.set_ha("right")
    ax.tick_params(axis="y", rotation=0)

    if created_fig:
        fig.tight_layout()
    return fig, ax
