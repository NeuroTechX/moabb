import os
import warnings
from itertools import product

import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats
from sklearn.dummy import DummyClassifier

import moabb.analysis.meta_analysis as ma
from moabb.analysis import Results
from moabb.datasets.fake import FakeDataset
from moabb.evaluations.base import BaseEvaluation
from moabb.paradigms.base import BaseParadigm


try:
    from codecarbon import EmissionsTracker  # noqa

    _carbonfootprint = True
except ImportError:
    _carbonfootprint = False


class DummyEvaluation(BaseEvaluation):
    def evaluate(self, dataset, pipelines):
        raise NotImplementedError("dummy")

    def is_valid(self, dataset):
        pass


class DummyParadigm(BaseParadigm):
    def __init__(self):
        pass

    @property
    def scoring(self):
        raise NotImplementedError("dummy")

    def is_valid(self, dataset):
        pass

    def process_raw(self, raw, dataset, return_epochs=False):
        raise NotImplementedError("dummy")

    @property
    def datasets(self):
        return [FakeDataset(["d1", "d2"])]


# Create dummy data for tests
d1 = {
    "time": 1,
    "dataset": FakeDataset(["d1", "d2"]),
    "subject": 1,
    "session": "0",
    "score": 0.9,
    "n_samples": 100,
    "n_channels": 10,
}

d2 = {
    "time": 2,
    "dataset": FakeDataset(["d1", "d2"]),
    "subject": 2,
    "session": "0",
    "score": 0.9,
    "n_samples": 100,
    "n_channels": 10,
}

d3 = {
    "time": 2,
    "dataset": FakeDataset(["d1", "d2"]),
    "subject": 2,
    "session": "0",
    "score": 0.9,
    "n_samples": 100,
    "n_channels": 10,
}

d4 = {
    "time": 2,
    "dataset": FakeDataset(["d1", "d2"]),
    "subject": 1,
    "session": "0",
    "score": 0.9,
    "n_samples": 100,
    "n_channels": 10,
}

if _carbonfootprint:
    d1["carbon_emission"] = 5
    d2["carbon_emission"] = 10
    d3["carbon_emission"] = 0.2
    d4["carbon_emission"] = 1


def to_pipeline_dict(pnames):
    return {n: "pipeline {}".format(n) for n in pnames}


def to_result_input(pnames, dsets):
    return dict(zip(pnames, dsets))


def test_analyze_computes_combined_statistics_only_for_plots(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from matplotlib import pyplot as plt

    from moabb.analysis import analyze

    results = pd.DataFrame(
        [
            (pipeline, "D", subject, 0.5 + (subject + 1) * offset)
            for subject in range(4)
            for pipeline, offset in (("A", 0.01), ("B", 0.02))
        ],
        columns=["pipeline", "dataset", "subject", "score"],
    )
    combine = Mock(wraps=ma.find_significant_differences)
    monkeypatch.setattr(ma, "find_significant_differences", combine)
    analyze(results, str(tmp_path), name="tables", plot=False)
    combine.assert_not_called()
    figures = set(plt.get_fignums())
    try:
        analyze(results, str(tmp_path), name="plots", plot=True)
    finally:
        for figure in set(plt.get_fignums()) - figures:
            plt.close(figure)
    combine.assert_called_once()
    for filename in ("data.csv", "stats.csv"):
        assert (tmp_path / "tables" / filename).read_bytes() == (
            tmp_path / "plots" / filename
        ).read_bytes()
    for filename in ("scores.pdf", "ordering.pdf"):
        assert (tmp_path / "plots" / filename).is_file()
        assert not (tmp_path / "tables" / filename).exists()


class TestStats:
    def return_df(self, shape):
        size = shape[0] * shape[1]
        data = np.arange(size).reshape(*shape)
        return pd.DataFrame(data=data)

    def test_wilcoxon(self):
        P = ma.compute_pvals_wilcoxon(self.return_df((60, 5)))
        assert np.allclose(np.tril(P), 0), P

    @pytest.mark.parametrize("n_subjects", [12, 24, 51])
    def test_wilcoxon_mixed_rank_patterns_match_scalar(self, n_subjects):
        rows = np.arange(n_subjects)
        scores = pd.DataFrame(
            {"untied": rows / 64, "a": rows % 3 / 4, "b": rows % 3 / 4 + 0.25}
        )
        order = ["b", "untied", "a"]
        actual = ma.compute_pvals_wilcoxon(scores, order)
        for i, left in enumerate(order):
            for j, right in enumerate(order):
                if i != j:
                    expected = stats.wilcoxon(
                        scores[left] - scores[right], alternative="greater"
                    ).pvalue
                    assert actual[i, j] == np.clip(expected, ma._P_FLOOR, ma._P_CEIL)

    def test_perm_exhaustive(self):
        n_samples = 6
        data = (
            self.return_df((n_samples, 5)) * 0
        )  # We provide the exact same data for each pipeline
        n_perms = 2**n_samples
        pvals = ma.compute_pvals_perm(data)
        assert np.all(pvals == 1 - 1 / n_perms), (
            f"P-values should be equal to 1 - 1/n_perms {pvals}"
        )

    def test_exact_permutations_with_cancelling_differences(self):
        scores = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]})
        np.testing.assert_array_equal(
            ma.compute_pvals_perm(scores), np.array([[15, 11], [11, 15]]) / 16
        )

    @pytest.mark.parametrize("n_subjects", [11, 14])
    def test_batched_permutations_match_dense_counts(self, n_subjects):
        scores = np.random.RandomState(7).randint(0, 8, size=(n_subjects, 9))
        diffs = scores[:, :, None] - scores[:, None, :]
        if n_subjects == 11:
            signs = np.array(list(product((-1, 1), repeat=n_subjects)))
            correction = 0
        else:
            signs = np.random.RandomState(42).choice([1, -1], size=(10000, n_subjects))
            correction = 1
        flat = diffs.reshape(n_subjects, -1)
        counts = correction + (signs @ flat >= flat.sum(axis=0)).sum(axis=0)
        expected = np.minimum(counts, len(signs) - 1).reshape(9, 9) / len(signs)
        result = ma.compute_pvals_perm(pd.DataFrame(scores), seed=42)
        np.testing.assert_array_equal(result, expected)

    def test_perm_exhaustive_counts_tied_permutations(self):
        # Accuracy-like scores are multiples of 1/20, so many permuted sums
        # equal the observed sum exactly and must count towards the p-value.
        a = np.array([16, 20, 17, 13, 20, 16, 17, 15]) / 20
        b = np.array([13, 19, 10, 10, 12, 14, 14, 18]) / 20
        pvals = ma.compute_pvals_perm(pd.DataFrame({"a": a, "b": b}))
        assert pvals[0, 1] == 8 / 256

    def test_perm_random(self):
        rng = np.random.RandomState(12)
        data = (
            self.return_df((18, 5)) * 0
        )  # We provide the exact same data for each pipeline
        n_perms = 10000  # hardcoded in _pairedttest_random

        pvals = ma.compute_pvals_perm(data, seed=rng)
        assert np.all(pvals == 1 - 1 / n_perms), (
            f"P-values should be equal to 1 - 1/n_perms {pvals}"
        )

    def test_edge_case_one_sample(self):
        data = self.return_df((1, 2))
        n_perms = 2
        pvals = ma.compute_pvals_perm(data)
        assert pvals.shape == (2, 2), (
            f"Incorrect dimension of p-values array {pvals.shape}"
        )
        assert np.all(pvals == 1 - 1 / n_perms), (
            f"P-values should be equal to 1 - 1/n_perms {pvals}"
        )

    def test_compute_pvals_exhaustif_cannot_be_zero(self):
        df = pd.DataFrame({"pipeline_1": [1, 1], "pipeline_2": [0, 0]})
        n_perms = 4
        pvals = ma.compute_pvals_perm(df)
        p1vsp2 = pvals[0, 1]
        assert p1vsp2 == 1 / n_perms, f"P-values cannot be zero {pvals}"

    def test_compute_pvals_random_cannot_be_zero(self):
        rng = np.random.RandomState(12)
        df = pd.DataFrame({"pipeline_1": [1] * 18, "pipeline_2": [0] * 18})
        n_perms = 10000  # hardcoded in _pairedttest_random
        pvals = ma.compute_pvals_perm(df, seed=rng)
        p1vsp2 = pvals[0, 1]
        assert p1vsp2 >= 1 / n_perms, f"P-values cannot be zero {pvals}"

    @pytest.mark.parametrize(
        "function", [ma.compute_pvals_wilcoxon, ma.compute_pvals_perm, ma.compute_effect]
    )
    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_score_statistics_reject_nonfinite_values(self, function, invalid):
        df = pd.DataFrame({"pipeline_1": [0.7, invalid], "pipeline_2": [0.6, 0.5]})
        with pytest.raises(ValueError, match="finite"):
            function(df)

    @pytest.mark.parametrize(
        "function", [ma.compute_pvals_wilcoxon, ma.compute_pvals_perm, ma.compute_effect]
    )
    def test_score_statistics_reject_empty_values(self, function):
        df = pd.DataFrame(columns=["pipeline_1", "pipeline_2"], dtype=float)
        with pytest.raises(ValueError, match="empty"):
            function(df)

    @pytest.mark.parametrize("n_subjects", [22, 25, 40])
    def test_wilcoxon_identical_pipelines(self, n_subjects):
        # Wilcoxon is undefined when every paired difference is zero. SciPy
        # returns 1.0 from its exact method but NaN from the normal
        # approximation it uses on larger samples, so the answer used to depend
        # on the number of subjects. See issue #678.
        df = pd.DataFrame(
            {"pipeline_1": [0.7] * n_subjects, "pipeline_2": [0.7] * n_subjects}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            pvals = ma.compute_pvals_wilcoxon(df)
        assert np.isfinite(pvals).all(), f"P-values must be finite {pvals}"
        assert pvals[0, 1] == 0.5, f"Indistinguishable pipelines give 0.5 {pvals}"
        assert pvals[1, 0] == 0.5, f"Indistinguishable pipelines give 0.5 {pvals}"

    def test_wilcoxon_tail_follows_rank_sums_not_mean(self):
        # pipeline_1 beats pipeline_2 on 6 of 7 subjects by a small margin and
        # loses badly on the remaining one, so the mean difference is negative
        # while the signed-rank statistic favours pipeline_1. The one-tailed
        # p-value must follow the rank sums, not the sign of the mean. See
        # issue #1176.
        diffs = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, -0.20])
        df = pd.DataFrame({"pipeline_1": 0.7 + diffs, "pipeline_2": [0.7] * 7})
        assert diffs.mean() < 0
        pvals = ma.compute_pvals_wilcoxon(df)
        expected_greater = stats.wilcoxon(
            df["pipeline_1"], df["pipeline_2"], alternative="greater"
        )[1]
        expected_less = stats.wilcoxon(
            df["pipeline_1"], df["pipeline_2"], alternative="less"
        )[1]
        assert np.isclose(pvals[0, 1], expected_greater), pvals
        assert np.isclose(pvals[1, 0], expected_less), pvals
        assert pvals[0, 1] < 0.5 < pvals[1, 0], pvals

    def test_wilcoxon_stays_inside_unit_interval(self):
        # Stouffer's method maps 0 and 1 to an infinite z-score, so the Wilcoxon
        # branch must keep p strictly inside (0, 1), as the permutation branch
        # already does.
        rng = np.random.RandomState(0)
        n = 60
        base = rng.uniform(0.4, 0.9, size=n)
        df = pd.DataFrame({"pipeline_1": base, "pipeline_2": base + 0.3})
        pvals = ma.compute_pvals_wilcoxon(df)
        offdiag = pvals[~np.eye(2, dtype=bool)]
        assert np.all(offdiag > 0), f"P-values cannot be zero {pvals}"
        assert np.all(offdiag < 1), f"P-values cannot be one {pvals}"

    def test_compute_effect_zero_spread(self):
        # Identical pipelines give 0/0 and a constant offset gives c/0. Neither
        # should come back as NaN. See issue #678.
        # 0.75 - 0.5 is exact in binary, so the paired differences really do
        # have a standard deviation of zero rather than a rounding residue.
        df = pd.DataFrame(
            {
                "pipeline_1": [0.5] * 10,
                "pipeline_2": [0.5] * 10,
                "pipeline_3": [0.75] * 10,
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            effect = ma.compute_effect(df)
        assert not np.isnan(effect).any(), f"Effect sizes must not be NaN {effect}"
        assert effect[0, 1] == 0.0, f"Identical pipelines have no effect {effect}"
        assert effect[1, 0] == 0.0, f"Identical pipelines have no effect {effect}"
        assert effect[2, 0] == np.inf, f"A constant gain is unbounded {effect}"
        assert effect[0, 2] == -np.inf, f"A constant loss is unbounded {effect}"

    def test_compute_effect_single_observation_constant_difference(self):
        df = pd.DataFrame(
            {
                "pipeline_1": [0.5],
                "pipeline_2": [0.5],
                "pipeline_3": [0.75],
                "pipeline_4": [0.25],
            }
        )
        effect = ma.compute_effect(df)
        assert effect[0, 1] == 0.0, f"Identical pipelines have no effect {effect}"
        assert effect[1, 0] == 0.0, f"Identical pipelines have no effect {effect}"
        assert effect[2, 0] == np.inf, f"A constant gain is unbounded {effect}"
        assert effect[0, 2] == -np.inf, f"A constant loss is unbounded {effect}"
        assert effect[3, 0] == -np.inf, f"A constant loss is unbounded {effect}"
        assert effect[0, 3] == np.inf, f"A constant gain is unbounded {effect}"

    def test_dataset_statistics_no_nan_for_identical_pipelines(self):
        # End-to-end check of the path reported in issue #678: two pipelines
        # that score identically used to make compute_dataset_statistics emit
        # NaN, and find_significant_differences then printed "NaN" to stdout and
        # left the NaN in place.
        n_subjects = 25  # above perm_cutoff, so the Wilcoxon branch is used
        results = pd.DataFrame(
            [
                {"pipeline": pipeline, "dataset": "D1", "subject": subject, "score": 0.7}
                for subject in range(n_subjects)
                for pipeline in ("pipeline_1", "pipeline_2")
            ]
        )

        stats_df = ma.compute_dataset_statistics(results)
        assert not stats_df["p"].isna().any(), f"NaN p-value {stats_df}"
        assert not stats_df["smd"].isna().any(), f"NaN effect size {stats_df}"

        dfP, dfT = ma.find_significant_differences(stats_df)
        offdiag = ~np.eye(len(dfP), dtype=bool)
        assert np.isfinite(dfP.to_numpy(dtype=float)[offdiag]).all(), dfP
        assert np.isfinite(dfT.to_numpy(dtype=float)[offdiag]).all(), dfT

    def test_dataset_statistics_leave_out_missing_scores(self, caplog):
        scores = pd.DataFrame({"a": [0.9, 0.5, 0.7], "b": [0.6, 0.4, 0.8]})

        def statistics(table):
            frames = [_results_df(table[name], pipeline=name) for name in table]
            return ma.compute_dataset_statistics(pd.concat(frames))

        # A pipeline that always failed does not change the others.
        pd.testing.assert_frame_equal(
            statistics(scores.assign(failed=np.nan)), statistics(scores)
        )
        assert "3 of 3 subjects for ['a', 'b']" in caplog.text
        # The pipelines are compared on the subjects that all of them scored.
        pd.testing.assert_frame_equal(
            statistics(scores.assign(c=[np.nan, 0.8, 0.9])),
            statistics(scores.assign(c=[np.nan, 0.8, 0.9])[1:]),
        )
        assert "2 of 3 subjects for ['a', 'b', 'c']" in caplog.text
        assert statistics(scores[["a"]] * np.nan).empty


class TestCorrectedTtest:
    """Tests for the Nadeau & Bengio corrected resampled t-test."""

    n_train, n_test = 80, 20  # a 5-fold split of 100 examples

    def toy_scores(self, seed=42, n_resamples=10, delta=0.05):
        rng = np.random.RandomState(seed)
        base = 0.7 + 0.02 * rng.randn(n_resamples)
        return pd.DataFrame(
            {
                "pipeline_1": base + delta,
                "pipeline_2": base - 0.01 * rng.randn(n_resamples),
            }
        )

    def test_matches_manual_formula_and_scales_ttest_rel(self):
        from scipy import stats

        df = self.toy_scores()
        n = df.shape[0]
        x = (df["pipeline_1"] - df["pipeline_2"]).to_numpy()

        # manual Nadeau & Bengio statistic
        t_corr = x.mean() / np.sqrt((1 / n + self.n_test / self.n_train) * x.var(ddof=1))
        expected = stats.t.sf(t_corr, df=n - 1)

        pvals = ma.compute_pvals_corrected_ttest(df, self.n_train, self.n_test)
        assert pvals.shape == (2, 2)
        assert np.isclose(pvals[0, 1], expected), pvals

        # the corrected statistic is the standard paired t statistic
        # shrunk by sqrt((1/n) / (1/n + n2/n1))
        t_rel = stats.ttest_rel(df["pipeline_1"], df["pipeline_2"]).statistic
        shrink = np.sqrt((1 / n) / (1 / n + self.n_test / self.n_train))
        assert np.isclose(t_corr, t_rel * shrink)

    def test_more_conservative_than_uncorrected(self):
        from scipy import stats

        df = self.toy_scores()
        pvals = ma.compute_pvals_corrected_ttest(df, self.n_train, self.n_test)
        # one-sided p-value of the naive resampled (paired) t-test
        p_naive = stats.ttest_rel(
            df["pipeline_1"], df["pipeline_2"], alternative="greater"
        ).pvalue
        assert pvals[0, 1] > p_naive, (pvals[0, 1], p_naive)

        # the correction grows with the test/train ratio
        p_10fold = ma.compute_pvals_corrected_ttest(df, 90, 10)[0, 1]
        p_2fold = ma.compute_pvals_corrected_ttest(df, 50, 50)[0, 1]
        assert p_naive < p_10fold < pvals[0, 1] < p_2fold

    def test_matrix_properties_and_input_validation(self):
        import pytest

        rng = np.random.RandomState(7)
        df = pd.DataFrame(
            {
                "pipeline_1": 0.8 + 0.02 * rng.randn(10),
                "pipeline_2": 0.7 + 0.02 * rng.randn(10),
                "pipeline_3": 0.7 + 0.02 * rng.randn(10),
            }
        )
        pvals = ma.compute_pvals_corrected_ttest(df, self.n_train, self.n_test)
        assert pvals.shape == (3, 3)
        assert np.allclose(np.diag(pvals), 0)
        # one-tailed complementarity: p[i, j] + p[j, i] == 1
        off = ~np.eye(3, dtype=bool)
        assert np.allclose((pvals + pvals.T)[off], 1)
        # p-values stay strictly inside (0, 1) for Stouffer's method,
        # even for a deterministic (zero-variance) difference
        det = pd.DataFrame({"pipeline_1": [1.0] * 10, "pipeline_2": [0.0] * 10})
        p_det = ma.compute_pvals_corrected_ttest(det, self.n_train, self.n_test)
        assert 0 < p_det[0, 1] < p_det[1, 0] < 1
        # identical pipelines -> t = 0 -> p = 0.5
        same = pd.DataFrame({"pipeline_1": [0.7] * 10, "pipeline_2": [0.7] * 10})
        p_same = ma.compute_pvals_corrected_ttest(same, self.n_train, self.n_test)
        assert np.allclose(p_same[0, 1], 0.5)

        with pytest.raises(ValueError, match="order"):
            ma.compute_pvals_corrected_ttest(
                df, self.n_train, self.n_test, order=["pipeline_1", "wrong"]
            )
        with pytest.raises(ValueError, match="resamples"):
            ma.compute_pvals_corrected_ttest(df.iloc[:1], self.n_train, self.n_test)
        with pytest.raises(ValueError, match="positive"):
            ma.compute_pvals_corrected_ttest(df, 0, self.n_test)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_scores(self, invalid):
        df = pd.DataFrame(
            {"pipeline_1": [0.72, 0.74, 0.76], "pipeline_2": [0.68, 0.69, 0.70]}
        )
        df.iloc[0, 0] = invalid
        with pytest.raises(ValueError, match="finite"):
            ma.compute_pvals_corrected_ttest(df, n_train=80, n_test=20)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_train_test_sizes(self, invalid):
        df = self.toy_scores()
        with pytest.raises(ValueError, match="finite"):
            ma.compute_pvals_corrected_ttest(df, n_train=invalid, n_test=20)
        with pytest.raises(ValueError, match="finite"):
            ma.compute_pvals_corrected_ttest(df, n_train=80, n_test=invalid)

    def test_rejects_empty_scores(self):
        df = pd.DataFrame(columns=["pipeline_1", "pipeline_2"], dtype=float)
        with pytest.raises(ValueError, match="empty"):
            ma.compute_pvals_corrected_ttest(df, n_train=80, n_test=20)


def _results_df(scores, dataset="d1", pipeline="p1", sessions=("0",)):
    """Build an evaluation-like dataframe from per-subject scores."""
    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "pipeline": pipeline,
                "subject": subject,
                "session": session,
                "score": score,
            }
            for subject, score in enumerate(scores, start=1)
            for session in sessions
        ]
    )


class TestLowestSubjectScores:
    def test_keeps_the_worst_subjects(self):
        df = _results_df([0.9, 0.5, 1.0, 0.6, 0.95, 0.99, 0.98, 0.97, 0.96, 0.94])
        out = ma.compute_lowest_subject_scores(df, "p1", percentile=20)
        assert len(out) == 1
        # 20% of 10 subjects, so the two worst: 0.5 and 0.6.
        assert out.loc[0, "n_subjects"] == 2
        assert out.loc[0, "score"] == pytest.approx(0.55)

    def test_rounds_the_subject_count_up(self):
        df = _results_df([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        out = ma.compute_lowest_subject_scores(df, "p1", percentile=20)
        # 20% of 7 subjects is 1.4, rounded up to 2.
        assert out.loc[0, "n_subjects"] == 2
        assert out.loc[0, "score"] == pytest.approx(0.15)

    def test_always_keeps_at_least_one_subject(self):
        df = _results_df([0.3, 0.4, 0.5])
        out = ma.compute_lowest_subject_scores(df, "p1", percentile=1)
        assert out.loc[0, "n_subjects"] == 1
        assert out.loc[0, "score"] == pytest.approx(0.3)

    def test_full_percentile_matches_the_plain_mean(self):
        scores = [0.4, 0.6, 0.8, 1.0]
        out = ma.compute_lowest_subject_scores(_results_df(scores), "p1", percentile=100)
        assert out.loc[0, "n_subjects"] == len(scores)
        assert out.loc[0, "score"] == pytest.approx(np.mean(scores))

    def test_uses_the_reference_cohort_for_every_pipeline(self):
        df = pd.concat(
            [
                _results_df([0.1, 0.8], pipeline="reference"),
                _results_df([0.9, 0.05], pipeline="candidate"),
            ],
            ignore_index=True,
        )
        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)
        scores = out.set_index("pipeline")["score"]
        assert scores["reference"] == pytest.approx(0.1)
        assert scores["candidate"] == pytest.approx(0.9)
        assert out["n_subjects"].tolist() == [1, 1]

    def test_rejects_a_missing_reference_pipeline(self):
        df = _results_df([0.1, 0.2], pipeline="candidate")
        with pytest.raises(ValueError, match="reference pipeline"):
            ma.compute_lowest_subject_scores(df, "reference", percentile=50)

    @pytest.mark.parametrize("candidate_scores", [[0.3], [0.3, 0.4, 0.5]])
    def test_rejects_subject_coverage_different_from_reference(self, candidate_scores):
        df = pd.concat(
            [
                _results_df([0.1, 0.2], pipeline="reference"),
                _results_df(candidate_scores, pipeline="candidate"),
            ],
            ignore_index=True,
        )
        with pytest.raises(ValueError, match="same subjects"):
            ma.compute_lowest_subject_scores(df, "reference", percentile=50)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_raw_session_scores(self, invalid):
        df = pd.concat(
            [
                _results_df([0.5], pipeline="reference", sessions=("0",)),
                _results_df([invalid], pipeline="reference", sessions=("1",)),
            ],
            ignore_index=True,
        )
        with pytest.raises(ValueError, match="raw scores.*finite"):
            ma.compute_lowest_subject_scores(df, "reference", percentile=50)

    def test_rejects_empty_results(self):
        df = pd.DataFrame(columns=["dataset", "pipeline", "subject", "score"])
        with pytest.raises(ValueError, match="raw scores.*empty"):
            ma.compute_lowest_subject_scores(df, "reference", percentile=50)

    def test_ignores_unused_categorical_group_levels(self):
        df = pd.concat(
            [
                _results_df([0.1, 0.8], pipeline="reference"),
                _results_df([0.9, 0.2], pipeline="candidate"),
            ],
            ignore_index=True,
        )
        df["dataset"] = pd.Categorical(df["dataset"], categories=["d1", "unused_dataset"])
        df["pipeline"] = pd.Categorical(
            df["pipeline"], categories=["reference", "candidate", "unused_pipeline"]
        )

        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)

        assert list(out[["dataset", "pipeline"]].itertuples(index=False, name=None)) == [
            ("d1", "reference"),
            ("d1", "candidate"),
        ]
        assert np.isfinite(out["score"]).all()

    @pytest.mark.parametrize("column", ["dataset", "pipeline", "subject"])
    def test_rejects_missing_cohort_identities(self, column):
        df = _results_df([0.1, 0.8], pipeline="reference")
        df.loc[1, column] = None

        with pytest.raises(ValueError, match=column):
            ma.compute_lowest_subject_scores(df, "reference", percentile=50)

    def test_coerces_numeric_object_scores_without_mutating_input(self):
        df = pd.concat(
            [
                _results_df(["0.1", "0.8"], pipeline="reference"),
                _results_df(["0.9", "0.05"], pipeline="candidate"),
            ],
            ignore_index=True,
        )
        original = df.copy(deep=True)

        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)

        scores = out.set_index("pipeline")["score"]
        assert scores["reference"] == pytest.approx(0.1)
        assert scores["candidate"] == pytest.approx(0.9)
        pd.testing.assert_frame_equal(df, original)

    def test_stably_ranks_mixed_subject_identifiers(self):
        df = pd.DataFrame(
            [
                ("reference", 1, 0.2),
                ("reference", "2", 0.2),
                ("reference", ("subject", 3), 0.2),
                ("candidate", 1, 0.9),
                ("candidate", "2", 0.8),
                ("candidate", ("subject", 3), 0.7),
            ],
            columns=["pipeline", "subject", "score"],
        )
        df["dataset"] = "d1"
        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)
        scores = out.set_index("pipeline")["score"]
        assert scores["reference"] == pytest.approx(0.2)
        assert scores["candidate"] == pytest.approx(0.85)
        assert out["n_subjects"].tolist() == [2, 2]

    def test_sessions_are_averaged_before_ranking(self):
        # Subject 1 holds the single worst session (0.1) but averages 0.5,
        # above subject 2. Ranking the raw rows would pick subject 1.
        df = pd.concat(
            [
                _results_df([0.1, 0.35], pipeline="reference", sessions=("0",)),
                _results_df([0.9, 0.35], pipeline="reference", sessions=("1",)),
                _results_df([0.9, 0.6], pipeline="candidate", sessions=("0",)),
                _results_df([0.9, 0.6], pipeline="candidate", sessions=("1",)),
            ],
            ignore_index=True,
        )
        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)
        scores = out.set_index("pipeline")["score"]
        assert scores["reference"] == pytest.approx(0.35)
        assert scores["candidate"] == pytest.approx(0.6)
        assert out["n_subjects"].tolist() == [1, 1]

    def test_uses_a_separate_reference_cohort_for_each_dataset(self):
        df = pd.concat(
            [
                _results_df([0.1, 0.8], dataset="d1", pipeline="reference"),
                _results_df([0.9, 0.2], dataset="d1", pipeline="candidate"),
                _results_df([0.8, 0.1], dataset="d2", pipeline="reference"),
                _results_df([0.9, 0.2], dataset="d2", pipeline="candidate"),
            ],
            ignore_index=True,
        )
        out = ma.compute_lowest_subject_scores(df, "reference", percentile=50)
        assert len(out) == 4
        scores = out.set_index(["dataset", "pipeline"])["score"]
        assert scores[("d1", "reference")] == pytest.approx(0.1)
        assert scores[("d1", "candidate")] == pytest.approx(0.9)
        assert scores[("d2", "reference")] == pytest.approx(0.1)
        assert scores[("d2", "candidate")] == pytest.approx(0.2)

    @pytest.mark.parametrize("percentile", [0, -5, 101])
    def test_rejects_an_invalid_percentile(self, percentile):
        with pytest.raises(ValueError, match="percentile"):
            ma.compute_lowest_subject_scores(
                _results_df([0.5]), "p1", percentile=percentile
            )


def test_concurrent_cache_initialization_preserves_scores(tmp_path, monkeypatch):
    from moabb.analysis import results

    open_file = results._open_lock_hdf5

    def open_after_first_writer(path, mode):
        # Another evaluation wins the lock after both saw a missing file.
        monkeypatch.setattr(results, "_open_lock_hdf5", open_file)
        first = Results(DummyEvaluation, DummyParadigm, hdf5_path=tmp_path)
        first.add({"a": d1}, to_pipeline_dict(["a"]), "process_pipeline")
        with open_file(path, "r+") as f:
            f.attrs["create_time"] = "original creation time"
        return open_file(path, mode)

    monkeypatch.setattr(results, "_open_lock_hdf5", open_after_first_writer)
    second = Results(DummyEvaluation, DummyParadigm, hdf5_path=tmp_path)
    np.testing.assert_allclose(second.to_dataframe()["score"], [d1["score"]])
    with open_file(second.filepath, "r") as f:
        assert f.attrs["create_time"] == "original creation time"

    reset = Results(DummyEvaluation, DummyParadigm, hdf5_path=tmp_path, overwrite=True)
    with open_file(reset.filepath, "r") as f:
        assert len(f) == 0


class TestResults:
    def setup_method(self, method):
        self.obj = Results(
            evaluation_class=DummyEvaluation, paradigm_class=DummyParadigm, suffix="test"
        )

    def teardown_method(self, method):
        path = self.obj.filepath
        if os.path.isfile(path):
            os.remove(path)

    def test_add_sample(self):
        self.obj.add(
            to_result_input(["a"], [d1]), to_pipeline_dict(["a"]), "process_pipeline"
        )

    def test_recognizes_already_computed(self):
        _in = to_result_input(["a"], [d1])
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")
        not_yet_computed = self.obj.not_yet_computed(
            to_pipeline_dict(["a"]), d1["dataset"], d1["subject"], "process_pipeline"
        )
        assert len(not_yet_computed) == 0

    def test_work_plan_reads_subjects_only(self, monkeypatch):
        import h5py

        from moabb.analysis import results

        cached = DummyClassifier(strategy="prior")
        other = DummyClassifier(strategy="most_frequent")
        pipes = {"cached": cached, "alias": cached, "other": other}
        dataset, process = d1["dataset"], "process_pipeline"
        self.obj.add({"cached": [d1, d2], "other": d1}, pipes, process)
        subjects = [1, 2, "missing"]
        expected, frame = self.obj.batch_not_yet_computed_or_cached_df(
            pipes, dataset, subjects, process
        )
        assert frame is None

        reads, opens = [], []
        getitem, open_file = h5py.Dataset.__getitem__, results._open_lock_hdf5

        def read(ds, selection):
            reads.append((ds.name.rsplit("/", 1)[-1], selection))
            return getitem(ds, selection)

        def open_result(path, mode):
            opens.append(mode)
            return open_file(path, mode)

        def no_frame(*args, **kwargs):
            pytest.fail("constructed a DataFrame to plan work")

        monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
        monkeypatch.setattr(results, "_open_lock_hdf5", open_result)
        monkeypatch.setattr(pd.DataFrame, "__init__", no_frame)
        assert self.obj.batch_not_yet_computed(pipes, dataset, [1], process) == {}
        actual = self.obj.batch_not_yet_computed(pipes, dataset, subjects, process)
        assert list(actual) == list(expected) == [2, "missing"]
        for subject in expected:
            assert list(actual[subject]) == list(expected[subject])
            assert all(actual[subject][name] is pipes[name] for name in expected[subject])
        assert reads == [("id", (slice(None), 0))] * 4
        assert opens == ["r", "r"]

    @pytest.mark.parametrize(
        "damage, error", [("missing", KeyError), ("short", ValueError)]
    )
    def test_complete_plan_rejects_missing_score_rows(self, damage, error):
        import h5py

        pipes, dataset, process = (
            to_pipeline_dict(["a"]),
            d1["dataset"],
            "process_pipeline",
        )
        self.obj.add({"a": [d1, d2]}, pipes, process)
        with h5py.File(self.obj.filepath, "r+") as f:
            group = next(iter(f.values()))[dataset.code]
            if damage == "missing":
                del group["data"]
            else:
                group["data"].resize(1, axis=0)
        with pytest.raises(error) as expected:
            self.obj.batch_not_yet_computed_or_cached_df(pipes, dataset, [1, 2], process)
        with pytest.raises(error) as actual:
            self.obj.batch_not_yet_computed(pipes, dataset, [1, 2], process)
        assert str(actual.value) == str(expected.value)
        assert self.obj.batch_not_yet_computed(pipes, dataset, [1, 3], process) == {
            3: pipes
        }

    @pytest.mark.parametrize("target", ["subclass", "instance", "class"])
    def test_plan_delegates_to_custom_frame_reader(self, monkeypatch, target):
        calls = []

        def read(*args, **kwargs):
            calls.append(kwargs["dataset_code"])
            return pd.DataFrame()

        store = self.obj
        if target == "subclass":

            class CustomResults(Results):
                _to_dataframe_from_file = staticmethod(read)

            store = CustomResults(DummyEvaluation, DummyParadigm, suffix="test")
        elif target == "instance":
            monkeypatch.setattr(store, "_to_dataframe_from_file", read)
        else:
            monkeypatch.setattr(Results, "_to_dataframe_from_file", staticmethod(read))
        pipes, dataset, process = (
            to_pipeline_dict(["a"]),
            d1["dataset"],
            "process_pipeline",
        )
        store.add({"a": d1}, pipes, process)
        assert store.batch_not_yet_computed(pipes, dataset, [1], process) == {}
        assert calls == [dataset.code]

    @pytest.mark.parametrize("target", ["subclass", "instance", "class"])
    def test_plan_delegates_to_combined_hook(self, monkeypatch, target):
        store = self.obj
        pipes, subjects, dataset, process = {}, [1], d1["dataset"], "process_pipeline"
        plan = {1: {"custom": object()}}

        def lookup(self, pipelines, ds, selected, process_pipeline):
            assert self is store and pipelines is pipes and ds is dataset
            assert selected is subjects and process_pipeline is process
            return plan, None

        if target == "subclass":

            class CustomResults(Results):
                batch_not_yet_computed_or_cached_df = lookup

            store = CustomResults(DummyEvaluation, DummyParadigm, suffix="test")
        elif target == "instance":

            def instance_lookup(pipelines, ds, selected, process_pipeline):
                return lookup(store, pipelines, ds, selected, process_pipeline)

            monkeypatch.setattr(
                store, "batch_not_yet_computed_or_cached_df", instance_lookup
            )
        else:
            monkeypatch.setattr(Results, "batch_not_yet_computed_or_cached_df", lookup)
        assert store.batch_not_yet_computed(pipes, dataset, subjects, process) is plan

    def test_work_plan_uses_rebound_store(self, tmp_path, monkeypatch):
        other = Results(DummyEvaluation, DummyParadigm, hdf5_path=tmp_path)
        pipes = to_pipeline_dict(["cached"])
        other.add({"cached": d1}, pipes, "process_pipeline")
        monkeypatch.setattr(
            self.obj,
            "batch_not_yet_computed_or_cached_df",
            other.batch_not_yet_computed_or_cached_df,
        )
        assert (
            self.obj.batch_not_yet_computed(pipes, d1["dataset"], [1], "process_pipeline")
            == {}
        )

    def test_can_add_multiple_pipelines(self):
        _in = to_result_input(["a", "b", "c"], [d1, d1, d2])
        self.obj.add(_in, to_pipeline_dict(["a", "b", "c"]), "process_pipeline")

    def test_can_add_multiple_values_per_pipeline(self):
        _in = to_result_input(["a", "b"], [[d1, d2], [d2, d1]])
        self.obj.add(_in, to_pipeline_dict(["a", "b"]), "process_pipeline")
        not_yet_computed = self.obj.not_yet_computed(
            to_pipeline_dict(["a"]), d1["dataset"], d1["subject"], "process_pipeline"
        )
        assert len(not_yet_computed) == 0, not_yet_computed
        not_yet_computed = self.obj.not_yet_computed(
            to_pipeline_dict(["b"]), d2["dataset"], d2["subject"], "process_pipeline"
        )
        assert len(not_yet_computed) == 0, not_yet_computed
        not_yet_computed = self.obj.not_yet_computed(
            to_pipeline_dict(["b"]), d1["dataset"], d1["subject"], "process_pipeline"
        )
        assert len(not_yet_computed) == 0, not_yet_computed

    def test_can_export_to_dataframe(self):
        _in = to_result_input(["a", "b", "c"], [d1, d1, d2])
        self.obj.add(_in, to_pipeline_dict(["a", "b", "c"]), "process_pipeline")
        _in = to_result_input(["a", "b", "c"], [d2, d2, d3])
        self.obj.add(_in, to_pipeline_dict(["a", "b", "c"]), "process_pipeline")
        df = self.obj.to_dataframe()
        assert set(np.unique(df["pipeline"])) == {"a", "b", "c"}, (
            np.unique(df["pipeline"]),
        )
        assert df.shape[0] == 6, df.shape[0]

    @pytest.mark.parametrize(
        "layout",
        [
            "matching",
            "no_carbon",
            "legacy",
            "reordered",
            "empty",
            "int_dtype",
            "late_legacy",
        ],
    )
    def test_export_score_groups_in_pipeline_order(self, layout, monkeypatch):
        import h5py

        from moabb.analysis import results

        monkeypatch.setattr(results, "_carbonfootprint", layout != "no_carbon")
        process = "process_pipeline"
        names = ["b", "a", "c"] if layout == "late_legacy" else ["b", "a"]
        pipelines = to_pipeline_dict(names)
        if layout == "late_legacy":
            monkeypatch.setattr(results, "_MAX_BUFFERED_SCORE_ROWS", 2)
        self.obj.additional_columns = ["extra", "channels"]
        for i, name in enumerate(pipelines):
            row = dict(
                d1,
                subject="α",
                session="夜",
                extra=i + 0.5,
                channels=-1,
                n_channels=i + 8,
                codecarbon_task_name="tâche " + name,
            )
            self.obj.add({name: [row] * (i + 1)}, pipelines, process)

        with h5py.File(self.obj.filepath, "r+") as f:
            group = f[results.get_pipeline_digest(process, pipelines[names[-1]])][
                d1["dataset"].code
            ]
            if layout in ("legacy", "late_legacy"):
                group.attrs["columns"] = np.asarray([b"score", b"time", b"samples"])
                del group["codecarbon_task_name"]
            elif layout == "reordered":
                group.attrs["columns"] = group.attrs["columns"][::-1]
            elif layout == "empty":
                for data in group.values():
                    data.resize(0, axis=0)
            elif layout == "int_dtype":
                group.attrs["channels"] = np.uint16(9)

        single = [
            self.obj.to_dataframe({name: pipe}, process)
            for name, pipe in pipelines.items()
        ]
        if layout in ("legacy", "late_legacy"):
            # A single-group export adds these after reading; the file stores neither.
            single[-1] = single[-1].drop(columns=["samples_test", "n_classes"])
        expected = pd.concat(single, ignore_index=True)
        if layout in ("matching", "no_carbon"):
            # Matching groups should reach pandas together.
            def no_concat(*args, **kwargs):
                pytest.fail("constructed a separate frame per score group")

            monkeypatch.setattr(pd, "concat", no_concat)
        elif layout == "late_legacy":
            concat = pd.concat

            def groupwise_concat(groups, **kwargs):
                assert [len(group) for group in groups] == [1, 2, 3]
                return concat(groups, **kwargs)

            monkeypatch.setattr(pd, "concat", groupwise_concat)
        actual = self.obj.to_dataframe(pipelines, process)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert actual["subject"].eq("α").all() and actual["session"].eq("夜").all()
        assert actual["channels"].ge(8).all()
        if layout == "matching":
            assert actual["codecarbon_task_name"].tolist() == [
                "tâche b",
                "tâche a",
                "tâche a",
            ]

    def test_export_rejects_misaligned_score_groups(self):
        import h5py

        pipes = to_pipeline_dict(["a", "b"])
        self.obj.add(dict.fromkeys(pipes, d1), pipes, "process_pipeline")
        with h5py.File(self.obj.filepath, "r+") as f:
            # The total row count matches across groups, but neither group is valid.
            for group, size in zip(f.values(), [2, 0]):
                group[d1["dataset"].code]["data"].resize(size, axis=0)
        with pytest.raises(ValueError, match="same length"):
            self.obj.to_dataframe()

    def test_dataset_export_and_mutable_pipeline(self):
        process = "process_pipeline"
        pipeline = DummyClassifier(strategy="prior")
        pipes = {"clf": pipeline}
        dataset = d1["dataset"]
        other = FakeDataset(["d3", "d4"])
        self.obj.add({"clf": d1}, pipes, process)
        self.obj.add({"clf": dict(d1, dataset=other)}, pipes, process)
        all_rows = self.obj.to_dataframe(pipes, process)
        _, selected = self.obj.batch_not_yet_computed_or_cached_df(
            pipes, dataset, [d1["subject"]], process
        )
        pd.testing.assert_frame_equal(
            selected, all_rows[all_rows.dataset == dataset.code].reset_index(drop=True)
        )
        assert len(selected) == 1 and len(all_rows) == 2

        pipeline.set_params(strategy="most_frequent")
        plan, cached = self.obj.batch_not_yet_computed_or_cached_df(
            pipes, dataset, [d1["subject"]], process
        )
        assert cached is None
        assert plan == {d1["subject"]: pipes}

    def test_add_matches_existing_columns_by_name(self):
        """A new column must not shift the ones after it in an existing file."""
        pipes = to_pipeline_dict(["a"])
        row = dict(d1, data_size=8, data_size_value=0.1, score_accuracy=0.7)
        self.obj.additional_columns = ["data_size", "score_accuracy"]
        self.obj.add({"a": row}, pipes, "process_pipeline")
        self.obj.additional_columns = ["data_size", "data_size_value", "score_accuracy"]
        self.obj.add({"a": dict(row, subject=2)}, pipes, "process_pipeline")

        df = self.obj.to_dataframe()
        assert df["data_size"].tolist() == [8, 8]
        np.testing.assert_allclose(df["score_accuracy"], [0.7, 0.7], rtol=1e-6)

    def test_add_results_without_carbon_emission(self):
        """Test adding results that don't have carbon_emission key."""
        # Create result dict without carbon_emission
        d_no_carbon = {
            "time": 1,
            "dataset": FakeDataset(["d1", "d2"]),
            "subject": 1,
            "session": "0",
            "score": 0.9,
            "n_samples": 100,
            "n_channels": 10,
        }
        _in = to_result_input(["a"], [d_no_carbon])
        # Should not raise KeyError
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")
        df = self.obj.to_dataframe()
        assert df.shape[0] == 1

    def test_mixed_carbon_emission_results(self):
        """Test adding results where some have carbon_emission and some don't."""
        d_with_carbon = {
            "time": 1,
            "dataset": FakeDataset(["d1", "d2"]),
            "subject": 1,
            "session": "0",
            "score": 0.9,
            "n_samples": 100,
            "n_channels": 10,
        }
        d_without_carbon = {
            "time": 2,
            "dataset": FakeDataset(["d1", "d2"]),
            "subject": 2,
            "session": "0",
            "score": 0.85,
            "n_samples": 100,
            "n_channels": 10,
        }

        if _carbonfootprint:
            d_with_carbon["carbon_emission"] = 5
            d_with_carbon["codecarbon_task_name"] = "task1"

        # Add results with carbon_emission
        _in = to_result_input(["a"], [d_with_carbon])
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")

        # Add results without carbon_emission
        _in = to_result_input(["a"], [d_without_carbon])
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")

        # Should be able to export to dataframe without errors
        df = self.obj.to_dataframe()
        assert df.shape[0] == 2

    def test_add_batch_list_values(self):
        """Test adding a batch of results as a list for a single pipeline."""
        _in = {"a": [d1, d2, d4]}
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")
        df = self.obj.to_dataframe()
        assert df.shape[0] == 3, f"Expected 3 rows, got {df.shape[0]}"
        assert set(df["pipeline"]) == {"a"}

    def test_dataframe_with_missing_codecarbon_dataset(self):
        """Test that to_dataframe works even if codecarbon_task_name dataset doesn't exist."""
        # Add a result without carbon_emission
        d_no_carbon = {
            "time": 1,
            "dataset": FakeDataset(["d1", "d2"]),
            "subject": 1,
            "session": "0",
            "score": 0.9,
            "n_samples": 100,
            "n_channels": 10,
        }
        _in = to_result_input(["a"], [d_no_carbon])
        self.obj.add(_in, to_pipeline_dict(["a"]), "process_pipeline")

        # Should be able to call to_dataframe without KeyError
        df = self.obj.to_dataframe()
        assert df.shape[0] == 1
        # codecarbon_task_name should not be in columns if not present in HDF5
        if _carbonfootprint and "codecarbon_task_name" not in str(df.columns):
            pass  # Expected for old files


def test_perm_distinguishes_near_ties():
    data = np.array([1.0, -1.0 + 1e-10])[:, None]
    assert ma._pairedttest_exact(data)[0] == 0.5
    signs = np.random.RandomState(42).choice(np.array([1.0, -1.0]), size=(10000, 2))
    expected = (1 + (signs @ data >= data.sum(axis=0)).sum(axis=0)) / 10000
    np.testing.assert_array_equal(ma._pairedttest_random(data, 10000, 42), expected)


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_perm_true_ties_preserve_dtype_support(dtype):
    data = np.array([1, -1], dtype=dtype)[:, None]
    assert ma._pairedttest_exact(data)[0] == 0.75
    signs = np.random.RandomState(42).choice(
        np.array([1, -1], dtype=dtype), size=(10000, 2)
    )
    expected = (1 + (signs @ data >= 0).sum(axis=0)) / 10000
    np.testing.assert_array_equal(ma._pairedttest_random(data, 10000, 42), expected)


def test_perm_large_integers_keep_exact_comparisons():
    data = np.array([2**55, 1], dtype=np.int64)[:, None]
    assert ma._pairedttest_exact(data)[0] == 0.25
    signs = np.random.RandomState(42).choice(np.array([1, -1]), size=(10000, 2))
    expected = (1 + (signs @ data >= data.sum(axis=0)).sum(axis=0)) / 10000
    np.testing.assert_array_equal(ma._pairedttest_random(data, 10000, 42), expected)


def test_perm_float16_accumulation_is_widened():
    data = np.ones((1024, 1), dtype=np.float16)
    np.testing.assert_array_equal(
        ma._pairedttest_random(data, 10, seed=42),
        ma._pairedttest_random(data.astype(np.float64), 10, seed=42),
    )
    data = np.array([1, -1], dtype=np.float16)[:, None]
    assert ma._pairedttest_exact(data)[0] == 0.75


def test_find_significant_differences_aligns_dataset_weights_without_full_grid():
    rows = [
        {
            "dataset": "Z_big",
            "pipe1": "A",
            "pipe2": "A",
            "p": 0.0,
            "smd": 0.0,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "A",
            "pipe2": "B",
            "p": 0.001,
            "smd": 2.0,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "B",
            "pipe2": "A",
            "p": 0.999,
            "smd": -2.0,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "B",
            "pipe2": "B",
            "p": 0.0,
            "smd": 0.0,
            "nsub": 100,
        },
        {
            "dataset": "A_small",
            "pipe1": "A",
            "pipe2": "A",
            "p": 0.0,
            "smd": 0.0,
            "nsub": 4,
        },
        {
            "dataset": "A_small",
            "pipe1": "A",
            "pipe2": "B",
            "p": 0.999,
            "smd": -2.0,
            "nsub": 4,
        },
        {
            "dataset": "A_small",
            "pipe1": "B",
            "pipe2": "A",
            "p": 0.001,
            "smd": 2.0,
            "nsub": 4,
        },
        {
            "dataset": "A_small",
            "pipe1": "B",
            "pipe2": "B",
            "p": 0.0,
            "smd": 0.0,
            "nsub": 4,
        },
    ]
    df_full = pd.DataFrame(rows)
    df_offdiag = df_full[df_full["pipe1"] != df_full["pipe2"]].copy()

    P_full, T_full = ma.find_significant_differences(df_full)
    P_off, T_off = ma.find_significant_differences(df_offdiag)

    expected_t_ab = (np.sqrt(100) * 2.0 + np.sqrt(4) * (-2.0)) / (
        np.sqrt(100) + np.sqrt(4)
    )
    assert np.isclose(T_full.loc["A", "B"], expected_t_ab)
    pd.testing.assert_frame_equal(T_off, T_full)
    pd.testing.assert_frame_equal(P_off, P_full)


def test_find_significant_differences_partial_pipeline_coverage():
    rows = [
        {
            "dataset": "Z_big",
            "pipe1": "A",
            "pipe2": "B",
            "p": 0.001,
            "smd": 2.0,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "B",
            "pipe2": "A",
            "p": 0.999,
            "smd": -2.0,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "A",
            "pipe2": "C",
            "p": 0.05,
            "smd": 0.5,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "C",
            "pipe2": "A",
            "p": 0.95,
            "smd": -0.5,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "B",
            "pipe2": "C",
            "p": 0.2,
            "smd": 0.3,
            "nsub": 100,
        },
        {
            "dataset": "Z_big",
            "pipe1": "C",
            "pipe2": "B",
            "p": 0.8,
            "smd": -0.3,
            "nsub": 100,
        },
        {
            "dataset": "A_small",
            "pipe1": "A",
            "pipe2": "B",
            "p": 0.999,
            "smd": -2.0,
            "nsub": 4,
        },
        {
            "dataset": "A_small",
            "pipe1": "B",
            "pipe2": "A",
            "p": 0.001,
            "smd": 2.0,
            "nsub": 4,
        },
        {
            "dataset": "M_only",
            "pipe1": "A",
            "pipe2": "D",
            "p": 0.1,
            "smd": 0.8,
            "nsub": 9,
        },
        {
            "dataset": "M_only",
            "pipe1": "D",
            "pipe2": "A",
            "p": 0.9,
            "smd": -0.8,
            "nsub": 9,
        },
    ]
    df = pd.DataFrame(rows)

    dfP, dfT = ma.find_significant_differences(df)

    expected_p_ab = ma.combine_pvalues(pd.Series([0.001, 0.999]), [100, 4])
    expected_t_ab = ma.combine_effects([2.0, -2.0], [100, 4])
    assert np.isclose(dfP.loc["A", "B"], expected_p_ab)
    assert np.isclose(dfT.loc["A", "B"], expected_t_ab)

    # Pairs evaluated on a single shared dataset return that dataset's values symmetrically.
    assert np.isclose(dfP.loc["A", "C"], 0.05)
    assert np.isclose(dfP.loc["C", "A"], 0.95)
    assert np.isclose(dfT.loc["A", "C"], 0.5)
    assert np.isclose(dfT.loc["C", "A"], -0.5)

    # Pairs that never share a dataset remain NaN instead of raising.
    assert np.isnan(dfP.loc["B", "D"])
    assert np.isnan(dfT.loc["B", "D"])
    assert np.isnan(dfP.loc["D", "B"])
    assert np.isnan(dfT.loc["D", "B"])


def _pp_scale_two(x):
    return x * 2


def _pp_scale_three(x):
    return x * 3


def test_postprocess_pipeline_digest_compatibility_and_isolation(tmp_path):
    """Default digests match legacy hashes; custom postprocess_pipelines isolate caches."""
    import hashlib

    import h5py
    from pyriemann.estimation import Covariances
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import FunctionTransformer as FT

    from moabb.analysis.results import (
        _ADDRESS_RE,
        get_digest,
        get_pipeline_digest,
        get_string_rep,
    )
    from moabb.evaluations import WithinSessionEvaluation
    from moabb.paradigms import FakeImageryParadigm
    from moabb.pipelines import LogVariance

    def legacy_rep(obj):
        raw = repr(obj.get_params()) if hasattr(obj, "get_params") else repr(obj)
        return _ADDRESS_RE.sub("0x__", raw).replace("\n", "").encode("utf8")

    def legacy_md5(obj):
        return hashlib.md5(legacy_rep(obj)).hexdigest()

    ds = FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1, n_runs=1)
    paradigm, clf = FakeImageryParadigm(), make_pipeline(LogVariance(), LDA())

    for ret_ep in (False, True):
        proc = paradigm.make_process_pipelines(ds, return_epochs=ret_ep)[0]
        assert get_digest(proc) == legacy_md5(proc)
        assert get_string_rep(proc) == legacy_rep(proc)
        assert get_pipeline_digest(proc, clf) == legacy_md5(
            Pipeline([("process", proc), ("clf", clf)])
        )

    proc0 = paradigm.make_process_pipelines(ds, return_epochs=False)[0]
    pipes = {"LogVarLDA": clf}
    store = Results(WithinSessionEvaluation, FakeImageryParadigm, hdf5_path=str(tmp_path))
    row = {
        "time": 0.1,
        "dataset": ds,
        "subject": 1,
        "session": "0",
        "score": 0.75,
        "n_samples": 60,
        "n_channels": 3,
    }
    store.add({"LogVarLDA": row}, pipelines=pipes, process_pipeline=proc0)
    with h5py.File(store.filepath, "r") as f:
        assert legacy_md5(Pipeline([("process", proc0), ("clf", clf)])) in f
    assert store.batch_not_yet_computed(pipes, ds, [1], proc0) == {}
    loaded = store.to_dataframe(pipelines=pipes, process_pipeline=proc0)
    assert len(loaded) == 1 and np.isclose(loaded["score"].iloc[0], 0.75)

    for pp_a, pp_b in [
        (FT(_pp_scale_two), FT(_pp_scale_three)),
        (Covariances("oas"), Covariances("lwf")),
    ]:
        pa = paradigm.make_process_pipelines(ds, postprocess_pipeline=pp_a)[0]
        pb = paradigm.make_process_pipelines(ds, postprocess_pipeline=pp_b)[0]
        assert get_digest(pa) != get_digest(pb)
        assert get_pipeline_digest(pa, clf) != get_pipeline_digest(pb, clf)
        for p in (pa, pb):
            assert get_pipeline_digest(p, clf) == get_digest(
                Pipeline([("process", p), ("clf", clf)])
            )
