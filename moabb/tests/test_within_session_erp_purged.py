"""Tests for WithinSessionEvaluation with PurgedEpochKFold and ERP paradigms (#280)."""

import logging
import warnings

import mne
import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import FunctionTransformer, make_pipeline

from moabb.datasets.bids_interface import StepType
from moabb.datasets.fake import FakeDataset
from moabb.datasets.preprocessing import NamedFunctionTransformer
from moabb.evaluations import WithinSessionEvaluation
from moabb.evaluations.splitters import PurgedEpochKFold
from moabb.paradigms import FakeImageryParadigm, RestingStateToP300Adapter
from moabb.paradigms.p300 import P300


def _flatten_trials(X):
    """Flatten 3D trial arrays to 2D for LDA."""
    return X.reshape(len(X), -1)


class _EpochsToFlatArray(BaseEstimator, TransformerMixin):
    """Transform MNE Epochs into a 2D array while signaling epoch input requirement."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.get_data()
        return data.reshape(len(data), -1)


def _independent_run_intervals(dataset, subject, session, bmin, bmax):
    """Compute exact raw half-open sample intervals directly from raw recordings."""
    raws = dataset.get_data([subject])[subject][session]
    rec_ids = []
    starts = []
    stops = []
    for run, raw in raws.items():
        sfreq = float(raw.info["sfreq"])
        stim_idx = raw.ch_names.index("stim")
        stim = raw.get_data(picks=[stim_idx])[0]
        onsets = np.flatnonzero(stim > 0)
        start_off = int(round(bmin * sfreq))
        stop_off = int(round(bmax * sfreq))
        width = stop_off - start_off + 1
        # Keep only epochs that fit completely inside the raw recording, matching MNE.
        first_samp = int(raw.first_samp)
        for onset in onsets:
            s_rel = int(onset) + start_off
            e_rel = s_rel + width
            if s_rel >= 0 and e_rel <= raw.n_times:
                rec_ids.append((subject, session, run))
                starts.append(first_samp + s_rel)
                stops.append(first_samp + e_rel)
    return rec_ids, np.asarray(starts, dtype=np.int64), np.asarray(stops, dtype=np.int64)


def _count_overlapping_pairs(folds, rec_ids, starts, stops):
    """Count (train, test) epoch pairs overlapping in the same recording."""
    total = 0
    for train, test in folds:
        for i in train:
            for j in test:
                if (
                    rec_ids[i] == rec_ids[j]
                    and starts[i] < stops[j]
                    and starts[j] < stops[i]
                ):
                    total += 1
    return total


def _make_overlapping_p300_dataset(
    *, n_subjects=1, n_sessions=1, n_runs=1, duration=10, n_events=40, sfreq=128, seed=42
):
    return FakeDataset(
        event_list=["Target", "NonTarget"],
        n_subjects=n_subjects,
        n_sessions=n_sessions,
        n_runs=n_runs,
        paradigm="p300",
        duration=duration,
        n_events=n_events,
        sfreq=sfreq,
        seed=seed,
    )


class MixedSfreqP300(FakeDataset):
    """Two-run P300 dataset whose runs use different native sampling rates."""

    def __init__(self, seed=42):
        super().__init__(
            event_list=["Target", "NonTarget"],
            n_subjects=1,
            n_sessions=1,
            n_runs=2,
            code="MixedSfreqP300",
            paradigm="p300",
            duration=10,
            n_events=30,
            sfreq=128,
            seed=seed,
        )

    def _get_single_subject_data(self, subject):
        if self.seed is not None:
            np.random.seed(self.seed + subject)
        runs = {}
        for run_idx, run_sfreq in enumerate((128, 256)):
            self.sfreq = run_sfreq
            runs[str(run_idx)] = self._generate_raw(
                self.n_events[run_idx], self.duration[run_idx]
            )
        self.sfreq = 128
        return {"0": runs}


def test_default_stratified_kfold_leaks_and_purged_eliminates_all_overlaps(tmp_path):
    """PurgedEpochKFold eliminates raw-window overlaps that StratifiedKFold leaks."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.0, tmax=0.8)
    rec_ids, starts, stops = _independent_run_intervals(ds, 1, "0", 0.0, 0.8)
    assert len(starts) == 40

    pipe = make_pipeline(
        FunctionTransformer(_flatten_trials), LinearDiscriminantAnalysis()
    )

    # Default StratifiedKFold leaks overlapping epochs between train and test.
    eval_default = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        n_splits=5,
        random_state=42,
        hdf5_path=tmp_path / "default",
        overwrite=True,
    )
    _, y_def, meta_def = paradigm.get_data(ds)
    default_folds = list(eval_default._create_splitter().split(y_def, meta_def))
    default_overlaps = _count_overlapping_pairs(default_folds, rec_ids, starts, stops)
    assert default_overlaps > 0

    # PurgedEpochKFold eliminates every overlapping train/test raw epoch pair.
    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path / "purged",
        overwrite=True,
    )
    process_pipeline = paradigm.make_process_pipelines(ds)[0]
    _, y_purged, meta_purged = eval_purged._load_data(
        ds, {"lda": pipe}, process_pipeline, None, subjects=[1]
    )
    purged_folds = list(eval_purged._create_splitter().split(y_purged, meta_purged))
    assert len(purged_folds) == 5
    assert _count_overlapping_pairs(purged_folds, rec_ids, starts, stops) == 0
    assert sorted(np.concatenate([test for _, test in purged_folds])) == list(range(40))
    for train, test in purged_folds:
        assert len(train) > 0
        assert len(test) == 8
        assert len(np.unique(y_purged[train])) == 2
        assert len(np.unique(y_purged[test])) == 2

    res = eval_purged.process({"lda": pipe})
    assert len(res) == 1
    assert np.isfinite(res["score"].iloc[0])


def test_purged_multirun_session_does_not_cross_purge_across_runs(tmp_path):
    """Separate runs in one session reuse sample coordinates without cross-purging."""
    ds = _make_overlapping_p300_dataset(
        n_subjects=2, n_sessions=2, n_runs=2, duration=10, n_events=30
    )
    paradigm = P300(tmin=0.0, tmax=0.8)
    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    process_pipeline = paradigm.make_process_pipelines(ds)[0]
    _, y, meta = eval_purged._load_data(ds, pipe, process_pipeline, None, subjects=[1, 2])
    folds = list(eval_purged._create_splitter().split(y, meta))
    assert len(folds) == 2 * 2 * 5

    # Compare per-session fold sizes against independent per-run expectations.
    rec_ids_s1_0, starts_s1_0, stops_s1_0 = _independent_run_intervals(
        ds, 1, "0", 0.0, 0.8
    )
    session_mask = (meta["subject"] == 1) & (meta["session"] == "0")
    session_indices = np.flatnonzero(session_mask.to_numpy())
    s1_0_folds = [
        (np.searchsorted(session_indices, tr), np.searchsorted(session_indices, te))
        for tr, te in folds
        if np.all(np.isin(te, session_indices))
    ]
    assert len(s1_0_folds) == 5
    assert (
        _count_overlapping_pairs(s1_0_folds, rec_ids_s1_0, starts_s1_0, stops_s1_0) == 0
    )

    # Each run has 30 epochs (6 per fold). For fold 0 (boundary on one side),
    # compute expected kept training epochs independently per run and sum them.
    run0_only = np.arange(30)
    run0_test = run0_only[:6]
    run0_train_cand = run0_only[6:]
    run0_overlaps = (
        (starts_s1_0[run0_train_cand, None] < stops_s1_0[None, run0_test])
        & (starts_s1_0[None, run0_test] < stops_s1_0[run0_train_cand, None])
    ).any(axis=1)
    expected_kept_per_run = int((~run0_overlaps).sum())
    assert len(s1_0_folds[0][0]) == 2 * expected_kept_per_run

    res = eval_purged.process(pipe)
    assert len(res) == 4
    assert np.all(np.isfinite(res["score"]))


def test_purged_return_epochs_matches_return_array(tmp_path):
    """return_epochs=True and return_epochs=False produce identical purged folds and scores."""
    ds = _make_overlapping_p300_dataset(n_runs=2, duration=10, n_events=30)
    paradigm = P300(tmin=0.0, tmax=0.8)

    eval_arr = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        return_epochs=False,
        hdf5_path=tmp_path / "arr",
        overwrite=True,
    )
    eval_ep = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        return_epochs=True,
        hdf5_path=tmp_path / "ep",
        overwrite=True,
    )

    pipe_arr = {
        "lda": make_pipeline(
            FunctionTransformer(_flatten_trials), LinearDiscriminantAnalysis()
        )
    }
    pipe_ep = {"lda": make_pipeline(_EpochsToFlatArray(), LinearDiscriminantAnalysis())}

    proc_arr = paradigm.make_process_pipelines(ds, return_epochs=False)[0]
    proc_ep = paradigm.make_process_pipelines(ds, return_epochs=True)[0]
    _, y_arr, meta_arr = eval_arr._load_data(ds, pipe_arr, proc_arr, None, subjects=[1])
    X_ep, y_ep, meta_ep = eval_ep._load_data(ds, pipe_ep, proc_ep, None, subjects=[1])
    assert hasattr(X_ep, "events")

    folds_arr = list(eval_arr._create_splitter().split(y_arr, meta_arr))
    folds_ep = list(eval_ep._create_splitter().split(y_ep, meta_ep))
    assert len(folds_arr) == len(folds_ep) == 5
    for (tr_a, te_a), (tr_e, te_e) in zip(folds_arr, folds_ep):
        np.testing.assert_array_equal(tr_a, tr_e)
        np.testing.assert_array_equal(te_a, te_e)

    res_arr = eval_arr.process(pipe_arr)
    res_ep = eval_ep.process(pipe_ep)
    np.testing.assert_allclose(res_arr["score"].to_numpy(), res_ep["score"].to_numpy())


def test_purged_respects_baseline_window_wider_than_crop(tmp_path):
    """Purging covers the full pre-crop baseline window [bmin, bmax], not just [tmin, tmax]."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.3, tmax=0.8, baseline=(0.0, 0.3))
    # Independent oracle uses full [0.0, 0.8] window (103 samples at 128 Hz),
    # wider than the cropped [0.3, 0.8] window (65 samples).
    rec_ids, starts, stops = _independent_run_intervals(ds, 1, "0", 0.0, 0.8)

    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    proc = paradigm.make_process_pipelines(ds)[0]
    X, y, meta = eval_purged._load_data(ds, pipe, proc, None, subjects=[1])
    assert X.shape[2] == 65  # cropped length
    assert np.all(meta["_moabb_epoch_n_samples"].to_numpy() == 103)  # raw length

    folds = list(eval_purged._create_splitter().split(y, meta))
    assert _count_overlapping_pairs(folds, rec_ids, starts, stops) == 0


def test_purged_respects_native_sfreq_under_resampling_and_heterogeneous_runs(tmp_path):
    """Resampled runs with different native sfreqs purge in each run's native raw samples."""
    ds = MixedSfreqP300(seed=42)
    paradigm = P300(tmin=0.0, tmax=0.8, resample=64)
    rec_ids, starts, stops = _independent_run_intervals(ds, 1, "0", 0.0, 0.8)

    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    proc = paradigm.make_process_pipelines(ds)[0]
    X, y, meta = eval_purged._load_data(ds, pipe, proc, None, subjects=[1])

    # Resampled X has 52 samples (round(0.8*64)+1), while native lengths are
    # 103 (round(0.8*128)+1) for run "0" and 206 (round(0.8*256)+1) for run "1".
    assert X.shape[2] == 52
    run0_lengths = meta.loc[meta["run"] == "0", "_moabb_epoch_n_samples"].to_numpy()
    run1_lengths = meta.loc[meta["run"] == "1", "_moabb_epoch_n_samples"].to_numpy()
    assert np.all(run0_lengths == 103)
    assert np.all(run1_lengths == 206)

    folds = list(eval_purged._create_splitter().split(y, meta))
    assert len(folds) == 5
    assert _count_overlapping_pairs(folds, rec_ids, starts, stops) == 0

    res = eval_purged.process(pipe)
    assert len(res) == 1
    assert np.isfinite(res["score"].iloc[0])


def _custom_wide_groups(metadata):
    """Custom groups callable with synthetic non-overlapping 2-sample windows."""
    n = len(metadata)
    groups = np.empty((n, 3), dtype=object)
    for idx, run in enumerate(metadata["run"].tolist()):
        groups[idx, 0] = run
    groups[:, 1] = (np.arange(n, dtype=np.int64) * 10).tolist()
    groups[:, 2] = [2] * n
    return groups


def test_purged_explicit_groups_override_is_honored(tmp_path):
    """Caller-provided groups take precedence over automatic epoch timing extraction."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.0, tmax=0.8)
    eval_custom = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        groups=_custom_wide_groups,
        n_splits=5,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    proc = paradigm.make_process_pipelines(ds)[0]
    _, y, meta = eval_custom._load_data(ds, pipe, proc, None, subjects=[1])
    assert "_moabb_epoch_start_sample" not in meta.columns

    folds = list(eval_custom._create_splitter().split(y, meta))
    # Custom groups are non-overlapping (stride 10, width 2), so zero epochs are purged.
    for train, test in folds:
        assert len(train) == 32
        assert len(test) == 8


def test_purged_non_overlapping_imagery_purges_zero_trials(tmp_path):
    """Non-overlapping MI epochs keep all non-test trials in every purged fold."""
    ds = FakeDataset(
        ["left_hand", "right_hand"],
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        paradigm="imagery",
        duration=120,
        n_events=30,
        sfreq=128,
        seed=42,
    )
    paradigm = FakeImageryParadigm()
    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    proc = paradigm.make_process_pipelines(ds)[0]
    _, y, meta = eval_purged._load_data(ds, pipe, proc, None, subjects=[1])
    folds = list(eval_purged._create_splitter().split(y, meta))
    assert len(folds) == 5
    for train, test in folds:
        assert len(train) + len(test) == len(y)

    res = eval_purged.process(pipe)
    assert len(res) == 1
    assert np.isfinite(res["score"].iloc[0])


def test_purged_parallel_legacy_equivalence_and_cache_isolation(tmp_path):
    """Parallel and legacy paths match, and cache separates StratifiedKFold from PurgedEpochKFold."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.0, tmax=0.8)
    pipe = {
        "lda": make_pipeline(
            FunctionTransformer(_flatten_trials), LinearDiscriminantAnalysis()
        )
    }

    eval_par = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path / "par",
        overwrite=True,
    )
    eval_leg = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=tmp_path / "leg",
        overwrite=True,
    )
    res_par = eval_par.process(pipe)
    res_leg = eval_leg._process_legacy(pipe, param_grid=None, postprocess_pipeline=None)
    np.testing.assert_allclose(
        res_par["score"].to_numpy(), res_leg["score"].to_numpy(), rtol=1e-10, atol=1e-10
    )

    # Reusing the same hdf5_path directory for default StratifiedKFold vs PurgedEpochKFold
    # must not collide, and re-running PurgedEpochKFold with overwrite=False reuses cache.
    shared_dir = tmp_path / "shared_cache"
    res_default = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        n_splits=5,
        random_state=42,
        hdf5_path=shared_dir,
        overwrite=False,
    ).process(pipe)
    res_purged_first = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=shared_dir,
        overwrite=False,
    ).process(pipe)
    res_purged_cached = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        hdf5_path=shared_dir,
        overwrite=False,
    ).process(pipe)

    np.testing.assert_allclose(
        res_purged_first["score"].to_numpy(), res_par["score"].to_numpy()
    )
    np.testing.assert_allclose(
        res_purged_cached["score"].to_numpy(), res_purged_first["score"].to_numpy()
    )
    assert len(res_default) == 1


def test_purged_return_raws_fails_closed_without_explicit_groups(tmp_path):
    """return_raws=True cannot auto-extract epoch timing and raises a clear ValueError."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.0, tmax=0.8)
    eval_raws = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        return_raws=True,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    with pytest.raises(ValueError, match="return_raws=True"):
        eval_raws.process(pipe)


def test_erp_default_stratified_kfold_warns_and_respects_verbose(tmp_path, caplog):
    """Default WithinSessionEvaluation on P300 warns about overlap; opt-ins stay quiet."""
    ds = _make_overlapping_p300_dataset(n_runs=2, duration=10, n_events=30)
    paradigm = P300(tmin=0.0, tmax=0.8)

    with caplog.at_level(logging.WARNING, logger="moabb"):
        WithinSessionEvaluation(paradigm=paradigm, datasets=[ds], hdf5_path=tmp_path)
    assert "PurgedEpochKFold" in caplog.text
    assert "groups='run'" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="moabb"):
        WithinSessionEvaluation(
            paradigm=paradigm, datasets=[ds], hdf5_path=tmp_path, verbose="ERROR"
        )
    assert "PurgedEpochKFold" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="moabb"):
        WithinSessionEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            cv_class=PurgedEpochKFold,
            hdf5_path=tmp_path,
        )
        WithinSessionEvaluation(
            paradigm=paradigm,
            datasets=[ds],
            cv_class=LeaveOneGroupOut,
            groups="run",
            hdf5_path=tmp_path,
        )
        WithinSessionEvaluation(
            paradigm=FakeImageryParadigm(),
            datasets=[
                FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1)
            ],
            hdf5_path=tmp_path,
        )
        WithinSessionEvaluation(
            paradigm=RestingStateToP300Adapter(events=["open", "closed"]),
            datasets=[
                FakeDataset(
                    ["open", "closed"],
                    paradigm="rstate",
                    n_subjects=1,
                    n_sessions=1,
                    duration=120,
                    n_events=4,
                )
            ],
            hdf5_path=tmp_path,
        )
    assert "PurgedEpochKFold" not in caplog.text


def test_erp_run_boundary_split_works_with_leave_one_group_out(tmp_path):
    """Multi-run P300 sessions can split strictly on run boundaries via groups='run'."""
    ds = _make_overlapping_p300_dataset(n_runs=3, duration=10, n_events=20)
    paradigm = P300(tmin=0.0, tmax=0.8)
    eval_logo = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=LeaveOneGroupOut,
        groups="run",
        hdf5_path=tmp_path,
        overwrite=True,
    )
    _, y, meta = paradigm.get_data(ds)
    folds = list(eval_logo._create_splitter().split(y, meta))
    assert len(folds) == 3
    for train, test in folds:
        train_runs = set(meta.iloc[train]["run"])
        test_runs = set(meta.iloc[test]["run"])
        assert train_runs.isdisjoint(test_runs)
        assert len(test_runs) == 1

    res = eval_logo.process(
        {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    )
    assert len(res) == 1
    assert np.isfinite(res["score"].iloc[0])


class HighFirstSampP300(FakeDataset):
    """Three-run P300 dataset whose concatenated event offsets overflow int32."""

    def __init__(self, first_samp=800_000_000, seed=42):
        self.first_samp = first_samp
        super().__init__(
            event_list=["Target", "NonTarget"],
            n_subjects=1,
            n_sessions=1,
            n_runs=3,
            code="HighFirstSampP300",
            paradigm="p300",
            duration=10,
            n_events=30,
            sfreq=128,
            seed=seed,
        )

    def _generate_raw(self, n_events, duration):
        raw = super()._generate_raw(n_events, duration)
        return mne.io.RawArray(
            raw.get_data(), raw.info, first_samp=self.first_samp, verbose=False
        )


@pytest.mark.parametrize("mne_log_level", ["WARNING", "CRITICAL"])
@pytest.mark.parametrize("return_epochs", [False, True])
def test_purged_handles_mne_concatenate_epochs_int32_overflow(
    tmp_path, return_epochs, mne_log_level
):
    """INT32_MAX overflow in mne.concatenate_epochs falls back to per-run timing even at CRITICAL."""
    ds = HighFirstSampP300(first_samp=800_000_000, seed=42)
    paradigm = P300(tmin=0.0, tmax=0.8)
    rec_ids, starts, stops = _independent_run_intervals(ds, 1, "0", 0.0, 0.8)
    assert len(starts) == 90
    assert np.all(starts >= 800_000_000)

    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        return_epochs=return_epochs,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {
        "clf": (
            make_pipeline(_EpochsToFlatArray(), DummyClassifier(strategy="most_frequent"))
            if return_epochs
            else make_pipeline(DummyClassifier(strategy="most_frequent"))
        )
    }
    proc = paradigm.make_process_pipelines(ds, return_epochs=return_epochs)[0]
    with mne.utils.use_log_level(mne_log_level):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, y, meta = eval_purged._load_data(ds, pipe, proc, None, subjects=[1])

    # At WARNING level MNE's overflow warning stays visible and originates from MNE;
    # at CRITICAL level MNE suppresses it, yet structural detection still falls back.
    if mne_log_level == "WARNING":
        overflow_warnings = [
            w
            for w in caught
            if issubclass(w.category, RuntimeWarning)
            and "Event number greater than" in str(w.message)
        ]
        assert overflow_warnings
        assert all("evaluations.py" not in str(w.filename) for w in overflow_warnings)
    # Extracted starts must NOT be overwritten with 1, 2, 3, ... by MNE's overflow fallback.
    extracted_starts = meta["_moabb_epoch_start_sample"].to_numpy()
    assert np.all(extracted_starts >= 800_000_000)
    np.testing.assert_array_equal(extracted_starts, starts)

    folds = list(eval_purged._create_splitter().split(y, meta))
    assert len(folds) == 5
    assert _count_overlapping_pairs(folds, rec_ids, starts, stops) == 0


class MismatchedDevHeadTP300(FakeDataset):
    """Two-run P300 dataset with differing info['dev_head_t'] across runs."""

    def __init__(self, seed=42):
        super().__init__(
            event_list=["Target", "NonTarget"],
            n_subjects=1,
            n_sessions=1,
            n_runs=2,
            code="MismatchedDevHeadTP300",
            paradigm="p300",
            duration=10,
            n_events=30,
            sfreq=128,
            seed=seed,
        )

    def _get_single_subject_data(self, subject):
        data = super()._get_single_subject_data(subject)
        t0 = np.eye(4)
        t1 = np.eye(4)
        t1[0, 3] = 0.05
        data["0"]["0"].info["dev_head_t"] = mne.Transform("meg", "head", t0)
        data["0"]["1"].info["dev_head_t"] = mne.Transform("meg", "head", t1)
        return data


def test_purged_single_pass_falls_back_on_info_mismatch(tmp_path):
    """Cross-run MNE Info mismatches fall back cleanly from single-pass epochs to array+per-run."""
    ds = MismatchedDevHeadTP300(seed=42)
    paradigm = P300(tmin=0.0, tmax=0.8)
    rec_ids, starts, stops = _independent_run_intervals(ds, 1, "0", 0.0, 0.8)

    # Confirm return_epochs=True fails in MNE due to dev_head_t mismatch.
    with pytest.raises(ValueError, match="dev_head_t"):
        paradigm.get_data(ds, return_epochs=True)

    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        return_epochs=False,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    proc = paradigm.make_process_pipelines(ds)[0]
    X, y, meta = eval_purged._load_data(ds, pipe, proc, None, subjects=[1])
    assert isinstance(X, np.ndarray)
    folds = list(eval_purged._create_splitter().split(y, meta))
    assert len(folds) == 5
    assert _count_overlapping_pairs(folds, rec_ids, starts, stops) == 0

    res = eval_purged.process(pipe)
    assert len(res) == 1
    assert np.isfinite(res["score"].iloc[0])


def test_purged_custom_process_pipeline_is_not_bypassed(tmp_path):
    """Passing a custom process_pipeline directly to evaluate() is never bypassed."""
    ds = _make_overlapping_p300_dataset(n_runs=1, duration=10, n_events=40)
    paradigm = P300(tmin=0.0, tmax=0.8)
    calls = []

    def _record_raw(raw):
        calls.append(raw.n_times)
        return raw

    custom_pp = paradigm.make_process_pipelines(ds, return_epochs=False)[0]
    custom_pp.insert_step(
        StepType.RAW,
        NamedFunctionTransformer(_record_raw, display_name="RecordRaw"),
        after=StepType.RAW,
    )

    eval_purged = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        cv_class=PurgedEpochKFold,
        n_splits=5,
        return_epochs=False,
        hdf5_path=tmp_path,
        overwrite=True,
    )
    pipe = {"dummy": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    results = list(
        eval_purged.evaluate(
            ds,
            pipe,
            param_grid=None,
            process_pipeline=custom_pp,
            postprocess_pipeline=None,
        )
    )
    assert len(results) == 1
    assert len(calls) == 1
