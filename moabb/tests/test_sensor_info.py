import mne
import numpy as np
import pytest
from mne.channels import make_standard_montage
from mne.io import RawArray
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

from moabb.analysis.results import get_pipeline_digest
from moabb.datasets import FakeDataset
from moabb.evaluations import (
    CrossSessionEvaluation,
    CrossSubjectEvaluation,
    CrossSubjectMode,
    WithinSessionEvaluation,
    WithinSubjectEvaluation,
)
from moabb.paradigms import FakeImageryParadigm, FilterBankMotorImagery


class _SignalOnChannelDataset(FakeDataset):
    """FakeDataset injecting a class-discriminative DC offset on one named channel."""

    def __init__(self, target_channel="C3", **kwargs):
        self.target_channel = target_channel
        super().__init__(**kwargs)

    def _generate_raw(self, n_events, duration):
        raw = super()._generate_raw(n_events, duration)
        sfreq = self.sfreq
        ch_idx = raw.ch_names.index(self.target_channel)
        events = self._generate_events(n_events, duration)
        start_off = int(self.interval[0] * sfreq)
        stop_off = int(self.interval[1] * sfreq)
        # Small clean signal on target_channel only; other channels remain pure noise.
        for onset, _, code in events:
            t0 = int(onset) + start_off
            t1 = min(int(onset) + stop_off, raw.n_times)
            sign = 1.0 if code == 1 else -1.0
            t = np.arange(t1 - t0) / sfreq
            # 12 Hz burst inside the [7, 35] Hz paradigm passband (class 1 high amp, class 2 low amp).
            amp = 5e-4 if sign > 0 else 5e-6
            raw._data[ch_idx, t0:t1] += amp * np.sin(2 * np.pi * 12.0 * t)
        return raw


class _NoMontageDataset(FakeDataset):
    """FakeDataset whose recordings have no digitization points / montage."""

    def _generate_raw(self, n_events, duration):
        raw = super()._generate_raw(n_events, duration)
        info = mne.create_info(
            ch_names=raw.ch_names,
            sfreq=raw.info["sfreq"],
            ch_types=raw.get_channel_types(),
        )
        return RawArray(raw.get_data(), info, verbose=False)


_SENSOR_CAPTURE = []


class _RecordingSensorTransformer(TransformerMixin, BaseEstimator):
    """Transformer that checks sensor metadata in fit/transform and extracts log-var."""

    def __init__(self, expected_ch_names=None, expect_montage=True, record=False):
        self.expected_ch_names = expected_ch_names
        self.expect_montage = expect_montage
        self.record = record

    def _check(self, phase, X, ch_names, ch_pos, info):
        if ch_names is None:
            raise AssertionError(f"{phase} did not receive ch_names")
        if self.expected_ch_names is not None:
            assert ch_names == self.expected_ch_names
        n_ch = X.info["nchan"] if isinstance(X, mne.BaseEpochs) else X.shape[1]
        assert len(ch_names) == n_ch
        if self.expect_montage:
            assert isinstance(ch_pos, dict)
            assert tuple(ch_pos.keys()) == ch_names
            for pos in ch_pos.values():
                assert pos.shape == (3,) and np.all(np.isfinite(pos))
        else:
            assert ch_pos is None
        if info is not None:
            assert isinstance(info, mne.Info)
            assert tuple(info["ch_names"]) == ch_names
        if self.record:
            _SENSOR_CAPTURE.append((phase, ch_names, ch_pos, info))

    def fit(self, X, y=None, ch_names=None, ch_pos=None, info=None):
        self._check("fit", X, ch_names, ch_pos, info)
        self.ch_names_ = ch_names
        return self

    def transform(self, X, ch_names=None, ch_pos=None, info=None):
        self._check("transform", X, ch_names, ch_pos, info)
        arr = X.get_data() if isinstance(X, mne.BaseEpochs) else np.asarray(X)
        if arr.ndim == 4:
            arr = arr[..., 0]
        return np.log(np.var(arr, axis=-1) + 1e-12)

    def fit_transform(self, X, y=None, ch_names=None, ch_pos=None, info=None):
        return self.fit(X, y, ch_names=ch_names, ch_pos=ch_pos, info=info).transform(
            X, ch_names=ch_names, ch_pos=ch_pos, info=info
        )


class _NamedChannelPowerClassifier(ClassifierMixin, BaseEstimator):
    """Classifier that selects a specific channel dynamically via ch_names."""

    def __init__(self, target_channel="C3", scale=1.0):
        self.target_channel = target_channel
        self.scale = scale

    def _channel_feature(self, X, ch_names):
        if ch_names is None:
            raise AssertionError("ch_names was not routed")
        idx = ch_names.index(self.target_channel)
        arr = X[..., 0] if X.ndim == 4 else X
        return np.log(np.var(arr[:, idx, :], axis=-1) + 1e-12) * self.scale

    def fit(self, X, y, ch_names=None):
        self.classes_ = np.unique(y)
        self.fit_ch_names_ = ch_names
        feat = self._channel_feature(X, ch_names)
        self.means_ = np.array([feat[y == c].mean() for c in self.classes_])
        return self

    def decision_function(self, X, ch_names=None):
        use_names = self.fit_ch_names_ if ch_names is None else ch_names
        feat = self._channel_feature(X, use_names)
        # Positive favors class 1, negative favors class 0.
        midpoint = 0.5 * (self.means_[0] + self.means_[1])
        direction = 1.0 if self.means_[1] >= self.means_[0] else -1.0
        return direction * (feat - midpoint)

    def predict(self, X, ch_names=None):
        scores = self.decision_function(X, ch_names=ch_names)
        return np.where(scores >= 0.0, self.classes_[1], self.classes_[0])


class _LeftmostCoordinateClassifier(ClassifierMixin, BaseEstimator):
    """Classifier that picks the leftmost sensor (minimum X coordinate) using ch_pos."""

    def fit(self, X, y, ch_names=None, ch_pos=None):
        assert ch_names is not None and ch_pos is not None
        self.classes_ = np.unique(y)
        leftmost = min(ch_pos, key=lambda ch: ch_pos[ch][0])
        self.selected_channel_ = leftmost
        self.selected_idx_ = ch_names.index(leftmost)
        feat = np.log(np.var(X[:, self.selected_idx_, :], axis=-1) + 1e-12)
        self.means_ = np.array([feat[y == c].mean() for c in self.classes_])
        return self

    def decision_function(self, X):
        feat = np.log(np.var(X[:, self.selected_idx_, :], axis=-1) + 1e-12)
        midpoint = 0.5 * (self.means_[0] + self.means_[1])
        direction = 1.0 if self.means_[1] >= self.means_[0] else -1.0
        return direction * (feat - midpoint)

    def predict(self, X):
        return np.where(
            self.decision_function(X) >= 0.0, self.classes_[1], self.classes_[0]
        )


class _PredictOnlySensorClassifier(ClassifierMixin, BaseEstimator):
    """Zero-shot-style classifier requesting sensor metadata only at predict time."""

    def __init__(self, target_channel="C3"):
        self.target_channel = target_channel

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def _scores(self, X, ch_names):
        if ch_names is None:
            raise AssertionError("predict/decision_function did not receive ch_names")
        idx = ch_names.index(self.target_channel)
        power = np.log(np.var(X[:, idx, :], axis=-1) + 1e-12)
        # Class 0 ("left_hand") has high amplitude on target_channel; positive score = class 1.
        return np.median(power) - power

    def decision_function(self, X, ch_names=None):
        return self._scores(X, ch_names)

    def predict(self, X, ch_names=None):
        return np.where(
            self._scores(X, ch_names) >= 0.0, self.classes_[1], self.classes_[0]
        )


class _LogVarExtractor(TransformerMixin, BaseEstimator):
    """Simple baseline transformer with no sensor metadata requests."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log(np.var(X, axis=-1) + 1e-12)


def test_extract_sensor_info_epochs_raw_info_and_invalid():
    from moabb.evaluations import SENSOR_METADATA_KEYS, extract_sensor_info

    assert SENSOR_METADATA_KEYS == frozenset({"ch_names", "ch_pos", "info"})

    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        channels=("C3", "Cz", "C4"),
        seed=0,
    )
    paradigm = FakeImageryParadigm(channels=["C4", "C3"])
    epochs, _, _ = paradigm.get_data(ds, return_epochs=True)

    from_epochs = extract_sensor_info(epochs)
    from_info = extract_sensor_info(epochs.info)

    for extracted in (from_epochs, from_info):
        assert extracted["ch_names"] == ("C4", "C3")
        assert tuple(extracted["ch_pos"].keys()) == ("C4", "C3")
        assert extracted["ch_pos"]["C4"][0] > 0.0
        assert extracted["ch_pos"]["C3"][0] < 0.0
        assert isinstance(extracted["info"], mne.Info)
        assert extracted["info"]["ch_names"] == ["C4", "C3"]

    # Mutating returned copies must not alter the source Epochs.
    from_epochs["ch_pos"]["C4"][:] = 999.0
    from_epochs["info"]["description"] = "mutated"
    fresh = extract_sensor_info(epochs)
    assert fresh["ch_pos"]["C4"][0] != 999.0
    assert fresh["info"]["description"] != "mutated"

    # Raw with partial montage drops only the unknown channel from ch_pos.
    info_partial = mne.create_info(["C3", "CustomCh", "C4"], 128.0, "eeg")
    raw_partial = RawArray(np.zeros((3, 16)), info_partial, verbose=False)
    raw_partial.set_montage(make_standard_montage("colin27_1005"), on_missing="ignore")
    partial = extract_sensor_info(raw_partial)
    assert partial["ch_names"] == ("C3", "CustomCh", "C4")
    assert tuple(partial["ch_pos"].keys()) == ("C3", "C4")

    # Raw without montage yields ch_pos=None.
    info_no_m = mne.create_info(["C3", "Cz", "C4"], 128.0, "eeg")
    raw_no_m = RawArray(np.zeros((3, 16)), info_no_m, verbose=False)
    no_m = extract_sensor_info(raw_no_m)
    assert no_m["ch_names"] == ("C3", "Cz", "C4")
    assert no_m["ch_pos"] is None

    # Montage channel at exact origin [0, 0, 0] is treated as missing consistently.
    zero_montage = mne.channels.make_dig_montage(
        ch_pos={"C3": [-0.06, 0.02, 0.1], "Cz": [0.0, 0.0, 0.0], "C4": [0.06, 0.02, 0.1]},
        coord_frame="head",
    )
    raw_zero = RawArray(np.zeros((3, 16)), info_no_m.copy(), verbose=False)
    raw_zero.set_montage(zero_montage)
    zero_info = extract_sensor_info(raw_zero)
    assert tuple(zero_info["ch_pos"].keys()) == ("C3", "C4")

    with pytest.raises(TypeError, match="mne.Info"):
        extract_sensor_info(np.zeros((2, 3, 10)))


@pytest.mark.parametrize(
    "eval_cls", [WithinSessionEvaluation, CrossSessionEvaluation, CrossSubjectEvaluation]
)
def test_sensor_info_routed_to_fit_and_transform_across_evaluations(eval_cls, tmp_path):
    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=2,
        n_runs=1,
        n_events=20,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=42,
    )
    paradigm = FakeImageryParadigm()
    _SENSOR_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        tr = (
            _RecordingSensorTransformer(
                expected_ch_names=("C3", "Cz", "C4"), expect_montage=True, record=True
            )
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
    pipe = make_pipeline(tr, LDA())

    evaluation = eval_cls(
        paradigm=paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=42,
    )
    results = evaluation.process({"sensor_pipe": pipe})
    assert len(results) > 0
    assert results["score"].notna().all()

    phases = {entry[0] for entry in _SENSOR_CAPTURE}
    assert phases == {"fit", "transform"}
    for _phase, ch_names, ch_pos, info in _SENSOR_CAPTURE:
        assert ch_names == ("C3", "Cz", "C4")
        assert tuple(ch_pos.keys()) == ("C3", "Cz", "C4")
        assert ch_pos["C3"][0] < 0.0 < ch_pos["C4"][0]
        assert info["sfreq"] == pytest.approx(128.0)


def test_sensor_info_parallel_n_jobs_pickling(tmp_path):
    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=2,
        n_runs=1,
        n_events=20,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=7,
    )
    with config_context(enable_metadata_routing=True):
        tr = (
            _RecordingSensorTransformer(
                expected_ch_names=("C3", "Cz", "C4"), expect_montage=True
            )
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
    pipe = make_pipeline(tr, LDA())

    evaluation = CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        n_jobs=2,
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=7,
    )
    results = evaluation.process({"sensor_parallel": pipe})
    assert len(results) == 4
    assert results["score"].notna().all()


@pytest.mark.parametrize("channels", [["C3", "C4"], ["C4", "C3"]])
def test_channel_permutation_and_subset_aligns_with_array_axis(channels, tmp_path):
    ds = _SignalOnChannelDataset(
        target_channel="C3",
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=2,
        n_runs=1,
        n_events=24,
        duration=50,
        channels=("C3", "Cz", "C4"),
        seed=13,
    )
    paradigm = FakeImageryParadigm(channels=channels)

    with config_context(enable_metadata_routing=True):
        name_clf = (
            _NamedChannelPowerClassifier(target_channel="C3")
            .set_fit_request(ch_names=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
        pos_clf = _LeftmostCoordinateClassifier().set_fit_request(
            ch_names=True, ch_pos=True
        )

    evaluation = CrossSubjectEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=13,
    )
    results = evaluation.process({"by_name": name_clf, "by_pos": pos_clf})
    assert len(results) == 8
    assert (results["score"] > 0.95).all()
    assert (results["channels"] == 2).all()


def test_dataset_without_montage_passes_ch_names_and_none_ch_pos(tmp_path):
    ds = _NoMontageDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        n_events=20,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=19,
    )
    _SENSOR_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        tr = (
            _RecordingSensorTransformer(
                expected_ch_names=("C3", "Cz", "C4"), expect_montage=False, record=True
            )
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
    pipe = make_pipeline(tr, LDA())

    evaluation = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=19,
    )
    results = evaluation.process({"no_montage": pipe})
    assert len(results) == 2
    assert results["score"].notna().all()
    assert _SENSOR_CAPTURE
    assert all(ch_pos is None for _, _, ch_pos, _ in _SENSOR_CAPTURE)
    assert all(info.get_montage() is None for _, _, _, info in _SENSOR_CAPTURE)


def test_zero_overhead_and_identical_digest_when_unused(tmp_path, monkeypatch):
    from moabb.evaluations.utils import _pipeline_requests_sensor_info

    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        n_events=20,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=5,
    )
    paradigm = FakeImageryParadigm()
    std_pipe = make_pipeline(_LogVarExtractor(), LDA())
    assert _pipeline_requests_sensor_info(std_pipe) is False

    process_pipeline = paradigm.make_process_pipelines(ds)[0]
    digest_before = get_pipeline_digest(std_pipe, process_pipeline)

    calls = []
    orig_get_data = paradigm.get_data

    def _spy_get_data(*args, **kwargs):
        calls.append(kwargs.get("return_epochs", False))
        return orig_get_data(*args, **kwargs)

    monkeypatch.setattr(paradigm, "get_data", _spy_get_data)

    eval_std = WithinSessionEvaluation(
        paradigm=paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=5,
    )
    res_std = eval_std.process({"std": std_pipe})
    assert calls == [False]
    assert get_pipeline_digest(std_pipe, process_pipeline) == digest_before

    # Mixed evaluation: standard pipeline scores match identically alongside sensor pipeline.
    with config_context(enable_metadata_routing=True):
        sensor_pipe = make_pipeline(
            _RecordingSensorTransformer(expected_ch_names=("C3", "Cz", "C4"))
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True),
            LDA(),
        )
    eval_mixed = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        hdf5_path=str(tmp_path / "mixed"),
        overwrite=True,
        random_state=5,
    )
    res_mixed = eval_mixed.process({"std": std_pipe, "sensor": sensor_pipe})
    std_mixed = res_mixed[res_mixed["pipeline"] == "std"].reset_index(drop=True)
    np.testing.assert_allclose(std_mixed["score"].to_numpy(), res_std["score"].to_numpy())


def test_sensor_info_with_return_epochs_filter_bank_grid_search_and_trialwise(tmp_path):
    ds = _SignalOnChannelDataset(
        target_channel="C3",
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        n_events=20,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=23,
    )

    # 1. return_epochs=True reuses X.info directly.
    _SENSOR_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        tr_ep = (
            _RecordingSensorTransformer(expected_ch_names=("C3", "Cz", "C4"), record=True)
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
    eval_ep = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        return_epochs=True,
        hdf5_path=str(tmp_path / "epochs"),
        overwrite=True,
        random_state=23,
    )
    res_ep = eval_ep.process({"ep_sensor": make_pipeline(tr_ep, LDA())})
    assert len(res_ep) == 2 and _SENSOR_CAPTURE

    # 2. Multi-band FilterBankMotorImagery (len(filters) > 1).
    fb_paradigm = FilterBankMotorImagery(
        filters=[[8, 15], [16, 30]],
        events=["left_hand", "right_hand"],
        channels=["C4", "C3"],
    )
    with config_context(enable_metadata_routing=True):
        fb_clf = (
            _NamedChannelPowerClassifier(target_channel="C3")
            .set_fit_request(ch_names=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
    eval_fb = WithinSessionEvaluation(
        paradigm=fb_paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path / "fb"),
        overwrite=True,
        random_state=23,
    )
    res_fb = eval_fb.process({"fb_sensor": fb_clf})
    assert len(res_fb) == 2 and (res_fb["score"] > 0.95).all()

    # 3. GridSearchCV with fit-routed ch_names.
    with config_context(enable_metadata_routing=True):
        gs_clf = _NamedChannelPowerClassifier(target_channel="C3").set_fit_request(
            ch_names=True
        )
    eval_gs = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(channels=["C4", "C3"]),
        datasets=[ds],
        hdf5_path=str(tmp_path / "gs"),
        overwrite=True,
        random_state=23,
    )
    res_gs = eval_gs.process(
        {"gs_sensor": gs_clf}, param_grid={"gs_sensor": {"scale": [0.5, 2.0]}}
    )
    assert len(res_gs) == 2 and (res_gs["score"] > 0.95).all()

    # 4. CrossSubjectMode.TRAIN_TRIALWISE with predict-routed ch_names.
    with config_context(enable_metadata_routing=True):
        tw_clf = (
            _NamedChannelPowerClassifier(target_channel="C3")
            .set_fit_request(ch_names=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
    eval_tw = CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(channels=["C4", "C3"]),
        datasets=[ds],
        cs_mode=CrossSubjectMode.TRAIN_TRIALWISE,
        hdf5_path=str(tmp_path / "tw"),
        overwrite=True,
        random_state=23,
    )
    res_tw = eval_tw.process({"tw_sensor": tw_clf})
    assert len(res_tw) == 2 and (res_tw["score"] > 0.95).all()

    # 5. Predict-only (zero-shot) routing with multi-metric scoring and save_model=True.
    import pickle
    from pathlib import Path

    with config_context(enable_metadata_routing=True):
        pred_only_clf = (
            _PredictOnlySensorClassifier(target_channel="C3")
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
    save_dir = tmp_path / "pred_only"
    eval_pred_only = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(
            channels=["C4", "C3"], scorer=["accuracy", "roc_auc"]
        ),
        datasets=[ds],
        hdf5_path=str(save_dir),
        save_model=True,
        overwrite=True,
        random_state=23,
    )
    res_pred_only = eval_pred_only.process({"pred_only": pred_only_clf})
    assert len(res_pred_only) == 2
    assert (res_pred_only["score_accuracy"] > 0.95).all()
    assert (res_pred_only["score_roc_auc"] > 0.95).all()
    # Saved model must be the unwrapped sklearn estimator, not an internal proxy.
    saved_pkls = list(Path(save_dir).rglob("fitted_model_*.pkl"))
    assert saved_pkls
    with open(saved_pkls[0], "rb") as f:
        loaded = pickle.load(f)
    assert isinstance(loaded, _PredictOnlySensorClassifier)


class _CrossRunInfoMismatchDataset(FakeDataset):
    """FakeDataset whose runs differ in dev_head_t and/or bads (valid for arrays, not Epochs concat)."""

    def __init__(self, mismatch="dev_head_t", **kwargs):
        self.mismatch = mismatch
        super().__init__(**kwargs)

    def _get_single_subject_data(self, subject):
        data = super()._get_single_subject_data(subject)
        for sess_runs in data.values():
            for idx, raw in enumerate(sess_runs.values()):
                if self.mismatch in ("dev_head_t", "both"):
                    trans = np.eye(4)
                    trans[0, 3] = 0.01 * idx
                    raw.info["dev_head_t"] = mne.Transform("meg", "head", trans)
                if self.mismatch in ("bads", "both"):
                    raw.info["bads"] = ["Cz"] if idx == 1 else []
        return data


@pytest.mark.parametrize(
    "mismatch, channels", [("dev_head_t", None), ("bads", ["C3", "Cz", "C4"])]
)
def test_cross_run_dev_head_t_and_bads_mismatch_falls_back_cleanly(
    mismatch, channels, tmp_path
):
    ds = _CrossRunInfoMismatchDataset(
        mismatch=mismatch,
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=1,
        n_runs=2,
        n_events=16,
        duration=35,
        channels=("C3", "Cz", "C4"),
        seed=31,
    )
    _SENSOR_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        tr = (
            _RecordingSensorTransformer(
                expected_ch_names=("C3", "Cz", "C4"), expect_montage=True, record=True
            )
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
    evaluation = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(channels=channels),
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=31,
    )
    results = evaluation.process({"mismatch_ok": make_pipeline(tr, LDA())})
    assert len(results) == 2
    assert results["score"].notna().all()
    assert {phase for phase, *_ in _SENSOR_CAPTURE} == {"fit", "transform"}


def test_heterogeneous_channels_raises_clear_sensor_routing_error(tmp_path):
    from moabb.datasets.compound_dataset import CompoundDataset

    ds_a = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=16,
        duration=35,
        channels=("C3", "Cz", "C4"),
        seed=1,
    )
    ds_b = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=16,
        duration=35,
        channels=("Fz", "C3", "Cz", "C4"),
        seed=2,
    )
    ds_b.code = "FakeDatasetB"
    pool = CompoundDataset(
        [(ds_a, 1, None, None), (ds_b, 1, None, None)],
        code="HeterogeneousPool",
        interval=ds_a.interval,
    )
    with config_context(enable_metadata_routing=True):
        clf = _NamedChannelPowerClassifier(target_channel="C3").set_fit_request(
            ch_names=True
        )
    evaluation = CrossSubjectEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[pool],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=1,
    )
    with pytest.raises(
        ValueError, match="Sensor metadata routing requires a consistent channel set"
    ):
        evaluation.process({"het": clf})


class _ScalingArrayParadigm(FakeImageryParadigm):
    """Custom paradigm overriding _get_array_pipeline to scale arrays by a sentinel."""

    def _get_array_pipeline(
        self, return_epochs, return_raws, dataset, processing_pipeline
    ):
        from sklearn.preprocessing import FunctionTransformer

        from moabb.datasets.preprocessing import FixedPipeline

        base = super()._get_array_pipeline(
            return_epochs, return_raws, dataset, processing_pipeline
        )
        if base is None:
            return None
        return FixedPipeline(
            [*base.steps, ("sentinel_shift", FunctionTransformer(lambda arr: arr + 1e4))]
        )


class _MeanCheckerTransformer(TransformerMixin, BaseEstimator):
    """Asserts the custom array pipeline shift reached the estimator alongside ch_names."""

    def fit(self, X, y=None, ch_names=None):
        assert ch_names == ("C3", "Cz", "C4")
        assert np.mean(X) > 5e3
        return self

    def transform(self, X):
        assert np.mean(X) > 5e3
        return np.log(np.var(X, axis=-1) + 1e-12)


def test_custom_paradigm_array_override_and_custom_process_pipeline_not_bypassed(
    tmp_path,
):
    from sklearn.preprocessing import FunctionTransformer

    from moabb.datasets.base import StepType
    from moabb.datasets.preprocessing import FixedPipeline, ForkPipelines

    ds = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        n_events=16,
        duration=35,
        channels=("C3", "Cz", "C4"),
        seed=41,
    )
    with config_context(enable_metadata_routing=True):
        pipe = make_pipeline(
            _MeanCheckerTransformer().set_fit_request(ch_names=True), LDA()
        )

    # (a) Subclass overriding _get_array_pipeline must not be bypassed.
    eval_sub = WithinSessionEvaluation(
        paradigm=_ScalingArrayParadigm(),
        datasets=[ds],
        hdf5_path=str(tmp_path / "sub"),
        overwrite=True,
        random_state=41,
    )
    res_sub = eval_sub.process({"checked": pipe})
    assert len(res_sub) == 2 and res_sub["score"].notna().all()

    # (b) Custom process_pipeline passed directly to evaluate() must not be bypassed.
    base_paradigm = FakeImageryParadigm()
    base_pp = base_paradigm.make_process_pipelines(ds)[0]
    arr_step_type, fork = base_pp.steps[-1]
    assert arr_step_type is StepType.ARRAY
    x_pipe = fork.transformers[0][1]
    events_pipe = fork.transformers[1][1]
    shifted_x_pipe = FixedPipeline(
        [*x_pipe.steps, ("sentinel_shift", FunctionTransformer(lambda arr: arr + 1e4))]
    )
    custom_pp = FixedPipeline(
        [
            *base_pp.steps[:-1],
            (
                StepType.ARRAY,
                ForkPipelines([("X", shifted_x_pipe), ("events", events_pipe)]),
            ),
        ]
    )
    eval_custom = CrossSubjectEvaluation(
        paradigm=base_paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path / "custom"),
        overwrite=True,
        random_state=41,
    )
    res_custom = list(
        eval_custom.evaluate(
            ds, {"checked": pipe}, param_grid=None, process_pipeline=custom_pp
        )
    )
    assert len(res_custom) == 2


class _GridFlipClassifier(ClassifierMixin, BaseEstimator):
    """Classifier whose sign is controlled by `flip` so GridSearchCV must pick +1."""

    def __init__(self, target_channel="C3", flip=1.0):
        self.target_channel = target_channel
        self.flip = flip

    def _feat(self, X, ch_names):
        if ch_names is None:
            raise AssertionError("ch_names missing")
        idx = ch_names.index(self.target_channel)
        return np.log(np.var(X[:, idx, :], axis=-1) + 1e-12)

    def fit(self, X, y, ch_names=None, ch_pos=None, info=None):
        assert ch_names is not None and len(ch_names) == X.shape[1]
        assert ch_pos is not None and len(ch_pos) == X.shape[1]
        assert info is not None and len(info["ch_names"]) == X.shape[1]
        self.classes_ = np.unique(y)
        feat = self._feat(X, ch_names)
        self.means_ = np.array([feat[y == c].mean() for c in self.classes_])
        return self

    def decision_function(self, X, ch_names=None):
        if ch_names is None:
            raise AssertionError("decision_function did not receive ch_names")
        feat = self._feat(X, ch_names)
        midpoint = 0.5 * (self.means_[0] + self.means_[1])
        direction = 1.0 if self.means_[1] >= self.means_[0] else -1.0
        return self.flip * direction * (feat - midpoint)

    def predict(self, X, ch_names=None):
        return np.where(
            self.decision_function(X, ch_names=ch_names) >= 0.0,
            self.classes_[1],
            self.classes_[0],
        )


class _StrictTransformSensorCheck(TransformerMixin, BaseEstimator):
    """Passes X through unchanged while asserting full sensor metadata in fit & transform."""

    def fit(self, X, y=None, ch_names=None, ch_pos=None, info=None):
        assert ch_names is not None and len(ch_names) == X.shape[1]
        assert ch_pos is not None and len(ch_pos) == X.shape[1]
        assert info is not None and len(info["ch_names"]) == X.shape[1]
        return self

    def transform(self, X, ch_names=None):
        assert ch_names is not None and len(ch_names) == X.shape[1]
        return X

    def fit_transform(self, X, y=None, ch_names=None, ch_pos=None, info=None):
        return self.fit(X, y, ch_names=ch_names, ch_pos=ch_pos, info=info).transform(
            X, ch_names=ch_names
        )


@pytest.mark.parametrize(
    "n_events",
    [
        20,  # 5-fold CV -> 16 train trials == 16 channels (len(ch_names) == len(ch_pos))
        45,  # 5-fold CV -> 36 train trials == len(mne.Info)
    ],
)
def test_grid_search_inner_cv_predict_transform_and_matching_lengths(n_events, tmp_path):
    import pickle
    from pathlib import Path

    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline

    channels_16 = (
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
    )
    ds = _SignalOnChannelDataset(
        target_channel="C3",
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=n_events,
        duration=max(40, n_events * 3),
        channels=channels_16,
        seed=53,
    )
    with config_context(enable_metadata_routing=True):
        tr = (
            _StrictTransformSensorCheck()
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True)
        )
        clf = (
            _GridFlipClassifier(target_channel="C3")
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
    pipe = make_pipeline(tr, clf)

    save_dir = tmp_path / f"gs_{n_events}"
    evaluation = WithinSessionEvaluation(
        paradigm=FakeImageryParadigm(),
        datasets=[ds],
        n_splits=5,
        hdf5_path=str(save_dir),
        save_model=True,
        overwrite=True,
        random_state=53,
    )
    results = evaluation.process(
        {"gs": pipe}, param_grid={"gs": {"_gridflipclassifier__flip": [-1.0, 1.0]}}
    )
    assert len(results) == 1
    # Must select flip=+1.0 (not flip=-1.0 or NaN inner CV).
    assert results["score"].iloc[0] > 0.95

    saved_pkls = list(Path(save_dir).rglob("fitted_model_*.pkl"))
    assert saved_pkls
    with open(saved_pkls[0], "rb") as f:
        loaded = pickle.load(f)
    assert isinstance(loaded, GridSearchCV)
    assert isinstance(loaded.best_estimator_, Pipeline)
    assert loaded.best_params_ == {"_gridflipclassifier__flip": 1.0}
    assert loaded.param_grid == {"_gridflipclassifier__flip": [-1.0, 1.0]}
    assert loaded.cv_results_["params"] == [
        {"_gridflipclassifier__flip": -1.0},
        {"_gridflipclassifier__flip": 1.0},
    ]
    assert "param__gridflipclassifier__flip" in loaded.cv_results_
    assert np.all(np.isfinite(loaded.cv_results_["mean_test_score"]))


@pytest.mark.parametrize(
    "eval_cls",
    [
        WithinSessionEvaluation,
        CrossSessionEvaluation,
        CrossSubjectEvaluation,
        WithinSubjectEvaluation,
    ],
)
def test_direct_evaluate_routes_sensor_metadata_on_all_evaluations(eval_cls, tmp_path):
    ds = _SignalOnChannelDataset(
        target_channel="C3",
        event_list=("left_hand", "right_hand"),
        n_subjects=2,
        n_sessions=2,
        n_runs=1,
        n_events=20,
        duration=45,
        channels=("C3", "Cz", "C4"),
        seed=61,
    )
    paradigm = FakeImageryParadigm(channels=["C4", "C3"])
    pp = paradigm.make_process_pipelines(ds)[0]

    _SENSOR_CAPTURE.clear()
    with config_context(enable_metadata_routing=True):
        tr = (
            _RecordingSensorTransformer(
                expected_ch_names=("C4", "C3"), expect_montage=True, record=True
            )
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_transform_request(ch_names=True, ch_pos=True, info=True)
        )
        clf = (
            _GridFlipClassifier(target_channel="C3")
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
    pipe = make_pipeline(tr, LDA())

    evaluation = eval_cls(
        paradigm=paradigm,
        datasets=[ds],
        hdf5_path=str(tmp_path),
        overwrite=True,
        random_state=61,
    )
    rows = list(
        evaluation.evaluate(
            ds,
            {"sensor": pipe, "sensor_gs": clf},
            param_grid={"sensor_gs": {"flip": [-1.0, 1.0]}},
            process_pipeline=pp,
        )
    )
    assert rows
    gs_rows = [r for r in rows if r["pipeline"] == "sensor_gs"]
    assert gs_rows and all(r["score"] > 0.95 for r in gs_rows)
    assert {phase for phase, *_ in _SENSOR_CAPTURE} == {"fit", "transform"}


def test_unwrap_sensor_search_handles_readonly_best_params_property():
    from moabb.evaluations.utils import _SensorMetadataWrapper, _unwrap_sensor_search

    base_clf = LDA()
    fitted_inner = LDA()
    wrapper = _SensorMetadataWrapper(base_clf, {"ch_names": ("C3", "Cz", "C4")})
    wrapper.estimator_ = fitted_inner

    class _ReadOnlyBestParamsSearch:
        def __init__(self, estimator, best_estimator):
            self.estimator = estimator
            self.best_estimator_ = best_estimator

        @property
        def best_params_(self):
            return {"estimator__shrinkage": "auto"}

    search = _ReadOnlyBestParamsSearch(wrapper, wrapper)
    unwrapped = _unwrap_sensor_search(search, base_clf)
    assert unwrapped.best_estimator_ is fitted_inner
    assert unwrapped.estimator is base_clf
    assert unwrapped.best_params_ == {"estimator__shrinkage": "auto"}


@pytest.mark.parametrize(
    "mode", ["filter_bank", "postprocess", "cache_config", "return_raws"]
)
def test_same_channel_count_different_names_raises_across_fallback_paths(mode, tmp_path):
    from sklearn.preprocessing import FunctionTransformer

    from moabb.datasets.base import CacheConfig
    from moabb.datasets.compound_dataset import CompoundDataset

    ds_a = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=16,
        duration=35,
        channels=("C3", "Cz", "C4"),
        seed=11,
    )
    ds_b = FakeDataset(
        event_list=("left_hand", "right_hand"),
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        n_events=16,
        duration=35,
        channels=("F3", "Fz", "F4"),
        seed=12,
    )
    ds_b.code = "FakeDatasetFrontal"
    pool = CompoundDataset(
        [(ds_a, 1, None, None), (ds_b, 1, None, None)],
        code="SameCountDifferentNamesPool",
        interval=ds_a.interval,
    )

    with config_context(enable_metadata_routing=True):
        clf = _NamedChannelPowerClassifier(target_channel="C3").set_fit_request(
            ch_names=True
        )

    eval_kwargs = {
        "datasets": [pool],
        "hdf5_path": str(tmp_path / f"res_{mode}"),
        "overwrite": True,
        "random_state": 11,
    }
    postprocess_pipeline = None
    if mode == "filter_bank":
        paradigm = FilterBankMotorImagery(
            filters=[[8, 15], [16, 30]], events=["left_hand", "right_hand"]
        )
    elif mode == "postprocess":
        paradigm = FakeImageryParadigm()
        postprocess_pipeline = FunctionTransformer(lambda arr: arr)
    elif mode == "cache_config":
        paradigm = FakeImageryParadigm()
        eval_kwargs["cache_config"] = CacheConfig(
            use=True, save_array=True, path=str(tmp_path / "bids_cache")
        )
    else:  # return_raws
        paradigm = FakeImageryParadigm()
        eval_kwargs["return_raws"] = True

    evaluation = CrossSubjectEvaluation(paradigm=paradigm, **eval_kwargs)
    with pytest.raises(
        ValueError, match="Sensor metadata routing requires a consistent channel set"
    ):
        evaluation.process({"het": clf}, postprocess_pipeline=postprocess_pipeline)


@pytest.mark.parametrize(
    "eval_cls,direct_evaluate,with_ea",
    [
        (CrossSubjectEvaluation, False, True),
        (CrossSessionEvaluation, True, False),
        (WithinSessionEvaluation, True, False),
    ],
)
def test_sensor_metadata_with_group_inner_cv_and_euclidean_alignment(
    eval_cls, direct_evaluate, with_ea, tmp_path
):
    from sklearn.base import clone
    from sklearn.model_selection import BaseCrossValidator, GroupKFold

    from moabb.datasets.preprocessing import EuclideanAlignment

    class _SpyGroupCV(BaseCrossValidator):
        __metadata_request__split = {"groups": True}

        def __init__(self, base_cv, records):
            self.base_cv, self.records = base_cv, records

        def __deepcopy__(self, memo):
            return type(self)(clone(self.base_cv, safe=False), self.records)

        def get_n_splits(self, X=None, y=None, groups=None):
            return self.base_cv.get_n_splits(X, y, groups)

        def split(self, X, y=None, groups=None):
            assert groups is not None
            g = np.asarray(groups)
            for tr, va in self.base_cv.split(X, y, groups=g):
                self.records.append((set(g[tr].tolist()), set(g[va].tolist())))
                yield tr, va

    n_subjects = 3 if eval_cls is CrossSubjectEvaluation else 1
    n_sessions = 3 if eval_cls is CrossSessionEvaluation else 1
    n_runs = 2
    ds = _SignalOnChannelDataset(
        target_channel="C3",
        event_list=("left_hand", "right_hand"),
        n_subjects=n_subjects,
        n_sessions=n_sessions,
        n_runs=n_runs,
        n_events=16,
        duration=40,
        channels=("C3", "Cz", "C4"),
        seed=71,
    )
    paradigm = FakeImageryParadigm()
    with config_context(enable_metadata_routing=True):
        clf = (
            _GridFlipClassifier(target_channel="C3")
            .set_fit_request(ch_names=True, ch_pos=True, info=True)
            .set_predict_request(ch_names=True)
            .set_decision_function_request(ch_names=True)
        )
        if with_ea:
            ea = EuclideanAlignment().set_fit_request(
                subjects=True, X_target_unlabeled=True
            )
            pipe = make_pipeline(ea, clf)
            grid_key = "_gridflipclassifier__flip"
        else:
            pipe = clf
            grid_key = "flip"

    records = []
    eval_kwargs = {
        "paradigm": paradigm,
        "datasets": [ds],
        "inner_cv": _SpyGroupCV(GroupKFold(2), records),
        "hdf5_path": str(tmp_path),
        "overwrite": True,
        "random_state": 71,
    }
    if with_ea:
        eval_kwargs["cv_kwargs"] = {"calibration_size": 0.3}

    evaluation = eval_cls(**eval_kwargs)
    pipes = {"gs": pipe, "plain": clone(pipe)}
    param_grid = {"gs": {grid_key: [-1.0, 1.0]}}
    if direct_evaluate:
        pp = paradigm.make_process_pipelines(ds)[0]
        rows = list(
            evaluation.evaluate(ds, pipes, param_grid=param_grid, process_pipeline=pp)
        )
        gs_scores = [r["score"] for r in rows if r["pipeline"] == "gs"]
    else:
        res = evaluation.process(pipes, param_grid=param_grid)
        gs_scores = res.loc[res["pipeline"] == "gs", "score"].tolist()

    assert records and all(tr.isdisjoint(va) for tr, va in records)
    assert gs_scores and all(s > 0.9 for s in gs_scores)
