import logging
import shutil
import tempfile
import unittest
from math import ceil

import mne
import numpy as np
import pandas as pd
import pytest
from mne import BaseEpochs
from mne.io import BaseRaw

from moabb.datasets import BNCI2014_001
from moabb.datasets.base import LocalBIDSDataset
from moabb.datasets.fake import FakeDataset
from moabb.datasets.preprocessing import (
    _REST_LABEL,
    RawToEvents,
    _generate_sliding_window_events,
)
from moabb.paradigms import (
    CVEP,
    P300,
    SSVEP,
    BaseCVEP,
    BaseMotorImagery,
    BaseP300,
    BaseSSVEP,
    CognitiveTask,
    FakeCognitiveParadigm,
    FakeCVEPParadigm,
    FilterBankCVEP,
    FilterBankFixedIntervalWindowsProcessing,
    FilterBankLeftRightImagery,
    FilterBankMotorImagery,
    FilterBankSSVEP,
    FixedIntervalWindowsProcessing,
    LeftRightImagery,
    MotorImagery,
    RestingStateToP300Adapter,
)


log = logging.getLogger(__name__)
log.setLevel(logging.ERROR)


class SimpleMotorImagery(BaseMotorImagery):  # Needed to assess BaseImagery
    def used_events(self, dataset):
        return dataset.event_id


class TestMotorImagery(unittest.TestCase):
    def test_paradigm_interval(self):
        paradigm = SimpleMotorImagery()
        for use_annotations in [True, False]:
            dataset = FakeDataset(
                paradigm="imagery", annotations=use_annotations, seed=12
            )
            dataset.interval = (0, 4)
            # checking that the random data generation is consistent for the same interval
            X1, _, _ = paradigm.get_data(dataset, subjects=[1])
            X2, _, _ = paradigm.get_data(dataset, subjects=[1])
            np.testing.assert_array_equal(X1, X2)

            dataset.interval = (1, 5)
            # checking that changing the interval changes the data selected
            X3, _, _ = paradigm.get_data(dataset, subjects=[1])
            assert not np.array_equal(X1, X3)

    def test_BaseImagery_paradigm(self):
        paradigm = SimpleMotorImagery()
        dataset = FakeDataset(paradigm="imagery")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # we should have all the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D Array
        assert len(X.shape) == 3
        # labels must contain 3 values
        assert len(np.unique(labels)) == 3
        # metadata must have subjets, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # we should have only one subject in the metadata
        assert np.unique(metadata.subject) == 1
        # we should have two sessions in the metadata
        assert len(np.unique(metadata.session)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)
        # should return raws
        raws, _, _ = paradigm.get_data(dataset, subjects=[1], return_raws=True)
        for raw in raws:
            assert isinstance(raw, BaseRaw)
        # should raise error
        with pytest.raises(ValueError):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True, return_raws=True)

    def test_BaseImagery_channel_order(self):
        """Test if paradigm return correct channel order, see issue #227."""
        datasetA = FakeDataset(paradigm="imagery", channels=["C3", "Cz", "C4"])
        datasetB = FakeDataset(paradigm="imagery", channels=["Cz", "C4", "C3"])
        paradigm = SimpleMotorImagery(channels=["C4", "C3", "Cz"])

        ep1, _, _ = paradigm.get_data(datasetA, subjects=[1], return_epochs=True)
        ep2, _, _ = paradigm.get_data(datasetB, subjects=[1], return_epochs=True)
        assert ep1.info["ch_names"] == ep2.info["ch_names"]

    def test_MotorImagery_is_valid_without_n_classes(self):
        paradigm = MotorImagery(events=["left_hand", "right_hand"])
        for events, valid in [
            (["left_hand", "right_hand"], True),
            (["right_hand", "feet"], True),
            (["feet", "tongue"], False),
        ]:
            dataset = FakeDataset(paradigm="imagery", event_list=events)
            assert paradigm.is_valid(dataset) is valid

    def test_motor_imagery_events_without_n_classes(self):
        dataset = FakeDataset(
            paradigm="imagery", event_list=["left_hand", "right_hand", "feet"]
        )
        paradigm = MotorImagery(events=["left_hand", "right_hand"])
        _, labels, _ = paradigm.get_data(dataset, subjects=[1])
        assert set(labels) == {"left_hand", "right_hand"}

    def test_motor_imagery_n_classes_follows_each_dataset(self):
        three = FakeDataset(
            paradigm="imagery", event_list=["left_hand", "right_hand", "feet"]
        )
        two = FakeDataset(paradigm="imagery", event_list=["left_hand", "right_hand"])
        for first, second, scoring in [(three, two, "roc_auc"), (two, three, "accuracy")]:
            paradigm = MotorImagery()
            for dataset in (first, second):
                assert paradigm.is_valid(dataset)
                _, labels, _ = paradigm.get_data(dataset, subjects=[1])
                assert len(set(labels)) == len(dataset.event_id)
            assert paradigm.scoring == scoring

    def test_BaseImagery_tmintmax(self):
        with pytest.raises(ValueError):
            SimpleMotorImagery(tmin=1, tmax=0)

    def test_BaseImagery_overlap_stride(self):
        dataset = FakeDataset(
            paradigm="imagery", n_sessions=1, n_runs=1, n_events=12, duration=60, seed=42
        )
        raw = dataset._get_single_subject_data(1)["0"]["0"]

        baseline = SimpleMotorImagery(tmin=0.0, tmax=2.0)
        overlap = SimpleMotorImagery(tmin=0.0, tmax=2.0, overlap=50)

        events_baseline = baseline._get_events_pipeline(dataset).transform(raw)
        events_overlap = overlap._get_events_pipeline(dataset).transform(raw)

        assert len(events_overlap) > len(events_baseline)
        assert events_overlap[0, 0] == events_baseline[0, 0]

        stride = int(round((2.0 - 0.0) * raw.info["sfreq"] * (1.0 - 0.5)))
        diffs = np.diff(events_overlap[:, 0])
        assert len(diffs) > 0
        assert np.all(diffs >= stride)
        assert np.all(diffs % stride == 0)

    def test_BaseImagery_overlap_majority_vote(self):
        events = np.array([[0, 0, 1], [10, 0, 2], [20, 0, 1]], dtype="int32")
        interval = (0.0, 10.0)
        sliding = _generate_sliding_window_events(
            events, window_length=8.0, overlap=50.0, sfreq=1.0, interval=interval
        )
        # Rest events are inserted between trials. Cross-boundary windows
        # get majority-vote labels instead of being dropped.
        np.testing.assert_array_equal(sliding[:, 0], np.array([0, 4, 8, 12, 16, 20, 24]))
        np.testing.assert_array_equal(sliding[:, 2], np.array([1, 1, 2, 2, 2, 1, 1]))
        assert np.all(sliding[:, 1] == 0)

    def test_BaseImagery_overlap_produces_more_epochs(self):
        dataset = FakeDataset(
            paradigm="imagery", n_sessions=1, n_runs=1, n_events=12, duration=60, seed=42
        )
        paradigm_no_overlap = SimpleMotorImagery(tmin=0.0, tmax=2.0)
        paradigm_overlap = SimpleMotorImagery(tmin=0.0, tmax=2.0, overlap=50)

        X_no, _, _ = paradigm_no_overlap.get_data(dataset, subjects=[1])
        X_ov, labels, metadata = paradigm_overlap.get_data(dataset, subjects=[1])

        assert len(X_ov) > len(X_no)
        assert len(labels) == len(X_ov)
        assert len(metadata) == len(X_ov)

    def test_BaseImagery_overlap_annotations_only(self):
        dataset = FakeDataset(
            paradigm="imagery",
            n_sessions=1,
            n_runs=1,
            n_events=12,
            duration=60,
            seed=42,
            stim=False,
            annotations=True,
        )
        paradigm = SimpleMotorImagery(tmin=0.0, tmax=2.0, overlap=50)
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        assert len(X) == len(labels)
        assert len(metadata) == len(labels)
        assert len(labels) > 0

    def test_BaseImagery_invalid_overlap(self):
        with pytest.raises(ValueError, match="overlap must be in \\[0, 100\\)"):
            SimpleMotorImagery(overlap=-1)
        with pytest.raises(ValueError, match="overlap must be in \\[0, 100\\)"):
            SimpleMotorImagery(overlap=100)

    def test_rest_label_no_collision_with_event_code_zero(self):
        """Verify _REST_LABEL does not collide with event code 0."""
        # Use events where code 0 is a real task class
        events = np.array(
            [
                [0, 0, 0],  # task class with code 0
                [20, 0, 1],
            ],
            dtype="int32",
        )
        interval = (0.0, 10.0)
        sliding = _generate_sliding_window_events(
            events, window_length=8.0, overlap=50.0, sfreq=1.0, interval=interval
        )
        # Rest windows should get _REST_LABEL (-1), not 0
        assert _REST_LABEL == -1
        # Code 0 task events must be preserved (not confused with rest)
        task_0_windows = sliding[sliding[:, 2] == 0]
        assert len(task_0_windows) > 0
        # Rest-labeled windows should have label -1
        rest_windows = sliding[sliding[:, 2] == _REST_LABEL]
        assert len(rest_windows) > 0

    def test_RawToEvents_overlap_without_window_length(self):
        """Verify ValueError when overlap given without window_length."""
        with pytest.raises(
            ValueError, match="window_length must be provided when overlap is set"
        ):
            RawToEvents(
                event_id={"left_hand": 1, "right_hand": 2},
                interval=(0.0, 4.0),
                overlap=50.0,
            )

    def test_RawToEvents_overlap_range_validation(self):
        """Verify RawToEvents rejects invalid overlap values."""
        event_id = {"left_hand": 1, "right_hand": 2}
        interval = (0.0, 4.0)

        with pytest.raises(ValueError, match="overlap must be in \\[0, 100\\)"):
            RawToEvents(
                event_id=event_id, interval=interval, overlap=-1, window_length=2.0
            )
        with pytest.raises(ValueError, match="overlap must be in \\[0, 100\\)"):
            RawToEvents(
                event_id=event_id, interval=interval, overlap=100, window_length=2.0
            )
        with pytest.raises(TypeError, match="overlap must be a number"):
            RawToEvents(
                event_id=event_id, interval=interval, overlap="fifty", window_length=2.0
            )

    def test_sliding_window_negative_tmin_pre_cue_rest(self):
        """Verify pre-cue samples are counted as rest when tmin is negative."""
        # With tmin=-1 and interval=(0, 10), epoch_offset = -1 + 0 = -1
        # so vote_start = onset + (-1) falls before the first transition.
        events = np.array([[10, 0, 1], [30, 0, 2]], dtype="int32")
        interval = (0.0, 10.0)
        sfreq = 1.0
        window_length = 10.0
        overlap = 50.0

        sliding = _generate_sliding_window_events(
            events, window_length, overlap, sfreq, interval, tmin=-1.0
        )

        # The first window starts at the first onset (10). Its vote window
        # is [10 + (-1), 10 + (-1) + 10] = [9, 19]. Sample 9 is before
        # the first transition at 10, so it should be counted as rest.
        assert len(sliding) > 0
        # The pre-cue rest sample should influence the majority vote
        first_window = sliding[sliding[:, 0] == sliding[0, 0]]
        assert len(first_window) == 1

    def test_sliding_window_single_event(self):
        """Verify sliding window produces events from a single trial."""
        events = np.array([[0, 0, 1]], dtype="int32")
        interval = (0.0, 10.0)
        sliding = _generate_sliding_window_events(
            events, window_length=4.0, overlap=50.0, sfreq=1.0, interval=interval
        )
        # Should produce windows from the single trial
        assert len(sliding) > 0
        # At least some windows should have the task label
        task_windows = sliding[sliding[:, 2] == 1]
        assert len(task_windows) > 0

    def test_sliding_window_nonzero_interval_start(self):
        """Verify labels are correct when interval[0] != 0."""
        # Simulate a dataset like BNCI2014-001 with interval=(2, 6)
        # Cue at sample 0, task starts at sample 2, task ends at sample 6
        events = np.array([[0, 0, 1], [20, 0, 2]], dtype="int32")
        interval = (2.0, 6.0)
        sfreq = 1.0
        window_length = 4.0
        overlap = 50.0

        # With tmin=0 and interval[0]=2, the epoch offset is 2 samples
        sliding = _generate_sliding_window_events(
            events, window_length, overlap, sfreq, interval, tmin=0.0
        )

        # The task segments should be at [cue+2, cue+6]:
        # Trial 1: [2, 6], Trial 2: [22, 26]
        # Windows whose voting region [onset+2, onset+2+4] falls within
        # task segments should get task labels
        assert len(sliding) > 0

        # A window starting at the cue onset (0) votes over [2, 6] which
        # is entirely task 1 → should be labeled 1
        first_window = sliding[sliding[:, 0] == 0]
        if len(first_window) > 0:
            assert first_window[0, 2] == 1

    def test_BaseImagery_filters(self):
        # can work with filter bank
        paradigm = SimpleMotorImagery(filters=[[7, 12], [12, 24]])
        dataset = FakeDataset(paradigm="imagery")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D Array
        assert len(X.shape) == 4
        assert X.shape[-1] == 2
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    def test_baseImagery_wrongevent(self):
        # test process_raw return empty list if raw does not contain any
        # selected event. certain runs in dataset are event specific.
        paradigm = SimpleMotorImagery(filters=[[7, 12], [12, 24]])
        dataset = FakeDataset(paradigm="imagery")
        epochs_pipeline = paradigm._get_epochs_pipeline(
            return_epochs=True, return_raws=False, dataset=dataset
        )
        # no stim channel after loading cache
        raw = dataset.get_data([1], cache_config={"use": False, "save_raw": False})[1][
            "0"
        ]["0"]
        raw.load_data()
        assert "stim" == raw.ch_names[-1]
        # add something on the event channel
        raw._data[-1] *= 10
        with pytest.raises(ValueError, match="No events found"):
            epochs_pipeline.transform(raw)
        # zeros it out
        raw._data[-1] *= 0
        with pytest.raises(ValueError, match="No events found"):
            epochs_pipeline.transform(raw)

    def test_BaseImagery_noevent(self):
        # Assert error if events from paradigm and dataset dont overlap
        paradigm = SimpleMotorImagery(events=["left_hand", "right_hand"])
        dataset = FakeDataset(paradigm="imagery")
        with pytest.raises(AssertionError):
            paradigm.get_data(dataset)

    def test_BaseImagery_droppedevent(self):
        dataset = FakeDataset(paradigm="imagery")
        tmax = dataset.interval[1]
        # with regular windows, all epochs should be valid:
        paradigm1 = SimpleMotorImagery(tmax=tmax)
        # with large windows, some epochs will have to be dropped:
        paradigm2 = SimpleMotorImagery(tmax=10 * tmax)
        # with epochs:
        epochs1, labels1, metadata1 = paradigm1.get_data(dataset, return_epochs=True)
        epochs2, labels2, metadata2 = paradigm2.get_data(dataset, return_epochs=True)
        assert len(epochs1) == len(labels1), len(metadata1)
        assert len(epochs2) == len(labels2), len(metadata2)
        assert len(epochs1) > len(epochs2)
        # with np.array:
        X1, labels1, metadata1 = paradigm1.get_data(dataset)
        X2, labels2, metadata2 = paradigm2.get_data(dataset)
        assert len(X1) == len(labels1), len(metadata1)
        assert len(X2) == len(labels2), len(metadata2)
        assert len(X1) > len(X2)

    def test_BaseImagery_epochsmetadata(self):
        dataset = FakeDataset(paradigm="imagery")
        paradigm = SimpleMotorImagery()
        epochs, _, metadata = paradigm.get_data(dataset, return_epochs=True)
        # does not work with multiple filters:
        assert metadata.equals(epochs.metadata)

    def test_BaseImagery_cache(self):
        tempdir = tempfile.mkdtemp()
        dataset = FakeDataset(paradigm="imagery", n_sessions=1, n_runs=1)
        paradigm = SimpleMotorImagery()
        # We save the full cache (raws, epochs, arrays):
        from moabb import set_log_level

        set_log_level("INFO")
        with self.assertLogs(logger="moabb.datasets.bids_interface", level="INFO") as cm:
            _ = paradigm.get_data(
                dataset,
                subjects=[1],
                cache_config={
                    "use": True,
                    "path": tempdir,
                    "save_raw": True,
                    "save_epochs": True,
                    "save_array": True,
                    "overwrite_raw": False,
                    "overwrite_epochs": False,
                    "overwrite_array": False,
                },
            )
        print("\n".join(cm.output))
        expected = [
            "Attempting to retrieve cache .* suffix-array",
            "No cache found at",
            "Attempting to retrieve cache .* suffix-epo",
            "No cache found at",
            "Attempting to retrieve cache .* suffix-eeg",  # raw_pipeline
            "No cache found at",
            "Attempting to retrieve cache .* suffix-eeg",
            # SetRawAnnotations pipeline
            "No cache found at",
            "Starting caching .* suffix-eeg",
            "Finished caching .* suffix-eeg",
            "Starting caching .* suffix-epo",
            "Finished caching .* suffix-epo",
            "Starting caching .* suffix-array",
            "Finished caching .* suffix-array",
        ]
        assert len(expected) == len(cm.output)
        for i, regex in enumerate(expected):
            self.assertRegex(cm.output[i], regex)

        # Test loading the array cache:
        with self.assertLogs(logger="moabb.datasets.bids_interface", level="INFO") as cm:
            _ = paradigm.get_data(
                dataset,
                subjects=[1],
                cache_config={
                    "use": True,
                    "path": tempdir,
                    "save_raw": False,
                    "save_epochs": False,
                    "save_array": False,
                    "overwrite_raw": False,
                    "overwrite_epochs": False,
                    "overwrite_array": False,
                },
            )
        print("\n".join(cm.output))
        expected = [
            "Attempting to retrieve cache .* suffix-array",
            "Finished reading cache .* suffix-array",
        ]
        assert len(expected) == len(cm.output)
        for i, regex in enumerate(expected):
            self.assertRegex(cm.output[i], regex)

        # Test loading the epochs cache:
        with self.assertLogs(logger="moabb.datasets.bids_interface", level="INFO") as cm:
            _ = paradigm.get_data(
                dataset,
                subjects=[1],
                cache_config={
                    "use": True,
                    "path": tempdir,
                    "save_raw": False,
                    "save_epochs": False,
                    "save_array": False,
                    "overwrite_raw": False,
                    "overwrite_epochs": False,
                    "overwrite_array": True,
                },
            )
        print("\n".join(cm.output))
        expected = [
            "Starting erasing cache .* suffix-array",
            "Finished erasing cache .* suffix-array",
            "Attempting to retrieve cache .* suffix-epo",
            "Finished reading cache .* suffix-epo",
        ]
        assert len(expected) == len(cm.output)
        for i, regex in enumerate(expected):
            self.assertRegex(cm.output[i], regex)

        # Test loading the raw cache:
        with self.assertLogs(logger="moabb.datasets.bids_interface", level="INFO") as cm:
            _ = paradigm.get_data(
                dataset,
                subjects=[1],
                cache_config={
                    "use": True,
                    "path": tempdir,
                    "save_raw": False,
                    "save_epochs": False,
                    "save_array": False,
                    "overwrite_raw": False,
                    "overwrite_epochs": True,
                    "overwrite_array": False,
                },
            )
        print("\n".join(cm.output))
        expected = [
            "Attempting to retrieve cache .* suffix-array",
            "No cache found at",
            "Starting erasing cache .* suffix-epo",
            "Finished erasing cache .* suffix-epo",
            "Attempting to retrieve cache .* suffix-eeg",
            "Finished reading cache .* suffix-eeg",
        ]
        assert len(expected) == len(cm.output)
        for i, regex in enumerate(expected):
            self.assertRegex(cm.output[i], regex)
        shutil.rmtree(tempdir)

    def test_LeftRightImagery_paradigm(self):
        # with a good dataset
        paradigm = LeftRightImagery()
        dataset = FakeDataset(event_list=["left_hand", "right_hand"], paradigm="imagery")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        assert len(np.unique(labels)) == 2
        assert list(np.unique(labels)) == ["left_hand", "right_hand"]
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)

    def test_LeftRightImagery_noevent(self):
        # we can't pass event to this class
        with pytest.raises(ValueError):
            LeftRightImagery(events=["a"])

    def test_LeftRightImagery_badevents(self):
        paradigm = LeftRightImagery()
        # does not accept dataset with bad event
        dataset = FakeDataset(paradigm="imagery")
        with pytest.raises(AssertionError):
            paradigm.get_data(dataset)

    def test_FilterBankMotorImagery_paradigm(self):
        # can work with filter bank
        paradigm = FilterBankMotorImagery()
        dataset = FakeDataset(paradigm="imagery")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D Array
        assert len(X.shape) == 4
        assert X.shape[-1] == 6
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    def test_FilterBankMotorImagery_moreclassesthanevent(self):
        with pytest.raises(ValueError):
            FilterBankMotorImagery(n_classes=3, events=["hands", "feet"])

    def test_MotorImagery_used_events_respects_n_classes(self):
        # FakeDataset(paradigm="imagery") has 3 events by default; with
        # events=None, used_events must stop at n_classes like its
        # FilterBankMotorImagery sibling does, not collect every event.
        dataset = FakeDataset(paradigm="imagery")
        paradigm = MotorImagery(n_classes=2, events=None)
        used = paradigm.used_events(dataset)
        assert len(used) == 2, used

        fb_paradigm = FilterBankMotorImagery(n_classes=2, events=None)
        fb_used = fb_paradigm.used_events(dataset)
        assert used == fb_used, (used, fb_used)

        # n_classes filled in from a first 2-class dataset must not cut a
        # later 3-class dataset down to 2 events.
        auto = MotorImagery()
        auto.used_events(FakeDataset(["a", "b"], paradigm="imagery"))
        assert len(auto.used_events(dataset)) == 3

    def test_FilterBankLeftRightImagery_paradigm(self):
        # can work with filter bank
        paradigm = FilterBankLeftRightImagery()
        dataset = FakeDataset(event_list=["left_hand", "right_hand"], paradigm="imagery")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D Array
        assert len(X.shape) == 4
        assert X.shape[-1] == 6
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)


class SimpleP300(BaseP300):  # Needed to assess BaseP300
    def used_events(self, dataset):
        return dataset.event_id


class TestP300:
    def test_match_all(self):
        # Note: the match all property is implemented in the base paradigm.
        # Thus, although it is located in the P300 section, this test stands for all paradigms.
        paradigm = SimpleP300()
        dataset1 = FakeDataset(
            paradigm="p300",
            event_list=["Target", "NonTarget"],
            channels=["C3", "Cz", "Fz"],
            sfreq=64,
        )
        dataset2 = FakeDataset(
            paradigm="p300",
            event_list=["Target", "NonTarget"],
            channels=["C3", "C4", "Cz"],
            sfreq=256,
        )
        dataset3 = FakeDataset(
            paradigm="p300",
            event_list=["Target", "NonTarget"],
            channels=["C3", "Cz", "Fz", "C4"],
            sfreq=512,
        )
        shift = -0.5

        paradigm.match_all(
            [dataset1, dataset2, dataset3], shift=shift, channel_merge_strategy="union"
        )
        # match_all should returns the smallest frequency minus 0.5.
        # See comment inside the match_all method
        assert paradigm.resample == 64 + shift
        assert paradigm.channels.sort() == ["C3", "Cz", "Fz", "C4"].sort()
        assert paradigm.interpolate_missing_channels
        X, _, _ = paradigm.get_data(dataset1, subjects=[1])
        n_channels, _ = X[0].shape
        assert n_channels == 4

        paradigm.match_all(
            [dataset1, dataset2, dataset3],
            shift=shift,
            channel_merge_strategy="intersect",
        )
        assert paradigm.resample == 64 + shift
        assert paradigm.channels.sort() == ["C3", "Cz"].sort()
        assert not paradigm.interpolate_missing_channels
        X, _, _ = paradigm.get_data(dataset1, subjects=[1])
        n_channels, _ = X[0].shape
        assert n_channels == 2

    def test_BaseP300_paradigm(self):
        paradigm = SimpleP300()
        dataset = FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # we should have all the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D Array
        assert len(X.shape) == 3
        # labels must contain 2 values (Target/NonTarget)
        assert len(np.unique(labels)) == 2
        # metadata must have subjets, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # we should have only one subject in the metadata
        assert np.unique(metadata.subject) == 1
        # we should have two sessions in the metadata
        assert len(np.unique(metadata.session)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)
        # should return raws
        raws, _, _ = paradigm.get_data(dataset, subjects=[1], return_raws=True)
        for raw in raws:
            assert isinstance(raw, BaseRaw)
        # should raise error
        with pytest.raises(ValueError):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True, return_raws=True)

    def test_BaseP300_channel_order(self):
        """Test if paradigm return correct channel order, see issue #227."""
        datasetA = FakeDataset(
            paradigm="p300",
            channels=["C3", "Cz", "C4"],
            event_list=["Target", "NonTarget"],
        )
        datasetB = FakeDataset(
            paradigm="p300",
            channels=["Cz", "C4", "C3"],
            event_list=["Target", "NonTarget"],
        )
        paradigm = SimpleP300(channels=["C4", "C3", "Cz"])

        ep1, _, _ = paradigm.get_data(datasetA, subjects=[1], return_epochs=True)
        ep2, _, _ = paradigm.get_data(datasetB, subjects=[1], return_epochs=True)
        assert ep1.info["ch_names"] == ep2.info["ch_names"]

    def test_BaseP300_tmintmax(self):
        with pytest.raises(ValueError):
            SimpleP300(tmin=1, tmax=0)

    def test_BaseP300_filters(self):
        # can work with filter bank
        paradigm = SimpleP300(filters=[[1, 12], [12, 24]])
        dataset = FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D Array
        assert len(X.shape) == 4
        assert X.shape[-1] == 2
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    def test_BaseP300_wrongevent(self):
        # test process_raw return empty list if raw does not contain any
        # selected event. certain runs in dataset are event specific.
        paradigm = SimpleP300(filters=[[1, 12], [12, 24]])
        dataset = FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        epochs_pipeline = paradigm._get_epochs_pipeline(
            return_epochs=True, return_raws=False, dataset=dataset
        )
        # no stim channel after loading cache
        raw = dataset.get_data([1], cache_config={"use": False, "save_raw": False})[1][
            "0"
        ]["0"]
        raw.load_data()
        assert "stim" == raw.ch_names[-1]
        # add something on the event channel
        raw._data[-1] *= 10
        with pytest.raises(ValueError, match="No events found"):
            epochs_pipeline.transform(raw)
        # zeros it out
        raw._data[-1] *= 0
        with pytest.raises(ValueError, match="No events found"):
            epochs_pipeline.transform(raw)

    def test_BaseP300_droppedevent(self):
        dataset = FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        tmax = dataset.interval[1]
        # with regular windows, all epochs should be valid:
        paradigm1 = SimpleP300(tmax=tmax)
        # with large windows, some epochs will have to be dropped:
        paradigm2 = SimpleP300(tmax=10 * tmax)
        # with epochs:
        epochs1, labels1, metadata1 = paradigm1.get_data(dataset, return_epochs=True)
        epochs2, labels2, metadata2 = paradigm2.get_data(dataset, return_epochs=True)
        assert len(epochs1) == len(labels1), len(metadata1)
        assert len(epochs2) == len(labels2), len(metadata2)
        assert len(epochs1) > len(epochs2)
        # with np.array:
        X1, labels1, metadata1 = paradigm1.get_data(dataset)
        X2, labels2, metadata2 = paradigm2.get_data(dataset)
        assert len(X1) == len(labels1), len(metadata1)
        assert len(X2) == len(labels2), len(metadata2)
        assert len(X1) > len(X2)

    def test_BaseP300_epochsmetadata(self):
        dataset = FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        paradigm = SimpleP300()
        epochs, _, metadata = paradigm.get_data(dataset, return_epochs=True)
        # does not work with multiple filters:
        assert metadata.equals(epochs.metadata)

    def test_P300_wrongevent(self):
        # does not accept dataset with bad event
        paradigm = P300()
        dataset = FakeDataset(paradigm="p300")
        with pytest.raises(AssertionError):
            paradigm.get_data(dataset)

    def test_P300_paradigm(self):
        # with a good dataset
        paradigm = P300()
        dataset = FakeDataset(event_list=["Target", "NonTarget"], paradigm="p300")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])
        assert len(np.unique(labels)) == 2
        assert list(np.unique(labels)) == sorted(["Target", "NonTarget"])
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)


class TestCognitiveTask:
    def test_is_valid(self):
        paradigm = CognitiveTask(events=["horizontal", "vertical"], n_classes=2)
        events = ["horizontal", "vertical", "turning"]
        assert paradigm.is_valid(FakeDataset(paradigm="cognitive", event_list=events))
        # existing imagery tag stays valid (e.g. Wang2026Handwriting)
        assert paradigm.is_valid(FakeDataset(paradigm="imagery", event_list=events))
        assert not paradigm.is_valid(
            FakeDataset(paradigm="p300", event_list=["Target", "NonTarget"])
        )

    def test_used_events_n_classes(self):
        paradigm = CognitiveTask(
            events=["horizontal", "vertical", "turning"], n_classes=2
        )
        dataset = FakeDataset(
            paradigm="cognitive", event_list=["horizontal", "vertical", "turning"]
        )
        assert list(paradigm.used_events(dataset)) == ["horizontal", "vertical"]
        with pytest.raises(ValueError, match="did not have enough"):
            CognitiveTask(events=["horizontal", "missing"], n_classes=2).used_events(
                dataset
            )

    def test_paradigm_get_data(self):
        paradigm = CognitiveTask(n_classes=3)
        dataset = FakeDataset(paradigm="cognitive")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])
        assert len(X) == len(labels) == len(metadata)
        assert len(X.shape) == 3
        assert len(np.unique(labels)) == 3
        assert "subject" in metadata.columns
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)

    def test_scoring(self):
        assert CognitiveTask(n_classes=2).scoring == "roc_auc"
        assert CognitiveTask(n_classes=5).scoring == "accuracy"

    def test_fake_paradigm(self):
        paradigm = FakeCognitiveParadigm()
        assert len(paradigm.datasets) == 1
        assert paradigm.is_valid(FakeDataset(paradigm="cognitive"))
        assert paradigm.is_valid(FakeDataset(paradigm="imagery"))


class TestRestingState:
    def test_RestingState_paradigm(self):
        event_list = ["Open", "Close"]
        paradigm = RestingStateToP300Adapter(events=event_list)
        dataset = FakeDataset(paradigm="rstate", event_list=event_list)
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # we should have all the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D Array
        assert len(X.shape) == 3
        # labels must contain 2 values (Open/Close)
        assert len(np.unique(labels)) == 2
        # metadata must have subjets, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # we should have only one subject in the metadata
        assert np.unique(metadata.subject) == 1
        # we should have two sessions in the metadata
        assert len(np.unique(metadata.session)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)
        # should return raws
        raws, _, _ = paradigm.get_data(dataset, subjects=[1], return_raws=True)
        for raw in raws:
            assert isinstance(raw, BaseRaw)
        # should raise error
        with pytest.raises(ValueError):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True, return_raws=True)

    def test_RestingState_default_values(self):
        paradigm = RestingStateToP300Adapter()
        # gh-1143: events=None must mean "all of the dataset's events"
        dataset = FakeDataset(paradigm="rstate", event_list=["Open", "Close"])
        assert paradigm.used_events(dataset) == dataset.event_id
        assert paradigm.tmin == 10
        assert paradigm.tmax == 50
        assert paradigm.fmin == 1
        assert paradigm.fmax == 35
        assert paradigm.resample == 128


class TestSSVEP:
    def test_BaseSSVEP_paradigm(self):
        paradigm = BaseSSVEP(n_classes=None)
        dataset = FakeDataset(paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # Verify that they have the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D array
        assert len(X.shape) == 3
        # labels must contain 3 values
        assert len(np.unique(labels)) == 3
        # metadata must have subjets, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # Only one subject in the metadata
        assert np.unique(metadata.subject) == 1
        # we should have two sessions in the metadata, n_classes = 2 as default
        assert len(np.unique(metadata.session)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)
        # should return raws
        raws, _, _ = paradigm.get_data(dataset, subjects=[1], return_raws=True)
        for raw in raws:
            assert isinstance(raw, BaseRaw)
        # should raise error
        with pytest.raises(ValueError):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True, return_raws=True)

    def test_BaseSSVEP_channel_order(self):
        """Test if paradigm return correct channel order, see issue #227."""
        datasetA = FakeDataset(paradigm="ssvep", channels=["C3", "Cz", "C4"])
        datasetB = FakeDataset(paradigm="ssvep", channels=["Cz", "C4", "C3"])
        paradigm = BaseSSVEP(channels=["C4", "C3", "Cz"])

        ep1, _, _ = paradigm.get_data(datasetA, subjects=[1], return_epochs=True)
        ep2, _, _ = paradigm.get_data(datasetB, subjects=[1], return_epochs=True)
        assert ep1.info["ch_names"] == ep2.info["ch_names"]

    def test_baseSSVEP_tmintmax(self):
        # Verify that tmin < tmax
        with pytest.raises(ValueError):
            BaseSSVEP(tmin=1, tmax=0)

    def test_BaseSSVEP_filters(self):
        # Accept filters
        paradigm = BaseSSVEP(filters=[(10.5, 11.5), (12.5, 13.5)])
        dataset = FakeDataset(paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D array
        assert len(X.shape) == 4
        # Last dim should be 2 as the number of filters
        assert X.shape[-1] == 2
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    def test_BaseSSVEP_nclasses_default(self):
        # Default is with 3 classes
        paradigm = BaseSSVEP()
        dataset = FakeDataset(paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # labels must contain all 3 classes of dataset,
        # as n_classes is "None" by default (taking all classes)
        assert len(np.unique(labels)) == 3

    def test_BaseSSVEP_specified_nclasses(self):
        # Set the number of classes
        paradigm = BaseSSVEP(n_classes=3)
        dataset = FakeDataset(event_list=["13", "15", "17", "19"], paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # labels must contain 3 values
        assert len(np.unique(labels)) == 3

    def test_BaseSSVEP_toomany_nclasses(self):
        paradigm = BaseSSVEP(n_classes=4)
        dataset = FakeDataset(event_list=["13", "15"], paradigm="ssvep")
        with pytest.raises(ValueError):
            paradigm.get_data(dataset)

    def test_BaseSSVEP_moreclassesthanevent(self):
        with pytest.raises(ValueError):
            BaseSSVEP(n_classes=3, events=["13.", "14."])

    def test_BaseSSVEP_events_without_n_classes(self):
        # n_classes=None keeps every requested event
        paradigm = BaseSSVEP(events=["13", "15"])
        dataset = FakeDataset(
            event_list=["13", "15", "17"], paradigm="ssvep", n_subjects=1
        )
        assert paradigm.used_events(dataset) == {"13": 1, "15": 2}
        X, labels, _ = paradigm.get_data(dataset, subjects=[1])
        assert set(labels) == {"13", "15"}

    def test_BaseSSVEP_droppedevent(self):
        dataset = FakeDataset(paradigm="ssvep")
        tmax = dataset.interval[1]
        # with regular windows, all epochs should be valid:
        paradigm1 = BaseSSVEP(tmax=tmax)
        # with large windows, some epochs will have to be dropped:
        paradigm2 = BaseSSVEP(tmax=10 * tmax)
        # with epochs:
        epochs1, labels1, metadata1 = paradigm1.get_data(dataset, return_epochs=True)
        epochs2, labels2, metadata2 = paradigm2.get_data(dataset, return_epochs=True)
        assert len(epochs1) == len(labels1), len(metadata1)
        assert len(epochs2) == len(labels2), len(metadata2)
        assert len(epochs1) > len(epochs2)
        # with np.array:
        X1, labels1, metadata1 = paradigm1.get_data(dataset)
        X2, labels2, metadata2 = paradigm2.get_data(dataset)
        assert len(X1) == len(labels1), len(metadata1)
        assert len(X2) == len(labels2), len(metadata2)
        assert len(X1) > len(X2)

    def test_BaseSSVEP_epochsmetadata(self):
        dataset = FakeDataset(paradigm="ssvep")
        paradigm = BaseSSVEP()
        epochs, _, metadata = paradigm.get_data(dataset, return_epochs=True)
        # does not work with multiple filters:
        assert metadata.equals(epochs.metadata)

    def test_SSVEP_noevent(self):
        # Assert error if events from paradigm and dataset dont overlap
        paradigm = SSVEP(events=["11", "12"], n_classes=2)
        dataset = FakeDataset(event_list=["13", "14"], paradigm="ssvep")
        with pytest.raises(AssertionError):
            paradigm.get_data(dataset)

    def test_SSVEP_paradigm(self):
        paradigm = SSVEP(n_classes=None)
        dataset = FakeDataset(event_list=["13", "15", "17", "19"], paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # Verify that they have the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D array
        assert len(X.shape) == 3
        # labels must contain 4 values, defined in the dataset
        assert len(np.unique(labels)) == 4
        # metadata must have subjets, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # Only one subject in the metadata
        assert np.unique(metadata.subject) == 1
        # We should have two sessions in the metadata
        assert len(np.unique(metadata.session)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)

    def test_SSVEP_singlepass(self):
        # Accept only single pass filter
        paradigm = SSVEP(fmin=2, fmax=25)
        dataset = FakeDataset(paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # Verify that they have the same length
        assert len(X) == len(labels), len(metadata)
        # X must be a 3D array
        assert len(X.shape) == 3
        # labels must contain all 3 classes of dataset,
        # as n_classes is "None" by default (taking all classes)
        assert len(np.unique(labels)) == 3
        # should return epochs
        epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
        assert isinstance(epochs, BaseEpochs)

    def test_SSVEP_filter(self):
        # Do not accept multiple filters
        with pytest.raises(ValueError):
            SSVEP(filters=[(10.5, 11.5), (12.5, 13.5)])

    def test_FilterBankSSVEP_paradigm(self):
        # FilterBankSSVEP with all events
        paradigm = FilterBankSSVEP(n_classes=None)
        dataset = FakeDataset(event_list=["13", "15", "17", "19"], paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D array
        assert len(X.shape) == 4
        # X must be a 4D array with d=4 as last dimension for the 4 events
        assert X.shape[-1] == 4
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    def test_FilterBankSSVEP_filters_follow_each_dataset(self):
        # With filters=None, the bands come from the events of each dataset,
        # not from the first dataset the paradigm was used on.
        paradigm = FilterBankSSVEP()
        first = FakeDataset(
            event_list=["13", "15"], paradigm="ssvep", n_subjects=1, code="FakeA"
        )
        second = FakeDataset(
            event_list=["9", "11", "21"], paradigm="ssvep", n_subjects=1, code="FakeB"
        )
        X, _, _ = paradigm.get_data(first, subjects=[1])
        assert X.shape[-1] == 2
        assert paradigm.filters == [[12.5, 13.5], [14.5, 15.5]]
        X, _, _ = paradigm.get_data(second, subjects=[1])
        assert X.shape[-1] == 3
        assert paradigm.filters == [[8.5, 9.5], [10.5, 11.5], [20.5, 21.5]]

    @pytest.mark.parametrize(
        "assignment", ["before", "after", "in_place", "equal", "array"]
    )
    def test_FilterBankSSVEP_preserves_assigned_filters(self, assignment):
        paradigm = FilterBankSSVEP()
        first = FakeDataset(event_list=["13", "15"], paradigm="ssvep", n_subjects=1)
        second = FakeDataset(event_list=["17", "21"], paradigm="ssvep", n_subjects=1)
        if assignment != "before":
            paradigm.prepare_process(first)
        if assignment == "in_place":
            paradigm.filters[:] = [(4, 40)]
        elif assignment == "equal":
            paradigm.filters = [band[:] for band in paradigm.filters]
        elif assignment == "array":
            paradigm.filters = np.array([[4, 40]])
        else:
            paradigm.filters = [(4, 40)]
        assigned = paradigm.filters
        expected = np.array(assigned).copy()
        paradigm.prepare_process(second)
        assert paradigm.filters is assigned
        np.testing.assert_array_equal(paradigm.filters, expected)

    def test_FilterBankSSVEP_filters(self):
        # can work with filter bank
        paradigm = FilterBankSSVEP(filters=[(10.5, 11.5), (12.5, 13.5)])
        dataset = FakeDataset(event_list=["13", "15", "17"], paradigm="ssvep")
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])

        # X must be a 4D array with d=2 as last dimension for the 2 filters
        assert len(X.shape) == 4
        assert X.shape[-1] == 2
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(dataset, subjects=[1], return_epochs=True)


class TestFixedIntervalWindowsProcessing:
    def test_skips_run_shorter_than_window(self):
        dataset = FakeDataset(
            n_subjects=1,
            n_sessions=1,
            n_runs=2,
            duration=[60, 4],
            n_events=[5, 1],
            seed=0,
        )
        _, _, metadata = FixedIntervalWindowsProcessing(length=5, stride=10).get_data(
            dataset, [1]
        )
        assert set(metadata.run) == {"0"}

    def test_ignores_dataset_interval(self):
        def windows(interval):
            dataset = FakeDataset(
                n_subjects=1, n_sessions=1, n_runs=1, seed=1, sfreq=100, duration=30
            )
            dataset.interval = interval
            paradigm = FixedIntervalWindowsProcessing(
                fmin=None, fmax=None, length=1, stride=2
            )
            return dataset, paradigm.get_data(dataset, [1])[0]

        dataset, X = windows([2, 6])
        _, X0 = windows([0, 3])
        raw = dataset.get_data([1])[1]["0"]["0"]
        eeg = raw.get_data(picks="eeg") * 1e6
        assert len(X) == len(X0)
        np.testing.assert_allclose(X[0], eeg[:, :101])

    def test_samples_properties_not_truncated(self):
        paradigm = FixedIntervalWindowsProcessing(
            length=2.3, stride=4.6, start_offset=5.1, stop_offset=9.7, resample=100
        )
        assert paradigm.length_samples == 230
        assert paradigm.stride_samples == 460
        assert paradigm.start_offset_samples == 510
        assert paradigm.stop_offset_samples == 970

    def test_processing(self):
        processings = [
            FixedIntervalWindowsProcessing(length=0.51, stride=0.27, resample=99),
            FilterBankFixedIntervalWindowsProcessing(
                length=0.51, stride=0.27, resample=99, filters=[[8, 35]]
            ),
        ]
        for processing in processings:
            for paradigm_name in ["ssvep", "p300", "imagery"]:
                dataset = FakeDataset(
                    paradigm=paradigm_name,
                    n_sessions=1,
                    n_runs=1,
                    duration=55.4,
                    sfreq=128,
                )
                X, labels, metadata = processing.get_data(dataset, subjects=[1])

                # Verify that they have the same length
                assert len(X) == len(labels), len(metadata)
                # X must be a 3D array
                assert len(X.shape) == 3
                # labels must contain 3 values
                assert all(label == "Window" for label in labels)
                # metadata must have subjets, sessions, runs
                assert "subject" in metadata.columns
                assert "session" in metadata.columns
                assert "run" in metadata.columns
                # Only one subject in the metadata
                assert np.unique(metadata.subject) == 1
                assert len(np.unique(metadata.session)) == 1
                # should return epochs
                epochs, _, _ = processing.get_data(
                    dataset, subjects=[1], return_epochs=True
                )
                assert isinstance(epochs, BaseEpochs)
                # should return raws
                raws, _, _ = processing.get_data(dataset, subjects=[1], return_raws=True)
                for raw in raws:
                    assert isinstance(raw, BaseRaw)
                n_times = int(55.4 * 128)
                n_epochs = ceil(
                    (n_times - round(processing.length * 128))
                    / round(processing.stride * 128)
                )  # no start/stop offset
                assert n_epochs == len(epochs)
                # should raise error
                with pytest.raises(ValueError):
                    processing.get_data(
                        dataset, subjects=[1], return_epochs=True, return_raws=True
                    )


# Define the FakeLogger class outside of the test class
class FakeLogger:
    def __init__(self):
        self.messages = []

    def warning(self, message):
        self.messages.append(message)

    def format_warning(self, message):
        return f"WARNING: {message}"


class Test_CVEP:
    @pytest.fixture
    def fix_paradigm(self):
        return BaseCVEP()

    @pytest.fixture
    def fix_fake_dataset(self):
        return FakeDataset(event_list=["1.0", "0.0"], paradigm="cvep")

    @pytest.fixture
    def fix_cvep_paradigm(self):
        return CVEP()

    @pytest.fixture(params=[BaseCVEP(), CVEP()])
    def fix_test_paradigm(self, request):
        return request.param

    @pytest.fixture(params=[BaseCVEP, FilterBankCVEP])
    def fix_test_filters_paradigm(self, request):
        return request.param

    @pytest.fixture
    def fix_two_fake_dataset(self):
        datasetA = FakeDataset(paradigm="cvep", channels=["C3", "Cz", "C4"])
        datasetB = FakeDataset(paradigm="cvep", channels=["Cz", "C4", "C3"])
        paradigm = BaseCVEP(channels=["C4", "C3", "Cz"])

        ep1, _, _ = paradigm.get_data(datasetA, subjects=[1], return_epochs=True)
        ep2, _, _ = paradigm.get_data(datasetB, subjects=[1], return_epochs=True)
        return ep1, ep2

    def test_base_cvep_init(self):
        # Test without events
        base_cvep = BaseCVEP(n_classes=2)
        assert base_cvep

        # Test with events
        base_cvep = BaseCVEP(events=["event1", "event2"], n_classes=2)
        assert base_cvep

        # Test with more classes than events (should raise an exception)
        with pytest.raises(AssertionError):
            _ = BaseCVEP(events=["event1"], n_classes=2)

    def test_base_cvep_events_without_n_classes(self, fix_fake_dataset):
        # n_classes=None keeps every requested event
        base_cvep = BaseCVEP(events=["1.0", "0.0"])
        assert set(base_cvep.used_events(fix_fake_dataset)) == {"1.0", "0.0"}

    def test_base_cvep_is_valid(self, fix_fake_dataset) -> None:
        base_cvep = BaseCVEP()
        assert base_cvep.is_valid(fix_fake_dataset)

    def test_is_valid_with_valid_dataset(self, fix_fake_dataset):
        base_cvep = BaseCVEP(events=["1.0", "0.0"], n_classes=2)
        assert base_cvep.is_valid(fix_fake_dataset)

    def test_is_valid_with_invalid_paradigm(self):
        invalid_dataset = FakeDataset(paradigm="ssvep")
        base_cvep = BaseCVEP(events=["1.0", "0.0"], n_classes=2)
        assert not base_cvep.is_valid(invalid_dataset)

    def test_is_valid_with_missing_events(self):
        valid_dataset = FakeDataset(paradigm="cvep", event_list=["1.0"])
        base_cvep = BaseCVEP(events=["1.0", "0.0"], n_classes=2)
        assert not base_cvep.is_valid(valid_dataset)

    def test_cvep_init(self):
        cvep = CVEP()
        assert cvep

    def test_used_events_with_all_events(self, fix_fake_dataset):
        base_cvep = BaseCVEP(events=None, n_classes=2)
        used_events = base_cvep.used_events(fix_fake_dataset)
        assert used_events == {"1.0": 1, "0.0": 2}

    def test_used_events_with_specific_events(self, fix_fake_dataset):
        base_cvep = BaseCVEP(events=["1.0"], n_classes=1)
        used_events = base_cvep.used_events(fix_fake_dataset)
        assert used_events == {"1.0": 1}

    def test_used_events_with_insufficient_events(self, fix_fake_dataset):
        base_cvep = BaseCVEP(events=["1.0", "0.0", "2.0"], n_classes=3)
        with pytest.raises(ValueError):
            base_cvep.used_events(fix_fake_dataset)

    def test_filterbank_cvep_init(self):
        filterbank_cvep = FilterBankCVEP()
        assert filterbank_cvep

    def test_fake_cvep_paradigm_datasets(self) -> None:
        fake_cvep = FakeCVEPParadigm()
        datasets = fake_cvep.datasets
        assert len(datasets) == 1
        assert isinstance(datasets[0], FakeDataset)

    def test_get_data_with_paradigm(self, fix_test_paradigm, fix_fake_dataset) -> None:
        X, labels, metadata = fix_test_paradigm.get_data(fix_fake_dataset, subjects=[1])

        # Verify that they have the same length
        assert len(X) == len(labels) == len(metadata)
        # X must be a 3D array
        assert len(X.shape) == 3
        # labels must contain 2 values
        assert len(np.unique(labels)) == 2
        # metadata must have subjects, sessions, runs
        assert "subject" in metadata.columns
        assert "session" in metadata.columns
        assert "run" in metadata.columns
        # Only one subject in the metadata
        assert len(np.unique(metadata.subject)) == 1
        # we should have two sessions in the metadata, n_classes = 2 as default
        assert len(np.unique(metadata.session)) == 2

        epochs, _, _ = fix_test_paradigm.get_data(
            fix_fake_dataset, subjects=[1], return_epochs=True
        )
        assert isinstance(epochs, BaseEpochs)

        raws, _, _ = fix_test_paradigm.get_data(
            fix_fake_dataset, subjects=[1], return_raws=True
        )
        for raw in raws:
            assert isinstance(raw, BaseRaw)

        with pytest.raises(ValueError):
            fix_test_paradigm.get_data(
                fix_fake_dataset, subjects=[1], return_epochs=True, return_raws=True
            )

    def test_channel_order_consistency(self, fix_two_fake_dataset) -> None:
        ep1, ep2 = fix_two_fake_dataset
        assert ep1.info["ch_names"] == ep2.info["ch_names"]

    def test_channel_location_consistency(self, fix_two_fake_dataset) -> None:
        """Checking if location vector is equal"""
        ep1, ep2 = fix_two_fake_dataset

        locs_ep1 = np.array([ch["loc"] for ch in ep1.info["chs"]])
        locs_ep2 = np.array([ch["loc"] for ch in ep2.info["chs"]])

        for ch1, ch2 in zip(locs_ep1, locs_ep2):
            assert (ch1[:6] == ch2[:6]).all()

    def test_invalid_tmin_tmax_raises_error(self) -> None:
        with pytest.raises(ValueError):
            BaseCVEP(tmin=1, tmax=0)

    def test_get_data_with_filters(
        self, fix_fake_dataset, fix_test_filters_paradigm
    ) -> None:
        filters = ((1.0, 45.0), (12.0, 45.0))
        paradigm = fix_test_filters_paradigm(filters=filters)
        X, _, _ = paradigm.get_data(fix_fake_dataset, subjects=[1])

        # X must be a 4D array
        assert len(X.shape) == 4
        # Last dim should be 2 as the number of filters
        assert X.shape[-1] == len(filters)
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(fix_fake_dataset, subjects=[1], return_epochs=True)

    def test_default_classes_extraction(self, fix_fake_dataset, fix_paradigm) -> None:
        X, labels, _ = fix_paradigm.get_data(fix_fake_dataset, subjects=[1])

        assert len(np.unique(labels)) == 2

    def test_specified_classes_extraction(self) -> None:
        # Set the number of classes
        n_classes = 3
        paradigm = BaseCVEP(n_classes=3)
        dataset = FakeDataset(
            event_list=["0.0", "0.25", "0.5", "0.75", "1.0"], paradigm="cvep"
        )
        X, labels, metadata = paradigm.get_data(dataset, subjects=[1])
        # labels must contain 3 values
        assert len(np.unique(labels)) == n_classes

    def test_too_many_classes_error(self) -> None:
        paradigm = BaseCVEP(n_classes=4)
        dataset = FakeDataset(event_list=["1.0", "0.0"], paradigm="cvep")
        with pytest.raises(ValueError):
            paradigm.get_data(dataset)

    def test_more_classes_than_events_error(self) -> None:
        with pytest.raises(AssertionError):
            BaseCVEP(n_classes=3, events=["1.0", "0.0"])

    def test_dropped_events_handling(self, fix_fake_dataset) -> None:
        tmax = fix_fake_dataset.interval[1]
        paradigm_regular = BaseCVEP(tmax=tmax)
        paradigm_large = BaseCVEP(tmax=10 * tmax)

        # Test with epochs
        epochs_regular, labels_regular, metadata_regular = paradigm_regular.get_data(
            fix_fake_dataset, return_epochs=True
        )
        epochs_large, labels_large, metadata_large = paradigm_large.get_data(
            fix_fake_dataset, return_epochs=True
        )

        assert len(epochs_regular) == len(labels_regular) == len(metadata_regular)
        assert len(epochs_large) == len(labels_large) == len(metadata_large)
        assert len(epochs_regular) > len(epochs_large)

        # Test with np.array
        X_regular, labels_regular, metadata_regular = paradigm_regular.get_data(
            fix_fake_dataset
        )
        X_large, labels_large, metadata_large = paradigm_large.get_data(fix_fake_dataset)

        assert len(X_regular) == len(labels_regular) == len(metadata_regular)
        assert len(X_large) == len(labels_large) == len(metadata_large)
        assert len(X_regular) > len(X_large)

    def test_epochs_metadata_equality(self, fix_fake_dataset, fix_paradigm) -> None:
        epochs, _, metadata = fix_paradigm.get_data(fix_fake_dataset, return_epochs=True)
        # does not work with multiple filters:
        assert metadata.equals(epochs.metadata)

    def test_no_event_overlap_error(self) -> None:
        # Assert error if events from paradigm and dataset dont overlap
        paradigm = CVEP(events=["1.0", "0.0"], n_classes=2)
        dataset = FakeDataset(event_list=["13", "14"], paradigm="cvep")
        with pytest.raises(AssertionError):
            paradigm.get_data(dataset)

    def test_single_pass_filter_configuration(self, fix_fake_dataset) -> None:
        # Accept only single pass filter
        paradigm = CVEP(fmin=2.0, fmax=40.0)
        X, labels, metadata = paradigm.get_data(fix_fake_dataset, subjects=[1])

        # Verify that they have the same length
        assert len(X) == len(labels) == len(metadata)
        # X must be a 3D array
        assert len(X.shape) == 3
        # labels must contain all 3 classes of dataset,
        # as n_classes is "None" by default (taking all classes)
        assert len(np.unique(labels)) == 2
        # should return epochs
        epochs, _, _ = paradigm.get_data(
            fix_fake_dataset, subjects=[1], return_epochs=True
        )
        isinstance(epochs, BaseEpochs)

    def test_multiple_filters_error(self) -> None:
        # Do not accept multiple filters
        with pytest.raises(ValueError):
            CVEP(filters=[(1.0, 45.0), (12.0, 45.0)])

    def test_filter_bank_data_generation(self, fix_fake_dataset) -> None:
        # can work with filter bank
        paradigm = FilterBankCVEP(filters=((1.0, 45.0), (12.0, 45.0)))
        X, labels, metadata = paradigm.get_data(fix_fake_dataset, subjects=[1])

        # X must be a 4D array with d=2 as last dimension for the 2 filters
        assert len(X.shape) == 4
        assert X.shape[-1] == 2
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(fix_fake_dataset, subjects=[1], return_epochs=True)

    def test_default_scoring_values(self):
        assert CVEP().scoring == "accuracy"
        assert CVEP(n_classes=3).scoring == "accuracy"
        assert CVEP(n_classes=2).scoring == "roc_auc"
        assert CVEP(events=["1.0", "0.0"], n_classes=2).scoring == "roc_auc"
        assert CVEP(events=["1.0", "0.5", "0.0"], n_classes=3).scoring == "accuracy"
        assert CVEP(events=["1.0", "0.5", "0.0"], n_classes=2).scoring == "roc_auc"


class TestParadigm:
    @pytest.fixture(
        params=[
            (SimpleMotorImagery, "imagery"),
            (SimpleP300, "p300"),
            (SSVEP, "ssvep"),
            (CVEP, "cvep"),
        ]
    )
    def paradigm_cls_name(self, request):
        paradigm, paradigm_name = request.param
        return paradigm, paradigm_name

    @pytest.mark.parametrize(
        "stim,annotations", [(True, False), (False, True), (True, True)]
    )
    def test_no_events(self, stim, annotations, paradigm_cls_name):
        # the paradigms should still be able to process the data
        # even if some runs have no events
        paradigm = paradigm_cls_name[0]()
        dataset = FakeDataset(
            stim=stim,
            annotations=annotations,
            paradigm=paradigm_cls_name[1],
            n_sessions=2,
            n_runs=2,
            n_events=[0, 10],
        )
        X, y, metadata = paradigm.get_data(dataset, subjects=[1])
        assert len(X) == len(y) == len(metadata) == 10 * 2


class Test_Data:
    @pytest.fixture
    def dataset(self):
        return BNCI2014_001()

    @pytest.fixture
    def paradigm(self):
        return MotorImagery(tmin=0.1, tmax=3)

    @pytest.fixture
    def epochs_labels_metadata(self, dataset, paradigm):
        return paradigm.get_data(dataset, subjects=[1], return_epochs=True)

    @pytest.fixture
    def X_labels_metadata(self, dataset, paradigm):
        return paradigm.get_data(dataset, subjects=[1])

    def test_compare_X_epochs(self, epochs_labels_metadata, X_labels_metadata, dataset):
        epo, labelsEpo, metadataEpo = epochs_labels_metadata
        X, labelsX, metadataX = X_labels_metadata
        assert len(labelsEpo) == len(labelsX)
        assert all(le == lx for le, lx in zip(labelsEpo, labelsX))
        pd.testing.assert_frame_equal(metadataX, metadataEpo)
        np.testing.assert_array_almost_equal(X, epo.get_data() * dataset.unit_factor)

    def test_epochs(self, epochs_labels_metadata, dataset):
        epo, labelsEpo, metadataEpo = epochs_labels_metadata
        # values computed form moabb 0.5:
        assert len(epo) == 576
        events = np.array([[250, 0, 4], [2253, 0, 3], [4171, 0, 2]])
        np.testing.assert_array_equal(epo.events[:3], events)
        assert epo.tmin == 2.1
        assert epo.tmax == 5.0
        X = np.array(
            [
                7.49779224,
                3.07656416,
                5.59544847,
                6.19830887,
                8.04925351,
                6.97703295,
                3.48397992,
                3.61332516,
                5.17954447,
                4.32935335,
                6.10852621,
                4.81854389,
                5.04162646,
                3.48391445,
                3.50507861,
                1.35462057,
                2.47525825,
                2.67810322,
                1.38214336,
                0.25897466,
                0.24160032,
                -1.96250978,
            ]
        )
        np.testing.assert_array_almost_equal(
            epo.get_data()[0, :, 0] * dataset.unit_factor, X
        )


class TestMetadata:
    @pytest.fixture(scope="class")
    def cached_dataset_root(self, tmpdir_factory):
        root = tmpdir_factory.mktemp("fake_bids")
        dataset = FakeDataset(
            event_list=["fake1", "fake2"], n_sessions=2, n_subjects=2, n_runs=1
        )
        dataset.get_data(
            cache_config={"save_raw": True, "overwrite_raw": False, "path": root}
        )
        return root / "MNE-BIDS-fake-dataset-imagery-2-2--60--120--fake1-fake2--c3-cz-c4"

    def test_additional_metadata_extracts_aligned(self, cached_dataset_root):
        """
        Test extraction of additional metadata if all rows in the events.tsv
        were used to create annotations on the raw -> used for epoching
        """

        # --- The tsv files have metadata which would contain the following
        #
        # onset           duration trial_type      value   sample
        # 0.0078125       3.0      fake1           1       1
        # 1.984375        3.0      fake2           2       254
        # 3.96875         3.0      fake1           1       508
        # 5.953125        3.0      fake2           2       762
        #
        # --- While onset, duration and trial_type, are implicitly available
        # --- by the epoch design, we could want `value` and or `sample` as well

        dataset = LocalBIDSDataset(
            cached_dataset_root,
            events={"fake1": 1, "fake2": 2},
            interval=[0, 3],
            paradigm="imagery",
        )
        paradigm = MotorImagery()

        epo1, labels1, metadata1 = paradigm.get_data(
            dataset=dataset, subjects=["1"], return_epochs=True
        )

        raw, raw_labels, raw_metadata = paradigm.get_data(
            dataset=dataset,
            subjects=["1"],
            return_epochs=False,
            additional_metadata="all",
        )

        epo2, labels2, metadata2 = paradigm.get_data(
            dataset=dataset, subjects=["1"], return_epochs=True, additional_metadata="all"
        )

        epo3, labels3, metadata3 = paradigm.get_data(
            dataset=dataset,
            subjects=["1"],
            return_epochs=True,
            additional_metadata=["value"],
        )

        epo4, labels4, metadata4 = paradigm.get_data(
            dataset=dataset,
            subjects=["1"],
            return_epochs=True,
            additional_metadata=["value", "duration"],
        )

        assert epo1 == epo2 == epo3
        assert (labels1 == labels2).all()
        assert (labels2 == labels3).all()

        assert (raw_metadata == epo2.metadata).all().all()
        assert (metadata2 == epo2.metadata).all().all()

        assert (
            metadata1.columns == ["subject", "session", "run", "dataset", "device"]
        ).all()

        assert "value" in metadata2.columns
        assert "value" in metadata3.columns
        assert "value" in metadata4.columns
        assert "duration" in metadata4.columns
        assert "sample" not in metadata3.columns
        assert "sample" not in metadata4.columns

    def test_additional_metadata_follows_paradigm_events(self, tmp_path):
        """Metadata rows must match the trials when the paradigm uses a subset of classes."""
        FakeDataset(
            event_list=["fake1", "fake2", "fake3"],
            n_sessions=1,
            n_subjects=1,
            n_runs=1,
            n_events=12,
            duration=60,
            seed=0,
        ).get_data(cache_config={"save_raw": True, "path": tmp_path})
        dataset = LocalBIDSDataset(
            next(tmp_path.glob("MNE-BIDS-*")),
            events={"fake1": 1, "fake2": 2, "fake3": 3},
            interval=[0, 3],
            paradigm="imagery",
        )
        paradigm = MotorImagery(events=["fake1", "fake2"])

        _, y, meta = paradigm.get_data(dataset, ["1"], additional_metadata="all")
        assert len(meta) == len(y)
        assert (meta.trial_type.values == y).all()

        epo, y, meta = paradigm.get_data(
            dataset, ["1"], return_epochs=True, additional_metadata="all"
        )
        assert len(epo) == len(meta) == len(y)

    def test_additional_metadata_without_events_tsv(self):
        """Datasets with no extra metadata keep the default columns."""
        dataset = FakeDataset(event_list=["fake1", "fake2"], n_subjects=1, n_sessions=1)
        _, y, meta = MotorImagery().get_data(dataset, [1], additional_metadata="all")
        assert len(meta) == len(y)
        assert {"subject", "session", "run"} <= set(meta.columns)

    def test_additional_metadata_extracts_non_aligned(self, cached_dataset_root):
        """
        Test extraction of additional metadata if NOT all rows in the events.tsv
        were used to create annotations on the raw -> used for epoching
        """

        dataset = LocalBIDSDataset(
            cached_dataset_root, events={"fake1": 1}, interval=[0, 3], paradigm="imagery"
        )

        # modify the events.tsv to contain 'n/a'
        events_fname = dataset.bids_paths("1")[0].find_matching_sidecar(
            suffix="events", extension=".tsv"
        )
        df = pd.read_csv(events_fname, sep="\t")
        df = df.assign(ix=range(len(df)))
        for c in ["onset", "trial_type"]:
            df[c] = df[c].astype(str)
        df.loc[0, "onset"] = "n/a"
        df.loc[2, "trial_type"] = "n/a"
        df.to_csv(events_fname, sep="\t", index=False)

        paradigm = MotorImagery()

        epo, labels, metadata = paradigm.get_data(
            dataset=dataset, subjects=["1"], return_epochs=True, additional_metadata="all"
        )

        assert (
            len(epo[metadata["session"] == "0"])
            == len(df[df["trial_type"] == "fake1"]) - 1
        )  # -1 for the one onset which is n/a!

        # test that the first fake1 value is skipped since the onset is n/a
        # and the second is skipped as the trial_type is n/a
        assert metadata.onset.iloc[0] == float(df[df.trial_type == "fake1"].onset.iloc[1])
        assert "n/a" not in df.trial_type

        assert (epo.metadata.fillna(0) == metadata.fillna(0)).all().all()

    def test_extras_preserved_through_set_raw_annotations(self, cached_dataset_root):
        """
        Test that annotation extras populated by mne-bids are preserved
        through SetRawAnnotations.transform().
        """
        from collections.abc import Mapping

        import mne

        from moabb.datasets.preprocessing import SetRawAnnotations

        dataset = LocalBIDSDataset(
            cached_dataset_root,
            events={"fake1": 1, "fake2": 2},
            interval=[0, 3],
            paradigm="imagery",
        )
        bids_path = dataset.bids_paths("1")[0]
        raw = mne.io.read_raw(bids_path.fpath, preload=True, verbose=False)

        # Manually set extras on the raw annotations to simulate mne-bids behavior
        extras = [
            {"value": str(i), "custom_col": f"meta_{i}"}
            for i in range(len(raw.annotations))
        ]
        raw.annotations.extras = extras

        transformer = SetRawAnnotations(
            event_id={"fake1": 1, "fake2": 2}, interval=(0, 3)
        )
        raw_out = transformer.transform(raw)

        # Verify extras are preserved
        assert raw_out.annotations.extras is not None
        assert len(raw_out.annotations.extras) == len(raw_out.annotations)
        assert all(isinstance(e, Mapping) for e in raw_out.annotations.extras)
        # Check that non-empty extras were transferred
        assert any(len(e) > 0 for e in raw_out.annotations.extras)
        # Verify specific extra fields are present
        non_empty = [e for e in raw_out.annotations.extras if len(e) > 0]
        assert all("value" in e and "custom_col" in e for e in non_empty)


def test_metadata_has_the_dataset_of_each_trial():
    from moabb.datasets.compound_dataset import CompoundDataset

    a, b = (
        FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=1, seed=s)
        for s in (1, 2)
    )
    b.code = "FakeDatasetB"
    paradigm = LeftRightImagery()
    _, _, metadata = paradigm.get_data(a)
    assert set(metadata["dataset"]) == {a.code}

    pool = CompoundDataset(
        [(a, 1, None, None), (b, 1, None, None)],
        code="CompoundDatasetAB",
        interval=a.interval,
    )
    _, _, metadata = paradigm.get_data(pool)
    assert metadata.groupby("subject")["dataset"].unique().map(tuple).to_dict() == {
        1: (a.code,),
        2: (b.code,),
    }


def _two_systems():
    """A pool of two recordings setups with different montages and rates."""
    from moabb.datasets.compound_dataset import CompoundDataset

    a = FakeDataset(
        ["left_hand", "right_hand"],
        channels=("C3", "Cz", "C4", "Pz"),
        n_subjects=1,
        n_sessions=1,
        sfreq=128,
    )
    b = FakeDataset(
        ["left_hand", "right_hand"],
        channels=("C3", "Cz", "C4"),
        n_subjects=1,
        n_sessions=1,
        sfreq=256,
    )
    return CompoundDataset(
        [(a, 1, None, None), (b, 1, None, None)],
        code="CompoundDatasetTwoSystems",
        interval=a.interval,
    )


@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("stim", [False, True])
def test_p300_grouped_codes_reach_labels_and_epochs(monkeypatch, ignore, stim):
    dataset = FakeDataset(["Target", "NonTarget"], paradigm="p300", n_subjects=1)
    # Code 1 is also the output Target code, but is a recorded NonTarget.
    dataset.event_id = {"Target": [11, 12], "NonTarget": [1, 14]}
    raw = mne.io.RawArray(
        np.zeros((2, 1200)), mne.create_info(["Cz", "STI"], 100, ["eeg", "stim"])
    )
    labels = ["Target", "NonTarget", "Target", "NonTarget"]
    if stim:
        raw.add_events([[100, 0, 11], [300, 0, 1], [500, 0, 12], [700, 0, 14]], "STI")
    else:
        raw.drop_channels(["STI"])
        raw.set_annotations(mne.Annotations([1, 3, 5, 7], [0] * 4, labels))
    monkeypatch.setattr(
        dataset, "_get_single_subject_data", lambda subject: {"0": {"0": raw}}
    )
    epochs, y, metadata = P300(ignore_relabelling=ignore, tmax=0.3).get_data(
        dataset, return_epochs=True
    )
    expected = ([11, 1, 12, 14] if stim else [11, 1, 11, 1]) if ignore else [1, 0, 1, 0]
    assert epochs.events[:, 2].tolist() == expected
    assert list(y) == labels
    assert len(metadata) == 4


def test_recordings_of_different_shapes_give_nested_trials():
    X, y, metadata = LeftRightImagery().get_data(_two_systems())

    assert X.dtype == object and X.shape == (len(y),) == (len(metadata),)
    shapes = {trial.shape for trial in X}
    assert shapes == {(4, 385), (3, 769)}
    # Same shapes still stack into a regular array.
    X, _, _ = LeftRightImagery(channels=["C3", "Cz", "C4"], resample=128).get_data(
        _two_systems()
    )
    assert X.dtype != object and X.shape[1] == 3


def test_epochs_of_different_shapes_raise_clearly():
    with pytest.raises(ValueError, match="return_epochs=False"):
        LeftRightImagery().get_data(_two_systems(), return_epochs=True)


@pytest.mark.parametrize(
    "hardware, device",
    [
        ("Neuracle 64-channel wireless EEG", "Neuracle (model not given)"),
        ("Neuracle BRK-NSW 2.0", "Neuracle BRK-NSW 2.0"),
        ("NeuSenW (Neuracle)", "Neuracle NeuSen"),
        ("ZhenTec EEG system", "ZhenTec (model not given)"),
        ("ZhenTec NT1 wireless multichannel EEG acquisition system", "ZhenTec NT1"),
        ("BioSemi", "BioSemi (model not given)"),
        ("Biosemi ActiveTwo", "BioSemi ActiveTwo"),
        ("OpenBCI", "OpenBCI (model not given)"),
        ("Emotiv", "Emotiv (model not given)"),
        ("mBrainTrain", "mBrainTrain (model not given)"),
        ("EGI", "EGI (model not given)"),
        ("BioSemi Experimental Amp", "BioSemi Experimental Amp"),
        (
            "BrainAmp (Brain Product GmbH) + Smarting wireless amplifier (mBrainTrain)",
            "BrainAmp (Brain Product GmbH) + Smarting wireless amplifier (mBrainTrain)",
        ),
        ("g.USBamp (g.tec, Schiedlberg, Austria)", "g.tec g.USBamp"),
        ("g.tec g.USBamp (serial UB-2016.05.01)", "g.tec g.USBamp"),
        ("BrainProducts BrainAmp MR plus", "Brain Products BrainAmp"),
        ("Brain Products actiCHamp (128-channel actiCAP)", "Brain Products actiCHamp"),
        ("g.tec medical engineering GmbH", "g.tec (model not given)"),
        ("Magstim EGI GES400", "EGI Geodesic Net Amps"),
        ("Deymed TruScan 32", "Deymed TruScan 32"),
        (None, "unknown"),
    ],
)
def test_canonical_device(hardware, device):
    from moabb.datasets.metadata.devices import canonical_device

    assert canonical_device(hardware) == device


def test_metadata_has_the_device_of_each_session():
    from moabb.datasets.compound_dataset import CompoundDataset

    a, b = (
        FakeDataset(["left_hand", "right_hand"], n_subjects=1, n_sessions=2, seed=s)
        for s in (1, 2)
    )
    b.code = "FakeDatasetB"
    paradigm = LeftRightImagery()
    _, _, metadata = paradigm.get_data(a)
    assert set(metadata["device"]) == {"unknown"}  # FakeDataset gives no hardware

    # One dataset can switch device between sessions, and devices are shared
    # across datasets: the column follows the device, not the dataset.
    a._device = lambda subject, session: "Amp X" if session == "0" else "Amp Y"
    b._device = lambda subject, session: "Amp X"
    pool = CompoundDataset(
        [(a, 1, None, None), (b, 1, None, None)],
        code="CompoundDatasetAB",
        interval=a.interval,
    )
    _, _, metadata = paradigm.get_data(pool)
    pairs = set(zip(metadata["dataset"], metadata["session"], metadata["device"]))
    assert pairs == {
        (a.code, "0", "Amp X"),
        (a.code, "1", "Amp Y"),
        (b.code, "0", "Amp X"),
        (b.code, "1", "Amp X"),
    }


def test_compound_dataset_uses_each_subject_event_codes():
    from moabb.datasets.compound_dataset import CompoundDataset

    kw = {
        "n_subjects": 1,
        "n_sessions": 1,
        "n_runs": 1,
        "seed": 0,
        "stim": False,
        "annotations": True,
    }
    a = FakeDataset(event_list=["left_hand", "right_hand"], **kw)
    b = FakeDataset(event_list=["right_hand", "left_hand"], code="FakeB", **kw)
    paradigm = MotorImagery()
    _, y_b, _ = paradigm.get_data(b, [1])
    comp = CompoundDataset(
        [(a, 1, None, None), (b, 1, None, None)], code="CompoundAB", interval=[0, 3]
    )
    _, y_c, _ = paradigm.get_data(comp, [2])
    assert list(y_c) == list(y_b)


def test_filterbank_union_match_all_interpolates_each_band():
    ds1 = FakeDataset(
        paradigm="imagery",
        event_list=["left_hand", "right_hand"],
        channels=["C3", "Cz", "Fz"],
        sfreq=128,
    )
    ds2 = FakeDataset(
        paradigm="imagery",
        event_list=["left_hand", "right_hand"],
        channels=["C3", "C4", "Cz"],
        sfreq=128,
    )
    paradigm = FilterBankLeftRightImagery(filters=[[8, 12], [12, 30]])
    paradigm.match_all([ds1, ds2], channel_merge_strategy="union")
    X, _, _ = paradigm.get_data(ds1, subjects=[1])
    assert X.shape[1] == 4  # union of C3, Cz, Fz, C4
    assert X.shape[-1] == 2  # two filter bands


def test_shared_raw_and_streamed_filterbank_match_unshared():
    ds = FakeDataset(
        paradigm="imagery",
        event_list=["left_hand", "right_hand"],
        channels=["C3", "Cz", "C4"],
        sfreq=128,
        seed=7,
    )
    for par in (
        MotorImagery(channels=["C4", "C3"]),
        FilterBankLeftRightImagery(filters=[[8, 12], [12, 24]], channels=["Cz", "C3"]),
    ):
        X_opt, y_opt, meta_opt = par.get_data(ds, subjects=[1])
        X_ref, y_ref, meta_ref = par.get_data(
            ds, subjects=[1], cache_config={"use": True, "save_raw": False}
        )
        np.testing.assert_allclose(X_opt, X_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(y_opt, y_ref)
        pd.testing.assert_frame_equal(meta_opt, meta_ref)


@pytest.mark.parametrize(
    "case,paradigm,kwargs,expected_match",
    [
        ("zero_events", LeftRightImagery(), {}, "No trials survived.*4 run"),
        (
            "zero_events",
            LeftRightImagery(),
            {"return_epochs": True},
            "No trials survived",
        ),
        ("zero_events", FilterBankLeftRightImagery(), {}, "No trials survived"),
        ("too_short", LeftRightImagery(tmin=0, tmax=20), {}, "tmin=0.*tmax=20"),
        (
            "all_bad",
            LeftRightImagery(),
            {"return_epochs": True},
            "reject_by_annotation=True",
        ),
        ("no_sessions", LeftRightImagery(), {}, "No recordings were loaded.*nonexistent"),
        ("empty_subjects", LeftRightImagery(), {}, "No recordings were loaded"),
    ],
)
def test_empty_concat_raises_diagnostic_value_error(
    case, paradigm, kwargs, expected_match
):
    """Empty concatenation in get_data raises a diagnostic ValueError (#549)."""
    common = {"event_list": ["left_hand", "right_hand"], "paradigm": "imagery"}
    ds_cfg = {
        "zero_events": {"n_sessions": 2, "n_runs": 2, "n_events": [0, 0]},
        "too_short": {"n_sessions": 1, "n_runs": 2, "n_events": [5, 5], "duration": 10},
        "all_bad": {"n_sessions": 1, "n_runs": 2, "n_events": [5, 5], "duration": 30},
        "no_sessions": {"n_sessions": 2, "n_runs": 1, "sessions": ["nonexistent"]},
        "empty_subjects": {"n_sessions": 1, "n_runs": 1},
    }[case]
    ds = FakeDataset(**common, **ds_cfg)
    if case == "all_bad":
        orig = ds._get_single_subject_data
        ds._get_single_subject_data = lambda s: {
            sk: {
                rk: r.set_annotations(mne.Annotations([0.0], [r.times[-1]], ["BAD_a"]))
                for rk, r in runs.items()
            }
            for sk, runs in orig(s).items()
        }
    subjects = [] if case == "empty_subjects" else [1]
    with pytest.raises(ValueError, match=expected_match):
        paradigm.get_data(ds, subjects=subjects, **kwargs)


@pytest.mark.parametrize(
    "paradigm,kwargs",
    [
        (LeftRightImagery(), {}),
        (LeftRightImagery(), {"return_epochs": True}),
        (FilterBankLeftRightImagery(), {}),
    ],
)
def test_mixed_all_dropped_and_valid_runs_succeed(paradigm, kwargs):
    """A run where all epochs are dropped is skipped cleanly when another run succeeds."""
    ds = FakeDataset(
        n_sessions=1,
        n_runs=2,
        n_events=[5, 5],
        duration=30,
        event_list=["left_hand", "right_hand"],
        paradigm="imagery",
    )
    orig = ds._get_single_subject_data

    def _bad_first_run(s):
        data = orig(s)
        r0 = data["0"]["0"]
        r0.set_annotations(mne.Annotations([0.0], [r0.times[-1]], ["BAD_artifact"]))
        return data

    ds._get_single_subject_data = _bad_first_run
    X, y, meta = paradigm.get_data(ds, subjects=[1], **kwargs)
    assert len(X) == len(y) == len(meta) == 5
    assert set(meta["run"]) == {"1"}


@pytest.mark.parametrize(
    "paradigm,n_bands",
    [(MotorImagery(), 1), (FilterBankMotorImagery(filters=[[8, 12], [12, 16]]), 2)],
)
def test_return_epochs_no_concatenate_and_cache(tmp_path, paradigm, n_bands):
    """concatenate=False returns per-run BaseEpochs and preserves preload=False on cache."""
    from moabb.datasets.base import CacheConfig

    ds = FakeDataset(paradigm="imagery", n_sessions=1, n_runs=2, n_events=6, seed=42)
    kw = {"subjects": [1], "return_epochs": True}
    save_cfg = CacheConfig(save_epochs=True, use=True, path=tmp_path)
    read_cfg = CacheConfig(use=True, path=tmp_path)
    _, y0, m0 = paradigm.get_data(ds, concatenate=False, cache_config=save_cfg, **kw)
    eps, y, meta = paradigm.get_data(ds, concatenate=False, cache_config=read_cfg, **kw)
    assert isinstance(eps, list) and len(eps) == 2
    np.testing.assert_array_equal(y, y0)
    pd.testing.assert_frame_equal(meta, m0)
    if n_bands == 1:
        assert all(isinstance(e, BaseEpochs) and not e.preload for e in eps)
        cat, yc, mc = paradigm.get_data(ds, concatenate=True, cache_config=read_cfg, **kw)
        assert isinstance(cat, BaseEpochs) and cat.preload
        np.testing.assert_array_equal(y, yc)
        pd.testing.assert_frame_equal(meta, mc)
        pd.testing.assert_frame_equal(
            pd.concat([e.metadata for e in eps], ignore_index=True), meta
        )
        np.testing.assert_allclose(
            np.concatenate([e.get_data() for e in eps]), cat.get_data()
        )
    else:
        with pytest.raises(ValueError, match="several filters"):
            paradigm.get_data(ds, concatenate=True, **kw)
        assert all(
            len(r) == n_bands
            and all(isinstance(e, BaseEpochs) and not e.preload for e in r)
            for r in eps
        )
        X_arr, _, _ = paradigm.get_data(ds, subjects=[1], return_epochs=False)
        for b in range(n_bands):
            pd.testing.assert_frame_equal(
                pd.concat([r[b].metadata for r in eps], ignore_index=True), meta
            )
            data = np.concatenate([r[b].get_data() for r in eps])
            np.testing.assert_allclose(data * ds.unit_factor, X_arr[..., b], rtol=1e-5)


@pytest.mark.parametrize(
    "re,rr,match",
    [
        (False, False, "only supported when return_epochs=True"),
        (False, True, "only supported when return_epochs=True"),
        (True, True, "Select only return_epochs or return_raws"),
    ],
)
def test_return_epochs_no_concatenate_invalid_arguments(re, rr, match):
    """concatenate=False requires return_epochs=True and return_raws=False."""
    ds = FakeDataset(paradigm="imagery", n_sessions=1, n_runs=1, n_events=6, seed=42)
    with pytest.raises(ValueError, match=match):
        MotorImagery().get_data(
            ds, [1], return_epochs=re, return_raws=rr, concatenate=False
        )


def test_return_epochs_no_concatenate_heterogeneous_and_resampled_cache(tmp_path):
    """concatenate=False allows heterogeneous recordings and skips cropping cached epochs."""
    from moabb.datasets.base import CacheConfig

    eps, y, meta = LeftRightImagery().get_data(
        _two_systems(), return_epochs=True, concatenate=False
    )
    assert len(eps) == 4 and sum(len(ep) for ep in eps) == len(y) == len(meta)
    assert {len(ep.ch_names) for ep in eps} == {3, 4}
    assert {ep.info["sfreq"] for ep in eps} == {128.0, 256.0}

    ds = FakeDataset(
        ["left_hand", "right_hand"],
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        n_events=6,
        duration=60,
        paradigm="imagery",
        seed=7,
        code="MixedRateCacheTest",
    )
    orig = ds._get_single_subject_data
    ds._get_single_subject_data = lambda s: (
        setattr(ds, "sfreq", 250 if s == 1 else 256) or orig(s)
    )
    kw = {"subjects": [1, 2], "return_epochs": True, "concatenate": False}
    p = LeftRightImagery(resample=128)
    p.get_data(
        ds, cache_config=CacheConfig(save_epochs=True, use=True, path=tmp_path), **kw
    )
    cached, _, _ = p.get_data(ds, cache_config=CacheConfig(use=True, path=tmp_path), **kw)
    assert len(cached) == 2 and all(not ep.preload for ep in cached)
    assert [len(ep.times) for ep in cached] == [385, 384]
