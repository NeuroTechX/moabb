import logging

import pytest

from moabb.datasets.fake import FakeDataset
from moabb.evaluations import CrossSessionEvaluation
from moabb.paradigms import MotorImagery


def test_verbose_warning(caplog):
    # Setup
    dataset = FakeDataset(n_sessions=1, n_subjects=2)
    paradigm = MotorImagery()

    # We expect a warning because n_sessions=1 < 2 required for CrossSessionEvaluation
    # And subsequently an Exception because no datasets left

    with pytest.raises(Exception, match="No datasets left"):
        with caplog.at_level(logging.WARNING):
            CrossSessionEvaluation(paradigm=paradigm, datasets=[dataset])

    # Check if warning was logged with specific incompatibility reason
    assert "not compatible with CrossSessionEvaluation" in caplog.text
    assert "requires at least 2 sessions" in caplog.text


def test_verbose_error_suppression(caplog):
    # Setup
    dataset = FakeDataset(n_sessions=1, n_subjects=2)
    paradigm = MotorImagery()

    # We expect an Exception because no datasets left, but NO warning if verbose='ERROR'
    with pytest.raises(Exception, match="No datasets left"):
        with caplog.at_level(logging.WARNING):
            # Passing verbose="ERROR" should suppress the warning
            CrossSessionEvaluation(paradigm=paradigm, datasets=[dataset], verbose="ERROR")

    # Check if warning was suppressed
    assert "not compatible with CrossSessionEvaluation" not in caplog.text


def test_verbose_false_warning(caplog):
    # Setup
    dataset = FakeDataset(n_sessions=1, n_subjects=2)
    paradigm = MotorImagery()

    # MNE style: verbose=False implies WARNING level, so warning should STILL appear
    with pytest.raises(Exception, match="No datasets left"):
        with caplog.at_level(
            logging.INFO
        ):  # Set to INFO to see if behavior is consistent
            CrossSessionEvaluation(paradigm=paradigm, datasets=[dataset], verbose=False)

    # Check if warning was logged (since verbose=False -> WARNING) with new specific message
    assert "not compatible with CrossSessionEvaluation" in caplog.text
    assert "requires at least 2 sessions" in caplog.text


def test_auto_selected_datasets_filtered_quietly(caplog):
    """Datasets pulled from paradigm.datasets are dropped at INFO, not WARNING (#862)."""
    from moabb.paradigms import FakeImageryParadigm

    class OneSessionParadigm(FakeImageryParadigm):
        @property
        def datasets(self):
            return [
                FakeDataset(["left_hand", "right_hand"], n_sessions=1, n_subjects=2),
                FakeDataset(["left_hand", "right_hand"], n_sessions=2, n_subjects=2),
            ]

    with caplog.at_level(logging.INFO, logger="moabb"):
        CrossSessionEvaluation(paradigm=OneSessionParadigm())

    filtered = [r for r in caplog.records if "not compatible with" in r.getMessage()]
    assert filtered and all(r.levelno == logging.INFO for r in filtered)


def test_verbose_decorator_without_verbose_parameter():
    """@verbose works on functions that do not declare a verbose parameter."""
    from moabb.utils import verbose

    @verbose
    def _add(a, b):
        return a + b

    assert _add(2, 3) == 5
