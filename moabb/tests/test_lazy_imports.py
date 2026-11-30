"""Tests for lazy imports across MOABB packages (Issue #1153)."""

import subprocess
import sys

import pytest

import moabb


def _run_python(code: str) -> str:
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def test_import_moabb_is_lazy():
    """Importing top-level moabb should not pull heavy subpackages or third-party libs."""
    out = _run_python(
        """
import sys
import moabb

eager = [
    m for m in (
        "moabb.datasets",
        "moabb.paradigms",
        "moabb.evaluations",
        "moabb.pipelines",
        "moabb.analysis",
        "moabb.utils",
        "sklearn",
        "pyriemann",
        "matplotlib",
    )
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_import_single_dataset_is_lazy():
    """Importing one dataset must not import all other dataset modules or heavy optional deps."""
    out = _run_python(
        """
import sys
from moabb.datasets import BNCI2014_001

eager = [
    m for m in (
        "moabb.datasets.physionet_mi",
        "moabb.datasets.gigadb",
        "moabb.datasets.schirrmeister2017",
        "moabb.datasets.compound_dataset",
        "moabb.paradigms",
        "moabb.evaluations",
        "matplotlib",
        "mne_bids",
        "nemar",
        "h5py",
        "pycountry",
        "sklearn",
    )
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_import_dataset_list_skips_heavy_optional_deps():
    """Building dataset_list should not import mne_bids, nemar, pycountry, or sklearn."""
    out = _run_python(
        """
import sys
from moabb.datasets.utils import dataset_list

assert len(dataset_list) > 200
eager = [
    m for m in (
        "mne_bids",
        "nemar",
        "pycountry",
        "sklearn",
        "codecarbon",
    )
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_import_single_paradigm_is_lazy():
    """Importing LeftRightImagery must not import unrelated paradigms or initialize dataset_list."""
    out = _run_python(
        """
import sys
from moabb.paradigms import LeftRightImagery

eager = [
    m for m in (
        "moabb.paradigms.p300",
        "moabb.paradigms.ssvep",
        "moabb.paradigms.cvep",
        "moabb.datasets.physionet_mi",
        "moabb.datasets.gigadb",
    )
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_lazy_attributes_and_dir():
    """All top-level and subpackage lazy exports resolve and appear in dir()."""
    assert callable(moabb.benchmark)
    assert callable(moabb.set_log_level)
    assert "datasets" in dir(moabb)
    assert "paradigms" in dir(moabb)
    assert "BNCI2014_001" in dir(moabb.datasets)
    assert "LeftRightImagery" in dir(moabb.paradigms)
    assert "WithinSessionEvaluation" in dir(moabb.evaluations)
    assert "FilterBank" in dir(moabb.pipelines)
    assert "Results" in dir(moabb.analysis)

    with pytest.raises(AttributeError, match="DemonsP300 has been removed"):
        _ = moabb.datasets.DemonsP300

    with pytest.raises(AttributeError, match="braindecode"):
        _ = moabb.pipelines.KerasEEGNet_8_2


def test_import_evaluations_and_analysis_skips_optional_deps():
    """Importing evaluations and analysis should not import optuna, h5py, or pyriemann."""
    out = _run_python(
        """
import sys
from moabb.evaluations import WithinSessionEvaluation
from moabb.analysis import Results

eager = [
    m for m in ("optuna", "h5py", "pyriemann", "codecarbon", "moabb.pipelines.classification")
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_pipeline_requires_epochs_does_not_import_classification():
    """_pipeline_requires_epochs must not import moabb.pipelines.classification when unused."""
    out = _run_python(
        """
import sys
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from moabb.evaluations.utils import _pipeline_requires_epochs

pipe = make_pipeline(DummyClassifier())
assert _pipeline_requires_epochs(pipe) is False
assert "moabb.pipelines.classification" not in sys.modules
assert "pyriemann" not in sys.modules
print("ok")
"""
    )
    assert out == "ok"


def test_single_dataset_metadata_lookup_is_lazy():
    """Looking up metadata for one dataset must not import all 200+ dataset modules."""
    out = _run_python(
        """
import sys
from moabb.datasets import BNCI2014_001
from moabb.datasets.metadata import DATASET_METADATA_CATALOG

meta = BNCI2014_001().metadata
assert meta.acquisition.sampling_rate == 250.0
assert DATASET_METADATA_CATALOG._catalog is None
assert "moabb.datasets.physionet_mi" not in sys.modules
assert "moabb.datasets.schirrmeister2017" not in sys.modules
print("ok")
"""
    )
    assert out == "ok"


def test_import_moabb_does_not_load_benchmark_module():
    """Plain `import moabb` must not load moabb.benchmark or its heavy deps."""
    out = _run_python(
        """
import sys
import moabb

eager = [
    m for m in (
        "moabb.benchmark",
        "pandas",
        "mne",
    )
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""


def test_benchmark_resolves_lazily():
    """`benchmark` stays importable from the top level and listed in dir(moabb)."""
    out = _run_python(
        """
import sys
import moabb

assert "benchmark" in dir(moabb)
assert "moabb.benchmark" not in sys.modules
from moabb import benchmark
assert callable(benchmark)
assert "moabb.benchmark" in sys.modules
print("ok")
"""
    )
    assert out == "ok"


def test_benchmark_function_wins_over_submodule_first_import():
    """Importing moabb.benchmark first must not shadow the benchmark function."""
    out = _run_python(
        """
import moabb.benchmark
import moabb

assert callable(moabb.benchmark)
from moabb import benchmark
assert benchmark is moabb.benchmark
print("ok")
"""
    )
    assert out == "ok"


def test_import_style_and_chance_level_is_lazy():
    """Importing style and chance_level must not eagerly import seaborn, pyplot, or scipy.stats."""
    out = _run_python(
        """
import sys
import moabb.analysis.style as style
import moabb.analysis.chance_level as cl

assert len(style.get_moabb_palette(3)) == 3
eager = [
    m for m in ("seaborn", "matplotlib.pyplot", "scipy.stats")
    if m in sys.modules
]
print(",".join(eager))
"""
    )
    assert out == ""
