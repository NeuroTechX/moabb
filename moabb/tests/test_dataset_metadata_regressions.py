"""Regression tests for dataset definitions that the 2026 metadata enrichment (#868, #974) got wrong, found by
diffing every dataset definition between v1.4.3 and develop and checking each change against the datasets'
own descriptions and papers (October 2026).

No data is downloaded: the tests read the class definitions only.
"""

import pytest

from moabb.datasets import (
    BNCI2014_002,
    BNCI2014_004,
    BNCI2014_008,
    BNCI2014_009,
    BNCI2015_004,
    BI2015b,
    Forenzo2023,
    Wang2016,
)
from moabb.paradigms import MotorImagery


def test_bnci2015_004_tasks_and_window():
    """BNCI 2015-004 (Scherer et al. 2015): five mental tasks WORD, SUB, NAV, HAND, FEET, coded 1-5 in that
    order in the .mat files; the cue is shown at 3 s and imagery lasts until 10 s of each trial."""
    ds = BNCI2015_004()
    assert ds.event_id == {
        "word_ass": 1,
        "subtraction": 2,
        "navigation": 3,
        "right_hand": 4,
        "feet": 5,
    }
    assert ds.interval == [3, 10]
    assert BNCI2015_004.METADATA.experiment.events == ds.event_id
    # the right-hand vs feet motor-imagery task of the MOABB benchmark must accept the dataset again
    assert MotorImagery(events=["right_hand", "feet"], n_classes=2).is_valid(ds)
    doc = " ".join(BNCI2015_004.__doc__.split())
    assert "word association (WORD)" in doc
    assert "multiplication" not in doc


def test_wang2016_has_35_subjects():
    """Wang et al. 2017: 35 subjects, files S01.mat to S35.mat on the Zenodo record."""
    ds = Wang2016()
    assert ds.subject_list == list(range(1, 36))
    assert Wang2016.METADATA.participants.n_subjects == 35


def test_bnci2014_002_doi():
    """BNCI 2014-002 is Steyrl et al. 2016, Biomed. Tech. 61(1), not the 2012 Soft Computing review."""
    assert BNCI2014_002().doi == "10.1515/bmt-2014-0117"


@pytest.mark.parametrize(
    "dataset_cls", [BNCI2014_002, BNCI2014_004, BNCI2014_008, BNCI2014_009, BI2015b]
)
def test_metadata_events_match_constructor(dataset_cls):
    """METADATA.experiment.events must name and code the classes the loader exposes (the constructor's
    event_id), not the raw GDF codes or another spelling of the class names."""
    ds = dataset_cls()
    assert dataset_cls.METADATA.experiment.events == ds.event_id


def test_forenzo_lr_targets():
    """KiltHub 23677098 assigns target 1 to right and 2 to left."""
    assert Forenzo2023().event_id == {"right_hand": 1, "left_hand": 2}


def test_mainsah2025_physionet_paper_dois():
    """bigP3BCI associated_paper_doi entries must match PhysioNet 10.13026/0byy-ry86."""
    from moabb.datasets import mainsah2025

    expected = {
        "B": "10.1007/978-3-642-21852-1_54",
        "G": "10.3217/978-3-85125-378-8-80",
        "L": "10.1177/1550059417737443",
        "M": "10.1109/TBME.2026.3751654",
        "N": "10.1088/1741-2560/13/6/066018",
        "O": "10.1088/1741-2560/8/2/025024",
        "P": "10.1080/10447318.2011.535754",
        "Q": "10.1016/j.clinph.2017.07.397",
        "R": "10.1080/2326263X.2018.1433776",
        "S1": "10.1088/1741-2552/aaff22",
        "S2": "10.1088/1741-2552/aaff22",
    }
    for study, doi in expected.items():
        cls = getattr(mainsah2025, f"Mainsah2025_{study}")
        assert cls.METADATA.documentation.related_paper_dois == [doi]
