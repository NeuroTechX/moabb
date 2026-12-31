"""Trial counts of the dataset summary tables (``moabb/datasets/summary_*.csv``).

``#Trials / class`` counts the trials of one subject over all of that subject's
sessions and runs. ``_compute_n_trials`` therefore returns trials per subject,
the bubble size of :func:`moabb.analysis.plotting.dataset_bubble_plot` must not
multiply it by ``#Sessions`` again, and ``Total_trials`` (all subjects together)
must stay close to ``#Subj x #Classes x #Trials / class``.
"""

import math

import pytest

import moabb.datasets as moabb_datasets
from moabb.analysis._utils import _compute_n_trials
from moabb.analysis.plotting import _get_dataset_parameters, get_bubble_size
from moabb.datasets.base import get_summary_table


# Median number of trials per subject (all sessions and runs together, classes
# of the summary table) and median number of sessions per subject, measured on
# every subject with MOABB's own paradigms in the October 2026 benchmark rerun:
# within-session result rows (trials of each session, summed per subject) for
# motor imagery and SSVEP, epoch counts of ``P300().get_data`` for P300.
# ``#Sessions`` starts with the sessions of that median subject.
VERIFIED_TRIALS_PER_SUBJECT = {
    # motor imagery
    "AlexMI": (60, 1),
    "BNCI2014_001": (576, 2),
    "BNCI2014_002": (160, 1),
    "BNCI2014_004": (720, 5),
    "BNCI2015_001": (400, 2),
    "Cho2017": (200, 1),
    "GrosseWentrup2009": (300, 1),
    "Lee2019_MI": (200, 2),
    "PhysionetMI": (90, 1),
    "Schirrmeister2017": (1040, 1),
    "Shin2017A": (60, 3),
    "Weibo2014": (560, 1),
    "Zhou2016": (443, 3),
    # SSVEP
    "Kalunga2016": (64, 1),
    "Lee2019_SSVEP": (200, 2),
    "MAMEM1": (115, 1),
    "MAMEM2": (125, 1),
    "MAMEM3": (125, 1),
    "Nakanishi2015": (180, 1),
    "Wang2016": (240, 1),
    # P300 (non-target + target epochs)
    "BI2012": (766, 1),
    # subjects 1-7: 3,840 epochs over 8 sessions; subjects 8-24: 480 in 1
    "BI2013a": (480, 1),
    # 420 to 1,788 epochs per subject (subject 1: 1,188)
    "BI2014a": (892, 1),
    "BI2014b": (228, 1),
    # 972 to 4,956 epochs per subject (subject 1)
    "BI2015a": (1512, 3),
    "BI2015b": (2640, 1),
    "BNCI2014_008": (4200, 1),
    "BNCI2014_009": (1728, 3),
    "BNCI2015_003": (1800, 1),
    "Cattan2019_VR": (1440, 2),
    "EPFLP300": (3290, 4),
    "Huebner2017": (12850, 3),
    "Huebner2018": (14280, 3),
    "Lee2019_ERP": (8280, 2),
    # one pseudo-session per trial of 90 tones: 60 trials (80 for subject 1)
    "Sosulski2019": (5400, 60),
}

# Rows whose Total_trials is still not about #Subj x #Classes x #Trials / class.
# Neither the data nor the dataset's documentation gives their counts per
# subject yet; remove a row from this set once fixed.
UNVERIFIED_TOTAL_TRIALS = {
    "BNCI2003_004",  # the loader keeps only the labelled cues
    "BNCI2020_001",  # rest events per subject are not documented
    "Beetl2021_A",  # training trials per subject are not documented
    "Kaya2018",  # variable number of trials per session
    "Stieger2021",  # 450 trials per session for all classes together
}


def _dataset_parameters(name):
    return _get_dataset_parameters(getattr(moabb_datasets, name)())


@pytest.mark.parametrize("name", sorted(VERIFIED_TRIALS_PER_SUBJECT))
def test_compute_n_trials_is_trials_per_subject(name):
    expected, sessions = VERIFIED_TRIALS_PER_SUBJECT[name]
    dataset = getattr(moabb_datasets, name)()
    n_trials = _compute_n_trials(dataset._summary_table, dataset.paradigm)
    assert n_trials == pytest.approx(expected, rel=0.1), (
        f"{name}: the summary table gives {n_trials} trials per subject, "
        f"the data {expected} over {sessions} session(s)"
    )


@pytest.mark.parametrize("name", sorted(VERIFIED_TRIALS_PER_SUBJECT))
def test_bubble_size_counts_each_trial_once(name):
    expected, sessions = VERIFIED_TRIALS_PER_SUBJECT[name]
    _, _, _, n_sessions, n_trials, trial_len = _dataset_parameters(name)
    count = get_bubble_size("count", n_sessions, n_trials, trial_len)
    duration = get_bubble_size("duration", n_sessions, n_trials, trial_len)
    assert count == n_trials
    assert count == pytest.approx(expected, rel=0.1), (
        f"{name}: bubble of {count} trials, the data {expected} per subject "
        f"over {sessions} session(s)"
    )
    assert duration == pytest.approx(n_trials * trial_len)


@pytest.mark.parametrize("name", sorted(VERIFIED_TRIALS_PER_SUBJECT))
def test_sessions_is_that_of_a_typical_subject(name):
    # The plots read the first integer of ``#Sessions``: when the number of
    # sessions varies, the cell must start with that of the median subject,
    # e.g. "1 (8 for subjects 1-7)".
    _, sessions = VERIFIED_TRIALS_PER_SUBJECT[name]
    _, _, _, n_sessions, _, _ = _dataset_parameters(name)
    assert n_sessions == sessions, (
        f"{name}: #Sessions gives {n_sessions} sessions, the median subject "
        f"has {sessions}"
    )


def test_bubble_size_does_not_depend_on_sessions():
    # BNCI2014_004: 720 trials per subject over 5 sessions, not 5 x 720.
    sizes = {
        get_bubble_size("count", n_sessions, n_trials=720, trial_len=4.5)
        for n_sessions in (1, 2, 5)
    }
    assert sizes == {720}
    assert get_bubble_size("duration", 5, n_trials=720, trial_len=4.5) == 3240.0
    with pytest.raises(ValueError):
        get_bubble_size("area", 1, n_trials=720, trial_len=4.5)


@pytest.mark.parametrize("paradigm", ["imagery", "cognitive", "imagined_speech"])
def test_total_trials_matches_trials_per_subject(paradigm):
    table = get_summary_table(paradigm)
    inconsistent = {}
    columns = ("#Subj", "#Classes", "#Trials / class", "Total_trials")
    for name, row in table.iterrows():
        try:
            subj, n_classes, per_class, total = (float(row[col]) for col in columns)
        except (TypeError, ValueError):  # "varies", ranges
            continue
        if any(math.isnan(v) for v in (subj, n_classes, per_class, total)):
            continue
        ratio = total / (subj * n_classes * per_class)
        if not 0.8 <= ratio <= 1.25:
            inconsistent[name] = round(ratio, 3)
    unexpected = {
        k: v for k, v in inconsistent.items() if k not in UNVERIFIED_TOTAL_TRIALS
    }
    assert not unexpected, (
        "Total_trials must be about #Subj x #Classes x #Trials / class "
        f"(Total_trials / product): {unexpected}"
    )
    fixed = (UNVERIFIED_TOTAL_TRIALS & set(table.index)) - set(inconsistent)
    assert not fixed, f"Now consistent, remove from UNVERIFIED_TOTAL_TRIALS: {fixed}"


def test_generate_summary_table_from_metadata():
    """Summary rows and tables can be generated directly from class METADATA."""
    from moabb.analysis.plotting import _get_dataset_parameters
    from moabb.datasets import (
        BNCI2014_001,
        BNCI2014_008,
        Cattan2019_PHMD,
        Kalunga2016,
        Shin2017B,
        Thielen2015,
    )
    from moabb.datasets.base import (
        _SUMMARY_COLUMNS_BY_PARADIGM,
        generate_summary_table,
        get_summary_table,
        summary_row_from_metadata,
    )

    for cls in (
        BNCI2014_001,
        BNCI2014_008,
        Kalunga2016,
        Thielen2015,
        Cattan2019_PHMD,
        Shin2017B,
    ):
        ds = cls()
        row = summary_row_from_metadata(ds)
        assert (row["#Subj"], row["#Sessions"], row["#Chan"], row["Freq (Hz)"]) == (
            len(ds.all_subjects),
            ds.n_sessions,
            ds.metadata.acquisition.channel_types["eeg"],
            int(ds.metadata.acquisition.sampling_rate),
        )
        if ds.paradigm != "rstate" and row.get("#Trials / class") != "varies":
            assert _compute_n_trials(row, ds.paradigm) > 0

    df_mi = get_summary_table("imagery", from_metadata=True)
    assert list(df_mi.columns) == _SUMMARY_COLUMNS_BY_PARADIGM["imagery"]
    assert tuple(
        df_mi.loc["BNCI2014_001", ["#Subj", "#Chan", "#Trials / class", "Total_trials"]]
    ) == (9, 22, 144, 5184)
    assert float(df_mi.loc["Ma2022", "Total_trials"]) == 10408
    df_sub = generate_summary_table("p300", datasets=[BNCI2014_008])
    assert (list(df_sub.index), df_sub.loc["BNCI2014_008", "#Subj"]) == (
        ["BNCI2014_008"],
        8,
    )
    assert _get_dataset_parameters(BNCI2014_001()) == (
        "BNCI2014_001",
        "imagery",
        9,
        2,
        576,
        4.0,
    )


def test_metaclass_synthesizes_summary_table_from_metadata():
    """A custom BaseDataset with METADATA gets _summary_table without a CSV entry."""
    from moabb.analysis.plotting import _get_dataset_parameters
    from moabb.datasets.base import BaseDataset
    from moabb.datasets.metadata.schema import (
        AcquisitionMetadata,
        DatasetMetadata,
        DataStructureMetadata,
        ExperimentMetadata,
        ParticipantMetadata,
    )

    class CustomMetadataDataset(BaseDataset):
        """Custom dataset docstring."""

        METADATA = DatasetMetadata(
            acquisition=AcquisitionMetadata(
                sampling_rate=250.0, channel_types={"eeg": 16, "eog": 2}
            ),
            participants=ParticipantMetadata(n_subjects=5),
            experiment=ExperimentMetadata(
                paradigm="imagery",
                n_classes=2,
                events={"left_hand": 1, "right_hand": 2},
                trial_duration=4.0,
            ),
            data_structure=DataStructureMetadata(
                n_trials_per_class={"left_hand": 60, "right_hand": 60}
            ),
            sessions_per_subject=2,
            runs_per_session=3,
        )

        def __init__(self):
            super().__init__(
                subjects=[1, 2, 3, 4, 5],
                sessions_per_subject=2,
                events={"left_hand": 1, "right_hand": 2},
                code="CustomMetadataDataset",
                interval=[0, 4],
                paradigm="imagery",
            )

        def _get_single_subject_data(self, subject):
            return {}

        def data_path(
            self, subject, path=None, force_update=False, update_path=None, verbose=None
        ):
            return []

    st = CustomMetadataDataset._summary_table
    assert ".. admonition:: Dataset summary" in (CustomMetadataDataset.__doc__ or "")
    assert (
        st["#Subj"],
        st["#Chan"],
        st["#Classes"],
        st["#Trials / class"],
        st["Total_trials"],
    ) == (5, 16, 2, 60, 600)
    assert _get_dataset_parameters(CustomMetadataDataset()) == (
        "CustomMetadataDataset",
        "imagery",
        5,
        2,
        120,
        4.0,
    )


def test_summary_row_from_bids_sidecars(tmp_path):
    """summary_row_from_bids computes exact summary stats from BIDS events & sidecars."""
    from moabb.datasets.base import summary_row_from_bids

    for sub in ("01", "02"):
        eeg_dir = tmp_path / f"sub-{sub}" / "ses-01" / "eeg"
        eeg_dir.mkdir(parents=True)
        stem = f"sub-{sub}_ses-01_task-P300_run-01"
        (eeg_dir / f"{stem}_eeg.json").write_text('{"SamplingFrequency": 512.0}')
        (eeg_dir / f"{stem}_channels.tsv").write_text(
            "name\ttype\tunits\nFz\tEEG\tuV\nCz\tEEG\tuV\nPz\tEEG\tuV\nVEOG\tEOG\tuV\n"
        )
        rows = ["onset\tduration\ttrial_type\tvalue"]
        rows.extend(f"{i * 1.0}\t0.8\tTarget\t1" for i in range(1, 11))
        rows.extend(f"{i * 1.0}\t0.8\tNonTarget\t2" for i in range(11, 61))
        (eeg_dir / f"{stem}_events.tsv").write_text("\n".join(rows) + "\n")

    class _DummyP300:
        paradigm = "p300"
        event_id = {"Target": 1, "NonTarget": 2}
        interval = [0, 0.8]
        all_subjects = [1, 2]
        n_sessions = 1

    row = summary_row_from_bids(tmp_path, dataset=_DummyP300())
    assert row == {
        "#Subj": 2,
        "#Chan": 3,
        "#Trials / class": "50 NT / 10 T",
        "Trials length (s)": 0.8,
        "Freq (Hz)": 512,
        "#Sessions": 1,
        "Epoch time (min)": 1.6,
    }
    assert _compute_n_trials(row, "p300") == 60


@pytest.mark.parametrize(
    "channels,count_json,expected",
    [
        ("name\ttype\nFz\t eeg \nVEOG\teOg\n", 8, 1),
        ("name\ttype\nVEOG\tEOG\nEKG\tECG\n", 8, 0),
        ("name\nFz\nCz\nEKG\n", 2, 2),
        ("name\ttype\nFz\tEEG\nCz\tn/a\n", 2, 2),
    ],
)
def test_bids_summary_channel_count_precedence(tmp_path, channels, count_json, expected):
    from moabb.datasets.base import summary_row_from_bids

    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    stem = "sub-01_task-test"
    (eeg / f"{stem}_events.tsv").write_text("onset\tduration\ttrial_type\n0\t1\tgo\n")
    (eeg / f"{stem}_channels.tsv").write_text(channels)
    (eeg / f"{stem}_eeg.json").write_text(
        f'{{"SamplingFrequency": 256, "EEGChannelCount": {count_json}}}'
    )
    assert summary_row_from_bids(tmp_path)["#Chan"] == expected


def test_bids_summary_uses_matching_recording_or_raw_header(tmp_path, monkeypatch):
    import mne
    import mne_bids
    import numpy as np

    from moabb.datasets.base import summary_row_from_bids

    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    stem = "sub-01_task-test_run-01"
    (eeg / f"{stem}_eeg.edf").touch()
    (eeg / f"{stem}_events.tsv").write_text("onset\tduration\ttrial_type\n0\t1\tgo\n")
    unrelated = "sub-01_task-test_run-02"
    (eeg / f"{unrelated}_channels.tsv").write_text("name\ttype\nPz\tEEG\n")
    (eeg / f"{unrelated}_eeg.json").write_text('{"SamplingFrequency": 999}')
    names = ["Cz", "Pz", "hEo", "vEo", "EKG", "Trigger", "vEOGu", "EMG", "EMG2"]
    types = ["eeg"] * 7 + ["emg", "misc"]
    raw = mne.io.RawArray(np.zeros((len(names), 1)), mne.create_info(names, 250, types))

    def read_header(bp, **kwargs):
        assert bp.run == "01"
        return raw

    monkeypatch.setattr(mne_bids, "read_raw_bids", read_header)
    row = summary_row_from_bids(tmp_path)
    assert (row["#Chan"], row["Freq (Hz)"]) == (2, 250)


def test_bids_summary_sidecar_only_recordings_stay_separate(tmp_path):
    from moabb.datasets.base import summary_row_from_bids

    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    (eeg / "sub-01_task-test_run-01_channels.tsv").write_text("name\ttype\nFz\tEEG\n")
    (eeg / "sub-01_task-test_run-02_eeg.json").write_text(
        '{"SamplingFrequency": 999, "EEGChannelCount": 64}'
    )
    row = summary_row_from_bids(tmp_path)
    assert (row.get("#Chan"), row.get("Freq (Hz)")) in {(1, None), (64, 999)}


@pytest.mark.parametrize(
    "paradigm",
    ["imagery", "cognitive", "imagined_speech", "p300", "ssvep", "cvep", "rstate"],
)
def test_summary_tables_include_consistent_epoch_time(paradigm):
    """Every summary CSV has an 'Epoch time (min)' column matching its trial counts."""
    from moabb.analysis._utils import _compute_epoch_time_min
    from moabb.datasets.base import _clean_num

    table = get_summary_table(paradigm)
    assert "Epoch time (min)" in table.columns
    for name, row in table.iterrows():
        expected = _compute_epoch_time_min(row.to_dict(), paradigm)
        actual = row["Epoch time (min)"]
        if expected is None:
            assert str(actual).strip() == "varies", (
                f"{name} ({paradigm}): expected 'varies', got {actual!r}"
            )
        else:
            assert float(actual) == pytest.approx(
                float(_clean_num(expected)), abs=1e-2
            ), f"{name} ({paradigm}): CSV has {actual!r}, expected {expected}"


@pytest.mark.parametrize(
    "name,expected_min",
    [
        # imagery: 5184 trials * 4.0 s / 60 = 345.6 min
        ("BNCI2014_001", 345.6),
        # imagery with variable per-class counts but known Total_trials: 7156 * 5 / 60
        ("Kumar2024", 596.33),
        # imagery with unknown Total_trials -> varies
        ("BNCI2022_001", "varies"),
        # p300: 8 subj * (3500 + 700) * 1.0 s / 60 = 560 min
        ("BNCI2014_008", 560.0),
        # p300 with reversed "T / NT" order: 14 * (168 + 4032) * 1.0 / 60 = 980 min
        ("Zheng2020", 980.0),
        # p300 with approximate "~NT / ~T": 11 * (130 + 65) * 1.7 / 60 = 60.78 min
        ("Kojima2024A", 60.78),
        # ssvep: 12 subj * 4 classes * 16 trials/class * 2.0 s / 60 = 25.6 min
        ("Kalunga2016", 25.6),
        # cvep: 12 subj * 36 trial classes * 3 trials/class * 4.2 s / 60 = 90.72 min
        ("Thielen2015", 90.72),
        # cvep with per-class slash counts: 12 * (15+15+15+15) * 2.2 / 60 = 26.4 min
        ("CastillosCVEP100", 26.4),
        # cvep with multi-value trial lengths & trial count ranges -> varies
        ("MartinezCagigal2023Pary", "varies"),
        # rstate: 12 subj * 2 classes * 5 blocks/class * 60 s / 60 = 120 min
        ("Cattan2019_PHMD", 120.0),
        # cognitive: 1740 trials * 10.0 s / 60 = 290 min
        ("Shin2017B", 290.0),
    ],
)
def test_real_datasets_epoch_time_known_values(name, expected_min):
    """Independent hand-computed epoch time checks across all paradigms."""
    ds_cls = getattr(moabb_datasets, name)
    actual = ds_cls._summary_table["Epoch time (min)"]
    if expected_min == "varies":
        assert actual == "varies"
    else:
        assert float(actual) == pytest.approx(expected_min, abs=1e-2)


def test_p300_compute_n_trials_handles_reversed_and_tilde():
    """_compute_n_trials sums both T and NT when order is reversed or prefixed with ~."""
    assert _compute_n_trials({"#Trials / class": "168 T / 4032 NT"}, "p300") == 4200
    assert _compute_n_trials({"#Trials / class": "~130 NT / ~65 T"}, "p300") == 195
    assert _compute_n_trials({"#Trials / class": "~875 NT / ~856 T"}, "p300") == 1731


def test_summary_time_info_fake_dataset_and_bids_raw_duration(tmp_path):
    """FakeDataset metadata fallback, BIDS raw+epoch times, partial sidecars, and scaling."""
    from moabb.datasets.base import (
        build_summary_row,
        format_row,
        generate_summary_table,
        summary_row_from_bids,
        summary_row_from_metadata,
    )
    from moabb.datasets.fake import FakeDataset

    # Offline FakeDataset has unknown trial counts -> "varies", never crashes,
    # and format_row does not append "min" to "varies".
    fake_offline = FakeDataset(n_subjects=4, n_sessions=2, n_runs=1, duration=120)
    offline_row = summary_row_from_metadata(fake_offline)
    assert offline_row["Epoch time (min)"] == "varies"
    assert "Raw time (min)" not in offline_row
    admonition, _ = format_row(offline_row, horizontal=False)
    assert "varies min" not in admonition

    # BIDS sidecars with RecordingDuration produce both Epoch time (min) and Raw time (min).
    for sub in ("01", "02"):
        eeg = tmp_path / "complete" / f"sub-{sub}" / "ses-01" / "eeg"
        eeg.mkdir(parents=True)
        stem = f"sub-{sub}_ses-01_task-imagery_run-01"
        (eeg / f"{stem}_eeg.json").write_text(
            '{"SamplingFrequency": 250.0, "EEGChannelCount": 8, "RecordingDuration": 300.0}'
        )
        rows = ["onset\tduration\ttrial_type"]
        rows.extend(f"{i * 5.0}\t3.0\tleft_hand" for i in range(10))
        rows.extend(f"{(i + 10) * 5.0}\t3.0\tright_hand" for i in range(10))
        (eeg / f"{stem}_events.tsv").write_text("\n".join(rows) + "\n")

    class _DummyMI:
        paradigm = "imagery"
        event_id = {"left_hand": 1, "right_hand": 2}
        interval = [0, 3]
        all_subjects = [1, 2, 3, 4]  # 4 total subjects vs 2 in BIDS
        n_sessions = 1

    bids_row = summary_row_from_bids(tmp_path / "complete", dataset=_DummyMI())
    # 2 subjects * 20 trials * 3 s / 60 = 2 min epoch; 2 * 300 s / 60 = 10 min raw
    assert bids_row["Epoch time (min)"] == 2
    assert bids_row["Raw time (min)"] == 10

    # build_summary_row scales Total_trials, Epoch time, and Raw time to all 4 subjects.
    scaled = build_summary_row(_DummyMI(), bids_root=tmp_path / "complete")
    assert scaled["#Subj"] == 4
    assert scaled["Total_trials"] == 80
    assert scaled["Epoch time (min)"] == 4
    assert scaled["Raw time (min)"] == 20

    # generate_summary_table preserves Raw time (min) when bids_roots is given.
    df_bids = generate_summary_table(
        "imagery", datasets=[_DummyMI()], bids_roots={"_DummyMI": tmp_path / "complete"}
    )
    assert df_bids.loc["_DummyMI", "Epoch time (min)"] == 4
    assert df_bids.loc["_DummyMI", "Raw time (min)"] == 20

    # Partial RecordingDuration (missing on one subject) must not silently undercount raw time.
    for sub, has_dur in (("01", True), ("02", False)):
        eeg = tmp_path / "partial" / f"sub-{sub}" / "eeg"
        eeg.mkdir(parents=True)
        stem = f"sub-{sub}_task-imagery"
        sidecar = (
            '{"SamplingFrequency": 250.0, "RecordingDuration": 300.0}'
            if has_dur
            else '{"SamplingFrequency": 250.0}'
        )
        (eeg / f"{stem}_eeg.json").write_text(sidecar)
        (eeg / f"{stem}_events.tsv").write_text(
            "onset\tduration\ttrial_type\n0\t3\tleft_hand\n"
        )
    partial_row = summary_row_from_bids(tmp_path / "partial")
    assert "Raw time (min)" not in partial_row


def test_macro_table_populates_duration_hours():
    """scripts/generate_macro_table.py populates duration_hours from epoch duration."""
    from scripts.generate_macro_table import catalog_to_dataframe

    df = catalog_to_dataframe().set_index("dataset")
    # BNCI2014_001: 345.6 min / 60 = 5.76 h
    assert df.loc["BNCI2014_001", "duration_hours"] == pytest.approx(5.76)
    # BNCI2022_001: varies -> NaN
    assert math.isnan(df.loc["BNCI2022_001", "duration_hours"])


def test_generating_metainfo_includes_epoch_and_raw_time():
    """scripts/generating_metainfo.get_meta_info reports Epoch time (min) and Raw time (min)."""
    from moabb.datasets.fake import FakeDataset
    from moabb.paradigms import MotorImagery
    from scripts.generating_metainfo import get_meta_info

    ds = FakeDataset(
        event_list=["left_hand", "right_hand"],
        n_subjects=2,
        n_sessions=1,
        n_runs=1,
        duration=120,
        n_events=20,
    )
    info = get_meta_info(ds, "FakeDataset", MotorImagery(n_classes=2), "imagery")
    # 2 subjects * 120 s / 60 = 4.0 min raw; 2 subjects * 20 trials * 3.0 s / 60 = 2.0 min epoch
    assert float(info["Raw time (min)"]) == pytest.approx(4.0, abs=0.05)
    assert float(info["Epoch time (min)"]) == pytest.approx(2.0, abs=0.05)
