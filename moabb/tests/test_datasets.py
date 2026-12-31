import inspect
import io
import json
import logging
import re
import warnings
import zipfile
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mne
import numpy as np
import pandas as pd
import pytest

import moabb.datasets as db
import moabb.datasets.compound_dataset as db_compound
from moabb.datasets import (
    BNCI2014_001,
    Cattan2019_VR,
    Han2026,
    Kojima2024A,
    Kojima2024B,
    PerezBlanco2026,
    Shin2017A,
    Shin2017B,
    Thielen2015,
    Wang2026,
)
from moabb.datasets.base import (
    BaseDataset,
    LocalBIDSDataset,
    _summary_table,
    is_abbrev,
    is_camel_kebab_case,
)
from moabb.datasets.braininvaders import BI2012, BI2013a
from moabb.datasets.compound_dataset import CompoundDataset
from moabb.datasets.compound_dataset.utils import compound_dataset_list
from moabb.datasets.download import NemarDownloadError
from moabb.datasets.fake import FakeDataset, FakeVirtualRealityDataset
from moabb.datasets.kojima2024b import EVENTS
from moabb.datasets.metadata import (
    DATASET_METADATA_CATALOG,
    AcquisitionMetadata,
    DatasetMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
    PreprocessingMetadata,
    get_dataset_metadata,
)
from moabb.datasets.physionet_mi import PhysionetMI
from moabb.datasets.upper_limb import Ofner2017
from moabb.datasets.utils import _GENERIC_DATASETS, bids_metainfo, block_rep, dataset_list
from moabb.paradigms import P300
from moabb.utils import aliases_list


_ = mne.set_log_level("CRITICAL")
NEMAR_ID_PATTERN = r"(nm|on|ds)\d{6}"
# Datasets without a NEMAR deposit: test fixtures, Luciw2014 (figshare only) and
# BNCI2015_005 (TU Berlin server only).
NEMAR_ID_EXEMPT = {
    "FakeDataset",
    "FakeVirtualRealityDataset",
    "Luciw2014",
    "BNCI2015_005",
}
# Datasets whose NEMAR deposit is assigned and has publication requested
# (Status: requested), awaiting NEMAR administrator approval. Set ``nemar_id``
# on each class once its deposit is published on data.nemar.org.
NEMAR_ID_PENDING = {
    "Ma2022": "nm000288",
    "MIBMPI2024": "nm000331",
    "MartinezPeon2025": "nm000332",
    "Gueho2026": "nm000333",
    "MIND2026": "nm000337",
    "Brodu2012": "nm000366",
    "Wang2026Handwriting": "nm000466",
    "Yagan2023": "nm000569",
}


class TestRegex:
    def test_is_abbrev(self):
        assert is_abbrev("a", "a-")
        assert is_abbrev("a", "a0")
        assert is_abbrev("a", "ab")
        assert not is_abbrev("a", "aA")
        assert not is_abbrev("a", "Aa")
        assert not is_abbrev("a", "-a")
        assert not is_abbrev("a", "0a")
        assert not is_abbrev("a", "ba")
        assert not is_abbrev("a", "a ")

    def test_is_camell_kebab_case(self):
        assert is_camel_kebab_case("Aa")
        assert is_camel_kebab_case("aAa")
        assert is_camel_kebab_case("Aa-a")
        assert is_camel_kebab_case("1Aa-1a1")
        assert is_camel_kebab_case("AB")
        assert not is_camel_kebab_case("A ")
        assert not is_camel_kebab_case(" A")
        assert not is_camel_kebab_case("A A")
        assert not is_camel_kebab_case("A_")
        assert not is_camel_kebab_case("_A")
        assert not is_camel_kebab_case("A_A")


class Test_Datasets:
    @pytest.mark.parametrize("paradigm", ["imagery", "p300", "ssvep"])
    def test_fake_dataset(self, paradigm):
        """This test will insure the basedataset works."""
        n_subjects = 3
        n_sessions = 2
        n_runs = 2

        ds = FakeDataset(
            n_sessions=n_sessions, n_runs=n_runs, n_subjects=n_subjects, paradigm=paradigm
        )
        data = ds.get_data()

        # we should get a dict
        assert isinstance(data, dict)

        # we get the right number of subject
        assert len(data) == n_subjects

        # right number of session
        assert len(data[1]) == n_sessions

        # right number of run
        assert len(data[1]["0"]) == n_runs

        # We should get a raw array at the end
        assert isinstance(data[1]["0"]["0"], mne.io.BaseRaw)

        # bad subject id must raise error
        with pytest.raises(ValueError):
            ds.get_data([1000])

    def test_repr_shows_code(self):
        """Datasets should print their code, not the default object repr."""
        ds = FakeDataset(code="FakeRepr")

        # readable instead of "<...FakeDataset object at 0x...>"
        assert "FakeRepr" in repr(ds)
        assert "object at 0x" not in repr(ds)

        # str() falls back to repr, so f-strings/print stay readable too
        assert "FakeRepr" in f"{ds}"

        # the repr is what shows when a dataset is printed inside a list
        assert "FakeRepr" in repr([ds])

    @pytest.mark.parametrize("paradigm", ["imagery", "p300", "ssvep"])
    def test_fake_dataset_seed(self, paradigm):
        """this test will insure the fake dataset's random seed works"""
        n_subjects = 3
        n_sessions = 2
        n_runs = 2
        seed = 12

        ds1 = FakeDataset(
            n_sessions=n_sessions,
            n_runs=n_runs,
            n_subjects=n_subjects,
            paradigm=paradigm,
            seed=seed,
        )
        ds2 = FakeDataset(
            n_sessions=n_sessions,
            n_runs=n_runs,
            n_subjects=n_subjects,
            paradigm=paradigm,
            seed=seed,
        )
        X1, _, _ = ds1.get_data()
        X2, _, _ = ds2.get_data()
        X3, _, _ = ds2.get_data()

        # All the arrays should be equal:
        assert np.allclose(X1, X2)
        assert np.allclose(X3, X3)

    @pytest.mark.parametrize("paradigm", ["imagery", "p300", "ssvep"])
    @pytest.mark.filterwarnings("ignore:TSV file is empty.*:RuntimeWarning")
    @pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
    def test_cache_dataset(self, paradigm, tmp_path, caplog):
        """This test will ensure that the cache is working."""
        dataset = FakeDataset(paradigm=paradigm)

        # Save cache:
        with caplog.at_level(logging.INFO, logger="moabb"):
            _ = dataset.get_data(
                subjects=[1],
                cache_config={
                    "save_raw": True,
                    "use": True,
                    "overwrite_raw": False,
                    "path": tmp_path,
                },
            )
        expected = [
            "Attempting to retrieve cache .* suffix-eeg",
            "No cache found at",
            "Starting caching .* suffix-eeg",
            "Finished caching .* suffix-eeg",
        ]
        assert len(expected) == len(caplog.messages)
        for i, regex in enumerate(expected):
            assert re.search(regex, caplog.messages[i])

        # Load cache:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="moabb"):
            _ = dataset.get_data(
                subjects=[1],
                cache_config={
                    "save_raw": True,
                    "use": True,
                    "overwrite_raw": False,
                    "path": tmp_path,
                },
            )
        expected = [
            "Attempting to retrieve cache .* suffix-eeg",
            "Finished reading cache .* suffix-eeg",
        ]
        assert len(expected) == len(caplog.messages)
        for i, regex in enumerate(expected):
            assert re.search(regex, caplog.messages[i])

        # Overwrite cache:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="moabb"):
            _ = dataset.get_data(
                subjects=[1],
                cache_config={
                    "save_raw": True,
                    "use": True,
                    "overwrite_raw": True,
                    "path": tmp_path,
                },
            )
        expected = [
            "Starting erasing cache .* suffix-eeg",
            "Finished erasing cache .* suffix-eeg",
            "Starting caching .* suffix-eeg",
            "Finished caching .* suffix-eeg",
        ]
        assert len(expected) == len(caplog.messages)
        for i, regex in enumerate(expected):
            assert re.search(regex, caplog.messages[i])

        metainfo = bids_metainfo(tmp_path)
        dataframe = pd.DataFrame(metainfo).T
        subjects = dataframe["subject"].unique()
        assert len(subjects) == 1
        assert subjects[0] == "1"
        assert len(dataframe["session"].unique()) == 2

    @pytest.mark.filterwarnings("ignore:TSV file is empty.*:RuntimeWarning")
    @pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
    def test_cache_overwrite_without_use(self, tmp_path, caplog):
        """overwrite_* must erase the cache even when use=False."""
        dataset = FakeDataset(paradigm="imagery")

        # Populate the cache:
        _ = dataset.get_data(
            subjects=[1], cache_config={"save_raw": True, "use": True, "path": tmp_path}
        )

        # Erase it with use=False:
        with caplog.at_level(logging.INFO):
            _ = dataset.get_data(
                subjects=[1],
                cache_config={"use": False, "overwrite_raw": True, "path": tmp_path},
            )
        assert any("erasing cache" in m for m in caplog.messages)

        # The cache must actually be gone:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            _ = dataset.get_data(
                subjects=[1], cache_config={"use": True, "path": tmp_path}
            )
        assert any("No cache found" in m for m in caplog.messages)

    def test_data_path_uses_download_flags(self):
        """Every dataset's data_path must honor path and force_update.

        update_path is deprecated (kept for signature compatibility) and
        verbose has no slot in some downloaders, so only the two flags with
        defined behavior are enforced.
        """
        import ast
        from pathlib import Path as _Path

        import moabb.datasets as _datasets_pkg

        datasets_dir = _Path(_datasets_pkg.__file__).parent
        exempt = {
            "base.py",  # abstract method, no body
            "fake.py",  # nothing to download
        }
        offenders = []
        for file in sorted(datasets_dir.rglob("*.py")):
            if file.name in exempt:
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.FunctionDef) and node.name == "data_path"):
                    continue
                params = {a.arg for a in node.args.args}
                used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                used |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
                for flag in ("path", "force_update"):
                    if flag in params and flag not in used:
                        offenders.append(f"{file.name}:{node.lineno} ignores {flag!r}")
        assert not offenders, "data_path ignores download flags:\n" + "\n".join(offenders)

    def test_dataset_accept(self):
        """Verify that accept licence is working."""
        # Only BaseShin2017 (bbci_eeg_fnirs) for now
        for ds in [Shin2017A(), Shin2017B()]:
            # if the data is already downloaded:
            if mne.get_config("MNE_DATASETS_BBCIFNIRS_PATH") is None:
                with pytest.raises(AttributeError):
                    ds.get_data([1])

    @pytest.mark.parametrize(
        ("dataset", "nemar_id"),
        [
            pytest.param(BNCI2014_001, "nm000139", id="BNCI2014_001"),
            pytest.param(BI2012, "nm000260", id="BI2012"),
            pytest.param(Thielen2015, "nm000196", id="Thielen2015"),
            pytest.param(PerezBlanco2026, "nm000304", id="PerezBlanco2026"),
            pytest.param(Wang2026, "nm000335", id="Wang2026"),
            pytest.param(Han2026, "on007327", id="Han2026"),
        ],
    )
    def test_nemar_id_class_attributes(self, dataset, nemar_id):
        assert dataset.nemar_id == nemar_id

    def test_wang2026_matches_the_deposit_subject_labels(self):
        """nm000335 files each subject as ``sub-<global id>``, not the bare id."""
        from moabb.datasets.download import _manifest_subject_files

        record = {
            "files": [
                {"file": "JointLearning/S001/S001_run0.mat", "subject": "sub-1"},
                {"file": "TactileControl/S001/S001_run0.mat", "subject": "sub-24"},
            ]
        }
        ds = Wang2026()
        assert _manifest_subject_files(record, ds._nemar_subject_ids(1)) == [
            "JointLearning/S001/S001_run0.mat"
        ]
        assert _manifest_subject_files(record, ds._nemar_subject_ids(24)) == [
            "TactileControl/S001/S001_run0.mat"
        ]

    @pytest.mark.parametrize("dataset", dataset_list)
    def test_all_datasets_have_valid_nemar_id(self, dataset):
        if dataset.__name__ in {old for old, _n, _e in aliases_list}:
            pytest.skip("deprecated alias")
        if dataset.__name__ in NEMAR_ID_EXEMPT:
            pytest.skip(f"{dataset.__name__} has no NEMAR deposit")
        if dataset.__name__ in NEMAR_ID_PENDING:
            pytest.skip(f"{dataset.__name__} NEMAR deposit pending publication")
        nemar_id = dataset.nemar_id
        assert nemar_id is not None, f"{dataset.__name__} has no NEMAR dataset ID"
        assert re.fullmatch(NEMAR_ID_PATTERN, nemar_id)

    def test_download_prefers_nemar(self, monkeypatch, tmp_path):
        """``download()`` takes the original distribution from NEMAR.

        It fetches ``sourcedata/`` rather than the deposit's BIDS copy: the
        BIDS copy is a re-encoding whose events and session/run labels differ
        from what each dataset's own loader produces.
        """
        dataset = FakeDataset(n_subjects=1)
        dataset.nemar_id = "nm000001"
        calls = []

        def nemar_sourcedata_dl(*args, **kwargs):
            calls.append((args, kwargs))
            return str(tmp_path / "nemar" / "sourcedata")

        monkeypatch.setattr(
            "moabb.datasets.base.nemar_sourcedata_dl", nemar_sourcedata_dl
        )
        dataset.download(subject_list=[1], path=tmp_path)

        assert calls == [
            (
                ("nm000001", dataset.code),
                {"path": tmp_path, "force_update": False, "subject": 1, "verbose": None},
            )
        ]

    @pytest.mark.parametrize(
        ("template", "expected"),
        [
            pytest.param("{subject:03d}", [1, "001"], id="custom-template-adds-alias"),
            pytest.param("{subject}", 1, id="default-template-raw-id"),
        ],
    )
    def test_sourcedata_path_subject_aliases(
        self, monkeypatch, tmp_path, template, expected
    ):
        """A distinct nemar_subject_template adds the deposit label as an alias.

        Provenance manifests observed in the wild key subjects by the raw
        MOABB id, so both forms are offered rather than betting on one.
        """
        dataset = FakeDataset(n_subjects=1)
        dataset.nemar_id = "nm000001"
        dataset.nemar_subject_template = template
        calls = []

        def nemar_sourcedata_dl(*args, **kwargs):
            calls.append(kwargs)
            return str(tmp_path)

        monkeypatch.setattr(
            "moabb.datasets.base.nemar_sourcedata_dl", nemar_sourcedata_dl
        )
        dataset.sourcedata_path(subject=1, path=tmp_path)

        assert calls[-1]["subject"] == expected

    @pytest.mark.parametrize(
        ("labels", "subject", "expected"),
        [
            pytest.param({1: "zdvm", 2: "bvgy"}, 1, "zdvm", id="lowercase-word"),
            pytest.param({1: "A01", 2: "A02"}, 2, "A02", id="alphanumeric"),
            pytest.param({1: "001"}, 1, "001", id="zero-padded-digits"),
        ],
    )
    def test_nemar_subject_accepts_explicit_mapping(self, labels, subject, expected):
        """BIDS subject labels can be any alphanumeric string (gh-1098).

        A ``{moabb_subject: bids_label}`` mapping covers labels no format
        template can produce, such as ``sub-zdvm`` or ``sub-A01``.
        """
        dataset = FakeDataset(n_subjects=2)
        dataset.nemar_subject_template = labels

        assert dataset._nemar_subject(subject) == expected

    def test_nemar_subject_mapping_reaches_nemar_dl(self, monkeypatch, tmp_path):
        """The mapped label, not the MOABB integer, is what NEMAR receives."""
        dataset = FakeDataset(n_subjects=2)
        dataset.nemar_id = "nm000001"
        dataset.nemar_subject_template = {1: "zdvm", 2: "bvgy"}
        calls = []

        def nemar_dl(*args, **kwargs):
            calls.append(kwargs["subject"])
            return str(tmp_path)

        monkeypatch.setattr("moabb.datasets.base.nemar_dl", nemar_dl)
        dataset._download_nemar(subject=2, path=tmp_path)

        assert calls == ["bvgy"]

    def test_sourcedata_path_aliases_mapped_label(self, monkeypatch, tmp_path):
        """A mapped label is offered alongside the raw MOABB id."""
        dataset = FakeDataset(n_subjects=1)
        dataset.nemar_id = "nm000001"
        dataset.nemar_subject_template = {1: "A01"}
        calls = []

        def nemar_sourcedata_dl(*args, **kwargs):
            calls.append(kwargs["subject"])
            return str(tmp_path)

        monkeypatch.setattr(
            "moabb.datasets.base.nemar_sourcedata_dl", nemar_sourcedata_dl
        )
        dataset.sourcedata_path(subject=1, path=tmp_path)

        assert calls == [[1, "A01"]]

    def test_nemar_subject_mapping_missing_subject_raises(self):
        dataset = FakeDataset(n_subjects=2)
        dataset.nemar_subject_template = {1: "zdvm"}

        with pytest.raises(RuntimeError, match=r"subject 2 .*no NEMAR label"):
            dataset._nemar_subject(2)

    def test_lioi2020_xp2_uses_declarative_subject_mapping(self):
        """Lioi2020_XP2's non-contiguous labels need no method override."""
        from moabb.datasets import Lioi2020_XP2
        from moabb.datasets.base import BaseDataset

        assert Lioi2020_XP2._nemar_subject is BaseDataset._nemar_subject
        dataset = Lioi2020_XP2()
        labels = [dataset._nemar_subject(s) for s in dataset.subject_list]
        assert labels[:3] == ["xp201", "xp202", "xp203"]
        assert dataset._nemar_subject(8) == "xp210"
        assert labels[-1] == "xp222"
        assert len(set(labels)) == len(dataset.subject_list) == 17

    def test_download_falls_back_from_nemar(self, monkeypatch, tmp_path):
        monkeypatch.setattr("moabb.datasets.base.get_download_provider", lambda: "auto")
        dataset = FakeDataset(n_subjects=1)
        dataset.nemar_id = "nm000001"
        fallback_calls = []

        def nemar_sourcedata_dl(*args, **kwargs):
            raise NemarDownloadError("NEMAR unavailable")

        def data_path(
            subject, path=None, force_update=False, update_path=None, verbose=None
        ):
            fallback_calls.append((subject, path, force_update, update_path, verbose))

        monkeypatch.setattr(
            "moabb.datasets.base.nemar_sourcedata_dl", nemar_sourcedata_dl
        )
        monkeypatch.setattr(dataset, "data_path", data_path)

        with pytest.warns(RuntimeWarning, match="falling back"):
            dataset.download(subject_list=[1], path=tmp_path, force_update=True)

        assert fallback_calls == [(1, tmp_path, True, None, None)]

    def test_download_without_nemar_id_uses_fallback(self, monkeypatch, tmp_path):
        monkeypatch.setattr("moabb.datasets.base.get_download_provider", lambda: "auto")
        dataset = FakeDataset(n_subjects=1)
        dataset.nemar_id = None
        nemar_calls = []
        fallback_calls = []

        def nemar_dl(*args, **kwargs):
            nemar_calls.append((args, kwargs))
            return str(tmp_path / "nemar")

        def data_path(
            subject, path=None, force_update=False, update_path=None, verbose=None
        ):
            fallback_calls.append((subject, path, force_update, update_path, verbose))

        monkeypatch.setattr("moabb.datasets.base.nemar_dl", nemar_dl)
        monkeypatch.setattr(dataset, "data_path", data_path)

        dataset.download(subject_list=[1], path=tmp_path)

        # No NEMAR id: NEMAR is never attempted, the dataset downloader is used.
        assert nemar_calls == []
        assert fallback_calls == [(1, tmp_path, False, None, None)]

    def test_datasets_init(self, caplog):
        codes = []
        deprecated_list = list(zip(*aliases_list))[0] if aliases_list else ()

        logger_name = "moabb.datasets.base"
        log_level = "WARNING"
        caplog.set_level(log_level, logger=logger_name)

        for ds in dataset_list:
            kwargs = {}
            if inspect.signature(ds).parameters.get("accept"):
                kwargs["accept"] = True

            caplog.clear()
            obj = ds(**kwargs)

            if type(obj).__name__ not in deprecated_list:
                assert len(caplog.records) == 0

            assert obj is not None
            if type(obj).__name__ not in deprecated_list:
                codes.append(obj.code)

        # Check that all codes are unique:
        assert len(codes) == len(set(codes))

    @pytest.mark.skipif(not aliases_list, reason="No deprecated aliases remaining")
    def test_depreciated_datasets_init(self, caplog):
        depreciated_names, _, _ = zip(*aliases_list)
        for ds in db.__dict__.values():
            if ds in dataset_list:
                continue
            if not (inspect.isclass(ds) and issubclass(ds, BaseDataset)):
                continue
            if ds.__name__ in _GENERIC_DATASETS:
                continue
            kwargs = {}
            if inspect.signature(ds).parameters.get("accept"):
                kwargs["accept"] = True
            caplog.set_level("WARNING", logger="moabb.utils")
            caplog.clear()
            obj = ds(**kwargs)
            assert len(caplog.records) > 0
            assert obj is not None
            assert ds.__name__ in depreciated_names

    def test_dataset_docstring_table(self):
        # The dataset summary table will be automatically added to the docstring of
        # all the datasets listed in the moabb/datasets/summary_*.csv files.
        depreciated_names = list(zip(*aliases_list))[0] if aliases_list else ()
        for ds in dataset_list:
            if "Fake" in ds.__name__:
                continue
            if ds.__name__ in depreciated_names:
                continue
            assert ".. admonition:: Dataset summary" in ds.__doc__

    def test_metadata_docstring_sections_auto_generated(self):
        class AutoDocMetadataDataset(BaseDataset):
            """Dataset doc for auto metadata generation."""

            METADATA = DatasetMetadata(
                acquisition=AcquisitionMetadata(
                    sampling_rate=256.0,
                    channel_types={"eeg": 8},
                    hardware="BrainAmp",
                    sensor_type="Ag/AgCl",
                    montage="10-20",
                ),
                participants=ParticipantMetadata(
                    n_subjects=4,
                    health_status="healthy",
                    age_mean=29.5,
                    age_min=24,
                    age_max=35,
                    handedness={"right": 4},
                    bci_experience="experienced",
                ),
                experiment=ExperimentMetadata(
                    paradigm="imagery",
                    task_type="left_right_hand",
                    feedback_type="visual",
                ),
                documentation=DocumentationMetadata(doi="10.1093/gigascience/giz002"),
                preprocessing=PreprocessingMetadata(
                    bandpass=[0.5, 40.0], preprocessing_steps=["common average reference"]
                ),
            )

            def __init__(self):
                super().__init__(
                    subjects=[1],
                    sessions_per_subject=1,
                    events={"left_hand": 1, "right_hand": 2},
                    code="AutoDocMetadataDataset",
                    interval=[0, 1],
                    paradigm="imagery",
                )

            def _get_single_subject_data(self, subject):
                return {}

            def data_path(
                self,
                subject,
                path=None,
                force_update=False,
                update_path=None,
                verbose=None,
            ):
                return []

        doc = AutoDocMetadataDataset.__doc__
        assert ".. admonition:: Participants" in doc
        assert "- **Population**: healthy" in doc
        assert "- **Age**: 29.5 (range: 24-35) years" in doc
        assert ".. admonition:: Equipment" in doc
        assert "- **Amplifier**: BrainAmp" in doc
        assert ".. admonition:: Preprocessing" in doc
        assert "- **Bandpass filter**: 0.5-40 Hz" in doc
        assert ".. admonition:: Data Access" in doc
        assert "- **DOI**: 10.1093/gigascience/giz002" in doc
        assert ".. admonition:: Experimental Protocol" in doc
        assert "- **Paradigm**: imagery" in doc

    def test_metadata_docstring_sections_do_not_duplicate_manual_admonitions(self):
        class ManualParticipantsDataset(BaseDataset):
            """
            Dataset doc with a manual participants section.

            .. admonition:: Participants

                - **Population**: healthy
            """

            METADATA = DatasetMetadata(
                acquisition=AcquisitionMetadata(
                    sampling_rate=256.0, channel_types={"eeg": 8}
                ),
                participants=ParticipantMetadata(n_subjects=4, health_status="healthy"),
                experiment=ExperimentMetadata(paradigm="imagery"),
            )

            def __init__(self):
                super().__init__(
                    subjects=[1],
                    sessions_per_subject=1,
                    events={"left_hand": 1, "right_hand": 2},
                    code="ManualParticipantsDataset",
                    interval=[0, 1],
                    paradigm="imagery",
                )

            def _get_single_subject_data(self, subject):
                return {}

            def data_path(
                self,
                subject,
                path=None,
                force_update=False,
                update_path=None,
                verbose=None,
            ):
                return []

        doc = ManualParticipantsDataset.__doc__
        assert doc.count(".. admonition:: Participants") == 1

    def test_feedback_section_not_auto_generated(self):
        class FeedbackTestDataset(BaseDataset):
            """A test dataset for feedback section."""

            def __init__(self):
                super().__init__(
                    subjects=[1],
                    sessions_per_subject=1,
                    events={"left_hand": 1, "right_hand": 2},
                    code="FeedbackTestDataset",
                    interval=[0, 1],
                    paradigm="imagery",
                )

            def _get_single_subject_data(self, subject):
                return {}

            def data_path(
                self,
                subject,
                path=None,
                force_update=False,
                update_path=None,
                verbose=None,
            ):
                return []

        doc = FeedbackTestDataset.__doc__
        assert "Found an issue with this dataset?" not in doc
        assert "https://github.com/NeuroTechX/moabb/issues/new" not in doc
        assert "Report an Issue on GitHub" not in doc

    def test_feedback_section_not_duplicated(self):
        class FeedbackNoDupDataset(BaseDataset):
            """A test dataset.

            .. admonition:: Found an issue with this dataset?
               :class: tip

               Custom feedback section already present.
            """

            def __init__(self):
                super().__init__(
                    subjects=[1],
                    sessions_per_subject=1,
                    events={"left_hand": 1, "right_hand": 2},
                    code="FeedbackNoDupDataset",
                    interval=[0, 1],
                    paradigm="imagery",
                )

            def _get_single_subject_data(self, subject):
                return {}

            def data_path(
                self,
                subject,
                path=None,
                force_update=False,
                update_path=None,
                verbose=None,
            ):
                return []

        doc = FeedbackNoDupDataset.__doc__
        assert doc.count("Found an issue with this dataset?") == 1

    def test_feedback_section_not_added_to_fake_datasets(self):
        assert "Found an issue with this dataset?" not in (FakeDataset.__doc__ or "")

    def test_completeness_summary_table(self):
        # The dataset summary table will be automatically added to the docstring of
        # all the datasets listed in the moabb/datasets/summary_*.csv files.
        depreciated_names = list(zip(*aliases_list))[0] if aliases_list else ()
        for ds in dataset_list:
            if "Fake" in ds.__name__:
                continue
            if ds.__name__ in depreciated_names:
                continue
            assert ds.__name__ in _summary_table.index

    def test_dataset_list(self):
        if aliases_list:
            depreciated_list, _, _ = zip(*aliases_list)
        else:
            pass
        all_datasets = [
            c
            for c in db.__dict__.values()
            if (
                inspect.isclass(c)
                and issubclass(c, BaseDataset)
                and c.__name__ not in _GENERIC_DATASETS
                # and c.__name__ not in depreciated_list
            )
        ]
        assert len(dataset_list) == len(all_datasets)
        assert set(dataset_list) == set(all_datasets)

    def test_bad_subject_name(self):
        ds = FakeDataset()
        ds.subject_list = [1.0, 2.0, 3.0]
        with pytest.raises(ValueError, match=r"Subject names must be "):
            ds.get_data()

    def test_bad_session_name(self):
        class BadSessionDataset(FakeDataset):
            def _get_single_subject_data(self, subject):
                data = super()._get_single_subject_data(subject)
                data["session_0"] = data.pop("0")
                return data

        ds = BadSessionDataset()
        with pytest.raises(ValueError, match=r"Session names must be "):
            ds.get_data()

    def test_bad_run_name(self):
        class BadRunDataset(FakeDataset):
            def _get_single_subject_data(self, subject):
                data = super()._get_single_subject_data(subject)
                data["0"]["run_0"] = data["0"].pop("0")
                return data

        ds = BadRunDataset()
        with pytest.raises(ValueError, match=r"Run names must be "):
            ds.get_data()


class TestSubjectSessionFiltering:
    """Test subject and session filtering at construction time."""

    @pytest.mark.parametrize(
        "dataset_cls, kwargs, expected_len, all_len",
        [
            (PhysionetMI, {"subjects": [1, 2, 3]}, 3, 109),
            (BNCI2014_001, {"subjects": [1, 5, 9]}, 3, 9),
            (Ofner2017, {"subjects": [1, 2]}, 2, 15),
            (FakeDataset, {"subjects": [1, 2, 3]}, 3, 10),
        ],
        ids=["PhysionetMI", "BNCI2014_001", "Ofner2017", "FakeDataset"],
    )
    def test_subject_filtering(self, dataset_cls, kwargs, expected_len, all_len):
        ds = dataset_cls(**kwargs)
        assert ds.subject_list == kwargs["subjects"]
        assert len(ds.subject_list) == expected_len
        assert len(ds.all_subjects) == all_len

    @pytest.mark.parametrize(
        "dataset_cls, kwargs",
        [
            (PhysionetMI, {"subjects": [999]}),
            (BNCI2014_001, {"subjects": [0, 100]}),
            (FakeDataset, {"subjects": [50]}),
        ],
    )
    def test_invalid_subjects_raises(self, dataset_cls, kwargs):
        with pytest.raises(ValueError, match="Invalid subjects"):
            dataset_cls(**kwargs)

    def test_default_backward_compat(self):
        assert PhysionetMI().subject_list == list(range(1, 110))
        assert BNCI2014_001().subject_list == list(range(1, 10))

    def test_session_filtering_at_construction(self):
        ds = FakeDataset(n_subjects=2, n_sessions=3, sessions=[0])
        data = ds.get_data()
        for sess_data in data.values():
            assert list(sess_data.keys()) == ["0"]

    @pytest.mark.parametrize(
        "selected,expected", [([1], ["1test"]), (["0train"], ["0train"]), ([], [])]
    )
    def test_cached_session_filter_reads_only_selected_runs(
        self, tmp_path, monkeypatch, selected, expected
    ):
        from moabb.datasets.bids_interface import BIDSInterfaceRawEDF

        ds = FakeDataset(n_subjects=1, n_sessions=2, n_runs=1, sessions=selected)
        source = ds._get_single_subject_data

        def named_sessions(subject):
            runs = source(subject)
            return {"0train": runs["0"], "1test": runs["1"]}

        monkeypatch.setattr(ds, "_get_single_subject_data", named_sessions)
        ds.get_data(cache_config={"save_raw": True, "path": tmp_path})
        monkeypatch.setattr(
            ds, "_get_single_subject_data", lambda s: pytest.fail("cache miss")
        )
        reads = []
        load = BIDSInterfaceRawEDF._load_file

        def track(interface, path, preload):
            reads.append(path.session)
            return load(interface, path, preload)

        monkeypatch.setattr(BIDSInterfaceRawEDF, "_load_file", track)
        data = ds.get_data(cache_config={"use": True, "path": tmp_path})
        assert list(data[1]) == reads == expected

    def test_session_filter_keeps_a_complete_cache_when_saving_from_raw(self, tmp_path):
        kwargs = {
            "n_subjects": 1,
            "n_sessions": 2,
            "n_runs": 1,
            "seed": 42,
            "event_list": ["Target", "NonTarget"],
            "paradigm": "p300",
        }
        ds = FakeDataset(sessions=[1], **kwargs)
        ds.get_data(cache_config={"save_raw": True, "path": tmp_path})
        paradigm = P300()
        config = {"use": True, "path": tmp_path}
        _, _, selected = paradigm.get_data(
            ds, cache_config={**config, "save_array": True}
        )
        assert list(selected.session.unique()) == ["1"]
        all_sessions = FakeDataset(**kwargs)
        with patch.object(
            all_sessions, "_get_single_subject_data", side_effect=AssertionError
        ):
            _, _, full = paradigm.get_data(all_sessions, cache_config=config)
        assert list(full.session.unique()) == ["0", "1"]

    def test_combined_subject_and_session_filtering(self):
        ds = FakeDataset(n_subjects=5, n_sessions=3, subjects=[1, 2], sessions=[0, 1])
        assert ds.subject_list == [1, 2]
        data = ds.get_data()
        assert set(data.keys()) == {1, 2}
        for sess_data in data.values():
            assert set(sess_data.keys()) == {"0", "1"}

    def test_session_filtering_matches_by_integer_prefix(self):
        """Session selection by integer should match compound keys like '0train'."""
        ds = FakeDataset(n_subjects=1, n_sessions=2, sessions=[0])
        # Patch the cache layer to return compound keys
        original = ds._get_single_subject_data_using_cache

        def compound_keys(subject, cache_config, process_pipeline):
            data = original(subject, cache_config, process_pipeline)
            return {f"{k}desc": v for k, v in data.items()}

        with patch.object(ds, "_get_single_subject_data_using_cache", compound_keys):
            data = ds.get_data()
            for sess_data in data.values():
                assert list(sess_data.keys()) == ["0desc"]

    def test_session_filtering_with_string_compound_key(self):
        """Exact string session selection should work for compound keys."""
        ds = FakeDataset(n_subjects=1, n_sessions=2, sessions=["0desc"])
        original = ds._get_single_subject_data_using_cache

        def compound_keys(subject, cache_config, process_pipeline):
            data = original(subject, cache_config, process_pipeline)
            return {f"{k}desc": v for k, v in data.items()}

        with patch.object(ds, "_get_single_subject_data_using_cache", compound_keys):
            data = ds.get_data()
            for sess_data in data.values():
                assert list(sess_data.keys()) == ["0desc"]

    def test_all_subjects_is_immutable_copy(self):
        ds = PhysionetMI(subjects=[1, 2])
        ds.all_subjects.append(999)
        assert 999 not in ds.all_subjects

    def test_all_datasets_accept_subjects_param(self):
        """Every dataset class in dataset_list accepts subjects or sessions."""
        deprecated = {old for old, _new, _exp in aliases_list}
        for cls in dataset_list:
            if cls.__name__ in deprecated:
                continue  # deprecated alias: delegates to the renamed class
            sig = inspect.signature(cls.__init__)
            params = set(sig.parameters.keys())
            # Check own params or inherited from parent
            parent = cls.__mro__[1]
            if parent.__name__ not in ("object", "ABC"):
                psig = inspect.signature(parent.__init__)
                params |= set(psig.parameters.keys())
            assert "subjects" in params or "sessions" in params, (
                f"{cls.__name__} missing subjects/sessions param"
            )


class TestVirtualRealityDataset:
    def test_canary(self):
        assert Cattan2019_VR() is not None

    def test_warning_if_parameters_false(self):
        with pytest.warns(UserWarning):
            Cattan2019_VR(virtual_reality=False, screen_display=False)

    def test_get_block_repetition(self):
        ds = FakeVirtualRealityDataset()
        subject = 5
        block = 3
        repetition = 4
        _, _, ret = ds.get_block_repetition(P300(), [subject], [block], [repetition])
        assert ret.subject.unique()[0] == subject
        assert ret.run.unique()[0] == block_rep(block, repetition, ds.n_repetitions)


class TestDeprecatedParams:
    """Test deprecated PascalCase parameter names and new defaults."""

    def test_bi2012_deprecated_training(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = BI2012(Training=True)
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 1
            assert "Training" in str(dep_warnings[0].message)
            assert "training" in str(dep_warnings[0].message)
            assert ds.training is True

    def test_bi2012_deprecated_online(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = BI2012(Online=False)
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 1
            assert "Online" in str(dep_warnings[0].message)
            assert ds.online is False

    def test_bi2012_new_defaults(self):
        ds = BI2012()
        assert ds.training is True
        assert ds.online is False

    def test_bi2012_snake_case_params(self):
        ds = BI2012(training=False, online=True)
        assert ds.training is False
        assert ds.online is True

    def test_bi2013a_deprecated_params(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = BI2013a(NonAdaptive=True, Adaptive=False, Training=True, Online=False)
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 4
            assert ds.non_adaptive is True
            assert ds.adaptive is False
            assert ds.training is True
            assert ds.online is False

    def test_bi2013a_new_defaults(self):
        ds = BI2013a()
        assert ds.non_adaptive is True
        assert ds.adaptive is False
        assert ds.training is True
        assert ds.online is False

    def test_bi2013a_snake_case_params(self):
        ds = BI2013a(non_adaptive=False, adaptive=True, training=False, online=True)
        assert ds.non_adaptive is False
        assert ds.adaptive is True
        assert ds.training is False
        assert ds.online is True

    def test_bi2012_unexpected_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword arguments"):
            BI2012(Foo=True)

    def test_bi2013a_unexpected_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword arguments"):
            BI2013a(Foo=True)

    def test_physionet_new_defaults(self):
        ds = PhysionetMI()
        assert ds.imagined is True
        assert ds.executed is False
        assert len(ds.hand_runs) == 3
        assert len(ds.feet_runs) == 3

    def test_physionet_explicit_old_values(self):
        ds = PhysionetMI(imagined=True, executed=False)
        assert ds.imagined is True
        assert ds.executed is False
        assert len(ds.hand_runs) == 3
        assert len(ds.feet_runs) == 3

    def test_ofner2017_new_defaults(self):
        ds = Ofner2017()
        assert ds.imagined is True
        assert ds.executed is True
        assert ds.n_sessions == 2

    def test_ofner2017_explicit_old_values(self):
        ds = Ofner2017(imagined=True, executed=False)
        assert ds.imagined is True
        assert ds.executed is False
        assert ds.n_sessions == 1

    def test_cattan2019_vr_new_defaults(self):
        ds = Cattan2019_VR()
        assert ds.virtual_reality is True
        assert ds.personal_computer is True


class TestCompoundDataset:
    def setup_method(self):
        self.paradigm = "p300"
        self.n_sessions = 2
        self.n_subjects = 2
        self.n_runs = 2
        self.ds = FakeDataset(
            n_sessions=self.n_sessions,
            n_runs=self.n_runs,
            n_subjects=self.n_subjects,
            event_list=["Target", "NonTarget"],
            paradigm=self.paradigm,
        )

    @pytest.mark.parametrize("sessions, runs", [(None, None), ("0", "0"), (["0"], ["0"])])
    def test_fake_dataset(self, sessions, runs):
        """This test will insure the compoundataset works."""
        subjects_list = [(self.ds, 1, sessions, runs)]
        compound_data = CompoundDataset(
            subjects_list, code="CompoundDataset-test", interval=[0, 1]
        )

        data = compound_data.get_data()

        # Check event_id is correctly set
        assert compound_data.event_id == self.ds.event_id

        # Check data origin is correctly set
        assert data[1]["data_origin"] == subjects_list[0]

        # Check data type
        assert isinstance(data, dict)
        assert isinstance(data[1]["0"]["0"], mne.io.BaseRaw)

        # Check data size
        assert len(data) == 1
        expected_session_number = self.n_sessions if sessions is None else 1
        assert len(data[1]) == expected_session_number
        expected_runs_number = self.n_runs if runs is None else 1
        assert len(data[1]["0"]) == expected_runs_number

    def test_runs_filter_without_sessions(self):
        """Runs are selected even when every session is kept."""
        subjects_list = [(self.ds, 1, None, "0")]
        compound_data = CompoundDataset(
            subjects_list, code="CompoundDataset-test", interval=[0, 1]
        )

        data = compound_data.get_data()[1]

        assert {k: list(v) for k, v in data.items() if k != "data_origin"} == {
            "0": ["0"],
            "1": ["0"],
        }

    def test_get_data_invalid_subject(self):
        """Test that requesting data for a non-existing subject raises ValueError"""
        subjects_list = [(self.ds, 1, None, None)]
        compound_data = CompoundDataset(
            subjects_list, code="CompoundDataset-test-invalid", interval=[0, 1]
        )

        # bad subject id must raise error
        with pytest.raises(ValueError):
            compound_data.get_data([1000])  # Request data for subject 1000

    def test_compound_dataset_composition(self):
        # Test we can compound two instance of CompoundDataset into a new one.

        # Create an instance of CompoundDataset with one subject
        subjects_list = [(self.ds, 1, None, None)]
        compound_dataset = CompoundDataset(
            subjects_list, code="CompoundDataset-test", interval=[0, 1]
        )

        # Add it two time to a subjects_list
        subjects_list = [compound_dataset, compound_dataset]
        compound_data = CompoundDataset(
            subjects_list, code="CompoundDataset-test", interval=[0, 1]
        )

        # Assert there is only one source dataset in the compound dataset
        assert len(compound_data.datasets) == 1

        # Assert that the coumpouned dataset has two times more subject than the original one.
        data = compound_data.get_data()
        assert len(data) == 2

    def test_get_sessions_per_subject(self):
        # define a new fake dataset with two times more sessions:
        self.ds2 = FakeDataset(
            n_sessions=self.n_sessions * 2,
            n_runs=self.n_runs,
            n_subjects=self.n_subjects,
            event_list=["Target", "NonTarget"],
            paradigm=self.ds.paradigm,
        )

        # Add the two datasets to a CompoundDataset
        subjects_list = [(self.ds, 1, None, None), (self.ds2, 1, None, None)]
        compound_dataset = CompoundDataset(
            subjects_list, code="CompoundDataset", interval=[0, 1]
        )

        # Assert there are two source datasets (ds and ds2) in the compound dataset
        assert len(compound_dataset.datasets) == 2

        # Test private method _get_sessions_per_subject returns the minimum number of sessions per subjects
        assert compound_dataset._get_sessions_per_subject() == self.n_sessions

    def test_event_id_correctly_updated(self):
        # define a new fake dataset with different event_id
        self.ds2 = FakeDataset(
            n_sessions=self.n_sessions,
            n_runs=self.n_runs,
            n_subjects=self.n_subjects,
            event_list=["Target2", "NonTarget2"],
            paradigm=self.ds.paradigm,
        )

        # Add the two datasets to a CompoundDataset
        subjects_list = [(self.ds, 1, None, None), (self.ds2, 1, None, None)]

        compound_dataset = CompoundDataset(
            subjects_list, code="CompoundDataset", interval=[0, 1]
        )

        # Check that the event_id of the compound_dataset is the same has the first dataset
        assert compound_dataset.event_id == self.ds.event_id

        # Check event_id get correctly updated when taking a subject from dataset 2
        data = compound_dataset.get_data(subjects=[2])
        assert compound_dataset.event_id == self.ds2.event_id
        assert len(data.keys()) == 1

        # Check event_id is correctly put back when taking a subject from the first dataset
        data = compound_dataset.get_data(subjects=[1])
        assert compound_dataset.event_id == self.ds.event_id
        assert len(data.keys()) == 1

    def test_datasets_init(self):
        codes = []
        for ds in compound_dataset_list:
            kwargs = {}
            if inspect.signature(ds).parameters.get("accept"):
                kwargs["accept"] = True
            obj = ds(**kwargs)
            assert obj is not None
            codes.append(obj.code)

        # Check that all codes are unique:
        assert len(codes) == len(set(codes))

    def test_dataset_list(self):
        if aliases_list:
            depreciated_list, _, _ = zip(*aliases_list)
        else:
            depreciated_list = []
        all_datasets = [
            c
            for c in db_compound.__dict__.values()
            if (
                inspect.isclass(c)
                and issubclass(c, CompoundDataset)
                and c.__name__ not in depreciated_list
                and c.__name__ != "CompoundDataset"
            )
        ]
        assert len(compound_dataset_list) == len(all_datasets)
        assert set(compound_dataset_list) == set(all_datasets)

    def test_compound_dataset_activates_inner_nemar_store(self, monkeypatch, tmp_path):
        from moabb.datasets.download import active_store

        monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "auto")
        inner = FakeDataset(n_subjects=2)
        inner.nemar_id = "nm000999"
        seen = []

        monkeypatch.setattr(
            inner,
            "_prefetch_nemar_sourcedata",
            lambda subjects, verbose=None: seen.append(("prefetch", list(subjects))),
        )
        orig_get = inner._get_single_subject_data

        def _spy_get(subject):
            seen.append(("store", active_store()))
            return orig_get(subject)

        monkeypatch.setattr(inner, "_get_single_subject_data", _spy_get)
        comp = CompoundDataset(
            [(inner, 1, None, None), (inner, 2, None, None)],
            code="CompoundNemar",
            interval=[0, 1],
        )
        _ = comp.get_data(subjects=[1, 2])
        assert seen[0] == ("prefetch", [1, 2])
        assert any(
            kind == "store" and val == inner._sourcedata_store() for kind, val in seen
        )

        inner.nemar_use_bids = True
        monkeypatch.setattr(
            inner,
            "_get_single_subject_data_from_nemar",
            lambda s: {"0VR": orig_get(s)["0"]},
        )
        assert list(comp.get_data([1])[1]) == ["0VR"]


class TestData:
    @pytest.fixture
    def dataset(self):
        return BNCI2014_001()

    @pytest.fixture
    def data(self, dataset):
        return dataset.get_data(subjects=[1])

    def test_epochs(self, data, dataset):
        # values computed form moabb 0.5:
        # using raw = data[1]['session_T']['run_0']
        raw = data[1]["0train"]["0"]
        assert len(raw) == 96735
        events = np.array([[250, 0, 4], [2253, 0, 3], [4171, 0, 2]])
        np.testing.assert_array_equal(mne.find_events(raw)[:3], events)
        X = np.array(
            [
                0.34179688,
                0.24414062,
                -3.22265625,
                -7.86132812,
                -6.15234375,
                -4.83398437,
                0.9765625,
                -6.34765625,
                -10.59570312,
                -11.96289062,
                -8.93554688,
                -7.08007812,
                0.14648438,
                -11.23046875,
                -12.01171875,
                -10.40039062,
                -10.30273438,
                -7.12890625,
                -8.54492188,
                -7.51953125,
                -6.98242188,
                -3.56445312,
                10.25390625,
                20.5078125,
                5.859375,
                0.0,
            ]
        )
        np.testing.assert_array_almost_equal(
            raw.get_data()[:, 0] * dataset.unit_factor, X
        )
        onset = np.array(
            [3.0, 11.012, 18.684]
        )  # events times offset by dataset.interval[0]
        np.testing.assert_array_equal(raw.annotations.onset[:3], onset)
        np.testing.assert_array_equal(raw.annotations.duration, np.ones(48) * 4.0)
        description = ["tongue", "feet", "right_hand"]
        assert all(a == b for a, b in zip(raw.annotations.description[:3], description))


class TestBIDSDataset:
    def test_summary_honors_initialized_search_hook(self, cached_dataset_root):
        class FilteredLocalBIDS(LocalBIDSDataset):
            def _get_path_search_params(self, subject):
                params = super()._get_path_search_params(subject)
                if subject is None and hasattr(self, "subject_list"):
                    params["subjects"] = self.subject_list[-1]
                return params

        dataset = FilteredLocalBIDS(
            cached_dataset_root, events={"fake1": 1}, interval=[0, 3], paradigm="imagery"
        )
        assert dataset.subject_list == ["1", "2"]
        assert dataset._summary_table["#Subj"] == 1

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

    @pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
    def test_local_bids_dataset(self, cached_dataset_root, caplog, monkeypatch):
        import mne_bids

        from moabb.analysis.plotting import _get_dataset_parameters

        discover = Mock(wraps=mne_bids.find_matching_paths)
        monkeypatch.setattr(mne_bids, "find_matching_paths", discover)
        with caplog.at_level(logging.WARNING):
            dataset = LocalBIDSDataset(
                cached_dataset_root,
                events={"fake1": 1, "fake2": 2},
                interval=[0, 3],
                paradigm="imagery",
            )
        discover.assert_called_once()
        assert dataset._summary_table == {
            "#Subj": 2,
            "#Chan": 3,
            "#Classes": 2,
            "#Trials / class": 60,
            "Trials length (s)": 3.0,
            "Freq (Hz)": 128,
            "#Sessions": 2,
            "#Runs": 1,
            "Total_trials": 240,
        }
        assert _get_dataset_parameters(dataset) == (
            "LocalBIDSDataset",
            "imagery",
            2,
            2,
            120,
            3.0,
        )
        # raw data
        raw_data = dataset.get_data()
        assert raw_data.keys() == {"1", "2"}
        for subject_data in raw_data.values():
            assert subject_data.keys() == {"0", "1"}
            for session_data in subject_data.values():
                assert session_data.keys() == {"0"}
                assert isinstance(session_data["0"], mne.io.BaseRaw)

    @pytest.mark.parametrize("preload", [False, True])
    def test_bids_defer_loading_until_filter(self, cached_dataset_root, preload):
        """Reading annotations needs no preload, but the in-place IIR filter does."""
        from moabb.paradigms import MotorImagery

        dataset = LocalBIDSDataset(
            cached_dataset_root,
            events={"fake1": 1, "fake2": 2},
            interval=[0, 3],
            paradigm="imagery",
            read_extra_params={"preload": True} if preload else None,
        )
        no_filter = MotorImagery(fmin=None, fmax=None).make_process_pipelines(
            dataset, return_raws=True
        )[0]
        runs = dataset.get_data(subjects=["1"], process_pipeline=no_filter)["1"]
        for session in runs.values():
            for raw in session.values():
                assert raw.preload == preload
        raw = runs["0"]["0"]
        assert len(raw.annotations)
        expected = raw.copy().load_data().filter(8, 32, method="iir", picks="data")

        pipeline = MotorImagery(fmin=8, fmax=32).make_process_pipelines(
            dataset, return_raws=True
        )[0]
        data = dataset.get_data(subjects=["1"], process_pipeline=pipeline)
        filtered = data["1"]["0"]["0"]
        np.testing.assert_allclose(filtered.get_data(), expected.get_data())
        np.testing.assert_array_equal(filtered.annotations.onset, raw.annotations.onset)

    def test_bids_add_stim_channel_to_lazy_raw(self, cached_dataset_root):
        """BIDS loaders that append a stim channel need writable samples on the copy."""
        from moabb.datasets.utils import stim_channels_with_selected_ids

        dataset = LocalBIDSDataset(
            cached_dataset_root,
            events={"fake1": 1, "fake2": 2},
            interval=[0, 3],
            paradigm="imagery",
        )
        raw = dataset.get_data(subjects=["1"])["1"]["0"]["0"]
        expected, _ = mne.events_from_annotations(raw, event_id=dataset.event_id)
        with_stim = stim_channels_with_selected_ids(raw, dataset.event_id)
        np.testing.assert_array_equal(
            mne.find_events(with_stim, shortest_event=1), expected
        )
        assert not raw.preload

    @pytest.mark.filterwarnings(
        "ignore:Converting data files to BrainVision.*:RuntimeWarning"
    )
    def test_convert_to_bids(self, tmp_path):
        """Test that convert_to_bids saves BrainVision BIDS files without a desc hash."""
        dataset = FakeDataset(
            event_list=["fake1", "fake2"], n_sessions=2, n_subjects=2, n_runs=1
        )
        bids_root = dataset.convert_to_bids(
            path=tmp_path, subjects=[1, 2], overwrite=False
        )

        # The returned path should exist
        assert bids_root.exists()

        # There should be no files with 'desc-' in their names
        bids_files = list(bids_root.rglob("*"))
        for f in bids_files:
            assert "desc-" not in f.name, f"Unexpected desc entity in BIDS file: {f}"

        # No lock files should be written (lock files are part of the cache mechanism only)
        assert not list(bids_root.rglob("*lockfile*")), "Lock files should not be written"

        # EEG BrainVision files should be present for both subjects
        vhdr_files = list(bids_root.rglob("*.vhdr"))
        eeg_files = list(bids_root.rglob("*.eeg"))
        assert len(vhdr_files) > 0, "No BrainVision .vhdr files were written to BIDS root"
        assert len(eeg_files) == len(vhdr_files), "Missing companion .eeg files"
        subjects_found = {f.parent.parent.parent.name for f in vhdr_files}
        assert subjects_found == {"sub-1", "sub-2"}

        # Calling again with overwrite=False should skip (BrainVision files already exist)
        bids_root2 = dataset.convert_to_bids(
            path=tmp_path, subjects=[1, 2], overwrite=False
        )
        assert bids_root2 == bids_root

        # Calling again with overwrite=True should succeed
        bids_root3 = dataset.convert_to_bids(path=tmp_path, subjects=[1], overwrite=True)
        assert bids_root3 == bids_root

    @pytest.mark.filterwarnings(
        "ignore:Converting data files to BrainVision.*:RuntimeWarning"
    )
    @pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
    @pytest.mark.parametrize("format, ext", [("EDF", ".edf"), ("BrainVision", ".vhdr")])
    def test_convert_to_bids_format(self, tmp_path, format, ext):
        """Test that convert_to_bids respects the format parameter."""
        dataset = FakeDataset(
            event_list=["fake1", "fake2"], n_sessions=1, n_subjects=1, n_runs=1
        )
        bids_root = dataset.convert_to_bids(path=tmp_path, subjects=[1], format=format)

        data_files = list(bids_root.rglob(f"*{ext}"))
        assert len(data_files) > 0, f"No {ext} files were written for format={format}"

        # Calling again with overwrite=False should skip
        bids_root2 = dataset.convert_to_bids(
            path=tmp_path, subjects=[1], format=format, overwrite=False
        )
        assert bids_root2 == bids_root

    def test_convert_to_bids_invalid_format(self, tmp_path):
        """Test that convert_to_bids raises on invalid format."""
        dataset = FakeDataset(
            event_list=["fake1", "fake2"], n_sessions=1, n_subjects=1, n_runs=1
        )
        with pytest.raises(ValueError, match="Unsupported format"):
            dataset.convert_to_bids(path=tmp_path, subjects=[1], format="INVALID")

    def test_bids_numeric_sort_and_acq_run_labels(self, tmp_path):
        """Verify numeric (session, run) sorting, acq round-trip, and metadata matching."""
        import mne_bids

        from moabb.datasets.base import BaseBIDSDataset
        from moabb.datasets.bids_interface import sort_bids_paths

        bids_root = tmp_path / "bids_sort"
        sfreq = 128.0
        info = mne.create_info(["C3", "Cz", "C4"], sfreq=sfreq, ch_types="eeg")
        info.set_montage("colin27_1020")

        specs = [
            ("0", "0", "calib"),
            ("0", "1", None),
            ("0", "2", "train"),
            ("0", "10", "test"),
            ("2", "0", None),
            ("10", "0", None),
        ]
        for ses, run, acq in specs:
            raw = mne.io.RawArray(
                np.zeros((3, int(2 * sfreq))), info.copy(), verbose=False
            )
            raw.set_annotations(mne.Annotations([0.2], [0.5], ["fake1"]))
            bp = mne_bids.BIDSPath(
                root=bids_root,
                subject="1",
                session=ses,
                task="imagery",
                run=run,
                acquisition=acq,
                datatype="eeg",
                suffix="eeg",
                extension=".vhdr",
            )
            mne_bids.write_raw_bids(
                raw, bp, format="BrainVision", allow_preload=True, overwrite=True
            )

        found = mne_bids.find_matching_paths(
            root=bids_root, subjects="1", extensions=[".vhdr"], ignore_json=True
        )
        ordered = sort_bids_paths(found)
        assert [(p.session, p.run, p.acquisition) for p in ordered] == specs

        class _SortBIDS(BaseBIDSDataset):
            def _download_subject(
                self, subject, path, force_update, update_path, verbose
            ):
                return str(bids_root)

        ds = _SortBIDS(
            subjects=["1"],
            sessions_per_subject=3,
            events={"fake1": 1},
            code="SortBIDS",
            interval=[0, 1],
            paradigm="imagery",
        )
        subj_data = ds.get_data(subjects=["1"])["1"]
        assert list(subj_data.keys()) == ["0", "2", "10"]
        assert list(subj_data["0"].keys()) == ["0calibration", "1", "2train", "10test"]
        meta = ds.get_additional_metadata("1", "0", "1")
        assert meta is not None and len(meta) == 1
        assert meta["run"].iloc[0] == "1"

    @pytest.mark.parametrize("interval", [[1.0, 3.0], [-0.2, 0.8]])
    @pytest.mark.filterwarnings(
        "ignore:Converting data files to BrainVision.*:RuntimeWarning"
    )
    def test_convert_to_bids_nonzero_interval_roundtrip(self, tmp_path, interval):
        """convert_to_bids must write cue onsets so non-zero interval[0] round-trips."""
        from moabb.paradigms import MotorImagery

        ds = FakeDataset(
            event_list=["fake1", "fake2"],
            n_sessions=1,
            n_subjects=1,
            n_runs=1,
            n_events=12,
            duration=60,
            seed=7,
        )
        ds.interval = interval
        par = MotorImagery()
        X_src, y_src, _ = par.get_data(ds, subjects=[1])

        bids_root = ds.convert_to_bids(path=tmp_path, subjects=[1], format="BrainVision")
        lb = LocalBIDSDataset(
            bids_root, events=ds.event_id, interval=interval, paradigm="imagery"
        )
        X_bids, y_bids, _ = par.get_data(lb, subjects=["1"])

        assert X_src.shape == X_bids.shape
        np.testing.assert_array_equal(y_src, y_bids)
        np.testing.assert_allclose(X_src, X_bids, rtol=1e-5, atol=1e-5)

    @pytest.mark.filterwarnings("ignore:Converting data files to EDF.*:RuntimeWarning")
    def test_convert_to_bids_edf_pads_without_dropping_trailing_trial_or_bad_date(
        self, tmp_path
    ):
        """EDF export pads trailing <1s samples and sanitizes out-of-range meas_date."""
        import datetime

        class _OddLenFake(FakeDataset):
            def _get_single_subject_data(self, subject):
                data = super()._get_single_subject_data(subject)
                raw = data["0"]["0"]
                # 10.5 s at 128 Hz = 1344 samples (not divisible by 128)
                n_keep = 1344
                arr = raw.get_data()[:, :n_keep].copy()
                # Clear stim channel and place 2 events, the last ending inside the final <1s
                stim_idx = raw.ch_names.index("stim")
                arr[stim_idx, :] = 0.0
                arr[stim_idx, 128] = 1.0  # 1.0s
                arr[stim_idx, 1152] = (
                    2.0  # 9.0s -> ends at 10.0s (inside final <1s record)
                )
                out = mne.io.RawArray(arr, raw.info.copy(), verbose=False)
                out.set_meas_date(
                    datetime.datetime(9999, 1, 1, tzinfo=datetime.timezone.utc)
                )
                return {"0": {"0": out}}

        ds = _OddLenFake(
            event_list=["fake1", "fake2"],
            n_sessions=1,
            n_subjects=1,
            n_runs=1,
            sfreq=128,
            duration=12,
            seed=3,
        )
        ds.interval = [0, 1]
        bids_root = ds.convert_to_bids(path=tmp_path, subjects=[1], format="EDF")
        lb = LocalBIDSDataset(
            bids_root, events=ds.event_id, interval=[0, 1], paradigm="imagery"
        )
        raw_out = lb.get_data(subjects=["1"])["1"]["0"]["0"]
        assert raw_out.n_times == 1408  # padded up to 11 * 128
        descs = [str(d).lower() for d in raw_out.annotations.description]
        assert not any("boundary" in d for d in descs)
        assert sorted(raw_out.annotations.description) == ["fake1", "fake2"]

    def test_convert_to_bids_sanitizes_placeholder_birthday_and_bogus_age(self, tmp_path):
        """Placeholder birthdays (0001-01-01) and bogus ages must not break read_raw_bids."""
        import csv
        import datetime

        import mne_bids

        class _SentinelBirthdayFake(FakeDataset):
            def _get_single_subject_data(self, subject):
                data = super()._get_single_subject_data(subject)
                raw = data["0"]["0"]
                raw.set_meas_date(
                    datetime.datetime(2019, 6, 1, tzinfo=datetime.timezone.utc)
                )
                raw.info["subject_info"] = {
                    "his_id": f"sub-{subject}",
                    "birthday": datetime.date(1, 1, 1),
                }
                return {"0": {"0": raw}}

        ds = _SentinelBirthdayFake(
            event_list=["fake1", "fake2"],
            n_sessions=1,
            n_subjects=1,
            n_runs=1,
            sfreq=128,
            duration=10,
            seed=4,
        )
        bids_root = ds.convert_to_bids(path=tmp_path, subjects=[1])
        tsv_path = bids_root / "participants.tsv"
        with open(tsv_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert len(rows) == 1
        assert rows[0]["age"] == "n/a" or float(rows[0]["age"]) < 150

        # Also verify _update_participants_tsv overwrites an existing bogus age (e.g. 2018).
        from moabb.datasets.bids_interface import _update_participants_tsv
        from moabb.datasets.metadata.schema import (
            AcquisitionMetadata,
            DatasetMetadata,
            ExperimentMetadata,
            ParticipantMetadata,
        )

        rows[0]["age"] = "2018"
        with open(tsv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        meta = DatasetMetadata(
            acquisition=AcquisitionMetadata(
                sampling_rate=128.0, channel_types={"eeg": 3}
            ),
            experiment=ExperimentMetadata(paradigm="imagery", n_classes=2),
            participants=ParticipantMetadata(n_subjects=1, ages=[35]),
        )
        _update_participants_tsv(bids_root, 1, meta)
        with open(tsv_path, newline="", encoding="utf-8-sig") as f:
            updated = list(csv.DictReader(f, delimiter="\t"))
        assert updated[0]["age"] == "35"

        # Round-trip via read_raw_bids must not raise OverflowError.
        bpaths = mne_bids.find_matching_paths(
            root=bids_root, subjects="1", datatypes="eeg", extensions=".vhdr"
        )
        assert len(bpaths) == 1
        raw_back = mne_bids.read_raw_bids(bpaths[0], verbose=False)
        assert raw_back.n_times > 0


class TestKojima2024A:
    def test_convert_subject_to_subject_id(self):
        ds = Kojima2024A()
        assert ds.convert_subject_to_subject_id(1) == "A"
        assert ds.convert_subject_to_subject_id(3) == "C"
        assert ds.convert_subject_to_subject_id(list(range(1, 12))) == [
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "J",
            "K",
        ]
        with pytest.raises(TypeError):
            ds.convert_subject_to_subject_id(1.5)

    @pytest.mark.skip(
        reason="Skipping due to network/download issues with dataverse.harvard.edu"
    )
    def test_data_shape(self):
        ds = Kojima2024A()
        paradigm = P300()
        X, labels, meta = paradigm.get_data(dataset=ds, subjects=[1])

        # number of channels
        assert X.shape[1] == 64

        # number of samples
        assert X.shape[0] == len(labels)


class TestKojima2024B:
    def test_convert_subject_to_subject_id(self):
        ds = Kojima2024B(
            events={"Target": EVENTS["Target"], "NonTarget": EVENTS["NonTarget"]}
        )
        assert ds.convert_subject_to_subject_id(1) == "A"
        assert ds.convert_subject_to_subject_id(3) == "C"
        assert ds.convert_subject_to_subject_id(list(range(1, 16))) == [
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "J",
            "K",
            "L",
            "M",
            "N",
            "O",
        ]
        with pytest.raises(TypeError):
            ds.convert_subject_to_subject_id(1.5)

    @pytest.mark.skip(
        reason="Skipping due to network/download issues with dataverse.harvard.edu"
    )
    def test_get_task_run(self):
        ds = Kojima2024B(
            events={"Target": EVENTS["Target"], "NonTarget": EVENTS["NonTarget"]}
        )
        paradigm = P300(ignore_relabelling=True)
        X, labels, _meta = ds.get_block_repetition(
            paradigm, [1], ["2stream"], [1, 2, 3, 4, 5, 6]
        )

        # number of channels
        assert X.shape[1] == 64

        # number of samples
        assert X.shape[0] == len(labels)
        assert X.shape[0] == 1440

    @pytest.mark.skip(
        reason="Skipping due to network/download issues with dataverse.harvard.edu"
    )
    def test_other_events_than_target(self):
        ds = Kojima2024B(
            events={"D1": EVENTS["D1"], "D2": EVENTS["D2"], "S1": EVENTS["S1"]}
        )
        paradigm = P300(events=["D1", "D2", "S1"])
        _X, Y, _meta = paradigm.get_data(dataset=ds, subjects=[1])
        assert len(np.unique(Y)) == 3
        assert "D1" in Y
        assert "D2" in Y
        assert "S1" in Y


class TestDatasetMetadata:
    """Tests for the metadata property on BaseDataset."""

    def test_metadata_property_returns_datasetmetadata_or_none(self):
        """Ensure metadata property returns DatasetMetadata or None."""
        dataset = BNCI2014_001()
        metadata = dataset.metadata

        # Should return DatasetMetadata for datasets in the catalog
        assert metadata is not None
        assert isinstance(metadata, DatasetMetadata)

    def test_metadata_property_is_cached(self):
        """Ensure metadata property uses caching."""
        dataset = BNCI2014_001()

        # Access metadata twice
        metadata1 = dataset.metadata
        metadata2 = dataset.metadata

        # Should be the same object (cached)
        assert metadata1 is metadata2

    def test_metadata_has_required_fields(self):
        """Ensure metadata has required fields populated."""
        dataset = BNCI2014_001()
        metadata = dataset.metadata

        assert metadata is not None

        # Check required fields exist and are valid
        assert metadata.participants is not None
        assert metadata.participants.n_subjects > 0

        assert metadata.acquisition is not None
        assert metadata.acquisition.sampling_rate > 0

        assert metadata.experiment is not None
        assert metadata.experiment.paradigm in [
            "imagery",
            "p300",
            "ssvep",
            "cvep",
            "rstate",
        ]

    def test_metadata_matches_dataset_properties(self):
        """Ensure metadata is consistent with dataset properties."""
        dataset = BNCI2014_001()
        metadata = dataset.metadata

        assert metadata is not None

        # Number of subjects should match
        assert metadata.participants.n_subjects == len(dataset.subject_list)

        # Paradigm should match
        assert metadata.experiment.paradigm == dataset.paradigm

    @pytest.mark.parametrize("dataset_class", dataset_list)
    def test_all_datasets_have_metadata_property(self, dataset_class):
        """Ensure every dataset class has the metadata property."""
        kwargs = {}
        if inspect.signature(dataset_class).parameters.get("accept"):
            kwargs["accept"] = True

        dataset = dataset_class(**kwargs)

        # All datasets should have the metadata property
        assert hasattr(dataset, "metadata")

        # The property should return DatasetMetadata or None
        metadata = dataset.metadata
        assert metadata is None or isinstance(metadata, DatasetMetadata)

    def test_fake_dataset_metadata_is_none(self):
        """Ensure FakeDataset returns None for metadata (not in catalog)."""
        dataset = FakeDataset()
        metadata = dataset.metadata

        # FakeDataset is not in the catalog, should return None
        assert metadata is None

    def test_get_dataset_metadata_consistency(self):
        """Ensure get_dataset_metadata and .metadata property return same data."""
        dataset = BNCI2014_001()
        metadata_from_property = dataset.metadata
        metadata_from_function = get_dataset_metadata("BNCI2014_001")

        assert metadata_from_property is not None
        assert metadata_from_function is not None

        # Should have same values (but may be different objects after serialization)
        assert (
            metadata_from_property.participants.n_subjects
            == metadata_from_function.participants.n_subjects
        )
        assert (
            metadata_from_property.acquisition.sampling_rate
            == metadata_from_function.acquisition.sampling_rate
        )
        assert (
            metadata_from_property.experiment.paradigm
            == metadata_from_function.experiment.paradigm
        )

    @pytest.mark.parametrize("dataset_class", dataset_list)
    def test_all_datasets_have_license(self, dataset_class):
        """Ensure every dataset has a license in its documentation metadata."""
        kwargs = {}
        if inspect.signature(dataset_class).parameters.get("accept"):
            kwargs["accept"] = True

        dataset = dataset_class(**kwargs)
        metadata = dataset.metadata

        if metadata is None:
            pytest.skip(f"{dataset_class.__name__} has no metadata catalog entry")

        assert metadata.documentation is not None, (
            f"{dataset_class.__name__} has no documentation metadata defined"
        )
        assert metadata.documentation.license is not None, (
            f"{dataset_class.__name__} is missing a license in its documentation metadata"
        )

    @pytest.mark.download
    def test_n_channels_matches_raw_data(self):
        """Ensure metadata n_channels matches actual raw data channel count."""
        dataset = BNCI2014_001()
        metadata = dataset.metadata
        assert metadata is not None

        data = dataset.get_data(subjects=[dataset.subject_list[0]])
        subject_data = data[dataset.subject_list[0]]

        # Check first session, first run
        first_session = next(iter(subject_data.values()))
        first_run = next(iter(first_session.values()))

        # Exclude stim channels (added by MOABB, not actually recorded)
        n_channels = sum(
            1 for ch_type in first_run.get_channel_types() if ch_type != "stim"
        )
        assert n_channels == metadata.acquisition.n_channels, (
            f"Channel count mismatch for {dataset.code}: "
            f"raw has {n_channels} non-stim channels, "
            f"metadata says {metadata.acquisition.n_channels}"
        )

    @pytest.mark.download
    @pytest.mark.parametrize(
        "dataset_class",
        [ds for ds in dataset_list if ds.__name__ in DATASET_METADATA_CATALOG],
    )
    def test_metadata_matches_raw_data(self, dataset_class):
        """Ensure metadata matches actual raw data (data is ground truth)."""
        from collections import Counter

        kwargs = {}
        if inspect.signature(dataset_class).parameters.get("accept"):
            kwargs["accept"] = True

        dataset = dataset_class(**kwargs)
        metadata = dataset.metadata
        name = dataset_class.__name__

        data = dataset.get_data(subjects=[dataset.subject_list[0]])
        subject_data = data[dataset.subject_list[0]]

        first_session = next(iter(subject_data.values()))
        first_run = next(iter(first_session.values()))

        # --- Sampling rate ---
        assert first_run.info["sfreq"] == metadata.acquisition.sampling_rate, (
            f"Sampling rate mismatch for {name}: "
            f"data has {first_run.info['sfreq']} Hz, "
            f"metadata says {metadata.acquisition.sampling_rate} Hz"
        )

        # --- Channel counts by type (exclude stim, added by MOABB) ---
        raw_types = dict(zip(first_run.ch_names, first_run.get_channel_types()))
        raw_counts = Counter(raw_types.values())
        raw_counts.pop("stim", None)

        n_non_stim = sum(raw_counts.values())
        assert n_non_stim == metadata.acquisition.n_channels, (
            f"Channel count mismatch for {name}: "
            f"data has {n_non_stim} non-stim channels, "
            f"metadata says {metadata.acquisition.n_channels}"
        )

        for ch_type, meta_count in metadata.acquisition.channel_types.items():
            raw_count = raw_counts.get(ch_type, 0)
            assert raw_count == meta_count, (
                f"Channel type '{ch_type}' count mismatch for {name}: "
                f"data has {raw_count}, metadata says {meta_count}"
            )

        # --- Channel names (exclude stim, added by MOABB) ---
        raw_non_stim_names = sorted(
            n for n, ch_type in raw_types.items() if ch_type != "stim"
        )
        if metadata.acquisition.sensors:
            assert sorted(metadata.acquisition.sensors) == raw_non_stim_names, (
                f"Channel name mismatch for {name}: "
                f"only in metadata: "
                f"{set(metadata.acquisition.sensors) - set(raw_non_stim_names)}, "
                f"only in data: "
                f"{set(raw_non_stim_names) - set(metadata.acquisition.sensors)}"
            )

        # --- Number of sessions ---
        n_sessions_data = len(subject_data)
        assert n_sessions_data == metadata.sessions_per_subject, (
            f"Sessions per subject mismatch for {name}: "
            f"data has {n_sessions_data}, metadata says {metadata.sessions_per_subject}"
        )

        # --- Number of runs per session ---
        n_runs_data = len(first_session)
        assert n_runs_data == metadata.runs_per_session, (
            f"Runs per session mismatch for {name}: "
            f"data has {n_runs_data}, metadata says {metadata.runs_per_session}"
        )

        # --- Number of subjects ---
        n_subjects_data = len(dataset.subject_list)
        assert n_subjects_data == metadata.participants.n_subjects, (
            f"Number of subjects mismatch for {name}: "
            f"data has {n_subjects_data}, metadata says {metadata.participants.n_subjects}"
        )


class TestReturnAllModalities:
    """Tests for the return_all_modalities parameter."""

    def test_default_false(self):
        """Verify return_all_modalities defaults to False."""
        dataset = FakeDataset()
        assert dataset.return_all_modalities is False

    def test_set_true(self):
        """Verify return_all_modalities can be set to True."""
        dataset = FakeDataset(return_all_modalities=True)
        assert dataset.return_all_modalities is True

    def test_set_dict(self):
        """Verify return_all_modalities accepts a dict of channel types."""
        ch_dict = {"eeg": True, "eog": True}
        dataset = FakeDataset(return_all_modalities=ch_dict)
        assert dataset.return_all_modalities == ch_dict

    def test_keyword_only(self):
        """Verify return_all_modalities must be passed as keyword argument."""
        sig = inspect.signature(FakeDataset)
        param = sig.parameters["return_all_modalities"]
        assert param.kind == inspect.Parameter.KEYWORD_ONLY

    def test_pick_channels_dict(self):
        """Verify pick_channels_for_modalities works with a dict."""
        import mne

        from moabb.datasets._channel_pick import pick_channels_for_modalities

        info = mne.create_info(
            ["C3", "C4", "EOG1", "EMG1", "STI"], 256, ["eeg", "eeg", "eog", "emg", "stim"]
        )
        # False → EEG only
        picks_false = pick_channels_for_modalities(info, False)
        assert list(picks_false) == [0, 1]
        # True → all except stim
        picks_true = pick_channels_for_modalities(info, True)
        assert list(picks_true) == [0, 1, 2, 3]
        # dict(eeg=True, eog=True) → EEG + EOG
        picks_dict = pick_channels_for_modalities(info, {"eeg": True, "eog": True})
        assert list(picks_dict) == [0, 1, 2]
        # dict(eog=True) → EOG only
        picks_eog = pick_channels_for_modalities(info, {"eog": True})
        assert list(picks_eog) == [2]
        # dict with stim=True should still exclude stim
        picks_no_stim = pick_channels_for_modalities(info, {"eeg": True, "stim": True})
        assert list(picks_no_stim) == [0, 1]

    @pytest.mark.parametrize("dataset_class", dataset_list)
    def test_keyword_only_all_datasets(self, dataset_class):
        """Verify return_all_modalities is keyword-only in all datasets."""
        sig = inspect.signature(dataset_class)
        if "return_all_modalities" not in sig.parameters:
            pytest.skip(f"{dataset_class.__name__} does not have return_all_modalities")
        param = sig.parameters["return_all_modalities"]
        assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
            f"{dataset_class.__name__}: return_all_modalities should be keyword-only"
        )


def _make_dataset(dataset_cls, **extra_kwargs):
    """Instantiate a dataset, handling special constructor args like accept."""
    kwargs = dict(extra_kwargs)
    if inspect.signature(dataset_cls).parameters.get("accept"):
        kwargs["accept"] = True
    return dataset_cls(**kwargs)


def _is_valid_event_value(v):
    """Check that v is int (not bool) or a list/tuple of such."""
    if isinstance(v, (list, tuple)):
        return all(
            isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in v
        )
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


# Datasets that use subjects= to rebuild the subject pool rather than filter
_CUSTOM_SUBJECT_HANDLING = {"RomaniBF2025ERP"}
_ALIAS_NAMES = {old for old, _, _ in aliases_list}


@pytest.mark.parametrize("dataset_cls", dataset_list)
def test_constructor_defaults_and_properties(dataset_cls):
    """Default instantiation: all subjects exposed, n_sessions > 0."""
    ds = _make_dataset(dataset_cls)
    name = dataset_cls.__name__
    assert ds.subject_list == ds.all_subjects
    assert len(ds.all_subjects) > 0, f"{name} has no subjects"
    assert ds.n_sessions > 0, f"{name} has n_sessions <= 0"


@pytest.mark.parametrize("dataset_cls", dataset_list)
def test_constructor_events_integrity(dataset_cls):
    """event_id keys must be str, values must be int or list[int]."""
    ds = _make_dataset(dataset_cls)
    name = dataset_cls.__name__
    assert isinstance(ds.event_id, dict), f"{name}: event_id not a dict"
    for k, v in ds.event_id.items():
        assert isinstance(k, str), f"{name}: event key {k!r} is not str"
        assert _is_valid_event_value(v), f"{name}: event {k!r}={v!r} is not int/list[int]"


@pytest.mark.parametrize("dataset_cls", dataset_list)
def test_constructor_subject_filtering(dataset_cls):
    """subjects= should filter subject_list without mutating all_subjects."""
    name = dataset_cls.__name__
    if "subjects" not in inspect.signature(dataset_cls).parameters:
        pytest.skip(f"{name} has no 'subjects' parameter")
    if name in _CUSTOM_SUBJECT_HANDLING:
        pytest.skip(f"{name} uses custom subject handling")

    ds_full = _make_dataset(dataset_cls)
    if len(ds_full.all_subjects) < 2:
        pytest.skip(f"{name} has fewer than 2 subjects")

    first_two = ds_full.all_subjects[:2]
    ds_filtered = _make_dataset(dataset_cls, subjects=first_two)
    assert ds_filtered.subject_list == first_two
    assert ds_filtered.all_subjects == ds_full.all_subjects


@pytest.mark.parametrize("dataset_cls", dataset_list)
def test_constructor_summary_table_cross_ref(dataset_cls):
    """Cross-check subject/session counts against summary CSV."""
    name = dataset_cls.__name__
    if not hasattr(dataset_cls, "_summary_table"):
        pytest.skip(f"{name} not in summary CSV")
    if "Fake" in name or name in _ALIAS_NAMES:
        pytest.skip(f"{name} is fixture or alias")

    ds = _make_dataset(dataset_cls)
    table = dataset_cls._summary_table
    mismatches = []
    for col, actual in [("#Subj", len(ds.all_subjects)), ("#Sessions", ds.n_sessions)]:
        try:
            expected = int(table.get(col, ""))
            if actual != expected:
                mismatches.append(f"{col}: code={actual}, CSV={expected}")
        except (ValueError, TypeError):
            pass
    if mismatches:
        warnings.warn(
            f"{name} summary CSV mismatch: {'; '.join(mismatches)}", stacklevel=1
        )


def test_lee2024_data_path_downloads_the_real_upstream_inventory(tmp_path, monkeypatch):
    """gh-1142: the file list comes from a real inventory (NEMAR manifest or
    upstream git tree), subject 8's unpadded upstream names are normalized to
    the padded names the loader reads, and every fetch goes through data_dl."""
    import moabb.datasets.download as dl
    from moabb.datasets import Lee2024_DL
    from moabb.datasets.lee2024 import Lee2024

    inventory = [
        "Doorlock/Dat_sub08/sub8_Testing1.mat",
        "Doorlock/Dat_sub08/cal_sig.mat",
        "Doorlock/Dat_sub01/sub01_Testing1.mat",
        "Doorlock/Dat_sub01/param.mat",
    ]
    monkeypatch.setattr(Lee2024, "_upstream_paths", inventory)
    calls = []
    monkeypatch.setattr(
        dl, "data_dl", lambda url, sign, fname=None, **k: calls.append((url, fname))
    )

    Lee2024_DL().data_path(8, path=str(tmp_path))
    assert calls == [
        (
            "https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset"
            "/main/Doorlock/Dat_sub08/cal_sig.mat",
            "Doorlock/Dat_sub08/cal_sig.mat",
        ),
        (
            "https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset"
            "/main/Doorlock/Dat_sub08/sub8_Testing1.mat",
            "Doorlock/Dat_sub08/sub08_Testing1.mat",  # padded for the loader
        ),
    ]

    calls.clear()
    # With a NEMAR store manifest present, the inventory is read from it and
    # the upstream tree is never consulted.
    store = tmp_path / "store"
    store.mkdir()
    (store / "sourcedata_provenance.json").write_text(
        json.dumps({"files": [{"file": "Dat_sub01/sub01_Testing1.mat"}]})
    )
    dataset = Lee2024_DL()
    monkeypatch.setattr(dataset, "_sourcedata_store", lambda *args, **kwargs: store)
    monkeypatch.setattr(
        Lee2024, "_upstream_tree", classmethod(lambda cls: pytest.fail("tree used"))
    )
    dataset.data_path(1, path=str(tmp_path))
    assert [fname for _, fname in calls] == ["Doorlock/Dat_sub01/sub01_Testing1.mat"]


def test_netbci2026_events_replace_markers_and_off_rate_run_is_resampled(
    tmp_path, monkeypatch
):
    """Each trial is epoched once and an off-rate run yields 250 Hz epochs.

    The .vmrk carries the same two codes as events.tsv; adding rather than
    replacing would double every trial (the Iwama2023 failure mode). Ten runs
    are at 249.9 Hz (six at 1000 Hz, same resample path); event times are kept.
    """
    sfreq = 249.89999389648438
    info = mne.create_info(["C3", "C4"], sfreq, "eeg")
    raw = mne.io.RawArray(np.zeros((2, int(40 * sfreq))), info, verbose=False)
    onsets = [7.314926149046683, 14.249700227984265, 21.0, 28.0]
    raw.set_annotations(
        mne.Annotations(onsets, [0.0] * 4, ["Stimulus/S  1", "Stimulus/S  2"] * 2)
    )
    stem = tmp_path / "sub-01_ses-01_task-MotorImageryRest_run-04"
    (tmp_path / f"{stem.name}_events.tsv").write_text(
        "onset\tduration\ttrial_type\tvalue\tsample\n"
        + "".join(
            f"{o}\t0.0\t{v}\t{v}\t{int(o * sfreq)}\n"
            for o, v in zip(onsets, [1, 2, 1, 2])
        )
    )
    dataset = db.NETBCI2026(subjects=[1])
    bids_path = SimpleNamespace(fpath=f"{stem}_eeg.vhdr", session="01", run="04")
    monkeypatch.setattr(dataset, "bids_paths", Mock(return_value=[bids_path]))
    reader = Mock(return_value=raw.copy())
    monkeypatch.setattr(mne.io, "read_raw_brainvision", reader)
    out = dataset._get_single_subject_data(1)["01"]["04"]
    dataset.bids_paths.assert_called_once_with(1)
    assert str(reader.call_args.args[0]) == f"{stem}_eeg.vhdr"
    assert out.info["sfreq"] == 250.0
    events = mne.find_events(out, shortest_event=0, verbose=False)
    assert events[:, 2].tolist() == [1, 2, 1, 2]
    np.testing.assert_allclose(events[:, 0] / 250.0, onsets, atol=4e-3)


def test_netbci2026_subject_members_are_eeg_motor_imagery_only():
    names = [
        "sub-01/",
        "sub-01/ses-01/eeg/sub-01_ses-01_task-MotorImageryRest_run-01_eeg.eeg",
        "sub-01/ses-01/eeg/sub-01_ses-01_task-MotorImageryRest_run-01_events.tsv",
        "sub-01/ses-01/eeg/sub-01_ses-01_space-CapTrak_electrodes.tsv",
        "sub-01/ses-01/eeg/sub-01_ses-01_task-rest_run-01_eeg.eeg",
        "sub-01/ses-01/meg/sub-01_ses-01_task-MotorImageryRest_run-01_meg.fif",
        "sub-01/ses-01/.DS_Store",
        "sub-10/ses-01/eeg/sub-10_ses-01_task-MotorImageryRest_run-01_eeg.eeg",
        "__MACOSX/sub-01/ses-01/._.DS_Store",
    ]
    infos = [zipfile.ZipInfo(name) for name in names]
    for offset, info in enumerate(reversed(infos)):
        info.header_offset = offset  # archive order differs from listing order
    members = db.NETBCI2026._subject_members(infos, 1)
    assert [info.filename for info in members] == [names[3], names[2], names[1]]


def test_netbci2026_staged_subject_skips_the_network(tmp_path, monkeypatch):
    netbci = db.netbci2026
    root = tmp_path / "MNE-netbci2026-data"
    for ses in range(1, 5):
        eeg = root / "sub-02" / f"ses-{ses:02d}" / "eeg"
        eeg.mkdir(parents=True)
        for run in range(1, 7):
            stem = f"sub-02_ses-{ses:02d}_task-MotorImageryRest_run-{run:02d}_"
            for suffix in netbci._RUN_SUFFIXES:
                (eeg / f"{stem}{suffix}").touch()
    monkeypatch.setattr(netbci, "get_dataset_path", Mock(return_value=str(tmp_path)))
    monkeypatch.delattr(netbci.requests, "Session")  # any network use fails
    assert db.NETBCI2026()._download_subject(2, None, False, None, None) == str(root)


class _BytesRemote:
    """Stand-in for ``netbci2026._HTTPRangeFile`` backed by local bytes."""

    def __init__(self, data):
        self.data = data
        self.n_requests = 0

    def read_range(self, start, length):
        self.n_requests += 1
        return self.data[start : start + length]


@pytest.mark.parametrize(
    "compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED], ids=["stored", "deflated"]
)
def test_netbci2026_read_member_one_request_and_crc(compression):
    payload = {"a/first.eeg": b"\x00\x01" * 5000, "a/second.tsv": b"onset\tvalue\n1\t1\n"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for name, data in payload.items():
            zf.writestr(name, data)
    remote = _BytesRemote(buf.getvalue())
    infos = zipfile.ZipFile(buf).infolist()
    for info in infos:
        assert db.NETBCI2026._read_member(remote, info) == payload[info.filename]
    assert remote.n_requests == len(infos)  # one range request per member

    corrupt = bytearray(remote.data)
    corrupt[infos[0].header_offset + 30 + len(infos[0].filename) + 10] ^= 0xFF
    with pytest.raises((OSError, zlib.error)):
        db.NETBCI2026._read_member(_BytesRemote(bytes(corrupt)), infos[0])


def test_netbci2026_root_files_are_md5_checked(tmp_path, monkeypatch):
    netbci = db.netbci2026
    session = Mock()
    session.get.return_value.content = b"tampered"
    monkeypatch.setattr(netbci, "get_dataset_path", Mock(return_value=str(tmp_path)))
    monkeypatch.setattr(netbci.requests, "Session", Mock(return_value=session))
    with pytest.raises(OSError, match="MD5"):
        db.NETBCI2026()._download_subject(3, None, False, None, None)
