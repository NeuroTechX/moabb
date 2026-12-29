"""BigP3BCI dataset — the largest public P300 BCI dataset.

Mainsah, Fleeting, Balmat, Sellers, & Collins (2025).
PhysioNet DOI: 10.13026/0byy-ry86

Contains ~267 subjects across 20 studies (A through S2), each with
16 or 32 EEG channels sampled at 256 Hz. Studies use either a 6x6 or
9x8 character grid. Some studies include ALS patients.

Each study is exposed as a separate MOABB dataset class (e.g.,
``Mainsah2025_A``, ``Mainsah2025_B``, ..., ``Mainsah2025_S2``).
"""

import hashlib
import json
import logging
import re
import warnings
from dataclasses import replace
from functools import partialmethod
from pathlib import Path

import mne
import numpy as np

from . import download as dl
from .base import BaseDataset
from .metadata.schema import (
    AcquisitionMetadata,
    BCIApplicationMetadata,
    CrossValidationMetadata,
    DatasetMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    SignalProcessingMetadata,
    Tags,
)


log = logging.getLogger(__name__)

_BASE_URL = "https://physionet.org/files/bigp3bci/1.0.0/"
_MANIFEST_URL = _BASE_URL + "SHA256SUMS.txt"
_DOI = "10.13026/0byy-ry86"
_SIGN = "Mainsah2025"

# Sampling rate of every BigP3BCI recording (g.USBamp, BCI2000).
_SFREQ = 256.0

_P300_EVENTS = {"Target": 2, "NonTarget": 1}
_COGNITIVE_EVENTS = {"error": 2, "correct": 1}
_COGNITIVE_NO_TEST_SUBJECTS = {"B": {16}, "O": {14}}
_COGNITIVE_UNSUPPORTED_STUDIES = {
    "P": "Test runs use free/predictive spelling without CurrentTarget labels",
    "Q": "DisplayResults is 0 (feedback not presented) across all runs",
}


def _restore_nominal_rate(raw, edf_path):
    """Return ``raw`` at exactly 256 Hz when its header rate is a rounding artefact.

    Each EDF stores the whole run as one data record whose duration field has
    eight characters, so the duration is truncated (35208 samples / 256 Hz =
    137.53125 s is written ``137.5312``) and MNE derives rates such as
    256.00009 Hz that differ from file to file. Epochs of runs with different
    rates cannot be concatenated, so the samples are relabelled at 256 Hz
    (no resampling). A header rate that is not explained by this truncation
    (more than one sample of drift over the run) raises.
    """
    sfreq = raw.info["sfreq"]
    if sfreq == _SFREQ:
        return raw
    drift = raw.n_times * abs(1.0 / _SFREQ - 1.0 / sfreq) * _SFREQ
    if drift >= 1.0:
        raise ValueError(
            f"Mainsah2025 recording sampled at {sfreq} Hz, expected {_SFREQ:g} Hz "
            f"(drift of {drift:.1f} samples over the run): {edf_path}"
        )
    info = mne.create_info(raw.ch_names, _SFREQ, raw.get_channel_types())
    fixed = mne.io.RawArray(raw.get_data(), info, verbose=False)
    fixed.set_meas_date(raw.info["meas_date"])
    fixed.set_annotations(raw.annotations)
    return fixed


# Module-level manifest cache (parsed once, shared across instances)
_manifest_cache = None

# fmt: off
_STUDY_CONFIGS = {
    "A": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 9, 14, 15, 16, 17, 19],
        "n_sessions": 1,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": None,
    },
    "B": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21],
        "n_sessions": 8,
        "n_eeg": 16,
        "grid": "6x6",
        "has_als": True,
        "associated_paper_doi": "10.1007/978-3-642-21852-1_54",
    },
    "C": {
        "subjects": [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 20, 21, 22],
        "n_sessions": 1,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1109/TNSRE.2014.2374471",
    },
    "D": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        "n_sessions": 1,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1109/TNSRE.2014.2321290",
    },
    "E": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1109/TNSRE.2014.2321290",
    },
    "F": {
        "subjects": [3, 5, 6, 7, 8, 20, 21, 23, 24, 25],
        "n_sessions": 3,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": True,
        "associated_paper_doi": "10.1088/1741-2560/12/1/016013",
        "reference": "right mastoid",
        "ground": "left mastoid",
    },
    "G": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.3217/978-3-85125-378-8-80",
    },
    "H": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2552/aa776b",
    },
    "I": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2552/aa7525",
        "reference": "right mastoid",
        "ground": "left mastoid",
    },
    "J": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "6x6",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2552/aa7525",
        "reference": "right mastoid",
        "ground": "left mastoid",
    },
    "K": {
        "subjects": [1, 2, 3, 4, 9],
        "n_sessions": 2,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": None,
    },
    "L": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "6x6",
        "has_als": True,
        "associated_paper_doi": "10.1177/1550059417737443",
    },
    "M": {
        "subjects": [4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        "n_sessions": 1,
        "n_eeg": 16,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1109/TBME.2026.3751654",
    },
    "N": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8],
        "n_sessions": 2,
        "n_eeg": 16,
        "grid": "6x6",
        "has_als": True,
        "associated_paper_doi": "10.1088/1741-2560/13/6/066018",
    },
    "O": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
        "n_sessions": 2,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2560/8/2/025024",
    },
    "P": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "n_sessions": 2,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1080/10447318.2011.535754",
    },
    "Q": {
        "subjects": list(range(1, 37)),
        "n_sessions": 3,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1016/j.clinph.2017.07.397",
    },
    "R": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "n_sessions": 2,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1080/2326263X.2018.1433776",
    },
    "S1": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "n_sessions": 1,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2552/aaff22",
    },
    "S2": {
        "subjects": [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28],
        "n_sessions": 1,
        "n_eeg": 32,
        "grid": "9x8",
        "has_als": False,
        "associated_paper_doi": "10.1088/1741-2552/aaff22",
    },
}
# fmt: on

# Shared documentation metadata
_DOCUMENTATION = DocumentationMetadata(
    doi=_DOI,
    description=(
        "BigP3BCI: the largest public P300 BCI dataset, containing EEG "
        "recordings from ~267 subjects across 20 studies using 6x6 or 9x8 "
        "character grids with various stimulus paradigms."
    ),
    investigators=[
        "Boyla Mainsah",
        "Chance Fleeting",
        "Thomas Balmat",
        "Eric Sellers",
        "Leslie Collins",
    ],
    senior_author="Leslie Collins",
    institution="Duke University; East Tennessee State University",
    institution_department="Department of Electrical and Computer Engineering (Duke University); Department of Psychology (East Tennessee State University)",
    country="US",
    repository="PhysioNet",
    data_url="https://physionet.org/content/bigp3bci/1.0.0/",
    publication_year=2025,
    ethics_approval=[
        "Duke University Institutional Review Board",
        "East Tennessee State University Institutional Review Board",
    ],
    funding=[
        "National Institutes of Health (NIH) R01DC009834",
        "National Institutes of Health (NIH) R21DC018156",
        "Duke University Energy Initiative",
    ],
    keywords=["P300", "ERP", "BCI", "speller", "ALS", "EEG", "BCI2000"],
    license="CC-BY-4.0",
)


def _parse_manifest(manifest_path):
    """Parse SHA256SUMS.txt into a nested dict of EDF file paths.

    Returns
    -------
    dict
        ``{study: {subj_id: {session_int: [relative_paths]}}}``
    """
    result = {}
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if not line.endswith(".edf"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                continue
            path = parts[1]
            m = re.match(
                r"bigP3BCI-data/Study([\w-]+)/([\w-]+)/SE(\d+)/"
                r"(Test|Train)/([\w-]+)/(.+\.edf)",
                path,
            )
            if not m:
                continue
            study, subj_str, session_str = m.group(1), m.group(2), m.group(3)
            session = int(session_str)

            result.setdefault(study, {})
            result[study].setdefault(subj_str, {})
            result[study][subj_str].setdefault(session, [])
            result[study][subj_str][session].append(path)

    # Sort file lists for deterministic ordering
    for study in result.values():
        for subj in study.values():
            for sess in subj:
                subj[sess].sort()
    return result


def _get_manifest_path():
    """Return local path for the cached manifest file."""
    path = Path(dl.get_dataset_path(_SIGN, None))
    root = path / f"MNE-{_SIGN}-data"
    root.mkdir(parents=True, exist_ok=True)
    return root / "SHA256SUMS.txt"


class Mainsah2025(BaseDataset):
    """Base class for the BigP3BCI dataset by Mainsah et al. 2025 [1]_.

    BigP3BCI is the largest publicly available P300-based BCI dataset,
    containing EEG data from approximately 267 participants across 20
    studies (A through S2). Studies were conducted at Duke University
    and East Tennessee State University using g.USBamp amplifiers with
    either 16 or 32 active/passive EEG electrodes sampled at 256 Hz.

    Each study explores a different P300 speller paradigm variant
    (checkerboard, row-column, dynamic, adaptive, etc.) with either
    a 6x6 or 9x8 character grid. Studies B, F, L, and N include
    participants with ALS.

    Each EDF+ file corresponds to one spelling block and contains:

    - EEG channels (``EEG_<electrode>`` labels)
    - Stimulus marker channels: ``StimulusBegin`` (0/1 onset flag),
      ``StimulusType`` (0=NonTarget, 1=Target)
    - Additional channels: ``StimulusCode``, ``SelectedTarget``,
      ``SelectedRow``, ``SelectedColumn``, ``PhaseInSequence``,
      ``CurrentTarget``

    Events are extracted from the ``StimulusBegin`` and ``StimulusType``
    signal channels.

    Every recording is at 256 Hz, but each EDF stores the run as one data
    record whose 8-character duration field is truncated, so the rate read
    from the header is off by less than 1 ppm and differs from file to
    file (e.g. 256.00008 and 256.00009 Hz). The loader relabels such runs at
    exactly 256 Hz (no resampling), so epochs of all runs and subjects can be
    concatenated.

    The PhysioNet record names no reference or ground electrode. The study F
    paper states "The left and right mastoids were used for ground and
    reference electrodes, respectively", and the paper for studies I and J says
    the same, so those three studies record a right mastoid reference and a
    left mastoid ground; the other studies leave both unset.

    This base class is not intended to be instantiated directly.
    Use the study-specific subclasses (e.g., ``Mainsah2025_A``). Pass
    ``paradigm="cognitive"`` to the 18 copy-spelling-with-feedback studies
    (``A``–``O``, ``R``, ``S1``, ``S2``, or use :class:`Mainsah2025_C_ErrP`)
    to decode BCI Level-2 feedback error-related potentials
    (``{"error": 2, "correct": 1}``) via :class:`~moabb.paradigms.CognitiveTask`
    from ``DisplayResults``, ``CurrentTarget``, ``SelectedTarget``, and
    ``FakeFeedback``. Studies ``P`` (free spelling without ``CurrentTarget``)
    and ``Q`` (feedback not presented) are P300-only and raise ``ValueError``
    for ``paradigm="cognitive"``.

    References
    ----------
    .. [1] Mainsah BO, Fleeting CE, Balmat TJ, Sellers EW, Collins LM.
       BigP3BCI: A large P300-based brain-computer interface dataset.
       PhysioNet, 2025. DOI: https://doi.org/10.13026/0byy-ry86
    """

    # The file list comes from PhysioNet's SHA256SUMS.txt, so a deposit that
    # lacks some EDFs only means those few are still fetched from PhysioNet.
    nemar_seed_cache = True
    nemar_use_bids = True

    def __init__(self, study, subjects=None, sessions=None, *, paradigm="p300"):
        if paradigm not in ("p300", "cognitive"):
            raise ValueError(
                f"Mainsah2025 paradigm must be 'p300' or 'cognitive', got {paradigm!r}"
            )
        config = _STUDY_CONFIGS[study]
        self._study = study
        self._load_paradigm = paradigm
        self.nemar_use_bids = paradigm == "p300" or (
            study == "C" and paradigm == "cognitive"
        )
        self.nemar_bids_filters = {"task": paradigm} if self.nemar_use_bids else None

        if paradigm == "p300":
            events = dict(_P300_EVENTS)
            all_subjects = config["subjects"]
            code = f"Mainsah2025-{study}"
        else:
            if study in _COGNITIVE_UNSUPPORTED_STUDIES:
                raise ValueError(
                    f"Mainsah2025_{study} does not support paradigm='cognitive': "
                    f"{_COGNITIVE_UNSUPPORTED_STUDIES[study]}."
                )
            events = dict(_COGNITIVE_EVENTS)
            excluded = _COGNITIVE_NO_TEST_SUBJECTS.get(study, ())
            all_subjects = [s for s in config["subjects"] if s not in excluded]
            if self.__class__.__name__ == f"Mainsah2025_{study}_ErrP":
                code = f"Mainsah2025-{study}-ErrP"
            else:
                code = f"Mainsah2025-{study}-cognitive"

        super().__init__(
            subjects=all_subjects,
            sessions_per_subject=config["n_sessions"],
            events=events,
            code=code,
            interval=[0, 1.0],
            paradigm=paradigm,
            doi=_DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

        if (
            paradigm == "cognitive"
            and self.__class__.__name__ != f"Mainsah2025_{study}_ErrP"
        ):
            self.METADATA = _make_study_metadata(study, paradigm="cognitive")
            self.metadata = self.METADATA

    @property
    def _nemar_dataset_code(self):
        return f"Mainsah2025-{self._study}"

    @staticmethod
    def _manifest_from_store():
        """File list from the active store's provenance, or None.

        The deposit's ``sourcedata_provenance.json`` records every file with
        its upstream name and SHA-256 (the same hash SHA256SUMS.txt lists),
        so when the store holds the files there is no need to fetch the
        PhysioNet index. Files whose bytes do not match their provenance
        hash are left out, so they fall back to the upstream download.
        """
        store = dl.active_store()
        if store is None:
            return None
        provenance = store / "sourcedata_provenance.json"
        if not provenance.is_file():
            return None
        try:
            record = json.loads(provenance.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        result = {}
        for entry in record.get("files") or []:
            if not isinstance(entry, dict):
                continue
            # Provenance entries name the file ``file`` (relative to
            # sourcedata/, e.g. ``B_01/SE001/Test/CB/B_01_....edf``), not the
            # full upstream ``bigP3BCI-data/Study...`` path.
            raw_name = entry.get("name") or entry.get("file") or ""
            name = raw_name
            if name and not name.startswith("bigP3BCI-data/"):
                # Rebuild the upstream relative path the manifest parser keys
                # on: Study<study>/<subj>/SE<nnn>/<Test|Train>/.../<file>.edf
                parts = name.split("/")
                if len(parts) >= 4:
                    subj = parts[0]
                    study = subj.split("_")[0]
                    name = f"bigP3BCI-data/Study{study}/" + name
            if not name.endswith(".edf"):
                continue
            stored = store / raw_name
            if not stored.is_file():
                continue
            expected = entry.get("sha256")
            if expected and not record.get("privacy_correction"):
                digest = hashlib.sha256(stored.read_bytes()).hexdigest()
                if digest != expected:
                    continue
            elif stored.stat().st_size == 0:
                continue
            m = re.match(
                r"bigP3BCI-data/Study([\w-]+)/([\w-]+)/SE(\d+)/"
                r"(Test|Train)/(?:[\w-]+/)?(.+\.edf)",
                name,
            )
            if not m:
                continue
            study, subj_str, session_str = m.group(1), m.group(2), m.group(3)
            result.setdefault(study, {}).setdefault(subj_str, {}).setdefault(
                int(session_str), []
            ).append(name)
        if not result:
            return None
        for study in result.values():
            for subj in study.values():
                for sess in subj:
                    subj[sess].sort()
        return result

    @staticmethod
    def _get_manifest(study=None):
        """Parse the SHA256SUMS manifest (cached in memory).

        Taken from the active NEMAR store's provenance when it holds the
        files; only otherwise is SHA256SUMS.txt fetched from PhysioNet.
        """
        global _manifest_cache
        if _manifest_cache is None or (
            study is not None and study not in _manifest_cache
        ):
            store_manifest = Mainsah2025._manifest_from_store()
            if store_manifest is not None:
                if _manifest_cache is None:
                    _manifest_cache = store_manifest
                else:
                    for st, subjs in store_manifest.items():
                        _manifest_cache.setdefault(st, {}).update(subjs)
            if _manifest_cache is None or (
                study is not None and study not in _manifest_cache
            ):
                manifest_path = _get_manifest_path()
                dl.download_if_missing(
                    str(manifest_path), _MANIFEST_URL, warn_missing=False
                )
                parsed = _parse_manifest(manifest_path)
                if _manifest_cache is None:
                    _manifest_cache = parsed
                else:
                    for st, subjs in parsed.items():
                        _manifest_cache.setdefault(st, {}).update(subjs)
        return _manifest_cache

    def _subject_str(self, subject):
        """Convert integer subject ID to the dataset's string format."""
        return f"{self._study}_{subject:02d}"

    def _get_subject_manifest(self, subject):
        """Return ``{session_int: [rel_paths]}`` for *subject*."""
        manifest = self._get_manifest(study=self._study)
        subj_str = self._subject_str(subject)
        subj_manifest = manifest.get(self._study, {}).get(subj_str, {})
        if not subj_manifest:
            raise FileNotFoundError(
                f"No EDF files found in manifest for study={self._study}, "
                f"subject={subj_str}"
            )
        return subj_manifest

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Download and return local paths for all EDF files of a subject.

        Returns
        -------
        list of str
            Local file paths to the downloaded EDF files, sorted by
            session then filename.
        """
        if subject not in self.subject_list:
            raise ValueError(
                f"Invalid subject {subject} for study {self._study}. "
                f"Valid: {self.subject_list}"
            )

        subj_manifest = self._get_subject_manifest(subject)
        base_path = Path(dl.get_dataset_path(_SIGN, path))
        root = base_path / f"MNE-{_SIGN}-data"

        local_paths = []
        for session in sorted(subj_manifest.keys()):
            for rel_path in subj_manifest[session]:
                local_file = root / rel_path
                dl.download_if_missing(
                    str(local_file),
                    _BASE_URL + rel_path,
                    warn_missing=False,
                    force_update=force_update,
                )
                local_paths.append(str(local_file))

        return local_paths

    def _get_single_subject_data(self, subject):
        """Load all EDF files for one subject and return session/run dict.

        Returns
        -------
        dict
            ``{session_str: {run_str: mne.io.Raw}}``
        """
        # Ensure all files are downloaded first
        self.data_path(subject)

        subj_manifest = self._get_subject_manifest(subject)
        base_path = Path(dl.get_dataset_path(_SIGN, None))
        root = base_path / f"MNE-{_SIGN}-data"

        # Map actual session numbers to 0-indexed MOABB sessions
        all_sessions = sorted(subj_manifest.keys())

        sessions = {}
        for sess_idx, sess_num in enumerate(all_sessions):
            sess_key = str(sess_idx)
            run_idx = 0
            for rel_path in subj_manifest[sess_num]:
                local_file = root / rel_path
                try:
                    raw = self._load_edf(str(local_file), paradigm=self._load_paradigm)
                except Exception:
                    log.warning("Failed to load %s, skipping.", local_file)
                    continue
                if raw is None:
                    continue

                sessions.setdefault(sess_key, {})
                sessions[sess_key][str(run_idx)] = raw
                run_idx += 1

        return sessions

    @staticmethod
    def _extract_stim_channel(raw, edf_path, paradigm="p300"):
        """Extract the synthetic stimulus channel for ``p300`` or ``cognitive`` ErrP."""
        stim_data = np.zeros(raw.n_times)
        if paradigm == "p300":
            required = {"StimulusBegin", "StimulusType"}
            if not required.issubset(raw.ch_names):
                raise ValueError(f"Missing StimulusBegin/StimulusType in {edf_path}")
            stim_begin, stim_type = raw.get_data(picks=["StimulusBegin", "StimulusType"])
            onsets = np.where(np.diff(stim_begin) > 0.5)[0] + 1
            valid = onsets[onsets < len(stim_type)]
            stim_data[valid] = np.where(
                stim_type[valid] > 0.5, _P300_EVENTS["Target"], _P300_EVENTS["NonTarget"]
            )
            return stim_data

        if paradigm != "cognitive":
            raise ValueError(f"Unsupported paradigm {paradigm!r}")

        disp_ch = (
            "DisplayResults"
            if "DisplayResults" in raw.ch_names
            else ("DisplayResult" if "DisplayResult" in raw.ch_names else None)
        )
        required = {"PhaseInSequence", "CurrentTarget", "SelectedTarget"}
        if disp_ch is None or not required.issubset(raw.ch_names):
            return None

        disp = raw.get_data(picks=[disp_ch])[0]
        disp_active = disp > 0.5
        if not np.any(disp_active):
            return None
        padded = np.r_[False, disp_active, False]
        edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)

        phase, cur_target, sel_target = raw.get_data(
            picks=["PhaseInSequence", "CurrentTarget", "SelectedTarget"]
        )
        fake_fb = (
            raw.get_data(picks=["FakeFeedback"])[0]
            if "FakeFeedback" in raw.ch_names
            else None
        )

        # At DisplayResults onset, PhaseInSequence transitions from 2 ("During trial")
        # to 3 ("Post-trial"). CurrentTarget is held during Phase 2, whereas
        # SelectedTarget often rises ~687.5 ms (176 samples) inside DisplayResults.
        prev_disp_end = 0
        for disp_start, disp_end in edges:
            seg_phase = np.rint(phase[prev_disp_end : disp_start + 1])
            p2_rel = np.flatnonzero(seg_phase == 2)
            win_start = (
                prev_disp_end + int(p2_rel[0]) if p2_rel.size > 0 else prev_disp_end
            )
            prev_disp_end = int(disp_end)

            cur_vals = cur_target[win_start : disp_start + 1]
            cur_pos = cur_vals[cur_vals > 0.5]
            if cur_pos.size == 0:
                cur_disp = cur_target[disp_start:disp_end]
                cur_pos = cur_disp[cur_disp > 0.5]
            if cur_pos.size == 0:
                continue
            cur = int(round(float(cur_pos[-1])))

            presented = None
            event_idx = int(disp_start)
            if fake_fb is not None:
                fb_in_disp = np.flatnonzero(fake_fb[disp_start:disp_end] > 0.5)
                if fb_in_disp.size > 0:
                    event_idx = int(disp_start) + int(fb_in_disp[0])
                    presented = int(round(float(fake_fb[event_idx])))
                else:
                    fb_pre = fake_fb[win_start : disp_start + 1]
                    fb_pre_pos = fb_pre[fb_pre > 0.5]
                    if fb_pre_pos.size > 0:
                        presented = int(round(float(fb_pre_pos[-1])))

            if presented is None:
                sel_in_disp = np.flatnonzero(sel_target[disp_start:disp_end] > 0.5)
                if sel_in_disp.size > 0:
                    event_idx = int(disp_start) + int(sel_in_disp[0])
                    presented = int(round(float(sel_target[event_idx])))
                else:
                    sel_pre = sel_target[win_start : disp_start + 1]
                    sel_pre_pos = sel_pre[sel_pre > 0.5]
                    if sel_pre_pos.size > 0:
                        presented = int(round(float(sel_pre_pos[-1])))

            if presented is None:
                continue

            stim_data[event_idx] = (
                _COGNITIVE_EVENTS["error"]
                if presented != cur
                else _COGNITIVE_EVENTS["correct"]
            )

        if not np.any(stim_data > 0):
            return None
        return stim_data

    @staticmethod
    def _load_edf(edf_path, paradigm="p300"):
        """Load a single EDF file, extract P300 or ErrP events, return Raw.

        Reads the EDF, extracts Target/NonTarget events (Level 1 P300) or
        error/correct feedback events (Level 2 cognitive ErrP), builds a
        synthetic stim channel, strips the ``EEG_`` prefix from
        channel names, and sets a standard 10-20 montage. Returns ``None``
        for calibration runs that contain no Level-2 feedback events when
        ``paradigm="cognitive"``.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        raw = _restore_nominal_rate(raw, edf_path)

        stim_data = Mainsah2025._extract_stim_channel(raw, edf_path, paradigm=paradigm)
        if stim_data is None:
            return None

        # Keep only EEG channels
        eeg_picks = [ch for ch in raw.ch_names if ch.startswith("EEG_")]
        if not eeg_picks:
            raise ValueError(f"No EEG channels found in {edf_path}")
        raw.pick(eeg_picks)

        # Strip EEG_ prefix and fix non-standard names in a single pass
        _ch_fixes = {"EEG_FP1": "Fp1", "EEG_FP2": "Fp2"}
        rename = {ch: _ch_fixes.get(ch, ch.replace("EEG_", "")) for ch in raw.ch_names}
        raw.rename_channels(rename)

        # Set montage (warn on missing channels rather than error)
        raw.set_montage("colin27_1020", on_missing="warn")

        # Add synthetic stim channel
        stim_info = mne.create_info(["STI"], raw.info["sfreq"], ["stim"])
        stim_raw = mne.io.RawArray(stim_data[np.newaxis], stim_info, verbose=False)
        raw.add_channels([stim_raw], force_update_info=True)

        return raw


def _make_study_metadata(study, paradigm="p300"):
    """Build DatasetMetadata for a given study and task paradigm."""
    config = _STUDY_CONFIGS[study]
    if paradigm == "cognitive":
        subjects = [
            s
            for s in config["subjects"]
            if s not in _COGNITIVE_NO_TEST_SUBJECTS.get(study, ())
        ]
        experiment = ExperimentMetadata(
            paradigm="cognitive",
            events=dict(_COGNITIVE_EVENTS),
            n_classes=2,
            class_labels=list(_COGNITIVE_EVENTS),
            trial_duration=1.0,
            task_type="errp_speller_feedback",
            stimulus_type="speller character feedback",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="online",
            has_training_test_split=True,
        )
        paradigm_specific = ParadigmSpecificMetadata(
            detected_paradigm="cognitive", n_targets=36 if config["grid"] == "6x6" else 72
        )
        signal_processing = SignalProcessingMetadata(
            classifiers=None,
            feature_extraction=["ErrP_detection"],
            frequency_bands=None,
            spatial_filters=None,
        )
        bci_application = BCIApplicationMetadata(
            applications=["speller", "error_detection"],
            environment="laboratory",
            online_feedback=True,
        )
        tags = Tags(
            pathology=["ALS"] if config["has_als"] else ["Healthy"],
            modality=["Cognitive"],
            type=["ErrP"],
        )
    else:
        subjects = config["subjects"]
        experiment = ExperimentMetadata(
            paradigm="p300",
            events=dict(_P300_EVENTS),
            n_classes=2,
            class_labels=list(_P300_EVENTS),
            trial_duration=1.0,
            task_type="p300_speller",
            stimulus_type="character matrix flash",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="both",
            has_training_test_split=True,
        )
        paradigm_specific = ParadigmSpecificMetadata(
            detected_paradigm="p300", n_targets=36 if config["grid"] == "6x6" else 72
        )
        signal_processing = SignalProcessingMetadata(
            classifiers=None,
            feature_extraction=["P300_ERP_detection"],
            frequency_bands=None,
            spatial_filters=None,
        )
        bci_application = BCIApplicationMetadata(
            applications=["speller"], environment="laboratory", online_feedback=True
        )
        tags = Tags(
            pathology=["ALS"] if config["has_als"] else ["Healthy"],
            modality=["visual"],
            type=["perception"],
        )

    return DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=_SFREQ,
            channel_types={"eeg": config["n_eeg"]},
            hardware="g.USBamp (g.tec)",
            reference=config.get("reference"),
            ground=config.get("ground"),
            software="BCI2000",
            sensor_type="passive gel-based or active dry",
            montage="standard_1020",
            line_freq=60.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=len(subjects),
            health_status="patients" if config["has_als"] else "healthy",
            clinical_population="ALS" if config["has_als"] else None,
            age_min=18.0,
            species="homo sapiens",
        ),
        experiment=experiment,
        documentation=replace(
            _DOCUMENTATION,
            related_paper_dois=(
                [config["associated_paper_doi"]]
                if config.get("associated_paper_doi")
                else None
            ),
        ),
        sessions_per_subject=config["n_sessions"],
        paradigm_specific=paradigm_specific,
        signal_processing=signal_processing,
        cross_validation=CrossValidationMetadata(
            cv_method="calibration-then-test", evaluation_type=["within_subject"]
        ),
        bci_application=bci_application,
        tags=tags,
        file_format="EDF+",
        data_processed=False,
    )


# ---------------------------------------------------------------------------
# Study-specific subclasses (one per study, 20 total)
# ---------------------------------------------------------------------------


class Mainsah2025_A(Mainsah2025):
    """BigP3BCI Study A — 9x8 grid, row-column/checkerboard/random paradigms, 1 session.

    PhysioNet Table 1: 13 participants, no target end users; related
    publication: Throckmorton et al., 4th International BCI Meeting, 2010.
    """

    nemar_id = "nm000269"
    __init__ = partialmethod(Mainsah2025.__init__, "A")
    METADATA = _make_study_metadata("A")


class Mainsah2025_B(Mainsah2025):
    """BigP3BCI Study B — 6x6 checkerboard, multi-session, ALS end users.

    PhysioNet Table 1: 18 participants, "Has Target End User? Yes", number of
    sessions "Var" (variable); the loader exposes 19 subject IDs and declares 8
    sessions per subject (maximum, not verified against the release). Related
    publication: Gates, Hauser & Sellers, "A longitudinal study of P300
    brain-computer interface and progression of amyotrophic lateral
    sclerosis", 2011.
    """

    nemar_id = "nm000157"
    __init__ = partialmethod(Mainsah2025.__init__, "B")
    METADATA = _make_study_metadata("B")


class Mainsah2025_C(Mainsah2025):
    """BigP3BCI Study C — 9x8 checkerboard with error-related potentials, 1 session.

    PhysioNet Table 1: 19 participants; related publication: Mainsah et al.,
    IEEE TNSRE 23(5), 2015 ("Moving away from error-related potentials...").
    """

    nemar_id = "nm000326"
    __init__ = partialmethod(Mainsah2025.__init__, "C")
    METADATA = _make_study_metadata("C")


class Mainsah2025_C_ErrP(Mainsah2025):
    """BigP3BCI Study C cognitive ErrP task — Level-2 feedback error monitoring.

    Exposes the Level-2 BCI feedback task from Study C (19 participants,
    ``events={"error": 2, "correct": 1}``) for
    :class:`~moabb.paradigms.CognitiveTask`, matching presented feedback
    (``FakeFeedback`` / ``SelectedTarget`` at ``DisplayResults`` onset) against
    the trial's ``CurrentTarget``. Any other study subclass also supports this
    task via ``Mainsah2025_<Study>(paradigm="cognitive")``.
    """

    nemar_id = "nm000326"
    __init__ = partialmethod(Mainsah2025.__init__, "C", paradigm="cognitive")
    METADATA = _make_study_metadata("C", paradigm="cognitive")


class Mainsah2025_D(Mainsah2025):
    """BigP3BCI Study D — 9x8 row-column paradigm, 1 session.

    PhysioNet Table 1: 17 participants; related publication: Mainsah et al.,
    IEEE TNSRE 22(4), 2014 (language-model dynamic data collection).
    """

    nemar_id = "nm000301"
    __init__ = partialmethod(Mainsah2025.__init__, "D")
    METADATA = _make_study_metadata("D")


class Mainsah2025_E(Mainsah2025):
    """BigP3BCI Study E — 9x8 checkerboard, 1 session.

    PhysioNet Table 1: 8 participants; "The experiment protocol of study E is
    similar to that of study D" (no dedicated publication).
    """

    nemar_id = "nm000186"
    __init__ = partialmethod(Mainsah2025.__init__, "E")
    METADATA = _make_study_metadata("E")


class Mainsah2025_F(Mainsah2025):
    """BigP3BCI Study F — 9x8 checkerboard, 3 sessions, ALS end users.

    PhysioNet Table 1: 10 participants, "Has Target End User? Yes"; related
    publication: Mainsah et al., J. Neural Eng. 12(1), 2015 ("Increasing BCI
    communication rates with dynamic stopping ... An ALS study").
    """

    nemar_id = "nm000191"
    __init__ = partialmethod(Mainsah2025.__init__, "F")
    METADATA = _make_study_metadata("F")


class Mainsah2025_G(Mainsah2025):
    """BigP3BCI Study G — 9x8 checkerboard, 1 session.

    PhysioNet Table 1: 20 participants; related publication: Mainsah et al.,
    6th International BCI Conference, Graz, 2014.
    """

    nemar_id = "nm000277"
    __init__ = partialmethod(Mainsah2025.__init__, "G")
    METADATA = _make_study_metadata("G")


class Mainsah2025_H(Mainsah2025):
    """BigP3BCI Study H — 9x8 checkerboard with eye-tracker data, 1 session.

    PhysioNet Table 1: 16 participants; related publication: Kalika et al.,
    J. Neural Eng. 14(5), 2017 (fusion of P300 and eye-tracker data).
    """

    nemar_id = "nm000218"
    __init__ = partialmethod(Mainsah2025.__init__, "H")
    METADATA = _make_study_metadata("H")


class Mainsah2025_I(Mainsah2025):
    """BigP3BCI Study I — 9x8 checkerboard/performance-based paradigms, 1 session.

    PhysioNet Table 1: 13 participants; "The experiment protocol of study I is
    similar to that of study J".
    """

    nemar_id = "nm000200"
    __init__ = partialmethod(Mainsah2025.__init__, "I")
    METADATA = _make_study_metadata("I")


class Mainsah2025_J(Mainsah2025):
    """BigP3BCI Study J — 6x6 row-column/performance-based paradigms, 1 session.

    PhysioNet Table 1: 20 participants; related publication: Mainsah et al.,
    J. Neural Eng. 14(4), 2017 (performance-prediction paradigm design).
    """

    nemar_id = "nm000340"
    __init__ = partialmethod(Mainsah2025.__init__, "J")
    METADATA = _make_study_metadata("J")


class Mainsah2025_K(Mainsah2025):
    """BigP3BCI Study K — 9x8 checkerboard/adaptive paradigms, 1 or 2 sessions.

    PhysioNet Table 1: 5 participants, "1 or 2" sessions (the loader declares
    2); related publication: Mainsah et al., NeurIPS 31, 2018
    (information-based adaptive stimulus selection).
    """

    nemar_id = "nm000176"
    __init__ = partialmethod(Mainsah2025.__init__, "K")
    METADATA = _make_study_metadata("K")


class Mainsah2025_L(Mainsah2025):
    """BigP3BCI Study L — 6x6 multi-paradigm (11 ALS subjects)."""

    nemar_id = "nm000248"
    __init__ = partialmethod(Mainsah2025.__init__, "L")
    METADATA = _make_study_metadata("L")


class Mainsah2025_M(Mainsah2025):
    """BigP3BCI Study M — 9x8 checkerboard/adaptive-diffuse (21 healthy subjects)."""

    nemar_id = "nm000197"
    __init__ = partialmethod(Mainsah2025.__init__, "M")
    METADATA = _make_study_metadata("M")


class Mainsah2025_N(Mainsah2025):
    """BigP3BCI Study N — 6x6 dry/wet electrode comparison (8 ALS subjects)."""

    nemar_id = "nm000187"
    __init__ = partialmethod(Mainsah2025.__init__, "N")
    METADATA = _make_study_metadata("N")


class Mainsah2025_O(Mainsah2025):
    """BigP3BCI Study O — 9x8 checkerboard with/without suppressed characters (18 healthy subjects)."""

    nemar_id = "nm000303"
    __init__ = partialmethod(Mainsah2025.__init__, "O")
    METADATA = _make_study_metadata("O")


class Mainsah2025_P(Mainsah2025):
    """BigP3BCI Study P — 9x8 predictive/non-predictive spelling (19 healthy subjects).

    P300-only: Test runs perform free spelling without ``CurrentTarget`` ground
    truth, so ``paradigm="cognitive"`` raises ``ValueError``.
    """

    nemar_id = "nm000351"
    __init__ = partialmethod(Mainsah2025.__init__, "P")
    METADATA = _make_study_metadata("P")


class Mainsah2025_Q(Mainsah2025):
    """BigP3BCI Study Q — 9x8 checkerboard/checkerboard-colour (36 healthy subjects).

    P300-only: ``DisplayResults`` is 0 (no feedback presented) across recordings,
    so ``paradigm="cognitive"`` raises ``ValueError``.
    """

    nemar_id = "nm000321"
    __init__ = partialmethod(Mainsah2025.__init__, "Q")
    METADATA = _make_study_metadata("Q")


class Mainsah2025_R(Mainsah2025):
    """BigP3BCI Study R — 9x8 multi-face paradigms (20 healthy subjects)."""

    nemar_id = "nm000336"
    __init__ = partialmethod(Mainsah2025.__init__, "R")
    METADATA = _make_study_metadata("R")


class Mainsah2025_S1(Mainsah2025):
    """BigP3BCI Study S1 — 9x8 face/house paradigm (10 healthy subjects)."""

    nemar_id = "nm000247"
    __init__ = partialmethod(Mainsah2025.__init__, "S1")
    METADATA = _make_study_metadata("S1")


class Mainsah2025_S2(Mainsah2025):
    """BigP3BCI Study S2 — 9x8 house/tool paradigm (24 healthy subjects)."""

    nemar_id = "nm000313"
    __init__ = partialmethod(Mainsah2025.__init__, "S2")
    METADATA = _make_study_metadata("S2")
