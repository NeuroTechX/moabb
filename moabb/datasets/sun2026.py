"""Cross-environment motor imagery EEG dataset (OpenNeuro ds007221), Graz task.

Sun et al. (2026), OpenNeuro ds007221 (CC0).
Data DOI: 10.18112/openneuro.ds007221.v1.0.3
"""

import warnings
from pathlib import Path

import numpy as np

from ._openneuro_mirror import OpenNeuroMirrorMixin
from .base import BaseBIDSDataset
from .download import data_dl, get_dataset_path
from .metadata.schema import (
    AcquisitionMetadata,
    AuxiliaryChannelsMetadata,
    BCIApplicationMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    PreprocessingMetadata,
    Tags,
)
from .utils import set_neuroscan_montage


_S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds007221"

_EVENTS = {"left_hand": 1, "right_hand": 2, "feet": 3, "rest": 4}

# Runs per (subject, BIDS session): six, except for two sessions with seven.
_N_RUNS = {(4, 2): 7, (13, 1): 7}
_ROOT_FILES = ("dataset_description.json", "participants.tsv", "participants.json")
_RUN_SUFFIXES = (
    "eeg.vhdr",
    "eeg.vmrk",
    "eeg.eeg",
    "eeg.json",
    "channels.tsv",
    "events.tsv",
    "events.json",
)

# The files type all 69 channels as EEG. The 60 scalp channels are the ones the
# authors analyse; the cerebellar CB1/CB2 have no position in MNE's montages.
_CHANNEL_TYPES = {
    "M1": "misc",
    "M2": "misc",
    "CB1": "misc",
    "CB2": "misc",
    "HEO": "eog",
    "VEO": "eog",
    "EKG": "ecg",
    "EMG": "emg",
}
# fmt: off
_EEG_CHANNELS = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4",
    "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3",
    "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2",
    "P4", "P6", "P8", "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz",
    "O2",
]
# fmt: on

# Median channel SD in volts above which a run is stored 1e6 times too large. In
# release 1.0.3 it is hundreds of volts, after the correction below 1 mV.
_MAX_EEG_SD = 1e-2


class Sun2026(OpenNeuroMirrorMixin, BaseBIDSDataset):
    """Four-class motor imagery in a simulated hospital ward and a laboratory.

    Graz task of the *Cross-Environment Multi-Paradigm Motor Imagery EEG
    Dataset* [1]_: 14 healthy participants imagined movements of the left hand,
    the right hand or the feet, or rested, in two environments:

    - session ``"0ward"``: a simulated hospital ward (BIDS ``ses-01``);
    - session ``"1lab"``: an electromagnetically shielded laboratory
      (``ses-02``).

    The order of the environments was counterbalanced across participants and is
    not part of the release. A session has six runs (seven for subject 4 in the
    laboratory and subject 13 in the ward) of 40 trials, ten per class. The
    events mark the start of the task period of 4 s, which follows a cue of 2 s.

    .. note::

       The recordings of release 1.0.3 are stored 1e6 times too large. The
       loader corrects this and leaves a run with a plausible amplitude as it is.
       Labels come from ``events.tsv``. The epochs in ``derivatives/Graz`` have
       feet and rest the other way round in the ward sessions.

    The 60 scalp channels that the authors analyse are returned as EEG. The
    other three parts of the release (subjects 15 to 84) use flicker, videos or
    online feedback and are not loaded.

    References
    ----------
    .. [1] Sun, X., Wang, K., Pan, L., Cao, Y., Zhang, J., Xu, M., & Ming, D.
           (2026). Cross-Environment Multi-Paradigm Motor Imagery EEG Dataset
           (version 1.0.3) [Data set]. OpenNeuro.
           https://doi.org/10.18112/openneuro.ds007221.v1.0.3

    Notes
    -----
    .. versionadded:: 1.9.0
    """

    nemar_id = "on007221"
    nemar_subject_template = "{subject:02d}"
    nemar_bids_filters = {"scope": "raw", "datatype": "eeg", "task": "graz"}

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=1000.0,
            channel_types={"eeg": 60, "eog": 2, "ecg": 1, "emg": 1, "misc": 4},
            montage="standard_1005",
            hardware="Neuroscan SynAmps2",
            cap_manufacturer="Compumedics Neuroscan",
            cap_model="64-channel Quick-Cap",
            reference="tip of the nose",
            ground="forehead",
            sensors=list(_EEG_CHANNELS),
            filters={"notch_hz": 50},
            line_freq=50.0,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True,
                eog_channels=2,
                eog_type=["horizontal", "vertical"],
                has_emg=True,
                emg_channels=1,
                other_physiological=["ECG"],
            ),
        ),
        participants=ParticipantMetadata(
            n_subjects=14,
            health_status="healthy",
            gender={"female": 9, "male": 5},
            age_mean=23.57,
            age_min=21.0,
            age_max=32.0,
            ages=[23, 21, 23, 32, 22, 22, 24, 23, 23, 24, 24, 23, 23, 23],
            sexes=[
                "male",
                "female",
                "female",
                "female",
                "male",
                "male",
                "female",
                "male",
                "male",
                "female",
                "female",
                "female",
                "female",
                "female",
            ],
            handedness={"right": 14},
            handedness_list=["right"] * 14,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="imagery",
            events=dict(_EVENTS),
            n_classes=4,
            class_labels=list(_EVENTS),
            trial_duration=8.0,
            study_design=(
                "Cued imagery of the left hand, the right hand or both feet, or "
                "rest, recorded in a simulated hospital ward and in a laboratory"
            ),
            feedback_type="none",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi="10.18112/openneuro.ds007221.v1.0.3",
            description=(
                "Graz part of a motor imagery dataset recorded in two "
                "environments, a simulated hospital ward and a laboratory."
            ),
            investigators=[
                "Xinwei Sun",
                "Kun Wang",
                "Lincong Pan",
                "Yupei Cao",
                "Jiayang Zhang",
                "Minpeng Xu",
                "Dong Ming",
            ],
            senior_author="Dong Ming",
            institution="Tianjin University",
            country="CN",
            repository="OpenNeuro",
            data_url="https://openneuro.org/datasets/ds007221",
            license="CC0",
            publication_year=2026,
            funding=[
                "Space Medical Experiment Project of CMSP (HYZHXMR01008)",
                "National Natural Science Foundation of China (32571598, "
                "82330064, W2511072)",
            ],
            ethics_approval=["Ethics committee of Tianjin University"],
        ),
        sessions_per_subject=2,
        runs_per_session=6,
        data_processed=False,
        file_format="BrainVision (BIDS)",
        external_links={
            "nemar": "https://nemar.org/dataexplorer/detail?dataset_id=on007221",
            "code": (
                "https://github.com/boom-sun/"
                "Cross-Environment-Multi-Paradigm-Motor-Imagery-EEG-Dataset"
            ),
        },
        preprocessing=PreprocessingMetadata(
            data_state="raw",
            preprocessing_applied=False,
            notes=(
                "Raw recordings with the 50 Hz notch filter of the amplifier. The "
                "loader divides runs stored 1e6 times too large by 1e6."
            ),
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=["left_hand", "right_hand", "feet"],
            cue_duration_s=2.0,
            imagery_duration_s=4.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials="480 per subject, 520 for subjects 4 and 13",
            trials_context=(
                "all subjects: 170 runs of 40 trials, ten per class. 120 trials "
                "per class and subject, 130 for subjects 4 and 13, which have one "
                "session with seven runs; the summary table reports the mean"
            ),
        ),
        bci_application=BCIApplicationMetadata(
            environment="simulated hospital ward and laboratory", online_feedback=False
        ),
        tags=Tags(pathology=["healthy"], modality=["motor"], type=["imagery"]),
    )

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            subjects=list(range(1, 15)),
            sessions_per_subject=2,
            events=dict(_EVENTS),
            code="Sun2026",
            interval=[0, 4],
            paradigm="imagery",
            doi="10.18112/openneuro.ds007221.v1.0.3",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )

    @staticmethod
    def _run_stems(subject):
        """BIDS paths of the subject's runs, without the suffix."""
        sub = f"sub-{subject:02d}"
        return [
            f"{sub}/ses-{ses:02d}/eeg/{sub}_ses-{ses:02d}_task-graz_run-{run:02d}"
            for ses in (1, 2)
            for run in range(1, _N_RUNS.get((subject, ses), 6) + 1)
        ]

    def _download_subject(self, subject, path, force_update, update_path, verbose):
        """Fetch the subject's Graz runs and return the BIDS root."""
        mirror_root = self._mirror_root(subject, path, force_update, update_path, verbose)
        if mirror_root is not None:
            return mirror_root

        rel_paths = list(_ROOT_FILES)
        for stem in self._run_stems(subject):
            rel_paths += [f"{stem}_{suffix}" for suffix in _RUN_SUFFIXES]
        for rel_path in rel_paths:
            data_dl(
                f"{_S3_BASE}/{rel_path}",
                self.code,
                path=path,
                force_update=force_update,
                verbose=verbose,
                fname=rel_path,
            )
        return str(
            Path(get_dataset_path(self.code, path)) / f"MNE-{self.code.lower()}-data"
        )

    def _get_path_search_params(self, subject):
        return {
            **super()._get_path_search_params(subject),
            "suffixes": "eeg",
            "extensions": ".vhdr",
        }

    def bids_paths(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Paths of the subject's runs, in session and run order."""
        paths = super().bids_paths(subject, path, force_update, update_path, verbose)
        found = {p.basename.removesuffix("_eeg.vhdr") for p in paths}
        expected = {stem.rsplit("/", 1)[1] for stem in self._run_stems(subject)}
        if found != expected:
            raise FileNotFoundError(
                f"Sun2026 subject {subject}: missing runs {sorted(expected - found)}, "
                f"unexpected runs {sorted(found - expected)}"
            )
        return paths

    @staticmethod
    def _keys(bids_path):
        """MOABB session and run names of a BIDS path."""
        session = {"01": "0ward", "02": "1lab"}[bids_path.session]
        return session, str(int(bids_path.run) - 1)

    def _get_single_subject_data(self, subject):
        import mne_bids

        data = {}
        for bids_path in self.bids_paths(subject):
            with warnings.catch_warnings():
                # participants.tsv has columns that MNE does not know, and the EOG,
                # ECG, EMG and Trigger channels have no position.
                warnings.filterwarnings("ignore", "Unable to map the following column")
                warnings.filterwarnings("ignore", "There are channels without locations")
                raw = mne_bids.read_raw_bids(bids_path, verbose=False)
            raw.load_data(verbose=False).drop_channels("Trigger")
            # Replaces the positions of electrodes.tsv, which are in millimetres
            # although the sidecar declares metres.
            set_neuroscan_montage(raw)
            raw.set_channel_types(_CHANNEL_TYPES, on_unit_change="ignore", verbose=False)
            if np.median(raw.get_data(picks="eeg").std(axis=1)) > _MAX_EEG_SD:
                raw.apply_function(lambda x: x * 1e-6, picks="all", channel_wise=False)
            session, run = self._keys(bids_path)
            data.setdefault(session, {})[run] = raw
        return data

    def get_additional_metadata(self, subject, session, run):
        """Rows of the run's ``events.tsv``."""
        path = next(
            p for p in self.bids_paths(subject) if self._keys(p) == (session, run)
        )
        table = super().get_additional_metadata(subject, path.session, path.run)
        return table.assign(session=session, run=run)
