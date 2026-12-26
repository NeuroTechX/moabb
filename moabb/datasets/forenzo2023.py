"""Motor imagery and overt spatial attention EEG-BCI dataset.

Forenzo and He (2023), IEEE Trans. Biomed. Eng.
DOI: 10.1109/TBME.2023.3298957
Data DOI: 10.1184/R1/23677098
"""

import logging
import re
from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
from pymatreader import read_mat

from . import download as dl
from .base import BaseDataset
from .metadata.schema import (
    AcquisitionMetadata,
    BCIApplicationMetadata,
    CrossValidationMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    SignalProcessingMetadata,
    Tags,
)
from .utils import download_and_extract_subject_zip, set_neuroscan_montage


log = logging.getLogger(__name__)

# KiltHub (CMU Figshare) download URLs per subject.
_FIGSHARE_BASE = "https://ndownloader.figshare.com/files/"
_FILE_IDS = {
    1: 41612202,
    2: 41612205,
    3: 41612334,
    4: 41612337,
    5: 41612352,
    6: 41612376,
    7: 41612382,
    8: 41612409,
    9: 41612421,
    10: 41612460,
    11: 41612535,
    12: 41612562,
    13: 41612574,
    14: 41612586,
    15: 41612721,
    16: 41612736,
    17: 41612748,
    18: 41612757,
    19: 41612760,
    20: 41612907,
    21: 41612913,
    22: 41612949,
    23: 41613000,
    24: 41613033,
    25: 41613144,
}

# Target codes from the dataset description (KiltHub, 10.1184/R1/23677098.v1).
# LR: 1=right, 2=left; UD: 1=up, 2=down; 2D: 1=right, 2=left, 3=up, 4=down
_MI_EVENTS = {"left_hand": 2, "right_hand": 1}
# Imagery of both hands moves the cursor up, rest moves it down.
_EVENTS = {
    "LR": _MI_EVENTS,
    "UD": {"both_hand": 1, "rest": 2},
    "2D": {**_MI_EVENTS, "both_hand": 3, "rest": 4},
}

_SFREQ = 1000.0


class Forenzo2023(BaseDataset):
    """Motor imagery + spatial attention dataset from Forenzo & He 2023.

    Dataset from the article *Integrating simultaneous motor imagery and
    spatial attention for EEG-BCI control* [1]_.

    It contains EEG data from 25 subjects recorded with a 64-channel
    Neuroscan system across 5 sessions on different days. Multiple task
    conditions were tested:

    - **MI**: Motor imagery only (left/right hand, 1D)
    - **OSA**: Overt spatial attention only
    - **MIOSA**: Combined MI + spatial attention

    By default, only the **MI** task (left-right axis) runs are loaded,
    yielding a standard 2-class left/right hand motor imagery dataset.

    Each run contains 25 discrete target-hit cursor control trials (up to
    6 seconds of cursor feedback per trial). 1D (``LR`` and ``UD``) runs
    were recorded in Sessions 1-2 (3 runs per session) and 2D runs in
    Sessions 3-5 (6 runs per session).

    Parameters
    ----------
    task : str
        Which task to load: ``"MI"`` (default), ``"OSA"``, ``"MIOSA"``,
        ``"MIOSA1"``, or ``"MIOSA2"``. OSA runs contain no imagery: there the
        class names only stand for the direction of the target. This also
        applies to the attention axis of mixed tasks (vertical for MIOSA1,
        horizontal for MIOSA2).
    axis : str
        Which control axis: ``"LR"`` (default), ``"UD"``, or ``"2D"``. Vertical
        targets use ``both_hand`` (up) and ``rest`` (down), following the
        vertical classifier in Table I of [1]_. The 2D runs use all four targets.

    Notes
    -----
    .. versionchanged:: 1.9.0
       ``left_hand`` and ``right_hand`` were swapped: the files code a target
       on the right as 1 and a target on the left as 2 (:gh:`1475`).

    References
    ----------
    .. [1] Forenzo, D., Liu, Y., Kim, J., Ding, Y., Yoon, T., & He, B.
           (2024). Integrating simultaneous motor imagery and spatial
           attention for EEG-BCI control. IEEE Trans. Biomed. Eng.,
           71(1), 282-294. https://doi.org/10.1109/TBME.2023.3298957
    """

    nemar_id = "nm000209"
    _nemar_dataset_code = "Forenzo2023"
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=1000.0,
            channel_types={"eeg": 64},
            montage="standard_1005",
            hardware="Neuroscan Quik-Cap 64-ch, SynAmps 2/RT",
            sensor_type="Ag/AgCl",
            reference="between Cz and CPz",
            software="BCI2000",
            impedance_threshold_kohm=5.0,
            filters={"lowpass": 200, "notch_hz": 60},
            line_freq=60.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=25,
            health_status="healthy",
            gender={"female": 10, "male": 15},
            age_mean=25.5,
            handedness="right-handed (24 of 25)",
            bci_experience="mixed (19 naive, 6 experienced)",
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events=dict(_MI_EVENTS),
            paradigm="imagery",
            n_classes=2,
            class_labels=["left_hand", "right_hand"],
            trial_duration=6.0,
            study_design=(
                "5-session BCI study with motor imagery (MI), "
                "overt spatial attention (OSA), and combined (MIOSA) tasks"
            ),
            feedback_type="cursor",
            stimulus_type="discrete target-hit cursor control",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="online",
        ),
        documentation=DocumentationMetadata(
            senior_author="Bin He",
            contact_info=["bhe1@andrew.cmu.edu"],
            ethics_approval=["Institutional Review Board of Carnegie Mellon University"],
            funding=[
                "NIH AT009263",
                "NIH MH114233",
                "NIH EB029354",
                "NIH NS124564",
                "NIH NS131069",
            ],
            repository="KiltHub (Figshare)",
            doi="10.1109/TBME.2023.3298957",
            associated_paper_doi="10.1109/TBME.2023.3298957",
            investigators=[
                "Dylan Forenzo",
                "Yixuan Liu",
                "Jeehyun Kim",
                "Yidan Ding",
                "Taehyung Yoon",
                "Bin He",
            ],
            institution_department="Department of Biomedical Engineering",
            institution="Carnegie Mellon University",
            country="US",
            data_url="https://kilthub.cmu.edu/articles/dataset/23677098",
            publication_year=2023,
            keywords=[
                "Brain-computer interface",
                "EEG",
                "Motor imagery",
                "Overt spatial attention",
                "Cursor control",
            ],
            license="CC-BY-4.0",
        ),
        sessions_per_subject=5,
        runs_per_session=3,
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Research"]),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=["left_hand", "right_hand"],
            imagery_duration_s=6.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials=75,
            trials_context="per_subject for 1D LR MI (2 sessions x 3 runs x 25 trials = 150 trials across both classes, 75 per class; 450 trials per subject across all 5 sessions including 2D runs)",
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["linear_classifier"],
            feature_extraction=["AR_spectral_estimation", "alpha_bandpower"],
            frequency_bands={"alpha": [8.0, 13.0]},
            spatial_filters=["Laplacian"],
        ),
        cross_validation=CrossValidationMetadata(evaluation_type=["within_subject"]),
        bci_application=BCIApplicationMetadata(
            applications=["cursor_control"],
            environment="laboratory",
            online_feedback=True,
        ),
        data_processed=False,
        file_format="MAT",
    )

    def __init__(
        self,
        task="MI",
        axis="LR",
        subjects=None,
        sessions=None,
        *,
        return_all_modalities=False,
    ):
        if task not in ("MI", "OSA", "MIOSA", "MIOSA1", "MIOSA2"):
            raise ValueError(f"Unknown Forenzo2023 task: {task!r}")
        if axis not in _EVENTS:
            raise ValueError(f"Unknown Forenzo2023 axis: {axis!r}")
        self.task = task
        self.axis = axis
        super().__init__(
            subjects=list(range(1, 26)),
            sessions_per_subject=5,
            events=dict(_EVENTS[axis]),
            code="Forenzo2023"
            if (task, axis) == ("MI", "LR")
            else f"Forenzo2023-{task.lower()}-{axis.lower()}",
            interval=[0, 4],
            paradigm="imagery",
            doi="10.1109/TBME.2023.3298957",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )

        if axis != "LR":
            labels = list(self.event_id)
            self.metadata = replace(
                self.metadata,
                experiment=replace(
                    self.metadata.experiment,
                    events=dict(self.event_id),
                    class_labels=labels,
                    n_classes=len(labels),
                ),
                paradigm_specific=replace(
                    self.metadata.paradigm_specific, imagery_tasks=labels
                ),
            )

    def _get_single_subject_data(self, subject):
        """Return data for a single subject."""
        base = Path(self.data_path(subject))
        subj_dir = base / f"Subject{subject:02d}"
        if not subj_dir.exists():
            subj_dir = base

        sessions = {}
        # Find all .mat files matching this task and axis
        mat_files = sorted(subj_dir.rglob("*.mat"))

        # Group by session — parse task, axis, session from filename.
        # Pattern: Subject{NN}_Session{N}_{axis}_{task}_R{NN}.mat
        _fname_re = re.compile(
            r"Subject\d+_Session(\d+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_R\d+\.mat"
        )
        session_files = {}
        for mf in mat_files:
            m = _fname_re.match(mf.name)
            if not m:
                continue
            file_sess = int(m.group(1))
            file_axis = m.group(2)
            file_task = m.group(3)

            if file_task == self.task and file_axis == self.axis:
                session_files.setdefault(file_sess, []).append(mf)

        for sess_num, files in sorted(session_files.items()):
            runs = {}
            for run_idx, mf in enumerate(sorted(files)):
                raw = self._load_mat_run(mf)
                runs[str(run_idx)] = raw
            sessions[str(sess_num - 1)] = runs

        if not sessions:
            raise FileNotFoundError(
                f"No {self.task}/{self.axis} data for subject {subject} in {base}"
            )
        return sessions

    def _load_mat_run(self, mat_path):
        """Load a single run .mat file into MNE Raw."""
        mat = read_mat(str(mat_path))

        # pymatreader nests MATLAB structs: data is under mat["eeg"].
        eeg = mat.get("eeg", mat)
        if isinstance(eeg, dict):
            d = eeg
        else:
            d = mat

        data = np.asarray(d["data"])  # (channels x timepoints)
        if data.ndim == 1:
            data = data.reshape(1, -1)

        # Get channel labels if available
        labels = d.get("labels", None)
        if labels is not None:
            if isinstance(labels, list):
                ch_names = [str(ch).strip() for ch in labels]
            elif hasattr(labels, "tolist"):
                ch_names = [str(ch).strip() for ch in labels.tolist()]
            else:
                ch_names = [str(labels)]
        else:
            ch_names = [f"EEG{i + 1}" for i in range(data.shape[0])]

        # Data may have extra channels (EOG/ref) beyond labelled EEG channels.
        # Keep only the first len(ch_names) rows.
        if data.shape[0] > len(ch_names):
            data = data[: len(ch_names), :]

        # Every event is the start of a trial, ``targets`` has one code per trial.
        targets = np.atleast_1d(d.get("targets", []))
        events_struct = d.get("event", None)
        latencies = []
        if isinstance(events_struct, dict) and "latency" in events_struct:
            # pymatreader returns MATLAB struct arrays as a single dict
            # with parallel lists: {"type": [...], "latency": [...], ...}
            latencies = np.atleast_1d(events_struct["latency"])
        elif isinstance(events_struct, list):
            latencies = [ev.get("latency", np.nan) for ev in events_struct]
        if len(latencies) != len(targets):
            log.warning(
                "%s has %d trials and %d target codes; trials without a code are left out.",
                Path(mat_path).name,
                len(latencies),
                len(targets),
            )

        fs = float(d.get("fs", _SFREQ))

        # Build info
        ch_types = ["eeg"] * len(ch_names) + ["stim"]
        info = mne.create_info(ch_names=ch_names + ["STI"], ch_types=ch_types, sfreq=fs)

        # Build stim channel from events
        stim = np.zeros((1, data.shape[1]))
        for lat, target in zip(latencies, targets):
            if target not in self.event_id.values():
                log.warning(
                    "Skipping invalid target code %r in %s", target, Path(mat_path).name
                )
                continue
            if not 0 <= float(lat) < data.shape[1]:
                log.warning(
                    "Skipping invalid trial latency %r in %s", lat, Path(mat_path).name
                )
                continue
            stim[0, int(float(lat))] = int(target)

        # Scale to volts
        if np.abs(data).max() > 1e-3:
            data = data * 1e-6

        full_data = np.concatenate([data, stim], axis=0)
        raw = mne.io.RawArray(data=full_data, info=info, verbose=False)

        # Neuroscan stores ALL_CAPS labels; normalize and apply standard_1005
        # (the stim channel is unaffected by the rename).
        set_neuroscan_montage(raw)

        return raw

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")

        sign = self._nemar_dataset_code
        data_dir = Path(dl.get_dataset_path(sign, path)) / f"MNE-{sign.lower()}-data"
        subj_dir = data_dir / f"Subject{subject:02d}" / "publicData"

        if (
            not force_update
            and subj_dir.exists()
            and next(subj_dir.rglob("*.mat"), None) is not None
        ):
            return str(data_dir)

        # Download per-subject ZIP from KiltHub and extract.
        file_id = _FILE_IDS.get(subject)
        if file_id is None:
            raise ValueError(f"No download URL for subject {subject}")

        url = f"{_FIGSHARE_BASE}{file_id}"
        download_and_extract_subject_zip(url, sign, subj_dir, path, force_update, verbose)

        return str(data_dir)
