"""
Inner Speech EEG dataset (Nieto et al. 2022).
Scientific Data DOI: 10.1038/s41597-022-01147-2
OpenNeuro: ds003626
"""

from pathlib import Path

import mne

from . import download as dl
from ._openneuro_mirror import OpenNeuroMirrorMixin
from .base import BaseDataset
from .metadata.schema import (
    AcquisitionMetadata,
    AuxiliaryChannelsMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    PreprocessingMetadata,
    Tags,
)


_DOI = "10.1038/s41597-022-01147-2"
_OPENNEURO_URL = "https://s3.amazonaws.com/openneuro.org/ds003626/"
_SFREQ = 1024.0
_EVENTS = {
    "pronounced/up": 2131,
    "pronounced/down": 2132,
    "pronounced/right": 2133,
    "pronounced/left": 2134,
    "inner/up": 2231,
    "inner/down": 2232,
    "inner/right": 2233,
    "inner/left": 2234,
    "visualized/up": 2331,
    "visualized/down": 2332,
    "visualized/right": 2333,
    "visualized/left": 2334,
}


def _speech_hed(label, modality):
    """Build HED tags for Nieto 2022."""
    action = "Speak" if modality == "pronounced" else "Imagine"
    return (
        f"(Sensory-event, Experimental-stimulus, Visual-presentation), "
        f"(Agent-action, ({action}, Speak, (Word, (Label/{label}))))"
    )


class Nieto2022(OpenNeuroMirrorMixin, BaseDataset):
    """Inner Speech EEG dataset (Nieto et al., 2022).

    Dataset containing 10 subjects performing four directional tasks (Up, Down,
    Right, Left) across three modalities: Inner Speech, Pronounced Speech,
    and Visualized Condition.

    Recorded using a BioSemi ActiveTwo system with 128 EEG channels and
    8 external EXG channels.
    """

    nemar_id = "on003626"
    nemar_subject_template = "{subject:02d}"
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=_SFREQ,
            channel_types={"eeg": 128, "misc": 2, "eog": 4, "emg": 2},
            montage="biosemi128",
            hardware="BioSemi ActiveTwo high resolution biopotential measuring system",
            software="ActiView",
            filters={"lowpass": 208.0},
            line_freq=50.0,
            sensor_type="EEG/EMG",
            electrode_type="active",
            reference="EXG1 and EXG2 (left and right earlobes)",
            impedance_threshold_kohm=0.04,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True,
                eog_channels=4,
                eog_type=["horizontal", "vertical"],
                has_emg=True,
                emg_channels=2,
                other_physiological=["earlobe_references"],
            ),
        ),
        participants=ParticipantMetadata(
            age_std=10.0,
            age_mean=34.0,
            n_subjects=10,
            health_status="healthy",
            gender={"male": 6, "female": 4},
            sexes=[
                "female",
                "male",
                "male",
                "female",
                "female",
                "male",
                "male",
                "female",
                "male",
                "male",
            ],
            age_min=24,
            age_max=56,
            ages=[56, 50, 34, 24, 30, 29, 26, 28, 35, 31],
            handedness={"right": 10},
            handedness_list=["right"] * 10,
            bci_experience="naive",
            species="human",
        ),
        experiment=ExperimentMetadata(
            events=_EVENTS,
            paradigm="imagery",
            n_classes=12,
            class_labels=[
                "pronounced/up",
                "pronounced/down",
                "pronounced/right",
                "pronounced/left",
                "inner/up",
                "inner/down",
                "inner/right",
                "inner/left",
                "visualized/up",
                "visualized/down",
                "visualized/right",
                "visualized/left",
            ],
            trial_duration=4.5,
            study_design=(
                "Four mental tasks (up, down, right, left) performed in three conditions: "
                "inner speech, pronounced speech, and visualized condition. Each trial "
                "includes concentration (0.5s), cue (0.5s), action (2.5s), and relax (1s) intervals."
            ),
            stimulus_type="visual cue",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
            stimulus_presentation={"SoftwareName": "Psychtoolbox-3 (MATLAB R2017b)"},
            hed_tags={
                k: _speech_hed(k.split("/")[-1], k.split("/")[0]) for k in _EVENTS.keys()
            },
        ),
        documentation=DocumentationMetadata(
            senior_author="Ruben Spies",
            doi=_DOI,
            investigators=[
                "Nicolás Nieto",
                "Victoria Peterson",
                "Hugo Leonardo Rufiner",
                "Juan Esteban Kamienkowski",
                "Ruben Spies",
            ],
            institution="sinc(i), FICH-UNL/CONICET",
            institution_address="Santa Fe, Argentina",
            country="AR",
            ethics_approval=[
                "Comité Asesor de Ética y Seguridad en el Trabajo Experimental (CEySTE, CCT-CONICET, Santa Fe, Argentina)"
            ],
            funding=[
                "CONICET PIP 2014-2016 No. 11220130100216-CO",
                "ANPCyT PICT-2017-4596",
                "UNL CAI+D 2016 PIC No. 50420150100036LI",
                "UNL CAI+D 2020 No. 50620190100069LI",
            ],
            publication_year=2022,
            license="CC-BY-4.0",
            data_url="https://openneuro.org/datasets/ds003626",
            repository="OpenNeuro",
            contact_info=["nnieto@sinc.unl.edu.ar"],
            associated_paper_doi=_DOI,
            related_paper_dois=["10.18112/openneuro.ds003626.v2.1.0"],
            keywords=["inner speech", "EEG", "BCI", "Spanish", "pronounced speech"],
            description=(
                "A multi-modal dataset for inner speech recognition containing EEG recordings "
                "from 10 subjects performing four directional tasks in three conditions: "
                "inner speech, pronounced speech, and visualized condition."
            ),
        ),
        data_structure=DataStructureMetadata(
            n_trials="500 for subjects 1, 3 and 8; 540 for subject 6; 600 for all others",
            trials_context="OpenNeuro derivatives, three events.dat arrays per subject: 5640 trial rows across 10 subjects.",
        ),
        tags=Tags(pathology=["Healthy"], modality=["Speech"], type=["Research"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=["Arriba", "Abajo", "Derecha", "Izquierda"],
            cue_duration_s=0.5,
            imagery_duration_s=2.5,
        ),
        sessions_per_subject=3,
        data_processed=False,
        file_format="BDF",
    )

    def __init__(self, subjects=None, sessions=None):
        if sessions is None:
            sessions = [1, 2, 3]
        self.sessions = sessions

        super().__init__(
            subjects=list(range(1, 11)),
            sessions_per_subject=3,
            events=_EVENTS,  # Pass only the event names (strings)
            code="Nieto2022",
            interval=[1.0, 3.5],
            paradigm="imagery",
            doi=_DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )
        self.events = _EVENTS

    def _get_single_subject_data(self, subject):
        """Read .bdf files and handle 136-channel montage with state-tracking triggers."""
        sessions = {}

        # 1. Define triggers and labels
        RUN_TRIGGERS = {21: "pronounced", 22: "inner", 23: "visualized"}
        DIRECTION_TRIGGERS = [31, 32, 33, 34]
        DIR_LABELS = {31: "up", 32: "down", 33: "right", 34: "left"}

        # Iterate through the 3 session files (fetch the subject mirror once)
        file_paths = self.data_path(subject)
        for session_idx, file_path in enumerate(file_paths, start=1):
            session_name = str(session_idx)

            # Load the raw BioSemi BDF
            raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)

            # Find events from the specified stimulus channel
            events = mne.find_events(raw, verbose=False)

            # 2. State-tracking loop to find and rename valid trials
            current_run_prefix = None
            valid_onsets = []
            valid_descriptions = []

            for i in range(len(events)):
                event_code = events[i, 2]

                # Track the current modality state (21, 22, or 23)
                if event_code in RUN_TRIGGERS:
                    current_run_prefix = event_code

                # Combine triggers: Prefix + Direction (e.g., 22 + 31 = 2231)
                elif event_code in DIRECTION_TRIGGERS and current_run_prefix is not None:
                    modality_str = RUN_TRIGGERS[current_run_prefix]
                    direction_str = DIR_LABELS[event_code]

                    # Calculate onset in seconds
                    onset = (events[i, 0] - raw.first_samp) / raw.info["sfreq"]

                    # Append only the specific trial format: 'modality/direction'
                    valid_onsets.append(onset)
                    valid_descriptions.append(f"{modality_str}/{direction_str}")

            # 3. Apply the filtered annotations to the raw object
            raw.set_annotations(
                mne.Annotations(
                    onset=valid_onsets,
                    duration=[0.0] * len(valid_onsets),
                    description=valid_descriptions,
                )
            )

            # 4. Final configuration: Montage and EXG types
            montage = mne.channels.make_standard_montage("biosemi128")
            raw.set_montage(montage, on_missing="ignore")
            raw.drop_channels(["Status"])
            # Set EXG channels: EXG1-EXG2 earlobe refs ('misc'), EXG3-EXG6 EOG ('eog'), EXG7-EXG8 EMG ('emg')
            ch_types = {}
            for ch in raw.ch_names:
                if ch in ("EXG1", "EXG2"):
                    ch_types[ch] = "misc"
                elif ch in ("EXG3", "EXG4", "EXG5", "EXG6"):
                    ch_types[ch] = "eog"
                elif ch in ("EXG7", "EXG8"):
                    ch_types[ch] = "emg"
                elif "EXG" in ch:
                    ch_types[ch] = "emg"
            if ch_types:
                raw.set_channel_types(ch_types)

            sessions[session_name] = {"0": raw}

        return sessions

    def data_path(
        self,
        subject,
        session=None,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
    ):
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")
        if session is not None and (
            isinstance(session, bool) or session not in (1, 2, 3)
        ):
            raise ValueError(
                f"Invalid session number {session!r}; expected 1, 2, 3, or None."
            )

        subj_str = f"sub-{subject:02d}"
        sessions = [1, 2, 3] if session is None else [session]
        rel_paths = [
            f"{subj_str}/ses-{s:02d}/eeg/{subj_str}_ses-{s:02d}_task-innerspeech_eeg.bdf"
            for s in sessions
        ]
        # The NEMAR raw mirror holds the same OpenNeuro BDF files.
        mirror_root = self._mirror_root(subject, path, force_update, update_path, verbose)
        if mirror_root is not None:
            paths = [str(Path(mirror_root) / rel_path) for rel_path in rel_paths]
        else:
            paths = [
                dl.data_dl(
                    f"{_OPENNEURO_URL}{rel_path}",
                    "NIETO2022",
                    path=path,
                    force_update=force_update,
                    verbose=verbose,
                )
                for rel_path in rel_paths
            ]
        return paths if session is None else paths[0]

    def _fallback_upstream_download(
        self, subject, path, force_update, update_path, verbose
    ):
        self.data_path(
            subject,
            path=path,
            force_update=force_update,
            update_path=update_path,
            verbose=verbose,
        )

    def download(
        self,
        subject_list=None,
        path=None,
        force_update=False,
        update_path=None,
        accept=False,
        verbose=None,
        sessions=None,
        runs=None,
    ):
        """Fetch each subject's three session BDFs (or a lazy session/run subset)."""
        if sessions is not None or runs is not None:
            return super().download(
                subject_list=subject_list,
                path=path,
                force_update=force_update,
                update_path=update_path,
                accept=accept,
                verbose=verbose,
                sessions=sessions,
                runs=runs,
            )
        for subject in self.subject_list if subject_list is None else subject_list:
            self._fallback_upstream_download(
                subject, path, force_update, update_path, verbose
            )
