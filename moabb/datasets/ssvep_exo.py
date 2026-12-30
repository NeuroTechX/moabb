"""SSVEP Exoskeleton dataset."""

from mne.io import Raw

from moabb.datasets.metadata.schema import (
    AcquisitionMetadata,
    BCIApplicationMetadata,
    CrossValidationMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    PreprocessingMetadata,
    SignalProcessingMetadata,
    Tags,
)

from . import download as dl
from .base import BaseDataset


SSVEPEXO_URL = "https://zenodo.org/records/25754646/files/"


class Kalunga2016(BaseDataset):
    """SSVEP Exo dataset.

    SSVEP dataset from E. Kalunga PhD in University of Versailles [1]_.

    The datasets contains recording from 12 male and female subjects aged
    between 20 and 28 years. Informed consent was obtained from all subjects,
    each one has signed a form attesting her or his consent. The subject sits
    in an electric wheelchair, his right upper limb is resting on the
    exoskeleton. The exoskeleton is functional but is not used during the
    recording of this experiment.

    A panel of size 20x30 cm is attached on the left side of the chair, with
    3 groups of 4 LEDs blinking at different frequencies. Even if the panel
    is on the left side, the user could see it without moving its head. The
    subjects were asked to sit comfortably in the wheelchair and to follow the
    auditory instructions, they could move and blink freely.

    A sequence of trials is proposed to the user. A trial begin by an audio cue
    indicating which LED to focus on, or to focus on a fixation point set at an
    equal distance from all LEDs for the reject class. A trial lasts 5 seconds
    and there is a 3 second pause between each trial. The evaluation is
    conducted during a session consisting of 32 trials, with 8 trials for each
    frequency (13Hz, 17Hz and 21Hz) and 8 trials for the reject class, i.e.
    when the subject is not focusing on any specific blinking LED.

    There is between 2 and 5 sessions for each user, recorded on different
    days, by the same operators, on the same hardware and in the same
    conditions.

    Notes
    -----
    The events notation 17Hz and 21Hz were swapped after an investigation conducted
    by ponpopon at Github.

    Zenodo version 2.0.0 (``10.5281/zenodo.25754646``) removed the duplicate
    recordings present in version 1 (attributing ``subject03_run1_raw.fif`` to
    subject 3 based on the 11 July 2012 recording date and removing
    ``subject07_run1_raw.fif``, leaving subject 7 with runs 2 and 3) and
    rescaled all EEG amplitudes by ``0.001`` to volts (5 to 13 uV SD). All 12
    subjects remain, with 64 to 160 trials each. Original run IDs are preserved
    (subject 7 exposes runs ``"1"`` and ``"2"``).

    .. versionadded:: 1.2.0

    References
    ----------
    .. [1] Emmanuel K. Kalunga, Sylvain Chevallier, Quentin Barthelemy. "Online
           SSVEP-based BCI using Riemannian Geometry". Neurocomputing, 2016.
           arXiv report: https://arxiv.org/abs/1501.03227

    """

    nemar_id = "nm000123"
    nemar_use_bids = True
    # NEMAR v1.x still holds the duplicate run and 1000x amplitudes. Until v2.0.0
    # is published there, "auto" falls back to Zenodo and "nemar" raises.
    nemar_bids_filters = {"tag": "v2.0.0"}
    _nemar_dataset_code = "Kalunga2016"
    _RUNS = {
        1: (1, 2),
        2: (1, 2),
        3: (1, 2),
        4: (1, 2),
        5: (1, 2),
        6: (1, 2),
        7: (2, 3),
        8: (1, 2),
        9: (1, 2),
        10: (1, 2, 3, 4),
        11: (1, 2),
        12: (1, 2, 3, 4, 5),
    }
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=256.0,
            channel_types={"eeg": 8},
            montage="standard_1005",
            sensor_type="EEG",
            hardware="g.tec MobiLab",
            reference="right mastoid",
            ground="Fz",
            sensors=["Oz", "O1", "O2", "POz", "PO3", "PO4", "PO7", "PO8"],
            line_freq=50.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=12,
            health_status="healthy",
            age_min=20,
            age_max=28,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events={"13": 2, "17": 4, "21": 3, "rest": 1},
            paradigm="ssvep",
            n_classes=4,
            class_labels=["13", "17", "21", "rest"],
            trial_duration=6.0,
            study_design="SSVEP",
            stimulus_type="flickering",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
            feedback_type="none",
            stimulus_presentation={
                "device": "LED stimuli",
                "frequencies": "13 Hz, 17 Hz, 21 Hz",
                "note": "No phase synchronization required",
            },
        ),
        documentation=DocumentationMetadata(
            doi="10.1016/j.neucom.2016.01.007",
            repository="Zenodo",
            data_url="https://doi.org/10.5281/zenodo.25754646",
            publication_year=2016,
            investigators=[
                "Emmanuel K. Kalunga",
                "Sylvain Chevallier",
                "Quentin Barthélemy",
                "Karim Djouani",
                "Eric Monacelli",
                "Yskandar Hamam",
            ],
            institution="Universite de Versailles Saint-Quentin",
            institution_address="78140 Velizy, France",
            institution_department="Laboratoire d'Ingénierie des Systèmes de Versailles",
            country="FR",
            senior_author="Sylvain Chevallier",
            keywords=[
                "Riemannian geometry",
                "Online",
                "Asynchronous",
                "Brain-Computer Interfaces",
                "Steady State Visually Evoked Potentials",
            ],
            description="Online SSVEP-based BCI using Riemannian geometry for assistive robotics with shared control scheme",
            license="CC-BY-4.0",
        ),
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Perception"]),
        preprocessing=PreprocessingMetadata(preprocessing_applied=False),
        signal_processing=SignalProcessingMetadata(
            classifiers=["MDRM", "CCA"], feature_extraction=["Covariance/Riemannian"]
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="bootstrap", evaluation_type=["within_subject", "cross_session"]
        ),
        bci_application=BCIApplicationMetadata(
            applications=["assistive_robotics"],
            environment="laboratory",
            online_feedback=False,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="ssvep",
            n_targets=3,
            stimulus_frequencies_hz=[13.0, 17.0, 21.0],
        ),
        data_structure=DataStructureMetadata(
            n_trials="64 to 160 per subject (32 per run, 8 per class)",
            trials_context="per subject",
        ),
        sessions_per_subject=1,
        runs_per_session=2,
        data_processed=False,
        file_format="fif",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=list(range(1, 13)),
            sessions_per_subject=1,
            events={"13": 2, "17": 4, "21": 3, "rest": 1},
            code="Kalunga-clean2016",
            interval=[2, 4],
            paradigm="ssvep",
            doi="10.1016/j.neucom.2016.01.007",
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    def _get_single_subject_data(self, subject):
        """Return the data of a single subject."""

        out = {}
        paths = self.data_path(subject, update_path=True, verbose=False)
        for run, path in zip(self._RUNS[subject], paths, strict=True):
            raw = Raw(path, preload=True, verbose="ERROR")
            out[str(run - 1)] = raw
        return {"0": out}

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        paths = []
        for run in self._RUNS[subject]:
            url = "{:s}subject{:02d}_run{:d}_raw.fif".format(SSVEPEXO_URL, subject, run)
            p = dl.data_dl(url, "SSVEPEXO", path, force_update, verbose)
            paths.append(p)
        return paths
