"""BNCI 2020 datasets."""

from datetime import date, datetime, timezone

import numpy as np
from mne import Annotations
from mne.utils import verbose
from scipy.io import loadmat

from moabb.datasets.metadata.schema import (
    AcquisitionMetadata,
    AuxiliaryChannelsMetadata,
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

from .base import BNCIBaseDataset
from .utils import BNCI_URL, bnci_data_path, convert_units, make_raw, validate_subject


# =============================================================================
# BNCI 2020-001: Reach-and-Grasp Electrode Comparison
# =============================================================================

ELECTRODE_TYPES = [("G", "gel"), ("V", "water"), ("H", "dry")]
SUBJECTS_PER_TYPE = 15
TOTAL_SUBJECTS_001 = SUBJECTS_PER_TYPE * len(ELECTRODE_TYPES)


def _map_subject_to_electrode(subject):
    validate_subject(subject, TOTAL_SUBJECTS_001, "BNCI2020-001")
    type_idx, subj_idx = divmod(subject - 1, SUBJECTS_PER_TYPE)
    prefix, electrode_label = ELECTRODE_TYPES[type_idx]
    return prefix, electrode_label, subj_idx + 1


@verbose
def _load_data_001_2020(
    subject,
    path=None,
    force_update=False,
    update_path=None,
    base_url=BNCI_URL,
    only_filenames=False,
    verbose=None,
):
    """Load data for 001-2020 dataset (Reach-and-Grasp electrode comparison).

    This dataset contains EEG data from 45 subjects (15 per electrode type)
    performing natural reach-and-grasp movements. Three electrode types were
    used: gel-based (G), water-based (V), and dry electrodes (H).

    Parameters
    ----------
    subject : int
        Subject number (1-45). Subjects 1-15 are gel, 16-30 water, 31-45 dry.
    path : None | str
        Location for data storage.
    force_update : bool
        Force update of the dataset.
    update_path : bool | None
        If True, set the data path in config.
    base_url : str
        Base URL for data download.
    only_filenames : bool
        If True, return only the local path of the files without loading.
    verbose : bool, str, int, or None
        Verbosity level.

    Returns
    -------
    sessions : dict
        Dictionary of sessions with raw data. Each subject has one session.
    """
    prefix, electrode_label, subj_idx = _map_subject_to_electrode(subject)
    url = f"{base_url}001-2020/{prefix}{subj_idx:02d}.mat"
    filename = bnci_data_path(url, path, force_update, update_path, verbose)[0]

    if only_filenames:
        return [filename]

    # Load the MAT file
    mat_data = loadmat(filename, struct_as_record=False, squeeze_me=True)

    header = mat_data["header"]
    events = mat_data["events"]
    signal = mat_data["signal"]

    # Get channel information
    sfreq = float(header.sample_rate)
    n_channels = signal.shape[0]

    # Only use channel labels that correspond to actual signal channels
    # Some files have extra labels (e.g., PTH channels) not in the signal
    all_labels = [ch.strip() for ch in header.channels_labels]
    ch_labels = all_labels[:n_channels]

    # Determine channel types based on header information
    eeg_idx = list(header.channels_eeg - 1)  # Convert to 0-indexed
    if hasattr(header.channels_eog, "__len__") and len(header.channels_eog) > 0:
        eog_idx = list(header.channels_eog - 1)
    else:
        eog_idx = []

    # Filter indices to only include channels within signal range
    eeg_idx = [idx for idx in eeg_idx if idx < n_channels]
    eog_idx = [idx for idx in eog_idx if idx < n_channels]

    ch_types = ["misc"] * n_channels
    for idx in eeg_idx:
        ch_types[idx] = "eeg"
    for idx in eog_idx:
        ch_types[idx] = "eog"

    # Clean up channel names
    ch_names = []
    for label in ch_labels:
        # Standardize EOG channel names
        if "EOG" in label.upper():
            clean_name = label.replace("-", "").replace(" ", "")
            ch_names.append(clean_name)
        elif "PTH" in label.upper():
            ch_names.append(label.replace("-", "_"))
        else:
            ch_names.append(label)

    # Convert signal to volts (data is in microvolts)
    eeg_eog_mask = eeg_idx + eog_idx
    signal_scaled = convert_units(
        signal.copy(), from_unit="uV", to_unit="V", channel_mask=eeg_eog_mask
    )

    raw = make_raw(
        signal_scaled,
        ch_names,
        ch_types,
        sfreq,
        verbose=verbose,
        montage="colin27_1005",
        line_freq=50.0,
        meas_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
        description=f"electrode_type={electrode_label}",
    )

    # Create annotations from events
    # Filter for movement onset and rest events only
    relevant_codes = [503587, 503588, 768]  # palmar onset, lateral onset, rest onset
    code_to_desc = {503587: "palmar_grasp", 503588: "lateral_grasp", 768: "rest"}

    onset_times = []
    descriptions = []
    for pos, code in zip(events.positions, events.codes):
        if code in relevant_codes:
            onset_times.append(pos / sfreq)
            descriptions.append(code_to_desc[code])

    if onset_times:
        annotations = Annotations(
            onset=onset_times, duration=[0.0] * len(onset_times), description=descriptions
        )
        raw.set_annotations(annotations)

    return {"0": {"0": raw}}


class BNCI2020_001(BNCIBaseDataset):
    """BNCI 2020-001 Reach-and-Grasp Electrode Comparison dataset.

    Dataset from [1]_.

    **Dataset Description**

    This dataset contains EEG data from 45 subjects (15 per electrode type)
    performing natural reach-and-grasp movements with different electrode
    systems. Three electrode types were compared:

    - **Gel-based electrodes** (g.tec g.USBamp system): 58 EEG + 6 EOG channels
    - **Water-based electrodes** (BitBrain EEG-Versatile): 32 EEG + 6 EOG channels
    - **Dry electrodes** (BitBrain EEG-Hero): 11 EEG channels (no EOG)

    The study investigates the feasibility of decoding natural reach-and-grasp
    movements from EEG signals recorded with different electrode technologies,
    including mobile systems suitable for real-world applications.

    **Participants**

    - 45 healthy able-bodied subjects (15 per electrode type)
    - All subjects performed the same experimental protocol
    - Each subject used only one electrode type
    - Location: Graz University of Technology, Austria (in collaboration with
      BitBrain, Spain)

    **Recording Details**

    - Sampling rate: 256 Hz (all systems)
    - Reference: Earlobe (right for gel, left for water/dry)
    - Ground: AFz (gel/water), left earlobe (dry)
    - Filters: 0.01-100 Hz 8th-order Chebyshev bandpass + 50 Hz notch (gel);
      DC-coupled anti-aliasing low-pass at 80 Hz (water and dry); 0.3-60 Hz
      4th-order Butterworth bandpass applied during offline analysis

    **Experimental Procedure**

    - Self-paced reaching and grasping actions toward objects on a table
    - Two grasp types: palmar grasp (empty jar) and lateral grasp (spoon in jar)
    - Rest condition: Quiet sitting with fixation
    - 80 trials per grasp type distributed across 4 runs
    - Window of interest: [-2, 3] seconds relative to movement onset

    **Event Codes**

    - palmar_grasp: Movement onset for palmar grasp (reaching to empty jar)
    - lateral_grasp: Movement onset for lateral grasp (reaching to jar with spoon)
    - rest: Onset of rest period

    **Electrode Types**

    Subjects are grouped by electrode type (15 per type). The subject index maps to:

    - 1-15: Gel-based electrode recording
    - 16-30: Water-based electrode recording
    - 31-45: Dry electrode recording

    **Classification Results (from original paper)**

    Grand average peak accuracy on unseen test data:

    - Gel-based: 61.3% (8.6% STD)
    - Water-based: 62.3% (9.2% STD)
    - Dry electrodes: 56.4% (8.0% STD)

    References
    ----------
    .. [1] Schwarz, A., Escolano, C., Montesano, L., & Muller-Putz, G. R. (2020).
           Analyzing and Decoding Natural Reach-and-Grasp Actions Using Gel,
           Water and Dry EEG Systems. Frontiers in Neuroscience, 14, 849.
           https://doi.org/10.3389/fnins.2020.00849

    Notes
    -----
    .. versionadded:: 1.3.0

    This dataset is valuable for comparing electrode technologies in naturalistic
    movement paradigms. Data is available under CC BY 4.0 license.
    """

    nemar_id = "nm000178"
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=256.0,
            channel_types={"eeg": 58, "eog": 6},
            montage="5% grid system",
            hardware="g.tec USBamp/g.tec Ladybird",
            sensor_type="Gel-based active electrodes",
            reference="right earlobe",
            ground="AFz",
            software="TOBI Signal server (gel-based) / Bitbrain proprietary software (water-based and dry)",
            filters="8th order Chebyshev filter from 0.01 to 100 Hz, 50 Hz notch",
            sensors=[
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
                "C6",
                "CCP1h",
                "CCP2h",
                "CCP3h",
                "CCP4h",
                "CCP5h",
                "CCP6h",
                "CP1",
                "CP2",
                "CP3",
                "CP4",
                "CP5",
                "CP6",
                "CPP1h",
                "CPP2h",
                "CPP3h",
                "CPP4h",
                "CPP5h",
                "CPP6h",
                "CPz",
                "Cz",
                "EOGLBottom",
                "EOGLSide",
                "EOGLTop",
                "EOGRBottom",
                "EOGRSide",
                "EOGRTop",
                "F1",
                "F2",
                "F3",
                "F4",
                "FC1",
                "FC2",
                "FC3",
                "FC4",
                "FC5",
                "FC6",
                "FCC1h",
                "FCC2h",
                "FCC3h",
                "FCC4h",
                "FCC5h",
                "FCC6h",
                "FCz",
                "FFC1h",
                "FFC2h",
                "FFC3h",
                "FFC4h",
                "Fz",
                "P1",
                "P2",
                "P3",
                "P4",
                "P5",
                "P6",
                "POz",
                "PPO1h",
                "PPO2h",
                "Pz",
            ],
            line_freq=50.0,
            impedance_threshold_kohm=None,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True,
                eog_channels=6,
                eog_type=["horizontal", "vertical"],
                has_emg=False,
                emg_channels=None,
                other_physiological=None,
            ),
            cap_manufacturer=None,
            cap_model=None,
            electrode_type="active",
            electrode_material=None,
        ),
        participants=ParticipantMetadata(
            n_subjects=45,
            health_status="healthy",
            gender={"male": 25, "female": 20},
            age_mean=None,
            age_std=None,
            age_min=15,
            age_max=30,
            ages=None,
            handedness="right-handed",
            clinical_population=None,
            bci_experience=None,
            sexes=None,
            handedness_list=None,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="imagery",
            task_type="reach-and-grasp",
            events={"palmar_grasp": 503587, "lateral_grasp": 503588, "rest": 768},
            n_classes=3,
            class_labels=["palmar_grasp", "lateral_grasp", "rest"],
            trials_per_class={"palmar_grasp": 80, "lateral_grasp": 80},
            trial_duration=5.0,
            tasks=[
                "reach-and-grasp toward jar (palmar grasp)",
                "reach-and-grasp toward spoon (lateral grasp)",
            ],
            study_design="self-initiated reach-and-grasp actions",
            study_domain="natural movement",
            feedback_type="visual (screen showing number of completed grasps)",
            stimulus_type="physical objects (jar, spoon)",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="self-paced",
            mode="execution",
            has_training_test_split=True,
            instructions="Participants were instructed to focus their gaze on the designated object for 2 s before initiating the reach-and-grasp action. Once they completed the grasp, they held the object for at least 1–2 s. When they returned their hand to the starting position, a small insert on a screen showed them the number of grasps they had already performed on the designated object. Participants paused at least for 4 s before starting a new trial (inter trial interval).",
            cog_atlas_id=None,
            cog_po_id=None,
            stimulus_presentation=None,
            hed_tags=None,
        ),
        documentation=DocumentationMetadata(
            doi="10.3389/fnins.2020.00849",
            description="This study investigated whether EEG-based correlates of natural reach-and-grasp actions can be successfully identified and decoded using mobile EEG systems (water-based EEG-Versatile and dry-electrodes EEG-Hero headset) and gel-based recordings obtained in a laboratory environment (g.USBamp/g.Ladybird, gold standard). For each recording system, 15 study participants performed 80 self-initiated reach-and-grasp actions toward a glass (palmar grasp) and a spoon (lateral grasp).",
            investigators=[
                "Andreas Schwarz",
                "Carlos Escolano",
                "Luis Montesano",
                "Gernot R. Müller-Putz",
            ],
            institution="Institute of Neural Engineering, Graz University of Technology",
            country="AT",
            repository="BNCI Horizon 2020",
            publication_year=2020,
            senior_author="Gernot R. Müller-Putz",
            contact_info=["gernot.mueller@tugraz.at"],
            associated_paper_doi="10.3389/fnins.2020.00849",
            funding=[
                "EU Horizon 2020 Project MoreGrasp (643955)",
                "ERC-Cog2015 681231 'Feel Your Reach'",
            ],
            institution_address="Graz, Austria",
            institution_department="Institute of Neural Engineering",
            ethics_approval=["Medical University of Graz (EK: 30-439 ex 17/18)"],
            acknowledgements="We want to thank the research and development team of Bitbrain explicitly for providing measurement equipment for the water-based and dry-electrodes system and the great collaboration in the course of the MoreGrasp festival in 2018.",
            how_to_acknowledge=None,
            keywords=[
                "electroencephalogram",
                "Brain-Computer Interface",
                "reach-and-grasp",
                "movement-related cortical potential",
                "EEG systems",
                "mobile EEG",
                "dry electrodes",
                "BCI data set",
            ],
            data_url="https://bnci-horizon-2020.eu/database/data-sets",
            license="CC-BY-4.0",
        ),
        sessions_per_subject=1,
        runs_per_session=1,
        sessions=None,
        contributing_labs=[
            "Institute of Neural Engineering, Graz University of Technology",
            "Bitbrain",
        ],
        n_contributing_labs=2,
        data_processed=False,
        file_format="MAT",
        external_links={"source": "http://bnci-horizon-2020.eu/database/data-sets"},
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Execution"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw",
            preprocessing_applied=False,
            preprocessing_steps=[
                "zero-phase 4th order Butterworth bandpass filter (0.3-60 Hz)",
                "extended infomax ICA for eye artifact removal",
                "artifact rejection by amplitude threshold (>125 µV)",
                "artifact rejection by abnormal joint probability (4 SD threshold)",
                "artifact rejection by abnormal kurtosis (4 SD threshold)",
            ],
            highpass_hz=0.3,
            lowpass_hz=60.0,
            bandpass=[0.3, 60.0],
            notch_hz=[50],
            filter_type="Butterworth",
            filter_order=4,
            artifact_methods=[
                "ICA",
                "amplitude threshold",
                "abnormal joint probability",
                "abnormal kurtosis",
            ],
            re_reference="CAR",
            downsampled_to_hz=16.0,
            epoch_window=[-2.0, 3.0],
            notes="Preprocessing applied during analysis, not to raw data. For gel-based and water-based recordings, extended infomax ICA algorithm was applied on all available EEG and EOG channels. ICA was not applied to dry-electrode recordings due to unfavorable number of channels (n=11).",
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["Shrinkage LDA"],
            feature_extraction=["LFTD", "MRCPs", "ERD", "ERS", "PSD"],
            frequency_bands={"alpha": [8.0, 12.0], "analyzed_range": [2.0, 40.0]},
            spatial_filters=["CAR"],
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="10 times 5-fold cross-validation",
            cv_folds=5,
            evaluation_type=["within_subject"],
        ),
        performance={"accuracy_percent": 61.3, "std": 8.6},
        bci_application=BCIApplicationMetadata(
            applications=[
                "grasp neuroprosthesis",
                "motor neuroprosthesis",
                "robotic arm",
            ],
            environment="laboratory",
            online_feedback=False,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            stimulus_frequencies_hz=None,
            frequency_resolution_hz=None,
            code_type=None,
            code_length=None,
            n_targets=2,
            n_repetitions=None,
            isi_ms=None,
            soa_ms=None,
            imagery_tasks=["palmar grasp", "lateral grasp"],
            cue_duration_s=2.0,
            imagery_duration_s=None,
        ),
        data_structure=DataStructureMetadata(
            n_trials="160 grasp trials plus an undocumented number of rest events",
            n_trials_per_class={"palmar_grasp": 80, "lateral_grasp": 80},
            n_blocks=4,
            block_duration_s=None,
            trials_context="per subject: 80 per grasp over 4 runs of 20, plus rest",
        ),
        abstract="Reaching and grasping is an essential part of everybody's life, it allows meaningful interaction with the environment and is key to independent lifestyle. Recent electroencephalogram (EEG)-based studies have already shown that neural correlates of natural reach-and-grasp actions can be identified in the EEG. However, it is still in question whether these results obtained in a laboratory environment can make the transition to mobile applicable EEG systems for home use. In the current study, we investigated whether EEG-based correlates of natural reach-and-grasp actions can be successfully identified and decoded using mobile EEG systems, namely the water-based EEG-Versatile system and the dry-electrodes EEG-Hero headset. In addition, we also analyzed gel-based recordings obtained in a laboratory environment (g.USBamp/g.Ladybird, gold standard), which followed the same experimental parameters. For each recording system, 15 study participants performed 80 self-initiated reach-and-grasp actions toward a glass (palmar grasp) and a spoon (lateral grasp). Our results confirmed that EEG-based correlates of reach-and-grasp actions can be successfully identified using these mobile systems. In a single-trial multiclass-based decoding approach, which incorporated both movement conditions and rest, we could show that the low frequency time domain (LFTD) correlates were also decodable. Grand average peak accuracy calculated on unseen test data yielded for the water-based electrode system 62.3% (9.2% STD), whereas for the dry-electrodes headset reached 56.4% (8% STD). For the gel-based electrode system 61.3% (8.6% STD) could be achieved. To foster and promote further investigations in the field of EEG-based movement decoding, as well as to allow the interested community to make their own conclusions, we provide all datasets publicly available in the BNCI Horizon 2020 database.",
        methodology="Study participants performed self-initiated reach-and-grasp actions. They were instructed to rest their right hand on a sensorized base position positioned in front of them. On the table, we placed an empty jar and a jar with a spoon stuck in it. Both objects were in a comfortable reaching distance equidistant to the study participants' right hand. Participants were instructed to perform reach-and-grasp actions using their right hand towards the objects placed on the table. In case of the empty jar they grasped the objects using a palmar grasp. In case of the spoon, they were instructed to grasp the spoon with a lateral grasp. Though participants performed the tasks in a self-initiated manner, we instructed them to focus their gaze on the designated object for 2 s before initiating the reach-and-grasp action. Once they completed the grasp, they held the object for at least 1–2 s. When they returned their hand to the starting position, a small insert on a screen showed them the number of grasps they had already performed on the designated object. Participants paused at least for 4 s before starting a new trial (inter trial interval). 80 trials per condition were distributed over 4 runs of 20 trials each. After each run, the position of the objects presented on the table was switched. Rest recordings (3 min) were performed at the start, after the second movement run (at half time) and at the end of the experiment, where participants were tasked to focus their gaze on a fixation point in the middle of the table.",
    )

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            subjects=list(range(1, TOTAL_SUBJECTS_001 + 1)),
            sessions_per_subject=1,
            events={"palmar_grasp": 503587, "lateral_grasp": 503588, "rest": 768},
            code="BNCI2020-001",
            interval=[-2, 3],
            paradigm="imagery",
            doi="10.3389/fnins.2020.00849",
            load_fn=_load_data_001_2020,
            base_url=BNCI_URL,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )


# =============================================================================
# BNCI 2020-002: Attention Shift (Covert Spatial Attention)
# =============================================================================


@verbose
def _load_data_002_2020(
    subject,
    path=None,
    force_update=False,
    update_path=None,
    base_url=BNCI_URL,
    only_filenames=False,
    verbose=None,
):
    """Load data for 002-2020 Attention Shift dataset.

    This dataset contains EEG recordings from 18 subjects performing a
    covert spatial attention task. Subjects attended to colored stimuli
    (red/green crosses) in the left or right visual field to communicate
    yes/no responses.

    Parameters
    ----------
    subject : int
        Subject number (1-18).
    path : str | None
        Path to download/load data.
    force_update : bool
        Force download of data.
    update_path : bool | None
        If True, set the path in config.
    base_url : str
        Base URL for downloading.
    only_filenames : bool
        If True, return only filenames.
    verbose : bool | str | int | None
        Verbosity level.

    Returns
    -------
    sessions : dict
        Dictionary with session data.
    """
    validate_subject(subject, 18, "BNCI2020-002")

    url = "{u}002-2020/P{s:02d}.mat".format(u=base_url, s=subject)
    filename = bnci_data_path(url, path, force_update, update_path)[0]

    if only_filenames:
        return [filename]

    raw, event_id = _convert_attention_shift(filename, verbose=verbose)

    # Extract subject metadata and enrich raw object
    mat_data = loadmat(filename, struct_as_record=False, squeeze_me=True)
    if "subject" in mat_data:
        subj_info = mat_data["subject"]
        subject_info = {}

        # Extract age
        if hasattr(subj_info, "age"):
            age = int(subj_info.age)
            # Recording year is 2020 based on dataset code
            rec_year = 2020
            birth_year = rec_year - age
            subject_info["birthday"] = date(birth_year, 1, 1)

        # Extract sex
        if hasattr(subj_info, "sex"):
            sex_str = str(subj_info.sex).lower()
            if sex_str in ["male", "m"]:
                subject_info["sex"] = 1
            elif sex_str in ["female", "f"]:
                subject_info["sex"] = 2
            else:
                subject_info["sex"] = 0

        # Extract handedness
        if hasattr(subj_info, "handedness"):
            hand_str = str(subj_info.handedness).lower()
            if hand_str in ["right", "r"]:
                subject_info["hand"] = 1
            elif hand_str in ["left", "l"]:
                subject_info["hand"] = 2
            else:
                subject_info["hand"] = 0

        if subject_info:
            raw.info["subject_info"] = subject_info

    sessions = {"0": {"0": raw}}
    return sessions


@verbose
def _convert_attention_shift(filename, verbose=None):
    """Convert attention shift data from MAT file to MNE Raw.

    The data is organized as trials with shape (channels, samples, trials).
    We concatenate all trials into a continuous recording with event markers.

    Parameters
    ----------
    filename : str
        Path to the MAT file.
    verbose : bool | str | int | None
        Verbosity level.

    Returns
    -------
    raw : mne.io.RawArray
        The MNE Raw object.
    event_id : dict
        Dictionary mapping event names to codes.
    """
    mat_data = loadmat(filename, struct_as_record=False, squeeze_me=True)
    bciexp = mat_data["bciexp"]

    sfreq = float(bciexp.srate)
    n_channels, n_samples, n_trials = bciexp.data.shape

    # Get channel names - these are EEG channels
    ch_names = list(bciexp.label)

    # Channel types: all EEG
    ch_types = ["eeg"] * n_channels

    # Add EOG channels from separate fields
    ch_names_full = ch_names + ["HEOG", "VEOG", "STI"]
    ch_types_full = ch_types + ["eog", "eog", "stim"]

    # ``bciexp.data`` is F-contiguous from ``loadmat``; transpose to trial-major
    # before C-order reshape so per-trial markers align with the EEG samples.
    eeg_data = bciexp.data.transpose(0, 2, 1).reshape(n_channels, -1)

    # Get EOG data: (samples, trials) -> (samples * trials)
    heog_data = bciexp.heog.T.reshape(1, -1)
    veog_data = bciexp.veog.T.reshape(1, -1)

    # Create stimulus channel with trial onset markers
    # For P300 paradigm compatibility, we use Target/NonTarget naming:
    # - Target (2): Right attention (yes response) - the attended stimulus
    # - NonTarget (1): Left attention (no response)
    stim_data = np.zeros((1, n_samples * n_trials))

    # Get intentions for each trial
    intentions = np.asarray(bciexp.intention)
    event_id = {"NonTarget": 1, "Target": 2}

    value_map = None
    try:
        numeric_vals = intentions.astype(int)
    except (ValueError, TypeError):
        numeric_vals = None
    if numeric_vals is not None:
        unique_vals = set(np.unique(numeric_vals).tolist())
        if unique_vals <= {0, 1}:
            value_map = {0: 1, 1: 2}
        elif unique_vals <= {1, 2}:
            value_map = {1: 1, 2: 2}

    target_tokens = {"yes", "y", "right", "r", "target", "true"}
    nontarget_tokens = {"no", "n", "left", "l", "nontarget", "false"}

    for trial_idx in range(n_trials):
        trial_start = trial_idx * n_samples
        # Map intention to event code
        # 'yes' response is associated with attending right (green cross) -> Target
        # 'no' response is associated with attending left (red cross) -> NonTarget
        intention = intentions[trial_idx]
        if value_map is not None:
            code = value_map.get(int(intention), 1)
        else:
            token = str(intention).strip().lower()
            if token in target_tokens:
                code = 2
            elif token in nontarget_tokens:
                code = 1
            else:
                code = 1
        stim_data[0, trial_start] = code

    # Combine all data
    # Scale EEG data to Volts (data is in microvolts)
    all_data = np.vstack([eeg_data * 1e-6, heog_data * 1e-6, veog_data * 1e-6, stim_data])

    raw = make_raw(
        all_data,
        ch_names_full,
        ch_types_full,
        sfreq,
        verbose=verbose,
        montage="colin27_1005",
        line_freq=50.0,
        meas_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )

    return raw, event_id


class BNCI2020_002(BNCIBaseDataset):
    """BNCI 2020-002 Attention Shift (Covert Spatial Attention) dataset.

    Dataset from [1]_.

    **Dataset Description**

    This dataset contains EEG recordings from 18 healthy subjects performing
    a covert spatial attention task for brain-computer interface (BCI) control.
    The paradigm decodes binary decisions based on the N2pc component - a
    neurological marker reflecting attention to visual targets in specific
    hemispheres.

    Subjects were presented with colored stimuli (red and green crosses) in
    left and right visual hemifields simultaneously. By covertly shifting
    attention to one side (left or right), subjects could indicate "yes" or
    "no" responses without any overt movement, enabling gaze-independent
    communication.

    **Participants**

    - 18 healthy subjects (10 female)
    - Age range: 19-38 years (mean 27 years)
    - All right-handed
    - Normal or corrected-to-normal vision
    - Location: Otto-von-Guericke University Magdeburg, Germany

    **Recording Details**

    - Equipment: BrainAmp DC Amplifier (Brain Products GmbH)
    - Channels: 29 EEG + 2 EOG (horizontal and vertical)
    - Electrode positions: Standard 10-20 system
    - Reference: Right mastoid
    - Sampling rate: 250 Hz
    - Hardware filter: 0.1 Hz high-pass
    - Display: 24" TFT, 70 cm viewing distance

    **Experimental Procedure**

    - Binary communication task: attend left (red cross) for "no",
      attend right (green cross) for "yes"
    - 168 trials presented across 7 blocks of 24 trials (2 calibration blocks =
      48 trials + 5 online blocks = 120 trials), subjects respond by covert
      attention shift
    - Each trial: 10 visual stimuli presentations
    - Stimulus parameters tested:
        - Four symbol sizes: 0.45, 0.90, 1.36, 1.81 degrees visual angle
        - Five eccentricities: 4, 5.5, 7, 8.5, 10 degrees visual angle
    - Inter-stimulus interval: 600 ms (jittered by 0-250 ms; SOA = 850 ms + jitter)
    - Online accuracy: 88.5% (+/- 7.8%)

    **Event Codes**

    For P300 paradigm compatibility, events are named Target/NonTarget:

    - NonTarget (1): Left attention (no response)
    - Target (2): Right attention (yes response)

    **Data Organization**

    - 1 session per subject
    - 168 trials per subject (48 calibration + 120 online), each with 10 stimulus presentations
    - Trial duration: 16 seconds (4000 samples at 250 Hz)
    - Data stored in MAT format with fields:
        - bciexp.data: EEG data (channels x samples x trials)
        - bciexp.heog, bciexp.veog: EOG data
        - bciexp.intention: subject's intended response (yes/no)
        - subject: demographic information

    References
    ----------
    .. [1] Reichert, C., Tellez Ceja, I. F., Sweeney-Reed, C. M., Heinze, H.-J.,
           Hinrichs, H., & Dürschmid, S. (2020). Impact of Stimulus Features
           on the Performance of a Gaze-Independent Brain-Computer Interface
           Based on Covert Spatial Attention Shifts. Frontiers in Neuroscience,
           14, 591777. https://doi.org/10.3389/fnins.2020.591777

    Notes
    -----
    .. versionadded:: 1.3.0

    This dataset uses a covert spatial attention paradigm with N2pc ERP
    detection, which is different from traditional P300 or motor imagery
    paradigms. The paradigm is designed for gaze-independent BCI control,
    making it suitable for users who cannot control eye movements.

    See Also
    --------
    BNCI2015_009 : AMUSE auditory spatial P300 paradigm
    BNCI2015_010 : RSVP visual P300 paradigm

    Examples
    --------
    >>> from moabb.datasets import BNCI2020_002
    >>> dataset = BNCI2020_002()
    >>> dataset.subject_list
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=250.0,
            channel_types={"eeg": 30, "eog": 2},
            montage="extended 10-20",
            hardware="BrainAmp DC Amplifier",
            sensor_type="Ag/AgCl electrodes",
            reference="right mastoid",
            ground=None,
            software=None,
            filters="0.1 Hz highpass",
            sensors=[
                "C3",
                "C4",
                "CP1",
                "CP2",
                "Cz",
                "F3",
                "F4",
                "F7",
                "F8",
                "FC1",
                "FC2",
                "Fp1",
                "Fp2",
                "Fz",
                "HEOG",
                "IZ",
                "LMAST",
                "O10",
                "O9",
                "Oz",
                "P3",
                "P4",
                "P7",
                "P8",
                "PO3",
                "PO4",
                "PO7",
                "PO8",
                "Pz",
                "T7",
                "T8",
                "VEOG",
            ],
            line_freq=50.0,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True, eog_channels=2, eog_type=["horizontal", "vertical"]
            ),
            cap_manufacturer="Brain Products GmbH",
        ),
        participants=ParticipantMetadata(
            n_subjects=18,
            health_status="healthy",
            gender={"male": 8, "female": 10},
            age_mean=27.0,
            age_min=19.0,
            age_max=38.0,
            handedness=None,
            bci_experience=None,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="p300",
            task_type="covert_spatial_attention",
            events={"NonTarget": 1, "Target": 2},
            n_classes=2,
            class_labels=["NonTarget", "Target"],
            trial_duration=16.0,
            feedback_type="visual (yes/no text)",
            stimulus_type="colored crosses (green + and red x)",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="online",
            has_training_test_split=True,
            instructions="Respond to yes/no questions by shifting attention to green cross (yes) or red cross (no) while maintaining central gaze fixation",
            stimulus_presentation={
                "duration_ms": "250",
                "soa_ms": "850 (jittered by 0-250 ms)",
                "stimuli_per_trial": "10",
            },
        ),
        documentation=DocumentationMetadata(
            doi="10.3389/fnins.2020.591777",
            description="Gaze-independent brain-computer interface based on covert spatial attention shifts for binary (yes/no) communication",
            investigators=[
                "Christoph Reichert",
                "Igor Fabian Tellez Ceja",
                "Catherine M. Sweeney-Reed",
                "Hans-Jochen Heinze",
                "Hermann Hinrichs",
                "Stefan Dürschmid",
            ],
            institution="Leibniz Institute for Neurobiology",
            country="DE",
            data_url="http://bnci-horizon-2020.eu/database/data-sets",
            publication_year=2020,
            senior_author="Stefan Dürschmid",
            contact_info=["christoph.reichert@lin-magdeburg.de"],
            associated_paper_doi="10.3389/fnins.2020.591777",
            funding=[
                "German Ministry of Education and Research (BMBF) within the Research Campus STIMULATE under grant number 13GW0095D"
            ],
            institution_address="Magdeburg, Germany",
            institution_department="Department of Behavioral Neurology",
            ethics_approval=[
                "Ethics Committee of the Otto-von-Guericke University, Magdeburg"
            ],
            keywords=[
                "visual spatial attention",
                "brain-computer interface",
                "stimulus features",
                "N2pc",
                "canonical correlation analysis",
                "gaze-independent",
                "BCI",
            ],
            license="CC-BY-4.0",
            repository="BNCI Horizon",
        ),
        sessions_per_subject=1,
        runs_per_session=1,
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Attention"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw",
            preprocessing_applied=False,
            preprocessing_steps=[
                "re-referenced to average of left and right mastoid",
                "4th order zero-phase IIR Butterworth bandpass filter (1.0-12.5 Hz)",
                "resampled to 50 Hz",
                "epoched from stimulus onset to 750 ms after",
            ],
            highpass_hz=1.0,
            lowpass_hz=12.5,
            bandpass=[1.0, 12.5],
            filter_type="Butterworth IIR",
            filter_order=4,
            artifact_methods=None,
            re_reference="average of left and right mastoid",
            downsampled_to_hz=50.0,
            epoch_window=[0.0, 0.75],
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["Canonical Correlation Analysis (CCA)"],
            feature_extraction=["N2pc", "ERP", "Canonical difference waves"],
            frequency_bands=None,
            spatial_filters=["CCA spatial filters"],
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="leave-one-out cross-validation (LOOCV)",
            cv_folds=None,
            evaluation_type=["within_subject"],
        ),
        performance={
            "accuracy_percent": 88.5,
            "itr_bits_per_min": 3.02,
            "std_accuracy": 7.8,
            "min_accuracy": 70.8,
            "max_accuracy": 90.3,
        },
        bci_application=BCIApplicationMetadata(
            applications=["communication", "binary decision"],
            environment="laboratory",
            online_feedback=True,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="p300",
            n_targets=2,
            n_repetitions=10,
            isi_ms=600.0,
            soa_ms=850.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials=168,
            n_blocks=7,
            trials_context="7 blocks x 24 trials per block = 168 trials per subject (48 calibration + 120 online)",
        ),
        file_format="MAT",
        data_processed=False,
    )
    nemar_id = "nm000219"
    nemar_use_bids = True

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            subjects=list(range(1, 19)),
            sessions_per_subject=1,
            events={"NonTarget": 1, "Target": 2},
            code="BNCI2020-002",
            interval=[0, 16],  # 16 seconds per trial (4000 samples at 250 Hz)
            paradigm="p300",  # ERP-based paradigm for compatibility
            doi="10.3389/fnins.2020.591777",
            load_fn=_load_data_002_2020,
            base_url=BNCI_URL,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )
        if return_all_modalities:
            self.nemar_use_bids = False
