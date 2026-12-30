"""SSVEP MAMEM1 dataset."""

import json
import logging
import os
import os.path as osp
from pathlib import Path

import numpy as np
import pooch
from mne import create_info
from mne.channels import make_standard_montage
from mne.io import RawArray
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

from .base import BaseDataset
from .download import (
    fs_get_file_hash,
    fs_get_file_id,
    fs_get_file_list,
    fs_get_file_name,
    get_dataset_path,
)


log = logging.getLogger(__name__)

MAMEM_URL = "https://ndownloader.figshare.com/files/"

# Specific release
# MAMEM1_URL = 'https://ndownloader.figshare.com/articles/2068677/versions/6'
# MAMEM2_URL = 'https://ndownloader.figshare.com/articles/3153409/versions/4'
# MAMEM3_URL = 'https://ndownloader.figshare.com/articles/3413851/versions/3'

# Alternate Download Location
# MAMEM1_URL = "https://archive.physionet.org/physiobank/database/mssvepdb/dataset1/"
# MAMEM2_URL = "https://archive.physionet.org/physiobank/database/mssvepdb/dataset2/"
# MAMEM3_URL = "https://archive.physionet.org/physiobank/database/mssvepdb/dataset3/"


def mamem_event(eeg, dins, labels=None):
    """Convert DIN field into events.

    Code adapted from
    https://github.com/MAMEM/eeg-processing-toolbox
    """
    thres_split = 2000
    timestamps = dins[1, :]
    samples = dins[3, :]
    numDins = dins.shape[1]

    sampleA = samples[0]
    previous = timestamps[0]
    t_start, freqs = [], []
    s, c = 0, 0
    for i in range(1, numDins):
        current = timestamps[i]
        if (current - previous) > thres_split:
            sampleB = samples[i - 1]
            freqs.append(s // c)
            if (sampleB - sampleA) > 382:
                t_start.append(sampleA)
            sampleA = samples[i]
            s = 0
            c = 0
        else:
            s = s + (current - previous)
            c = c + 1
        previous = timestamps[i]
    sampleB = samples[i - 1]
    freqs.append(s // c)
    t_start.append(sampleA)
    freqs = np.array(freqs, dtype=int) * 2
    freqs = 1000 // freqs
    t_start = np.array(t_start)

    if labels is None:
        freqs_labels = {6: 1, 7: 2, 8: 3, 9: 4, 11: 5}
        for f, t in zip(freqs, t_start):
            eeg[-1, t] = freqs_labels[f]
    else:
        for f, t in zip(labels, t_start):
            eeg[-1, t] = f
    return eeg


class BaseMAMEM(BaseDataset):
    """Base class for MAMEM datasets."""

    def __init__(
        self,
        events,
        sessions_per_subject,
        code,
        doi,
        figshare_id,
        subjects=None,
        sessions=None,
    ):
        super().__init__(
            subjects=list(range(1, 12)),
            events=events,
            interval=[1, 4],
            paradigm="ssvep",
            sessions_per_subject=sessions_per_subject,
            code=code,
            doi=doi,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )
        self.figshare_id = figshare_id

    def _get_single_subject_data(self, subject):
        """Return data for a single subject."""
        fnames = self.data_path(subject)
        # ``data_path`` already populated the filelist cache; reuse it here.
        filelist = self._load_or_fetch_filelist(self._dataset_root())
        fsn = fs_get_file_name(filelist)
        sessions = {}

        for fpath in fnames:
            fnamed = fsn[osp.basename(fpath)]
            if fnamed[4] == "x":
                continue
            session_name = "0"
            if self.code == "MAMEM3":
                repetition = len(fnamed) - 10
                run_name = str((ord(fnamed[4]) - 97) * 2 + repetition)
            else:
                run_name = str(ord(fnamed[4]) - 97)

            if self.code == "MAMEM3":
                m = loadmat(fpath)
                ch_names = [e[0] for e in m["info"][0, 0][9][0]]
                sfreq = 128
                montage = make_standard_montage("colin27_1020")
                eeg = m["eeg"][:-1] * 1e-6
                stim = np.expand_dims(np.round(m["eeg"][-1], 0).astype(int), 0)
                eeg = np.concatenate([eeg, stim], axis=0)
            else:
                m = loadmat(fpath, squeeze_me=True)
                ch_names = [f"E{i + 1}" for i in range(0, 256)]
                ch_names.append("stim")
                sfreq = 250
                if self.code == "MAMEM2":
                    labels = m["labels"]
                else:
                    labels = None
                eeg = mamem_event(m["eeg"] * 1e-6, m["DIN_1"], labels=labels)
                montage = make_standard_montage("GSN-HydroCel-256")
            ch_types = ["eeg"] * (len(ch_names) - 1) + ["stim"]
            info = create_info(ch_names, sfreq, ch_types)
            raw = RawArray(eeg, info, verbose=False)
            raw.set_montage(montage)
            if session_name not in sessions.keys():
                sessions[session_name] = {}
            if len(sessions[session_name]) == 0:
                sessions[session_name] = {run_name: raw}
            else:
                sessions[session_name][run_name] = raw
        return sessions

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        sub = f"{subject:02d}"
        path = self._dataset_root(path=path)

        filelist = self._load_or_fetch_filelist(path, force_update=force_update)
        reg = fs_get_file_hash(filelist)
        fsn = fs_get_file_id(filelist)
        gb = pooch.create(path=path, base_url=MAMEM_URL, registry=reg)

        spath = []
        for f in fsn.keys():
            if f[2:4] == sub:
                local_file = Path(path) / fsn[f]
                if force_update and local_file.is_file():
                    local_file.unlink()
                spath.append(gb.fetch(fsn[f]))
        return spath

    def _dataset_root(self, *, path=None):
        sign = self.code.split("-")[0]
        return osp.join(get_dataset_path(sign, path), f"MNE-{sign.lower()}-data")

    def _filelist_cache_path(self, path):
        return osp.join(path, f"figshare_filelist_{self.figshare_id}.json")

    def _load_or_fetch_filelist(self, path, *, force_update=False):
        """Disk-cached Figshare filelist; never re-pings once cached."""
        cache_path = self._filelist_cache_path(path)
        if not force_update:
            try:
                with open(cache_path, "r") as f:
                    return json.load(f)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as err:
                log.warning(
                    "Refetching unreadable filelist cache %s: %s", cache_path, err
                )
        filelist = fs_get_file_list(self.figshare_id)
        os.makedirs(path, exist_ok=True)
        try:
            with open(cache_path, "w") as f:
                json.dump(filelist, f)
        except OSError as err:
            log.warning("Could not persist filelist cache %s: %s", cache_path, err)
        return filelist


class MAMEM1(BaseMAMEM):
    """SSVEP MAMEM 1 dataset.

    Dataset from [1]_.

    EEG signals with 256 channels captured from 11 subjects executing a
    SSVEP-based experimental protocol. Five different frequencies
    (6.66, 7.50, 8.57, 10.00 and 12.00 Hz) have been used for the visual
    stimulation,and the EGI 300 Geodesic EEG System, using a
    stimulation, HydroCel Geodesic Sensor Net (HCGSN) and a sampling rate of
    250 Hz has been used for capturing the signals.

    Check the technical report [2]_ for more detail.
    From [1]_, subjects were exposed to non-overlapping flickering lights from five
    magenta boxes with frequencies [6.66Hz, 7.5Hz, 8.57Hz 10Hz and 12Hz].
    256 channel EEG recordings were captured.

    Each session of the experimental procedure consisted of the following:

    1. 100 seconds of rest.
    2. An adaptation period in which the subject is exposed to eight
       5 second windows of flickering from a magenta box. Each flickering
       window is of a single isolated frequency, randomly chosen from the
       above set, specified in the FREQUENCIES1.txt file under
       'adaptation'. The individual flickering windows are separated by 5
       seconds of rest.
    3. 30 seconds of rest.
    4. For each of the frequencies from the above set in ascending order,
       also specified in FREQUENCIES1.txt under 'main trials':

       1. Three 5 second windows of flickering at the chosen frequency,
           separated by 5 seconds of rest.
       2. 30 seconds of rest.

    This gives a total of 15 flickering windows, or 23 including the
    adaptation period.

    The order of chosen frequencies is the same for each session, although
    there are small-moderate variations in the actual frequencies of each
    individual window. The .freq annotations list the different frequencies at
    a higher level of precision.

    **Note**: Each 'session' in experiment 1 includes an adaptation period, unlike
    experiment 2 and 3 where each subject undergoes only one adaptation period
    before their first 'session'.

    From [3]_:

    **Eligible signals**: The EEG signal is sensitive to external factors that have
    to do with the environment or the configuration of the acquisition setup
    The research stuff was responsible for the elimination of trials that were
    considered faulty. As a result the following sessions were noted and
    excluded from further analysis:
    1. S003, during session 4 the stimulation program crashed
    2. S004, during session 2 the stimulation program crashed, and
    3. S008, during session 4 the Stim Tracker was detuned.
    Furthermore, we must also note that subject S001 participated in 3 sessions
    and subjects S003 and S004 participated in 4 sessions, compared to all
    other subjects that participated in 5 sessions (NB: in fact, there is only
    3 sessions for subjects 1, 3 and 8, and 4 sessions for subject 4 available
    to download). As a result, the utilized dataset consists of 1104 trials of
    5 seconds each.

    **Flickering frequencies**: Usually the refresh rate for an LCD Screen is 60 Hz
    creating a restriction to the number of frequencies that can be selected.
    Specifically, only the frequencies that when divided with the refresh rate
    of the screen result in an integer quotient could be selected. As a result,
    the frequendies that could be obtained were the following: 30.00. 20.00,
    15.00, 1200, 10.00, 857. 7.50 and 6.66 Hz. In addition, it is also
    important to avoid using frequencies that are multiples of another
    frequency, for example making the choice to use 10.00Hz prohibits the use
    of 20.00 and 30.00 Mhz. With the previously described limitations in mind,
    the selected frequencies for the experiment were: 12.00, 10.00, 8.57, 7.50
    and 6.66 Hz.

    **Stimuli Layout**: In an effort to keep the experimental process as simple as
    possible, we used only one flickering box instead of more common choices,
    such as 4 or 5 boxes flickering simultaneously The fact that the subject
    could focus on one stimulus without having the distraction of other
    flickering sources allowed us to minimize the noise of our signals and
    verify the appropriateness of our acquisition setup Nevertheless, having
    concluded the optimal configuration for analyzing the EEG signals, the
    experiment will be repeated with more concurrent visual stimulus.

    **Trial duration**: The duration of each trial was set to 5 seconds, as this
    time was considered adequate to allow the occipital part of the bran to
    mimic the stimulation frequency and still be small enough for making a
    selection in the context

    The arXiv report and the PhysioNet record do not state the recording
    reference. EGI HydroCel Geodesic Sensor Nets record against the vertex
    electrode (Cz), which is not among the 256 channels; MAMEM2 uses the same
    system.

    References
    ----------
    .. [1] Oikonomou, V. P., Liaros, G., Georgiadis, K., Chatzilari, E., Adam, K.,
           Nikolopoulos, S., & Kompatsiaris, I. (2016). Comparative evaluation of
           state-of-the-art algorithms for SSVEP-based BCIs. arXiv preprint
           arXiv:1602.00904.
    .. [2] MAMEM Steady State Visually Evoked Potential EEG Database
           `<https://archive.physionet.org/physiobank/database/mssvepdb/>`_
    .. [3] S. Nikolopoulos, 2016, DataAcquisitionDetails.pdf
           `<https://figshare.com/articles/dataset/MAMEM_EEG_SSVEP_Dataset_I_256_channels_11_subjects_5_frequencies_/2068677?file=3793738>`_
    """

    nemar_id = "nm000119"
    nemar_seed_cache = True
    nemar_use_bids = True
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=250.0,
            channel_types={"eeg": 256},
            montage="GSN-HydroCel-256",
            hardware="EGI 300 Geodesic EEG System (GES 300)",
            sensor_type=None,
            reference="Cz",
            software=None,
            filters=None,
            sensors=[
                "E1",
                "E10",
                "E100",
                "E101",
                "E102",
                "E103",
                "E104",
                "E105",
                "E106",
                "E107",
                "E108",
                "E109",
                "E11",
                "E110",
                "E111",
                "E112",
                "E113",
                "E114",
                "E115",
                "E116",
                "E117",
                "E118",
                "E119",
                "E12",
                "E120",
                "E121",
                "E122",
                "E123",
                "E124",
                "E125",
                "E126",
                "E127",
                "E128",
                "E129",
                "E13",
                "E130",
                "E131",
                "E132",
                "E133",
                "E134",
                "E135",
                "E136",
                "E137",
                "E138",
                "E139",
                "E14",
                "E140",
                "E141",
                "E142",
                "E143",
                "E144",
                "E145",
                "E146",
                "E147",
                "E148",
                "E149",
                "E15",
                "E150",
                "E151",
                "E152",
                "E153",
                "E154",
                "E155",
                "E156",
                "E157",
                "E158",
                "E159",
                "E16",
                "E160",
                "E161",
                "E162",
                "E163",
                "E164",
                "E165",
                "E166",
                "E167",
                "E168",
                "E169",
                "E17",
                "E170",
                "E171",
                "E172",
                "E173",
                "E174",
                "E175",
                "E176",
                "E177",
                "E178",
                "E179",
                "E18",
                "E180",
                "E181",
                "E182",
                "E183",
                "E184",
                "E185",
                "E186",
                "E187",
                "E188",
                "E189",
                "E19",
                "E190",
                "E191",
                "E192",
                "E193",
                "E194",
                "E195",
                "E196",
                "E197",
                "E198",
                "E199",
                "E2",
                "E20",
                "E200",
                "E201",
                "E202",
                "E203",
                "E204",
                "E205",
                "E206",
                "E207",
                "E208",
                "E209",
                "E21",
                "E210",
                "E211",
                "E212",
                "E213",
                "E214",
                "E215",
                "E216",
                "E217",
                "E218",
                "E219",
                "E22",
                "E220",
                "E221",
                "E222",
                "E223",
                "E224",
                "E225",
                "E226",
                "E227",
                "E228",
                "E229",
                "E23",
                "E230",
                "E231",
                "E232",
                "E233",
                "E234",
                "E235",
                "E236",
                "E237",
                "E238",
                "E239",
                "E24",
                "E240",
                "E241",
                "E242",
                "E243",
                "E244",
                "E245",
                "E246",
                "E247",
                "E248",
                "E249",
                "E25",
                "E250",
                "E251",
                "E252",
                "E253",
                "E254",
                "E255",
                "E256",
                "E26",
                "E27",
                "E28",
                "E29",
                "E3",
                "E30",
                "E31",
                "E32",
                "E33",
                "E34",
                "E35",
                "E36",
                "E37",
                "E38",
                "E39",
                "E4",
                "E40",
                "E41",
                "E42",
                "E43",
                "E44",
                "E45",
                "E46",
                "E47",
                "E48",
                "E49",
                "E5",
                "E50",
                "E51",
                "E52",
                "E53",
                "E54",
                "E55",
                "E56",
                "E57",
                "E58",
                "E59",
                "E6",
                "E60",
                "E61",
                "E62",
                "E63",
                "E64",
                "E65",
                "E66",
                "E67",
                "E68",
                "E69",
                "E7",
                "E70",
                "E71",
                "E72",
                "E73",
                "E74",
                "E75",
                "E76",
                "E77",
                "E78",
                "E79",
                "E8",
                "E80",
                "E81",
                "E82",
                "E83",
                "E84",
                "E85",
                "E86",
                "E87",
                "E88",
                "E89",
                "E9",
                "E90",
                "E91",
                "E92",
                "E93",
                "E94",
                "E95",
                "E96",
                "E97",
                "E98",
                "E99",
            ],
            line_freq=50.0,
            impedance_threshold_kohm=80.0,
            cap_manufacturer="EGI",
            cap_model="HydroCel Geodesic Sensor Net (HCGSN)",
            auxiliary_channels=AuxiliaryChannelsMetadata(has_eog=False, has_emg=False),
        ),
        participants=ParticipantMetadata(
            n_subjects=11,
            health_status="healthy",
            gender={"male": 8, "female": 3},
            age_min=24,
            age_max=39,
            age_mean=30.4,
            age_std=5.2,
            ages=[24, 37, 39, 31, 27, 28, 26, 31, 29, 37, 25],
            sexes=[
                "male",
                "male",
                "male",
                "male",
                "female",
                "female",
                "male",
                "female",
                "male",
                "male",
                "male",
            ],
            handedness={"right": 8, "left": 3},
            handedness_list=[
                "right",
                "right",
                "right",
                "right",
                "left",
                "right",
                "right",
                "right",
                "right",
                "left",
                "left",
            ],
            clinical_population=None,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="ssvep",
            n_classes=5,
            class_labels=["6.66", "7.50", "8.57", "10.00", "12.00"],
            events={"6.66": 1, "7.50": 2, "8.57": 3, "10.00": 4, "12.00": 5},
            trial_duration=5.0,
            study_design="Subjects focus attention on a single violet box flickering at different frequencies (6.66, 7.50, 8.57, 10.00, 12.00 Hz) presented sequentially. Each frequency is presented for 5 seconds (trial) followed by 5 seconds rest, repeated 3 times per frequency, with 30 seconds rest between different frequencies.",
            stimulus_type="flickering box",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
            feedback_type="none",
            instructions="Subjects were instructed to focus attention on the flickering box, limit movements, and avoid swallowing or blinking during visual stimulation",
            stimulus_presentation={
                "SoftwareName": "Microsoft Visual Studio 2010 with OpenGL",
                "monitor": "22 inch LCD monitor",
                "refresh_rate": "60 Hz",
                "resolution": "1680x1080 pixels",
            },
        ),
        documentation=DocumentationMetadata(
            doi="10.6084/m9.figshare.2068677.v1",
            description="Comparative evaluation of state-of-the-art algorithms for SSVEP-based BCIs",
            investigators=[
                "Vangelis P. Oikonomou",
                "Georgios Liaros",
                "Kostantinos Georgiadis",
                "Elisavet Chatzilari",
                "Katerina Adam",
                "Spiros Nikolopoulos",
                "Ioannis Kompatsiaris",
            ],
            institution="Centre for Research and Technology Hellas (CERTH)",
            country="GR",
            repository="Figshare",
            data_url="https://dx.doi.org/10.6084/m9.figshare.2068677.v1",
            license="CC-BY-4.0",
            publication_year=2016,
            senior_author="Ioannis Kompatsiaris",
            associated_paper_doi="10.48550/arXiv.1602.00904",
            funding=["H2020-ICT-2014-644780"],
            ethics_approval=[
                "Centre for Research and Technology Hellas ethics committee, dated 3/7/2015, grant H2020-ICT-2014-644780"
            ],
            keywords=[
                "SSVEP",
                "BCI",
                "EEG",
                "brain-computer interface",
                "comparative evaluation",
                "state-of-the-art algorithms",
            ],
        ),
        sessions_per_subject=1,
        runs_per_session=5,
        sessions=None,
        data_processed=False,
        file_format="MATLAB .mat",
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Perception"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=[
                "LDA",
                "SVM",
                "Random Forest",
                "kNN",
                "Naive Bayes",
                "CCA",
                "AdaBoost",
                "Decision Trees",
            ],
            feature_extraction=[
                "Periodogram",
                "Welch Spectrum",
                "Goertzel algorithm",
                "Yule-AR Spectrum",
                "FFT",
                "PSD",
                "Discrete Wavelet Transform",
            ],
            spatial_filters=["CAR", "CSP", "Minimum Energy"],
            frequency_bands={"analyzed_range": [5.0, 48.0]},
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="leave-one-subject-out", evaluation_type=["cross_subject"]
        ),
        performance={
            "default_accuracy_percent": 72.47,
            "optimal_accuracy_percent": 79.47,
        },
        bci_application=BCIApplicationMetadata(
            applications=["communication"],
            environment="laboratory",
            online_feedback=False,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="ssvep",
            stimulus_frequencies_hz=[6.66, 7.50, 8.57, 10.00, 12.00],
            n_targets=5,
            n_repetitions=3,
        ),
        data_structure=DataStructureMetadata(
            n_trials="69, 92 or 115 per subject (3-5 runs x 23 trials)",
            trials_context="Total 1104 trials across all subjects. Each session includes 23 trials (8 adaptation + 15 main). S001: 3 sessions, S003 and S004: 4 sessions, others: 5 sessions. Some sessions excluded due to technical issues. The loader exposes each released session file (T0NN[a-e]) as one run of a single session; runs_per_session=5 is the maximum (3 runs for S001, S003 and S008, 4 for S004).",
        ),
        abstract="Brain-computer interfaces (BCIs) have been gaining momentum in making human-computer interaction more natural, especially for people with neuro-muscular disabilities. This report focuses on SSVEP-based BCIs and performs a comparative evaluation of the most promising algorithms. A dataset of 256-channel EEG signals from 11 subjects is provided, along with a processing toolbox for reproducing results and supporting further experimentation.",
        methodology="Empirical approach where each signal processing parameter (filtering, artifact removal, feature extraction, feature selection, classification) is studied independently by keeping all other parameters fixed. Leave-one-subject-out cross-validation used to evaluate system without subject-specific training. Multiple algorithms compared for each processing stage to obtain state-of-the-art baseline.",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            events={"6.66": 1, "7.50": 2, "8.57": 3, "10.00": 4, "12.00": 5},
            sessions_per_subject=1,
            # 5 runs per sessions, except 3 for S001, S003, S008, 4 for S004
            code="MAMEM1",
            doi="10.6084/m9.figshare.2068677.v1",
            figshare_id=2068677,
            subjects=subjects,
            sessions=sessions,
        )


class MAMEM2(BaseMAMEM):
    """SSVEP MAMEM 2 dataset.

    Dataset from [1]_. Data acquisition details are documented in [3]_.

    EEG signals with 256 channels captured from 11 subjects executing a
    SSVEP-based experimental protocol. Five different frequencies
    (6.66, 7.50, 8.57, 10.00 and 12.00 Hz) have been used for the visual
    stimulation,and the EGI 300 Geodesic EEG System, using a
    stimulation, HydroCel Geodesic Sensor Net (HCGSN) and a sampling rate of
    250 Hz has been used for capturing the signals.

    Subjects were exposed to flickering lights from five violet boxes with
    frequencies [6.66Hz, 7.5Hz, 8.57Hz, 10Hz, and 12Hz] simultaneously. Prior
    to and during each flicking window, one of the boxes is marked by a yellow
    arrow indicating the box to be focused on by the subject. 256 channel EEG
    recordings were captured.

    From [2]_, each subject underwent a single adaptation period before the first of
    their 5 sessions (unlike experiment 1 in which each session began with its own
    adaptation period). In the adaptation period, the subject is exposed to ten
    5-second flickering windows from the five boxes simultaneously, with the
    target frequencies specified in the FREQUENCIES2.txt file under
    'adaptation'. The flickering windows are separated by 5 seconds of rest,
    and the 100s adaptation period precedes the first session by 30 seconds.

    Each session consisted of the following:
    For the series of frequencies specified in the FREQUENCIES2.txt file under
    'sessions':
    A 5 second window with all boxes flickering and the subject focusing
    on the specified frequency's marked box, followed by 5 seconds of rest.
    This gives a total of 25 flickering windows for each session (not
    including the first adaptation period). Five minutes of rest before
    the next session (not including the 5th session).

    The order of chosen frequencies is the same for each session, although
    there are small-moderate variations in the actual frequencies of each
    individual window.
    **Note**: Each 'session' in experiment 1 includes an adaptation period,
    unlike experiment 2 and 3 where each subject undergoes only one adaptation
    period before their first 'session'.

    **Waveforms and Annotations**
    File names are in the form T0NNn, where NN is the subject number and n is
    a - e for the session letter or x for the adaptation period. Each session
    lasts in the order of several minutes and is sampled at 250Hz. Each session
    and adaptation period has the following files:
    A waveform file of the EEG signals (.dat) along with its header file
    (.hea). If the channel corresponds to an international 10-20 channel then
    it is labeled as such. Otherwise, it is just labeled 'EEG'. An annotation
    file (.flash) containing the locations of each individual flash. An
    annotation file (.win) containing the locations of the beginning and end
    of each 5 second flickering window. The annotations are labeled as '(' for
    start and ')' for stop, along with auxiliary strings indicating the focal
    frequency of the flashing windows.

    The FREQUENCIES2.txt file indicates the approximate marked frequencies of
    the flickering windows, equal for each session, adaptation, and subject.
    These values are equal to those contained in the .win annotations.

    **Observed  artifacts:**
    During the  stimulus  presentation  to  subject  S007  the  research stuff
    noted that the subject had a tendency to eye blink. As a result the
    interference, in matters of artifacts, on the recorded signal is expected
    to be high.

    References
    ----------
    .. [1] Oikonomou, V. P., Liaros, G., Georgiadis, K., Chatzilari, E., Adam, K.,
           Nikolopoulos, S., & Kompatsiaris, I. (2016). Comparative evaluation of
           state-of-the-art algorithms for SSVEP-based BCIs. arXiv preprint
           arXiv:1602.00904.
    .. [2] MAMEM Steady State Visually Evoked Potential EEG Database
           `<https://archive.physionet.org/physiobank/database/mssvepdb/>`_
    .. [3] S. Nikolopoulos, 2016, DataAcquisitionDetails.pdf
           `<https://figshare.com/articles/dataset/MAMEM_EEG_SSVEP_Dataset_II_256_channels_11_subjects_5_frequencies_presented_simultaneously_/3153409?file=4911931>`_
    """

    nemar_id = "nm000120"
    nemar_seed_cache = True
    nemar_use_bids = True
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=250.0,
            channel_types={"eeg": 256},
            montage="GSN-HydroCel-256",
            hardware="EGI 300 Geodesic EEG System (GES 300)",
            sensor_type=None,
            reference="Cz",
            software=None,
            filters=None,
            sensors=[
                "E1",
                "E10",
                "E100",
                "E101",
                "E102",
                "E103",
                "E104",
                "E105",
                "E106",
                "E107",
                "E108",
                "E109",
                "E11",
                "E110",
                "E111",
                "E112",
                "E113",
                "E114",
                "E115",
                "E116",
                "E117",
                "E118",
                "E119",
                "E12",
                "E120",
                "E121",
                "E122",
                "E123",
                "E124",
                "E125",
                "E126",
                "E127",
                "E128",
                "E129",
                "E13",
                "E130",
                "E131",
                "E132",
                "E133",
                "E134",
                "E135",
                "E136",
                "E137",
                "E138",
                "E139",
                "E14",
                "E140",
                "E141",
                "E142",
                "E143",
                "E144",
                "E145",
                "E146",
                "E147",
                "E148",
                "E149",
                "E15",
                "E150",
                "E151",
                "E152",
                "E153",
                "E154",
                "E155",
                "E156",
                "E157",
                "E158",
                "E159",
                "E16",
                "E160",
                "E161",
                "E162",
                "E163",
                "E164",
                "E165",
                "E166",
                "E167",
                "E168",
                "E169",
                "E17",
                "E170",
                "E171",
                "E172",
                "E173",
                "E174",
                "E175",
                "E176",
                "E177",
                "E178",
                "E179",
                "E18",
                "E180",
                "E181",
                "E182",
                "E183",
                "E184",
                "E185",
                "E186",
                "E187",
                "E188",
                "E189",
                "E19",
                "E190",
                "E191",
                "E192",
                "E193",
                "E194",
                "E195",
                "E196",
                "E197",
                "E198",
                "E199",
                "E2",
                "E20",
                "E200",
                "E201",
                "E202",
                "E203",
                "E204",
                "E205",
                "E206",
                "E207",
                "E208",
                "E209",
                "E21",
                "E210",
                "E211",
                "E212",
                "E213",
                "E214",
                "E215",
                "E216",
                "E217",
                "E218",
                "E219",
                "E22",
                "E220",
                "E221",
                "E222",
                "E223",
                "E224",
                "E225",
                "E226",
                "E227",
                "E228",
                "E229",
                "E23",
                "E230",
                "E231",
                "E232",
                "E233",
                "E234",
                "E235",
                "E236",
                "E237",
                "E238",
                "E239",
                "E24",
                "E240",
                "E241",
                "E242",
                "E243",
                "E244",
                "E245",
                "E246",
                "E247",
                "E248",
                "E249",
                "E25",
                "E250",
                "E251",
                "E252",
                "E253",
                "E254",
                "E255",
                "E256",
                "E26",
                "E27",
                "E28",
                "E29",
                "E3",
                "E30",
                "E31",
                "E32",
                "E33",
                "E34",
                "E35",
                "E36",
                "E37",
                "E38",
                "E39",
                "E4",
                "E40",
                "E41",
                "E42",
                "E43",
                "E44",
                "E45",
                "E46",
                "E47",
                "E48",
                "E49",
                "E5",
                "E50",
                "E51",
                "E52",
                "E53",
                "E54",
                "E55",
                "E56",
                "E57",
                "E58",
                "E59",
                "E6",
                "E60",
                "E61",
                "E62",
                "E63",
                "E64",
                "E65",
                "E66",
                "E67",
                "E68",
                "E69",
                "E7",
                "E70",
                "E71",
                "E72",
                "E73",
                "E74",
                "E75",
                "E76",
                "E77",
                "E78",
                "E79",
                "E8",
                "E80",
                "E81",
                "E82",
                "E83",
                "E84",
                "E85",
                "E86",
                "E87",
                "E88",
                "E89",
                "E9",
                "E90",
                "E91",
                "E92",
                "E93",
                "E94",
                "E95",
                "E96",
                "E97",
                "E98",
                "E99",
            ],
            line_freq=50.0,
            impedance_threshold_kohm=80.0,
            cap_manufacturer="EGI",
            cap_model="HydroCel Geodesic Sensor Net (HCGSN)",
            electrode_type=None,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=None, eog_type=None, has_emg=False, other_physiological=None
            ),
        ),
        participants=ParticipantMetadata(
            n_subjects=11,
            health_status="healthy",
            gender={"male": 8, "female": 3},
            age_min=24,
            age_max=39,
            age_mean=30.4,
            age_std=5.2,
            ages=[24, 37, 39, 31, 27, 28, 26, 31, 29, 37, 25],
            sexes=[
                "male",
                "male",
                "male",
                "male",
                "female",
                "female",
                "male",
                "female",
                "male",
                "male",
                "male",
            ],
            handedness={"right": 8, "left": 3},
            handedness_list=[
                "right",
                "right",
                "right",
                "right",
                "left",
                "right",
                "right",
                "right",
                "right",
                "left",
                "left",
            ],
            clinical_population=None,
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events={"6.66": 1, "7.50": 2, "8.57": 3, "10.00": 4, "12.00": 5},
            paradigm="ssvep",
            n_classes=5,
            class_labels=["6.66", "7.50", "8.57", "10.00", "12.00"],
            trial_duration=5.0,
            study_design="Subjects focus attention on visual stimuli flickering at different frequencies (6.66, 7.50, 8.57, 10.00, 12.00 Hz) to select commands. Each stimulus presented for 5 seconds followed by 5 seconds rest.",
            stimulus_type="flickering box",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            mode="offline",
            feedback_type="none",
            synchronicity="synchronous",
            stimulus_presentation={
                "SoftwareName": "Microsoft Visual Studio 2010 with OpenGL",
                "device": "22 inch LCD monitor",
                "refresh_rate": "60 Hz",
                "resolution": "1680x1080",
            },
        ),
        documentation=DocumentationMetadata(
            senior_author="Ioannis Kompatsiaris",
            doi="10.48550/arXiv.1602.00904",
            repository="Figshare",
            data_url="https://figshare.com/articles/dataset/3153409",
            license="CC-BY-4.0",
            investigators=[
                "Vangelis P. Oikonomou",
                "Georgios Liaros",
                "Kostantinos Georgiadis",
                "Elisavet Chatzilari",
                "Katerina Adam",
                "Spiros Nikolopoulos",
                "Ioannis Kompatsiaris",
            ],
            institution="Centre for Research and Technology Hellas (CERTH)",
            country="GR",
            publication_year=2016,
            associated_paper_doi="10.48550/arXiv.1602.00904",
            funding=["H2020-ICT-2014-644780"],
            ethics_approval=[
                "Approved by ethics committee of Centre for Research and Technology Hellas, date 3/7/2015, grant H2020-ICT-2014-644780"
            ],
            keywords=[
                "SSVEP",
                "BCI",
                "brain-computer interface",
                "EEG",
                "visual evoked potentials",
                "signal processing",
                "feature extraction",
                "classification",
            ],
        ),
        sessions_per_subject=1,
        runs_per_session=5,
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Research"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=[
                "LDA",
                "SVM",
                "Random Forest",
                "kNN",
                "Naive Bayes",
                "AdaBoost",
                "Decision Trees",
                "CCA",
            ],
            feature_extraction=[
                "PWelch",
                "Periodogram",
                "FFT",
                "Goertzel",
                "PYULEAR (Yule-AR)",
                "STFT",
                "DWT",
                "PSD",
                "Wavelet",
                "Spectrogram",
            ],
            spatial_filters=["CAR", "CSP", "Minimum Energy"],
            frequency_bands={"analyzed_range": [5.0, 48.0]},
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="leave-one-subject-out", evaluation_type=["cross_subject"]
        ),
        performance=None,
        bci_application=BCIApplicationMetadata(
            applications=["command_selection"],
            environment="laboratory",
            online_feedback=False,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="ssvep",
            stimulus_frequencies_hz=[6.66, 7.50, 8.57, 10.00, 12.00],
            n_targets=5,
            n_repetitions=3,
        ),
        data_structure=DataStructureMetadata(
            n_trials=None,
            n_trials_per_class=None,
            trials_context="Per the class docstring (experiment 2): 25 flickering windows of 5 s per session (5 per frequency), 5 sessions per subject, one adaptation period before the first session. Released as five files T0NN[a-e] per subject that the loader exposes as 5 runs of one session; the adaptation file (T0NNx) is skipped. The previous n_trials=1104 was copied from MAMEM1 and did not describe this experiment.",
        ),
        abstract="Brain-computer interfaces (BCIs) have been gaining momentum in making human-computer interaction more natural, especially for people with neuro-muscular disabilities. This study focuses on SSVEP-based BCIs and performs a comparative evaluation of state-of-the-art algorithms for filtering, artifact removal, feature extraction, feature selection and classification. Dataset consists of 256-channel EEG signals from 11 subjects with 5 flickering frequencies (6.66, 7.50, 8.57, 10.00, 12.00 Hz).",
        methodology="Leave-one-subject-out cross-validation was used to evaluate a general-purpose BCI system without subject-specific training. Systematic comparison of algorithms across all signal processing stages: (1) Signal filtering: FIR vs IIR filters; (2) Artifact removal: AMUSE vs FastICA; (3) Feature extraction: PWelch, Periodogram, PYULEAR, DWT, STFT, Goertzel; (4) Feature selection: entropy-based methods and PCA/SVD; (5) Classification: SVM, LDA, KNN, Naive Bayes, Random Forest, AdaBoost. Optimal configuration achieved 74.42% mean accuracy using IIR-Elliptic filter, AMUSE artifact removal, PWelch feature extraction with nfft=512, segment length=350, overlap=0.75, and channel-138.",
        data_processed=False,
        file_format="MAT",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            events={"6.66": 1, "7.50": 2, "8.57": 3, "10.00": 4, "12.00": 5},
            sessions_per_subject=1,
            code="MAMEM2",
            doi="10.48550/arXiv.1602.00904",
            figshare_id=3153409,
            subjects=subjects,
            sessions=sessions,
        )


class MAMEM3(BaseMAMEM):
    """SSVEP MAMEM 3 dataset.

    Dataset from [1]_. Data acquisition details are documented in [3]_.

    EEG signals with 14 channels captured from 11 subjects executing a
    SSVEP-based experimental protocol. Five different frequencies
    (6.66, 7.50, 8.57, 10.00 and 12.00 Hz) have been used for the visual
    stimulation, and the Emotiv EPOC, using 14 wireless channels has been used
    for capturing the signals.

    Subjects were exposed to flickering lights from five magenta boxes with
    frequencies [6.66Hz, 7.5Hz, 8.57Hz, 10Hz and 12Hz] simultaneously. Prior
    to and during each flicking window, one of the boxes is marked by a yellow
    arrow indicating the box to be focused on by the subject. The Emotiv EPOC
    14 channel wireless EEG headset was used to capture the subjects' signals.

    Each subject underwent a single adaptation period before the first of their
    5 sessions (unlike experiment 1 in which each session began with its own
    adaptation period). In the adaptation period, the subject is exposed to ten
    5-second flickering windows from the five boxes simultaneously, with the
    target frequencies specified in the FREQUENCIES3.txt file under
    'adaptation'. The flickering windows are separated by 5 seconds of rest,
    and the 100s adaptation period precedes the first session by 30 seconds.

    Each session consisted of the following:
    For the series of frequencies specified in the FREQUENCIES3.txt file under
    'sessions':
    A 5 second window with all boxes flickering and the subject focusing on
    the specified frequency's marked box, followed by 5 seconds of rest.
    Between the 12th and 13th flickering window, there is a 30s resting
    period. This gives a total of 25 flickering windows for each session
    (not including the first adaptation period). Five minutes of rest
    before the next session (not including the 5th session).

    The order of chosen frequencies is the same for each session, although
    there are small-moderate variations in the actual frequencies of each
    individual window.

    **Note**: Each 'session' in experiment 1 includes an adaptation period, unlike
    experiment 2 and 3 where each subject undergoes only one adaptation period
    before their first 'session' [2]_.

    **Waveforms and Annotations**
    File names are in the form U0NNn, where NN is the subject number and n is
    a - e for the session letter or x for the adaptation period. In addition,
    session file names end with either i or ii, corresponding to the first 12
    or second 13 windows of the session respectively. Each session lasts in the
    order of several minutes and is sampled at 128Hz.
    Each session half and adaptation period has the following files:
    A waveform file of the EEG signals (.dat) along with its header file
    (.hea). An annotation file (.win) containing the locations of the beginning
    and end of each 5 second flickering window. The annotations are labeled as
    '(' for start and ')' for stop, along with auxiliary strings indicating the
    focal frequency of the flashing windows.

    The FREQUENCIES3.txt file indicates the approximate marked frequencies of
    the flickering windows, equal for each session, adaptation, and subject.
    These values are equal to those contained in the .win annotations.

    **Trial  manipulation**:
    The  trial  initiation  is  defined by  an  event  code  (32779)  and  the
    end by another (32780). There are five different labels that indicate the
    box subjects were instructed to focus  on  (1, 2, 3, 4 and 5) and
    correspond to frequencies 12.00, 10.00, 8.57, 7.50 and 6.66 Hz respectively.
    5 3 2 1 4 5 2 1 4 3 is the trial sequence for the adaptation and
    4 2 3 5 1 2 5 4 2 3 1 5 4 3 2 4 1 2 5 3 4 1 3 1 3 is the sequence for each
    session.

    **Observed  artifacts**:
    During  the  stimulus  presentation to  subject  S007  the  research staff
    noted that the subject had a tendency to eye blink. As a result the
    interference, in matters of artifacts, on the recorded signal is expected
    to be high.

    The PhysioNet record states no reference. The Emotiv EPOC has 14 channels
    "plus CMS/DRL references, P3/P4 locations" (Emotiv EPOC technical
    specifications), fixed by the headset.

    References
    ----------
    .. [1] Oikonomou, V. P., Liaros, G., Georgiadis, K., Chatzilari, E., Adam, K.,
           Nikolopoulos, S., & Kompatsiaris, I. (2016). Comparative evaluation of
           state-of-the-art algorithms for SSVEP-based BCIs. arXiv preprint
           arXiv:1602.00904.
    .. [2] MAMEM Steady State Visually Evoked Potential EEG Database
           `<https://archive.physionet.org/physiobank/database/mssvepdb/>`_
    .. [3] S. Nikolopoulos, 2016, DataAcquisitionDetails.pdf
           `<https://figshare.com/articles/dataset/MAMEM_EEG_SSVEP_Dataset_III_14_channels_11_subjects_5_frequencies_presented_simultaneously_/3413851>`_
    """

    nemar_id = "nm000121"
    nemar_seed_cache = True
    nemar_use_bids = True
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=128.0,
            channel_types={"eeg": 14},
            montage="standard_1020",
            hardware="Emotiv EPOC (14 wireless channels)",
            reference="CMS/DRL (P3/P4)",
            ground="DRL",
            sensor_type="scalp electrodes",
            sensors=[
                "AF3",
                "AF4",
                "F3",
                "F4",
                "F7",
                "F8",
                "FC5",
                "FC6",
                "O1",
                "O2",
                "P7",
                "P8",
                "T7",
                "T8",
            ],
            line_freq=50.0,
            cap_manufacturer="Emotiv",
            cap_model="EPOC",
        ),
        participants=ParticipantMetadata(
            n_subjects=11,
            health_status="healthy",
            gender={"male": 8, "female": 3},
            age_min=24,
            age_max=39,
            age_mean=30.4,
            age_std=5.2,
            ages=[24, 37, 39, 31, 27, 28, 26, 31, 29, 37, 25],
            sexes=[
                "male",
                "male",
                "male",
                "male",
                "female",
                "female",
                "male",
                "female",
                "male",
                "male",
                "male",
            ],
            handedness={"right": 8, "left": 3},
            handedness_list=[
                "right",
                "right",
                "right",
                "right",
                "left",
                "right",
                "right",
                "right",
                "right",
                "left",
                "left",
            ],
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events={
                "6.66": 33029,
                "7.50": 33028,
                "8.57": 33027,
                "10.00": 33026,
                "12.00": 33025,
            },
            paradigm="ssvep",
            n_classes=5,
            class_labels=["6.66", "7.50", "8.57", "10.00", "12.00"],
            trial_duration=5.0,
            study_design="Five magenta boxes flickering simultaneously at 6.66, 7.50, 8.57, 10.00 and 12.00 Hz; a yellow arrow marks the box to attend. Each 5-second flickering window is followed by 5 seconds of rest (see the class docstring, transcribed from DataAcquisitionDetails-Experiment3.pdf).",
            stimulus_type="visual",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            mode="offline",
            synchronicity="synchronous",
            feedback_type="none",
            has_training_test_split=False,
        ),
        documentation=DocumentationMetadata(
            ethics_approval=[
                "Ethics Committee of the Centre for Research and Technology Hellas (3/7/2015)"
            ],
            doi="10.6084/m9.figshare.3413851.v3",
            associated_paper_doi="10.48550/arXiv.1602.00904",
            description="MAMEM EEG SSVEP Dataset III (14 channels, 11 subjects, 5 frequencies presented simultaneously). EEG signals with 14 channels captured from 11 subjects executing a SSVEP-based experimental protocol; the Emotiv EPOC, using 14 wireless channels, has been used for capturing the signals.",
            investigators=["Spiros Nikolopoulos"],
            institution="Centre for Research and Technology Hellas (CERTH)",
            country="GR",
            repository="Figshare",
            data_url="https://doi.org/10.6084/m9.figshare.3413851.v3",
            license="CC-BY-4.0",
            publication_year=2016,
            senior_author="Spiros Nikolopoulos",
            keywords=[
                "SSVEP",
                "BCI",
                "brain-computer interface",
                "EEG",
                "visual evoked potentials",
                "Emotiv EPOC",
            ],
        ),
        tags=Tags(pathology=["Healthy"], modality=["Visual"], type=["Perception"]),
        preprocessing=PreprocessingMetadata(preprocessing_applied=False),
        bci_application=BCIApplicationMetadata(
            applications=["research", "comparative_study"],
            environment="laboratory",
            online_feedback=False,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="ssvep",
            stimulus_frequencies_hz=[6.66, 7.50, 8.57, 10.00, 12.00],
            n_targets=5,
        ),
        data_structure=DataStructureMetadata(
            n_trials=None,
            trials_context="Per the class docstring (DataAcquisitionDetails-Experiment3.pdf, not re-verified in the 2026-09 audit): 25 flickering windows per session, 5 sessions per subject, released as 10 files per subject (U0NN[a-e][i|ii]) that the loader exposes as 10 runs of one session; adaptation files (U0NNx) are skipped.",
        ),
        sessions_per_subject=1,
        runs_per_session=10,
        data_processed=False,
        file_format="mat",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            events={
                "6.66": 33029,
                "7.50": 33028,
                "8.57": 33027,
                "10.00": 33026,
                "12.00": 33025,
            },
            sessions_per_subject=1,
            code="MAMEM3",
            doi="10.6084/m9.figshare.3413851.v3",
            figshare_id=3413851,
            subjects=subjects,
            sessions=sessions,
        )
