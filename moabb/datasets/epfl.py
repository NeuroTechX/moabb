import datetime as dt
import glob
import logging
import os
import zipfile
from pathlib import Path

import mne
import numpy as np
from mne.channels import make_standard_montage
from scipy.io import loadmat

from moabb.datasets import download as dl
from moabb.datasets.base import BaseDataset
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


logger = logging.getLogger(__name__)

EPFLP300_URL = "http://documents.epfl.ch/groups/m/mm/mmspg/www/BCI/p300/"


class EPFLP300(BaseDataset):
    """P300 dataset from Hoffmann et al 2008.

    Dataset from the paper [1]_.

    **Dataset Description**

    In the present work a six-choice P300 paradigm is tested using a population
    of five disabled and four able-bodied subjects. Six different images were
    flashed in random order with a stimulus interval of 400 ms. Users were
    facing a laptop screen on which six im- ages were displayed. The images
    showed a television, a telephone, a lamp, a door, a window, and a radio.

    The images were flashed in random sequences, one image at a time. Each
    flash of an image lasted for 100 ms and during the following 300 ms none of
    the images was flashed, i.e. the interstimulus interval was 400 ms. The EEG
    was recorded at 2048 Hz sampling rate from 32 electrodes placed at the
    standard positions of the 10-20 international system. The system was tested
    with five disabled and four healthy subjects. The disabled subjects were
    all wheelchair-bound but had varying communication and limb muscle control
    abilities (Subjects 1 to 5). In particular, Subject 5 was only able
    to perform extremely slow and relatively uncontrolled movements with hands
    and arms. Due to a severe hypophony and large fluctuations in the level of
    alertness, communication with subject 5 was very difficult, which is why
    its data is not available in this dataset. Subjects 6 to 9 were PhD
    students recruited from our laboratory (all male, age 30 ± 2.3).

    Each subject completed four recording sessions. The first two sessions were
    performed on one day and the last two sessions on another day. For all
    subjects the time between the first and the last session was less than two
    weeks. Each of the sessions consisted of six runs, one run for each of the
    six images. The duration of one run was approximately one minute and the
    duration of one session including setup of electrodes and short breaks
    between runs was approximately 30 minutes. One session comprised on average
    810 trials, and the whole data for one subject consisted on average of 3240
    trials.

    Notes
    -----
    In the files of subject 3, the rows of T7 and T8 in sessions ``"0"`` and
    ``"1"`` (the first recording day) are identical to those of the mastoid
    channels MA1 and MA2. After the mastoid re-reference applied by this class,
    T7 is the opposite of T8 in these two sessions, so their 32 EEG channels
    have rank 31. Covariance estimators without shrinkage, such as the
    ``"scm"`` ``xdawn_estimator`` of ``pyriemann.estimation.XdawnCovariances``,
    then fail with a ``LinAlgError`` or fit a spatial filter to rounding noise;
    shrinkage estimators (``"lwf"``, ``"oas"``) are not affected.

    References
    ----------

    .. [1] Hoffmann, U., Vesin, J-M., Ebrahimi, T., Diserens, K., 2008.
           An efficient P300-based brain-computer interfacefor disabled
           subjects. Journal of Neuroscience Methods .
           https://doi.org/10.1016/j.jneumeth.2007.03.005
    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=2048.0,
            channel_types={"eeg": 32, "misc": 2},
            montage="standard_1020",
            hardware="Biosemi ActiveTwo",
            sensor_type="active",
            reference="average of mastoids (MA1, MA2)",
            software="MATLAB / custom C DLLs",
            sensors=[
                "AF3",
                "AF4",
                "C3",
                "C4",
                "CP1",
                "CP2",
                "CP5",
                "CP6",
                "Cz",
                "F3",
                "F4",
                "F7",
                "F8",
                "FC1",
                "FC2",
                "FC5",
                "FC6",
                "Fp1",
                "Fp2",
                "Fz",
                "MA1",
                "MA2",
                "O1",
                "O2",
                "Oz",
                "P3",
                "P4",
                "P7",
                "P8",
                "PO3",
                "PO4",
                "Pz",
                "T7",
                "T8",
            ],
            line_freq=50.0,
            auxiliary_channels=AuxiliaryChannelsMetadata(has_eog=False),
        ),
        participants=ParticipantMetadata(
            n_subjects=8,
            health_status="mixed",
            gender={"male": 7, "female": 1},
            age_mean=38.4,
            age_min=None,
            age_max=56,
            ages=None,
            clinical_population="4 disabled (cerebral palsy, multiple sclerosis, late-stage amyotrophic lateral sclerosis, traumatic brain and spinal-cord injury C4 level), 4 able-bodied",
            bci_experience="no training required",
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events={"Target": 2, "NonTarget": 1},
            paradigm="p300",
            n_classes=2,
            class_labels=["Target", "NonTarget"],
            trial_duration=1.0,
            study_design="Subjects counted silently how often a prescribed image (one of six: television, telephone, lamp, door, window, radio) was flashed while images were flashed in random sequences",
            feedback_type="visual",
            stimulus_type="image_flash",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            mode="both",
            instructions="Subjects were asked to count silently how often a prescribed image was flashed",
            stimulus_presentation={
                "flash_duration": "100ms",
                "isi": "400ms",
                "display": "six images (television, telephone, lamp, door, window, radio)",
            },
        ),
        documentation=DocumentationMetadata(
            data_url="http://bci.epfl.ch/p300",
            doi="10.1016/j.jneumeth.2007.03.005",
            investigators=[
                "Ulrich Hoffmann",
                "Jean-Marc Vesin",
                "Touradj Ebrahimi",
                "Karin Diserens",
            ],
            institution="Ecole Polytechnique Fédérale de Lausanne",
            country="CH",
            publication_year=2008,
            senior_author="Karin Diserens",
            contact_info=["ulrich.hoffmann@epfl.ch"],
            funding=["Swiss National Science Foundation Grant No. 200020-112313"],
            acknowledgements="The authors thank the Fondation Suisse pour les Téléthèses (FST) and the Institution de Lavigny for their support and collaboration.",
            institution_address="Signal Processing Institute, CH-1015 Lausanne, Switzerland",
            institution_department="Signal Processing Institute",
            keywords=[
                "Brain–computer interface",
                "P300",
                "Disabled subjects",
                "Fisher's linear discriminant analysis",
                "Bayesian linear discriminant analysis",
            ],
            repository="http://bci.epfl.ch/p300",
            license="Unknown",
        ),
        sessions_per_subject=4,
        runs_per_session=6,
        tags=Tags(
            pathology=[
                "Healthy",
                "Cerebral palsy",
                "Multiple sclerosis",
                "Amyotrophic lateral sclerosis",
                "Traumatic brain injury",
            ],
            modality=["Visual"],
            type=["Research"],
        ),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["BLDA", "FLDA"],
            feature_extraction=["temporal samples from selected electrodes"],
            frequency_bands={"analyzed_range": [1.0, 12.0]},
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="leave-one-session-out",
            cv_folds=4,
            evaluation_type=["session-based"],
        ),
        performance={
            "accuracy_percent": 100.0,
            "itr_bits_per_min": 28.8,
            "max_bitrate_disabled_avg": 19.0,
            "max_bitrate_able_bodied_avg": 38.6,
            "max_bitrate_overall_avg": 28.8,
        },
        bci_application=BCIApplicationMetadata(
            applications=["environment_control"],
            environment="laboratory",
            online_feedback=True,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="p300",
            n_targets=6,
            n_repetitions=None,
            isi_ms=400.0,
            soa_ms=400.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials=3240,
            n_trials_per_class={"target": 540, "non-target": 2700},
            n_blocks=None,
            trials_context="Means over four sessions: 3240 flashes (810 per session, 135 target and 675 non-target). The MOABB benchmark median is 3290.",
        ),
        data_processed=False,
        file_format="MATLAB",
    )
    nemar_id = "nm000231"
    nemar_seed_cache = True

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            subjects=[1, 2, 3, 4, 6, 7, 8, 9],
            sessions_per_subject=4,
            events={"Target": 2, "NonTarget": 1},
            code="EPFLP300",
            interval=[0, 1],
            paradigm="p300",
            doi="10.1016/j.jneumeth.2007.03.005",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )

    def _get_single_run_data(self, file_path):
        # data from the .mat
        data = loadmat(file_path)
        signals = data["data"]
        stimuli = data["stimuli"].squeeze()
        events = data["events"]
        target = data["target"][0][0]

        # meta-info from the readme.pdf
        sfreq = 2048
        # fmt: off
        ch_names = [
            "Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3",
            "Pz", "PO3", "O1", "Oz", "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8",
            "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz", "MA1", "MA2",
        ]
        # fmt: on
        ch_types = ["eeg"] * 32 + ["misc"] * 2

        # The last X entries are 0 for all signals. This leads to
        # artifacts when epoching and band-pass filtering the data.
        # Correct the signals for this.
        sig_i = np.where(np.diff(np.all(signals == 0, axis=0).astype(int)) != 0)[0][0]
        signals = signals[:, :sig_i]
        signals *= 1e-6  # data is stored as uV, but MNE expects V
        # we have to re-reference the signals
        # the average signal on the mastoids electrodes is used as reference
        references = [32, 33]
        ref = np.mean(signals[references, :], axis=0)
        signals = signals - ref

        # getting the event time in a Python standardized way
        events_datetime = []
        for eventi in events:
            events_datetime.append(
                dt.datetime(*eventi.astype(int), int(eventi[-1] * 1e3) % 1000 * 1000)
            )

        # get the indices of the stimuli
        pos = []
        n_trials = len(stimuli)
        for j in range(n_trials):
            delta_seconds = (events_datetime[j] - events_datetime[0]).total_seconds()
            delta_indices = int(delta_seconds * sfreq)
            # has to add an offset
            pos.append(delta_indices + int(0.4 * sfreq))

        # create a stimulus channel
        stim_aux = np.copy(stimuli)
        stim_aux[stimuli == target] = 2
        stim_aux[stimuli != target] = 1
        stim_channel = np.zeros(signals.shape[1])
        stim_channel[pos] = stim_aux
        ch_names = ch_names + ["STI"]
        ch_types = ch_types + ["stim"]
        signals = np.concatenate([signals, stim_channel[None, :]])

        # create info dictionary
        info = mne.create_info(ch_names, sfreq, ch_types)
        info["description"] = "EPFL P300 dataset"

        # create the Raw structure
        raw = mne.io.RawArray(signals, info, verbose=False)
        montage = make_standard_montage("biosemi32")
        raw.set_montage(montage)

        return raw

    def _get_single_subject_data(self, subject):
        """Return data for a single subject."""

        file_path_list = self.data_path(subject)
        sessions = {}

        for file_path in sorted(file_path_list):
            session_number = file_path.split(os.sep)[-2].replace("session", "")
            session_number = int(session_number) - 1
            session_name = str(session_number)

            if session_name not in sessions.keys():
                sessions[session_name] = {}

            run_name = str(len(sessions[session_name]))
            sessions[session_name][run_name] = self._get_single_run_data(file_path)

        return sessions

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        # A seeded NEMAR store (or an earlier extraction) already holds the
        # subject tree; only download the ZIP when it is not there.
        sign_path = Path(dl.get_dataset_path("EPFLP300", path))
        seeded_dir = (
            sign_path
            / "MNE-epflp300-data"
            / "groups/m/mm/mmspg/www/BCI/p300"
            / f"subject{subject}"
        )
        if not force_update and seeded_dir.is_dir():
            pattern = os.path.join(f"subject{subject}", "*", "*")
            return glob.glob(str(seeded_dir.parent / pattern))

        # check if has the .zip
        url = "{:s}subject{:d}.zip".format(EPFLP300_URL, subject)
        path_zip = dl.data_dl(
            url, "EPFLP300", path=path, force_update=force_update, verbose=verbose
        )
        path_folder = path_zip.strip("subject{:d}.zip".format(subject))

        # check if has to unzip
        if force_update or not (
            os.path.isdir(path_folder + "subject{:d}".format(subject))
        ):
            logger.info("Unzipping %s", path_zip)
            zip_ref = zipfile.ZipFile(path_zip, "r")
            zip_ref.extractall(path_folder)

        # get the path to all files
        pattern = os.path.join("subject{:d}".format(subject), "*", "*")
        subject_paths = glob.glob(path_folder + pattern)

        return subject_paths
