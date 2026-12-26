"""
A large EEG right-left hand motor imagery dataset.
It is organized into three A, B, C datasets.
URL PATH: https://zenodo.org/record/7554429
"""

import warnings
import zipfile
from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.channels import make_standard_montage
from tqdm import tqdm

from moabb.datasets import download as dl
from moabb.datasets.download import NemarDownloadError, nemar_sourcedata_dl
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
from moabb.utils import get_download_provider

from .base import BaseDataset


def __getattr__(name):
    if name in ("BIDSPath", "get_entity_vals", "read_raw_bids"):
        import mne_bids

        val = getattr(mne_bids, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_manifest_link = "https://osf.io/download/p5av2/"
_metainfo_link = "https://osf.io/download/67c9e8234f014fc76e0411ba/"

_osf_tag = "8tdk5"
_api_base_url = f"https://files.de-1.osf.io/v1/resources/{_osf_tag}/providers/osfstorage/"

# Dreyer2023 is one dataset with globally numbered subjects; the A/B/C classes
# only select subject ranges, so every class shares this root.
DATASET_FOLDER = "MNE-dreyer2023-data"

# The NEMAR deposit's sourcedata/ mirrors each subject's 6 run EDFs under
# their upstream BIDS-style names (e.g. sub-01/eeg/sub-01_task-R1acquisition_
# eeg.edf), zero-padded to 2 digits. It ships no dataset_description.json or
# sidecars, so these cannot be read through read_raw_bids/BIDSPath -- read
# them directly with mne.io.read_raw_edf instead. Subject 59's missing
# R5online/R6online files (see the OSF-path exception below) are simply
# absent from the store, so no special-casing is needed here.
_STORE_SKIP_SUBSTRINGS = ("baseline", "rest")

# Runs never returned, by subject. In the authors' archive (Zenodo
# 10.5281/zenodo.8089820 and its two earlier versions), A13_R6_onlineT.gdf
# holds the same signal as A14_R3_onlineT.gdf, i.e. subject 14's third run
# under another label sequence.
_EXCLUDED_RUNS = {13: "R6online"}


def _store_edf_files(store, subject):
    """List subject's run EDFs already mirrored in the NEMAR sourcedata store.

    Returns an empty list (not an error) when the store has nothing for this
    subject yet; the caller decides what to do with that.
    """
    subject_dir = Path(store) / f"sub-{subject:02d}" / "eeg"
    if not subject_dir.is_dir():
        return []
    files = sorted(subject_dir.glob(f"sub-{subject:02d}_task-*_eeg.edf"))
    return [
        f
        for f in files
        if not any(skip in f.name for skip in _STORE_SKIP_SUBSTRINGS)
        and _store_task(f) != _EXCLUDED_RUNS.get(subject)
    ]


def _store_task(path):
    """Extract the BIDS task label from a sourcedata EDF filename."""
    return path.name.split("task-", 1)[1].rsplit("_eeg.edf", 1)[0]


class _Dreyer2023Base(BaseDataset):
    """
    Parent class of Dreyer2023A, Dreyer2023B and Dreyer2023C.
    Should not be instantiated.
    """

    # The NEMAR deposit's root BIDS conversion (v1.0.6+) uses unpadded
    # sub-1 .. sub-87, while sourcedata/ labels subjects zero-padded to 2 digits
    # (sub-01 .. sub-87). Offer both aliases in _nemar_subject_ids() so
    # sourcedata_path() continues matching sub-01 .. sub-87.
    nemar_subject_template = "{subject}"
    nemar_use_bids = True

    def _nemar_subject_ids(self, subject):
        padded = f"{subject:02d}"
        if padded == str(subject):
            return subject
        return [subject, padded]

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=512.0,
            channel_types={"eeg": 27, "emg": 2, "eog": 3},
            montage="10-20",
            hardware="g.USBAmp (g.tec, Austria)",
            sensor_type="active electrodes",
            reference="left earlobe",
            ground="FPz",
            software="OpenViBE 2.1.0 (Dataset A) / OpenViBE 2.2.0 (Dataset B and C)",
            filters="none (raw signals recorded without hardware filters)",
            line_freq=50.0,
            sensors=[
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
                "C6",
                "CP1",
                "CP2",
                "CP3",
                "CP4",
                "CP5",
                "CP6",
                "CPz",
                "Cz",
                "EMGd",
                "EMGg",
                "EOG1",
                "EOG2",
                "EOG3",
                "F3",
                "F4",
                "FC1",
                "FC2",
                "FC3",
                "FC4",
                "FC5",
                "FC6",
                "FCz",
                "Fz",
                "P3",
                "P4",
                "Pz",
            ],
            cap_manufacturer="g.tec",
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True,
                eog_channels=3,
                eog_type=["horizontal", "vertical"],
                has_emg=True,
                emg_channels=2,
            ),
        ),
        participants=ParticipantMetadata(
            n_subjects=87,
            health_status="healthy",
            gender={"female": 41, "male": 46},
            age_mean=29.0,
            age_min=19,
            age_max=59,
            bci_experience="naive",
            handedness="right",
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            events={"left_hand": 1, "right_hand": 2},
            paradigm="imagery",
            n_classes=2,
            class_labels=["left_hand", "right_hand"],
            trial_duration=8.0,
            study_design="Graz protocol",
            feedback_type="continuous visual",
            stimulus_type="blue bar varying in length",
            stimulus_modalities=["visual", "auditory"],
            primary_modality="visual",
            mode="online",
            synchronicity="cue-based",
            has_training_test_split=True,
            instructions="Participants were encouraged to perform kinesthetic imagination and leave them free to choose their mental imagery strategy. Participants were instructed to try to find the best strategy so that the system would show the longest possible feedback bar. Only positive feedback was provided.",
            tasks=["right_hand_MI", "left_hand_MI", "resting_state"],
        ),
        documentation=DocumentationMetadata(
            doi="10.1038/s41597-023-02445-z",
            associated_paper_doi="10.1038/s41597-023-02445-z",
            description="A large EEG database with users' profile information for motor imagery brain-computer interface research. Contains electroencephalographic signals from 87 human participants, collected during a single day of brain-computer interface (BCI) experiments, organized into 3 datasets (A, B, and C) that were all recorded using the same protocol: right and left hand motor imagery (MI).",
            investigators=[
                "Pauline Dreyer",
                "Aline Roc",
                "Léa Pillette",
                "Sébastien Rimbert",
                "Fabien Lotte",
            ],
            senior_author="Fabien Lotte",
            contact_info=["fabien.lotte@inria.fr"],
            institution="Centre Inria de l'université de Bordeaux",
            institution_address="Talence, 33405, France",
            institution_department="LaBRI (Univ. Bordeaux/CNRS/Bordeaux INP)",
            country="FR",
            repository="Zenodo",
            data_url="https://doi.org/10.5281/zenodo.8089820",
            publication_year=2023,
            funding=[
                "European Research Council (ERC Starting Grant project BrainConquest, grant ERC-2016-STG-714567)"
            ],
            ethics_approval=[
                "Inria's ethics committee, the COERLE (Approval number: 2018-13)"
            ],
            acknowledgements="The authors are grateful to Aurélien Appriou, Damien Caselli, Camille Benaroch, Maria Sayu Yamamoto, Thibaut Monseigne and the experimenters for their help in collecting the data.",
            keywords=[
                "motor imagery",
                "brain-computer interface",
                "EEG",
                "BCI illiteracy",
                "user training",
                "personality profile",
                "cognitive traits",
                "user profile",
            ],
            license="CC-BY-4.0",
        ),
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Motor Imagery"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw",
            preprocessing_applied=False,
            filter_type="Butterworth",
            filter_order=5,
            bandpass=[5.0, 35.0],
            artifact_methods=["visual inspection"],
            re_reference="Laplacian (C3, C4 for feature extraction)",
            notes="The raw signals were recorded without any hardware filters. For online processing, a fifth-order Butterworth filter was applied in a participant-specific discriminant frequency band in the range of 5 Hz to 35 Hz with 0.5 Hz large bins. Impedance could not be measured with active electrodes; EEG signals were visually checked and regularly re-checked to ensure good signal quality.",
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["LDA"],
            feature_extraction=["CSP", "Bandpower"],
            spatial_filters=["CSP", "Laplacian"],
            frequency_bands={
                "analyzed_range": [5.0, 35.0],
                "alpha": [8.0, 13.0],
                "mu": [8.0, 13.0],
                "beta": [13.0, 30.0],
            },
        ),
        cross_validation=CrossValidationMetadata(
            evaluation_type=["within_session"], cv_method="calibration-feedback"
        ),
        bci_application=BCIApplicationMetadata(
            applications=[
                "rehabilitation",
                "assistive_technology",
                "neurofeedback",
                "user_training",
            ],
            environment="laboratory",
            online_feedback=True,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=["right_hand", "left_hand"],
            cue_duration_s=1.25,
            imagery_duration_s=3.75,
        ),
        data_structure=DataStructureMetadata(
            n_trials=240,
            trials_context="per subject (120 per class)",
            n_trials_per_class={"right_hand": 120, "left_hand": 120},
            n_blocks=6,
            block_duration_s=420.0,
        ),
        file_format="EDF",
        data_processed=False,
        sessions_per_subject=1,
        runs_per_session=6,
        sessions=["calibration", "online_training"],
        contributing_labs=["Inria Bordeaux"],
        n_contributing_labs=1,
        performance={
            "accuracy_percent": 63.35,
            "mean_accuracy_std": 17.36,
            "mean_accuracy_R3": 63.14,
            "mean_accuracy_R4": 64.82,
            "chance_level_individual": 58.7,
            "chance_level_database": 51.0,
        },
        abstract="We present and share a large database containing electroencephalographic signals from 87 human participants, collected during a single day of brain-computer interface (BCI) experiments, organized into 3 datasets (A, B, and C) that were all recorded using the same protocol: right and left hand motor imagery (MI). Each session contains 240 trials (120 per class), which represents more than 20,800 trials, or approximately 70 hours of recording time. It includes the performance of the associated BCI users, detailed information about the demographics, personality profile as well as some cognitive traits and the experimental instructions and codes (executed in the open-source platform OpenViBE). Such database could prove useful for various studies, including but not limited to: (1) studying the relationships between BCI users' profiles and their BCI performances, (2) studying how EEG signals properties varies for different users' profiles and MI tasks, (3) using the large number of participants to design cross-user BCI machine learning algorithms or (4) incorporating users' profile information into the design of EEG signal classification algorithms.",
        methodology="Participants performed a Graz protocol MI-BCI task with 6 runs (2 calibration runs with sham feedback, 4 online training runs with real feedback). Each run consisted of 40 trials (20 per MI-task) with 8s trial duration. Trial structure: green cross (t=0s), acoustic signal (t=2s), red arrow cue (t=3s, 1.25s duration), continuous visual feedback (t=4.25s, 3.75s duration), inter-trial interval (1.5-3.5s). Signal processing used participant-specific Most Discriminant Frequency Band (MDFB) selection (5-35 Hz range), fifth-order Butterworth filtering, Common Spatial Pattern (CSP) with 3 pairs of spatial filters, and Linear Discriminant Analysis (LDA) classifier trained on calibration data. Participants completed 6 questionnaires assessing demographics, personality (16PF5), cognitive traits, spatial abilities (Mental Rotation test), learning style (ILS), and pre/post-experiment states (NeXT questionnaire).",
    )

    def __init__(
        self,
        all_subjects,
        sub_id="",
        subjects=None,
        sessions=None,
        *,
        return_all_modalities=False,
    ):
        self.sub_id = sub_id

        if sub_id is None:
            self.sub_id = ""

        super().__init__(
            all_subjects,
            sessions_per_subject=1,
            events={"left_hand": 1, "right_hand": 2},
            code="Dreyer2023" + self.sub_id,
            interval=[0, 5],
            paradigm="imagery",
            doi="10.1038/s41597-023-02445-z",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )
        self.nemar_use_bids = not bool(return_all_modalities)

    def _get_single_subject_data(self, subject):
        """Return the data of a single subject.

        Parameters
        ----------
        subject : int
            The subject number to fetch data for.

        Returns
        -------
        dict
            A dictionary containing the raw data for the subject.
        """
        # Get the file path for the subject's data
        files_path = self.data_path(subject)
        runs = {}
        from mne_bids import BIDSPath, read_raw_bids

        for run_id, file in enumerate(files_path):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Read the subject's raw data and set the montage. A store
                # hit (file is a plain Path into NEMAR's sourcedata/, which
                # ships no dataset_description.json or sidecars) is read
                # directly; the OSF path's extracted BIDS folder still goes
                # through read_raw_bids/BIDSPath. The EDF itself carries the
                # 769/770 annotations in both cases, so the rest of this
                # method is identical either way.
                if isinstance(file, BIDSPath):
                    raw = read_raw_bids(bids_path=file, verbose=False)
                    task = file.task
                else:
                    raw = mne.io.read_raw_edf(file, preload=False, verbose=False)
                    task = _store_task(Path(file))
                raw = raw.load_data()

                # Set the channel montage
                mapping = {}
                for ch in raw.ch_names:
                    if "EOG" in ch:
                        mapping[ch] = "eog"
                    elif "EMG" in ch:
                        mapping[ch] = "emg"

                raw.set_channel_types(mapping)

                # Neither the Zenodo BIDS archive nor NEMAR's sourcedata/
                # ships an electrodes.tsv sidecar, so EEG positions come back
                # NaN. The 27 EEG channels are standard 10-20 names, so fall
                # back to the standard_1005 montage when positions are
                # missing.
                eeg_idx = [i for i, t in enumerate(raw.get_channel_types()) if t == "eeg"]
                if any(np.isnan(raw.info["chs"][i]["loc"][:3]).any() for i in eeg_idx):
                    raw.set_montage(
                        make_standard_montage("colin27_1005"), on_missing="ignore"
                    )

                # We are losting several annotations because there is no fuck
                # place explaining what it is the events ids :)
                raw.annotations.rename({"769": "left_hand", "770": "right_hand"})
                runs.update({f"{run_id}{task}": raw})

        sessions = {"0": runs}

        return sessions

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """
        Return the data BIDS paths of a single subject.

        Parameters
        ----------
        subject : int
            The subject number to fetch data for.
        path : None | str
            Location of where to look for the data storing location. If None,
            the environment variable or config parameter MNE_(dataset) is used.
            If it doesn’t exist, the “~/mne_data” directory is used. If the
            dataset is not found under the given path, the data
            will be automatically downloaded to the specified folder.
        force_update : bool
            Force update of the dataset even if a local copy exists.
        update_path : bool | None
            If True, set the MNE_DATASETS_(dataset)_PATH in mne-python config
            to the given path.
            If None, the user is prompted.
        verbose : bool, str, int, or None
            If not None, override default verbose level (see mne.verbose()).

        Returns
        -------
        list
            A list containing the BIDSPath object for the subject's data file.
        """
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")

        # Prefer the NEMAR sourcedata store when the provider policy allows
        # it and this subject is already mirrored there (get_data() fills it
        # via BaseDataset._prefetch_nemar_sourcedata before this is called).
        # 'upstream' makes _sourcedata_store() return None, so it always
        # skips straight to OSF below; 'nemar' must not silently reach OSF,
        # so a missing store is fatal instead of falling through.
        store = self._sourcedata_store()
        if store is not None:
            store_files = _store_edf_files(store, subject)
            if store_files:
                return store_files
            if get_download_provider() == "nemar":
                raise NemarDownloadError(
                    f"{self.code} subject {subject} has no NEMAR sourcedata "
                    f"cached at {store}. Fetch it first, e.g. with "
                    f"{type(self).__name__}().sourcedata_path(subject={subject}), "
                    "or switch the download provider away from 'nemar' to "
                    "allow the OSF fallback."
                )

        # Download and extract the dataset from OSF
        g = globals()
        if "BIDSPath" not in g or "get_entity_vals" not in g:
            from mne_bids import BIDSPath as _BIDSPath
            from mne_bids import get_entity_vals as _get_entity_vals

            g.setdefault("BIDSPath", _BIDSPath)
            g.setdefault("get_entity_vals", _get_entity_vals)
        BIDSPath = g["BIDSPath"]
        get_entity_vals = g["get_entity_vals"]

        dataset_path = self.download_by_subject(
            subject=subject, path=path, force_update=force_update
        )

        tasks = get_entity_vals(dataset_path, "task")

        bids_path_list = []
        for task in tasks:
            if "baseline" in task or "rest" in task:
                continue

            if subject == 59 and (("R5online" in task) or ("R6online" in task)):
                continue

            if task == _EXCLUDED_RUNS.get(subject):
                continue

            # Create a BIDSPath object for all the tasks
            bids_path = BIDSPath(
                subject=f"{subject:02d}",
                suffix="eeg",
                task=task,
                root=dataset_path,
                check=True,
            )
            bids_path_list.append(bids_path)

        return bids_path_list

    def download_by_subject(self, subject, path=None, force_update=False):
        """
        Download and extract the subject's files into the shared dataset root.

        Dreyer2023 is one dataset with globally numbered subjects; the A/B/C
        classes only select subject ranges, so all four classes share a single
        ``MNE-dreyer2023-data`` root instead of one folder per class. A
        pre-existing download in the legacy per-class layout is reused as-is
        instead of re-fetching.

        Parameters
        ----------
        subject : int
            The subject number to download the dataset for.

        path : str | None
            The path to the directory where the dataset should be downloaded.
            If None, the default directory is used.

        force_update : bool
            Force re-downloading the files even if local copies exist.

        Returns
        -------
        path : str
            The dataset root containing the subject's files.
        """
        root = Path(dl.get_dataset_path("Dreyer2023", path)) / DATASET_FOLDER

        # Reuse a legacy per-class download when it already has this subject
        # and the shared root does not, so existing caches keep working.
        subject_dir = f"sub-{subject:02d}"
        legacy_root = root.parent / f"MNE-{self.code}-data"
        if (
            not force_update
            and not (root / subject_dir).is_dir()
            and (legacy_root / subject_dir).is_dir()
        ):
            return legacy_root

        # checking it there is manifest file in the dataset folder.
        dl.download_if_missing(
            root / "dreyer2023_manifest.tsv", _manifest_link, force_update=force_update
        )

        manifest = pd.read_csv(root / "dreyer2023_manifest.tsv", sep="\t")

        subject_index = manifest["filename"] == f"sub-{subject:02d}.zip"

        dataset_index = ~manifest["filename"].str.contains("sub")

        manifest_subject = manifest[subject_index | dataset_index]

        manifest_subject = manifest_subject.copy()

        for _, row in tqdm(manifest_subject.iterrows()):
            download_url = _api_base_url + row["url"].replace(
                "https://osf.io/download/", ""
            ).replace("/", "")
            dl.download_if_missing(
                root / row["filename"],
                download_url,
                warn_missing=False,
                force_update=force_update,
            )

        for _, row in manifest_subject.iterrows():
            if row["filename"].endswith(".zip"):
                if (
                    force_update
                    or not (root / row["filename"].replace(".zip", "")).exists()
                ):
                    with zipfile.ZipFile(root / row["filename"], "r") as zip_ref:
                        zip_ref.extractall(root)

        return root

    def get_subject_info(self, path=None):
        """
        Return the demographic information of the subjects.

        Returns
        -------
        :class:`pandas.DataFrame`
            A DataFrame containing the demographic information of the subjects.
        """
        metainfo = self._subject_info_from_store(path=path)
        if metainfo is None:
            path_root = Path(dl.get_dataset_path("Dreyer2023", path)) / DATASET_FOLDER
            dl.download_if_missing(path_root / "performance.csv", _metainfo_link)
            metainfo = pd.read_csv(path_root / "performance.csv", sep=";")

        if self.sub_id == "":
            return metainfo
        else:
            return metainfo[metainfo["SUBDATASET"] == self.sub_id].reset_index(drop=True)

    def _subject_info_from_store(self, path=None):
        """Read performance.csv from the NEMAR sourcedata store, if possible.

        Returns ``None`` (never raises, except when pinned to 'nemar') so the
        caller falls back to the OSF copy -- exactly the policy
        :meth:`BaseDataset._prefetch_nemar_sourcedata` applies to the EEG
        files. ``_sourcedata_store`` already returns ``None`` for
        ``nemar_id is None`` and for provider ``'upstream'``, so both are
        handled for free here.
        """
        store = self._sourcedata_store()
        if store is None:
            return None
        candidate = Path(store) / "performance.csv"
        if not candidate.is_file():
            try:
                nemar_sourcedata_dl(
                    self.nemar_id,
                    self.code,
                    path=path,
                    include="sourcedata/performance.csv",
                )
            except NemarDownloadError as exc:
                if get_download_provider() == "nemar":
                    raise
                warnings.warn(
                    f"Could not fetch {self.code} performance.csv from NEMAR "
                    f"({self.nemar_id}); falling back to the OSF copy. "
                    f"Original error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        if not candidate.is_file():
            return None
        return pd.read_csv(candidate, sep=";")


class Dreyer2023A(_Dreyer2023Base):
    """Class for Dreyer2023A dataset management. MI dataset.

    **Dataset description**

    "A large EEG database with users' profile information for motor imagery
    Brain-Computer Interface research" [1]_ [2]_

    :Data collectors: Appriou Aurélien; Caselli Damien; Benaroch Camille;
                      Yamamoto Sayu Maria; Roc Aline; Lotte Fabien;
                      Dreyer Pauline; Pillette Léa
    :Data manager: Dreyer Pauline
    :Project leader: Lotte Fabien
    :Project members: Rimbert Sébastien; Monseigne Thibaut

    Dataset Dreyer2023A contains EEG, EOG and EMG signals recorded on 60 healthy subjects
    performing Left-Right Motor Imagery experiments
    (29 women, age 19-59, M = 29, SD = 9.32) [1]_.
    Experiments were conducted by six experimenters. In addition, for each recording
    the following pieces of information are provided:
    subject's demographic, personality and cognitive profiles, the OpenViBE experimental
    instructions and codes, and experimenter's gender.

    The experiment is designed for the investigation of the impact of the participant's
    and experimenter's gender on MI BCI performance [1]_.

    A recording contains open and closed eyes baseline recordings and 6 runs of the MI
    experiments. First 2 runs (acquisition runs) were used to train system and
    the following 4 runs (training runs) to train the participant. Each run contained
    40 trials [1]_.

    Each trial was recorded as follows [1]_:
        - t=0.00s  cross displayed on screen
        - t=2.00s  acoustic signal announced appearance of a red arrow
        - t=3.00s  a red arrow appears (subject starts to perform task)
        - t=4.25s  the red arrow disappears
        - t=4.25s  the feedback on performance is given in form of a blue bar
          with update frequency of 16 Hz
        - t=8.00s  cross turns off (subject stops to perform task)

    EEG signals [1]_:
        - recorded with 27 electrodes, namely:
          Fz, FCz, Cz, CPz, Pz, C1, C3, C5, C2, C4, C6, F4, FC2, FC4, FC6, CP2,
          CP4, CP6, P4, F3, FC1, FC3, FC5, CP1, CP3, CP5, P3 (10-20 system),
          referenced to the left earlobe.

    EOG signals [1]_:
        - recorded with 3 electrodes, namely: EOG1, EOG2, EOG3
          placed below, above and on the side of one eye.

    EMG signals [1]_:
        - recorded with 2 electrodes, namely: EMGg, EMGd
          placed 2.5cm below the skinfold on each wrist.

    Demographic and biosocial information includes:
        - gender, birth year, laterality
        - vision, vision assistance
        - familiarity to cognitive science or neurology, level of education
        - physical activity, meditation
        - attentional, neurological, psychiatrics symptoms

    Personality and the cognitive profile [1]_:
        - evaluated via 5th edition of the 16 Personality Factors (16PF5) test
        - and mental rotation test
        - index of learning style

    Pre and post experiment questionnaires [1]_:
        - evaluation of pre and post mood, mindfulness and motivational states

    The online OpenViBE BCI classification performance [1]_:
        - only performance measure used to give the feedback to the participants

    * Subject 59 contains only 4 runs
    * MOABB returns only 5 runs for subject 13 (200 trials, not 240). In the
      authors' archive (Zenodo 10.5281/zenodo.8089820 and its two earlier
      versions), the file of subject 13's sixth run, ``A13_R6_onlineT.gdf``,
      contains the EEG of subject 14's third run under a different label
      sequence, so MOABB does not return that run.

    References
    ----------

    .. [1] Pillette, L., Roc, A., N’kaoua, B., & Lotte, F. (2021).
        Experimenters' influence on mental-imagery based brain-computer interface user training.
        International Journal of Human-Computer Studies, 149, 102603.
    .. [2] Benaroch, C., Yamamoto, M. S., Roc, A., Dreyer, P., Jeunet, C., & Lotte, F. (2022).
        When should MI-BCI feature optimization include prior knowledge, and which one?.
        Brain-Computer Interfaces, 9(2), 115-128.
    """

    nemar_id = "nm000250"
    # Dataset A subset of the shared root METADATA (paper, Participants):
    # "60 participants (Dataset A; 29 women; age 19-59, M = 29, SD = 9.32)".
    METADATA = replace(
        _Dreyer2023Base.METADATA,
        participants=replace(
            _Dreyer2023Base.METADATA.participants,
            n_subjects=60,
            gender={"female": 29, "male": 31},
            age_mean=29.0,
            age_std=9.32,
            age_min=19,
            age_max=59,
        ),
    )

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            all_subjects=list(range(1, 61)),
            sub_id="A",
            subjects=subjects,
            sessions=sessions,
            return_all_modalities=return_all_modalities,
        )


class Dreyer2023B(_Dreyer2023Base):
    """Class for Dreyer2023B dataset management. MI dataset.

    **Dataset description**

    "A large EEG database with users' profile information for motor imagery
    Brain-Computer Interface research" [1]_ [2]_

    :Data collectors: Appriou Aurélien; Caselli Damien; Benaroch Camille;
                      Yamamoto Sayu Maria; Roc Aline; Lotte Fabien;
                      Dreyer Pauline; Pillette Léa
    :Data manager: Dreyer Pauline
    :Project leader: Lotte Fabien
    :Project members: Rimbert Sébastien; Monseigne Thibaut

    Dataset Dreyer2023B contains EEG, EOG and EMG signals recorded on 21 healthy subjects
    performing Left-Right Motor Imagery experiments
    (8 women, age 19-37, M = 29, SD = 9.318) [2]_.
    Experiments were conducted by female experimenters. In addition, for each recording
    the following pieces of information are provided:
    subject's demographic, personality and cognitive profiles, the OpenViBE experimental
    instructions and codes, and experimenter's gender.

    The experiment is designed for the investigation of the relation between MI-BCI online
    performance and Most Discriminant Frequency Band (MDFB) [2]_.

    A recording contains open and closed eyes baseline recordings and 6 runs of the MI
    experiments. First 2 runs (acquisition runs) were used to train system and
    the following 4 runs (training runs) to train the participant. Each run contained
    40 trials [1]_.

    Each trial was recorded as follows [1]_:
        - t=0.00s  cross displayed on screen
        - t=2.00s  acoustic signal announced appearance of a red arrow
        - t=3.00s  a red arrow appears (subject starts to perform task)
        - t=4.25s  the red arrow disappears
        - t=4.25s  the feedback on performance is given in form of a blue bar
          with update frequency of 16 Hz
        - t=8.00s  cross turns off (subject stops to perform task)

    EEG signals [1]_:
        - recorded with 27 electrodes, namely:
          Fz, FCz, Cz, CPz, Pz, C1, C3, C5, C2, C4, C6, F4, FC2, FC4, FC6, CP2,
          CP4, CP6, P4, F3, FC1, FC3, FC5, CP1, CP3, CP5, P3 (10-20 system),
          referenced to the left earlobe.

    EOG signals [1]_:
        - recorded with 3 electrodes, namely: EOG1, EOG2, EOG3
          placed below, above and on the side of one eye.

    EMG signals [1]_:
        - recorded with 2 electrodes, namely: EMGg, EMGd
          placed 2.5cm below the skinfold on each wrist.

    Demographic and biosocial information includes:
        - gender, birth year, laterality
        - vision, vision assistance
        - familiarity to cognitive science or neurology, level of education
        - physical activity, meditation
        - attentional, neurological, psychiatrics symptoms

    Personality and the cognitive profile [1]_:
        - evaluated via 5th edition of the 16 Personality Factors (16PF5) test
        - and mental rotation test
        - index of learning style

    Pre and post experiment questionnaires [1]_:
        - evaluation of pre and post mood, mindfulness and motivational states

    The online OpenViBE BCI classification performance [1]_:
        - only performance measure used to give the feedback to the participants

    References
    ----------

    .. [1] Pillette, L., Roc, A., N’kaoua, B., & Lotte, F. (2021).
        Experimenters' influence on mental-imagery based brain-computer interface user training.
        International Journal of Human-Computer Studies, 149, 102603.
    .. [2] Benaroch, C., Yamamoto, M. S., Roc, A., Dreyer, P., Jeunet, C., & Lotte, F. (2022).
        When should MI-BCI feature optimization include prior knowledge, and which one?.
        Brain-Computer Interfaces, 9(2), 115-128.
    """

    nemar_id = "nm000250"
    # Dataset B subset (paper, Participants): "21 participants (Dataset B;
    # 8 women; age 19-37, M = 29, SD = 9.318)".
    METADATA = replace(
        _Dreyer2023Base.METADATA,
        participants=replace(
            _Dreyer2023Base.METADATA.participants,
            n_subjects=21,
            gender={"female": 8, "male": 13},
            age_mean=29.0,
            age_std=9.318,
            age_min=19,
            age_max=37,
        ),
    )

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            all_subjects=list(range(61, 82)),
            sub_id="B",
            subjects=subjects,
            sessions=sessions,
            return_all_modalities=return_all_modalities,
        )


class Dreyer2023C(_Dreyer2023Base):
    """Class for Dreyer2023C dataset management. MI dataset.

    **Dataset description**

    "A large EEG database with users' profile information for motor imagery
    Brain-Computer Interface research" [1]_ [2]_.

    :Data collectors: Appriou Aurélien; Caselli Damien; Benaroch Camille;
                      Yamamoto Sayu Maria; Roc Aline; Lotte Fabien;
                      Dreyer Pauline; Pillette Léa
    :Data manager: Dreyer Pauline
    :Project leader: Lotte Fabien
    :Project member: Rimbert Sébastien; Monseigne Thibaut

    Dataset Dreyer2023C contains EEG, EOG and EMG signals recorded on 6 healthy naive
    subjects performing Left-Right Motor Imagery experiments (4 women, age 20-26,
    M = 22, SD = 2.34) recorded after datasets A and B were published.
    In addition, for each recording the following pieces of information are provided:
    subject's demographic, personality and cognitive profiles, the OpenViBE experimental
    instructions and codes, and experimenter's gender.

    A recording contains open and closed eyes baseline recordings and 6 runs of the MI
    experiments. First 2 runs (acquisition runs) were used to train system and
    the following 4 runs (training runs) to train the participant. Each run contained
    40 trials [1]_.

    Each trial was recorded as follows [1]_:
        - t=0.00s  cross displayed on screen
        - t=2.00s  acoustic signal announced appearance of a red arrow
        - t=3.00s  a red arrow appears (subject starts to perform task)
        - t=4.25s  the red arrow disappears
        - t=4.25s  the feedback on performance is given in form of a blue bar
          with update frequency of 16 Hz
        - t=8.00s  cross turns off (subject stops to perform task)

    EEG signals [1]_:
        - recorded with 27 electrodes, namely:
          Fz, FCz, Cz, CPz, Pz, C1, C3, C5, C2, C4, C6, F4, FC2, FC4, FC6, CP2,
          CP4, CP6, P4, F3, FC1, FC3, FC5, CP1, CP3, CP5, P3 (10-20 system),
          referenced to the left earlobe.

    EOG signals [1]_:
        - recorded with 3 electrodes, namely: EOG1, EOG2, EOG3
          placed below, above and on the side of one eye.

    EMG signals [1]_:
        - recorded with 2 electrodes, namely: EMGg, EMGd
          placed 2.5cm below the skinfold on each wrist.

    Demographic and biosocial information includes:
        - gender, birth year, laterality
        - vision, vision assistance
        - familiarity to cognitive science or neurology, level of education
        - physical activity, meditation
        - attentional, neurological, psychiatrics symptoms

    Personality and the cognitive profile [1]_:
        - evaluated via 5th edition of the 16 Personality Factors (16PF5) test
        - and mental rotation test
        - index of learning style

    Pre and post-experiment questionnaires [1]_:
        - evaluation of pre and post mood, mindfulness and motivational states

    The online OpenViBE BCI classification performance [1]_:
        - only performance measure used to give the feedback to the participants

    References
    ----------

    .. [1] Pillette, L., Roc, A., N’kaoua, B., & Lotte, F. (2021).
        Experimenters' influence on mental-imagery based brain-computer interface user training.
        International Journal of Human-Computer Studies, 149, 102603.
    .. [2] Benaroch, C., Yamamoto, M. S., Roc, A., Dreyer, P., Jeunet, C., & Lotte, F. (2022).
        When should MI-BCI feature optimization include prior knowledge, and which one?.
        Brain-Computer Interfaces, 9(2), 115-128.
    """

    nemar_id = "nm000250"
    # Dataset C subset (paper, Participants): "6 additional participants
    # (Dataset C; 4 women; age 20-26, M = 22; SD = 2.34)".
    METADATA = replace(
        _Dreyer2023Base.METADATA,
        participants=replace(
            _Dreyer2023Base.METADATA.participants,
            n_subjects=6,
            gender={"female": 4, "male": 2},
            age_mean=22.0,
            age_std=2.34,
            age_min=20,
            age_max=26,
        ),
    )

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            all_subjects=list(range(82, 88)),
            sub_id="C",
            subjects=subjects,
            sessions=sessions,
            return_all_modalities=return_all_modalities,
        )


class Dreyer2023(_Dreyer2023Base):
    """Class for Dreyer2023 dataset management. MI dataset.

    **Dataset description**

    "A large EEG database with users' profile information for motor imagery
    Brain-Computer Interface research" [1]_ [2]_

    :Data Collectors: Appriou Aurélien; Caselli Damien; Benaroch Camille;
                      Yamamoto Sayu Maria; Roc Aline; Lotte Fabien;
                      Dreyer Pauline; Pillette Léa
    :Data Manager: Dreyer Pauline
    :Project leader: Lotte Fabien
    :Project members: Rimbert Sébastien; Monseigne Thibaut

    Dataset Dreyer2023 contains concatenated datasets Dreyer2023A, Dreyer2023B and Dreyer2023C.

    Experiments were conducted by eight experimenters. In addition, for each recording
    the following pieces of information are provided:
    subject's demographic, personality and cognitive profiles, the OpenViBE experimental
    instructions and codes, and experimenter's gender.

    The experiment is designed for the investigation of the impact of the participant's
    and experimenter's gender on MI BCI performance [1]_.

    A recording contains open and closed eyes baseline recordings and 6 runs of the MI
    experiments. First 2 runs (acquisition runs) were used to train system and
    the following 4 runs (training runs) to train the participant. Each run contained
    40 trials [1]_.

    Each trial was recorded as follows [1]_:
        - t=0.00s  cross displayed on screen
        - t=2.00s  acoustic signal announced appearance of a red arrow
        - t=3.00s  a red arrow appears (subject starts to perform task)
        - t=4.25s  the red arrow disappears
        - t=4.25s  the feedback on performance is given in the form of a blue bar
          with update frequency of 16 Hz
        - t=8.00s  cross turns off (subject stops to perform task)

    EEG signals [1]_:
        - recorded with 27 electrodes, namely:
          Fz, FCz, Cz, CPz, Pz, C1, C3, C5, C2, C4, C6, F4, FC2, FC4, FC6, CP2,
          CP4, CP6, P4, F3, FC1, FC3, FC5, CP1, CP3, CP5, P3 (10-20 system),
          referenced to the left earlobe.

    EOG signals [1]_:
        - recorded with 3 electrodes, namely: EOG1, EOG2, EOG3
          placed below, above and on the side of one eye.

    EMG signals [1]_:
        - recorded with 2 electrodes, namely: EMGg, EMGd
          placed 2.5cm below the skinfold on each wrist.

    Demographic and biosocial information includes:
        - gender, birth year, laterality
        - vision, vision assistance
        - familiarity to cognitive science or neurology, level of education
        - physical activity, meditation
        - attentional, neurological, psychiatrics symptoms

    Personality and the cognitive profile [1]_:
        - evaluated via 5th edition of the 16 Personality Factors (16PF5) test
        - and mental rotation test
        - index of learning style

    Pre and post experiment questionnaires [1]_:
        - evaluation of pre and post mood, mindfulness and motivational states

    The online OpenViBE BCI classification performance [1]_:
        - only performance measure used to give the feedback to the participants

    * MOABB returns only 5 runs for subject 13 (200 trials, not 240). In the
      authors' archive (Zenodo 10.5281/zenodo.8089820 and its two earlier
      versions), the file of subject 13's sixth run, ``A13_R6_onlineT.gdf``,
      contains the EEG of subject 14's third run under a different label
      sequence, so MOABB does not return that run.

    References
    ----------

    .. [1] Pillette, L., Roc, A., N’kaoua, B., & Lotte, F. (2021).
        Experimenters' influence on mental-imagery based brain-computer interface user training.
        International Journal of Human-Computer Studies, 149, 102603.
    .. [2] Benaroch, C., Yamamoto, M. S., Roc, A., Dreyer, P., Jeunet, C., & Lotte, F. (2022).
        When should MI-BCI feature optimization include prior knowledge, and which one?.
        Brain-Computer Interfaces, 9(2), 115-128.
    """

    nemar_id = "nm000250"

    def __init__(self, subjects=None, sessions=None, *, return_all_modalities=False):
        super().__init__(
            all_subjects=list(range(1, 88)),
            subjects=subjects,
            sessions=sessions,
            return_all_modalities=return_all_modalities,
        )
