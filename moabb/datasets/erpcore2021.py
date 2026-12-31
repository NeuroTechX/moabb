"""
ErpCore2021 dataset

# Author: Taha Habib <tahahb123@gmail.com>

# License: BSD (3-clause)
"""

import os
import warnings
from abc import abstractmethod
from functools import partialmethod
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import tqdm

from moabb.datasets import download as dl
from moabb.datasets.base import BaseDataset
from moabb.datasets.metadata.schema import (
    AcquisitionMetadata,
    AuxiliaryChannelsMetadata,
    DatasetMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)
from moabb.utils import _handle_deprecated_kwargs, get_download_provider


OSF_BASE_URL = "https://files.osf.io/v1/resources/"

# Ids for the buckets on OSF and the folder OSF hash
# To download data from osf for each task
_ERPCORE_TASKS = ["ERN", "LRP", "MMN", "N170", "N2pc", "N400", "P3"]
_manifest_link = (
    "https://zenodo.org/records/14866307/files/erpcore_manifest.csv?download=1"
)

# ERP CORE is one BIDS dataset where the component is the ``task-`` entity;
# every class shares this root and selects its files by task.
DATASET_FOLDER = "MNE-erpcore2021-data"

# NEMAR's nm000132 holds the same recordings as one raw BIDS dataset (no
# sourcedata/): the ERN and LRP classes read its shared ``task-flankers`` files.
_NEMAR_TASK = {"ERN": "flankers", "LRP": "flankers"}
# Files read_raw_bids needs next to the recording, per task.
_BIDS_RECORDING_SUFFIXES = ("eeg.set", "eeg.fdt", "events.tsv", "channels.tsv")
_NEMAR_SUBJECT_SIDECARS = ["electrodes", "coordsystem"]

# The original distribution shipped one standalone BIDS dataset per component.
# Kept only to read pre-existing downloads in that layout without re-fetching.
DATASET_PARAMS = {
    task: {
        "archive_name": f"ERPCORE2021_{task}.zip",
        "folder_name": f"MNE-erpcore{task.lower()}2021-data",
    }
    for task in _ERPCORE_TASKS
}

_docstring_head = """

    Datasets [1]_ from the article [2]_.

    **Dataset Description**

    The ERP CORE dataset includes data from 40 neurotypical young adults
    (25 female, 15 male; Mean years of age = 21.5, SD = 2.87, Range 18–30; 38 right handed)
    from the University of California. Each participant had native English competence and normal
    color perception, normal or corrected-to-normal vision, and no history of neurological injury
    or disease (as indicated by self-report). They participated in six 10-minutes optimized
    experiments designed to measure seven widely used ERP components: N170, Mismatch Negativity
    (MMN), N2pc, N400, P3, Lateralized Readiness Potential (LRP), and Error-Related Negativity
    (ERN). These experiments were conducted to standardize ERP paradigms and protocols across
    studies.
"""
_docstring_tail = """
    The continuous EEG was recorded using a Biosemi ActiveTwo recording system with active
    electrodes (Biosemi B.V., Amsterdam, the Netherlands). Recording from 30 scalp electrodes,
    mounted in an elastic cap and placed according to the International 10/20 System (FP1, F3,
    F7, FC3, C3, C5, P3, P7, P9, PO7, PO3, O1, Oz, Pz, CPz, FP2, Fz, F4, F8, FC4, FCz, Cz, C4,
    C6, P4, P8, P10, PO8, PO4, O2; see Supplementary Fig. S1). The common mode sense (CMS)
    electrode was located at PO1, and the driven right leg (DRL) electrode was located at PO2.
    The horizontal electrooculogram (HEOG) was recorded from electrodes placed lateral to the
    external canthus of each eye. The vertical electrooculogram (VEOG) was recorded from an
    electrode placed below the right eye. Signals were incidentally also recorded from 37 other
    sites, but these sites were not monitored during the recording and are not included in
    the ERP CORE data set. All signals were low-pass filtered using a fifth order sinc filter
    with a half-power cutoff at 204.8 Hz and then digitized at 1024 Hz with 24 bits of resolution.
    The signals were recorded in single-ended mode (i.e., measuring the voltage between the active
    and ground electrodes without the use of a reference), and referencing was performed offline.

    References
    ----------
    .. [1] Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart, Steven J. Luck.
        (2020). ERP CORE: An open resource for human event-related potential research. NeuroImage.
        DOI: https://doi.org/10.18115/D5JW4R

    .. [2] Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart, Steven J. Luck.
        ERP CORE: An open resource for human event-related potential research.
        DOI: https://doi.org/10.1016/j.neuroimage.2020.117465
"""


class ErpCore2021(BaseDataset):
    __doc__ = f"""Abstract base dataset class the ERP CORE dataset by Kappenman et al. 2021.
    {_docstring_head}
    **Experimental procedures**:
    - **N170**: Subjects viewed faces and objects to elicit the N170 component. In this task,
    an image of a face, car, scrambled face, or scrambled car was presented on each trial in
    the center of the screen, and participants responded whether the stimulus was an “object”
    (face or car) or a “texture” (scrambled face or scrambled car).
    - **MMN**: Subjects were exposed to a sequence of auditory stimuli to evoke the mismatch
    negativity response, indicating automatic detection of deviant sounds.  Standard tones
    (presented at 80 dB, with p = .8) and deviant tones (presented at 70 dB, with p = .2)
    were presented over speakers while participants watched a silent video and ignored the tones.
    - **N2pc**: Participants were given a target color of pink or blue at the beginning of a
    trial block, and responded on each trial whether the gap in the target color square was
    on the top or bottom.
    - **N400**: On each trial, a red prime word was followed by a green target word.
    Participants responded whether the target word was semantically related or unrelated
    to the prime word.
    - **P3**: The letters A, B, C, D, and E were presented in random order (p = .2 for each
    letter). One letter was designated the target for a given block of trials, and the other
    4 letters were non-targets. Thus, the probability of the target category was .2, but the
    same physical stimulus served as a target in some blocks and a nontarget in others.
    Participants responded whether the letter presented on each trial was the target or a
    non-target for that block.
    - **LRP & ERN**: A central arrowhead pointing to the left or right was flanked on both
    sides by arrowheads that pointed in the same direction (congruent trials) or the opposite
    direction (incongruent trials). Participants indicated the direction of the central
    arrowhead on each trial with a left- or right-hand buttonpress.
    {_docstring_tail}
    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=1024.0,
            channel_types={"eeg": 30, "eog": 3},
            montage="standard_1020",
            hardware="Biosemi ActiveTwo",
            sensor_type="active Ag/AgCl",
            reference="CMS/DRL (PO1/PO2); single-ended recording",
            ground="CMS/DRL (PO1/PO2)",
            software="Presentation (Neurobehavioral Systems)",
            filters="fifth-order sinc low-pass filter, half-power cutoff at 204.8 Hz",
            line_freq=60.0,
            sensors=[
                "FP1",
                "F3",
                "F7",
                "FC3",
                "C3",
                "C5",
                "P3",
                "P7",
                "P9",
                "PO7",
                "PO3",
                "O1",
                "Oz",
                "Pz",
                "CPz",
                "FP2",
                "Fz",
                "F4",
                "F8",
                "FC4",
                "FCz",
                "Cz",
                "C4",
                "C6",
                "P4",
                "P8",
                "P10",
                "PO8",
                "PO4",
                "O2",
                "HEOG_left",
                "HEOG_right",
                "VEOG_lower",
            ],
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True, eog_channels=3, eog_type=["horizontal", "vertical"]
            ),
        ),
        participants=ParticipantMetadata(
            n_subjects=40,
            health_status="healthy",
            gender={"female": 25, "male": 15},
            age_mean=21.5,
            age_std=2.87,
            age_min=18,
            age_max=30,
            handedness={"right": 38, "left": 2},
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="p300",
            n_classes=2,
            class_labels=["Target", "NonTarget"],
            events={"Target": 1, "NonTarget": 2},
            trial_duration=1.0,
        ),
        documentation=DocumentationMetadata(
            doi="10.1016/j.neuroimage.2020.117465",
            associated_paper_doi="10.1016/j.neuroimage.2020.117465",
            data_url="https://doi.org/10.18115/D5JW4R",
            investigators=[
                "Emily S. Kappenman",
                "Jaclyn L. Farrens",
                "Wendy Zhang",
                "Andrew X. Stewart",
                "Steven J. Luck",
            ],
            senior_author="Steven J. Luck",
            institution="San Diego State University; University of California, Davis",
            institution_department="Department of Psychology",
            institution_address="San Diego, CA, 92120, USA",
            country="US",
            contact_info=["emily.kappenman@sdsu.edu"],
            ethics_approval=[
                "Approved by the Institutional Review Board at the University of California, Davis"
            ],
            funding=["NIH R01MH087450", "NIH R25MH080794"],
            acknowledgements=(
                "We thank Mike Blank and David Woods at Neurobehavioral Systems, Inc. "
                "for providing professional programming of the tasks in Presentation. "
                "Programming, data analysis, and manuscript preparation were made possible "
                "by NIH grants R01MH087450 and R25MH080794."
            ),
            how_to_acknowledge=(
                "Please cite: Kappenman et al. (2021). ERP CORE: An open resource "
                "for human event-related potential research. NeuroImage, 225, 117465. "
                "https://doi.org/10.1016/j.neuroimage.2020.117465"
            ),
            keywords=[
                "Event-related potentials",
                "EEG",
                "Data quality",
                "Open science",
                "Reproducibility",
            ],
            publication_year=2021,
            repository="Osf",
            license="CC-BY-4.0",
        ),
        sessions_per_subject=1,
        runs_per_session=1,
    )

    def __init__(
        self, task, subjects=None, sessions=None, *, return_all_modalities=False, **kwargs
    ):
        deprecated_renames = {"Task": "task"}
        resolved = _handle_deprecated_kwargs(kwargs, deprecated_renames, "ErpCore2021")
        task = resolved.get("task", task)

        if task == "N170":
            interval = (-0.2, 0.8)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "MMN":
            interval = (-0.2, 0.8)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "N2pc":
            interval = (-0.2, 0.8)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "P3":
            interval = (-0.2, 0.8)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "N400":
            interval = (-0.2, 0.8)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "ERN":
            interval = (-0.6, 0.4)
            events = {"Target": 1, "NonTarget": 2}
        elif task == "LRP":
            interval = (-0.8, 0.2)
            events = {"Target": 1, "NonTarget": 2}
        else:
            raise ValueError(f"Unknown task {task}")

        self.task = task

        super().__init__(
            subjects=list(range(1, 40 + 1)),
            sessions_per_subject=1,
            events=events,
            code=f"ErpCore2021-{task}",
            interval=interval,
            paradigm="p300",
            doi="10.1016/j.neuroimage.2020.117465",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )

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
        file_path = self.data_path(subject)[0]
        events_path = file_path.copy().update(suffix="events", extension=".tsv").fpath

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Read the subject's raw data and set the montage
            from mne_bids import read_raw_bids

            raw = read_raw_bids(bids_path=file_path, verbose=False)
            raw.load_data()  # Preload the data because read_raw_bids does not load it
            raw = raw.set_montage("colin27_1020", match_case=False)

        raw = self.handle_events_reading(events_path, raw)

        # Shift the stimulus event codes forward in time
        # to account for the LCD monitor delay
        # (26 ms on our monitor, as measured with a photosensor).
        if self.task in ("N170", "N2pc", "N400", "P3"):
            raw.annotations.onset = raw.annotations.onset + 0.026

        # There is only one session
        sessions = {"0": {"0": raw}}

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

        dataset_path, task = self._subject_root(
            subject, path=path, force_update=force_update, verbose=verbose
        )

        # Create a BIDSPath object for the subject
        from mne_bids import BIDSPath

        bids_path = BIDSPath(
            subject=f"{subject:03d}",
            task=task,
            suffix="eeg",
            datatype="eeg",
            root=dataset_path,
        )

        subject_paths = [bids_path]

        return subject_paths

    @property
    def _nemar_task(self):
        """The ``task-`` label of this component in the NEMAR deposit."""
        return _NEMAR_TASK.get(self.task, self.task)

    @staticmethod
    def _has_recording(root, subject, task):
        """Whether ``root`` holds the files one recording is read from."""
        eeg_dir = Path(root) / f"sub-{subject:03d}" / "eeg"
        stem = f"sub-{subject:03d}_task-{task}_"
        return all(
            (eeg_dir / (stem + suffix)).is_file() for suffix in _BIDS_RECORDING_SUFFIXES
        )

    def _nemar_root(self, path=None):
        # One store for all seven classes: ERN and LRP read the same files.
        root = Path(dl.get_dataset_path("ERPCORE2021", path))
        return root / DATASET_FOLDER / self.nemar_id

    def _upstream_root(self, subject, path=None):
        """The local upstream copy holding this subject's recording, or None."""
        root = Path(dl.get_dataset_path("ERPCORE2021", path)) / DATASET_FOLDER
        legacy_root = root.parent / DATASET_PARAMS[self.task]["folder_name"]
        for candidate in (root, legacy_root):
            if self._has_recording(candidate, subject, self.task):
                return candidate
        return None

    def _download_nemar(
        self,
        subject,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
        *,
        session=None,
        run=None,
    ):
        """Fetch one subject's recording of this component from NEMAR.

        The deposit is raw BIDS without ``sourcedata/``: select the subject's
        files of this component's task, plus its task-independent
        ``electrodes.tsv`` / ``coordsystem.json``, which a task filter alone
        would drop.
        """
        label = self._nemar_subject(subject)
        task_filters = {"task": self._nemar_task}
        if session is not None:
            task_filters["session"] = dl._merge_bids_filter(
                (self.nemar_bids_filters or {}).get("session"),
                session,
                prefix="ses",
                name="sessions",
            )
        if run is not None:
            task_filters["run"] = dl._merge_bids_filter(
                (self.nemar_bids_filters or {}).get("run"), run, prefix="run", name="runs"
            )
        for filters in (task_filters, {"suffix": _NEMAR_SUBJECT_SIDECARS}):
            root = dl.nemar_dl(
                self.nemar_id,
                "ERPCORE2021",
                path=path,
                force_update=force_update,
                subject=label,
                verbose=verbose,
                **filters,
            )
        return root

    def _prefetch_nemar_sourcedata(self, subjects, verbose=None):
        # nm000132 has no sourcedata/: data_path reads its raw BIDS files.
        return None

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
        """Download the subjects' recordings of this component.

        Unlike most mirrored datasets, the NEMAR deposit (``nm000132``) is the
        raw BIDS dataset itself (no ``sourcedata/``), so this fetches the same
        files :meth:`data_path` reads, with the provider policy described
        there.
        """
        subjects = self.subject_list if subject_list is None else subject_list
        if sessions is None and runs is None:
            for subject in subjects:
                self.data_path(
                    subject, path=path, force_update=force_update, verbose=verbose
                )
            return
        if sessions is not None:
            sessions = dl._normalize_bids_entity_values(sessions, "ses", name="sessions")
        if runs is not None:
            runs = dl._normalize_bids_entity_values(runs, "run", name="runs")
        provider = get_download_provider()
        if provider == "upstream":
            raise ValueError(
                "Session/run-level lazy download is not supported when "
                "download provider is 'upstream'."
            )
        extra_kwargs = {}
        if sessions is not None:
            extra_kwargs["session"] = sessions
        if runs is not None:
            extra_kwargs["run"] = runs
        for subject in subjects:
            try:
                self._download_nemar(
                    subject,
                    path=path,
                    force_update=force_update,
                    verbose=verbose,
                    **extra_kwargs,
                )
            except dl.NemarDownloadError as exc:
                if provider == "nemar" or dl._is_nemar_selection_error(exc):
                    raise
                warnings.warn(
                    f"Could not fetch {self.code} subject {subject} from NEMAR "
                    f"({self.nemar_id}); downloading it from OSF instead "
                    "(session/run filters are not applied on upstream fallback). "
                    f"Original error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.download_by_subject(
                    subject=subject, path=path, force_update=force_update
                )

    def _subject_root(self, subject, path=None, force_update=False, verbose=None):
        """Return ``(bids_root, task)`` holding the subject's recording.

        The NEMAR deposit ``nm000132`` is the ERP CORE BIDS dataset itself:
        its EEGLAB files and events are the upstream OSF files (the ERN and
        LRP components read its shared ``task-flankers`` recording), so it
        serves loads unless the provider is ``"upstream"``. With ``"auto"``
        a local upstream copy is reused without a download, and a NEMAR
        failure falls back to OSF with a warning; ``"nemar"`` makes it fatal.
        """
        provider = get_download_provider()
        if provider != "upstream":
            nemar_root = self._nemar_root(path)
            if not force_update and self._has_recording(
                nemar_root, subject, self._nemar_task
            ):
                return nemar_root, self._nemar_task
            upstream_root = self._upstream_root(subject, path)
            if provider == "auto" and not force_update and upstream_root is not None:
                return upstream_root, self.task
            try:
                root = self._download_nemar(
                    subject, path=path, force_update=force_update, verbose=verbose
                )
            except dl.NemarDownloadError as exc:
                if provider == "nemar":
                    raise
                warnings.warn(
                    f"Could not fetch {self.code} subject {subject} from NEMAR "
                    f"({self.nemar_id}); downloading it from OSF instead. "
                    f"Original error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                if self._has_recording(root, subject, self._nemar_task):
                    return Path(root), self._nemar_task
                if provider == "nemar":
                    raise dl.NemarDownloadError(
                        f"NEMAR dataset {self.nemar_id} has no task-"
                        f"{self._nemar_task} recording for subject {subject}."
                    )
                warnings.warn(
                    f"NEMAR dataset {self.nemar_id} has no task-{self._nemar_task} "
                    f"recording for {self.code} subject {subject}; downloading it "
                    "from OSF instead.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        root = self.download_by_subject(
            subject=subject, path=path, force_update=force_update
        )
        return Path(root), self.task

    def download_by_subject(self, subject, path=None, force_update=False):
        """
        Download the subject's files into the combined BIDS dataset.

        ERP CORE is one BIDS dataset whose components are separated by the
        ``task-`` entity, so all seven classes share a single root
        (``MNE-erpcore2021-data``); the per-component filenames never collide
        because each carries its task. A pre-existing download in the legacy
        one-dataset-per-component layout is reused as-is instead of
        re-fetching.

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
            The BIDS root containing the subject's files.
        """
        if path is not None:
            root = Path(path) / DATASET_FOLDER
        else:
            root = Path(dl.get_dataset_path("ERPCORE2021", path)) / DATASET_FOLDER

        # Reuse a legacy per-component download when it already has this
        # subject and the combined root does not, so existing caches keep
        # working without a re-download.
        subject_dir = f"sub-{subject:03d}"
        legacy_root = root.parent / DATASET_PARAMS[self.task]["folder_name"]
        if (
            not force_update
            and not (root / subject_dir).is_dir()
            and (legacy_root / subject_dir).is_dir()
        ):
            return legacy_root

        # checking it there is manifest file in the dataset folder.
        dl.download_if_missing(
            root / "erpcore_manifest.csv", _manifest_link, force_update=force_update
        )

        manifest = pd.read_csv(root / "erpcore_manifest.csv")

        manifest_task = manifest[manifest["component"].str.upper() == self.task.upper()]

        subject_index = manifest_task["participant_id"] == f"sub-{subject:03d}"
        dataset_index = pd.isna(manifest_task["participant_id"])

        manifest_subject = manifest_task[(subject_index | dataset_index)]

        manifest_subject = manifest_subject.copy()
        manifest_subject["local_path"] = manifest_subject["local_path"].str.replace(
            f"erpcore/{self.task}/", ""
        )

        for _, row in tqdm.tqdm(manifest_subject.iterrows()):
            dl.download_if_missing(
                root / row["local_path"],
                row["url"],
                warn_missing=False,
                force_update=force_update,
            )

        return root

    def events_path(self, subject):
        """
        Get the path to the events file for a given subject.

        Parameters
        ----------
        subject : int
            The subject number for which to get the events file path.

        Returns
        -------
        str
            The path to the events file.
        """
        # Get the BIDSPath object for the subject
        bids_path = self.data_path(subject)[0]
        # Construct the path to the events file
        events_path = os.path.join(
            bids_path.directory,
            bids_path.update(suffix="events", extension=".tsv").basename,
        )
        return events_path

    def handle_events_reading(self, events_path, raw):
        """Read associated events.tsv and populate raw with annotations.

        Parameters
        ----------
        events_path : str
            The path to the events file.
        raw : mne.io.Raw
            The raw EEG data object.

        Returns
        -------
        mne.io.Raw
            The updated raw EEG data object with annotations.
        """

        events_df = pd.read_csv(events_path, sep="\t")

        # Encode the events
        event_category, mapping = self.encoding(events_df=events_df)

        # Create the event array using the sample column and the encoded
        # event categories. Encodings that drop rows (e.g. N170) return a
        # Series indexed by the surviving rows; align samples to it.
        if hasattr(event_category, "index"):
            samples = events_df.loc[event_category.index, "sample"].values
            event_category = event_category.values
        else:
            samples = events_df["sample"].values
        events = np.column_stack((samples, np.zeros(len(event_category)), event_category))

        # Create and set annotations from the events
        annotations = mne.annotations_from_events(
            events, sfreq=raw.info["sfreq"], event_desc=mapping
        )
        raw.set_annotations(annotations)

        return raw

    @staticmethod
    def _filter_flanker_events(events_df):
        """Filter flankers events while preserving original row indices."""
        df = events_df.copy()
        if (
            len(df) >= 2
            and df.iloc[0]["trial_type"] == "response"
            and df.iloc[1]["trial_type"] == "response"
        ):
            df = df.drop(df.index[:2])
        if len(df) >= 1 and df.iloc[0]["trial_type"] == "response":
            df = df.drop(df.index[0])
        if (
            len(df) >= 2
            and df.iloc[-1]["trial_type"] == "response"
            and df.iloc[-2]["trial_type"] == "response"
        ):
            df = df.drop(df.index[-1])
        df = df[df["value"].isin([111, 112, 121, 122, 211, 212, 221, 222])]
        return df[df["trial_type"] != "STATUS"]

    @staticmethod
    @abstractmethod
    def encode_event(row: str):
        """
        Encode a single event values based on the task-specific criteria.

        Parameters
        ----------
        row : :class:`pandas.Series`
            A row of the events DataFrame.

        Returns
        -------
        str
            Encoded event value.
        """

    @abstractmethod
    def encoding(self, events_df):
        """
        Encode the column value in the events DataFrame.

        Parameters
        ----------
        events_df : :class:`pandas.DataFrame`
            DataFrame containing the events information.

        Returns
        -------
        tuple
            A tuple containing the encoded event values and the mapping dictionary.
        """


class ErpCore2021_N170(ErpCore2021):
    __doc__ = f"""N170 events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    Subjects viewed faces and objects to elicit the N170 component. In this task,
    an image of a face, car, scrambled face, or scrambled car was presented on each trial in
    the center of the screen, and participants responded whether the stimulus was an “object”
    (face or car) or a “texture” (scrambled face or scrambled car).
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "N170"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "N170")

    @staticmethod
    def encode_event(row):
        value = row["value"]
        # Stimulus - faces
        if 1 <= value <= 40:
            return "Stimulus - faces"
        elif 41 <= value <= 80:
            return "Stimulus - cars"
        elif 101 <= value <= 140:
            return "Stimulus - scrambled faces"
        elif 141 <= value <= 180:
            return "Stimulus - scrambled cars"

    def encoding(self, events_df):
        # Drop rows corresponding to the responses
        events_df = events_df.drop(events_df[events_df["value"].isin([201, 202])].index)

        # Drop rows which correspond to trial_type = STATUS
        events_df = events_df.drop(events_df[events_df["trial_type"] == "STATUS"].index)

        # Apply the encoding function to each row
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        mapping = {
            "Stimulus - faces": "Target",
            "Stimulus - cars": "NonTarget",
            "Stimulus - scrambled faces": "NonTarget",
            "Stimulus - scrambled cars": "NonTarget",
        }
        # Return the Series (not .values): its index identifies the rows
        # that survived the drops above, which handle_events_reading
        # aligns the sample column to.
        return encoded_column, mapping


class ErpCore2021_MMN(ErpCore2021):
    __doc__ = f"""MMN events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    Subjects were exposed to a sequence of auditory stimuli to evoke the mismatch
    negativity response, indicating automatic detection of deviant sounds.  Standard tones
    (presented at 80 dB, with p = .8) and deviant tones (presented at 70 dB, with p = .2)
    were presented over speakers while participants watched a silent video and ignored the tones.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "MMN"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "MMN")

    @staticmethod
    def encode_event(row):
        value = row["value"]
        if value == 80:
            return "Stimulus - standard"
        elif value == 180:
            return "Stimulus - first stream of standards"
        elif value == 70:
            return "Stimulus - deviant"

    def encoding(self, events_df):
        # Remove rows which correspond to trial_type = STATUS
        events_df = events_df.drop(events_df[events_df["trial_type"] == "STATUS"].index)
        # Apply the encoding function to each row
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        mapping = {
            "Stimulus - standard": "Target",
            "Stimulus - first stream of standards": "Target",
            "Stimulus - deviant": "NonTarget",
        }

        # Preserve Series index for sample alignment in handle_events_reading.
        return encoded_column, mapping


class ErpCore2021_N2pc(ErpCore2021):
    __doc__ = f"""N2pc events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    Participants were given a target color of pink or blue at the beginning of a
    trial block, and responded on each trial whether the gap in the target color square was
    on the top or bottom.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "N2pc"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "N2pc")

    @staticmethod
    def encode_event(row):
        value = row["value"]

        if value == 111:
            return "Stimulus - target blue, target left, gap at top"
        elif value == 112:
            return "Stimulus - target blue, target left, gap at bottom"
        elif value == 211:
            return "Stimulus - target pink, target left, gap at top"
        elif value == 212:
            return "Stimulus - target pink, target left, gap at bottom"
        elif value == 121:
            return "Stimulus - target blue, target right, gap at top"
        elif value == 122:
            return "Stimulus - target blue, target right, gap at bottom"
        elif value == 221:
            return "Stimulus - target pink, target right, gap at top"
        elif value == 222:
            return "Stimulus - target pink, target right, gap at bottom"

    def encoding(self, events_df):
        # Drop rows corresponding to the responses
        events_df = events_df.drop(events_df[events_df["value"].isin([201, 202])].index)

        # Drop rows which correspond to trial_type = STATUS
        events_df = events_df.drop(events_df[events_df["trial_type"] == "STATUS"].index)

        # Apply the encoding function to each row
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        # Target : Stimulus with target at left,
        # NonTarget : Stimulus with target at right

        mapping = {
            "Stimulus - target blue, target left, gap at top": "Target",
            "Stimulus - target blue, target left, gap at bottom": "Target",
            "Stimulus - target pink, target left, gap at top": "Target",
            "Stimulus - target pink, target left, gap at bottom": "Target",
            "Stimulus - target blue, target right, gap at top": "NonTarget",
            "Stimulus - target blue, target right, gap at bottom": "NonTarget",
            "Stimulus - target pink, target right, gap at top": "NonTarget",
            "Stimulus - target pink, target right, gap at bottom": "NonTarget",
        }

        # Preserve Series index for sample alignment in handle_events_reading.
        return encoded_column, mapping


class ErpCore2021_P3(ErpCore2021):
    __doc__ = f"""P3 events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    The letters A, B, C, D, and E were presented in random order (p = .2 for each
    letter). One letter was designated the target for a given block of trials, and the other
    4 letters were non-targets. Thus, the probability of the target category was .2, but the
    same physical stimulus served as a target in some blocks and a nontarget in others.
    Participants responded whether the letter presented on each trial was the target or a
    non-target for that block.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "P3"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "P3")

    @staticmethod
    # Keeping only the stimulus without the response
    def encode_event(row):
        value = row["value"]
        if value == 11:
            return "Stimulus - block target A, trial stimulus A"
        elif value == 22:
            return "Stimulus - block target B, trial stimulus B"
        elif value == 33:
            return "Stimulus - block target C, trial stimulus C"
        elif value == 44:
            return "Stimulus - block target D, trial stimulus D"
        elif value == 55:
            return "Stimulus - block target E, trial stimulus E"
        elif value == 21:
            return "Stimulus - block target B, trial stimulus A"
        elif value == 31:
            return "Stimulus - block target C, trial stimulus A"
        elif value == 41:
            return "Stimulus - block target D, trial stimulus A"
        elif value == 51:
            return "Stimulus - block target E, trial stimulus A"
        elif value == 12:
            return "Stimulus - block target A, trial stimulus B"
        elif value == 32:
            return "Stimulus - block target C, trial stimulus B"
        elif value == 42:
            return "Stimulus - block target D, trial stimulus B"
        elif value == 52:
            return "Stimulus - block target E, trial stimulus B"
        elif value == 13:
            return "Stimulus - block target A, trial stimulus C"
        elif value == 23:
            return "Stimulus - block target B, trial stimulus C"
        elif value == 43:
            return "Stimulus - block target D, trial stimulus C"
        elif value == 53:
            return "Stimulus - block target E, trial stimulus C"
        elif value == 14:
            return "Stimulus - block target A, trial stimulus D"
        elif value == 24:
            return "Stimulus - block target B, trial stimulus D"
        elif value == 34:
            return "Stimulus - block target C, trial stimulus D"
        elif value == 54:
            return "Stimulus - block target E, trial stimulus D"
        elif value == 15:
            return "Stimulus - block target A, trial stimulus E"
        elif value == 25:
            return "Stimulus - block target B, trial stimulus E"
        elif value == 35:
            return "Stimulus - block target C, trial stimulus E"
        elif value == 45:
            return "Stimulus - block target D, trial stimulus E"

    def encoding(self, events_df):
        # Drop rows corresponding to the responses
        events_df = events_df.drop(events_df[events_df["value"].isin([201, 202])].index)

        # Drop rows which correspond to trial_type = STATUS
        events_df = events_df.drop(events_df[events_df["trial_type"] == "STATUS"].index)

        # Apply the encoding function to each row
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        # Target : Stimulus matching the target letter,
        # NonTarget : Stimulus not matching the target letter
        mapping = {
            "Stimulus - block target A, trial stimulus A": "Target",
            "Stimulus - block target B, trial stimulus B": "Target",
            "Stimulus - block target C, trial stimulus C": "Target",
            "Stimulus - block target D, trial stimulus D": "Target",
            "Stimulus - block target E, trial stimulus E": "Target",
            "Stimulus - block target B, trial stimulus A": "NonTarget",
            "Stimulus - block target C, trial stimulus A": "NonTarget",
            "Stimulus - block target D, trial stimulus A": "NonTarget",
            "Stimulus - block target E, trial stimulus A": "NonTarget",
            "Stimulus - block target A, trial stimulus B": "NonTarget",
            "Stimulus - block target C, trial stimulus B": "NonTarget",
            "Stimulus - block target D, trial stimulus B": "NonTarget",
            "Stimulus - block target E, trial stimulus B": "NonTarget",
            "Stimulus - block target A, trial stimulus C": "NonTarget",
            "Stimulus - block target B, trial stimulus C": "NonTarget",
            "Stimulus - block target D, trial stimulus C": "NonTarget",
            "Stimulus - block target E, trial stimulus C": "NonTarget",
            "Stimulus - block target A, trial stimulus D": "NonTarget",
            "Stimulus - block target B, trial stimulus D": "NonTarget",
            "Stimulus - block target C, trial stimulus D": "NonTarget",
            "Stimulus - block target E, trial stimulus D": "NonTarget",
            "Stimulus - block target A, trial stimulus E": "NonTarget",
            "Stimulus - block target B, trial stimulus E": "NonTarget",
            "Stimulus - block target C, trial stimulus E": "NonTarget",
            "Stimulus - block target D, trial stimulus E": "NonTarget",
        }

        # Preserve Series index for sample alignment in handle_events_reading.
        return encoded_column, mapping


class ErpCore2021_N400(ErpCore2021):
    __doc__ = f"""N400 events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    On each trial, a red prime word was followed by a green target word.
    Participants responded whether the target word was semantically related or unrelated
    to the prime word.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "N400"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "N400")

    @staticmethod
    def encode_event(row):
        # We removed the stimulus corresponding to the prime word
        # and only kept the stimulus corresponding to the target word
        value = row["value"]
        if value == 211:
            return "Stimulus - target word, related word pair, list 1"
        elif value == 212:
            return "Stimulus - target word, related word pair, list 2"
        elif value == 221:
            return "Stimulus - target word, unrelated word pair, list 1"
        elif value == 222:
            return "Stimulus - target word, unrelated word pair, list 2"

    def encoding(self, events_df):
        events_df = events_df.copy()
        # Drop rows corresponding to the responses
        events_df = events_df.drop(
            events_df[events_df["value"].isin([111, 112, 121, 122, 201, 202])].index
        )

        # Drop rows which correspond to trial_type = STATUS
        events_df = events_df.drop(events_df[events_df["trial_type"] == "STATUS"].index)

        # Apply the encoding function to each row
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        # Target : Stimulus - related word pair,
        # NonTarget : Stimulus - unrelated word pair
        mapping = {
            "Stimulus - target word, related word pair, list 1": "Target",
            "Stimulus - target word, related word pair, list 2": "Target",
            "Stimulus - target word, unrelated word pair, list 1": "NonTarget",
            "Stimulus - target word, unrelated word pair, list 2": "NonTarget",
        }

        # Preserve Series index for sample alignment in handle_events_reading.
        return encoded_column, mapping


class ErpCore2021_ERN(ErpCore2021):
    __doc__ = f"""ERN events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    A central arrowhead pointing to the left or right was flanked on both
    sides by arrowheads that pointed in the same direction (congruent trials) or the opposite
    direction (incongruent trials). Participants indicated the direction of the central
    arrowhead on each trial with a left- or right-hand buttonpress.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "flankers"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "ERN")

    @staticmethod
    def encode_event(row):
        # We only kept the stimulus corresponding to the response
        value = row["value"]
        if value == 111:
            return "Response - left, compatible flankers, target left"
        elif value == 121:
            return "Response - left, incompatible flankers, target left"
        elif value == 212:
            return "Response - right, compatible flankers, target right"
        elif value == 222:
            return "Response - right, incompatible flankers, target right"
        elif value == 112:
            return "Response - left, compatible flankers, target right"
        elif value == 122:
            return "Response - left, incompatible flankers, target right"
        elif value == 211:
            return "Response - right, compatible flankers, target left"
        elif value == 221:
            return "Response - right, incompatible flankers, target left"

    def encoding(self, events_df):
        events_df = self._filter_flanker_events(events_df)
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        # Target: Correct response
        # NonTarget: Incorrect response,
        mapping = {
            "Response - left, compatible flankers, target left": "Target",
            "Response - left, incompatible flankers, target left": "Target",
            "Response - right, compatible flankers, target right": "Target",
            "Response - right, incompatible flankers, target right": "Target",
            "Response - left, compatible flankers, target right": "NonTarget",
            "Response - left, incompatible flankers, target right": "NonTarget",
            "Response - right, compatible flankers, target left": "NonTarget",
            "Response - right, incompatible flankers, target left": "NonTarget",
        }

        return encoded_column, mapping


class ErpCore2021_LRP(ErpCore2021):
    __doc__ = f"""LRP events of the ERP CORE dataset by Kappenman et al. 2020.
    {_docstring_head}
    **Experimental procedure**:
    A central arrowhead pointing to the left or right was flanked on both
    sides by arrowheads that pointed in the same direction (congruent trials) or the opposite
    direction (incongruent trials). Participants indicated the direction of the central
    arrowhead on each trial with a left- or right-hand buttonpress.
    {_docstring_tail}
    """

    nemar_id = "nm000132"
    nemar_bids_filters = {"task": "flankers"}
    nemar_subject_template = "{subject:03d}"
    __init__ = partialmethod(ErpCore2021.__init__, "LRP")

    @staticmethod
    def encode_event(row):
        # We only kept the stimulus corresponding to the response
        value = row["value"]
        if value == 111:
            return "Response - left, compatible flankers, target left"
        elif value == 121:
            return "Response - left, incompatible flankers, target left"
        elif value == 212:
            return "Response - right, compatible flankers, target right"
        elif value == 222:
            return "Response - right, incompatible flankers, target right"
        elif value == 112:
            return "Response - left, compatible flankers, target right"
        elif value == 122:
            return "Response - left, incompatible flankers, target right"
        elif value == 211:
            return "Response - right, compatible flankers, target left"
        elif value == 221:
            return "Response - right, incompatible flankers, target left"

    def encoding(self, events_df):
        events_df = self._filter_flanker_events(events_df)
        encoded_column = events_df.apply(self.encode_event, axis=1)

        # Create the mapping dictionary
        # Target: Response - left
        # NonTarget: Response - right
        mapping = {
            "Response - left, compatible flankers, target left": "Target",
            "Response - left, incompatible flankers, target left": "Target",
            "Response - left, compatible flankers, target right": "Target",
            "Response - left, incompatible flankers, target right": "Target",
            "Response - right, compatible flankers, target right": "NonTarget",
            "Response - right, incompatible flankers, target right": "NonTarget",
            "Response - right, compatible flankers, target left": "NonTarget",
            "Response - right, incompatible flankers, target left": "NonTarget",
        }

        return encoded_column, mapping
