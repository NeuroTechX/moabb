"""Physionet Motor imagery dataset."""

import re
import warnings
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import mne
import numpy as np
from mne.io import read_raw_edf

from moabb.datasets import download as dl
from moabb.datasets.base import BaseDataset
from moabb.datasets.download import data_dl, get_dataset_path, nemar_dl
from moabb.datasets.metadata.schema import (
    AcquisitionMetadata,
    DatasetMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    Tags,
)
from moabb.datasets.utils import stim_channels_with_selected_ids
from moabb.utils import _handle_deprecated_kwargs, get_download_provider


BASE_URL = _RELEASE_URL = "https://physionet.org/files/eegmmidb/1.0.0/"

# Sampling rate of 106 of the 109 subjects; the 128 Hz runs of subjects 88, 92
# and 100 are resampled to it.
_SFREQ = 160.0
_UNSET = object()


@lru_cache(maxsize=1)
def _eegbci_checksums():
    """Read the version 1.0.0 EDF checksums when MNE ships the registry."""
    registry = files("mne").joinpath("data", "eegbci_checksums.txt")
    checksums = {}
    try:
        with registry.open(encoding="utf-8") as entries:
            for line in entries:
                fields = line.split()
                if len(fields) >= 2 and fields[0].endswith(".edf"):
                    checksums[fields[0]] = fields[1]
    except FileNotFoundError:
        pass
    return checksums


class PhysionetMI(BaseDataset):
    """Physionet Motor Imagery dataset.

    Physionet MI dataset: https://physionet.org/content/eegmmidb/1.0.0/
    (dataset DOI 10.13026/C28G6P, released on PhysioNet in 2009).

    This data set consists of over 1500 one- and two-minute EEG recordings,
    obtained from 109 volunteers [2]_. The only associated publication is the
    BCI2000 platform paper [1]_, which describes the recording software, not
    this experiment; the protocol below is taken from the PhysioNet record.

    Subjects performed different motor/imagery tasks while 64-channel EEG were
    recorded using the BCI2000 system (http://www.bci2000.org) [1]_.
    Each subject performed 14 experimental runs: two one-minute baseline runs
    (one with eyes open, one with eyes closed), and three two-minute runs of
    each of the four following tasks:

    1. A target appears on either the left or the right side of the screen.
       The subject opens and closes the corresponding fist until the target
       disappears. Then the subject relaxes.

    2. A target appears on either the left or the right side of the screen.
       The subject imagines opening and closing the corresponding fist until
       the target disappears. Then the subject relaxes.

    3. A target appears on either the top or the bottom of the screen.
       The subject opens and closes either both fists (if the target is on top)
       or both feet (if the target is on the bottom) until the target
       disappears. Then the subject relaxes.

    4. A target appears on either the top or the bottom of the screen.
       The subject imagines opening and closing either both fists
       (if the target is on top) or both feet (if the target is on the bottom)
       until the target disappears. Then the subject relaxes.

    .. note::
        Subjects 88, 92 and 100 were recorded at 128 Hz instead of 160 Hz like
        all other subjects (every imagery and execution run of these three
        subjects; checked on every released file of those runs). MOABB
        paradigms stack every subject into one array, so the loader resamples
        any run that is not at 160 Hz to 160 Hz, and all 109 subjects can be
        loaded together. The signals of subjects 88, 92 and 100 therefore hold
        no content above 64 Hz.

    .. note::
        Files are fetched from the byte-identical AWS Open Data mirror
        (``https://physionet-open.s3.amazonaws.com``) first, because
        ``physionet.org`` often serves this dataset at tens of kB/s and times
        out. On any mirror error the loader falls back to ``physionet.org``.
        Set ``MOABB_S3_MIRROR=0`` to always use ``physionet.org``. For a full
        bulk copy, ``s5cmd --no-sign-request sync
        "s3://physionet-open/eegmmidb/1.0.0/*"
        $MNE_DATA/MNE-eegbci-data/files/eegmmidb/1.0.0/`` fills the same
        layout the loader expects.

    .. note::
        The PhysioNet record and the EDF headers state no reference or ground
        electrode, and the BCI2000 paper [1]_ describes the recording
        software, not this experiment, so ``reference`` and ``ground`` are
        left unset. The Wadsworth Center's other 64-channel recordings of the
        period were referenced to an electrode on the right ear, among them a
        closely related movement and imagery study at 128 Hz [3]_ and a 160 Hz
        study co-authored by W. A. Sarnacki [4]_, who collected these data.
        The released signals agree: T10 has lower variance than T9 in 100 to
        105 of the 109 subjects (runs 1, 2 and 4), and the right-minus-left
        difference shrinks toward the midline, as a single reference near the
        right ear would make it. The 64 channels are full rank, so no average
        reference was applied before release.

    Parameters
    ----------

    imagined: bool (default True)
        if True, return runs corresponding to motor imagination.

    executed: bool (default False)
        if True, return runs corresponding to motor execution.

    references
    ----------

    .. [1] Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N. and
           Wolpaw, J.R., 2004. BCI2000: a general-purpose brain-computer
           interface (BCI) system. IEEE Transactions on biomedical engineering,
           51(6), pp.1034-1043.

    .. [2] Goldberger, A.L., Amaral, L.A., Glass, L., Hausdorff, J.M., Ivanov,
           P.C., Mark, R.G., Mietus, J.E., Moody, G.B., Peng, C.K., Stanley,
           H.E. and PhysioBank, P., PhysioNet: components of a new research
           resource for complex physiologic signals Circulation 2000 Volume
           101 Issue 23 pp. E215–E220.

    .. [3] McFarland, D.J., Miner, L.A., Vaughan, T.M. and Wolpaw, J.R., 2000.
           Mu and beta rhythm topographies during motor imagery and actual
           movements. Brain Topography, 12(3), pp.177-186.
           https://doi.org/10.1023/A:1023437823106

    .. [4] McFarland, D.J., Krusienski, D.J., Sarnacki, W.A. and Wolpaw, J.R.,
           2008. Emulation of computer mouse control with a noninvasive
           brain-computer interface. Journal of Neural Engineering, 5(2),
           pp.101-110. https://doi.org/10.1088/1741-2560/5/2/001
    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=_SFREQ,
            channel_types={"eeg": 64},
            software="BCI2000",
            reference=None,
            ground=None,
            sensors=[
                "FC5",
                "FC3",
                "FC1",
                "FCz",
                "FC2",
                "FC4",
                "FC6",
                "C5",
                "C3",
                "C1",
                "Cz",
                "C2",
                "C4",
                "C6",
                "CP5",
                "CP3",
                "CP1",
                "CPz",
                "CP2",
                "CP4",
                "CP6",
                "Fp1",
                "Fpz",
                "Fp2",
                "AF7",
                "AF3",
                "AFz",
                "AF4",
                "AF8",
                "F7",
                "F5",
                "F3",
                "F1",
                "Fz",
                "F2",
                "F4",
                "F6",
                "F8",
                "FT7",
                "FT8",
                "T7",
                "T8",
                "T9",
                "T10",
                "TP7",
                "TP8",
                "P7",
                "P5",
                "P3",
                "P1",
                "Pz",
                "P2",
                "P4",
                "P6",
                "P8",
                "PO7",
                "PO3",
                "POz",
                "PO4",
                "PO8",
                "O1",
                "Oz",
                "O2",
                "Iz",
            ],
            line_freq=60.0,
            sensor_type="EEG",
            montage="standard_1005",
        ),
        participants=ParticipantMetadata(
            n_subjects=109, health_status="healthy", species="human"
        ),
        experiment=ExperimentMetadata(
            trial_duration=3.0,
            events={"left_hand": 2, "right_hand": 3, "feet": 5, "hands": 4, "rest": 1},
            paradigm="imagery",
            n_classes=5,
            class_labels=["left_hand", "right_hand", "feet", "hands", "rest"],
            study_design="14 runs per subject: two one-minute baseline recordings (eyes open, eyes closed) followed by three repetitions of four two-minute task conditions (executed/imagined unilateral fist movements to left/right targets; executed/imagined bilateral fists/feet movements to top/bottom targets)",
            stimulus_type="cue-based",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="cued",
        ),
        documentation=DocumentationMetadata(
            doi="10.13026/C28G6P",
            associated_paper_doi="10.1109/TBME.2004.827072",
            related_paper_dois=["10.1023/A:1023437823106", "10.1088/1741-2560/5/2/001"],
            investigators=[
                "Gerwin Schalk",
                "W. A. Sarnacki",
                "Aditya Joshi",
                "Dennis J. McFarland",
                "Jonathan R. Wolpaw",
            ],
            institution="Wadsworth Center, New York State Department of Health",
            country="US",
            publication_year=2009,
            senior_author="Jonathan R. Wolpaw",
            institution_address="Albany, New York, USA",
            institution_department="BCI R&D Program",
            funding=["NIH/NIBIB grants EB006356 and EB00856"],
            contact_info=["schalk@wadsworth.org"],
            keywords=[
                "brain-computer interface (BCI)",
                "electroencephalography (EEG)",
                "motor imagery",
                "motor execution",
            ],
            license="ODC-By-1.0",
            repository="Physionet",
            data_url="https://physionet.org/content/eegmmidb/1.0.0/",
            how_to_acknowledge="Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P; additionally cite Schalk et al. (2004) BCI2000, IEEE TBME 51(6):1034-1043.",
        ),
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Motor Imagery"]),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=["left_hand", "right_hand", "hands", "feet", "rest"],
        ),
        sessions_per_subject=1,
        runs_per_session=6,
        data_processed=False,
        file_format="edf",
    )
    nemar_id = "on004362"
    nemar_subject_template = "{subject:03d}"

    def __init__(
        self,
        imagined=True,
        executed=False,
        subjects=None,
        sessions=None,
        *,
        return_all_modalities=False,
        **kwargs,
    ):
        deprecated_renames = {"Imagined": "imagined", "Executed": "executed"}
        resolved = _handle_deprecated_kwargs(
            kwargs, deprecated_renames, "PhysionetMotorImagery"
        )
        imagined = resolved.get("imagined", imagined)
        executed = resolved.get("executed", executed)

        super().__init__(
            subjects=list(range(1, 110)),
            sessions_per_subject=1,
            events={"left_hand": 2, "right_hand": 3, "feet": 5, "hands": 4, "rest": 1},
            code="PhysionetMotorImagery",
            # website does not specify how long the trials are, but the
            # interval between 2 trial is 4 second.
            interval=[0, 3],
            paradigm="imagery",
            doi="10.13026/C28G6P",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )
        self.events = {"left_hand": 2, "right_hand": 3, "feet": 5, "hands": 4, "rest": 1}
        self.imagined = imagined
        self.executed = executed
        self.feet_runs = []
        self.hand_runs = []

        if imagined:
            self.feet_runs += [6, 10, 14]
            self.hand_runs += [4, 8, 12]

        if executed:
            self.feet_runs += [5, 9, 13]
            self.hand_runs += [3, 7, 11]

    def _prefetch_nemar_sourcedata(self, subjects, verbose=None):
        # on004362 is a raw BIDS mirror with no sourcedata/: _load_one_run
        # reads its raw EEGLAB files directly.
        return None

    def _nemar_bids_path(self, root, subject, run):
        import mne_bids

        subj_label = self._nemar_subject(subject)
        for run_label in (str(run), f"{run:02d}"):
            bp = mne_bids.BIDSPath(
                subject=subj_label,
                task="motion",
                run=run_label,
                datatype="eeg",
                suffix="eeg",
                extension=".set",
                root=root,
            )
            if bp.fpath.is_file():
                return bp
        return mne_bids.BIDSPath(
            subject=subj_label,
            task="motion",
            run=str(run),
            datatype="eeg",
            suffix="eeg",
            extension=".set",
            root=root,
        )

    def _has_nemar_runs(self, root, subject, runs):
        root = Path(root)
        for run in runs:
            bp = self._nemar_bids_path(root, subject, run)
            if not bp.fpath.is_file():
                return False
            rel = bp.fpath.relative_to(root).as_posix()
            if dl._missing_companions(root, [rel]):
                return False
        return True

    def _has_local_upstream_runs(self, subject, runs, path=None):
        root = Path(get_dataset_path("EEGBCI", path)) / "MNE-eegbci-data"
        for run in runs:
            file_part = f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"
            if not Path(dl._url_to_local_path(BASE_URL + file_part, root)).is_file():
                return False
        return True

    def _mirror_root(self, subject, runs, path=None, force_update=False, verbose=None):
        provider = get_download_provider()
        if provider == "upstream" or not runs:
            return None
        target = (
            Path(get_dataset_path(self.code, path))
            / f"MNE-{self.code.lower()}-data"
            / self.nemar_id
        )
        if not force_update and self._has_nemar_runs(target, subject, runs):
            return target
        if (
            provider == "auto"
            and not force_update
            and self._has_local_upstream_runs(subject, runs, path=path)
        ):
            return None
        try:
            root = Path(
                nemar_dl(
                    self.nemar_id,
                    self.code,
                    path=path,
                    force_update=force_update,
                    subject=self._nemar_subject(subject),
                    verbose=verbose,
                    scope="raw",
                    datatype="eeg",
                    task="motion",
                    run=[str(r) for r in runs],
                )
            )
        except dl.NemarDownloadError as exc:
            if provider == "nemar":
                raise
            warnings.warn(
                f"Could not fetch {self.code} subject {subject} from NEMAR "
                f"({self.nemar_id}); downloading from PhysioNet instead. "
                f"Original error: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        if self._has_nemar_runs(root, subject, runs):
            return root
        if provider == "nemar":
            raise dl.NemarDownloadError(
                f"NEMAR dataset {self.nemar_id} lacks complete runs {list(runs)} "
                f"for subject {subject}."
            )
        warnings.warn(
            f"NEMAR dataset {self.nemar_id} lacks complete runs {list(runs)} "
            f"for {self.code} subject {subject}; downloading from PhysioNet instead.",
            RuntimeWarning,
            stacklevel=2,
        )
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
        """Download recordings for the selected subjects from NEMAR or PhysioNet."""
        subjects = self.subject_list if subject_list is None else subject_list
        if sessions is None and runs is None:
            default_runs = [1, 2] + self.hand_runs + self.feet_runs
            for subject in subjects:
                if get_download_provider() != "upstream":
                    root = self._mirror_root(
                        subject,
                        default_runs,
                        path=path,
                        force_update=force_update,
                        verbose=verbose,
                    )
                    if root is not None:
                        continue
                self.data_path(
                    subject,
                    path=path,
                    force_update=force_update,
                    update_path=update_path,
                    verbose=verbose,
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
                nemar_dl(
                    self.nemar_id,
                    self.code,
                    path=path,
                    force_update=force_update,
                    subject=self._nemar_subject(subject),
                    verbose=verbose,
                    scope="raw",
                    datatype="eeg",
                    task="motion",
                    **extra_kwargs,
                )
            except dl.NemarDownloadError as exc:
                if provider == "nemar" or dl._is_nemar_selection_error(exc):
                    raise
                warnings.warn(
                    f"Could not fetch {self.code} subject {subject} from NEMAR "
                    f"({self.nemar_id}); downloading from PhysioNet instead "
                    "(session/run filters are not applied on upstream fallback). "
                    f"Original error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.data_path(
                    subject,
                    path=path,
                    force_update=force_update,
                    update_path=update_path,
                    verbose=verbose,
                )

    def _load_one_run(self, subject, run, preload=True, mirror_root=_UNSET):
        if mirror_root is _UNSET:
            mirror_root = self._mirror_root(subject, [run])
        if mirror_root is not None:
            import mne_bids

            raw = mne_bids.read_raw_bids(
                self._nemar_bids_path(mirror_root, subject, run),
                extra_params={"preload": preload},
                verbose="ERROR",
            )
            if len(raw.annotations) > 0:
                raw.annotations.description = np.array(
                    [
                        re.sub(r"^TASK\d+(T[012])$", r"\1", str(d))
                        for d in raw.annotations.description
                    ]
                )
        else:
            raw_fname = self._load_data(subject, runs=[run], verbose="ERROR")[0]
            raw = read_raw_edf(raw_fname, preload=preload, verbose="ERROR")
        if raw.info["sfreq"] != _SFREQ:
            # Subjects 88, 92 and 100 were recorded at 128 Hz; one rate for
            # all subjects.
            # The annotations keep their times through the resampling.
            raw.load_data(verbose="ERROR").resample(_SFREQ, verbose="ERROR")
        raw.rename_channels(lambda x: x.strip("."))
        raw.rename_channels(lambda x: x.upper())
        # fmt: off
        renames = {
            "AFZ": "AFz", "PZ": "Pz", "FPZ": "Fpz", "FCZ": "FCz", "FP1": "Fp1", "CZ": "Cz",
            "OZ": "Oz", "POZ": "POz", "IZ": "Iz", "CPZ": "CPz", "FP2": "Fp2", "FZ": "Fz",
        }
        # fmt: on
        raw.rename_channels(renames)
        raw.set_montage(mne.channels.make_standard_montage("colin27_1005"))
        return raw

    def _get_single_subject_data(self, subject):
        """Return data for a single subject."""
        data = {}
        sign = "EEGBCI"
        get_dataset_path(sign, None)

        needed_runs = self.hand_runs + self.feet_runs
        mirror_root = self._mirror_root(subject, needed_runs) if needed_runs else None

        # hand runs
        idx = 0
        for run in self.hand_runs:
            raw = self._load_one_run(subject, run, mirror_root=mirror_root)
            stim = raw.annotations.description.astype(np.dtype("<U10"))
            stim[stim == "T0"] = "rest"
            stim[stim == "T1"] = "left_hand"
            stim[stim == "T2"] = "right_hand"
            raw.annotations.description = stim
            data[str(idx)] = stim_channels_with_selected_ids(
                raw, desired_event_id=self.events
            )
            idx += 1

        # feet runs
        for run in self.feet_runs:
            raw = self._load_one_run(subject, run, mirror_root=mirror_root)
            # modify stim channels to match new event ids. for feet runs,
            # hand = 2 modified to 4, and feet = 3, modified to 5
            stim = raw.annotations.description.astype(np.dtype("<U10"))
            stim[stim == "T0"] = "rest"
            stim[stim == "T1"] = "hands"
            stim[stim == "T2"] = "feet"
            raw.annotations.description = stim
            data[str(idx)] = stim_channels_with_selected_ids(
                raw, desired_event_id=self.events
            )
            idx += 1

        return {"0": data}

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return local recording paths for the subject's runs.

        When ``MOABB_DOWNLOAD_PROVIDER=nemar``, returns the NEMAR raw BIDS
        ``.set`` paths from ``on004362``; under ``"auto"`` and ``"upstream"``,
        returns the PhysioNet ``.edf`` paths for backward compatibility.
        """
        runs = [1, 2] + self.hand_runs + self.feet_runs

        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        if get_download_provider() == "nemar":
            root = self._mirror_root(
                subject, runs, path=path, force_update=force_update, verbose=verbose
            )
            return [str(self._nemar_bids_path(root, subject, r).fpath) for r in runs]

        sign = "EEGBCI"
        get_dataset_path(sign, None)
        paths = self._load_data(
            subject, runs=runs, path=path, force_update=force_update, verbose=verbose
        )
        return paths

    def _load_data(self, subject, runs, path=None, force_update=False, verbose=None):
        # Function to load the data run by run
        if not hasattr(runs, "__iter__"):
            runs = [runs]

        # get local storage path
        sign = "EEGBCI"
        path = get_dataset_path(sign, path)

        # fetch the file(s)
        checksums = _eegbci_checksums() if BASE_URL == _RELEASE_URL else {}
        data_paths = []
        for run in runs:
            file_part = f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"
            url = BASE_URL + file_part
            p = data_dl(
                url,
                sign,
                path,
                force_update,
                verbose,
                known_hash=checksums.get(file_part),
            )
            data_paths.append(p)
        return data_paths
