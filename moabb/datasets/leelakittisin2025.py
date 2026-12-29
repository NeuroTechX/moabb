"""Leelakittisin2025 sit-to-stand / stand-to-sit transition motor imagery dataset."""

import zipfile as z
from pathlib import Path

import mne
import numpy as np

from moabb.datasets import download as dl
from moabb.datasets.base import BaseDataset
from moabb.datasets.metadata.schema import (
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
    SignalProcessingMetadata,
    Tags,
)


# Zenodo raw record (per-subject zips, each holding two session .mat files).
LEELAKITTISIN2025_BASE_URL = "https://zenodo.org/records/20348444/files/"

# The 60 EEG channels in acquisition order (readme.pdf, channel index 1-60),
# followed by the two EOG channels and the trigger channel (index 61-63).
# fmt: off
EEG_CHANNELS = [
    "Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "FT7", "FT8", "AF3", "AF4",
    "AFz", "Fz", "F1", "F2", "F3", "F4", "F5", "F6", "FCz", "Cz", "FC1",
    "FC2", "FC3", "FC4", "FC5", "FC6", "C1", "C2", "C3", "C4", "C5", "C6",
    "CPz", "Pz", "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "TP7", "TP8",
    "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "POz", "Oz", "PO3",
    "PO4", "PO7", "PO8", "PO9", "PO10", "O1", "O2",
]
# fmt: on
EOG_CHANNELS = ["hEOG", "vEOG"]
TRIGGER_CHANNEL = "trigger"

# The raw ``.mat`` stores EEG/EOG signals in microvolts; MNE expects volts.
MICROVOLTS_TO_VOLTS = 1e-6


def _resolve_mat_paths(extract_dir, subject):
    """Return both session ``.mat`` paths under ``extract_dir``, or ``[]``."""
    resolved = []
    for sess in (1, 2):
        filename = f"S{subject:02d}_S{sess}.mat"
        direct = extract_dir / filename
        if direct.exists():
            resolved.append(direct)
            continue
        found = sorted(extract_dir.rglob(filename))
        if not found:
            return []
        if len(found) != 1:
            raise ValueError(f"Duplicate session file {filename} under {extract_dir}")
        resolved.append(found[0])
    return resolved


class Leelakittisin2025(BaseDataset):
    """Sit-to-stand / stand-to-sit transition motor imagery dataset [1]_.

    **Dataset description**

    First public EEG dataset targeting transitions between sitting and
    standing during motor execution and motor imagery. 23 healthy participants
    with no known neurophysiological abnormalities were recorded; S05 is
    excluded for poor signal quality, leaving 22 subjects with two sessions
    each (``S<ID>_S1.mat``, ``S<ID>_S2.mat``). The readme text gives the
    cohort as aged 22-28 with fifteen males, whereas its per-subject
    demographics table spans 18-30 years with 16 males and 7 females (15 M /
    7 F, 19 right-, 2 left- and 1 both-handed, 6 with prior EEG experience
    after excluding S05); the metadata follows the table. Each ``eeg`` matrix
    has 63 rows at 1200 Hz: 60 EEG channels, hEOG (right temple), vEOG (right
    infra-orbital) and a trigger row (six EMG channels, sampled at 2000 Hz,
    are not loaded). EEG/EOG are converted from uV to V.

    The trigger row codes rest (1, 2), executed transitions (10-13) and
    imagery blocks while sitting (20-23) and standing (30-33). This loader
    exposes the two imagined transitions, sit-to-stand (21) and stand-to-sit
    (32). They are recorded in different starting postures/blocks, so
    classification can reflect posture or block differences, not solely
    imagined movement. Per the readme index table of the preprocessed
    release, each MI task has two rounds of 10 trials per session (20 per
    class per session). The readme reports ~70% EEGNet accuracy for MI.

    The Zenodo record (issued 2025, CC0) links no paper, so the class is
    named after the record's first creator, Benjakarn Leelakittisin (the
    citable authorship); the readme byline spells the same first author
    "Benjakarn Uengsawapak". "SitStand" was only the GitHub repository slug
    (``eeg_sit_stand``), not a name the authors give the dataset.

    References
    ----------

    .. [1] Leelakittisin, B. (readme byline: Uengsawapak, B.),
       Kongwudhikunakorn, S., Kiatthaveephong, S.,
       Polpakdee, W., Chaisaen, R., Manoonpong, P., Chuenchit, C.,
       Bhakdisongkhram, G., & Wilaiprasitporn, T. (2025). EEG-Based Dataset
       Explicitly Targeting the Transitions between Sitting and Standing for
       Exploring Neural Activation Patterns in Motor Imagery and Execution.
       Zenodo. DOI: https://doi.org/10.5281/zenodo.20348444

    .. versionadded:: 1.8

    """

    nemar_id = "nm000330"

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=1200.0,
            channel_types={"eeg": 60, "eog": 2, "stim": 1},
            montage="standard_1005",
            reference="linked earlobes (REF-1, REF-2)",
            ground=None,
            sensors=EEG_CHANNELS,
            line_freq=50.0,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=True,
                eog_channels=2,
                eog_type=["horizontal", "vertical"],
                has_emg=True,
                emg_channels=6,
            ),
        ),
        participants=ParticipantMetadata(
            n_subjects=22,
            health_status="healthy",
            gender={"male": 15, "female": 7},
            age_mean=24.82,
            age_std=2.48,
            age_min=18.0,
            age_max=30.0,
            ages=[
                27,
                25,
                25,
                25,
                23,
                25,
                25,
                24,
                23,
                26,
                23,
                24,
                23,
                24,
                30,
                18,
                28,
                25,
                23,
                27,
                26,
                27,
            ],
            sexes=[
                "male",
                "male",
                "male",
                "female",
                "male",
                "male",
                "female",
                "male",
                "female",
                "female",
                "male",
                "male",
                "male",
                "female",
                "male",
                "male",
                "female",
                "male",
                "male",
                "male",
                "female",
                "male",
            ],
            handedness={"right": 19, "left": 2, "both": 1},
            handedness_list=[
                "right",
                "right",
                "left",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "both",
                "right",
                "left",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
            ],
            bci_experience="mixed (6 of 22 with prior EEG experience)",
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="imagery",
            n_classes=2,
            class_labels=["sit_stand", "stand_sit"],
            trials_per_class={"sit_stand": 20, "stand_sit": 20},
            trial_duration=4.0,
            events={"sit_stand": 21, "stand_sit": 32},
            study_design=(
                "Sit-to-stand and stand-to-sit transitions performed under both "
                "motor execution and motor imagery conditions; trigger codes at "
                "channel 63 mark each transition/rest event. MI: two rounds of "
                "10 trials per task per session (readme index table)."
            ),
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            senior_author="Theerawit Wilaiprasitporn",
            data_url="https://doi.org/10.5281/zenodo.20348444",
            doi="10.5281/zenodo.20348444",
            related_paper_dois=["10.1093/gigascience/giag065"],
            description=(
                "First public EEG dataset explicitly targeting sit-to-stand and "
                "stand-to-sit transitions during motor execution and motor imagery, "
                "from 22 healthy participants with 60-channel EEG, EOG and EMG."
            ),
            investigators=[
                "Benjakarn Leelakittisin (Uengsawapak)",
                "Supavit Kongwudhikunakorn",
                "Suktipol Kiatthaveephong",
                "Wipamas Polpakdee",
                "Rattanaphon Chaisaen",
                "Poramate Manoonpong",
                "Chanitsada Chuenchit",
                "Gun Bhakdisongkhram",
                "Theerawit Wilaiprasitporn",
            ],
            institution="Vidyasirimedhi Institute of Science and Technology",
            country="TH",
            license="CC0-1.0",
            repository="Zenodo",
            publication_year=2025,
        ),
        sessions_per_subject=2,
        runs_per_session=1,
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Motor Imagery"]),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="motor_imagery",
            imagery_tasks=["sit_stand", "stand_sit"],
            imagery_duration_s=4.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials=80,
            n_trials_per_class={"sit_stand": 40, "stand_sit": 40},
            n_blocks=2,
            trials_context="2 sessions x 2 rounds x 10 trials per class = 40 trials per class per subject (20 per session)",
        ),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        signal_processing=SignalProcessingMetadata(classifiers=["EEGNet"]),
        performance={"EEGNet_MI_accuracy": 0.70},
        bci_application=BCIApplicationMetadata(
            applications=["rehabilitation", "lower_limb_control"],
            environment="laboratory",
            online_feedback=False,
        ),
        file_format="MAT",
        data_processed=False,
    )

    def __init__(self, subjects=None, sessions=None):
        # Subjects S01-S23 excluding S05 (poor signal quality) -> 22 subjects.
        available_subjects = [s for s in range(1, 24) if s != 5]
        super().__init__(
            subjects=available_subjects,
            selected_subjects=subjects,
            selected_sessions=sessions,
            sessions_per_subject=2,
            events={"sit_stand": 21, "stand_sit": 32},
            code="Leelakittisin2025",
            interval=[0, 4],
            paradigm="imagery",
            doi="10.5281/zenodo.20348444",
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the paths of ``S<ID>_S1.mat`` and ``S<ID>_S2.mat`` for ``subject``."""
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")

        url = f"{LEELAKITTISIN2025_BASE_URL}v1_raw_S{subject:02d}.zip?download=1"
        subject_dir = f"S{subject:02d}"
        # The NEMAR deposit (nm000330) keeps the extracted subject directory,
        # not the ZIP: take it from the local store (or an earlier extraction)
        # before downloading the archive.
        extract_base = dl.data_dl_destination(url, self.code, path=path).parent
        if not force_update:
            dl.fill_tree_from_store(extract_base, subject_dir)
            mat_paths = _resolve_mat_paths(extract_base / subject_dir, subject)
            if len(mat_paths) == 2:
                return [str(mat_path) for mat_path in mat_paths]

        path_zip = Path(
            dl.data_dl(
                url, self.code, path=path, force_update=force_update, verbose=verbose
            )
        )
        extract_dir = path_zip.parent / subject_dir

        # Zenodo's archives contain an extra ``v1_raw_s<ID>`` directory. Check
        # that nested layout before opening the archive: otherwise every
        # subsequent ``get_data`` call needlessly extracts the same subject
        # again, which also breaks read-only/offline compute jobs.
        mat_paths = _resolve_mat_paths(extract_dir, subject)
        if force_update or len(mat_paths) != 2:
            with z.ZipFile(path_zip, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
            mat_paths = _resolve_mat_paths(extract_dir, subject)

        if len(mat_paths) != 2:
            raise FileNotFoundError(
                f"Could not find both session .mat files under {extract_dir}"
            )
        return [str(mat_path) for mat_path in mat_paths]

    def _build_raw(self, mat_path):
        """Build an :class:`mne.io.RawArray` from one session ``.mat`` file."""
        from scipy.io import loadmat

        mat = loadmat(mat_path, squeeze_me=True)
        eeg = np.asarray(mat["eeg"], dtype=float)
        sfreq = float(np.atleast_1d(mat["eeg_fs"]).ravel()[0])
        n_rows = eeg.shape[0]

        # Recover channel names from the file when available, else use the
        # documented acquisition order. The raw ``.mat`` stores these lower-cased
        # (e.g. ``fp1``, ``fcz``) with ``hEOG``/``vEOG``/``trigger`` for the three
        # auxiliary rows.
        documented = EEG_CHANNELS + EOG_CHANNELS + [TRIGGER_CHANNEL]
        if "eeg_channels" in mat:
            raw_names = [str(c).strip() for c in np.atleast_1d(mat["eeg_channels"])]
        else:
            raw_names = list(documented)

        # Validate that the stored names line up with the data matrix; fall back
        # to the documented acquisition order when they do not.
        if len(raw_names) != n_rows:
            if len(documented) == n_rows:
                raw_names = list(documented)
            else:
                raise ValueError(
                    f"eeg matrix has {n_rows} rows but {len(raw_names)} channel "
                    f"names were resolved for {mat_path}"
                )

        # Normalise casing against the 10-05 montage so channels are recognised,
        # and derive the MNE channel type from each (case-insensitive) name.
        # Unknown EEG labels are upper-cased as a best-effort fallback.
        montage = mne.channels.make_standard_montage("colin27_1005")
        lower_to_std = {ch.lower(): ch for ch in montage.ch_names}

        ch_names, ch_types = [], []
        for name in raw_names:
            low = name.lower()
            if low in ("trigger", "stim", "sti"):
                ch_names.append("STI")
                ch_types.append("stim")
            elif low in ("heog", "veog", "eog"):
                ch_names.append("hEOG" if low == "heog" else "vEOG")
                ch_types.append("eog")
            else:
                ch_names.append(lower_to_std.get(low, name.upper()))
                ch_types.append("eeg")

        # Convert microvolts -> volts for the physiological (EEG/EOG) rows only;
        # the stim/trigger row carries raw integer event codes and must not be
        # rescaled.
        scale = np.array(
            [MICROVOLTS_TO_VOLTS if t in ("eeg", "eog") else 1.0 for t in ch_types]
        )
        eeg = eeg * scale[:, np.newaxis]

        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        raw = mne.io.RawArray(eeg, info, verbose=False)
        raw.set_montage(montage, on_missing="ignore", verbose=False)
        return raw

    def _get_single_subject_data(self, subject):
        """Return the data of a single subject as {session: {run: Raw}}."""
        paths = self.data_path(subject)
        return {str(i): {"0": self._build_raw(p)} for i, p in enumerate(paths)}
