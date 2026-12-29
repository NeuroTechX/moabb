"""Motor imagery during simultaneous EEG-fMRI from Bondi et al. (2025)."""

import json
from pathlib import Path
from zipfile import ZipFile

import mne
import pandas as pd

from . import download as dl
from ._bondi_events import _CODES, _SFREQ, group_imagery_trials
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
from .utils import safe_extract_zip


_EVENTS = {"left_hand": 4, "right_hand": 2, "right_foot": 6}
_STIMULI = {code: label for label, code in _CODES.items()}
_TASK = "motorexecutionimagery"
_VERSION = "1.0.2"
_DOI = "10.1184/R1/29264621.v1"
_EEG_URL = "https://ndownloader.figshare.com/files/55245263"
_EEG_MD5 = "md5:b1038ce278028ec7fa8a452ee4ee0db8"
_CHANNELS = (
    "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz Oz "
    "FC1 FC2 CP1 CP2 FC5 FC6 CP5 CP6 TP9 TP10 POz ECG F1 F2 C1 C2 "
    "P1 P2 AF3 AF4 FC3 FC4 CP3 CP4 PO3 PO4 F5 F6 C5 C6 P5 P6 AF7 AF8 "
    "FT7 FT8 TP7 TP8 PO7 PO8 FT9 FT10 Fpz CPz"
).split()


def _brainvision_events(raw):
    """Translate only the documented imagery and instruction codes to BIDS."""
    rows = []
    for onset, description in zip(raw.annotations.onset, raw.annotations.description):
        kind, _, value = description.partition("/")
        code = "".join(value.split())
        if kind == "Stimulus" and code in _STIMULI:
            rows.append((round(onset * _SFREQ), _STIMULI[code], code))
    return pd.DataFrame(rows, columns=["sample", "trial_type", "value"])


def _bids_events(vhdr, raw):
    """Check NEMAR channel identities and reconcile the TSV with the recording."""
    prefix = vhdr.name.removesuffix("_eeg.vhdr")
    channels = pd.read_csv(vhdr.with_name(prefix + "_channels.tsv"), sep="\t")
    if (
        channels["name"].tolist() != raw.ch_names
        or channels["type"].tolist() != [t.upper() for t in raw.get_channel_types()]
        or not channels["units"].eq("uV").all()
        or not channels["sampling_frequency"].eq(_SFREQ).all()
    ):
        raise ValueError(f"Unexpected channels, units or sampling rate for {vhdr}")
    events = pd.read_csv(vhdr.with_name(prefix + "_events.tsv"), sep="\t")
    if not ((events["onset"] * _SFREQ - events["sample"]).abs() < 1e-6).all():
        raise ValueError(f"BIDS onset and sample disagree for {vhdr}")
    stimuli = events.loc[
        events.trial_type.isin(_CODES), ["sample", "trial_type", "value"]
    ]
    stimuli = stimuli.sort_values("sample").reset_index(drop=True)
    stimuli["value"] = stimuli["value"].str.replace(r"\s+", "", regex=True)
    markers = _brainvision_events(raw)
    if list(stimuli.itertuples(index=False, name=None)) != list(
        markers.itertuples(index=False, name=None)
    ):
        raise ValueError(f"Events TSV disagrees with BrainVision markers for {vhdr}")
    return events


class Bondi2025(OpenNeuroMirrorMixin, BaseDataset):
    """Cued motor imagery during simultaneous EEG-fMRI from Bondi et al. 2025.

    Seventeen participants completed one session with three runs [1]_ [2]_.
    The release contains continuous MR-artifact-corrected EEG at 250 Hz
    (63 scalp electrodes and one ECG channel). Coordinates come from the
    BrainVision headers. MNE converts microvolts to volts when reading them.

    Only imagined clenching of the left hand (S 4), right hand (S 2) or
    right toes (S 6) is labelled. Actual movements, instructions, rest,
    scanner triggers and cardiac peaks are excluded from class events.
    Each imagery instruction (S 48) introduces four 3 s trials on a 5 s
    cycle. Six approximately 2 Hz markers pace one trial. The first observed
    marker sets its onset. Invalid or incomplete trains raise an error.
    The release includes right-toe imagery. We retain those labels even
    though the authors excluded the foot conditions from further analysis
    after observing no corresponding EEG activity [1]_.

    Each run yields 16 trials per class before epoch rejection. The inclusive
    epoch endpoint is 2.996 s (750 samples). Source bad intervals are kept
    as BAD annotations. No MRI volumes are downloaded.

    Notes
    -----
    The default provider first tries the subject's NEMAR BIDS files [3]_.
    The upstream fallback downloads the complete 2.82 GB KiltHub EEG ZIP
    and extracts only the requested subject. Set the download provider to
    ``"nemar"`` to disable the fallback. The dataset is licensed CC BY-NC 4.0.

    References
    ----------
    .. [1] Bondi, E., Ding, Y., Zhang, Y., Maggioni, E., & He, B. (2025).
       Investigating the neurovascular coupling across multiple motor execution
       and imagery conditions. NeuroImage, 121311.
       https://doi.org/10.1016/j.neuroimage.2025.121311
    .. [2] Bondi, E., Ding, Y., & He, B. (2025). EEG-fMRI dataset for a
       whole-brain EEG-informed fMRI analysis across multiple motor conditions.
       KiltHub, v1. https://doi.org/10.1184/R1/29264621.v1
    .. [3] NEMAR, nm001411 v1.0.2, EEG derivative.
       https://data.nemar.org/nm001411/v1.0.2/README.md
    """

    # Reuse the raw-tree mirror policy. This deposit has no sourcedata/
    # manifest, and generic BIDS reading would expose all the pacing markers.
    upstream_source = "KiltHub (2.82 GB EEG archive)"
    nemar_id = "nm001411"
    nemar_subject_template = "{subject:02d}"
    nemar_bids_filters = {
        "tag": f"v{_VERSION}",
        "scope": "raw",
        "datatype": "eeg",
        "task": _TASK,
    }

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=_SFREQ,
            channel_types={"eeg": 63, "ecg": 1},
            sensors=list(_CHANNELS),
            montage="BrainCap MR (BrainVision header coordinates)",
            hardware="BrainAmp MR plus",
            cap_model="BrainCap MR",
            software="BrainVision Recorder",
            reference="FCz",
            line_freq=60.0,
            auxiliary_channels=AuxiliaryChannelsMetadata(
                has_eog=False, has_emg=False, other_physiological=["ECG"]
            ),
        ),
        participants=ParticipantMetadata(n_subjects=17, health_status="healthy"),
        experiment=ExperimentMetadata(
            paradigm="imagery",
            n_classes=3,
            class_labels=list(_EVENTS),
            events=dict(_EVENTS),
            trials_per_class=dict.fromkeys(_EVENTS, 48),
            trial_duration=3.0,
            study_design="Alternating 22 s motor blocks and 16 s rest blocks.",
            stimulus_type="visual",
            stimulus_modalities=["visual"],
            synchronicity="cue-based",
            mode="offline",
            instructions="Imagine repeatedly clenching the specified hand or right toes.",
        ),
        documentation=DocumentationMetadata(
            doi=_DOI,
            associated_paper_doi="10.1016/j.neuroimage.2025.121311",
            description="Three-class motor imagery EEG acquired during simultaneous fMRI.",
            investigators=["Elena Bondi", "Yidan Ding", "Bin He"],
            senior_author="Bin He",
            institution="Carnegie Mellon University",
            country="US",
            data_url=f"https://doi.org/{_DOI}",
            publication_year=2025,
            license="CC-BY-NC-4.0",
            repository="KiltHub",
        ),
        sessions_per_subject=1,
        runs_per_session=3,
        tags=Tags(pathology=["healthy"], modality=["Motor"], type=["Motor Imagery"]),
        data_processed=True,
        file_format="BrainVision",
        preprocessing=PreprocessingMetadata(
            data_state="preprocessed",
            preprocessing_applied=True,
            artifact_methods=["MR gradient artifact correction", "BCG correction"],
            bandpass=[0.1, 70.0],
            notch_hz=60.0,
            downsampled_to_hz=_SFREQ,
            notes="Recorded at 5000 Hz. Preprocessed in BrainVision Analyzer 2.3.",
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="imagery",
            imagery_tasks=list(_EVENTS),
            cue_duration_s=2.0,
            imagery_duration_s=3.0,
        ),
        data_structure=DataStructureMetadata(
            n_trials=144,
            n_trials_per_class=dict.fromkeys(_EVENTS, 48),
            n_blocks=36,
            block_duration_s=22.0,
            trials_context="12 imagery blocks per run, four trials per block. "
            "The three runs contain 144 imagery trials per subject before rejection. "
            "Motor execution blocks are excluded.",
        ),
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=list(range(1, 18)),
            sessions_per_subject=1,
            events=dict(_EVENTS),
            code="Bondi2025",
            interval=[0, 3 - 1 / _SFREQ],
            paradigm="imagery",
            doi=_DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    def _bids_headers(self, root, subject):
        label = "sub-" + self._nemar_subject(subject)
        return [
            Path(root) / label / "eeg" / f"{label}_task-{_TASK}_run-{run:02d}_eeg.vhdr"
            for run in (1, 2, 3)
        ]

    def _download_nemar(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Use a complete pinned local copy without a network request."""
        root = (
            Path(dl.get_dataset_path(self.code, path))
            / "MNE-bondi2025-data"
            / self.nemar_id
        )
        description = root / "dataset_description.json"
        if not force_update and description.is_file():
            info = json.loads(description.read_text(encoding="utf-8-sig"))
            if info.get("Version") != _VERSION or info.get("DatasetDOI") != (
                f"10.82901/nemar.{self.nemar_id}"
            ):
                raise ValueError(
                    f"Unexpected NEMAR dataset or version at {root}. "
                    f"Expected {self.nemar_id} v{_VERSION}. Use a separate cache."
                )
            if all(
                vhdr.with_name(vhdr.name.removesuffix("eeg.vhdr") + suffix).is_file()
                for vhdr in self._bids_headers(root, subject)
                for suffix in (
                    "eeg.vhdr",
                    "eeg.vmrk",
                    "eeg.eeg",
                    "events.tsv",
                    "channels.tsv",
                )
            ):
                return str(root)
        return super()._download_nemar(subject, path, force_update, update_path, verbose)

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the three chronological BrainVision headers of one subject."""
        root = self._mirror_root(subject, path, force_update, update_path, verbose)
        if root is not None:
            return [str(p) for p in self._bids_headers(root, subject)]

        base = Path(dl.get_dataset_path(self.code, path)) / "MNE-bondi2025-data"
        stems = [
            f"preprocessed_eeg/Subject{subject:02d}_task{run}_preproc"
            for run in (1, 2, 3)
        ]
        members = [f"{stem}.{ext}" for stem in stems for ext in ("vhdr", "vmrk", "eeg")]
        if force_update or not all((base / member).is_file() for member in members):
            archive = dl.data_dl(
                _EEG_URL,
                self.code,
                path=path,
                force_update=force_update,
                verbose=verbose,
                fname="preprocessed_eeg.zip",
                known_hash=_EEG_MD5,
            )
            with ZipFile(archive) as zf:
                safe_extract_zip(zf, base, members=members)
        return [str(base / f"{stem}.vhdr") for stem in stems]

    def _get_single_subject_data(self, subject):
        return {
            "0": {
                str(i): self._load_run(vhdr)
                for i, vhdr in enumerate(self.data_path(subject))
            }
        }

    @staticmethod
    def _load_run(vhdr_path):
        """Read one BrainVision run with imagery and BAD annotations only."""
        vhdr = Path(vhdr_path)
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
        if raw.ch_names != _CHANNELS or raw.info["sfreq"] != _SFREQ:
            raise ValueError(f"Unexpected channel order or sampling rate in {vhdr}")
        raw.set_channel_types({"ECG": "ecg"}, on_unit_change="ignore")
        # The original and converted recordings have different date metadata.
        raw.set_meas_date(None)
        events = (
            _bids_events(vhdr, raw)
            if vhdr.name.endswith("_eeg.vhdr")
            else _brainvision_events(raw)
        )
        trials = group_imagery_trials(events)
        anomalies = trials.loc[trials.reason != "", "reason"]
        if not anomalies.empty:
            raise ValueError(f"Irregular imagery markers in {vhdr}: {anomalies.iloc[0]}")
        if trials.label.value_counts().to_dict() != dict.fromkeys(_EVENTS, 16):
            raise ValueError(f"Expected 16 imagery trials per class in {vhdr}")
        if trials["sample"].max() + 3 * _SFREQ > raw.n_times:
            raise ValueError(f"Incomplete imagery trial at the end of {vhdr}")
        annotations = mne.Annotations(
            onset=trials["sample"].to_numpy() / _SFREQ,
            duration=3.0,
            description=trials.label.to_list(),
        )
        for annotation in raw.annotations:
            if annotation["description"].startswith("Bad Interval/"):
                annotations.append(
                    annotation["onset"], annotation["duration"], "BAD_interval"
                )
        raw.set_annotations(annotations)
        return raw
