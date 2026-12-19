"""Home appliance control P300 BCI dataset.

Lee, Kim, Heo, et al. (2024), Frontiers in Human Neuroscience.
DOI: 10.3389/fnhum.2024.1320457
Data: https://github.com/jml226/Home-Appliance-Control-Dataset
"""

import json
import logging
from functools import partialmethod
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

from . import download as dl
from .base import BaseDataset
from .metadata.schema import (
    AcquisitionMetadata,
    BCIApplicationMetadata,
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    Tags,
)


log = logging.getLogger(__name__)

_GITHUB_RAW = (
    "https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset/main"
)
_GITHUB_API_TREE = (
    "https://api.github.com/repos/jml226/Home-Appliance-Control-Dataset"
    "/git/trees/main?recursive=1"
)
_DOI = "10.3389/fnhum.2024.1320457"
_SIGN = "lee2024erp"

# fmt: off
_31_CH_NAMES = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FT9", "FC5", "FC1", "FC2", "FC6", "FT10",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]
_25_CH_NAMES = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "C3", "Cz", "C4",
    "CP5", "CP1", "CP2", "CP6",
    "P3", "Pz", "P4",
    "O1", "Oz", "O2",
]
# fmt: on

# Per-experiment configuration.
_EXPERIMENT_CONFIGS = {
    "TV": {
        "dir_name": "TV",
        "n_subjects": 30,
        "n_classes": 4,
        "n_eeg": 31,
        "ch_names": _31_CH_NAMES,
        "zero_pad": True,
        "has_training": True,
        "training_combined": False,
        "demographics": {
            "gender": {"male": 23, "female": 7},
            "age_mean": 21.63,
            "age_std": 2.31,
        },
    },
    "DL": {
        "dir_name": "Doorlock",
        "n_subjects": 15,
        "n_classes": 4,
        "n_eeg": 31,
        "ch_names": _31_CH_NAMES,
        "zero_pad": True,
        "has_training": True,
        "training_combined": True,
        "demographics": {
            "gender": {"male": 12, "female": 3},
            "age_mean": 22.87,
            "age_std": 2.07,
        },
    },
    "EL": {
        "dir_name": "ElectricLight",
        "n_subjects": 15,
        "n_classes": 4,
        "n_eeg": 31,
        "ch_names": _31_CH_NAMES,
        "zero_pad": True,
        "has_training": True,
        "training_combined": True,
        "demographics": {
            "gender": {"male": 10, "female": 5},
            "age_mean": 22.13,
            "age_std": 2.20,
        },
    },
    "BS": {
        "dir_name": "BluetoothSpeaker",
        "n_subjects": 14,
        "n_classes": 6,
        "n_eeg": 31,
        "ch_names": _31_CH_NAMES,
        "zero_pad": True,
        "has_training": False,
        "training_combined": False,
        "demographics": {
            "gender": {"male": 9, "female": 5},
            "age_mean": 22.64,
            "age_std": 3.08,
        },
    },
    "AC": {
        "dir_name": "AirConditioner",
        "n_subjects": 10,
        "n_classes": 4,
        "n_eeg": 25,
        "ch_names": _25_CH_NAMES,
        "zero_pad": False,
        "has_training": True,
        "training_combined": True,
        "demographics": {
            "gender": {"male": 6, "female": 4},
            "age_mean": 22.40,
            "age_std": 2.59,
        },
    },
}


def _make_metadata(experiment):
    """Build DatasetMetadata for a given experiment."""
    config = _EXPERIMENT_CONFIGS[experiment]
    display_env = (
        "AR display (Microsoft HoloLens 1)" if experiment == "AC" else "LCD display"
    )
    n_trials_str = (
        "30 testing blocks per subject"
        if not config["has_training"]
        else "50 training + 30 testing blocks per subject"
    )
    return DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=500.0,
            channel_types={"eeg": config["n_eeg"]},
            montage="standard_1020",
            hardware="actiCHamp (Brain Products)",
            sensor_type="active wet",
            reference="left mastoid",
            ground="right mastoid",
            impedance_threshold_kohm=5.0,
            filters={"bandpass": [0.01, 50.0]},
            sensors=list(config["ch_names"]),
            line_freq=60.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=config["n_subjects"],
            health_status="healthy",
            species="homo sapiens",
            **config.get("demographics", {}),
        ),
        experiment=ExperimentMetadata(
            events={"Target": 2, "NonTarget": 1},
            paradigm="p300",
            n_classes=2,
            class_labels=["Target", "NonTarget"],
            trial_duration=1.0,
            study_design=(
                f"P300 BCI for {experiment} home appliance control; "
                f"{config['n_classes']}-class oddball; {display_env}"
            ),
            feedback_type="visual",
            stimulus_type="flash",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            mode="online",
        ),
        documentation=DocumentationMetadata(
            doi=_DOI,
            investigators=[
                "Jongmin Lee",
                "Minju Kim",
                "Dojin Heo",
                "Jongsu Kim",
                "Min-Ki Kim",
                "Taejun Lee",
                "Jongwoo Park",
                "HyunYoung Kim",
                "Minho Hwang",
                "Laehyun Kim",
                "Sung-Phil Kim",
            ],
            senior_author="Sung-Phil Kim",
            institution="Ulsan National Institute of Science and Technology",
            institution_department="Department of Biomedical Engineering; Center for Bionics",
            country="KR",
            publication_year=2024,
            repository="GitHub",
            data_url="https://github.com/jml226/Home-Appliance-Control-Dataset",
            license="CC-BY-4.0",
            contact_info=["laehyunk@kist.re.kr", "spkim@unist.ac.kr"],
            ethics_approval=[
                "Institutional Review Board at the Ulsan National Institutes of Science and Technology (IRB: UNISTIRB-18-08-A)"
            ],
            funding=[
                "Alchemist Project (grant number 20012355, Fully implantable closed loop Brain to X for voice communication) funded by MOTIE, Korea",
                "Institute of Information & Communications Technology Planning & Evaluation (IITP) grant (No. 2017-0-00432)",
                "Basic Science Research Program through the National Research Foundation of Korea (NRF) funded by the Ministry of Education (grant number NRF-2021R1A6A3A01086784)",
                "Brain Research Program through the National Research Foundation of Korea (NRF) funded by the Ministry of Science, ICT & Future Planning (grant number 2022M3C7A1015112)",
            ],
        ),
        sessions_per_subject=1,
        tags=Tags(pathology=["Healthy"], modality=["ERP"], type=["P300"]),
        bci_application=BCIApplicationMetadata(
            applications=["home_appliance_control"],
            environment="laboratory",
            online_feedback=True,
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="p300",
            soa_ms=750.0,
            isi_ms=125.0,
            n_repetitions=10,
            n_targets=config["n_classes"],
        ),
        data_structure=DataStructureMetadata(
            n_trials=n_trials_str, trials_context="per_subject"
        ),
        data_processed=False,
        file_format="MATLAB",
    )


class Lee2024(BaseDataset):
    """P300 BCI dataset for home appliance control from Lee et al 2024.

    Dataset from the paper [1]_.

    **Dataset Description**

    Eighty-four subjects performed ERP-based BCI tasks controlling
    five types of home appliances: television (TV, 30 subjects),
    door lock (DL, 15), electric light (EL, 15), Bluetooth speaker
    (BS, 14), and air conditioner (AC, 10).

    EEG was recorded at 500 Hz using actiCHamp (Brain Products) with
    31 channels (LCD experiments) or 25 channels (AR experiment).
    Each subject completed 50 training blocks and 30 testing blocks.

    This base class should not be instantiated directly. Use the
    experiment-specific subclasses (Lee2024_TV, Lee2024_DL, etc.).

    References
    ----------
    .. [1] Lee, J., Kim, M., Heo, D., et al. (2024). A comprehensive
           dataset for home appliance control using ERP-based BCIs
           with the application of inter-subject transfer learning.
           Frontiers in Human Neuroscience, 18, 1320457.
           https://doi.org/10.3389/fnhum.2024.1320457
    """

    def __init__(self, experiment, subjects=None, sessions=None):
        self._experiment = experiment
        config = _EXPERIMENT_CONFIGS[experiment]
        self.METADATA = _make_metadata(experiment)

        super().__init__(
            subjects=list(range(1, config["n_subjects"] + 1)),
            sessions_per_subject=1,
            events={"Target": 2, "NonTarget": 1},
            code=f"Lee2024-{experiment}",
            interval=[0, 1],
            paradigm="p300",
            doi=_DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    def _get_single_subject_data(self, subject):
        """Return {session: {run: Raw}}."""
        self.data_path(subject)
        config = _EXPERIMENT_CONFIGS[self._experiment]

        base = self._subject_dir(subject)
        runs = {}

        # Load testing blocks (all experiments have these).
        for block_idx in range(1, 31):
            mat_path = self._block_path(base, subject, "Testing", block_idx, config)
            if not mat_path.exists():
                continue
            try:
                raw = self._load_block(mat_path, config)
                if raw is not None:
                    runs[str(len(runs))] = raw
            except Exception:
                log.warning("Failed to load %s, skipping.", mat_path)

        # Load per-block training files if available.
        if config["has_training"] and not config["training_combined"]:
            for block_idx in range(1, 51):
                mat_path = self._block_path(base, subject, "Training", block_idx, config)
                if not mat_path.exists():
                    continue
                try:
                    raw = self._load_block(mat_path, config)
                    if raw is not None:
                        runs[str(len(runs))] = raw
                except Exception:
                    log.warning("Failed to load %s, skipping.", mat_path)

        # Load combined training file if applicable.
        if config["has_training"] and config["training_combined"]:
            subj_str = self._subj_str(subject, config)
            combined_path = base / f"{subj_str}_Training.mat"
            if combined_path.exists():
                try:
                    raw = self._load_combined(combined_path, config)
                    if raw is not None:
                        runs[str(len(runs))] = raw
                except Exception:
                    log.warning("Failed to load %s, skipping.", combined_path)

        return {"0": runs} if runs else {}

    def _subject_dir(self, subject, path=None):
        config = _EXPERIMENT_CONFIGS[self._experiment]
        path = dl.get_dataset_path(_SIGN, path)
        base = Path(path) / f"MNE-{_SIGN}-data" / config["dir_name"]
        subj_str = self._subj_str(subject, config)
        return base / f"Dat_{subj_str}"

    @staticmethod
    def _subj_str(subject, config):
        if config["zero_pad"]:
            return f"sub{subject:02d}"
        return f"sub{subject}"

    @staticmethod
    def _block_path(base, subject, phase, block_idx, config):
        subj_str = Lee2024._subj_str(subject, config)
        return base / f"{subj_str}_{phase}{block_idx}.mat"

    @staticmethod
    def _load_block(mat_path, config):
        """Load a single-block .mat file and return Raw."""
        data = loadmat(str(mat_path), squeeze_me=True)

        # Per-block files use sig_vec / trigger.
        if "sig_vec" in data:
            signals = np.array(data["sig_vec"], dtype=np.float64)
            trigger = np.array(data["trigger"], dtype=np.float64).ravel()
        elif "sig" in data:
            signals = np.array(data["sig"], dtype=np.float64)
            trigger = np.array(data["trig"], dtype=np.float64).ravel()
        else:
            log.warning("Unrecognized .mat structure in %s", mat_path)
            return None

        if signals.ndim == 1:
            return None

        # Ensure (n_channels, n_samples).
        n_eeg = config["n_eeg"]
        if signals.shape[0] != n_eeg and signals.shape[1] == n_eeg:
            signals = signals.T

        return Lee2024._build_raw(signals, trigger, config)

    @staticmethod
    def _load_combined(mat_path, config):
        """Load a combined training .mat file."""
        data = loadmat(str(mat_path), squeeze_me=True)

        if "sig" in data:
            signals = np.array(data["sig"], dtype=np.float64)
            trigger = np.array(data["trig"], dtype=np.float64).ravel()
        elif "sig_vec" in data:
            signals = np.array(data["sig_vec"], dtype=np.float64)
            trigger = np.array(data["trigger"], dtype=np.float64).ravel()
        else:
            return None

        n_eeg = config["n_eeg"]
        if signals.shape[0] != n_eeg and signals.shape[1] == n_eeg:
            signals = signals.T

        return Lee2024._build_raw(signals, trigger, config)

    @staticmethod
    def _build_raw(signals, trigger, config):
        """Build MNE Raw from EEG signals and trigger vector."""
        sfreq = 500.0
        n_eeg = config["n_eeg"]
        ch_names = list(config["ch_names"])

        signals = signals * 1e-6  # uV -> V

        # Extract Target vs NonTarget from trigger.
        stim_channel = np.zeros(signals.shape[1])

        # Find block boundaries: 11=start, 12=stim_start, 13=end.
        trig = trigger.astype(int)
        block_starts = np.where(trig == 11)[0]
        stim_starts = np.where(trig == 12)[0]

        for bs in block_starts:
            # Find the next stim_start after this block_start.
            ss_candidates = stim_starts[stim_starts > bs]
            if len(ss_candidates) == 0:
                continue
            ss = ss_candidates[0]

            # Target class is the trigger value between block_start and stim_start.
            between = trig[bs + 1 : ss]
            target_vals = between[(between >= 1) & (between <= 6)]
            if len(target_vals) == 0:
                continue
            target_class = target_vals[0]

            # Find the block end.
            end_candidates = np.where(trig[ss:] == 13)[0]
            if len(end_candidates) == 0:
                block_end = len(trig)
            else:
                block_end = ss + end_candidates[0]

            # Label flashes within the stimulation period.
            for i in range(ss, block_end):
                if 1 <= trig[i] <= 6:
                    if trig[i] == target_class:
                        stim_channel[i] = 2  # Target
                    else:
                        stim_channel[i] = 1  # NonTarget

        ch_names_full = ch_names + ["STI"]
        ch_types = ["eeg"] * n_eeg + ["stim"]
        all_data = np.vstack([signals, stim_channel[np.newaxis]])

        info = mne.create_info(ch_names_full, sfreq, ch_types)
        raw = mne.io.RawArray(all_data, info, verbose=False)
        raw.set_montage("colin27_1020", on_missing="warn")

        # Convert stim channel events to annotations for BIDS compatibility.
        events = mne.find_events(raw, stim_channel="STI", verbose=False)
        if len(events) > 0:
            annot = mne.annotations_from_events(
                events, sfreq, event_desc={1: "NonTarget", 2: "Target"}
            )
            raw.set_annotations(annot)
        else:
            # Some experiments (AC, EL) have no events in stim channel.
            # Add a minimal annotation so BIDS export doesn't fail.
            raw.set_annotations(
                mne.Annotations(onset=[0], duration=[0], description=["stimulus"])
            )

        return raw

    _upstream_paths = None

    @classmethod
    def _upstream_tree(cls):
        """Blob paths of the upstream repo -- fetched once per process."""
        if cls._upstream_paths is None:
            import requests

            resp = requests.get(_GITHUB_API_TREE, timeout=120)
            resp.raise_for_status()
            cls._upstream_paths = [
                e["path"] for e in resp.json()["tree"] if e["type"] == "blob"
            ]
        return cls._upstream_paths

    def _subject_files(self, config, subj_str, path=None):
        """One subject's files, as upstream-relative paths under the experiment.

        The NEMAR deposit's provenance manifest is the preferred inventory --
        it mirrors the upstream names exactly and is already local after the
        sourcedata store is fetched, so the NEMAR path never contacts the
        upstream host at all. Without a store (provider ``"upstream"``), the
        upstream git tree is the authoritative inventory (gh-1142: guessing
        filename patterns silently dropped 345 files, e.g. subject 8's
        unpadded ``sub8_*`` names and every ``param.mat``).
        """
        store = self._sourcedata_store(path)
        manifest = store / "sourcedata_provenance.json" if store else None
        if manifest and manifest.is_file():
            rels = (f["file"] for f in json.loads(manifest.read_text())["files"])
        else:
            prefix = config["dir_name"] + "/"
            rels = (
                path[len(prefix) :]
                for path in self._upstream_tree()
                if path.startswith(prefix)
            )
        return sorted(r for r in rels if r.startswith(f"Dat_{subj_str}/"))

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise ValueError("Invalid subject number")

        config = _EXPERIMENT_CONFIGS[self._experiment]
        subj_str = self._subj_str(subject, config)
        unpadded = self._subj_str(subject, {"zero_pad": False})
        for rel in self._subject_files(config, subj_str, path=path):
            # The loader constructs zero-padded names; subject 8's upstream
            # files are unpadded (sub8_*), so normalize the local name.
            local = rel.replace(f"{unpadded}_", f"{subj_str}_")
            dl.data_dl(
                f"{_GITHUB_RAW}/{config['dir_name']}/{rel}",
                _SIGN,
                path=path,
                force_update=force_update,
                verbose=verbose,
                fname=f"{config['dir_name']}/{local}",
            )
        return str(self._subject_dir(subject, path))


class Lee2024_TV(Lee2024):
    """Television control experiment (30 subjects, 4 classes, 31 EEG ch)."""

    METADATA = _make_metadata("TV")
    nemar_id = "nm000213"
    __init__ = partialmethod(Lee2024.__init__, "TV")


class Lee2024_DL(Lee2024):
    """Door lock control experiment (15 subjects, 4 classes, 31 EEG ch)."""

    METADATA = _make_metadata("DL")
    nemar_id = "nm000208"
    __init__ = partialmethod(Lee2024.__init__, "DL")


class Lee2024_EL(Lee2024):
    """Electric light control experiment (15 subjects, 4 classes, 31 EEG ch)."""

    METADATA = _make_metadata("EL")
    nemar_id = "nm000223"
    nemar_use_bids = True
    __init__ = partialmethod(Lee2024.__init__, "EL")


class Lee2024_BS(Lee2024):
    """Bluetooth speaker experiment (14 subjects, 6 classes, 31 EEG ch)."""

    METADATA = _make_metadata("BS")
    nemar_id = "nm000204"
    __init__ = partialmethod(Lee2024.__init__, "BS")


class Lee2024_AC(Lee2024):
    """Air conditioner control experiment (10 subjects, 4 classes, 25 EEG ch)."""

    METADATA = _make_metadata("AC")
    nemar_id = "nm000222"
    __init__ = partialmethod(Lee2024.__init__, "AC")
