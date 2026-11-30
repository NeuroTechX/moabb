"""WAY-EEG-GAL grasp-and-lift dataset.

Luciw, Jarocka and Edin (2014), Scientific Data.
DOI: 10.1038/sdata.2014.47
Data DOI: 10.6084/m9.figshare.988376
"""

import zipfile

import numpy as np
import scipy.io as sio
from mne import Annotations, create_info
from mne.channels import make_standard_montage
from mne.io import RawArray

from . import download as dl
from .base import BaseDataset
from .metadata.schema import (
    AcquisitionMetadata,
    DatasetMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParadigmSpecificMetadata,
    ParticipantMetadata,
    Tags,
)
from .utils import safe_extract_zip


# One figshare article per participant, each holding one ``P<n>.zip``.
_FIGSHARE_FILE_IDS = {
    1: 3229301,
    2: 3229304,
    3: 3229307,
    4: 3229310,
    5: 3229313,
    6: 3209486,
    7: 3209501,
    8: 3209504,
    9: 3209495,
    10: 3209492,
    11: 3209498,
    12: 3209489,
}
_N_SERIES = 9  # HS_P<n>_S1..S9; HS_P<n>_ST has no event table and is skipped
_SERIES_TYPES = {1: "weight", 2: "friction", 3: "mixed"}  # AllLifts BlockType
_WEIGHTS_G = {1: 165, 2: 330, 4: 660}  # AllLifts CurW (electromagnet bitmask)
_SURFACES = {1: "silk", 2: "suede", 3: "sandpaper"}  # AllLifts CurS
_REST_LENGTH = 1.0  # s of rest before the LED cue used as the "rest" class


class Luciw2014(BaseDataset):
    """WAY-EEG-GAL grasp-and-lift motor-execution dataset from Luciw et al. 2014.

    Twelve right-handed healthy participants (8 females, aged 19-35) reached
    for a small object when an LED turned on, grasped it with thumb and index
    finger, lifted it, held it until the LED turned off, put it back and
    returned the hand to rest [1]_. Between trials the object's weight
    (165, 330 or 660 g) and contact surface (sandpaper, suede or silk) changed
    unpredictably. EEG was recorded from 32 ActiCap electrodes with a BrainAmp
    amplifier at 500 Hz together with EMG, kinematics and fingertip forces.

    The deposit holds ten series per participant: six weight series
    (34 lifts), two friction series (34 lifts) and two mixed series
    (28 lifts). For one weight series per participant (``HS_P<n>_ST.mat``)
    only the EEG was released, without event times, so this loader exposes
    the other nine series as runs ``"0weight"`` ... ``"8weight"`` (index =
    series number - 1, suffix = series type) of one session, 294 lifts per
    participant.

    **Classes.** MOABB has no motor-execution paradigm, so the dataset uses
    the general ``"cognitive"`` paradigm (:class:`~moabb.paradigms.CognitiveTask`).
    Each lift
    gives one ``"right_hand"`` event at hand-movement onset (``tHandStart``)
    and one ``"rest"`` event 1 s before the LED cue; the default 1 s window
    covers reach, grasp and load phase (median hand start to lift-off 0.99 s)
    or the last second of rest. A rest event is dropped when the hand was
    still moving in that second (the previous lift's ``tHandStop`` is less
    than 1 s before the cue) or started before the cue.

    **Object labels.** Both class annotations of a lift carry its weight,
    surface, previous weight and previous surface as annotation ``extras``
    (``weight_g``, ``surface``, ``prev_weight_g``, ``prev_surface``). The other
    behavioural event times of ``P.AllLifts`` (touch, load phase, lift-off,
    replace, release; the Kaggle grasp-and-lift events) are not exposed:
    ``get_data`` keeps only class annotations.

    **Timing and units.** ``P.AllLifts`` times are relative to a window that
    starts ``LEDOn`` (2 s) before the LED cue, and ``StartTime`` is the cue
    time in the series; the loader places events at
    ``StartTime - LEDOn + t``. This matches the recorded LED channel and the
    grip-force rise to within a few ms. (The authors' ``WEEG_GetEventsInHS.m``
    uses ``StartTime + t``, which is 2 s late against both signals.) The EEG
    is stored as integer amplifier counts of 0.1 uV (the authors' EEGLAB
    import multiplies by 0.1), so the loader scales by 1e-7 to volts.

    References
    ----------

    .. [1] Luciw, M. D., Jarocka, E., & Edin, B. B. (2014). Multi-channel EEG
       recordings during 3,936 grasp and lift trials with varying weight and
       friction. Scientific Data, 1, 140047.
       https://doi.org/10.1038/sdata.2014.47

    Notes
    -----

    .. versionadded:: 1.8.0

    """

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=500.0,
            channel_types={"eeg": 32},
            montage="colin27_1005",
            hardware="BrainAmp",
            software="BCI2000",
            cap_manufacturer="Brain Products",
            cap_model="ActiCap",
            sensors=[
                "Fp1",
                "Fp2",
                "F7",
                "F3",
                "Fz",
                "F4",
                "F8",
                "FC5",
                "FC1",
                "FC2",
                "FC6",
                "T7",
                "C3",
                "Cz",
                "C4",
                "T8",
                "TP9",
                "CP5",
                "CP1",
                "CP2",
                "CP6",
                "TP10",
                "P7",
                "P3",
                "Pz",
                "P4",
                "P8",
                "PO9",
                "O1",
                "Oz",
                "O2",
                "PO10",
            ],  # fmt: skip
            filters={"bandpass": [0.016, 1000.0]},
            line_freq=50.0,
        ),
        participants=ParticipantMetadata(
            n_subjects=12,
            health_status="healthy",
            gender={"female": 8, "male": 4},
            age_min=19,
            age_max=35,
            handedness={"right": 12},
            species="homo sapiens",
        ),
        experiment=ExperimentMetadata(
            paradigm="cognitive",
            task_type="executed right-hand grasp-and-lift vs rest",
            n_classes=2,
            class_labels=["right_hand", "rest"],
            trial_duration=1.0,
            study_design="LED-cued grasp-and-lift of an object whose weight "
            "(165/330/660 g) and surface (sandpaper/suede/silk) change "
            "unpredictably between lifts; 9 released series per participant "
            "(5 weight, 2 friction, 2 mixed), 294 lifts.",
            feedback_type="none",
            stimulus_type="visual cue (LED)",
            synchronicity="cue-based",
            mode="offline",
            events={"right_hand": 1, "rest": 2},
        ),
        documentation=DocumentationMetadata(
            doi="10.1038/sdata.2014.47",
            description="WAY-EEG-GAL: 32-channel EEG, EMG, kinematics and "
            "fingertip forces during 3,936 grasp-and-lift trials with varying "
            "object weight and surface friction.",
            investigators=["Matthew D. Luciw", "Ewa Jarocka", "Benoni B. Edin"],
            senior_author="Benoni B. Edin",
            institution="Umea University",
            country="SE",
            ethics_approval=["Ethical Committee at Umea University"],
            repository="figshare",
            data_url="https://doi.org/10.6084/m9.figshare.988376",
            license="CC-BY-4.0",
            publication_year=2014,
        ),
        paradigm_specific=ParadigmSpecificMetadata(detected_paradigm="motor_execution"),
        sessions_per_subject=1,
        runs_per_session=_N_SERIES,
        file_format="MAT",
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Motor Execution"]),
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=list(range(1, 13)),
            sessions_per_subject=1,
            events={"right_hand": 1, "rest": 2},
            code="Luciw2014",
            interval=[0, 1],
            paradigm="cognitive",
            doi="10.1038/sdata.2014.47",
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return ``[P<n>_AllLifts.mat, HS_P<n>_S1.mat, ..., HS_P<n>_S9.mat]``."""
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject {subject}. Valid: {self.subject_list}")
        url = f"https://ndownloader.figshare.com/files/{_FIGSHARE_FILE_IDS[subject]}"
        zip_name = f"P{subject}.zip"
        # <dataset dir>/P<n>.zip extracts into <dataset dir>/P<n>/.
        subject_dir = dl.data_dl_destination(url, self.code, path, zip_name).with_suffix(
            ""
        )
        names = [f"P{subject}_AllLifts.mat"] + [
            f"HS_P{subject}_S{series}.mat" for series in range(1, _N_SERIES + 1)
        ]
        files = [subject_dir / name for name in names]
        if force_update or not all(f.is_file() for f in files):
            zip_path = dl.data_dl(url, self.code, path, force_update, verbose, zip_name)
            # Only the event table and the continuous series are read; the
            # windowed WS_* copies would double the extracted size.
            with zipfile.ZipFile(zip_path) as zf:
                safe_extract_zip(zf, subject_dir, members=names)
            missing = [f.name for f in files if not f.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{zip_name} did not contain expected files: {missing}"
                )
        return [str(f) for f in files]

    def _get_single_subject_data(self, subject):
        """Return ``{"0": {"<series-1><type>": Raw}}`` for the nine series."""
        lifts_path, *series_paths = self.data_path(subject)
        lifts = sio.loadmat(lifts_path, struct_as_record=False, squeeze_me=True)["P"]
        table = dict(zip(lifts.ColNames, np.asarray(lifts.AllLifts).T))
        runs = {}
        for series, path in enumerate(series_paths, start=1):
            rows = table["Run"] == series
            if not rows.any():
                raise ValueError(
                    f"P{subject}_AllLifts.mat has no lifts for series {series}"
                )
            series_type = _SERIES_TYPES[int(table["BlockType"][rows][0])]
            hs = sio.loadmat(path, struct_as_record=False, squeeze_me=True)["hs"]
            runs[f"{series - 1}{series_type}"] = _series_to_raw(
                hs.eeg, {name: col[rows] for name, col in table.items()}
            )
        return {"0": runs}


def _series_to_raw(eeg, lifts):
    """Build one series' Raw from ``hs.eeg`` and its ``P.AllLifts`` rows."""
    sfreq = float(eeg.samplingrate)
    ch_names = [str(name) for name in eeg.names]
    info = create_info(ch_names, sfreq, "eeg")
    # Amplifier counts of 0.1 uV -> V.
    raw = RawArray(np.asarray(eeg.sig, dtype=float).T * 1e-7, info, verbose=False)
    raw.set_montage(make_standard_montage("colin27_1005"), verbose=False)

    window_start = lifts["StartTime"] - lifts["LEDOn"]
    cue = lifts["StartTime"]
    hand_start = window_start + lifts["tHandStart"]
    previous_stop = np.r_[-np.inf, (window_start + lifts["tHandStop"])[:-1]]
    rest_onset = cue - _REST_LENGTH
    rest_ok = (previous_stop <= rest_onset) & (hand_start >= cue) & (rest_onset >= 0)

    def _code(table, value):
        try:
            return table.get(int(value))
        except (TypeError, ValueError, OverflowError):
            return None

    def extra(i):
        return {
            "weight_g": _code(_WEIGHTS_G, lifts["CurW"][i]),
            "surface": _code(_SURFACES, lifts["CurS"][i]),
            "prev_weight_g": _code(_WEIGHTS_G, lifts["PrevW"][i]),
            "prev_surface": _code(_SURFACES, lifts["PrevS"][i]),
        }

    # Per lift: rest (when movement-free) then right_hand, already in time order.
    onsets, descriptions, extras = [], [], []
    for i in range(len(cue)):
        if rest_ok[i]:
            onsets.append(rest_onset[i])
            descriptions.append("rest")
            extras.append(extra(i))
        onsets.append(hand_start[i])
        descriptions.append("right_hand")
        extras.append(extra(i))
    annotations = Annotations(onsets, 0.0, descriptions)
    annotations.extras = extras
    raw.set_annotations(annotations)
    return raw
